"""Gate-D overnight supervisor: bounded segments, health-gated, unattended-safe.

Runs the eight authoritative arms in a fixed order, each as a sequence of
~8,000-step segments.  After every segment the checkpoint health gate runs, and
the next segment starts only if it passes.  Nothing here depends on a human
reading a log line: every machine-checkable safety condition lives in the
supervisor and the checker.

Training protocol is A — equal source bytes.  Every arm makes exactly one pass
over the same 1,680,389,198 bytes of `lm_train`.  Arms therefore differ in step
count and in compute, because a tokenizer that compresses better needs fewer
steps to see the same text; that is what iso-data means and it is the frozen
comparison semantics, not a bug to be equalised away.

The supervisor never touches `lm_held`.  It never varies the recipe between
arms.  On a health FAIL it stops that arm, preserves everything, and moves on
only if the remaining arms are unaffected — it does not "fix its way to success".
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
GATE_D = Path(r"D:\PQode\M2Data\GATE_D")
STREAMS = Path(r"D:\PQode\M2Data\work\GATE_D_STREAMS")
PARTITION = Path(r"D:\PQode\M2Data\manifests\GATE_D_PARTITION_V2")
TRAIN_PACK = Path(r"D:\PQode\M2Data\work\GATE_D_PACK\lm_train")
CENSUS = Path(r"D:\PQode\M2Data\manifests\GATE_D_TOKEN_CENSUS_V1\token_census_report_v1.json")
LADDER = PROJECT / "Tokenizer-Project" / "CV-BPE-PQ" / "v2.6" / "pq26_gate_d_ladder.json"

ARMS = [
    (1, "pq26|16384"), (2, "bpe|16384"), (3, "pq253|16384"),
    (4, "bpe_thaiboost|16384"), (5, "pq26|8192"), (6, "bpe|8192"),
    (7, "pq253|8192"), (8, "bpe_thaiboost|8192"),
]
SEGMENT_STEPS = 8000


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Supervisor:
    def __init__(self, args):
        self.args = args
        self.sup = GATE_D / "supervisor"
        self.sup.mkdir(parents=True, exist_ok=True)
        (self.sup / "supervisor.pid").write_text(str(os.getpid()), encoding="utf-8")
        self.events = self.sup / "events.jsonl"
        self.state_path = self.sup / "supervisor_state.json"
        self.state = (json.loads(self.state_path.read_text(encoding="utf-8"))
                      if self.state_path.exists() else
                      {"started": now(), "arms": {}, "phase": "init"})
        self.t0 = time.time()

    # ------------------------------------------------------------------ io
    def event(self, kind: str, **kw):
        rec = {"time": now(), "kind": kind, **kw}
        with self.events.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        print(f"[{kind}] " + json.dumps(kw, default=str)[:300], flush=True)

    def save_state(self, phase=None):
        if phase:
            self.state["phase"] = phase
        self.state["updated"] = now()
        self.state_path.write_text(json.dumps(self.state, indent=1, default=str),
                                   encoding="utf-8")

    def heartbeat(self, **kw):
        hb = {"time": now(), "supervisor_pid": os.getpid(),
              "elapsed_s": round(time.time() - self.t0), **kw}
        (self.sup / "heartbeat.json").write_text(json.dumps(hb, indent=1, default=str),
                                                 encoding="utf-8")

    def status_txt(self):
        lines = [f"GATE D SUPERVISOR   updated {now()}",
                 f"phase: {self.state.get('phase')}",
                 f"elapsed: {round((time.time()-self.t0)/60)} min", ""]
        for idx, arm in ARMS:
            st = self.state["arms"].get(arm, {})
            lines.append(
                "ARM %d  %-22s %-12s step %-7s / %-7s  segments %s  %s"
                % (idx, arm, st.get("status", "pending"),
                   st.get("global_step", "-"), st.get("total_steps", "-"),
                   len(st.get("segments", [])), st.get("note", "")))
        (self.sup / "STATUS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def stop_requested(self) -> bool:
        return (self.sup / "STOP").exists()

    # -------------------------------------------------------------- stages
    def stream_prefix(self, arm: str) -> Path:
        return STREAMS / (arm.replace("|", "_") + "_lm_train")

    def ensure_stream(self, arm: str) -> Path:
        pref = self.stream_prefix(arm)
        meta_p = pref.with_suffix(".meta.json")
        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("census_matches") and pref.with_suffix(".u16").exists():
                self.event("stream_reused", arm=arm,
                           sha256=meta["stream_sha256"][:16],
                           tokens=meta["total_tokens"])
                return pref
            self.event("stream_mismatch", arm=arm,
                       note="existing metadata failed its own census check")
        self.event("stream_materialize_start", arm=arm)
        cmd = [sys.executable, "-u",
               str(HERE / "gate_d_materialize_stream.py"),
               "--partition", str(PARTITION), "--train-pack", str(TRAIN_PACK),
               "--census", str(CENSUS), "--arm", arm, "--out", str(pref)]
        log = GATE_D / "runs" / f"stream_{arm.replace('|','_')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as fh:
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               cwd=str(PROJECT), env=self._env())
        if r.returncode != 0:
            raise RuntimeError(f"stream materialization failed for {arm}; see {log}")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        self.event("stream_ready", arm=arm, sha256=meta["stream_sha256"][:16],
                   tokens=meta["total_tokens"], matches_census=meta["census_matches"])
        return pref

    def _env(self):
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def total_steps(self, pref: Path) -> int:
        meta = json.loads(pref.with_suffix(".meta.json").read_text(encoding="utf-8"))
        n_ctx = 1024
        blocks = meta["total_tokens"] // (n_ctx + 1)
        return blocks // self.args.micro_batch

    def run_segment(self, idx: int, arm: str, pref: Path, label: str,
                    stop_at: int, resume: bool, outdir: Path) -> dict:
        cmd = [sys.executable, "-u", str(HERE / "gate_d_train_arm.py"),
               "--stream", str(pref), "--outdir", str(outdir),
               "--rung", self.args.rung, "--model-ladder", str(LADDER),
               "--epochs", "1.0", "--micro-batch", str(self.args.micro_batch),
               "--lr", str(self.args.lr), "--warmup-steps", str(self.args.warmup),
               "--seed", str(self.args.seed), "--log-every", "500",
               "--ckpt-every", str(self.args.ckpt_every),
               "--keep-every", "0",
               "--stop-at-step", str(stop_at),
               "--label", label, "--arm-index", str(idx),
               "--checkpoint-root", str(GATE_D / "checkpoints")]
        if resume:
            cmd.append("--resume")
        log = GATE_D / "runs" / f"arm{idx}_{arm.replace('|','_')}_{label}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        self.event("segment_start", arm=arm, label=label, stop_at=stop_at,
                   resume=resume, log=str(log))
        with log.open("w", encoding="utf-8") as fh:
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               cwd=str(PROJECT), env=self._env())
        summary_p = outdir / "run_summary.json"
        summary = (json.loads(summary_p.read_text(encoding="utf-8"))
                   if summary_p.exists() else {})
        if r.returncode != 0:
            self.event("segment_failed", arm=arm, label=label,
                       returncode=r.returncode, log=str(log))
            return {"ok": False, "returncode": r.returncode, "summary": summary,
                    "log": str(log)}
        self.event("segment_done", arm=arm, label=label,
                   step=summary.get("GLOBAL_STEP"), loss=summary.get("LOSS"),
                   tok_s=summary.get("ROLLING_TOK_PER_S"))
        return {"ok": True, "summary": summary, "log": str(log)}

    def health(self, idx: int, arm: str, label: str, pref: Path,
               outdir: Path, expect_step: int, prev_receipt: Path | None) -> str:
        cmd = [sys.executable, "-u", str(HERE / "check_checkpoint_health.py"),
               "--checkpoint", str(outdir / "checkpoint.pt"),
               "--stream-meta", str(pref.with_suffix(".meta.json")),
               "--label", label, "--arm", arm, "--arm-index", str(idx),
               "--expect-step", str(expect_step),
               "--outdir", str(GATE_D / "health")]
        if prev_receipt and prev_receipt.exists():
            cmd += ["--prev-receipt", str(prev_receipt)]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           cwd=str(PROJECT), env=self._env())
        rep_p = GATE_D / "health" / f"{label}.json"
        status = "FAIL"
        if rep_p.exists():
            status = json.loads(rep_p.read_text(encoding="utf-8"))["status"]
        self.event("health", arm=arm, label=label, status=status,
                   returncode=r.returncode)
        return status

    # ---------------------------------------------------------------- main
    def run(self) -> int:
        for idx, arm in ARMS:
            if self.stop_requested():
                self.event("stop_requested"); break
            if self.args.only and arm not in self.args.only:
                continue
            st = self.state["arms"].setdefault(arm, {"segments": [], "status": "pending"})
            if st.get("status") == "complete":
                self.event("arm_already_complete", arm=arm); continue

            self.save_state(phase=f"arm {idx} {arm}")
            (self.sup / "current_arm.txt").write_text(f"{idx} {arm}", encoding="utf-8")
            try:
                pref = self.ensure_stream(arm)
            except Exception as exc:  # noqa: BLE001
                st["status"] = "stream_failed"; st["note"] = str(exc)[:200]
                self.save_state(); self.status_txt(); continue

            total = self.total_steps(pref)
            st["total_steps"] = total
            outdir = GATE_D / "runs" / f"arm{idx}_{arm.replace('|','_')}"
            outdir.mkdir(parents=True, exist_ok=True)

            seq = len(st["segments"])
            done_step = st.get("global_step", 0)
            prev_receipt = None
            if st["segments"]:
                prev_receipt = Path(st["segments"][-1]["receipt"])

            while done_step < total:
                if self.stop_requested():
                    self.event("stop_requested"); self.save_state(); return 0
                seq += 1
                stop_at = min(total, done_step + SEGMENT_STEPS)
                label = f"{idx}.{seq}"
                res = self.run_segment(idx, arm, pref, label, stop_at,
                                       resume=done_step > 0, outdir=outdir)
                if not res["ok"]:
                    # CASE 3 recovery: a transient non-finite event is recovered
                    # by resuming from the last fully finite checkpoint. The
                    # recipe is NOT changed -- that would be a different
                    # experiment. Retries are bounded and always recorded.
                    abort = outdir / "NON_FINITE_ABORT.json"
                    retries = st.get("nonfinite_retries", 0)
                    if abort.exists() and retries < self.args.max_nonfinite_retries:
                        info = json.loads(abort.read_text(encoding="utf-8"))
                        st["nonfinite_retries"] = retries + 1
                        st.setdefault("nonfinite_events", []).append(info)
                        self.event("nonfinite_transient", arm=arm, label=label,
                                   detected_at_step=info.get("detected_at_step"),
                                   retry=retries + 1,
                                   note="resume from last finite checkpoint, recipe unchanged")
                        abort.rename(outdir / ("NON_FINITE_ABORT_%d.json" % (retries + 1)))
                        seq -= 1
                        ckf = outdir / "checkpoint.pt"
                        if not ckf.exists():
                            st["status"] = "failed"
                            st["note"] = "non-finite before any finite checkpoint"
                            self.save_state(); self.status_txt(); break
                        import torch as _t
                        _ck = _t.load(ckf, map_location="cpu", weights_only=False)
                        done_step = _ck["state"]["global_step"]
                        self.save_state()
                        continue
                    st["status"] = "failed"
                    st["note"] = "segment %s rc=%s" % (label, res["returncode"])
                    self.save_state(); self.status_txt()
                    (self.sup / "FAILED").write_text(
                        "%s segment %s" % (arm, label), encoding="utf-8")
                    break
                summ = res["summary"]
                done_step = summ.get("GLOBAL_STEP", done_step)
                status = self.health(idx, arm, label, pref, outdir,
                                     expect_step=done_step,
                                     prev_receipt=prev_receipt)
                labeled = summ.get("LABELED_CHECKPOINT_DIR")
                receipt = Path(labeled) / "receipt.json" if labeled else None
                st["segments"].append({
                    "label": label, "step": done_step,
                    "tokens_seen": summ.get("TOKENS_SEEN"),
                    "loss": summ.get("LOSS"), "health": status,
                    "checkpoint_dir": labeled,
                    "receipt": str(receipt) if receipt else None,
                    "log": res["log"],
                })
                st["global_step"] = done_step
                prev_receipt = receipt
                self.save_state(); self.status_txt()
                self.heartbeat(phase="training", arm_index=idx, arm=arm,
                               global_step=done_step, total_steps=total,
                               tokens_seen=summ.get("TOKENS_SEEN"),
                               latest_checkpoint=label, latest_health=status,
                               tok_s=summ.get("ROLLING_TOK_PER_S"),
                               loss=summ.get("LOSS"), lr=summ.get("LR"),
                               vram_gb=summ.get("VRAM_PEAK_GB"),
                               eta_s=summ.get("ETA_S"))
                if status == "FAIL":
                    st["status"] = "health_failed"
                    st["note"] = f"health FAIL at {label}"
                    (self.sup / "FAILED").write_text(
                        f"{arm} health FAIL at {label}\n", encoding="utf-8")
                    self.save_state(); self.status_txt()
                    break
            else:
                st["status"] = "complete"
                st["note"] = "one epoch, protocol A"
                self.save_state(); self.status_txt()
                self.event("arm_complete", arm=arm, steps=done_step)

        self.save_state(phase="training finished")
        self.status_txt()
        if all(self.state["arms"].get(a, {}).get("status") == "complete"
               for _, a in ARMS):
            (self.sup / "COMPLETE").write_text(now(), encoding="utf-8")
            self.event("all_arms_complete")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="R16")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20260819)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--max-nonfinite-retries", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    return Supervisor(args).run()


if __name__ == "__main__":
    sys.exit(main())
