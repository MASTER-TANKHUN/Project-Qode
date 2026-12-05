"""Gate-D phase 2: wait for training, then evaluate, analyse and report.

Runs unattended after the supervisor finishes.  It scores `lm_held` for every
arm that completed training, runs the preregistered statistics, and writes the
final report.  `lm_held` is opened here and nowhere earlier.

An arm that did not finish training is reported as incomplete rather than
evaluated at a partial checkpoint: comparing a fully-trained arm against a
half-trained one would measure training length, not tokenizers.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
GATE_D = Path(r"D:\PQode\M2Data\GATE_D")
STREAMS = Path(r"D:\PQode\M2Data\work\GATE_D_STREAMS")
HELD_PACK = Path(r"D:\PQode\M2Data\work\GATE_D_PACK\lm_held")
PARTITION = Path(r"D:\PQode\M2Data\manifests\GATE_D_PARTITION_V2")
CENSUS = Path(r"D:\PQode\M2Data\manifests\GATE_D_TOKEN_CENSUS_V1\token_census_report_v1.json")
LADDER = PROJECT / "Tokenizer-Project" / "CV-BPE-PQ" / "v2.6" / "pq26_gate_d_ladder.json"
SUP = GATE_D / "supervisor"
RESULTS = GATE_D / "results"

ARMS = [(1, "pq26|16384"), (2, "bpe|16384"), (3, "pq253|16384"),
        (4, "bpe_thaiboost|16384"), (5, "pq26|8192"), (6, "bpe|8192"),
        (7, "pq253|8192"), (8, "bpe_thaiboost|8192")]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with (GATE_D / "phase2.log").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def supervisor_state() -> dict:
    p = SUP / "supervisor_state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def supervisor_running() -> bool:
    p = SUP / "supervisor.pid"
    if not p.exists():
        return False
    try:
        import psutil  # noqa: F401
    except ImportError:
        pass
    pid = int(p.read_text().strip())
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        f"Get-Process -Id {pid} -ErrorAction SilentlyContinue"],
                       capture_output=True, text=True)
    return bool(r.stdout.strip())


def wait_for_training(poll_s: int, deadline_s: float):
    t0 = time.time()
    while True:
        st = supervisor_state()
        arms = st.get("arms", {})
        done = [a for _, a in ARMS if arms.get(a, {}).get("status") in
                ("complete", "failed", "health_failed", "stream_failed")]
        if (SUP / "COMPLETE").exists() or len(done) == len(ARMS):
            log(f"training finished; {len(done)}/{len(ARMS)} arms terminal")
            return
        if not supervisor_running():
            log("supervisor process is gone; proceeding with whatever completed")
            return
        if time.time() - t0 > deadline_s:
            log("phase-2 deadline reached; proceeding with completed arms only")
            return
        time.sleep(poll_s)


def final_checkpoint(idx: int, arm: str) -> Path | None:
    d = GATE_D / "runs" / f"arm{idx}_{arm.replace('|','_')}"
    ck = d / "checkpoint.pt"
    return ck if ck.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poll-seconds", type=int, default=120)
    ap.add_argument("--deadline-hours", type=float, default=11.0)
    ap.add_argument("--subsample-bytes", type=int, default=50_000_000)
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    log("phase 2 waiting for training to finish")
    wait_for_training(args.poll_seconds, args.deadline_hours * 3600)

    st = supervisor_state().get("arms", {})
    evaluated, skipped = [], []
    for idx, arm in ARMS:
        status = st.get(arm, {}).get("status")
        if status != "complete":
            skipped.append({"arm": arm, "status": status or "not started",
                            "reason": "training did not complete; evaluating a "
                                      "partial checkpoint would measure training "
                                      "length rather than the tokenizer"})
            log(f"SKIP {arm}: status={status}")
            continue
        ck = final_checkpoint(idx, arm)
        if ck is None:
            skipped.append({"arm": arm, "status": "no checkpoint"})
            continue
        tag = arm.replace("|", "_")
        if (RESULTS / f"held_eval_{tag}.json").exists():
            log(f"eval already present for {arm}")
            evaluated.append(arm)
            continue
        cmd = [sys.executable, "-u", str(HERE / "gate_d_eval_held.py"),
               "--checkpoint", str(ck),
               "--stream-meta", str(STREAMS / f"{tag}_lm_train.meta.json"),
               "--held-pack", str(HELD_PACK), "--partition", str(PARTITION),
               "--census", str(CENSUS), "--model-ladder", str(LADDER),
               "--arm", arm, "--arm-index", str(idx),
               "--outdir", str(RESULTS),
               "--subsample-bytes", str(args.subsample_bytes)]
        logf = GATE_D / "runs" / f"eval_arm{idx}_{tag}.log"
        log(f"evaluating {arm}")
        with logf.open("w", encoding="utf-8") as fh:
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               cwd=str(PROJECT), env={**__import__("os").environ,
                                                      "PYTHONIOENCODING": "utf-8"})
        if r.returncode == 0:
            evaluated.append(arm)
            log(f"evaluated {arm}")
        else:
            skipped.append({"arm": arm, "status": "eval failed",
                            "log": str(logf)})
            log(f"EVAL FAILED {arm}; see {logf}")

    log(f"evaluated {len(evaluated)} arms; running analysis")
    analysis_out = RESULTS / "gate_d_analysis_v1.json"
    r = subprocess.run(
        [sys.executable, "-u", str(HERE / "gate_d_analyze.py"),
         "--results", str(RESULTS), "--out", str(analysis_out)],
        capture_output=True, text=True, cwd=str(PROJECT),
        env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    (GATE_D / "runs" / "analysis.log").write_text(
        (r.stdout or "") + (r.stderr or ""), encoding="utf-8")
    log(f"analysis rc={r.returncode}")

    (RESULTS / "phase2_summary.json").write_text(json.dumps({
        "evaluated": evaluated, "skipped": skipped,
        "analysis_returncode": r.returncode,
        "analysis": str(analysis_out),
        "evaluation_set": "protocol 5.6 deterministic subsample "
                          f"({args.subsample_bytes} bytes target)",
        "finished_utc": now(),
    }, indent=1), encoding="utf-8")

    rr = subprocess.run(
        [sys.executable, "-u", str(HERE / "gate_d_write_report.py")],
        capture_output=True, text=True, cwd=str(PROJECT),
        env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    (GATE_D / "runs" / "report.log").write_text(
        (rr.stdout or "") + (rr.stderr or ""), encoding="utf-8")
    log(f"report rc={rr.returncode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
