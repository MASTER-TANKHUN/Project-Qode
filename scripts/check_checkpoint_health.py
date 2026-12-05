"""Automated Gate-D checkpoint health gate.

Run between training segments.  The supervisor continues only on PASS, and a
FAIL must never be stepped over blindly, because the whole point of an
unattended overnight run is that the machine-checkable safety conditions live in
the checker rather than in whether anyone happened to read a log line.

The first authoritative run is the reason this exists: it wrote a checkpoint at
step 14,000 whose every model tensor and every optimizer tensor was NaN, and the
existing integrity check passed it.  Integrity proves the FILE is intact.  It
says nothing about whether the CONTENT is finite.  Both are checked here, plus
identity, progress, continuity and resource conditions.

Exit code is 0 on PASS or WARN and 1 on FAIL, so a shell supervisor can branch
on it without parsing anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--stream-meta", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--arm-index", type=int, required=True)
    ap.add_argument("--expect-step", type=int, required=True)
    ap.add_argument("--prev-receipt", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--min-free-gb", type=float, default=25.0)
    ap.add_argument("--min-tok-s", type=float, default=60000.0)
    args = ap.parse_args()

    checks: dict[str, dict] = {}

    def rec(section: str, name: str, ok, level="FAIL", detail=None):
        checks.setdefault(section, {})[name] = {
            "ok": bool(ok), "level_if_failed": level, "detail": detail}

    meta = json.loads(args.stream_meta.read_text(encoding="utf-8"))
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ident, data, state = ck["identity"], ck["data"], ck["state"]

    # ---------------- IDENTITY ----------------
    rec("identity", "arm_matches", ident["arm"] == args.arm, detail=ident["arm"])
    rec("identity", "tokenizer_artifact",
        ident["tokenizer_identity"].get("ArtifactID")
        == meta["tokenizer_identity"].get("ArtifactID"),
        detail=meta["tokenizer_identity"].get("ArtifactID"))
    rec("identity", "stream_sha256",
        ident["stream_sha256"] == meta["stream_sha256"],
        detail=meta["stream_sha256"][:16])
    rec("identity", "corpus_partition",
        ident["train_pack_manifest_sha256"] == meta["train_pack_manifest_sha256"],
        detail=meta["train_pack_manifest_sha256"][:16])
    rec("identity", "frozen_config_present", bool(ident.get("frozen_config")))
    rec("identity", "model_rung", ident["rung"] == ident["frozen_config"]["rung"],
        detail=ident["rung"])
    rec("identity", "permutation_identity", bool(data.get("permutation_sha256")),
        detail=data.get("permutation_sha256", "")[:16])
    rec("identity", "not_a_smoke_run", not ident.get("smoke", False))

    # ---------------- PROGRESS ----------------
    step, tokens, cursor = state["global_step"], state["tokens_seen"], state["cursor"]
    rec("progress", "label_matches_step", step == args.expect_step,
        detail=f"{step} vs expected {args.expect_step}")
    prev = None
    if args.prev_receipt and args.prev_receipt.exists():
        prev = json.loads(args.prev_receipt.read_text(encoding="utf-8"))
        rec("progress", "global_step_monotonic", step > prev["global_step"],
            detail=f"{prev['global_step']} -> {step}")
        rec("progress", "tokens_seen_monotonic", tokens > prev["tokens_seen"],
            detail=f"{prev['tokens_seen']} -> {tokens}")
        rec("progress", "cursor_monotonic", cursor > prev["data_cursor"],
            detail=f"{prev['data_cursor']} -> {cursor}")
        rec("progress", "no_epoch_restart", cursor > prev["data_cursor"])
        expect_cursor = prev["data_cursor"] + (step - prev["global_step"]) * \
            ident["frozen_config"]["micro_batch"]
        rec("progress", "no_skipped_or_duplicated_segment",
            cursor == expect_cursor, detail=f"{cursor} vs {expect_cursor}")
    else:
        rec("progress", "first_segment_no_prior", True, level="WARN",
            detail="no previous receipt to compare against")
    rec("progress", "tokens_consistent_with_step",
        tokens == step * ident["frozen_config"]["micro_batch"]
        * ident["frozen_config"]["model"]["n_ctx"],
        detail=tokens)

    # ---------------- NUMERICS ----------------
    bad_model = [k for k, v in ck["model"].items()
                 if torch.is_tensor(v) and not torch.isfinite(v).all()]
    bad_opt = [f"{pid}.{k}" for pid, st in ck["optimizer"]["state"].items()
               for k, v in st.items()
               if torch.is_tensor(v) and not torch.isfinite(v).all()]
    rec("numerics", "all_model_tensors_finite", not bad_model,
        detail=f"{len(bad_model)} non-finite")
    rec("numerics", "all_optimizer_tensors_finite", not bad_opt,
        detail=f"{len(bad_opt)} non-finite")
    hist = state.get("history", [])
    recent = hist[-20:]
    losses = [h["loss"] for h in recent]
    import math
    rec("numerics", "latest_loss_finite",
        bool(losses) and math.isfinite(losses[-1]),
        detail=losses[-1] if losses else None)
    rec("numerics", "recent_losses_finite",
        all(math.isfinite(x) for x in losses), detail=len(losses))
    sched = ck.get("scheduler", {})
    rec("numerics", "scheduler_valid",
        math.isfinite(sched.get("lr_now", float("nan"))) and sched.get("total", 0) > 0,
        detail=sched.get("lr_now"))

    # ---------------- RESOURCE ----------------
    free_gb = shutil.disk_usage(args.checkpoint.parent).free / 1e9
    rec("resource", "disk_free_for_next_checkpoint", free_gb >= args.min_free_gb,
        detail=f"{free_gb:.1f} GB free")
    tok_s = [h["tok_per_s"] for h in recent if "tok_per_s" in h]
    rec("resource", "no_throughput_collapse",
        (not tok_s) or (sum(tok_s) / len(tok_s)) >= args.min_tok_s,
        level="WARN",
        detail=f"mean {sum(tok_s)/len(tok_s):.0f} tok/s" if tok_s else None)
    vram = [h.get("vram_peak_gb", 0) for h in recent]
    rec("resource", "vram_within_validated_regime",
        (not vram) or max(vram) <= 9.0, detail=f"peak {max(vram):.2f} GB" if vram else None)
    rec("resource", "no_wddm_spill_pattern",
        (not tok_s) or (min(tok_s) >= 0.5 * max(tok_s)), level="WARN",
        detail=f"min/max {min(tok_s)}/{max(tok_s)}" if tok_s else None)

    # ---------------- CHECKPOINT ----------------
    rec("checkpoint", "loadable", True)
    rec("checkpoint", "no_partial_sibling",
        not list(args.checkpoint.parent.glob("*.tmp")))
    rec("checkpoint", "optimizer_state_present",
        len(ck["optimizer"]["state"]) > 0, detail=len(ck["optimizer"]["state"]))
    rec("checkpoint", "rng_state_present",
        all(k in ck.get("rng", {}) for k in ("python", "torch", "numpy")))
    digest = sha256_file(args.checkpoint)
    rec("checkpoint", "integrity_hash_computed", bool(digest), detail=digest[:16])

    # ---------------- CONTINUITY ----------------
    rec("continuity", "data_trace_present", bool(state.get("trace")),
        detail=state.get("trace", "")[:16])
    if prev:
        rec("continuity", "trace_advanced",
            state["trace"] != prev["data_trace_hash"])
        rec("continuity", "permutation_unchanged",
            data["permutation_sha256"] == prev["permutation_sha256"])
        rec("continuity", "config_unchanged",
            ident["config_id"] == prev["config_id"])
    rec("continuity", "seed_recorded", data.get("seed") is not None,
        detail=data.get("seed"))

    fails = [(s, n) for s, d in checks.items() for n, v in d.items()
             if not v["ok"] and v["level_if_failed"] == "FAIL"]
    warns = [(s, n) for s, d in checks.items() for n, v in d.items()
             if not v["ok"] and v["level_if_failed"] == "WARN"]
    status = "FAIL" if fails else ("WARN" if warns else "PASS")

    report = {
        "artifact": "GATE_D_CHECKPOINT_HEALTH_V1",
        "label": args.label, "arm": args.arm, "arm_index": args.arm_index,
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": digest,
        "global_step": step, "tokens_seen": tokens, "data_cursor": cursor,
        "data_trace_hash": state["trace"], "config_id": ident["config_id"],
        "permutation_sha256": data["permutation_sha256"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": status, "failures": fails, "warnings": warns,
        "checks": checks,
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / f"{args.label}.json").write_text(
        json.dumps(report, indent=1, default=str), encoding="utf-8")

    lines = [f"# Checkpoint health {args.label} — {args.arm}", "",
             f"**STATUS: {status}**", "",
             f"- step {step}, tokens_seen {tokens}, cursor {cursor}",
             f"- checkpoint sha256 `{digest}`",
             f"- data trace `{state['trace'][:32]}`", ""]
    for section, d in checks.items():
        lines.append(f"## {section}")
        for n, v in d.items():
            mark = "PASS" if v["ok"] else v["level_if_failed"]
            lines.append(f"- [{mark}] {n}" + (f" — {v['detail']}" if v["detail"] is not None else ""))
        lines.append("")
    (args.outdir / f"{args.label}.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({"status": status, "failures": fails, "warnings": warns},
                     indent=1))
    return 1 if status == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
