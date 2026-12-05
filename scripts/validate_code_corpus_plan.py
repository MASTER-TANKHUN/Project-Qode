#!/usr/bin/env python3
"""Validate the corrected Stack-v2-independent corpus plan without fetching bytes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TARGET = 2_700_000_000


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["dry-run", "metadata-verification", "tiny-smoke", "pilot-1gb", "full-acquisition"], required=True)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    plan = yaml.safe_load((ROOT / "configs/code_corpus_acquisition.yaml").read_text(encoding="utf-8"))
    sources = yaml.safe_load((ROOT / "configs/code_corpus_sources.yaml").read_text(encoding="utf-8"))
    lock_path = ROOT / "locks" / "code_corpus_source_lock.json"
    errors: list[str] = []
    warnings: list[str] = []
    physical = sources["sources"]
    admitted = sum(int(row["target_admitted_bytes"]) for row in physical)
    raw = sum(int(row["raw_estimate_bytes"]) for row in physical)
    filtered = sum(int(row["filtered_estimate_bytes"]) for row in physical)
    if admitted != TARGET:
        errors.append(f"physical target sum={admitted}, expected={TARGET}")
    if plan["targets"]["unique_admitted_bytes"] != TARGET:
        errors.append("plan target does not equal 2,700,000,000")
    if any(int(row.get("target_admitted_bytes", 0)) for row in sources["derived_channels"]):
        errors.append("derived S21/S22/S23 channels must contribute zero physical bytes")
    if plan.get("stack_v2_dependency") != "none":
        errors.append("Stack v2/SWH must remain optional")
    if not lock_path.is_file():
        errors.append("dry-run source lock artifact is missing")
    else:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock.get("plan_sha256") != plan.get("plan_sha256"):
            errors.append("source lock plan SHA does not match corrected plan")
    unresolved = [row["id"] for row in physical if row.get("status") != "locked" and not row.get("resolved")]
    if args.stage != "dry-run" and unresolved:
        errors.append("unresolved source metadata: " + ", ".join(unresolved))
    if args.stage == "full-acquisition":
        errors.append("full acquisition is intentionally disabled until pilot_pass is recorded")
    if args.stage in {"tiny-smoke", "pilot-1gb"}:
        warnings.append("stage is metadata-only until source lock and protected denylist are resolved")
    result = {
        "schema_version": "1.0",
        "stage": args.stage,
        "status": "PASS" if not errors else "FAIL",
        "plan_sha256": plan["plan_sha256"],
        "physical_source_count": len(physical),
        "unique_admitted_bytes": admitted,
        "filtered_estimate_bytes": filtered,
        "raw_estimate_bytes": raw,
        "logical_channel_physical_bytes": 0,
        "unresolved_source_ids": unresolved,
        "errors": errors,
        "warnings": warnings,
        "network_bytes": 0,
        "tokenizer_dependency": "none; token count deferred to tokenizer gate",
    }
    if args.json_out:
        output = args.json_out if args.json_out.is_absolute() else ROOT / args.json_out
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
