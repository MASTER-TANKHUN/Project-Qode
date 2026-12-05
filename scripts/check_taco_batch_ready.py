"""Audit the 300-item TACO-adapted batch and its shadow training outputs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.pqr.artifact import parse_artifact_file, static_code_policy, validate_artifact  # noqa: E402


DEFAULT_DIR = ROOT / "md for extra m2" / "PQR-Code"


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path(r"D:\PQode\PQR-Code\TRACE_BATCH_300_EASY_MEDIUM.yaml"))
    parser.add_argument("--generated", type=Path, default=DEFAULT_DIR / "TRACE_BATCH_300_EASY_MEDIUM.generated.yaml")
    parser.add_argument("--blocked", type=Path, default=DEFAULT_DIR / "TRACE_BATCH_300_EASY_MEDIUM.blocked.json")
    parser.add_argument("--shadow-receipt", type=Path, default=DEFAULT_DIR / "PQR_TACO_SHADOW_RECEIPT.json")
    parser.add_argument("--repair-receipt", type=Path, default=DEFAULT_DIR / "PQR_TACO_REPAIR_RECEIPT.json")
    parser.add_argument("--combined", type=Path, default=DEFAULT_DIR / "PQR-Train.taco.shadow.with-repairs.jsonl")
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR / "PQR_BATCH_300_EASY_MEDIUM_ACCEPTANCE.json")
    args = parser.parse_args()

    raw_count = len(list(yaml.safe_load_all(args.raw.read_text(encoding="utf-8"))))
    generated = parse_artifact_file(args.generated)
    reports = [validate_artifact(item) for item in generated]
    compile_ok = 0
    policy_ok = 0
    source_judges = 0
    for artifact in generated:
        good_compile = True
        good_policy = True
        for code in artifact.code_by_attempt().values():
            try:
                compile(code, artifact.artifact_id, "exec")
            except SyntaxError:
                good_compile = False
            if any(issue.severity == "ERROR" for issue in static_code_policy(code)):
                good_policy = False
        compile_ok += good_compile
        policy_ok += good_policy
        source_judges += any(block.tag == "J" for block in artifact.blocks)
    blocked = json.loads(args.blocked.read_text(encoding="utf-8"))
    shadow = json.loads(args.shadow_receipt.read_text(encoding="utf-8"))
    repair = json.loads(args.repair_receipt.read_text(encoding="utf-8"))
    combined = _jsonl(args.combined)
    record_ids = [row.get("record_id") for row in combined]
    unsafe = [
        row.get("record_id") for row in combined
        if row.get("artifact_meta", {}).get("execution_grounded") is not True
        or any(segment.get("speaker") == "environment" and segment.get("trainable") for segment in row.get("segments", []))
    ]
    generated_ids = {item.artifact_id for item in generated}
    shadow_ids = {row.get("artifact_id") for row in shadow.get("rows", [])}
    shadow_closed = generated_ids == shadow_ids
    structural_ready = (
        len(generated) + int(blocked["counts"]["blocked"]) == raw_count
        and all(report.valid for report in reports)
        and compile_ok == len(generated)
        and policy_ok == len(generated)
        and source_judges == 0
    )
    shadow_record_count = int(shadow["counts"].get("records", 0))
    repair_record_count = int(repair["counts"].get("repairs", 0))
    expected_combined = shadow_record_count + repair_record_count
    training_safe = (
        len(combined) == expected_combined
        and len(record_ids) == len(set(record_ids))
        and not unsafe
        and all(row.get("artifact_meta", {}).get("admission_policy") == "SHADOW_ONLY" for row in combined)
    )
    report = {
        "schema_version": "pqode.egcp.taco_batch_gate/1.0",
        "raw_batch": str(args.raw.resolve()),
        "counts": {
            "raw_items": raw_count,
            "generated_artifacts": len(generated),
            "blocked_items": blocked["counts"]["blocked"],
            "shadow_records": shadow["counts"].get("records", 0),
            "shadow_wrong_answer": shadow["counts"].get("SHADOW_WRONG_ANSWER", 0),
            "shadow_insufficient_cases": shadow["counts"].get("SHADOW_INSUFFICIENT_CASES", 0),
            "repair_records": repair["counts"].get("repairs", 0),
            "combined_records": len(combined),
            "expected_combined_records": expected_combined,
        },
        "checks": {
            "structural_ready": structural_ready,
            "shadow_receipt_closed": shadow_closed,
            "training_safe": training_safe,
            "all_blocked_items_explicit": blocked["counts"]["blocked"] == raw_count - len(generated),
        },
        "target_outcomes": dict(Counter(row.get("artifact_meta", {}).get("target_outcome_class") for row in combined)),
        "independent_oracle_complete": False,
        "next_batch_intake_ready": structural_ready and shadow_closed and training_safe,
        "policy": (
            f"The {len(combined)} records are SHADOW_ONLY because TACO input_output is external test evidence, "
            "not an independent algorithmic oracle. Keep them separate from the canonical corpus."
        ),
    }
    _write(args.output, report)
    print(json.dumps({"next_batch_intake_ready": report["next_batch_intake_ready"], "independent_oracle_complete": False, "counts": report["counts"]}, ensure_ascii=False, sort_keys=True))
    print(f"wrote {args.output.resolve()}")
    return 0 if report["next_batch_intake_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
