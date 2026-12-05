"""Audit whether a PQR batch is safe to close and accept a later intake.

This gate deliberately separates structural closure from training admission:
an artifact with no independent oracle may be closed as BLOCKED, but it must
never enter the train-ready JSONL.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.pqr.artifact import parse_artifact_file, static_code_policy, validate_artifact  # noqa: E402


DEFAULT_DIR = ROOT / "md for extra m2" / "PQR-Code"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _artifact_audit(artifact: Any) -> dict[str, Any]:
    report = validate_artifact(artifact)
    compile_errors: list[str] = []
    policy_errors: list[str] = []
    for attempt, code in artifact.code_by_attempt().items():
        try:
            compile(code, f"{artifact.artifact_id}/X#{attempt}", "exec")
        except SyntaxError as exc:
            compile_errors.append(f"X#{attempt}: {exc.msg}")
        policy_errors.extend(
            f"X#{attempt}: {issue.code}" for issue in static_code_policy(code)
            if issue.severity == "ERROR"
        )
    return {
        "artifact_id": artifact.artifact_id,
        "valid": report.valid,
        "validator_errors": [issue.code for issue in report.errors],
        "compile_errors": compile_errors,
        "code_policy_errors": policy_errors,
        "has_source_judge": any(block.tag == "J" for block in artifact.blocks),
    }


def audit(args: argparse.Namespace) -> dict[str, Any]:
    batch = parse_artifact_file(args.batch)
    source_receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    receipt_rows = {row.get("artifact_id"): row for row in source_receipt.get("rows", [])}
    artifact_reports = [_artifact_audit(artifact) for artifact in batch]
    ids = [artifact.artifact_id for artifact in batch]
    duplicate_ids = sorted(
        artifact_id for artifact_id, count in Counter(ids).items() if count > 1
    )

    decisions: list[dict[str, Any]] = []
    for artifact in batch:
        row = receipt_rows.get(artifact.artifact_id)
        decisions.append({
            "artifact_id": artifact.artifact_id,
            "decision": row.get("decision") if row else None,
            "reasons": row.get("reasons", []) if row else ["missing_receipt_row"],
        })
    decision_counts = Counter(row["decision"] or "MISSING" for row in decisions)
    blocked = [
        row for row in decisions
        if row["decision"] != "TRAIN_ADMITTED"
    ]

    ready_records = _read_jsonl(args.combined)
    record_ids = [row.get("record_id") for row in ready_records]
    unsafe_records = []
    for record in ready_records:
        if record.get("artifact_meta", {}).get("execution_grounded") is not True:
            unsafe_records.append((record.get("record_id"), "not_execution_grounded"))
        if any(
            segment.get("speaker") == "environment" and segment.get("trainable")
            for segment in record.get("segments", [])
        ):
            unsafe_records.append((record.get("record_id"), "environment_segment_trainable"))
    target_counts = Counter(
        record.get("artifact_meta", {}).get("target_outcome_class")
        for record in ready_records
    )

    structural_ready = (
        len(batch) == args.expected_count
        and all(report["valid"] for report in artifact_reports)
        and all(not report["compile_errors"] for report in artifact_reports)
        and all(not report["code_policy_errors"] for report in artifact_reports)
        and all(not report["has_source_judge"] for report in artifact_reports)
        and not duplicate_ids
    )
    receipt_closed = len(decisions) == len(batch) and all(
        row["decision"] is not None for row in decisions
    )
    training_safe = (
        bool(ready_records)
        and len(record_ids) == len(set(record_ids))
        and not unsafe_records
        and target_counts.get("PASS_AFTER_REPAIR", 0) > 0
    )
    # A blocked item is acceptable at the intake boundary only when its reason
    # is recorded by the receipt; it is never considered training-admitted.
    blocked_accounted = all(row["reasons"] for row in blocked)
    next_batch_intake_ready = structural_ready and receipt_closed and training_safe and blocked_accounted
    report = {
        "schema_version": "pqode.egcp.batch_gate/1.0",
        "batch": str(args.batch.resolve()),
        "expected_count": args.expected_count,
        "counts": {
            "batch_artifacts": len(batch),
            "structurally_valid": sum(item["valid"] for item in artifact_reports),
            "compile_ok": sum(not item["compile_errors"] for item in artifact_reports),
            "code_policy_ok": sum(not item["code_policy_errors"] for item in artifact_reports),
            "source_judges": sum(item["has_source_judge"] for item in artifact_reports),
            "receipt_decisions": len(decisions),
            "blocked_or_rejected": len(blocked),
            "train_ready_records": len(ready_records),
            "train_ready_repairs": target_counts.get("PASS_AFTER_REPAIR", 0),
        },
        "receipt_decision_counts": dict(decision_counts),
        "blocked_items": blocked,
        "target_outcome_counts": dict(target_counts),
        "unsafe_train_records": unsafe_records,
        "checks": {
            "structural_ready": structural_ready,
            "receipt_closed": receipt_closed,
            "training_safe": training_safe,
            "blocked_items_explicitly_accounted": blocked_accounted,
        },
        "current_batch_training_complete": decision_counts.get("TRAIN_ADMITTED", 0) == len(batch),
        "next_batch_intake_ready": next_batch_intake_ready,
        "policy": (
            "Accept the next intake only as staged work; blocked artifacts stay out of training "
            "until an independent oracle is registered."
        ),
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=DEFAULT_DIR / "TRACE_BATCH_100.staging.yaml")
    parser.add_argument("--receipt", type=Path, default=DEFAULT_DIR / "PQR_ADMISSION_RECEIPT_V2.json")
    parser.add_argument("--combined", type=Path, default=DEFAULT_DIR / "PQR-Train.ready.with-repairs.jsonl")
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR / "PQR_BATCH_100_ACCEPTANCE.json")
    parser.add_argument("--expected-count", type=int, default=100)
    args = parser.parse_args()
    report = audit(args)
    _write_json(args.output, report)
    print(json.dumps({
        "next_batch_intake_ready": report["next_batch_intake_ready"],
        "current_batch_training_complete": report["current_batch_training_complete"],
        "counts": report["counts"],
    }, ensure_ascii=False, sort_keys=True))
    print(f"wrote {args.output.resolve()}")
    return 0 if report["next_batch_intake_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
