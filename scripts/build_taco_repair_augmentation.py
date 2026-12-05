"""Create controlled one-repair trajectories for TACO shadow records."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.pqr.artifact import canonical_json, parse_artifact_file, parse_artifacts, sha256_bytes  # noqa: E402
from data_pipeline.pqr.executor import ExecutorConfig, PythonExecutor  # noqa: E402

from scripts.build_pqr_repair_augmentation import (  # noqa: E402
    MATERIALIZER_VERSION,
    _faulty_code,
    _materialized_raw,
    _repair_record,
    _replacement_body,
    _validate_materialized,
)
from scripts.build_taco_shadow_records import _cases, _load_rows  # noqa: E402


DEFAULT_DIR = ROOT / "md for extra m2" / "PQR-Code"
DEFAULT_SOURCE = DEFAULT_DIR / "TRACE_BATCH_300_EASY_MEDIUM.generated.yaml"
DEFAULT_SHADOW_RECEIPT = DEFAULT_DIR / "PQR_TACO_SHADOW_RECEIPT.json"
DEFAULT_MANIFEST = Path(r"D:\PQode\PQR-Code\TRACE_BATCH_300_EASY_MEDIUM_manifest.yaml")
DEFAULT_TACO = Path(r"F:\PQode\PQR-Code\data\taco\train")
DEFAULT_OUTPUT = DEFAULT_DIR / "PQR-Train.taco.repairs.ready.jsonl"
DEFAULT_COMBINED = DEFAULT_DIR / "PQR-Train.taco.shadow.with-repairs.jsonl"
DEFAULT_RECEIPT = DEFAULT_DIR / "PQR_TACO_REPAIR_RECEIPT.json"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def _refresh_record_id(record: dict[str, Any]) -> None:
    record["record_id"] = sha256_bytes(canonical_json({
        "artifact": record["source"]["artifact_sha256"],
        "execution": record["execution"],
        "text": record["text"],
    }))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--shadow-receipt", type=Path, default=DEFAULT_SHADOW_RECEIPT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--taco-root", type=Path, default=DEFAULT_TACO)
    parser.add_argument("--shadow-ready", type=Path, default=DEFAULT_DIR / "PQR-Train.taco.shadow.jsonl")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--combined", type=Path, default=DEFAULT_COMBINED)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--case-limit", type=int, default=32)
    parser.add_argument("--minimum-cases-per-split", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--memory-mb", type=int, default=512)
    parser.add_argument("--output-limit-bytes", type=int, default=1 << 20)
    parser.add_argument("--allow-soft-sandbox", action="store_true")
    args = parser.parse_args()
    if args.minimum_cases_per_split < 1:
        raise SystemExit("--minimum-cases-per-split must be positive")

    shadow_receipt = json.loads(args.shadow_receipt.read_text(encoding="utf-8"))
    accepted = {
        row["artifact_id"] for row in shadow_receipt.get("rows", [])
        if row.get("decision") == "SHADOW_ACCEPTED"
    }
    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    by_pid = {item["problem_id"]: item for item in manifest.get("items", [])}
    rows = _load_rows(args.taco_root, {item.get("source_url") for item in by_pid.values()})
    executor = PythonExecutor(ExecutorConfig(
        backend="local", timeout_s=args.timeout, memory_limit_mb=args.memory_mb,
        output_limit_bytes=args.output_limit_bytes, allow_soft_sandbox=args.allow_soft_sandbox,
    ))
    source_sha = hashlib.sha256(args.source.read_bytes()).hexdigest()
    cases_sha = hashlib.sha256(args.shadow_receipt.read_bytes()).hexdigest()
    records: list[dict[str, Any]] = []
    receipt_rows: list[dict[str, Any]] = []

    for index, base in enumerate(parse_artifact_file(args.source)):
        if base.artifact_id not in accepted:
            continue
        pid = base.meta["problem_id"]
        info = base.meta.get("source_provenance") or {}
        row = rows.get(info.get("source_url"))
        cases = _cases(pid, row, args.case_limit) if row else []
        minimum_total = 2 * args.minimum_cases_per_split
        if len(cases) < minimum_total:
            receipt_rows.append({"artifact_id": base.artifact_id, "decision": "SKIP_INSUFFICIENT_CASES"})
            continue
        midpoint = min(8, max(args.minimum_cases_per_split, len(cases) // 2))
        feedback_cases, admission_cases = cases[:midpoint], cases[midpoint:]
        if len(admission_cases) < args.minimum_cases_per_split:
            receipt_rows.append({"artifact_id": base.artifact_id, "decision": "SKIP_INSUFFICIENT_CASES"})
            continue
        entity = None
        kind = "OUTPUT_FORMAT" if index % 2 == 0 else "RUNTIME_ERROR"
        faulty = _faulty_code(base.code_by_attempt()[1], kind)
        initial_feedback = executor.run_split(faulty, feedback_cases, entity=entity)
        initial_admission = executor.run_split(faulty, admission_cases, entity=entity)
        if initial_feedback.passed or initial_admission.passed:
            receipt_rows.append({"artifact_id": base.artifact_id, "decision": "SKIP_MUTATION_NOT_CAUGHT", "kind": kind})
            continue
        body = _replacement_body(base, faulty, kind, initial_feedback, feedback_cases, cases_sha)
        meta = copy.deepcopy(base.meta)
        meta.update({
            "artifact_id": f"{pid}::REPAIR::python::{meta.get('seed', 0)}",
            "mode": "REPAIR",
            "status": "OK",
            "generator_model": MATERIALIZER_VERSION,
            "attempts": 2,
            "target_outcome_class": "PASS_AFTER_REPAIR",
            "execution_grounded": True,
            "requires_harness_verification": False,
            "loss_policy": {
                "trainable": ["U", "C", "B", "P", "R", "D#1", "V#1", "S#1", "O#1", "G#1", "K#1", "F#1", "X#2", "D#2", "V#2", "S#2"],
                "masked": ["X#1", "J#1", "J#2"],
                "reason": "mask failed code and harness observations; train the causal repair path",
            },
            "augmentation": {
                "kind": "controlled_mutation",
                "mutation_kind": kind,
                "materializer_version": MATERIALIZER_VERSION,
                "base_artifact_id": base.artifact_id,
                "judge_source": "pqr-executor/2",
                "admission_policy": "SHADOW_ONLY",
            },
        })
        selfcheck = {
            "grammar_valid": True, "tag_order_valid": True,
            "judge_blocks_authored_by_model": False, "hindsight_leak": False,
            "oracle_leak": False, "hardcode_or_special_case": False,
            "deterministic": True, "edge_cases_in_contract_are_handled": True,
            "dryrun_actually_computed": True, "predicted_verdict": "PASS",
            "predicted_confidence": 0.80, "single_root_cause_per_diagnosis": True,
            "minimal_edit_per_fix": True, "violations": [],
        }
        materialized = parse_artifacts(_materialized_raw(meta, body, selfcheck))[0]
        _validate_materialized(materialized)
        final_feedback = executor.run_split(base.code_by_attempt()[1], feedback_cases, entity=entity)
        final_admission = executor.run_split(base.code_by_attempt()[1], admission_cases, entity=entity)
        if not final_feedback.passed or not final_admission.passed:
            receipt_rows.append({"artifact_id": base.artifact_id, "decision": "SKIP_BASE_NO_LONGER_ACCEPTED", "kind": kind})
            continue
        record = _repair_record(
            base, materialized, final_feedback, final_admission,
            initial_feedback, initial_admission, feedback_cases, admission_cases,
            source_sha=source_sha, cases_sha=cases_sha,
            sandbox_strength=executor.sandbox_strength, mutation_kind=kind,
            manifest_sha=cases_sha,
        )
        record["artifact_meta"]["admission_policy"] = "SHADOW_ONLY"
        record["artifact_meta"]["oracle_provenance"] = {
            "kind": "TACO_input_output", "dataset": "BAAI/TACO",
            "note": "external test pairs; not an independent algorithmic oracle",
        }
        record["execution"]["oracle_version"] = "taco-input-output/1"
        record["execution"]["oracle_provenance"] = record["artifact_meta"]["oracle_provenance"]
        _refresh_record_id(record)
        records.append(record)
        receipt_rows.append({
            "artifact_id": materialized.artifact_id,
            "base_artifact_id": base.artifact_id,
            "decision": "REPAIR_SHADOW_ACCEPTED",
            "kind": kind,
            "initial_feedback": initial_feedback.verdict,
            "initial_admission": initial_admission.verdict,
            "final_feedback": final_feedback.verdict,
            "final_admission": final_admission.verdict,
            "record_id": record["record_id"],
        })

    _write_jsonl(args.output, records)
    combined: list[dict[str, Any]] = []
    if args.shadow_ready.exists():
        combined.extend(json.loads(line) for line in args.shadow_ready.read_text(encoding="utf-8").splitlines() if line.strip())
    combined.extend(records)
    seen: set[str] = set()
    combined = [row for row in combined if not (row["record_id"] in seen or seen.add(row["record_id"]))]
    _write_jsonl(args.combined, combined)
    counts: dict[str, int] = {"candidates": len(accepted), "repairs": len(records), "combined": len(combined)}
    for row in receipt_rows:
        counts[row["decision"]] = counts.get(row["decision"], 0) + 1
    receipt = {
        "schema_version": "pqode.egcp.taco_repair_receipt/1.0",
        "materializer_version": MATERIALIZER_VERSION,
        "source_sha256": source_sha,
        "shadow_receipt_sha256": cases_sha,
        "counts": counts,
        "rows": receipt_rows,
        "policy": "controlled mutation repair augmentation; SHADOW_ONLY provenance",
    }
    args.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, sort_keys=True))
    print(f"repairs={args.output.resolve()}")
    print(f"combined={args.combined.resolve()}")
    print(f"receipt={args.receipt.resolve()}")
    return 0 if records else 2


if __name__ == "__main__":
    raise SystemExit(main())
