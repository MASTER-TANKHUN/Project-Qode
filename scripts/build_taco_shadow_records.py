"""Run generated TACO TRACE candidates against cached input/output cases.

TACO's ``input_output`` pairs are external test evidence, not an independent
algorithmic oracle.  Therefore this command writes a separate SHADOW JSONL and
never merges it into the canonical independent-oracle train file.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow.ipc as ipc
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.pqr.artifact import canonical_json, parse_artifact_file, sha256_bytes, validate_artifact  # noqa: E402
from data_pipeline.pqr.builder import (  # noqa: E402
    _build_record,
    _sha256_file,
    _stable_split_evidence,
)
from data_pipeline.pqr.executor import ExecutorConfig, PythonExecutor  # noqa: E402
from data_pipeline.pqr.oracles import GeneratedCase  # noqa: E402


DEFAULT_DIR = ROOT / "md for extra m2" / "PQR-Code"
DEFAULT_SOURCE = DEFAULT_DIR / "TRACE_BATCH_300_EASY_MEDIUM.generated.yaml"
DEFAULT_MANIFEST = Path(r"D:\PQode\PQR-Code\TRACE_BATCH_300_EASY_MEDIUM_manifest.yaml")
DEFAULT_TACO = Path(r"F:\PQode\PQR-Code\data\taco\train")
DEFAULT_OUTPUT = DEFAULT_DIR / "PQR-Train.taco.shadow.jsonl"
DEFAULT_RECEIPT = DEFAULT_DIR / "PQR_TACO_SHADOW_RECEIPT.json"


def _load_rows(root: Path, urls: set[str]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(root.glob("data-*.arrow")):
        with path.open("rb") as handle:
            for batch in ipc.open_stream(handle):
                for row in batch.to_pylist():
                    if row.get("url") in urls:
                        found[row["url"]] = row
        if len(found) == len(urls):
            break
    return found


def _cases(pid: str, row: dict[str, Any], limit: int) -> list[GeneratedCase]:
    try:
        data = json.loads(row.get("input_output") or "")
    except json.JSONDecodeError:
        return []
    inputs = data.get("inputs") if isinstance(data, dict) else None
    outputs = data.get("outputs") if isinstance(data, dict) else None
    if not isinstance(inputs, list) or not isinstance(outputs, list):
        return []
    result: list[GeneratedCase] = []
    for index, (stdin, expected) in enumerate(zip(inputs, outputs)):
        if not isinstance(stdin, str) or not isinstance(expected, str):
            continue
        result.append(GeneratedCase(
            problem_id=pid,
            split="taco",
            io_mode="STDIN_STDOUT",
            payload={"stdin": stdin},
            expected=expected,
            validator="exact",
        ))
        if len(result) >= limit:
            break
    return result


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in records),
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
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--taco-root", type=Path, default=DEFAULT_TACO)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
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

    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    by_pid = {item["problem_id"]: item for item in manifest.get("items", [])}
    rows = _load_rows(args.taco_root, {item.get("source_url") for item in by_pid.values()})
    executor = PythonExecutor(ExecutorConfig(
        backend="local", timeout_s=args.timeout, memory_limit_mb=args.memory_mb,
        output_limit_bytes=args.output_limit_bytes, allow_soft_sandbox=args.allow_soft_sandbox,
    ))
    records: list[dict[str, Any]] = []
    receipt_rows: list[dict[str, Any]] = []
    source_sha = _sha256_file(args.source)
    cases_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest()

    for artifact in parse_artifact_file(args.source):
        pid = artifact.meta["problem_id"]
        source_info = artifact.meta.get("source_provenance") or {}
        row = rows.get(source_info.get("source_url"))
        cases = _cases(pid, row, args.case_limit) if row else []
        entry: dict[str, Any] = {"artifact_id": artifact.artifact_id, "problem_id": pid, "cases": len(cases)}
        minimum_total = 2 * args.minimum_cases_per_split
        if len(cases) < minimum_total:
            entry.update({"decision": "SHADOW_INSUFFICIENT_CASES", "reason": f"need at least {minimum_total} external cases for two {args.minimum_cases_per_split}-case splits"})
            receipt_rows.append(entry)
            continue
        midpoint = min(8, max(args.minimum_cases_per_split, len(cases) // 2))
        feedback_cases = cases[:midpoint]
        admission_cases = cases[midpoint:]
        if len(admission_cases) < args.minimum_cases_per_split:
            entry.update({"decision": "SHADOW_INSUFFICIENT_CASES", "reason": f"admission split has fewer than {args.minimum_cases_per_split} cases"})
            receipt_rows.append(entry)
            continue
        entity = None
        feedback = executor.run_split(artifact.code_by_attempt()[1], feedback_cases, entity=entity)
        admission = executor.run_split(artifact.code_by_attempt()[1], admission_cases, entity=entity)
        entry.update({
            "feedback_verdict": feedback.verdict,
            "feedback_passed": sum(case.passed for case in feedback.cases),
            "feedback_total": len(feedback.cases),
            "admission_verdict": admission.verdict,
            "admission_passed": sum(case.passed for case in admission.cases),
            "admission_total": len(admission.cases),
        })
        if not feedback.passed or not admission.passed:
            entry["decision"] = "SHADOW_WRONG_ANSWER"
            receipt_rows.append(entry)
            continue
        validation = validate_artifact(artifact).to_dict()
        record = _build_record(
            artifact,
            validation,
            _stable_split_evidence(feedback.to_dict(expose_actual=True)),
            _stable_split_evidence(admission.to_dict(expose_actual=False)),
            case_manifest_sha=cases_sha,
            source_file_sha=source_sha,
            sandbox_strength=executor.sandbox_strength,
        )
        meta = copy.deepcopy(record["artifact_meta"])
        meta["admission_policy"] = "SHADOW_ONLY"
        meta["oracle_provenance"] = {
            "kind": "TACO_input_output",
            "dataset": "BAAI/TACO",
            "note": "external test pairs; not an independent algorithmic oracle",
        }
        record["artifact_meta"] = meta
        record["execution"]["oracle_version"] = "taco-input-output/1"
        record["execution"]["oracle_provenance"] = meta["oracle_provenance"]
        _refresh_record_id(record)
        records.append(record)
        entry["decision"] = "SHADOW_ACCEPTED"
        entry["record_id"] = record["record_id"]
        receipt_rows.append(entry)

    _write_jsonl(args.output, records)
    counts: dict[str, int] = {"artifacts": len(receipt_rows), "records": len(records)}
    for row in receipt_rows:
        counts[row["decision"]] = counts.get(row["decision"], 0) + 1
    receipt = {
        "schema_version": "pqode.egcp.taco_shadow_receipt/1.0",
        "source": {"path": str(args.source.resolve()), "sha256": source_sha},
        "manifest": {"path": str(args.manifest.resolve()), "sha256": cases_sha},
        "case_limit": args.case_limit,
        "minimum_cases_per_split": args.minimum_cases_per_split,
        "counts": counts,
        "rows": receipt_rows,
        "policy": "shadow evidence is kept separate from independent-oracle training records",
    }
    args.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, sort_keys=True))
    print(f"shadow={args.output.resolve()}")
    print(f"receipt={args.receipt.resolve()}")
    return 0 if records else 2


if __name__ == "__main__":
    raise SystemExit(main())
