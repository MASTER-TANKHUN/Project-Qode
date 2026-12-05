"""Build one uniformly gated PQR production corpus.

The corpus may contain independent-oracle and external-case evidence, but both
must pass the same execution gate.  Oracle provenance stays explicit in
``artifact_meta``; this script never upgrades shadow evidence to independent
oracle evidence.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import jsonschema

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.pqr.artifact import canonical_json, sha256_bytes


DEFAULT_DIR = ROOT / "md for extra m2" / "PQR-Code"
QUALITY_TIER = "EXECUTION_GATED_V2"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: record must be an object")
        rows.append(value)
    return rows


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _oracle_class(row: dict[str, Any]) -> str:
    meta = row.get("artifact_meta") or {}
    provenance = meta.get("oracle_provenance") or row.get("execution", {}).get("oracle_provenance")
    if isinstance(provenance, dict) and provenance.get("kind") == "TACO_input_output":
        return "EXTERNAL_CASE_SPLIT"
    if row.get("execution", {}).get("oracle_version") == "pqr-seed-oracles/1":
        return "INDEPENDENT"
    return "UNCLASSIFIED"


def _gate_reason(row: dict[str, Any], schema: dict[str, Any], minimum_cases: int) -> str | None:
    try:
        jsonschema.validate(row, schema)
    except jsonschema.ValidationError as exc:
        return "SCHEMA:" + (exc.validator or "invalid")
    meta = row.get("artifact_meta") or {}
    execution = row.get("execution") or {}
    if meta.get("execution_grounded") is not True:
        return "NOT_EXECUTION_GROUNDED"
    target = meta.get("target_outcome_class")
    if target not in {"PASS_FIRST_TRY", "PASS_AFTER_REPAIR"}:
        return "UNSUPPORTED_TARGET"
    for split_name in ("feedback", "admission"):
        split = execution.get(split_name) or {}
        if split.get("verdict") != "ACCEPTED":
            return f"{split_name.upper()}_NOT_ACCEPTED"
        total = split.get("cases_total")
        passed = split.get("cases_passed")
        if not isinstance(total, int) or not isinstance(passed, int):
            return f"{split_name.upper()}_COUNTS_INVALID"
        if total < minimum_cases:
            return f"{split_name.upper()}_CASES_BELOW_{minimum_cases}"
        if passed != total:
            return f"{split_name.upper()}_PARTIAL"
    oracle = _oracle_class(row)
    if oracle == "UNCLASSIFIED":
        return "ORACLE_PROVENANCE_UNCLASSIFIED"
    return None


def _decorate(row: dict[str, Any], source_label: str, oracle_class: str, minimum_cases: int) -> dict[str, Any]:
    decorated = copy.deepcopy(row)
    meta = decorated.setdefault("artifact_meta", {})
    meta["quality_tier"] = QUALITY_TIER
    meta["quality_gate"] = {
        "version": QUALITY_TIER,
        "feedback_min_cases": minimum_cases,
        "admission_min_cases": minimum_cases,
        "all_cases_must_pass": True,
        "repair_pair_required": True,
    }
    meta["oracle_class"] = oracle_class
    meta["source_corpus"] = source_label
    return decorated


def _record_id_for(row: dict[str, Any]) -> str:
    return sha256_bytes(canonical_json({
        "artifact": row["source"]["artifact_sha256"],
        "execution": row["execution"],
        "text": row["text"],
    }))


def _refresh_record_id(row: dict[str, Any]) -> None:
    """Bind the identity to the final execution evidence and training text.

    Older shadow materializers added oracle metadata after building the record,
    so their stored IDs describe the pre-metadata execution object.  The final
    corpus repairs that legacy inconsistency before duplicate checks.
    """
    row["record_id"] = _record_id_for(row)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    )
    path.write_text(payload, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", nargs="+", type=Path,
        default=[
            DEFAULT_DIR / "PQR-Train.ready.with-repairs.jsonl",
            DEFAULT_DIR / "PQR-Train.taco.shadow.with-repairs.v2.jsonl",
            DEFAULT_DIR / "PQR-Train.taco.hard.shadow.with-repairs.v2.jsonl",
            DEFAULT_DIR / "PQR-Train.taco.mixed.shadow.with-repairs.v2.jsonl",
        ],
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR / "PQR-Train.production.execution-gated.v2.jsonl")
    parser.add_argument("--independent-output", type=Path, default=DEFAULT_DIR / "PQR-Train.production.independent.v2.jsonl")
    parser.add_argument("--receipt", type=Path, default=DEFAULT_DIR / "PQR_PRODUCTION_EXECUTION_GATED_V2_RECEIPT.json")
    parser.add_argument("--minimum-cases", type=int, default=4)
    args = parser.parse_args()
    if args.minimum_cases < 1:
        raise SystemExit("--minimum-cases must be positive")

    schema = json.loads((ROOT / "configs" / "pqr_training_record.schema.json").read_text(encoding="utf-8"))
    candidates: list[tuple[int, str, dict[str, Any]]] = []
    rejected: Counter[str] = Counter()
    input_counts: dict[str, int] = {}
    for priority, path in enumerate(args.input):
        rows = _load_jsonl(path)
        input_counts[str(path.resolve())] = len(rows)
        source_label = path.name
        for row in rows:
            reason = _gate_reason(row, schema, args.minimum_cases)
            if reason:
                rejected[reason] += 1
                continue
            candidates.append((priority, source_label, row))

    by_problem_target: dict[tuple[str, str], list[tuple[int, str, dict[str, Any]]]] = defaultdict(list)
    for candidate in candidates:
        row = candidate[2]
        key = (str(row["problem_id"]), str(row["artifact_meta"]["target_outcome_class"]))
        by_problem_target[key].append(candidate)

    selected: list[tuple[int, str, dict[str, Any]]] = []
    duplicate_groups = 0
    for key, group in sorted(by_problem_target.items()):
        group.sort(key=lambda item: (item[0], item[2].get("record_id", "")))
        selected.append(group[0])
        if len(group) > 1:
            duplicate_groups += 1
            rejected["DUPLICATE_PROBLEM_TARGET"] += len(group) - 1

    selected_by_problem: dict[str, dict[str, tuple[int, str, dict[str, Any]]]] = defaultdict(dict)
    for candidate in selected:
        row = candidate[2]
        selected_by_problem[str(row["problem_id"])][str(row["artifact_meta"]["target_outcome_class"])] = candidate

    complete: list[tuple[int, str, dict[str, Any]]] = []
    for problem_id, targets in sorted(selected_by_problem.items()):
        if set(targets) != {"PASS_FIRST_TRY", "PASS_AFTER_REPAIR"}:
            rejected["INCOMPLETE_REPAIR_PAIR"] += len(targets)
            continue
        complete.extend(targets[target] for target in ("PASS_FIRST_TRY", "PASS_AFTER_REPAIR"))

    seen_record_ids: set[str] = set()
    seen_artifact_ids: set[str] = set()
    final_rows: list[dict[str, Any]] = []
    record_id_rewrites = 0
    for priority, source_label, row in complete:
        record_id = row.get("record_id")
        artifact_id = row.get("artifact_id")
        if record_id in seen_record_ids:
            rejected["DUPLICATE_RECORD_ID"] += 1
            continue
        if artifact_id in seen_artifact_ids:
            rejected["DUPLICATE_ARTIFACT_ID"] += 1
            continue
        decorated = _decorate(row, source_label, _oracle_class(row), args.minimum_cases)
        old_record_id = decorated.get("record_id")
        _refresh_record_id(decorated)
        record_id_rewrites += old_record_id != decorated["record_id"]
        record_id = decorated["record_id"]
        if record_id in seen_record_ids:
            rejected["DUPLICATE_RECORD_ID"] += 1
            continue
        seen_record_ids.add(record_id)
        seen_artifact_ids.add(artifact_id)
        final_rows.append(decorated)

    final_rows.sort(key=lambda row: (row["problem_id"], row["artifact_meta"]["target_outcome_class"], row["record_id"]))
    independent_rows = [row for row in final_rows if row["artifact_meta"]["oracle_class"] == "INDEPENDENT"]
    _write_jsonl(args.output, final_rows)
    _write_jsonl(args.independent_output, independent_rows)

    source_counts = Counter(row["artifact_meta"]["source_corpus"] for row in final_rows)
    oracle_counts = Counter(row["artifact_meta"]["oracle_class"] for row in final_rows)
    target_counts = Counter(row["artifact_meta"]["target_outcome_class"] for row in final_rows)
    problem_ids = {row["problem_id"] for row in final_rows}
    report = {
        "schema_version": "pqode.egcp.production_gate/2.0",
        "quality_tier": QUALITY_TIER,
        "policy": {
            "same_gate_for_all_records": True,
            "minimum_feedback_cases": args.minimum_cases,
            "minimum_admission_cases": args.minimum_cases,
            "all_cases_must_pass": True,
            "requires_first_try_and_repair_pair": True,
            "shadow_is_not_upgraded_to_independent": True,
        },
        "inputs": [{"path": str(path.resolve()), "sha256": _sha256_file(path), "records": input_counts[str(path.resolve())]} for path in args.input],
        "counts": {
            "input_records": sum(input_counts.values()),
            "gate_candidates": len(candidates),
            "production_records": len(final_rows),
            "production_unique_problems": len(problem_ids),
            "independent_records": len(independent_rows),
            "independent_unique_problems": len({row["problem_id"] for row in independent_rows}),
            "duplicate_problem_target_groups": duplicate_groups,
            "record_id_rewrites": record_id_rewrites,
            "rejected": sum(rejected.values()),
        },
        "target_outcomes": dict(target_counts),
        "oracle_classes": dict(oracle_counts),
        "source_corpora": dict(source_counts),
        "rejected_reasons": dict(rejected),
        "checks": {
            "all_same_quality_tier": len({row["artifact_meta"]["quality_tier"] for row in final_rows}) <= 1,
            "all_schema_valid": all(_gate_reason(row, schema, args.minimum_cases) is None for row in final_rows),
            "all_problem_pairs_complete": len(final_rows) == 2 * len(problem_ids),
            "unique_record_ids": len(seen_record_ids) == len(final_rows),
            "record_id_integrity": all(row["record_id"] == _record_id_for(row) for row in final_rows),
            "unique_artifact_ids": len(seen_artifact_ids) == len(final_rows),
            "production_ready": bool(final_rows) and len(final_rows) == 2 * len(problem_ids),
        },
        "output": {
            "path": str(args.output.resolve()),
            "sha256": _sha256_file(args.output),
            "independent_path": str(args.independent_output.resolve()),
            "independent_sha256": _sha256_file(args.independent_output),
        },
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"production_ready": report["checks"]["production_ready"], "counts": report["counts"], "oracle_classes": report["oracle_classes"], "rejected_reasons": report["rejected_reasons"]}, ensure_ascii=False, sort_keys=True))
    print(f"output={args.output.resolve()}")
    print(f"independent_output={args.independent_output.resolve()}")
    print(f"receipt={args.receipt.resolve()}")
    return 0 if report["checks"]["production_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
