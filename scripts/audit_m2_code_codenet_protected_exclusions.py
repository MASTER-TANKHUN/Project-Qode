"""Audit the completed CodeNet protected-exclusion output without rescanning raw data.

This consumes only the frozen fingerprint shards, protected registry, and final
problem manifest. It does not change partition assignments or admission state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.contamination import ProtectedEvalRegistry


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
REGISTRY_PATH = REPO_ROOT / "configs/protected_eval_registry.yaml"
REPORT_REL = Path("manifests/m2_codenet_protected_exclusion_audit_v1.json")
WITNESS_REL = Path("manifests/m2_codenet_protected_exclusion_witnesses_v1.jsonl")
FINAL_MANIFEST_REL = Path("manifests/m2_code_codenet_problem_holdout_v1.jsonl")
SCAN_REL = Path("manifests/m2_codenet_protected_scan_v4/protected_scan_report.json")
SHARD_REL = Path("manifests/m2_codenet_protected_scan_v4/shards")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def family_from_tag(tag: str) -> str:
    return str(tag).split("|", 1)[0] or "unknown"


def row_kind(path: str) -> str:
    lowered = path.lower()
    if "/data/" in lowered:
        return "submission_code"
    if "/problem_descriptions/" in lowered:
        return "problem_statement"
    if "/metadata" in lowered:
        return "metadata"
    return "other"


def registry_hits(
    registry: ProtectedEvalRegistry,
    value: str,
    match_kind: str,
) -> list[tuple[str, str]]:
    """Return (protected_family, registry_lookup) without changing matcher semantics."""

    hits: set[tuple[str, str]] = set()
    direct = registry.exact_hashes if match_kind == "exact" else registry.normalized_hashes
    if value in direct:
        hits.add((family_from_tag(direct[value]), "direct"))
    blooms = registry.exact_blooms if match_kind == "exact" else registry.normalized_blooms
    for benchmark, (bloom, _tag) in blooms.items():
        if value in bloom:
            hits.add((str(benchmark), "bloom"))
    return sorted(hits)


def bucket(value: int) -> str:
    if value == 0:
        return "0"
    if value == 1:
        return "1"
    if value <= 5:
        return "2-5"
    if value <= 100:
        return "6-100"
    return ">100"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()

    final_manifest = root / FINAL_MANIFEST_REL
    scan_report_path = root / SCAN_REL
    shards_dir = root / SHARD_REL
    if not final_manifest.exists() or not scan_report_path.exists() or not shards_dir.exists():
        raise RuntimeError("frozen CodeNet audit inputs are incomplete")

    final_rows: dict[str, dict[str, Any]] = {}
    with final_manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            final_rows[str(row["problem_id"])] = row
    excluded = {
        problem_id
        for problem_id, row in final_rows.items()
        if row.get("admission_state") == "EXCLUDED_PROTECTED_EVAL"
    }
    registry = ProtectedEvalRegistry.from_yaml(REGISTRY_PATH)

    problem_rows: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "matched_any_rows": 0,
            "matched_code_submission_rows": 0,
            "matched_code_bytes": 0,
            "matched_statement_rows": 0,
            "matched_metadata_or_other_rows": 0,
            "match_event_count": 0,
            "exact_event_count": 0,
            "normalized_event_count": 0,
            "families": set(),
            "match_types": set(),
            "field_classes": set(),
            "match_rows": [],
        }
    )
    family_problems: dict[str, set[str]] = defaultdict(set)
    field_problems: dict[str, set[str]] = defaultdict(set)
    type_problems: dict[str, set[str]] = defaultdict(set)
    cause_problems: dict[str, set[str]] = defaultdict(set)
    witnesses: dict[str, dict[str, Any]] = {}
    members_scanned = 0
    matched_rows = 0

    fields = (
        ("raw_sha256", "exact", "raw"),
        ("code_normalized_hash", "normalized", "code"),
        ("code_detection_hash", "normalized", "code_detection"),
        ("text_normalized_hash", "normalized", "text"),
        ("text_detection_hash", "normalized", "text_detection"),
        ("math_normalized_hash", "normalized", "math"),
        ("math_detection_hash", "normalized", "math_detection"),
    )
    for shard in sorted(shards_dir.glob("shard-*.jsonl")):
        with shard.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                members_scanned += 1
                problem_id = str(row["problem_id"])
                path = str(row["path"])
                unique_hits: set[tuple[str, str, str, str, str]] = set()
                for field, match_kind, field_class in fields:
                    value = row.get(field)
                    if not value:
                        continue
                    for family, lookup in registry_hits(registry, str(value), match_kind):
                        unique_hits.add((family, match_kind, field, field_class, lookup))
                if not unique_hits:
                    continue
                matched_rows += 1
                stats = problem_rows[problem_id]
                kind = row_kind(path)
                stats["matched_any_rows"] += 1
                if kind == "submission_code":
                    stats["matched_code_submission_rows"] += 1
                    stats["matched_code_bytes"] += int(row.get("size", 0))
                elif kind == "problem_statement":
                    stats["matched_statement_rows"] += 1
                else:
                    stats["matched_metadata_or_other_rows"] += 1
                stats["match_event_count"] += len(unique_hits)
                for family, match_kind, field, field_class, lookup in unique_hits:
                    stats["families"].add(family)
                    stats["match_types"].add(match_kind)
                    stats["field_classes"].add(field_class)
                    family_problems[family].add(problem_id)
                    field_problems[field_class].add(problem_id)
                    type_problems[match_kind].add(problem_id)
                    cause = f"{family}|{match_kind}|{field_class}"
                    cause_problems[cause].add(problem_id)
                    if match_kind == "exact":
                        stats["exact_event_count"] += 1
                    else:
                        stats["normalized_event_count"] += 1
                    witness = {
                        "problem_id": problem_id,
                        "path": path,
                        "size": int(row.get("size", 0)),
                        "raw_sha256": row.get("raw_sha256"),
                        "fingerprint_field": field,
                        "match_kind": match_kind,
                        "field_class": field_class,
                        "protected_family": family,
                        "registry_lookup": lookup,
                    }
                    current = witnesses.get(cause)
                    if current is None or (witness["size"], witness["path"]) < (current["size"], current["path"]):
                        witnesses[cause] = witness

    excluded_stats = {problem_id: problem_rows.get(problem_id, {}) for problem_id in excluded}
    excluded_with_evidence = sum(bool(stats) and stats.get("matched_any_rows", 0) > 0 for stats in excluded_stats.values())
    excluded_without_evidence = sorted(problem_id for problem_id, stats in excluded_stats.items() if not stats or stats.get("matched_any_rows", 0) == 0)
    matched_non_excluded = sorted(problem_id for problem_id in problem_rows if problem_id not in excluded)

    def counts_by_problem_set(source: dict[str, set[str]]) -> dict[str, int]:
        return {key: len(value & excluded) for key, value in sorted(source.items())}

    match_distribution = Counter(
        bucket(int(stats.get("matched_code_submission_rows", 0)))
        for stats in excluded_stats.values()
    )
    any_row_distribution = Counter(
        bucket(int(stats.get("matched_any_rows", 0)))
        for stats in excluded_stats.values()
    )
    exact_only = sum(
        bool(stats.get("exact_event_count")) and not bool(stats.get("normalized_event_count"))
        for stats in excluded_stats.values()
    )
    normalized_only = sum(
        bool(stats.get("normalized_event_count")) and not bool(stats.get("exact_event_count"))
        for stats in excluded_stats.values()
    )
    exact_and_normalized = sum(
        bool(stats.get("exact_event_count")) and bool(stats.get("normalized_event_count"))
        for stats in excluded_stats.values()
    )

    witness_path = root / WITNESS_REL
    with witness_path.open("w", encoding="utf-8", newline="\n") as handle:
        for cause in sorted(witnesses):
            handle.write(json.dumps({"cause": cause, **witnesses[cause]}, ensure_ascii=False, sort_keys=True) + "\n")

    report = {
        "schema_version": "m2-code-codenet-protected-exclusion-audit-v1",
        "generated_at": now(),
        "status": "PASS_TRACEABILITY_AUDIT" if not excluded_without_evidence and not matched_non_excluded else "FAIL_TRACEABILITY_INVARIANT",
        "scientific_admission_gate": "PENDING_SEMANTIC_REVIEW",
        "frozen_input_paths": {
            "final_problem_manifest": str(final_manifest.resolve()),
            "protected_scan_report": str(scan_report_path.resolve()),
            "fingerprint_shards": str(shards_dir.resolve()),
            "protected_registry": str(REGISTRY_PATH.resolve()),
        },
        "frozen_input_hashes": {
            "final_problem_manifest_sha256": sha256_file(final_manifest),
            "protected_registry_sha256": sha256_file(REGISTRY_PATH),
            "fingerprint_shard_count": len(list(shards_dir.glob("shard-*.jsonl"))),
        },
        "population": {
            "total_problem_groups": len(final_rows),
            "protected_excluded_problem_groups": len(excluded),
            "excluded_fraction": len(excluded) / len(final_rows) if final_rows else 0.0,
            "members_scanned": members_scanned,
            "matched_rows_any_field": matched_rows,
        },
        "traceability_invariants": {
            "every_excluded_problem_has_match_evidence": not excluded_without_evidence,
            "no_non_excluded_problem_has_match_evidence": not matched_non_excluded,
            "excluded_with_evidence": excluded_with_evidence,
            "excluded_without_evidence": excluded_without_evidence,
            "matched_non_excluded_problem_ids": matched_non_excluded,
        },
        "excluded_problem_match_count_distribution": {
            "matching_code_submissions": dict(sorted(match_distribution.items())),
            "matching_any_members": dict(sorted(any_row_distribution.items())),
        },
        "excluded_problem_match_type_distribution": {
            "exact_only": exact_only,
            "normalized_only": normalized_only,
            "exact_and_normalized": exact_and_normalized,
        },
        "excluded_problem_count_by_protected_family": counts_by_problem_set(family_problems),
        "excluded_problem_count_by_field_class": counts_by_problem_set(field_problems),
        "excluded_problem_count_by_match_type": counts_by_problem_set(type_problems),
        "excluded_problem_count_by_cause": [
            {"cause": cause, "excluded_problem_count": len(problem_ids & excluded)}
            for cause, problem_ids in sorted(cause_problems.items(), key=lambda item: (-len(item[1] & excluded), item[0]))
        ],
        "matching_rows": {
            "by_protected_family": {key: len(value) for key, value in sorted(family_problems.items())},
            "by_field_class": {key: len(value) for key, value in sorted(field_problems.items())},
            "by_match_type": {key: len(value) for key, value in sorted(type_problems.items())},
        },
        "representative_smallest_witnesses_path": str(witness_path.resolve()),
        "representative_smallest_witnesses": [
            {"cause": cause, **witnesses[cause]}
            for cause in sorted(witnesses, key=lambda key: (witnesses[key]["size"], key))[:100]
        ],
        "next_gate": "review protected-family and normalization distributions; if semantically accepted, freeze Gate-D read contract before supply measurement or materialization",
        "manifests_mutated": False,
        "training_view_created": False,
    }
    output_path = root / REPORT_REL
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS_TRACEABILITY_AUDIT" else 1


if __name__ == "__main__":
    raise SystemExit(main())
