"""Audit degenerate protected fingerprints in the completed CodeNet scan.

This is a read-only semantic audit.  It consumes the completed fingerprint
shards and the already-generated traceability audit; it never changes the
problem holdout, scan shards, dedup database, or admission manifest.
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
AUDIT_REL = Path("manifests/m2_codenet_protected_exclusion_audit_v1.json")
FINAL_REL = Path("manifests/m2_code_codenet_problem_holdout_v1.jsonl")
SHARDS_REL = Path("manifests/m2_codenet_protected_scan_v4/shards")
OUTPUT_REL = Path("manifests/m2_codenet_protected_semantic_audit_v1.json")
REGISTRY_PATH = REPO_ROOT / "configs/protected_eval_registry.yaml"


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    audit_path = root / AUDIT_REL
    final_path = root / FINAL_REL
    shards_dir = root / SHARDS_REL
    if not audit_path.exists() or not final_path.exists() or not shards_dir.exists():
        raise RuntimeError("completed CodeNet semantic-audit inputs are incomplete")

    prior_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    excluded = {
        str(json.loads(line)["problem_id"])
        for line in final_path.open("r", encoding="utf-8")
        if json.loads(line).get("admission_state") == "EXCLUDED_PROTECTED_EVAL"
    }
    registry = ProtectedEvalRegistry.from_yaml(REGISTRY_PATH)
    empty_blake2b = hashlib.blake2b(b"", digest_size=16).hexdigest()
    empty_detection_sha256 = hashlib.sha256(b"").hexdigest()
    degenerate_values = {empty_blake2b, empty_detection_sha256}
    fields = (
        "code_normalized_hash",
        "code_detection_hash",
        "text_normalized_hash",
        "text_detection_hash",
        "math_normalized_hash",
        "math_detection_hash",
    )

    registry_families: dict[str, list[str]] = {}
    for value_name, value in (
        ("empty_blake2b", empty_blake2b),
        ("empty_detection_sha256", empty_detection_sha256),
    ):
        families = []
        for family, (bloom, _tag) in registry.normalized_blooms.items():
            if value in bloom:
                families.append(str(family))
        registry_families[value_name] = sorted(families)

    problem_ids: set[str] = set()
    field_counts: Counter[str] = Counter()
    path_kind_counts: Counter[str] = Counter()
    size_buckets: Counter[str] = Counter()
    smallest: dict[str, dict[str, Any]] = {}
    rows_with_degenerate = 0
    members_scanned = 0

    for shard in sorted(shards_dir.glob("shard-*.jsonl")):
        with shard.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                members_scanned += 1
                matched_fields = [field for field in fields if row.get(field) in degenerate_values]
                if not matched_fields:
                    continue
                rows_with_degenerate += 1
                problem_id = str(row["problem_id"])
                problem_ids.add(problem_id)
                size = int(row.get("size", 0))
                if size == 0:
                    size_buckets["0"] += 1
                elif size <= 4:
                    size_buckets["1-4"] += 1
                elif size <= 16:
                    size_buckets["5-16"] += 1
                elif size <= 64:
                    size_buckets["17-64"] += 1
                else:
                    size_buckets["65+"] += 1
                kind = "data" if "/data/" in str(row["path"]).lower() else "other"
                path_kind_counts[kind] += 1
                for field in matched_fields:
                    field_counts[field] += 1
                    candidate = {
                        "problem_id": problem_id,
                        "path": str(row["path"]),
                        "size": size,
                        "raw_sha256": row.get("raw_sha256"),
                        "field": field,
                        "value_class": (
                            "empty_blake2b" if row.get(field) == empty_blake2b
                            else "empty_detection_sha256"
                        ),
                    }
                    current = smallest.get(field)
                    if current is None or (size, candidate["path"]) < (current["size"], current["path"]):
                        smallest[field] = candidate

    short_exact_witnesses = [
        witness
        for witness in prior_audit.get("representative_smallest_witnesses", [])
        if witness.get("fingerprint_field") == "raw_sha256" and int(witness.get("size", 0)) <= 16
    ]
    excluded_degenerate = sorted(problem_ids & excluded)
    report = {
        "schema_version": "m2-code-codenet-protected-semantic-audit-v1",
        "generated_at": now(),
        "status": "FAIL_SEMANTIC_AUDIT_DEGENERATE_FINGERPRINTS" if problem_ids else "PASS",
        "scientific_admission_gate": "PENDING_PROTECTED_EXCLUSION_AUDIT",
        "technical_gate": "PASS",
        "frozen_inputs": {
            "traceability_audit": str(audit_path.resolve()),
            "traceability_audit_sha256": sha256_file(audit_path),
            "problem_holdout_manifest": str(final_path.resolve()),
            "problem_holdout_manifest_sha256": sha256_file(final_path),
            "fingerprint_shards": str(shards_dir.resolve()),
            "protected_registry": str(REGISTRY_PATH.resolve()),
            "protected_registry_sha256": sha256_file(REGISTRY_PATH),
        },
        "population": {
            "members_scanned": members_scanned,
            "rows_with_degenerate_normalized_value": rows_with_degenerate,
            "problem_groups_with_degenerate_normalized_value": len(problem_ids),
            "excluded_problem_groups_with_degenerate_normalized_value": len(excluded_degenerate),
            "excluded_fraction_of_4028": len(excluded_degenerate) / 4028,
        },
        "degenerate_values": {
            "empty_blake2b": empty_blake2b,
            "empty_detection_sha256": empty_detection_sha256,
            "normalized_bloom_families": registry_families,
        },
        "degenerate_match_distribution": {
            "by_field": dict(sorted(field_counts.items())),
            "by_path_kind": dict(sorted(path_kind_counts.items())),
            "by_size": dict(sorted(size_buckets.items())),
        },
        "smallest_degenerate_witness_by_field": smallest,
        "short_exact_witnesses_from_traceability_audit": short_exact_witnesses,
        "interpretation": [
            "The empty normalized representations are shared by unrelated protected families.",
            "A zero-byte or comment-only candidate cannot be treated as evidence of benchmark-content overlap.",
            "Short exact strings require field-aware/context-aware adjudication; hash membership alone is insufficient for Gate-D problem exclusion.",
            "This report does not weaken the frozen contamination policy or change any partition/manifest.",
        ],
        "next_gate": "resolve field scope and minimum-content semantics, then rerun only the scientific audit/admission derivation; do not materialize CodeNet until resolved",
        "manifests_mutated": False,
        "training_view_created": False,
    }
    output_path = root / OUTPUT_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
