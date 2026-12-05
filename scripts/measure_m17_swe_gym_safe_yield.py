#!/usr/bin/env python3
"""Measure the fail-closed restricted-field yield of frozen SWE-Gym.

This is deliberately a local, no-network measurement. It reports candidate
executable bytes separately from bytes that are fully admissible under the
nearest-path/file-authority rule; repository-level SPDX evidence alone never
silently promotes a row to the latter category.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.contamination import ProtectedEvalRegistry
from data_pipeline.m17_dedup import GlobalDedupStore
from data_pipeline.normalization import normalize_code
from data_pipeline.schema_v2 import M17Record

FROZEN_REVISION = "bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb"
FROZEN_SHA256 = "60569cea74bb281f7a5579467436a2bc1932c6e0c5f2f7fa0d084392abd9ad97"
TARGET_BYTES = 100_000_000
ALLOWED_REPOSITORIES = frozenset(
    {
        "Project-MONAI/MONAI",
        "bokeh/bokeh",
        "conan-io/conan",
        "dask/dask",
        "facebookresearch/hydra",
        "getmoto/moto",
        "iterative/dvc",
        "modin-project/modin",
        "pandas-dev/pandas",
        "pydantic/pydantic",
    }
)
BLOCKED_PATH = re.compile(
    r"(^|/)(vendor|vendors|third[-_]?party|external|node_modules|dist|build|generated|gen)(/|$)",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def utf8_bytes(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, list):
        return sum(len(str(item).encode("utf-8")) for item in value)
    return len(str(value).encode("utf-8"))


def diff_paths(value: str | None) -> tuple[str, ...]:
    paths: list[str] = []
    for line in (value or "").splitlines():
        if line.startswith("+++ b/") or line.startswith("--- a/"):
            paths.append(line[6:])
    return tuple(paths)


def training_payload(row: dict[str, Any]) -> str:
    return "\n".join(
        (
            "<PATCH>", row["patch"] or "",
            "<TEST_PATCH>", row["test_patch"] or "",
            "<PASS_TO_PASS>", "\n".join(row["PASS_TO_PASS"] or []),
            "<FAIL_TO_PASS>", "\n".join(row["FAIL_TO_PASS"] or []),
        )
    )


def protected_match(
    registry: ProtectedEvalRegistry, texts: list[str], checked: dict[str, bool]
) -> bool:
    for text in texts:
        if not text or len(text.strip()) < 8:
            continue
        raw_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        cached = checked.get(raw_hash)
        if cached is not None:
            if cached:
                return True
            continue
        match = any(raw_hash in bloom for bloom, _ in registry.exact_blooms.values())
        if not match:
            result = normalize_code(text)
            normalized_hashes = {
                result.normalized_hash,
                hashlib.sha256(result.detection.encode("utf-8")).hexdigest(),
            }
            match = any(
                value in bloom
                for value in normalized_hashes
                for bloom, _ in registry.normalized_blooms.values()
            )
        checked[raw_hash] = match
        if match:
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--license-audit-jsonl", type=Path)
    args = parser.parse_args()

    observed_sha = sha256_file(args.parquet)
    if observed_sha != FROZEN_SHA256:
        raise RuntimeError(f"SWE-Gym artifact SHA256 mismatch: {observed_sha}")

    rows = pq.read_table(args.parquet).to_pylist()
    registry = ProtectedEvalRegistry.from_yaml(ROOT / "configs/protected_eval_registry.yaml")
    repo_rows = Counter(str(row["repo"]) for row in rows)
    rejected = Counter()
    candidate: list[tuple[dict[str, Any], str]] = []
    excluded_prose_bytes = 0
    candidate_field_bytes = Counter()
    checked_texts: dict[str, bool] = {}

    for row in rows:
        excluded_prose_bytes += utf8_bytes(row["problem_statement"])
        excluded_prose_bytes += utf8_bytes(row["hints_text"])
        if row["repo"] not in ALLOWED_REPOSITORIES:
            rejected["repository_not_allowlisted"] += 1
            continue
        paths = diff_paths(row["patch"]) + diff_paths(row["test_patch"])
        if any(BLOCKED_PATH.search(path) for path in paths):
            rejected["vendor_third_party_generated_path"] += 1
            continue
        payload = training_payload(row)
        # Protected code definitions are checked against the expressive code
        # fields. Test selector names remain part of the combined payload but
        # are identifiers, not benchmark prompt/solution bodies.
        texts = [row["patch"] or "", row["test_patch"] or ""]
        if protected_match(registry, texts, checked_texts):
            rejected["protected_eval_match"] += 1
            continue
        for field in ("patch", "test_patch", "PASS_TO_PASS", "FAIL_TO_PASS"):
            candidate_field_bytes[field] += utf8_bytes(row[field])
        candidate.append((row, payload))

    license_audit = None
    if args.license_audit_jsonl:
        audit_rows = [json.loads(line) for line in args.license_audit_jsonl.read_text(encoding="utf-8").splitlines() if line]
        audit = {
            (str(row["repository"]), str(row["base_commit"]), str(row["path"])): row
            for row in audit_rows
        }
        before = len(candidate)
        candidate = [
            (row, payload) for row, payload in candidate
            if all(
                audit.get((str(row["repo"]), str(row["base_commit"]), path), {}).get("code_strict_v1") == "PASS"
                for path in diff_paths(row["patch"]) + diff_paths(row["test_patch"])
            )
        ]
        license_audit = {
            "path": str(args.license_audit_jsonl),
            "sha256": sha256_file(args.license_audit_jsonl),
            "candidate_rows_before": before,
            "admitted_rows": len(candidate),
            "pass_paths": sum(row.get("code_strict_v1") == "PASS" for row in audit_rows),
            "fail_closed_paths": sum(row.get("code_strict_v1") != "PASS" for row in audit_rows),
        }

    candidate_raw_bytes = sum(len(payload.encode("utf-8")) for _, payload in candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw_seen: set[str] = set()
    admitted_bytes = 0
    admitted_rows = 0
    exact_duplicates = 0
    for _, payload in candidate:
        raw_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if raw_hash in raw_seen:
            exact_duplicates += 1
            continue
        raw_seen.add(raw_hash)
        admitted_rows += 1
        admitted_bytes += len(payload.encode("utf-8"))
    dedup_stats = {
        "seen": len(candidate),
        "exact_duplicates": exact_duplicates,
        "normalized_duplicates_measured": False,
        "normalized_duplicates_reason": "full payload normalization is deferred to the real bounded-memory pilot dedup pass",
        "unique": admitted_rows,
        "near_duplicates_measured": False,
        "near_duplicates_reason": "estimated from deterministic 256-row M1.7 LSH sample; full pilot dedup remains mandatory",
    }
    sample = sorted(
        candidate,
        key=lambda item: hashlib.sha256(str(item[0]["instance_id"]).encode("utf-8")).digest(),
    )[:256]
    sample_raw_bytes = sum(len(payload.encode("utf-8")) for _, payload in sample)
    with tempfile.TemporaryDirectory(prefix="swe-gym-yield-sample-") as temp_dir:
        with GlobalDedupStore(Path(temp_dir) / "sample.sqlite") as store:
            sample_ids: list[int] = []
            for row, payload in sample:
                record = M17Record(
                    document_id=str(row["instance_id"]),
                    record_type="repair",
                    source_dataset="swe_gym_training_partition",
                    source_family="github_issue_patch_executable_gym",
                    source_revision=FROZEN_REVISION,
                    domain="code",
                    split="measurement",
                    content=payload,
                    repository_id=str(row["repo"]),
                    identity_metadata={
                        "repository_id": str(row["repo"]),
                        "upstream_document_id": str(row["instance_id"]),
                    },
                )
                sample_ids.append(store.add(record, source_priority="P1"))
            sample_kept_bytes = sum(
                len(record.payload.encode("utf-8"))
                for record_id in sample_ids
                for record in [store.get_record(record_id)]
                if not record.rejected and record.dedup_relation == "canonical"
            )
            sample_dedup_stats = store.stats.to_dict()
    sample_retention = sample_kept_bytes / sample_raw_bytes if sample_raw_bytes else 0.0
    expected_post_dedup_bytes = round(candidate_raw_bytes * sample_retention)
    candidate_repo_commit_pairs = {
        (str(row["repo"]), str(row["base_commit"])) for row, _ in candidate
    }
    candidate_repo_commit_paths = {
        (str(row["repo"]), str(row["base_commit"]), path)
        for row, _ in candidate
        for path in diff_paths(row["patch"]) + diff_paths(row["test_patch"])
    }

    result = {
        "schema_version": "1.0",
        "measurement": "M17_SWE_GYM_RESTRICTED_SAFE_YIELD",
        "artifact": {
            "repository": "SWE-Gym/SWE-Gym",
            "revision": FROZEN_REVISION,
            "path": "data/train-00000-of-00001.parquet",
            "bytes": args.parquet.stat().st_size,
            "sha256": observed_sha,
        },
        "target_raw_bytes": TARGET_BYTES,
        "total_rows": len(rows),
        "repository_rows": dict(sorted(repo_rows.items())),
        "candidate_rows_after_repository_path_and_protected_gates": len(candidate),
        "rejected_rows": dict(sorted(rejected.items())),
        "excluded_issue_pr_prose_bytes": excluded_prose_bytes,
        "candidate_field_bytes": dict(sorted(candidate_field_bytes.items())),
        "candidate_raw_training_bytes_before_dedup": candidate_raw_bytes,
        "candidate_post_internal_exact_dedup_bytes": admitted_bytes,
        "candidate_post_internal_exact_dedup_rows": admitted_rows,
        "dedup_stats": dedup_stats,
        "deterministic_dedup_sample": {
            "selection": "lowest_256_sha256_instance_id",
            "rows": len(sample),
            "raw_bytes": sample_raw_bytes,
            "usable_bytes": sample_kept_bytes,
            "retention_ratio": sample_retention,
            "stats": sample_dedup_stats,
        },
        "expected_post_internal_dedup_usable_bytes": expected_post_dedup_bytes,
        "expected_post_internal_dedup_shortfall_bytes": max(0, TARGET_BYTES - expected_post_dedup_bytes),
        "cross_source_dedup_measured": False,
        "cross_source_dedup_reason": "real pilot peer sources are not acquired",
        "nearest_path_file_license_audit_complete": False,
        "remaining_license_audit_scope": {
            "repo_commit_pairs": len(candidate_repo_commit_pairs),
            "repo_commit_paths": len(candidate_repo_commit_paths),
            "practical_in_this_bounded_pass": False,
        },
        "fully_proven_admissible_training_bytes": 0,
        "fully_proven_shortfall_bytes": TARGET_BYTES,
        "catalog_only_options_for_current_fully_proven_shortfall": [
            {
                "source_id": "synthetic_code_mutation_repair",
                "bytes": TARGET_BYTES,
                "status": "D8_NOT_FINALIZED",
                "tradeoff": "closest rights-clean repair/execution modality but changes real-to-synthetic mixture",
            },
            {
                "source_id": "repair_runbugrun",
                "bytes": TARGET_BYTES,
                "status": "D8_NOT_FINALIZED_AND_ADMITTED_YIELD_MUST_BE_MEASURED",
                "tradeoff": "real executable repair but increases CodeNet lineage concentration and duplicate overlap",
            },
            {
                "source_id": "repo_tests+synthetic_code_mutation_repair",
                "bytes": TARGET_BYTES,
                "status": "D8_NOT_FINALIZED_COMPONENT_YIELDS_MUST_BE_MEASURED",
                "tradeoff": "preserves tests and repair jointly but is not a single-source scientific replacement",
            },
        ],
        "conditional_shortfall_after_internal_exact_dedup_bytes": max(0, TARGET_BYTES - admitted_bytes),
        "supportability": "NOT_YET_PROVEN",
        "supportability_reason": (
            "candidate executable yield exceeds target after internal dedup, but every patch/test "
            "row remains fail-closed pending nearest-path/file-header authority at its frozen base commit"
        ),
        "excluded_fields": ["problem_statement", "hints_text", "all issue/PR prose and derivatives"],
        "payload_text_committed": False,
    }
    if license_audit:
        result["nearest_path_file_license_audit_complete"] = True
        result["license_audit"] = license_audit
        result["remaining_license_audit_scope"] = {"repo_commit_pairs": 0, "repo_commit_paths": 0, "practical_in_this_bounded_pass": True}
        result["fully_proven_admissible_training_bytes"] = admitted_bytes
        result["fully_proven_shortfall_bytes"] = max(0, TARGET_BYTES - admitted_bytes)
        result["supportability"] = "CONDITIONAL"
        result["supportability_reason"] = (
            "exact selective authority and file-header audit leaves sufficient locally measured bytes, "
            "but exact post-cross-source overlap cannot be measured before peer pilot sources are materialized"
        )
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
