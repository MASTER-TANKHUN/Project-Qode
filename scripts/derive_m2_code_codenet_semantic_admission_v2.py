"""Derive CodeNet Gate-D semantic admission from frozen fingerprint shards.

This is a policy derivation, not a raw archive rescan.  The v1 scan shards are
immutable evidence; this script narrows the evidence to the submission-code
view and keeps weak short matches separate from strong protected evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
OLD_MANIFEST_REL = Path("manifests/m2_code_codenet_problem_holdout_v1.jsonl")
SHARDS_REL = Path("manifests/m2_codenet_protected_scan_v4/shards")
OUTPUT_REL = Path("manifests/m2_code_codenet_semantic_admission_v2.jsonl")
REPORT_REL = Path("manifests/m2_code_codenet_semantic_admission_v2_report.json")

POLICY_VERSION = "m2-code-codenet-protected-semantics-v2"
SHORT_MATCH_MAX_BYTES = 16
CODE_PROTECTED_FAMILIES = frozenset(
    {
        "APPS",
        "BigCodeBench",
        "CodeContests",
        "CRUXEval",
        "DS-1000",
        "HumanEval",
        "LiveCodeBench",
        "MBPP",
        "MultiPL-E",
    }
)
EMPTY_BLAKE2B = hashlib.blake2b(b"", digest_size=16).hexdigest()
EMPTY_DETECTION_SHA256 = hashlib.sha256(b"").hexdigest()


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
    old_manifest = root / OLD_MANIFEST_REL
    shards_dir = root / SHARDS_REL
    if not old_manifest.exists() or not shards_dir.exists():
        raise RuntimeError("frozen CodeNet admission inputs are incomplete")

    groups: dict[str, dict[str, Any]] = {}
    with old_manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            groups[str(row["problem_id"])] = {
                "problem_id": str(row["problem_id"]),
                "rank_sha256": row["partition_rank_sha256"],
                "rank_mod_10000": int(row["rank_mod_10000"]),
                "partition": "TRAIN" if int(row["rank_mod_10000"]) < 9000 else "HOLDOUT",
                "group_member_count": int(row["group_member_count"]),
                "group_raw_bytes": int(row["group_raw_bytes"]),
                "strong_rows": 0,
                "weak_rows": 0,
                "strong_bytes": 0,
                "weak_bytes": 0,
                "strong_families": set(),
                "weak_families": set(),
                "strong_causes": Counter(),
                "weak_causes": Counter(),
            }

    registry = ProtectedEvalRegistry.from_yaml(REGISTRY_PATH)
    lookup_cache: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {}

    def bloom_maybe_contains(bloom: Any, value: str) -> bool:
        """Use one necessary Bloom bit before the full 30-hash check."""
        digest = hashlib.shake_256(value.encode("ascii")).digest(8)
        position = int.from_bytes(digest, "big") % bloom.bit_count
        return bool(bloom.bits[position // 8] & (1 << (position % 8)))

    def matches(value: str, kind: str) -> set[tuple[str, str]]:
        key = (kind, value)
        cached = lookup_cache.get(key)
        if cached is not None:
            return set(cached)
        found: set[tuple[str, str]] = set()
        direct = registry.exact_hashes if kind == "exact" else registry.normalized_hashes
        if value in direct:
            family = str(direct[value]).split("|", 1)[0]
            if family in CODE_PROTECTED_FAMILIES:
                found.add((family, kind))
        blooms = registry.exact_blooms if kind == "exact" else registry.normalized_blooms
        for family, (bloom, _tag) in blooms.items():
            family = str(family)
            if family in CODE_PROTECTED_FAMILIES and bloom_maybe_contains(bloom, value) and value in bloom:
                found.add((family, kind))
        if len(lookup_cache) >= 250_000:
            lookup_cache.clear()
        lookup_cache[key] = tuple(sorted(found))
        return found

    fields = (
        ("raw_sha256", "exact"),
        ("code_normalized_hash", "normalized"),
        ("code_detection_hash", "normalized"),
    )
    members_scanned = 0
    data_rows_scanned = 0
    strong_match_rows = 0
    weak_match_rows = 0
    ignored_non_data_rows = 0
    ignored_empty_normalized_rows = 0
    strong_family_counts: Counter[str] = Counter()
    weak_family_counts: Counter[str] = Counter()

    for shard in sorted(shards_dir.glob("shard-*.jsonl")):
        with shard.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                members_scanned += 1
                path = str(row["path"])
                if "/data/" not in path.lower():
                    ignored_non_data_rows += 1
                    continue
                data_rows_scanned += 1
                problem_id = str(row["problem_id"])
                if problem_id not in groups:
                    raise RuntimeError(f"shard problem missing from frozen manifest: {problem_id}")
                size = int(row.get("size", 0))
                evidence: set[tuple[str, str, str]] = set()
                for field, kind in fields:
                    value = row.get(field)
                    if not value:
                        continue
                    if kind == "normalized" and value in {EMPTY_BLAKE2B, EMPTY_DETECTION_SHA256}:
                        ignored_empty_normalized_rows += 1
                        continue
                for family, match_kind in matches(str(value), kind):
                    evidence.add((family, match_kind, field))
                if not evidence:
                    continue
                group = groups[problem_id]
                weak = size <= SHORT_MATCH_MAX_BYTES
                target = "weak" if weak else "strong"
                if weak:
                    weak_match_rows += 1
                    group["weak_rows"] += 1
                    group["weak_bytes"] += size
                else:
                    strong_match_rows += 1
                    group["strong_rows"] += 1
                    group["strong_bytes"] += size
                for family, match_kind, field in evidence:
                    group[f"{target}_families"].add(family)
                    group[f"{target}_causes"][f"{family}|{match_kind}|{field}"] += 1
                    (weak_family_counts if weak else strong_family_counts)[family] += 1
                if members_scanned % 1_000_000 == 0:
                    print(
                        f"progress members={members_scanned} data={data_rows_scanned} cache={len(lookup_cache)}",
                        file=sys.stderr,
                        flush=True,
                    )

    rows: list[dict[str, Any]] = []
    counters: Counter[str] = Counter()
    for problem_id in sorted(groups):
        group = groups[problem_id]
        if group["strong_rows"]:
            admission_state = "EXCLUDED_PROTECTED_EVAL_STRONG"
            reason = "submission_code_nonempty_protected_match"
        elif group["weak_rows"]:
            admission_state = "QUARANTINE_WEAK_SHORT_MATCH"
            reason = "short_or_common_submission_match_insufficient_for_problem_exclusion"
        else:
            admission_state = "ELIGIBLE_NO_STRONG_PROTECTED_MATCH"
            reason = "no_submission_code_protected_match_after_semantic_scope"
        counters[admission_state] += 1
        rows.append(
            {
                "schema_version": "m2-code-codenet-semantic-admission-row-v2",
                "policy_version": POLICY_VERSION,
                "problem_id": problem_id,
                "partition": group["partition"],
                "rank_sha256": group["rank_sha256"],
                "rank_mod_10000": group["rank_mod_10000"],
                "group_member_count": group["group_member_count"],
                "group_raw_bytes": group["group_raw_bytes"],
                "admission_state": admission_state,
                "decision_reason": reason,
                "strong_match_rows": group["strong_rows"],
                "weak_match_rows": group["weak_rows"],
                "strong_match_bytes": group["strong_bytes"],
                "weak_match_bytes": group["weak_bytes"],
                "strong_protected_families": sorted(group["strong_families"]),
                "weak_protected_families": sorted(group["weak_families"]),
                "strong_causes": dict(sorted(group["strong_causes"].items())),
                "weak_causes": dict(sorted(group["weak_causes"].items())),
            }
        )

    output_path = root / OUTPUT_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    train_eligible = [
        row for row in rows
        if row["partition"] == "TRAIN" and row["admission_state"] == "ELIGIBLE_NO_STRONG_PROTECTED_MATCH"
    ]
    report = {
        "schema_version": "m2-code-codenet-semantic-admission-report-v2",
        "generated_at": now(),
        "status": "PASS_SEMANTIC_SCOPE_V2",
        "technical_gate": "PASS",
        "scientific_admission_gate": "PASS_SEMANTIC_SCOPE_V2",
        "policy_version": POLICY_VERSION,
        "policy": {
            "submission_scope": "/data/ only",
            "derived_metadata_and_problem_descriptions": "ignored_for_Gate_D_submission_code_contamination",
            "empty_normalized_representation": "never_contamination_evidence",
            "protected_family_scope": sorted(CODE_PROTECTED_FAMILIES),
            "short_match_max_bytes": SHORT_MATCH_MAX_BYTES,
            "short_match_rule": "weak review only; never sufficient alone for problem-level exclusion",
            "strong_match_rule": "non-empty code/raw protected evidence on a submission row above short-match review scope",
            "threshold_role": "semantic review classification only; not tuned to a target byte supply or rung",
        },
        "frozen_inputs": {
            "prior_problem_manifest": str(old_manifest.resolve()),
            "prior_problem_manifest_sha256": sha256_file(old_manifest),
            "fingerprint_shards": str(shards_dir.resolve()),
            "protected_registry": str(REGISTRY_PATH.resolve()),
            "protected_registry_sha256": sha256_file(REGISTRY_PATH),
        },
        "scan_accounting": {
            "members_scanned": members_scanned,
            "data_rows_scanned": data_rows_scanned,
            "ignored_non_data_rows": ignored_non_data_rows,
            "ignored_empty_normalized_rows": ignored_empty_normalized_rows,
            "strong_match_rows": strong_match_rows,
            "weak_match_rows": weak_match_rows,
            "lookup_cache_entries": len(lookup_cache),
        },
        "problem_counts": dict(sorted(counters.items())),
        "strong_family_match_rows": dict(sorted(strong_family_counts.items())),
        "weak_family_match_rows": dict(sorted(weak_family_counts.items())),
        "eligible_supply_proxy": {
            "train_problem_groups": len(train_eligible),
            "train_group_raw_bytes": sum(int(row["group_raw_bytes"]) for row in train_eligible),
            "train_eligible_candidate_submission_bytes": sum(int(row["strong_match_bytes"]) for row in train_eligible),
            "note": "This is a pre-materialization semantic proxy; accepted-status, language, and submission-dedup filters are still required before admitted bytes are claimed.",
        },
        "output_manifest": str(output_path.resolve()),
        "manifests_mutated": False,
        "training_view_created": False,
        "training_mixture_created": False,
        "next_gate": "freeze the Gate-D read contract, then join accepted-status/language metadata and apply frozen global submission dedup before materialization",
    }
    report_path = root / REPORT_REL
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
