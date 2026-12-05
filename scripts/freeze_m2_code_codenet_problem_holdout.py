"""Freeze a deterministic, problem-grouped CodeNet holdout from verified artifacts.

This script does not extract or create training views. It streams the verified
archive, groups every problem-identifiable regular member, applies the frozen
protected-evaluation fingerprints before partitioning, and writes a manifest
that can be consumed by a later CodeNet materializer.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.contamination import ProtectedEvalRegistry
from data_pipeline.normalization import normalize_code, normalize_math, normalize_text


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
SOURCE_MANIFEST = REPO_ROOT / "configs/m17_acquisition_manifests/code_project_codenet_source_manifest.json"
PROTECTED_REGISTRY = REPO_ROOT / "configs/protected_eval_registry.yaml"
POLICY_PATH = REPO_ROOT / "configs/m2_code_codenet_admission_policy_v1.json"
OUTPUT_MANIFEST_REL = Path("manifests/m2_code_codenet_problem_holdout_v1.jsonl")
OUTPUT_SUMMARY_REL = Path("manifests/m2_code_codenet_problem_holdout_summary.json")
OUTPUT_PROTOCOL_REL = Path("manifests/m2_code_codenet_problem_holdout_v1.json")

PROTOCOL_VERSION = "m2-code-codenet-problem-holdout-v1"
FROZEN_SOURCE_REVISION = "69f2f118f3f8e92e1a748b6dc6e7719efbab35e1"
TRAIN_THRESHOLD = 9000
MODULUS = 10000
PROBLEM_RE = re.compile(r"/(p\d{5})(?=[/.-]|$)", re.IGNORECASE)


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def problem_ids(path: str) -> list[str]:
    return sorted({match.group(1).lower() for match in PROBLEM_RE.finditer("/" + path)})


def manifest_type(info: tarfile.TarInfo) -> str:
    if info.isfile():
        return "file"
    if info.isdir():
        return "directory"
    if info.issym() or info.islnk():
        return "link"
    return "other"


def protected_hash_matches(registry: ProtectedEvalRegistry, value: str, kind: str) -> set[str]:
    matches: set[str] = set()
    direct = registry.exact_hashes if kind == "exact" else registry.normalized_hashes
    if value in direct:
        matches.add(f"unknown:{kind}")
    blooms = registry.exact_blooms if kind == "exact" else registry.normalized_blooms
    for benchmark, (bloom, _tag) in blooms.items():
        if value in bloom:
            matches.add(f"{benchmark}:{kind}")
    return matches


def protected_content_matches(
    registry: ProtectedEvalRegistry,
    path: str,
    payload: bytes,
    raw_sha256: str,
) -> set[str]:
    matches = protected_hash_matches(registry, raw_sha256, "exact")
    text = payload.decode("utf-8", errors="strict")
    lower = path.lower()
    if "/data/" in lower:
        results = (normalize_code(text),)
    elif "/problem_descriptions/" in lower:
        results = (normalize_text(text), normalize_math(text))
    else:
        results = (normalize_text(text),)
    for result in results:
        matches.update(protected_hash_matches(registry, result.normalized_hash, "normalized"))
        matches.update(
            protected_hash_matches(registry, sha256_bytes(result.detection.encode("utf-8")), "normalized")
        )
    return matches


def ranking(protocol_version: str, source_revision: str, problem_id: str) -> tuple[str, int]:
    key = "\0".join((protocol_version, source_revision, problem_id)).encode("utf-8")
    digest = hashlib.sha256(key).hexdigest()
    rank = int(digest, 16) % MODULUS
    return digest, rank


def iter_jsonl_gz(path: Path) -> Iterable[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for line in handle:
            yield json.loads(line)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    artifact = source["artifact"]
    archive = Path(artifact["archive"])
    member_manifest = Path(artifact["manifest"])
    if sha256_file(archive) != artifact["archive_sha256"]:
        raise RuntimeError("archive SHA-256 mismatch; refusing to freeze holdout")
    if sha256_file(member_manifest) != artifact["manifest_sha256"]:
        raise RuntimeError("member manifest SHA-256 mismatch; refusing to freeze holdout")
    registry = ProtectedEvalRegistry.from_yaml(PROTECTED_REGISTRY)

    groups: dict[str, dict[str, Any]] = {}
    counters = Counter()
    unresolved: list[dict[str, Any]] = []
    manifest_path = root / OUTPUT_MANIFEST_REL
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    source_revision = FROZEN_SOURCE_REVISION
    member_iter = iter_jsonl_gz(member_manifest)

    with tarfile.open(archive, mode="r|gz") as tar:
        for archive_index, info in enumerate(tar):
            try:
                expected = next(member_iter)
            except StopIteration as exc:
                raise RuntimeError("archive has more members than frozen member manifest") from exc
            path = info.name
            observed_type = manifest_type(info)
            if expected.get("path") != path or expected.get("type") != observed_type:
                raise RuntimeError(
                    f"archive/member manifest order mismatch at {archive_index}: "
                    f"{path!r} vs {expected.get('path')!r}"
                )
            counters["archive_members_seen"] += 1
            ids = problem_ids(path)
            if len(ids) > 1:
                unresolved.append({"path": path, "reason": "multiple_problem_ids_in_path", "problem_ids": ids})
                ids = []
            if observed_type != "file" or not ids:
                counters["unassigned_members"] += 1
                continue
            problem_id = ids[0]
            group = groups.setdefault(
                problem_id,
                {
                    "problem_id": problem_id,
                    "member_count": 0,
                    "group_raw_bytes": 0,
                    "group_digest": hashlib.sha256(),
                    "protected_matches": set(),
                    "content_scan_files": 0,
                    "decode_failures": [],
                },
            )
            handle = tar.extractfile(info)
            if handle is None:
                unresolved.append({"path": path, "reason": "regular_file_payload_unreadable"})
                continue
            payload = handle.read()
            observed_sha = sha256_bytes(payload)
            if observed_sha != expected.get("sha256"):
                unresolved.append({"path": path, "reason": "member_sha256_mismatch"})
            if len(payload) != int(expected.get("size", -1)):
                unresolved.append({"path": path, "reason": "member_size_mismatch"})
            group["member_count"] += 1
            group["group_raw_bytes"] += len(payload)
            group["group_digest"].update(
                f"{path}\0{len(payload)}\0{observed_sha}\0{observed_type}\n".encode("utf-8")
            )
            group["content_scan_files"] += 1
            group["protected_matches"].update(
                protected_hash_matches(registry, observed_sha, "exact")
            )
            try:
                group["protected_matches"].update(
                    protected_content_matches(registry, path, payload, observed_sha)
                )
            except UnicodeDecodeError:
                group["decode_failures"].append(path)

    try:
        next(member_iter)
    except StopIteration:
        pass
    else:
        raise RuntimeError("frozen member manifest has more members than archive")

    if counters["archive_members_seen"] != int(artifact["counts"]["members"]):
        raise RuntimeError(
            f"member count mismatch: {counters['archive_members_seen']} != {artifact['counts']['members']}"
        )
    if unresolved:
        status = "BLOCKED_PROTECTED_EVAL_SCAN_UNRESOLVED"
    else:
        status = "FROZEN"

    rows: list[dict[str, Any]] = []
    partition_counts = Counter()
    protected_match_counts = Counter()
    for problem_id in sorted(groups):
        group = groups[problem_id]
        digest = group["group_digest"].hexdigest()
        rank_digest, rank = ranking(PROTOCOL_VERSION, source_revision, problem_id)
        if group["decode_failures"]:
            partition = "BLOCKED_PROTECTED_EVAL_SCAN_UNRESOLVED"
            reason = "one_or_more_problem_members_not_strict_utf8"
        elif group["protected_matches"]:
            partition = "PROTECTED_EVAL_EXCLUDED"
            reason = "protected_eval_fingerprint_match_before_partition"
        elif status != "FROZEN":
            partition = "BLOCKED_PROTECTED_EVAL_SCAN_UNRESOLVED"
            reason = "global_scan_unresolved_before_partition"
        else:
            partition = "TRAIN" if rank < TRAIN_THRESHOLD else "HOLDOUT"
            reason = "deterministic_problem_id_hash_threshold"
        row = {
            "schema_version": "m2-code-codenet-problem-holdout-row-v1",
            "protocol_version": PROTOCOL_VERSION,
            "source_id": source["allocation_id"],
            "source_dataset": source["source_dataset"],
            "source_revision": source_revision,
            "physical_artifact_sha256": artifact["archive_sha256"],
            "member_manifest_sha256": artifact["manifest_sha256"],
            "grouping_unit": "problem_id",
            "problem_id": problem_id,
            "partition": partition,
            "partition_reason": reason,
            "rank_sha256": rank_digest,
            "rank_mod_10000": rank,
            "group_member_count": group["member_count"],
            "group_raw_bytes": group["group_raw_bytes"],
            "group_digest": digest,
            "protected_eval_matches": sorted(group["protected_matches"]),
            "content_scan_files": group["content_scan_files"],
            "read_errors": sorted(group["decode_failures"]),
        }
        rows.append(row)
        partition_counts[partition] += 1
        for match in group["protected_matches"]:
            protected_match_counts[match] += 1

    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    manifest_sha = sha256_file(manifest_path)
    summary = {
        "schema_version": "m2-code-codenet-problem-holdout-summary-v1",
        "generated_at": now(),
        "status": status,
        "protocol_version": PROTOCOL_VERSION,
        "source_id": source["allocation_id"],
        "source_revision": source_revision,
        "physical_artifact_sha256": artifact["archive_sha256"],
        "member_manifest_sha256": artifact["manifest_sha256"],
        "holdout_manifest_sha256": manifest_sha,
        "grouping_unit": "problem_id",
        "partition_thresholds": {"train_mod_10000_lt": TRAIN_THRESHOLD, "holdout_mod_10000_gte": TRAIN_THRESHOLD},
        "problem_groups": len(rows),
        "partition_counts": dict(sorted(partition_counts.items())),
        "partition_raw_bytes": {
            partition: sum(row["group_raw_bytes"] for row in rows if row["partition"] == partition)
            for partition in sorted(partition_counts)
        },
        "member_counts": {
            "archive_members_seen": counters["archive_members_seen"],
            "problem_group_regular_members": sum(row["group_member_count"] for row in rows),
            "unassigned_members": counters["unassigned_members"],
        },
        "protected_eval_exclusion": {
            "registry_path": str(PROTECTED_REGISTRY.resolve()),
            "method": "member_raw_sha256_plus_normalized_code_text_math_bloom_scan",
            "scan_complete": not unresolved and all(not row["read_errors"] for row in rows),
            "matches_by_benchmark": dict(sorted(protected_match_counts.items())),
        },
        "unresolved_count": len(unresolved),
        "unresolved_samples": unresolved[:50],
        "training_view_created": False,
        "training_admission": "NOT_STARTED",
        "raw_mutation": 0,
        "manifest_path": str(manifest_path.resolve()),
        "next_gate": "freeze/read-contract for CodeNet train view, then materialize only TRAIN groups and rerun admission" if status == "FROZEN" else "resolve all scan errors before freezing any partition",
    }
    summary_path = root / OUTPUT_SUMMARY_REL
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    protocol = {
        "schema_version": "m2-code-codenet-problem-holdout-protocol-v1",
        "protocol_version": PROTOCOL_VERSION,
        "status": status,
        "source_id": source["allocation_id"],
        "source_dataset": source["source_dataset"],
        "source_revision": source_revision,
        "physical_artifact_sha256": artifact["archive_sha256"],
        "member_manifest_sha256": artifact["manifest_sha256"],
        "grouping_unit": "problem_id",
        "ranking_algorithm": "int(SHA256(protocol_version || NUL || source_revision || NUL || problem_id), 16) mod 10000",
        "partition_thresholds": {"TRAIN": "rank_mod_10000 < 9000", "HOLDOUT": "rank_mod_10000 >= 9000"},
        "protected_eval_exclusion_before_partition": True,
        "protected_eval_exclusion_method": "member_raw_sha256_plus_normalized_code_text_math_bloom_scan",
        "protected_eval_excluded_partition": "PROTECTED_EVAL_EXCLUDED",
        "no_problem_cross_split": True,
        "manifest_sha256": manifest_sha,
        "manifest_path": str(manifest_path.resolve()),
        "summary_path": str(summary_path.resolve()),
        "training_view_created": False,
        "training_mixture_created": False,
    }
    protocol_path = root / OUTPUT_PROTOCOL_REL
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if status == "FROZEN" else 2


if __name__ == "__main__":
    raise SystemExit(main())
