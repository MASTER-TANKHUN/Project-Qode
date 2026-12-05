"""Resumable, bounded CodeNet fingerprint scan.

Phase A streams the verified archive and writes append-only fingerprint shards
with checkpointed input identities. Phase B compares those fingerprints with
the frozen protected-evaluation registry and, only after Phase A is complete,
freezes the fixed hash partition plus a separate admission state. No quota
refill or partition reranking is performed.
"""

from __future__ import annotations

import argparse
import gzip
import gc
import hashlib
import json
import os
import re
import sqlite3
import tarfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.contamination import ProtectedEvalRegistry
from data_pipeline.normalization import normalize_code, normalize_math, normalize_text


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
SOURCE_MANIFEST = REPO_ROOT / "configs/m17_acquisition_manifests/code_project_codenet_source_manifest.json"
PROTOCOL_PATH = REPO_ROOT / "configs/m2_code_codenet_problem_holdout_protocol_v1.json"
PROTECTED_REGISTRY = REPO_ROOT / "configs/protected_eval_registry.yaml"
PROBLEM_RE = re.compile(r"/(p\d{5})(?=[/.-]|$)", re.IGNORECASE)
SCAN_PROTOCOL_VERSION = "m2-code-codenet-protected-scan-v4"
CHECKPOINT_PROTOCOL_VERSION = "m2-code-codenet-protected-scan-checkpoint-v1"
FROZEN_SOURCE_REVISION = "69f2f118f3f8e92e1a748b6dc6e7719efbab35e1"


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


def fingerprint_matches(registry: ProtectedEvalRegistry, value: str, kind: str) -> set[str]:
    matches: set[str] = set()
    direct = registry.exact_hashes if kind == "exact" else registry.normalized_hashes
    if value in direct:
        matches.add(f"unknown:{kind}")
    blooms = registry.exact_blooms if kind == "exact" else registry.normalized_blooms
    for benchmark, (bloom, _tag) in blooms.items():
        if value in bloom:
            matches.add(f"{benchmark}:{kind}")
    return matches


def rank(protocol_version: str, source_revision: str, problem_id: str) -> tuple[str, int]:
    payload = "\0".join((protocol_version, source_revision, problem_id)).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return digest, int(digest, 16) % 10000


def validate_fingerprint_shards(base: Path) -> tuple[int, int]:
    """Reject missing, overlapping, or malformed fingerprint shard sequences."""

    shards = sorted((base / "shards").glob("shard-*.jsonl"))
    if not shards:
        raise RuntimeError("fingerprint shards are missing")
    previous_last = -1
    rows = 0
    first_member = None
    last_member = None
    for shard in shards:
        first = None
        last = None
        with shard.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"malformed fingerprint shard: {shard}:{line_number}") from exc
                member_index = int(row["member_index"])
                if first is None:
                    first = member_index
                if last is not None and member_index <= last:
                    raise RuntimeError(f"non-increasing member indexes in {shard}")
                last = member_index
                rows += 1
        if first is None or last is None:
            raise RuntimeError(f"empty fingerprint shard: {shard}")
        if first <= previous_last:
            raise RuntimeError(
                f"overlapping fingerprint shards: {shard} starts at {first}, "
                f"previous shard ends at {previous_last}"
            )
        if first_member is None:
            first_member = first
        previous_last = last
        last_member = last
    assert first_member is not None and last_member is not None
    return rows, last_member


def open_dedup_db(path: Path) -> sqlite3.Connection:
    """Open a disk-backed exact normalized-code index with bounded memory."""

    connection = sqlite3.connect(str(path), timeout=120)
    if path.exists():
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            connection.close()
            raise RuntimeError(f"dedup SQLite integrity check failed: {integrity}")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-131072")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS code_hash_summary (
            code_hash TEXT PRIMARY KEY,
            partition_mask INTEGER NOT NULL,
            occurrence_count INTEGER NOT NULL,
            owner_key TEXT NOT NULL,
            owner_problem_id TEXT NOT NULL,
            owner_path TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS code_hash_summary_duplicate_idx "
        "ON code_hash_summary(occurrence_count, partition_mask)"
    )
    connection.commit()
    return connection


def update_dedup_summary(
    connection: sqlite3.Connection,
    code_hash: str,
    partition_mask: int,
    problem_id: str,
    path: str,
) -> None:
    owner_key = f"{problem_id}\x1f{path}"
    connection.execute(
        """
        INSERT INTO code_hash_summary(
            code_hash, partition_mask, occurrence_count, owner_key,
            owner_problem_id, owner_path
        ) VALUES (?, ?, 1, ?, ?, ?)
        ON CONFLICT(code_hash) DO UPDATE SET
            partition_mask = code_hash_summary.partition_mask | excluded.partition_mask,
            occurrence_count = code_hash_summary.occurrence_count + 1,
            owner_key = CASE
                WHEN excluded.owner_key < code_hash_summary.owner_key
                THEN excluded.owner_key ELSE code_hash_summary.owner_key END,
            owner_problem_id = CASE
                WHEN excluded.owner_key < code_hash_summary.owner_key
                THEN excluded.owner_problem_id ELSE code_hash_summary.owner_problem_id END,
            owner_path = CASE
                WHEN excluded.owner_key < code_hash_summary.owner_key
                THEN excluded.owner_path ELSE code_hash_summary.owner_path END
        """,
        (code_hash, partition_mask, owner_key, problem_id, path),
    )


def load_context(root: Path) -> tuple[dict[str, Any], dict[str, Any], Path, Path, Path]:
    source = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    artifact = source["artifact"]
    archive = Path(artifact["archive"])
    member_manifest = Path(artifact["manifest"])
    base = root / "manifests/m2_codenet_protected_scan_v4"
    return source, protocol, archive, member_manifest, base


def member_type(info: tarfile.TarInfo) -> str:
    if info.isfile():
        return "file"
    if info.isdir():
        return "directory"
    if info.issym() or info.islnk():
        return "link"
    return "other"


def finalize_shard(handle: Any, temp_path: Path, final_path: Path) -> str:
    """Close and durably verify a shard before it becomes checkpoint input."""

    handle.flush()
    file_object = getattr(handle, "fileobj", None)
    if file_object is not None:
        file_object.flush()
        try:
            os.fsync(file_object.fileno())
        except (AttributeError, OSError):
            pass
    handle.close()
    gc.collect()
    for _ in range(20):
        try:
            temp_path.replace(final_path)
            break
        except PermissionError:
            time.sleep(0.1)
    else:
        raise RuntimeError(f"unable to finalize shard after close: {temp_path}")
    with final_path.open("rb") as check:
        if check.read(1) != b"{":
            raise RuntimeError(f"invalid JSONL shard header: {final_path}")
    return sha256_file(final_path)


def phase_a(root: Path, max_members: int | None, checkpoint_every: int,
            verify_archive: bool = True) -> int:
    source, protocol, archive, member_manifest, base = load_context(root)
    artifact = source["artifact"]
    if sha256_file(member_manifest) != artifact["manifest_sha256"]:
        raise RuntimeError("member manifest hash mismatch")
    # The archive hash was previously trusted from the manifest and copied into
    # the resume identity without ever being recomputed from the file. The
    # per-member cross-check would still catch a wrong archive, but only after
    # the run had started, and a failed 8.36 GB download of this same archive
    # already exists beside the good one on this machine. Assert the bytes.
    if verify_archive:
        if archive.stat().st_size != int(artifact["archive_bytes"]):
            raise RuntimeError(
                f"archive size mismatch: {archive.stat().st_size} != "
                f"{artifact['archive_bytes']} for {archive}")
        observed = sha256_file(archive)
        if observed != artifact["archive_sha256"]:
            raise RuntimeError(
                f"archive sha256 mismatch for {archive}: observed {observed}, "
                f"expected {artifact['archive_sha256']}")
    base.mkdir(parents=True, exist_ok=True)
    shards = base / "shards"
    shards.mkdir(exist_ok=True)
    state_path = base / "checkpoint.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    identity = {
        "scan_protocol_version": SCAN_PROTOCOL_VERSION,
        "checkpoint_protocol_version": CHECKPOINT_PROTOCOL_VERSION,
        "physical_artifact_sha256": artifact["archive_sha256"],
        "member_manifest_sha256": artifact["manifest_sha256"],
        "source_revision": FROZEN_SOURCE_REVISION,
        "normalizer_path": str((REPO_ROOT / "data_pipeline/normalization.py").resolve()),
        "normalizer_sha256": sha256_file(REPO_ROOT / "data_pipeline/normalization.py"),
        "protected_registry_sha256": sha256_file(PROTECTED_REGISTRY),
    }
    if state and state.get("identity") != identity:
        raise RuntimeError("checkpoint identity changed; refusing resume")
    next_index = int(state.get("next_member_index", 0))
    shard_index = int(state.get("next_shard_index", 0))
    processed = int(state.get("members_processed", 0))
    grouped = int(state.get("grouped_regular_members", 0))
    checkpoints = int(state.get("checkpoints_written", 0))
    start_index = next_index
    temp_suffix = f"{os.getpid()}"
    current_path = shards / f"shard-{shard_index:06d}.{temp_suffix}.jsonl.tmp"
    current = current_path.open("w", encoding="utf-8", newline="\n")
    shard_members = 0
    member_handle = gzip.open(member_manifest, "rt", encoding="utf-8", newline="")
    member_iter = (json.loads(line) for line in member_handle)
    try:
        with tarfile.open(archive, mode="r|gz") as tar:
            for archive_index, info in enumerate(tar):
                expected = next(member_iter)
                if expected.get("path") != info.name or expected.get("type") != member_type(info):
                    raise RuntimeError(f"archive/member manifest mismatch at member {archive_index}")
                if archive_index < next_index:
                    tar.members.clear()
                    continue
                processed += 1
                next_index = archive_index + 1
                ids = problem_ids(info.name)
                if info.isfile() and len(ids) == 1:
                    handle = tar.extractfile(info)
                    if handle is None:
                        raise RuntimeError(f"unreadable regular member: {info.name}")
                    with handle:
                        payload = handle.read()
                    raw_sha = sha256_bytes(payload)
                    if raw_sha != expected.get("sha256") or len(payload) != int(expected.get("size", -1)):
                        raise RuntimeError(f"member content mismatch: {info.name}")
                    path_lower = info.name.lower()
                    normalized: dict[str, str] = {}
                    text = payload.decode("utf-8", errors="strict")
                    if "/data/" in path_lower:
                        result = normalize_code(text)
                        normalized = {
                            "code_normalized_hash": result.normalized_hash,
                            "code_detection_hash": sha256_bytes(result.detection.encode("utf-8")),
                        }
                    elif "/problem_descriptions/" in path_lower:
                        text_result = normalize_text(text)
                        math_result = normalize_math(text)
                        normalized = {
                            "text_normalized_hash": text_result.normalized_hash,
                            "text_detection_hash": sha256_bytes(text_result.detection.encode("utf-8")),
                            "math_normalized_hash": math_result.normalized_hash,
                            "math_detection_hash": sha256_bytes(math_result.detection.encode("utf-8")),
                        }
                    else:
                        result = normalize_text(text)
                        normalized = {
                            "text_normalized_hash": result.normalized_hash,
                            "text_detection_hash": sha256_bytes(result.detection.encode("utf-8")),
                        }
                    row = {
                        "schema_version": "m2-code-codenet-protected-fingerprint-row-v1",
                        "member_index": archive_index,
                        "problem_id": ids[0],
                        "path": info.name,
                        "size": len(payload),
                        "raw_sha256": raw_sha,
                        **normalized,
                    }
                    current.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    shard_members += 1
                    grouped += 1
                if processed - int(state.get("last_checkpoint_processed", start_index)) >= checkpoint_every:
                    final_shard = shards / f"shard-{shard_index:06d}.jsonl"
                    shard_sha = finalize_shard(current, current_path, final_shard)
                    checkpoints += 1
                    state = {
                        "schema_version": "m2-code-codenet-protected-scan-checkpoint-v1",
                        "status": "PARTIAL",
                        "generated_at": now(),
                        "identity": identity,
                        "next_member_index": next_index,
                        "next_shard_index": shard_index + 1,
                        "members_processed": processed,
                        "grouped_regular_members": grouped,
                        "checkpoints_written": checkpoints,
                        "last_shard": str(final_shard.resolve()),
                        "last_shard_sha256": shard_sha,
                        "last_checkpoint_processed": processed,
                    }
                    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    shard_index += 1
                    current_path = shards / f"shard-{shard_index:06d}.{temp_suffix}.jsonl.tmp"
                    current = current_path.open("w", encoding="utf-8", newline="\n")
                    shard_members = 0
                tar.members.clear()
                if max_members is not None and processed >= max_members:
                    break
    except BaseException:
        if not current.closed:
            current.close()
        raise
    finally:
        member_handle.close()
    complete = max_members is None and next_index >= int(artifact["counts"]["members"])
    if shard_members:
        # Was `.jsonl.gz`, left over from when shards were gzipped. Shards are
        # now plain text, and Phase B globs `shard-*.jsonl` -- so the tail shard,
        # holding every member since the last checkpoint boundary, was written
        # under a name Phase B does not match and was silently dropped from the
        # contamination comparison. Fail-open, in the one check that exists to
        # fail closed: those problems could reach training unscanned while the
        # report still said PASS.
        finalize_shard(current, current_path, shards / f"shard-{shard_index:06d}.jsonl")
        shard_index += 1
    state = {
        "schema_version": "m2-code-codenet-protected-scan-checkpoint-v1",
        "status": "COMPLETE" if complete else "PARTIAL",
        "generated_at": now(),
        "identity": identity,
        "next_member_index": next_index,
        "next_shard_index": shard_index,
        "members_processed": processed,
        "grouped_regular_members": grouped,
        "checkpoints_written": checkpoints,
        "last_checkpoint_processed": processed,
        "resume_test_required": not complete,
        "training_view_created": False,
    }
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if complete else 2


def phase_b(root: Path) -> int:
    source, protocol, archive, member_manifest, base = load_context(root)
    state_path = base / "checkpoint.json"
    if not state_path.exists():
        raise RuntimeError("Phase A checkpoint is missing")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("status") != "COMPLETE":
        report = {"status": "BLOCKED_SCAN_INCOMPLETE", "checkpoint": state, "training_view_created": False}
        (base / "protected_scan_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 2
    inventory_summary_path = root / "manifests/m2_code_codenet_problem_group_inventory_summary.json"
    if not inventory_summary_path.exists():
        raise RuntimeError("problem group inventory summary is missing")
    expected_grouped = int(
        json.loads(inventory_summary_path.read_text(encoding="utf-8"))["group_regular_members"]
    )
    member_count, last_member_index = validate_fingerprint_shards(base)
    if member_count != expected_grouped:
        raise RuntimeError(
            f"fingerprint row count mismatch: {member_count} != {expected_grouped}"
        )
    registry = ProtectedEvalRegistry.from_yaml(PROTECTED_REGISTRY)
    problem_matches: dict[str, set[str]] = defaultdict(set)
    problem_dedup_exclusions: Counter[str] = Counter()
    problem_dedup_owners: Counter[str] = Counter()
    exact_matches = 0
    normalized_matches = 0
    dedup_db_path = base / "global_normalized_code_dedup.sqlite3"
    dedup_db = open_dedup_db(dedup_db_path)
    progress_path = base / "phase_b_progress.json"
    resume_rows = 0
    if progress_path.exists():
        prior_progress = json.loads(progress_path.read_text(encoding="utf-8"))
        prior_status = prior_progress.get("status")
        if prior_status == "INDEXING_GLOBAL_NORMALIZED_CODE":
            resume_rows = int(prior_progress.get("rows_processed", 0))
        elif prior_status not in {
            "INDEX_COMPLETE",
            "DEDUP_MANIFEST_WRITING",
            "COMPLETE",
            "RESTART_REQUIRED_DB_CORRUPT",
        }:
            raise RuntimeError(f"unsupported Phase B checkpoint status: {prior_status}")
        elif prior_status == "RESTART_REQUIRED_DB_CORRUPT":
            resume_rows = 0
        else:
            # The index is already committed through the first pass. Re-scan
            # rows only to rebuild protected problem matches; never increment
            # occurrence counts a second time.
            resume_rows = member_count
    processed_rows = 0
    for shard in sorted((base / "shards").glob("shard-*.jsonl")):
        with shard.open("r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                processed_rows += 1
                values = [("exact", row["raw_sha256"])]
                for key in ("code_normalized_hash", "code_detection_hash", "text_normalized_hash", "text_detection_hash", "math_normalized_hash", "math_detection_hash"):
                    if row.get(key):
                        values.append(("normalized", row[key]))
                row_matches: set[str] = set()
                for kind, value in values:
                    found = fingerprint_matches(registry, value, kind)
                    row_matches.update(found)
                    exact_matches += int(kind == "exact" and bool(found))
                    normalized_matches += int(kind == "normalized" and bool(found))
                problem_matches[row["problem_id"]].update(row_matches)
                if processed_rows <= resume_rows:
                    continue
                code_hash = row.get("code_normalized_hash")
                if code_hash:
                    _digest, rank_value = rank(
                        protocol["protocol_version"], FROZEN_SOURCE_REVISION, row["problem_id"]
                    )
                    partition_mask = 1 if rank_value < 9000 else 2
                    update_dedup_summary(
                        dedup_db,
                        code_hash,
                        partition_mask,
                        row["problem_id"],
                        row["path"],
                    )
                if processed_rows % 100_000 == 0:
                    dedup_db.commit()
                    progress_path.write_text(
                        json.dumps(
                            {
                                "status": "INDEXING_GLOBAL_NORMALIZED_CODE",
                                "rows_processed": processed_rows,
                                "rows_expected": member_count,
                                "current_shard": str(shard.resolve()),
                                "generated_at": now(),
                            },
                            ensure_ascii=False,
                            indent=2,
                            sort_keys=True,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
    dedup_db.commit()

    progress_path.write_text(
        json.dumps(
            {
                "status": "INDEX_COMPLETE",
                "rows_processed": processed_rows,
                "rows_expected": member_count,
                "generated_at": now(),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    duplicate_hash_count = int(
        dedup_db.execute(
            "SELECT COUNT(*) FROM code_hash_summary WHERE occurrence_count > 1"
        ).fetchone()[0]
    )
    cross_partition_hash_count = int(
        dedup_db.execute(
            "SELECT COUNT(*) FROM code_hash_summary "
            "WHERE occurrence_count > 1 AND partition_mask = 3"
        ).fetchone()[0]
    )
    duplicate_observation_count = int(
        dedup_db.execute(
            "SELECT COALESCE(SUM(occurrence_count - 1), 0) "
            "FROM code_hash_summary WHERE occurrence_count > 1"
        ).fetchone()[0]
    )
    cross_partition_observation_count = int(
        dedup_db.execute(
            "SELECT COALESCE(SUM(occurrence_count), 0) "
            "FROM code_hash_summary WHERE occurrence_count > 1 AND partition_mask = 3"
        ).fetchone()[0]
    )

    dedup_output = root / "manifests/m2_code_codenet_submission_dedup_v1.jsonl"
    dedup_rows = 0
    dedup_db.execute("BEGIN")
    progress_path.write_text(
        json.dumps(
            {
                "status": "DEDUP_MANIFEST_WRITING",
                "rows_processed": processed_rows,
                "rows_expected": member_count,
                "generated_at": now(),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    with dedup_output.open("w", encoding="utf-8", newline="\n") as dedup_handle:
        for shard in sorted((base / "shards").glob("shard-*.jsonl")):
            with shard.open("r", encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    code_hash = row.get("code_normalized_hash")
                    if not code_hash:
                        continue
                    summary = dedup_db.execute(
                        "SELECT partition_mask, occurrence_count, owner_problem_id, owner_path "
                        "FROM code_hash_summary WHERE code_hash = ?",
                        (code_hash,),
                    ).fetchone()
                    if summary is None or int(summary[1]) <= 1:
                        continue
                    partition_mask, occurrence_count, owner_problem_id, owner_path = summary
                    _digest, rank_value = rank(
                        protocol["protocol_version"], FROZEN_SOURCE_REVISION, row["problem_id"]
                    )
                    hash_partition = "TRAIN" if rank_value < 9000 else "HOLDOUT"
                    is_owner = (
                        row["problem_id"] == owner_problem_id
                        and row["path"] == owner_path
                    )
                    if is_owner:
                        dedup_state = "OWNER"
                        problem_dedup_owners[row["problem_id"]] += 1
                    else:
                        dedup_state = (
                            "DEDUP_EXCLUDED_CROSS_PARTITION"
                            if int(partition_mask) == 3
                            else "DEDUP_EXCLUDED_SAME_PARTITION"
                        )
                        problem_dedup_exclusions[row["problem_id"]] += 1
                    dedup_handle.write(
                        json.dumps(
                            {
                                "schema_version": "m2-code-codenet-submission-dedup-row-v1",
                                "code_normalized_hash": code_hash,
                                "problem_id": row["problem_id"],
                                "path": row["path"],
                                "member_index": row["member_index"],
                                "hash_partition": hash_partition,
                                "dedup_state": dedup_state,
                                "owner_problem_id": owner_problem_id,
                                "owner_path": owner_path,
                                "occurrence_count": int(occurrence_count),
                                "partition_mask": int(partition_mask),
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        + "\n"
                    )
                    dedup_rows += 1
    dedup_db.commit()
    dedup_db.close()

    inventory_path = root / "manifests/m2_code_codenet_problem_group_inventory_v1.jsonl"
    if not inventory_path.exists():
        raise RuntimeError("problem group inventory is missing")
    output_path = root / "manifests/m2_code_codenet_problem_holdout_v1.jsonl"
    rows = []
    with inventory_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            inventory = json.loads(line)
            problem_id = inventory["problem_id"]
            digest, rank_value = rank(protocol["protocol_version"], FROZEN_SOURCE_REVISION, problem_id)
            matches = sorted(problem_matches.get(problem_id, set()))
            dedup_exclusions = int(problem_dedup_exclusions.get(problem_id, 0))
            dedup_owners = int(problem_dedup_owners.get(problem_id, 0))
            if matches:
                admission_state = "EXCLUDED_PROTECTED_EVAL"
            elif dedup_exclusions:
                admission_state = "ELIGIBLE_WITH_GLOBAL_DEDUP_EXCLUSIONS"
            else:
                admission_state = "ELIGIBLE"
            rows.append({
                "schema_version": "m2-code-codenet-problem-holdout-row-v2",
                "protocol_version": protocol["protocol_version"],
                "source_id": inventory["source_id"],
                "source_dataset": inventory["source_dataset"],
                "source_revision": FROZEN_SOURCE_REVISION,
                "physical_artifact_sha256": inventory["physical_artifact_sha256"],
                "member_manifest_sha256": inventory["member_manifest_sha256"],
                "grouping_unit": "problem_id",
                "problem_id": problem_id,
                "hash_partition": "TRAIN" if rank_value < 9000 else "HOLDOUT",
                "admission_state": admission_state,
                "partition_rank_sha256": digest,
                "rank_mod_10000": rank_value,
                "group_member_count": inventory["group_member_count"],
                "group_raw_bytes": inventory["group_raw_bytes"],
                "group_digest": inventory["group_digest"],
                "protected_eval_matches": matches,
                "global_dedup_excluded_member_count": dedup_exclusions,
                "global_dedup_owner_member_count": dedup_owners,
            })
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "schema_version": "m2-code-codenet-protected-scan-report-v1",
        "generated_at": now(),
        "status": "PROTECTED_SCAN_PASS_GLOBAL_DEDUP_COMPLETE",
        "members_scanned": member_count,
        "last_member_index": last_member_index,
        "problems_scanned": len(rows),
        "exact_protected_matches": exact_matches,
        "normalized_protected_matches": normalized_matches,
        "problems_excluded": sum(row["admission_state"] == "EXCLUDED_PROTECTED_EVAL" for row in rows),
        "normalized_duplicate_hashes": duplicate_hash_count,
        "cross_partition_normalized_duplicate_hashes": cross_partition_hash_count,
        "normalized_duplicate_observations": duplicate_observation_count,
        "cross_partition_duplicate_observations": cross_partition_observation_count,
        "dedup_manifest_rows": dedup_rows,
        "dedup_index_path": str(dedup_db_path.resolve()),
        "dedup_manifest_path": str(dedup_output.resolve()),
        "global_normalized_submission_dedup": "COMPLETE",
        "hash_partition_is_fixed": True,
        "quota_refill_or_rerank": False,
        "holdout_manifest_path": str(output_path.resolve()),
        "training_view_created": False,
        "training_admission": "BLOCKED_UNTIL_READ_CONTRACT",
        "next_gate": "freeze CodeNet read/materialization contract, then materialize only hash_partition=TRAIN and non-excluded submissions from the frozen dedup manifest",
    }
    (base / "protected_scan_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    progress_path.write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "rows_processed": member_count,
                "rows_expected": member_count,
                "generated_at": now(),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--phase", choices=("A", "B"), required=True)
    parser.add_argument("--max-members", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=100_000)
    parser.add_argument("--skip-archive-hash", action="store_true",
                        help="skip the startup archive SHA-256 assertion; only "
                             "for repeated short resumes on a verified archive")
    args = parser.parse_args()
    root = args.output_root.resolve()
    if args.phase == "A":
        return phase_a(root, args.max_members, args.checkpoint_every,
                       verify_archive=not args.skip_archive_hash)
    return phase_b(root)


if __name__ == "__main__":
    raise SystemExit(main())
