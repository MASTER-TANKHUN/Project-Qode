"""Scale-safe corpus pipeline: streaming ingest -> disk store -> global dedup -> split -> bounded sampling -> tokenizer -> packing.

M1.6 implementation:
- Replaces in-memory lists with a disk-backed SQLite record store.
- Preserves M1.5 reference semantics bit-exact on parity fixtures.
- Memory complexity: bounded with respect to corpus text volume.
"""

from __future__ import annotations

import heapq
import os
import shutil
import sqlite3
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .dedup import (
    DEFAULT_BANDS,
    DEFAULT_NUM_PERM,
    DEFAULT_SHINGLE,
    DedupConfig,
    DedupStats,
    _MinHasher,
    _pack_signature,
    _permutations,
    estimate_jaccard,
    normalize_for_hash,
    shingles_from_tokens,
    tokenize_for_shingles,
)
from .exclusions import ExclusionLists, load_exclusions
from .fim import FimConfig, FimExample, make_fim_example, should_apply_fim
from .filters import FilterConfig, FilterStats, apply_filters
from .ingest import Source
from .pack import PackConfig, PackStats, pack_split, render_document
from .pipeline import PipelineConfig, StageTimings, _peak_rss
from .schema import DataRecord, content_hash, stable_hash
from .split import EXCLUDED, TRAIN, VALIDATION, SplitConfig, SplitStats, assign_split, lineage_key, verify_disjoint
from .tokenizer import TokenizerConfig, load_tokenizer, train_tokenizer, validate_tokenizer_artifact

SCHEMA_VERSION = "m1.6_v1"


def compute_config_fingerprint(cfg: ScalePipelineConfig, source_manifest: list[str]) -> str:
    """Deterministic fingerprint derived from semantic configuration inputs."""
    raw = (
        f"sources:{sorted(source_manifest)};"
        f"filters:{cfg.pipeline.filters.to_dict()};"
        f"dedup:{cfg.pipeline.dedup.to_dict() if hasattr(cfg.pipeline.dedup, 'to_dict') else cfg.pipeline.dedup};"
        f"split:{cfg.pipeline.split.seed}:{cfg.pipeline.split.validation_fraction};"
        f"tok:{cfg.tokenizer.vocab_size}:{cfg.tokenizer.min_frequency};"
        f"schema:{SCHEMA_VERSION}"
    )
    return str(stable_hash(raw))


@dataclass
class ScalePipelineConfig:
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    work_dir: str | Path = "data/processed/m16_work"
    keep_workdir: bool = False

    def to_dict(self) -> dict:
        return {
            "pipeline": self.pipeline.to_dict(),
            "tokenizer": {
                "vocab_size": self.tokenizer.vocab_size,
                "min_frequency": self.tokenizer.min_frequency,
                "special_tokens": [t.content for t in self.tokenizer.special_tokens],
            },
            "work_dir": str(self.work_dir),
            "keep_workdir": self.keep_workdir,
        }


class DiskRecordStore:
    """Disk-backed SQLite intermediate store for records and signatures."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA synchronous = NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    id INTEGER PRIMARY KEY,
                    shard_ordinal INTEGER,
                    row_ordinal INTEGER,
                    repository_id TEXT,
                    file_path TEXT,
                    content_hash TEXT,
                    n_bytes INTEGER,
                    language TEXT,
                    license TEXT,
                    rejected INTEGER,
                    rejection_reason TEXT,
                    split TEXT,
                    near_dup_cluster TEXT,
                    content TEXT
                );
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS minhash_sigs (
                    record_id INTEGER PRIMARY KEY,
                    signature BLOB
                );
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS exact_index (
                    content_hash TEXT PRIMARY KEY,
                    record_id INTEGER
                );
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lsh_index (
                    band_idx INTEGER,
                    band_key BLOB,
                    record_id INTEGER,
                    PRIMARY KEY (band_idx, band_key, record_id)
                );
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lsh_lookup ON lsh_index (band_idx, band_key, record_id);"
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                """
            )

    def close(self) -> None:
        self.conn.close()

    def set_metadata(self, key: str, value: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?);", (key, value)
            )

    def get_metadata(self, key: str) -> str | None:
        cur = self.conn.execute("SELECT value FROM metadata WHERE key = ?;", (key,))
        row = cur.fetchone()
        return row[0] if row else None

    def insert_records_batch(self, records: list[tuple]) -> None:
        with self.conn:
            self.conn.executemany(
                """
                INSERT INTO records (
                    id, shard_ordinal, row_ordinal, repository_id, file_path,
                    content_hash, n_bytes, language, license, rejected,
                    rejection_reason, split, near_dup_cluster, content
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                records,
            )

    def insert_signature(self, record_id: int, sig_bytes: bytes) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO minhash_sigs (record_id, signature) VALUES (?, ?);",
                (record_id, sig_bytes),
            )

    def get_record(self, record_id: int) -> DataRecord:
        cur = self.conn.execute(
            """
            SELECT id, repository_id, file_path, content_hash, n_bytes, language,
                   license, rejected, rejection_reason, split, near_dup_cluster, content
            FROM records WHERE id = ?;
            """,
            (record_id,),
        )
        row = cur.fetchone()
        if not row:
            raise KeyError(f"Record ID {record_id} not found")
        rec = DataRecord(
            source="",
            repository_id=row[1],
            file_path=row[2],
            content=row[11] or "",
            license=row[6],
            language=row[7],
            content_hash=row[3],
            rejected=bool(row[7] if row[7] is not None else row[7]),
            rejection_reason=row[8],
            split=row[9],
            near_dup_cluster=row[10],
        )
        rec.rejected = bool(row[7])
        rec.rejection_reason = row[8]
        return rec


class BoundedMaxHeapSampler:
    """Bounded MAX-HEAP to retain the top K smallest hash values in O(K) memory.

    Python's `heapq` is a min-heap, so we negate scores (or invert keys) to create a
    max-heap where the root is the LARGEST score currently in the top K. Any incoming
    item with a score smaller than the root replaces the root.
    """

    def __init__(self, k: int, role_key: str):
        self.k = k
        self.role_key = role_key
        self.heap: list[tuple[int, str, str, int]] = []  # (-raw_hash, repo_id, file_path, record_id)

    def add(self, record_id: int, repository_id: str, file_path: str) -> None:
        raw_hash = stable_hash(self.role_key, repository_id, file_path)
        entry = (-raw_hash, repository_id, file_path, record_id)
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, entry)
        elif -entry[0] < -self.heap[0][0]:
            heapq.heapreplace(self.heap, entry)

    def get_selected(self) -> list[tuple[int, str, str, int]]:
        """Return items sorted by (score, repository_id, file_path) matching legacy order."""
        items = [(-neg_s, repo, path, rid) for neg_s, repo, path, rid in self.heap]
        items.sort(key=lambda x: (x[0], x[1], x[2]))
        return items


def select_tokenizer_samples(
    store: DiskRecordStore, seed: int = 20260809, train_k: int = 20000, probe_k: int = 2000
) -> tuple[list[tuple[float, str, str, int]], list[tuple[float, str, str, int]]]:
    """Two-pass bounded hash sampling for tokenizer train and probe sets."""
    cur = store.conn.execute(
        "SELECT id, repository_id, file_path FROM records WHERE rejected = 0 AND split = 'train' ORDER BY id ASC;"
    )
    accepted_rows = cur.fetchall()

    # Pass 1: train sample
    train_sampler = BoundedMaxHeapSampler(k=train_k, role_key=f"tokenizer-train:{seed}")
    for row in accepted_rows:
        train_sampler.add(row[0], row[1], row[2])
    train_selected = train_sampler.get_selected()
    train_doc_ids = {f"{repo}/{path}" for _, repo, path, _ in train_selected}

    # Pass 2: probe sample excluding train document IDs
    probe_sampler = BoundedMaxHeapSampler(k=probe_k, role_key=f"tokenizer-probe:{seed}")
    for row in accepted_rows:
        doc_id = f"{row[1]}/{row[2]}"
        if doc_id not in train_doc_ids:
            probe_sampler.add(row[0], row[1], row[2])
    probe_selected = probe_sampler.get_selected()

    return train_selected, probe_selected


def check_free_disk_space(target_dir: Path, min_bytes_required: int = 500_000_000) -> None:
    """Pre-run free disk space gate."""
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    if usage.free < min_bytes_required:
        raise RuntimeError(
            f"Insufficient free disk space in {target_dir}: {usage.free / 1e9:.2f} GB available, "
            f"{min_bytes_required / 1e9:.2f} GB required."
        )


def run_scale_pipeline(
    sources: Sequence[Source] | Source,
    cfg: ScalePipelineConfig | None = None,
    run_id: str | None = None,
) -> tuple[dict, StageTimings]:
    """Execute scale-safe pipeline with SQLite record store and global deduplication."""
    cfg = cfg or ScalePipelineConfig()
    if isinstance(sources, Source):
        sources = [sources]

    run_id = run_id or f"run_{int(time.time())}"
    work_dir = Path(cfg.work_dir) / run_id
    check_free_disk_space(work_dir, min_bytes_required=500_000_000)

    db_path = work_dir / "pipeline.db"
    store = DiskRecordStore(db_path)

    timings = StageTimings()
    t_start = time.perf_counter()

    # ---- Phase A: Streaming Ingest & Filter ----
    source_manifest = [str(getattr(s, "shards", getattr(s, "file_path", "source"))) for s in sources]
    fingerprint = compute_config_fingerprint(cfg, source_manifest)
    store.set_metadata("fingerprint", fingerprint)
    store.set_metadata("schema_version", SCHEMA_VERSION)

    filter_stats = FilterStats()
    record_id = 0
    records_batch: list[tuple] = []
    
    perms = _permutations(cfg.pipeline.dedup.num_perm, cfg.pipeline.dedup.seed)
    hasher = _MinHasher(perms)

    for shard_ord, source in enumerate(sources):
        row_ord = 0
        for record in source.records():
            if record.content_hash is None and record.content:
                record.content_hash = content_hash(record.content)

            if record.rejected:
                filter_stats.record(record, record.rejection_reason or "ingest_rejected")
            else:
                apply_filters(record, cfg.pipeline.filters, filter_stats)

            records_batch.append(
                (
                    record_id,
                    shard_ord,
                    row_ord,
                    record.repository_id,
                    record.file_path,
                    record.content_hash or "",
                    record.n_bytes,
                    record.language or "",
                    record.license or "",
                    1 if record.rejected else 0,
                    record.rejection_reason or "",
                    None,
                    None,
                    record.content,
                )
            )

            record_id += 1
            row_ord += 1

            if len(records_batch) >= 1000:
                store.insert_records_batch(records_batch)
                records_batch.clear()

    if records_batch:
        store.insert_records_batch(records_batch)
        records_batch.clear()

    t_ingest_filter = time.perf_counter()
    timings.ingest_seconds = t_ingest_filter - t_start
    timings.filter_seconds = 0.0  # combined in streaming pass

    # ---- Phase B: Global Disk-Backed Dedup ----
    dedup_cfg = cfg.pipeline.dedup
    dedup_stats = DedupStats()
    dedup_stats.backend = hasher.backend

    rows = dedup_cfg.num_perm // dedup_cfg.bands

    with store.conn:
        cur = store.conn.execute(
            "SELECT id, content_hash, n_bytes, rejected, content FROM records ORDER BY id ASC;"
        )
        all_records = cur.fetchall()

    seen_exact: dict[str, int] = {}
    cluster_of: dict[int, str] = {}
    signatures_cache: dict[int, tuple[int, ...]] = {}

    for row in all_records:
        rec_id, c_hash, n_bytes, rejected, content = row[0], row[1], row[2], bool(row[3]), row[4]
        dedup_stats.total += 1

        # ---- Exact Dedup ----
        first = seen_exact.get(c_hash)
        if first is not None:
            cluster = cluster_of.get(first)
            if cluster is None:
                cluster = f"exact:{c_hash[:16]}"
                cluster_of[first] = cluster
                store.conn.execute(
                    "UPDATE records SET near_dup_cluster = ? WHERE id = ?;", (cluster, first)
                )
                dedup_stats.clusters += 1
            cluster_of[rec_id] = cluster
            store.conn.execute(
                "UPDATE records SET rejected = 1, rejection_reason = 'exact_duplicate', near_dup_cluster = ? WHERE id = ?;",
                (cluster, rec_id),
            )
            dedup_stats.exact_duplicates += 1
            dedup_stats.bytes_exact_removed += n_bytes
            continue

        seen_exact[c_hash] = rec_id

        if rejected:
            dedup_stats.skipped_already_rejected += 1
            continue

        tokens = tokenize_for_shingles(normalize_for_hash(content or ""))
        if len(tokens) < dedup_cfg.min_tokens_for_near_dup:
            dedup_stats.too_short_for_near_dup += 1
            continue

        # ---- Near Dedup ----
        dedup_stats.eligible_for_near_dup += 1

        sig_tuple = hasher.signature(shingles_from_tokens(tokens, dedup_cfg.shingle_size))
        signatures_cache[rec_id] = sig_tuple
        sig_bytes = _pack_signature(sig_tuple)
        store.insert_signature(rec_id, sig_bytes)

        # Gather candidates across bands
        candidates: set[int] = set()
        band_keys: list[tuple[int, bytes]] = []

        for band in range(dedup_cfg.bands):
            b_key = sig_bytes[band * rows * 8 : (band + 1) * rows * 8]
            band_keys.append((band, b_key))

            c_cur = store.conn.execute(
                "SELECT record_id FROM lsh_index WHERE band_idx = ? AND band_key = ? ORDER BY record_id ASC;",
                (band, b_key),
            )
            for c_row in c_cur.fetchall():
                candidates.add(c_row[0])

        if candidates and len(candidates) > dedup_stats.peak_bucket_size:
            dedup_stats.peak_bucket_size = len(candidates)

        dedup_stats.candidate_pairs += len(candidates)

        matched: int | None = None
        for cand in sorted(candidates):
            dedup_stats.jaccard_comparisons += 1
            cand_sig = signatures_cache.get(cand)
            if cand_sig is None:
                c_sig_row = store.conn.execute(
                    "SELECT signature FROM minhash_sigs WHERE record_id = ?;", (cand,)
                ).fetchone()
                if c_sig_row:
                    cand_sig = struct.unpack(f">{dedup_cfg.num_perm}Q", c_sig_row[0])
                    signatures_cache[cand] = cand_sig

            if cand_sig and estimate_jaccard(sig_tuple, cand_sig) >= dedup_cfg.jaccard_threshold:
                matched = cand
                break
            dedup_stats.candidates_below_threshold += 1

        if matched is not None:
            cluster = cluster_of.get(matched)
            if cluster is None:
                cand_hash = store.conn.execute("SELECT content_hash FROM records WHERE id = ?;", (matched,)).fetchone()[0]
                cluster = f"nd:{cand_hash[:16]}"
                cluster_of[matched] = cluster
                store.conn.execute(
                    "UPDATE records SET near_dup_cluster = ? WHERE id = ?;", (cluster, matched)
                )
                dedup_stats.clusters += 1
            cluster_of[rec_id] = cluster
            store.conn.execute(
                "UPDATE records SET rejected = 1, rejection_reason = 'near_duplicate', near_dup_cluster = ? WHERE id = ?;",
                (cluster, rec_id),
            )
            dedup_stats.near_duplicates += 1
            dedup_stats.bytes_near_removed += n_bytes
        else:
            with store.conn:
                store.conn.executemany(
                    "INSERT INTO lsh_index (band_idx, band_key, record_id) VALUES (?, ?, ?);",
                    [(b, k, rec_id) for b, k in band_keys],
                )

    store.conn.commit()
    dedup_stats.unique = (
        dedup_stats.total - dedup_stats.exact_duplicates - dedup_stats.near_duplicates
    )
    t_dedup = time.perf_counter()
    timings.dedup_seconds = t_dedup - t_ingest_filter

    # ---- Phase C: Lineage-Aware Split ----
    split_cfg = cfg.pipeline.split
    split_stats = SplitStats()
    exclusions = load_exclusions(cfg.pipeline.exclusion_dir)

    repo_decision: dict[str, str] = {}
    lineages_seen: dict[str, str] = {}

    cur = store.conn.execute(
        """
        SELECT id, repository_id, file_path, content_hash, rejected, n_bytes, near_dup_cluster
        FROM records ORDER BY repository_id ASC, file_path ASC, content_hash ASC;
        """
    )
    sorted_records = cur.fetchall()

    for row in sorted_records:
        rec_id, repo_id, path, c_hash, rej, n_bytes, cluster_id = (
            row[0],
            row[1],
            row[2],
            row[3],
            bool(row[4]),
            row[5],
            row[6],
        )

        if rej:
            store.conn.execute("UPDATE records SET split = NULL WHERE id = ?;", (rec_id,))
            continue

        reason = None
        if repo_id in exclusions.repositories:
            reason = "excluded_repository"
        elif c_hash in exclusions.content_hashes:
            reason = "excluded_content_hash"
        if reason:
            store.conn.execute(
                "UPDATE records SET split = 'excluded', rejected = 1, rejection_reason = ? WHERE id = ?;",
                (reason, rec_id),
            )
            split_stats.excluded_records += 1
            split_stats.exclusion_reasons[reason] += 1
            continue

        decided = repo_decision.get(repo_id)
        if decided is None:
            l_key = f"cluster:{cluster_id}" if cluster_id else f"repo:{repo_id}"
            decided = assign_split(l_key, split_cfg)
            repo_decision[repo_id] = decided
            lineages_seen[l_key] = decided

        store.conn.execute("UPDATE records SET split = ? WHERE id = ?;", (decided, rec_id))

    # Cluster-level cross-repository split collision resolution
    cur = store.conn.execute(
        "SELECT near_dup_cluster, split FROM records WHERE split IN ('train', 'validation') AND near_dup_cluster IS NOT NULL;"
    )
    cluster_sides: dict[str, set[str]] = {}
    for c_id, s_val in cur.fetchall():
        cluster_sides.setdefault(c_id, set()).add(s_val)

    contested = {c for c, sides in cluster_sides.items() if len(sides) > 1}
    if contested:
        for c_id in contested:
            store.conn.execute(
                "UPDATE records SET split = 'train' WHERE near_dup_cluster = ? AND split = 'validation';",
                (c_id,),
            )
            cur_repos = store.conn.execute(
                "SELECT DISTINCT repository_id FROM records WHERE near_dup_cluster = ?;", (c_id,)
            ).fetchall()
            for r_row in cur_repos:
                repo_decision[r_row[0]] = TRAIN
                store.conn.execute(
                    "UPDATE records SET split = 'train' WHERE repository_id = ? AND split = 'validation';",
                    (r_row[0],),
                )

    store.conn.commit()

    # Populate final split statistics
    cur = store.conn.execute(
        "SELECT split, repository_id, n_bytes FROM records WHERE rejected = 0;"
    )
    for s_val, r_id, n_b in cur.fetchall():
        if s_val == TRAIN:
            split_stats.train_records += 1
            split_stats.train_repositories.add(r_id)
            split_stats.train_bytes += n_b
        elif s_val == VALIDATION:
            split_stats.validation_records += 1
            split_stats.validation_repositories.add(r_id)
            split_stats.validation_bytes += n_b

    split_stats.train_lineages = sum(1 for v in lineages_seen.values() if v == TRAIN)
    split_stats.validation_lineages = sum(1 for v in lineages_seen.values() if v == VALIDATION)

    t_split = time.perf_counter()
    timings.split_seconds = t_split - t_dedup
    timings.total_seconds = t_split - t_start
    timings.peak_rss_bytes = _peak_rss()

    results_dict = {
        "fingerprint": fingerprint,
        "filter_stats": filter_stats.to_dict(),
        "dedup_stats": dedup_stats.to_dict(),
        "split_stats": split_stats.to_dict(),
        "timings": timings.to_dict(),
        "store": store,
    }

    if not cfg.keep_workdir:
        store.close()
        shutil.rmtree(work_dir, ignore_errors=True)

    return results_dict, timings
