"""Disk-backed global cross-source deduplication for M1.7.

The store keeps hashes, MinHash blobs, LSH buckets and serialized records in
SQLite.  No corpus-sized signature map or candidate list is materialized in
Python.  ``iter_records`` is the streaming read path used by the M1.7 runner.
"""

from __future__ import annotations

import json
import re
import sqlite3
import struct
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator

from .dedup import _MinHasher, _pack_signature, _permutations, estimate_jaccard
from .normalization import normalize_record
from .schema_v2 import M17Record

if TYPE_CHECKING:
    from .m17_engine import CheckpointCursor, FeatureBundle, RunIdentity

_TOKEN_RE = re.compile(r"\w+|[^\s\w]", re.UNICODE)
_PRIORITY_RANK = {"P0": 0, "P1": 1, "P2": 2, "BLOCKED": 99, "AVOID": 99}


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def _shingles(tokens: list[str], size: int) -> set[int]:
    import hashlib

    if not tokens:
        return set()
    if len(tokens) < size:
        chunks = [tokens]
    else:
        chunks = (tokens[i : i + size] for i in range(len(tokens) - size + 1))
    return {
        int.from_bytes(hashlib.blake2b(" ".join(chunk).encode("utf-8"), digest_size=8).digest(), "big")
        for chunk in chunks
    }


def _band_hash(value: bytes) -> bytes:
    """Compact lookup key; full band bytes remain collision-authoritative."""

    import hashlib

    return hashlib.blake2b(value, digest_size=8).digest()


def identity_pairs(record: M17Record) -> tuple[tuple[str, str], ...]:
    """Return explicit source identities; absent metadata produces no key."""

    identity = record.identity_metadata
    values = {
        "source_url": record.source_url or identity.get("canonical_url"),
        "wikimedia_page_revision": record.extra.get("wikimedia_page_revision"),
        "wikimedia_page_id": identity.get("wikimedia_page_id") or record.extra.get("wikimedia_page_id"),
        "wikimedia_revision_id": identity.get("wikimedia_revision_id") or record.extra.get("wikimedia_revision_id"),
        "doi": identity.get("doi") or record.extra.get("doi"),
        "pmcid": identity.get("pmcid") or record.extra.get("pmcid"),
        "arxiv_id": identity.get("arxiv_id") or record.extra.get("arxiv_id"),
        "repository_file": (
            identity.get("file_identity")
            or (
                f"{identity.get('repository_id') or record.repository_id}:{record.file_path}"
                if (identity.get("repository_id") or record.repository_id) and record.file_path else None
            )
        ),
        "commit_sha": (record.commit_metadata or {}).get("commit_sha") or identity.get("commit_id"),
        "issue_id": (record.issue_pr_metadata or {}).get("issue_id") or identity.get("issue_id"),
        "pull_request_id": (record.issue_pr_metadata or {}).get("pull_request_id") or identity.get("pull_request_id"),
        "problem_id": identity.get("programming_problem_id") or record.extra.get("problem_id") or (record.test_metadata or {}).get("problem_id"),
        "upstream_document_id": identity.get("upstream_document_id"),
    }
    return tuple(sorted((key, str(value)) for key, value in values.items() if value))


@dataclass
class GlobalDedupConfig:
    num_perm: int = 64
    bands: int = 8
    shingle_size: int = 5
    jaccard_threshold: float = 0.80
    min_tokens_for_near_dup: int = 40
    max_candidates_per_band: int = 256
    seed: int = 0xC0DE17

    def __post_init__(self) -> None:
        if self.num_perm <= 0 or self.bands <= 0 or self.num_perm % self.bands:
            raise ValueError("num_perm must be positive and divisible by bands")
        if not 0.0 <= self.jaccard_threshold <= 1.0:
            raise ValueError("jaccard_threshold must be in [0, 1]")


@dataclass
class GlobalDedupStats:
    seen: int = 0
    exact_duplicates: int = 0
    normalized_duplicates: int = 0
    identity_duplicates: int = 0
    near_duplicates: int = 0
    unique: int = 0
    cross_source_duplicates: int = 0
    candidates: int = 0
    candidate_truncated: int = 0
    lsh_eligible: int = 0
    lsh_candidate_histogram: dict[int, int] = field(default_factory=dict)
    lsh_bucket_count: int = 0
    lsh_peak_bucket: int = 0
    identity_hits: dict[str, int] = field(default_factory=dict)
    source_pair_overlaps: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        def percentile(percent: float) -> int:
            total = sum(self.lsh_candidate_histogram.values())
            if total == 0:
                return 0
            target = max(1, int((percent * total) + 0.999999999))
            seen = 0
            for value, count in sorted(self.lsh_candidate_histogram.items()):
                seen += count
                if seen >= target:
                    return int(value)
            return max(self.lsh_candidate_histogram)

        maximum = max(self.lsh_candidate_histogram, default=0)
        return {
            "seen": self.seen,
            "exact_duplicates": self.exact_duplicates,
            "normalized_duplicates": self.normalized_duplicates,
            "identity_duplicates": self.identity_duplicates,
            "near_duplicates": self.near_duplicates,
            "unique": self.unique,
            "cross_source_duplicates": self.cross_source_duplicates,
            "near": {
                "eligible_population": self.lsh_eligible,
                "candidate_pairs": self.candidates,
                "candidates_per_record": {
                    "p50": percentile(0.50),
                    "p95": percentile(0.95),
                    "p99": percentile(0.99),
                    "max": maximum,
                },
                "bucket_count": self.lsh_bucket_count,
                "peak_bucket": self.lsh_peak_bucket,
                "verified_match_rate": (
                    self.near_duplicates / self.lsh_eligible
                    if self.lsh_eligible else 0.0
                ),
                "candidate_truncated": self.candidate_truncated,
            },
            "identity_hits": dict(sorted(self.identity_hits.items())),
            "source_pair_overlaps": dict(sorted(self.source_pair_overlaps.items())),
        }


class GlobalDedupStore:
    """Incremental SQLite ledger for exact/normalized/near/identity dedup."""

    def __init__(
        self,
        db_path: str | Path,
        cfg: GlobalDedupConfig | None = None,
        *,
        cache_mib: int = 2,
        mmap_mib: int = 0,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg or GlobalDedupConfig()
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        if cache_mib <= 0 or mmap_mib < 0:
            raise ValueError("cache_mib must be positive and mmap_mib non-negative")
        self.conn.execute(f"PRAGMA cache_size={-(cache_mib * 1024)}")
        self.conn.execute(f"PRAGMA mmap_size={mmap_mib * 1024 * 1024}")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        self.cache_mib = cache_mib
        self.mmap_mib = mmap_mib
        self._init_schema()
        self._perms = _permutations(self.cfg.num_perm, self.cfg.seed)
        self._hasher = _MinHasher(self._perms)
        self._rows = self.cfg.num_perm // self.cfg.bands
        self.stats = GlobalDedupStats()
        self._batch_active = False

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS records (
                    id INTEGER PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    document_json TEXT NOT NULL,
                    raw_hash TEXT NOT NULL,
                    normalized_hash TEXT,
                    source_family TEXT NOT NULL,
                    source_priority INTEGER NOT NULL,
                    source_dataset TEXT NOT NULL,
                    split TEXT NOT NULL,
                    rejected INTEGER NOT NULL DEFAULT 0,
                    relation TEXT,
                    cluster TEXT,
                    canonical_id INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_records_raw ON records(raw_hash);
                CREATE INDEX IF NOT EXISTS idx_records_normalized ON records(normalized_hash);
                CREATE INDEX IF NOT EXISTS idx_records_canonical ON records(canonical_id, rejected);
                CREATE TABLE IF NOT EXISTS identity_index (
                    identity_kind TEXT NOT NULL,
                    identity_value TEXT NOT NULL,
                    record_id INTEGER NOT NULL,
                    PRIMARY KEY(identity_kind, identity_value)
                );
                CREATE TABLE IF NOT EXISTS identity_observations (
                    identity_kind TEXT NOT NULL,
                    identity_value TEXT NOT NULL,
                    record_id INTEGER NOT NULL,
                    authoritative INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY(identity_kind, identity_value, record_id)
                );
                CREATE INDEX IF NOT EXISTS idx_identity_observations
                    ON identity_observations(identity_kind, identity_value, record_id);
                CREATE TABLE IF NOT EXISTS minhash_sigs (
                    record_id INTEGER PRIMARY KEY,
                    signature BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lsh_index (
                    id INTEGER PRIMARY KEY,
                    band INTEGER NOT NULL,
                    band_hash BLOB NOT NULL,
                    band_key BLOB NOT NULL,
                    record_id INTEGER NOT NULL,
                    UNIQUE(band, band_hash, record_id)
                );
                CREATE INDEX IF NOT EXISTS idx_lsh_record_id
                    ON lsh_index(record_id);
                CREATE TABLE IF NOT EXISTS store_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pipeline_checkpoint (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    run_identity_json TEXT NOT NULL,
                    run_identity_fingerprint TEXT NOT NULL,
                    last_committed_ordinal INTEGER NOT NULL,
                    phase TEXT NOT NULL,
                    batch_id INTEGER NOT NULL,
                    stats_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            # The composite primary key is already the exact lookup index.
            # Older databases briefly created an identical secondary index,
            # doubling random LSH B-tree writes without changing query plans.
            self.conn.execute("DROP INDEX IF EXISTS idx_lsh_lookup")
            lsh_columns = {
                str(row[1]) for row in self.conn.execute(
                    "PRAGMA table_info(lsh_index)"
                )
            }
            if "band_hash" not in lsh_columns or "id" not in lsh_columns:
                self.conn.execute("DROP INDEX IF EXISTS idx_lsh_record_id")
                self.conn.execute(
                    "ALTER TABLE lsh_index RENAME TO lsh_index_legacy"
                )
                self.conn.execute(
                    "CREATE TABLE lsh_index ("
                    "id INTEGER PRIMARY KEY, band INTEGER NOT NULL, "
                    "band_hash BLOB NOT NULL, "
                    "band_key BLOB NOT NULL, record_id INTEGER NOT NULL, "
                    "UNIQUE(band,band_hash,record_id))"
                )
                cursor = self.conn.execute(
                    "SELECT band,band_key,record_id FROM lsh_index_legacy "
                    "ORDER BY band,band_key,record_id"
                )
                while True:
                    page = cursor.fetchmany(4096)
                    if not page:
                        break
                    self.conn.executemany(
                        "INSERT INTO lsh_index("
                        "band,band_hash,band_key,record_id) VALUES(?,?,?,?)",
                        [
                            (int(band), _band_hash(bytes(key)), bytes(key), int(record_id))
                            for band, key, record_id in page
                        ],
                    )
                self.conn.execute("DROP TABLE lsh_index_legacy")
                self.conn.execute(
                    "CREATE INDEX idx_lsh_record_id ON lsh_index(record_id)"
                )
            # Migrate the short-lived pre-closure M1.7 SQLite layout without
            # loading record payloads into memory. New writes never identify a
            # row by JSON text.
            columns = {str(row[1]) for row in self.conn.execute("PRAGMA table_info(records)")}
            checkpoint_columns = {
                str(row[1])
                for row in self.conn.execute("PRAGMA table_info(pipeline_checkpoint)")
            }
            if "stats_json" not in checkpoint_columns:
                self.conn.execute(
                    "ALTER TABLE pipeline_checkpoint "
                    "ADD COLUMN stats_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "document_id" not in columns:
                self.conn.execute("ALTER TABLE records ADD COLUMN document_id TEXT")
            if "split" not in columns:
                self.conn.execute("ALTER TABLE records ADD COLUMN split TEXT")
            observation_columns = {
                str(row[1])
                for row in self.conn.execute("PRAGMA table_info(identity_observations)")
            }
            if "authoritative" not in observation_columns:
                self.conn.execute(
                    "ALTER TABLE identity_observations "
                    "ADD COLUMN authoritative INTEGER NOT NULL DEFAULT 0"
                )
            cursor = self.conn.execute(
                "SELECT id, document_json FROM records WHERE document_id IS NULL OR split IS NULL ORDER BY id"
            )
            for record_id, payload in cursor:
                record = M17Record.from_json(payload)
                self.conn.execute(
                    "UPDATE records SET document_id=?, split=? WHERE id=?",
                    (record.document_id, record.split, record_id),
                )
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_records_document_id ON records(document_id, id)")
            self.conn.execute("CREATE INDEX IF NOT EXISTS idx_records_split ON records(split, rejected)")
            # Pre-closure canonical rows did not persist a self canonical_id.
            # Migrate them streamingly; no corpus-sized map is created.
            cursor = self.conn.execute(
                "SELECT id, document_json FROM records WHERE rejected=0 AND canonical_id IS NULL ORDER BY id"
            )
            for record_id, payload in cursor:
                record = M17Record.from_json(payload)
                record.dedup_relation = record.dedup_relation or "canonical"
                self.conn.execute(
                    "UPDATE records SET document_json=?, relation=?, canonical_id=? WHERE id=?",
                    (record.to_json(), record.dedup_relation, record_id, record_id),
                )
            # Observation identity is distinct from the admitted canonical
            # identity index and may safely include rejected audit rows.
            backfilled = self.conn.execute(
                "SELECT value FROM store_metadata WHERE key='identity_observations_backfill_v1'"
            ).fetchone()
            if backfilled is None:
                cursor = self.conn.execute("SELECT id, document_json FROM records ORDER BY id")
                for record_id, payload in cursor:
                    record = M17Record.from_json(payload)
                    self.conn.executemany(
                        "INSERT OR IGNORE INTO identity_observations(identity_kind, identity_value, record_id) VALUES(?,?,?)",
                        [(kind, value, record_id) for kind, value in identity_pairs(record)],
                    )
                self.conn.execute(
                    "INSERT INTO store_metadata(key, value) VALUES('identity_observations_backfill_v1', 'complete')"
                )

    def close(self) -> None:
        if self._batch_active:
            self.rollback_batch()
        self.conn.close()

    def __enter__(self) -> "GlobalDedupStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def begin_batch(self) -> None:
        """Begin one deterministic microbatch transaction."""

        if self._batch_active:
            raise RuntimeError("a dedup microbatch transaction is already active")
        self.conn.execute("BEGIN IMMEDIATE")
        self._batch_active = True

    def commit_batch(self) -> None:
        if not self._batch_active:
            raise RuntimeError("no dedup microbatch transaction is active")
        self.conn.commit()
        self._batch_active = False

    def rollback_batch(self) -> None:
        if self._batch_active:
            self.conn.rollback()
            self._batch_active = False

    @contextmanager
    def batch(self) -> Iterator[None]:
        self.begin_batch()
        try:
            yield
        except BaseException:
            self.rollback_batch()
            raise
        else:
            self.commit_batch()

    @contextmanager
    def _write_scope(self) -> Iterator[None]:
        """Reuse a microbatch transaction or create a one-call transaction."""

        if self._batch_active:
            yield
        else:
            with self.conn:
                yield

    def save_checkpoint(
        self, cursor: "CheckpointCursor", run_identity: "RunIdentity"
    ) -> None:
        """Persist the cursor in the same transaction as semantic state."""

        identity_json = json.dumps(
            run_identity.to_dict(), sort_keys=True, separators=(",", ":")
        )
        self.conn.execute(
            "INSERT INTO pipeline_checkpoint("
            "singleton,run_identity_json,run_identity_fingerprint,"
            "last_committed_ordinal,phase,batch_id,stats_json) VALUES(1,?,?,?,?,?,?) "
            "ON CONFLICT(singleton) DO UPDATE SET "
            "run_identity_json=excluded.run_identity_json,"
            "run_identity_fingerprint=excluded.run_identity_fingerprint,"
            "last_committed_ordinal=excluded.last_committed_ordinal,"
            "phase=excluded.phase,batch_id=excluded.batch_id,"
            "stats_json=excluded.stats_json,"
            "updated_at=CURRENT_TIMESTAMP",
            (
                identity_json,
                run_identity.fingerprint,
                cursor.last_committed_ordinal,
                cursor.phase,
                cursor.batch_id,
                json.dumps(self.stats.__dict__, sort_keys=True, separators=(",", ":")),
            ),
        )

    def load_checkpoint(self) -> tuple[dict[str, Any], dict[str, Any]] | None:
        row = self.conn.execute(
            "SELECT run_identity_json,last_committed_ordinal,phase,batch_id,stats_json "
            "FROM pipeline_checkpoint WHERE singleton=1"
        ).fetchone()
        if row is None:
            return None
        stats = json.loads(str(row[4]))
        stats["lsh_candidate_histogram"] = {
            int(key): int(value)
            for key, value in stats.get("lsh_candidate_histogram", {}).items()
        }
        self.stats = GlobalDedupStats(**stats)
        return json.loads(str(row[0])), {
            "last_committed_ordinal": int(row[1]),
            "phase": str(row[2]),
            "batch_id": int(row[3]),
        }

    @staticmethod
    def _rank(record: M17Record, source_priority: str | int | None) -> tuple[int, str, str, str]:
        if isinstance(source_priority, str):
            priority = _PRIORITY_RANK.get(source_priority, 50)
        elif isinstance(source_priority, int):
            priority = source_priority
        else:
            value = record.extra.get("source_priority", 50)
            priority = _PRIORITY_RANK.get(value, value if isinstance(value, int) else 50)
        return (priority, record.source_family, record.source_dataset, record.document_id)

    def _read_record(self, record_id: int) -> M17Record:
        row = self.conn.execute("SELECT document_json FROM records WHERE id=?", (record_id,)).fetchone()
        if row is None:
            raise KeyError(record_id)
        return M17Record.from_json(row[0])

    def get_record(self, record_id: int) -> M17Record:
        """Read one exact SQLite row; callers never locate records via JSON text."""

        return self._read_record(record_id)

    @staticmethod
    def _record_is_admitted(record: M17Record) -> bool:
        return not record.rejected and record.split not in {"blocked", "quarantine"}

    def _row_is_admitted(self, record_id: int) -> bool:
        row = self.conn.execute(
            "SELECT rejected, canonical_id FROM records WHERE id=?", (record_id,)
        ).fetchone()
        return bool(row is not None and int(row[0]) == 0 and int(row[1]) == record_id)

    def _write_record(
        self,
        record_id: int,
        record: M17Record,
        *,
        rejected: bool,
        relation: str | None,
        cluster: str | None,
        canonical_id: int | None,
    ) -> None:
        record.rejected = rejected
        if rejected and relation not in {None, "canonical"} and not record.rejection_reason:
            record.rejection_reason = relation
        record.dedup_relation = relation
        record.dedup_cluster = cluster
        self.conn.execute(
            "UPDATE records SET document_id=?, document_json=?, split=?, rejected=?, relation=?, cluster=?, canonical_id=? WHERE id=?",
            (
                record.document_id,
                record.to_json(),
                record.split,
                int(rejected),
                relation,
                cluster,
                canonical_id,
                record_id,
            ),
        )

    def _resolve_canonical_id(self, record_id: int) -> int | None:
        """Resolve a canonical chain without a corpus-sized in-memory map."""

        current = record_id
        seen: set[int] = set()
        for _ in range(32):
            if current in seen:
                raise AssertionError(f"canonical cycle at record {current}")
            seen.add(current)
            row = self.conn.execute(
                "SELECT rejected, canonical_id FROM records WHERE id=?", (current,)
            ).fetchone()
            if row is None:
                return None
            rejected, canonical_id = int(row[0]), row[1]
            if not rejected and canonical_id is not None and int(canonical_id) == current:
                return current
            if canonical_id is None or int(canonical_id) == current:
                return None
            current = int(canonical_id)
        raise AssertionError(f"canonical chain exceeds 32 hops from record {record_id}")

    def _delete_signature_indexes(self, record_id: int) -> None:
        self.conn.execute("DELETE FROM lsh_index WHERE record_id=?", (record_id,))
        self.conn.execute("DELETE FROM minhash_sigs WHERE record_id=?", (record_id,))

    def _insert_lsh_signature(self, record_id: int, packed: bytes) -> None:
        self.conn.executemany(
            "INSERT OR IGNORE INTO lsh_index("
            "band,band_hash,band_key,record_id) VALUES(?,?,?,?)",
            [
                (
                    band,
                    _band_hash(
                        packed[band * self._rows * 8 : (band + 1) * self._rows * 8]
                    ),
                    packed[band * self._rows * 8 : (band + 1) * self._rows * 8],
                    record_id,
                )
                for band in range(self.cfg.bands)
            ],
        )

    def _repoint_promoted_indexes(self, old_id: int, new_id: int, *, near_promotion: bool) -> None:
        """Atomically move every canonical-owned secondary index to ``new_id``."""

        self.conn.execute("UPDATE identity_index SET record_id=? WHERE record_id=?", (new_id, old_id))
        self.conn.execute(
            "UPDATE records SET canonical_id=? WHERE canonical_id=? AND id<>?",
            (new_id, old_id, new_id),
        )
        self.conn.execute("DELETE FROM lsh_index WHERE record_id IN (?, ?)", (old_id, new_id))
        self.conn.execute("DELETE FROM minhash_sigs WHERE record_id=?", (old_id,))
        if near_promotion:
            row = self.conn.execute(
                "SELECT signature FROM minhash_sigs WHERE record_id=?", (new_id,)
            ).fetchone()
            if row is not None:
                self._insert_lsh_signature(new_id, bytes(row[0]))
        else:
            self.conn.execute("DELETE FROM minhash_sigs WHERE record_id=?", (new_id,))

    def _repoint_rejected_candidate_indexes(self, rejected_id: int, canonical_id: int) -> None:
        # Identity keys observed only on the rejected record still belong to
        # the admitted cluster representative, never to a rejected row.
        self.conn.execute(
            "UPDATE identity_index SET record_id=? WHERE record_id=?", (canonical_id, rejected_id)
        )
        self._delete_signature_indexes(rejected_id)
        self.conn.execute(
            "UPDATE records SET canonical_id=? WHERE canonical_id=? AND id<>?",
            (canonical_id, rejected_id, rejected_id),
        )

    def _promote_or_reject(self, new_id: int, old_id: int, relation: str, cluster: str) -> int:
        resolved_old = self._resolve_canonical_id(old_id)
        if resolved_old is None:
            return new_id
        old_id = resolved_old
        new = self._read_record(new_id)
        old = self._read_record(old_id)

        # Admission eligibility dominates every source-priority tie-break.
        if not self._row_is_admitted(new_id):
            self._write_record(
                new_id, new, rejected=True, relation=relation, cluster=cluster, canonical_id=old_id
            )
            self._repoint_rejected_candidate_indexes(new_id, old_id)
            return old_id

        new_priority = int(self.conn.execute(
            "SELECT source_priority FROM records WHERE id=?", (new_id,)
        ).fetchone()[0])
        old_priority = int(self.conn.execute(
            "SELECT source_priority FROM records WHERE id=?", (old_id,)
        ).fetchone()[0])
        if self._rank(new, new_priority) < self._rank(old, old_priority):
            self._write_record(
                old_id, old, rejected=True, relation=relation, cluster=cluster, canonical_id=new_id
            )
            self._write_record(
                new_id, new, rejected=False, relation="canonical", cluster=cluster, canonical_id=new_id
            )
            self._repoint_promoted_indexes(
                old_id, new_id, near_promotion=relation == "near_duplicate"
            )
            return new_id

        self._write_record(
            new_id, new, rejected=True, relation=relation, cluster=cluster, canonical_id=old_id
        )
        self._repoint_rejected_candidate_indexes(new_id, old_id)
        if old.dedup_cluster is None:
            self._write_record(
                old_id, old, rejected=False, relation="canonical", cluster=cluster, canonical_id=old_id
            )
        return old_id

    def _existing_for_hash(self, column: str, value: str, exclude_id: int | None = None) -> int | None:
        if column not in {"raw_hash", "normalized_hash"}:
            raise ValueError(f"unsupported hash column {column!r}")
        query = f"SELECT id FROM records WHERE {column}=? AND rejected=0 AND canonical_id=id"
        params: tuple[Any, ...]
        if exclude_id is not None:
            query += " AND id<>?"
            params = (value, exclude_id)
        else:
            params = (value,)
        query += " ORDER BY id ASC LIMIT 1"
        row = self.conn.execute(query, params).fetchone()
        return int(row[0]) if row else None

    def _mark_duplicate(self, new_id: int, old_id: int, relation: str, cluster: str) -> int:
        self._observe_overlap(new_id, old_id)
        return self._promote_or_reject(new_id, old_id, relation, cluster)

    def _observe_overlap(self, new_id: int, old_id: int) -> None:
        new = self._read_record(new_id)
        old = self._read_record(old_id)
        if new.source_family != old.source_family:
            self.stats.cross_source_duplicates += 1
        pair = " <-> ".join(sorted((new.source_dataset, old.source_dataset)))
        self.stats.source_pair_overlaps[pair] = self.stats.source_pair_overlaps.get(pair, 0) + 1

    def _attach_rejected_observations(
        self, record_id: int, *, column: str, value: str, relation: str, cluster: str
    ) -> int:
        """Attach earlier rejected observations without making them canonical."""

        if column not in {"raw_hash", "normalized_hash"}:
            raise ValueError(f"unsupported hash column {column!r}")
        count = 0
        cursor = self.conn.execute(
            f"SELECT id FROM records WHERE {column}=? AND id<>? AND rejected=1 "
            "AND canonical_id IS NULL ORDER BY id",
            (value, record_id),
        )
        for (observed_id,) in cursor:
            observed = self._read_record(int(observed_id))
            self._observe_overlap(record_id, int(observed_id))
            self._write_record(
                int(observed_id), observed, rejected=True, relation=relation,
                cluster=cluster, canonical_id=record_id,
            )
            self._repoint_rejected_candidate_indexes(int(observed_id), record_id)
            count += 1
        return count

    def _attach_rejected_identity_observations(
        self, record_id: int, kind: str, value: str
    ) -> int:
        count = 0
        cursor = self.conn.execute(
            "SELECT o.record_id FROM identity_observations o "
            "JOIN records r ON r.id=o.record_id "
            "WHERE o.identity_kind=? AND o.identity_value=? AND o.record_id<>? "
            "AND r.rejected=1 AND r.canonical_id IS NULL ORDER BY o.record_id",
            (kind, value, record_id),
        )
        for (observed_id,) in cursor:
            observed = self._read_record(int(observed_id))
            self._observe_overlap(record_id, int(observed_id))
            self._write_record(
                int(observed_id), observed, rejected=True, relation="identity_duplicate",
                cluster=f"identity:{kind}:{value}", canonical_id=record_id,
            )
            self._repoint_rejected_candidate_indexes(int(observed_id), record_id)
            count += 1
        return count

    def _union_observed_identities(
        self, record_id: int, identities: tuple[tuple[str, str], ...]
    ) -> None:
        """Union every observed identity into the record's admitted cluster."""

        canonical_id = self._resolve_canonical_id(record_id)
        if canonical_id is None:
            return
        for kind, value in identities:
            row = self.conn.execute(
                "SELECT record_id FROM identity_index WHERE identity_kind=? AND identity_value=?",
                (kind, value),
            ).fetchone()
            existing = self._resolve_canonical_id(int(row[0])) if row else None
            if row and existing is None:
                self.conn.execute(
                    "DELETE FROM identity_index WHERE identity_kind=? AND identity_value=?",
                    (kind, value),
                )
            if existing is not None and existing != canonical_id:
                canonical_id = self._mark_duplicate(
                    canonical_id, existing, "identity_duplicate",
                    f"identity:{kind}:{value}",
                )
                self.stats.identity_duplicates += 1
                self.stats.identity_hits[kind] = self.stats.identity_hits.get(kind, 0) + 1
            self.conn.execute(
                "INSERT OR REPLACE INTO identity_index(identity_kind, identity_value, record_id) VALUES(?,?,?)",
                (kind, value, canonical_id),
            )

    def _near_candidate(
        self, record_id: int, signature: tuple[int, ...], packed: bytes
    ) -> tuple[int, float] | None:
        self.stats.lsh_eligible += 1
        candidates: set[int] = set()
        for band in range(self.cfg.bands):
            key = packed[band * self._rows * 8 : (band + 1) * self._rows * 8]
            rows = self.conn.execute(
                "SELECT l.record_id FROM lsh_index l JOIN records r ON r.id=l.record_id "
                "WHERE l.band=? AND l.band_hash=? AND l.band_key=? "
                "AND r.rejected=0 AND r.canonical_id=r.id "
                "ORDER BY l.record_id ASC LIMIT ?",
                (
                    band,
                    _band_hash(key),
                    key,
                    self.cfg.max_candidates_per_band + 1,
                ),
            ).fetchall()
            if len(rows) > self.cfg.max_candidates_per_band:
                self.stats.candidate_truncated += 1
                rows = rows[: self.cfg.max_candidates_per_band]
            candidates.update(int(row[0]) for row in rows)
        candidates.discard(record_id)
        self.stats.candidates += len(candidates)
        self.stats.lsh_candidate_histogram[len(candidates)] = (
            self.stats.lsh_candidate_histogram.get(len(candidates), 0) + 1
        )
        best: tuple[int, float] | None = None
        for candidate_id in sorted(candidates):
            row = self.conn.execute("SELECT signature FROM minhash_sigs WHERE record_id=?", (candidate_id,)).fetchone()
            if row is None:
                continue
            candidate_sig = struct.unpack(f">{self.cfg.num_perm}Q", row[0])
            # Confirmed semantics: verification compares MinHash signatures.
            # It is an estimated Jaccard score, not exact shingle intersection.
            score = estimate_jaccard(signature, candidate_sig)
            if score >= self.cfg.jaccard_threshold and (best is None or (-score, candidate_id) < (-best[1], best[0])):
                best = (candidate_id, score)
        self.conn.execute("INSERT OR REPLACE INTO minhash_sigs(record_id, signature) VALUES(?, ?)", (record_id, packed))
        return best

    def _insert_lsh(self, record_id: int, packed: bytes) -> None:
        self._insert_lsh_signature(record_id, packed)

    def _store_canonical_near_signature(self, record_id: int, detection: str) -> None:
        tokens = _tokens(detection)
        if len(tokens) < self.cfg.min_tokens_for_near_dup:
            return
        packed = _pack_signature(
            self._hasher.signature(_shingles(tokens, self.cfg.shingle_size))
        )
        self.conn.execute(
            "INSERT OR REPLACE INTO minhash_sigs(record_id, signature) VALUES(?, ?)",
            (record_id, packed),
        )
        self._insert_lsh_signature(record_id, packed)

    def add(
        self,
        record: M17Record,
        features: "FeatureBundle | None" = None,
        *,
        source_priority: str | int | None = None,
    ) -> int:
        """Reduce one record using canonical precomputed features.

        Direct store callers may omit ``features``; that compatibility path
        invokes the same public ``compute_features`` function used by the
        pipeline. There is no second normalization or MinHash implementation.
        """

        if features is None:
            from .m17_engine import compute_features

            features = compute_features(record, self.cfg, self._hasher)

        pre_transform_benchmark_block = bool(
            record.rejected
            and record.rejection_reason
            and record.rejection_reason.startswith("benchmark:")
        )
        if not pre_transform_benchmark_block:
            from .m17_engine import apply_features

            apply_features(record, features)
        elif record.content_hash is None:
            record.content_hash = features.raw_hash
        record.extra["source_priority"] = source_priority if source_priority is not None else record.extra.get("source_priority", 50)
        raw_hash = record.content_hash or ""
        normalized_hash = record.normalized_hash
        self.stats.seen += 1
        initially_admitted = self._record_is_admitted(record)
        with self._write_scope():
            cursor = self.conn.execute(
                "INSERT INTO records(document_id, document_json, raw_hash, normalized_hash, source_family, source_priority, source_dataset, split, rejected, relation, cluster, canonical_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    record.document_id,
                    record.to_json(),
                    raw_hash,
                    normalized_hash,
                    record.source_family,
                    self._rank(record, source_priority)[0],
                    record.source_dataset,
                    record.split,
                    int(not initially_admitted),
                    None,
                    None,
                    None,
                ),
            )
            record_id = int(cursor.lastrowid)
            self._write_record(
                record_id,
                record,
                rejected=not initially_admitted,
                relation="canonical" if initially_admitted else record.dedup_relation,
                cluster=record.dedup_cluster,
                canonical_id=record_id if initially_admitted else None,
            )

            old_id = self._existing_for_hash("raw_hash", raw_hash, record_id)
            if old_id is not None:
                self._mark_duplicate(
                    record_id, old_id, "exact_duplicate", f"exact:{raw_hash[:16]}"
                )
                self.stats.exact_duplicates += 1
            elif self._row_is_admitted(record_id):
                self.stats.exact_duplicates += self._attach_rejected_observations(
                    record_id, column="raw_hash", value=raw_hash,
                    relation="exact_duplicate", cluster=f"exact:{raw_hash[:16]}",
                )
            elif normalized_hash:
                old_id = self._existing_for_hash("normalized_hash", normalized_hash, record_id)
                if old_id is not None:
                    self._mark_duplicate(
                        record_id,
                        old_id,
                        "normalized_duplicate",
                        f"normalized:{normalized_hash[:16]}",
                    )
                    self.stats.normalized_duplicates += 1

            # Raw-observation handling above must not suppress normalized
            # canonical matching when no raw observation existed.
            if self._row_is_admitted(record_id) and normalized_hash:
                old_id = self._existing_for_hash("normalized_hash", normalized_hash, record_id)
                current_relation = self.conn.execute(
                    "SELECT relation FROM records WHERE id=?", (record_id,)
                ).fetchone()[0]
                if old_id is not None and current_relation == "canonical":
                    self._mark_duplicate(
                        record_id, old_id, "normalized_duplicate",
                        f"normalized:{normalized_hash[:16]}",
                    )
                    self.stats.normalized_duplicates += 1
                elif current_relation == "canonical":
                    self.stats.normalized_duplicates += self._attach_rejected_observations(
                        record_id, column="normalized_hash", value=normalized_hash,
                        relation="normalized_duplicate",
                        cluster=f"normalized:{normalized_hash[:16]}",
                    )

            identities = features.identities
            self.conn.executemany(
                "INSERT OR IGNORE INTO identity_observations"
                "(identity_kind, identity_value, record_id, authoritative) VALUES(?,?,?,?)",
                [
                    (kind, value, record_id, int(initially_admitted))
                    for kind, value in identities
                ],
            )
            if self._row_is_admitted(record_id):
                for kind, value in identities:
                    row = self.conn.execute(
                        "SELECT record_id FROM identity_index WHERE identity_kind=? AND identity_value=?",
                        (kind, value),
                    ).fetchone()
                    existing = self._resolve_canonical_id(int(row[0])) if row else None
                    if row and existing is None:
                        self.conn.execute(
                            "DELETE FROM identity_index WHERE identity_kind=? AND identity_value=?",
                            (kind, value),
                        )
                    if existing is not None and existing != record_id:
                        self.conn.execute(
                            "UPDATE identity_index SET record_id=? WHERE identity_kind=? AND identity_value=?",
                            (existing, kind, value),
                        )
                        canonical = self._mark_duplicate(
                            record_id,
                            existing,
                            "identity_duplicate",
                            f"identity:{kind}:{value}",
                        )
                        self.stats.identity_duplicates += 1
                        self.stats.identity_hits[kind] = self.stats.identity_hits.get(kind, 0) + 1
                        self.conn.execute(
                            "INSERT OR REPLACE INTO identity_index(identity_kind, identity_value, record_id) VALUES(?,?,?)",
                            (kind, value, canonical),
                        )
                        if canonical != record_id:
                            break
                    else:
                        self.conn.execute(
                            "INSERT OR REPLACE INTO identity_index(identity_kind, identity_value, record_id) VALUES(?,?,?)",
                            (kind, value, record_id),
                        )
                        attached = self._attach_rejected_identity_observations(record_id, kind, value)
                        self.stats.identity_duplicates += attached
                        if attached:
                            self.stats.identity_hits[kind] = self.stats.identity_hits.get(kind, 0) + attached
            else:
                relation = self.conn.execute(
                    "SELECT relation FROM records WHERE id=?", (record_id,)
                ).fetchone()[0]
                if relation is None:
                    for kind, value in identities:
                        row = self.conn.execute(
                            "SELECT record_id FROM identity_index WHERE identity_kind=? AND identity_value=?",
                            (kind, value),
                        ).fetchone()
                        existing = self._resolve_canonical_id(int(row[0])) if row else None
                        if existing is not None:
                            self._mark_duplicate(
                                record_id, existing, "identity_duplicate",
                                f"identity:{kind}:{value}",
                            )
                            self.stats.identity_duplicates += 1
                            self.stats.identity_hits[kind] = self.stats.identity_hits.get(kind, 0) + 1
                            break

            # Hash/near dedup may reject a row before identity processing.
            # Its identities still belong to the admitted canonical cluster;
            # conflicting canonical identities deterministically merge.
            if initially_admitted:
                self._union_observed_identities(record_id, identities)

            near = features.near_dup
            if self._row_is_admitted(record_id) and not pre_transform_benchmark_block and near.eligible:
                candidate = self._near_candidate(
                    record_id, near.signature, near.packed_signature
                )
                if candidate is not None:
                    candidate_id, _score = candidate
                    self._mark_duplicate(
                        record_id,
                        candidate_id,
                        "near_duplicate",
                        f"near:{record.content_hash[:16]}",
                    )
                    self.stats.near_duplicates += 1
                else:
                    self._insert_lsh(record_id, near.packed_signature)
            else:
                self._delete_signature_indexes(record_id)
        return record_id

    def finalize(self) -> None:
        self.stats.unique = int(self.conn.execute(
            "SELECT COUNT(*) FROM records WHERE rejected=0 AND canonical_id=id"
        ).fetchone()[0])
        bucket_row = self.conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(bucket_size), 0) FROM ("
            "SELECT COUNT(*) AS bucket_size FROM lsh_index GROUP BY band, band_key)"
        ).fetchone()
        self.stats.lsh_bucket_count = int(bucket_row[0]) if bucket_row else 0
        self.stats.lsh_peak_bucket = int(bucket_row[1]) if bucket_row else 0
        self.conn.commit()

    @staticmethod
    def _unique_flags(*groups: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        by_key: dict[str, dict[str, Any]] = {}
        for group in groups:
            for flag in group:
                key = json.dumps(flag, ensure_ascii=False, sort_keys=True)
                by_key[key] = dict(flag)
        return [by_key[key] for key in sorted(by_key)]

    def update_record(self, record_id: int, record: M17Record) -> M17Record:
        """Merge post-dedup metadata into one exact row without resetting canonical state."""

        with self._write_scope():
            row = self.conn.execute(
                "SELECT rejected, relation, cluster, canonical_id FROM records WHERE id=?",
                (record_id,),
            ).fetchone()
            if row is None:
                raise KeyError(record_id)
            persisted = self._read_record(record_id)
            persisted.benchmark_overlap_flags = self._unique_flags(
                persisted.benchmark_overlap_flags, record.benchmark_overlap_flags
            )
            persisted.quality_scores.update(record.quality_scores)
            persisted.fim_eligibility = record.fim_eligibility
            persisted.fim_policy = record.fim_policy
            persisted.pipeline_revision = record.pipeline_revision or persisted.pipeline_revision

            was_rejected = bool(row[0])
            if not was_rejected and record.rejected:
                persisted.rejected = True
                persisted.split = record.split
                persisted.rejection_reason = record.rejection_reason
                self.conn.execute("DELETE FROM identity_index WHERE record_id=?", (record_id,))
                self._delete_signature_indexes(record_id)
            else:
                persisted.rejected = was_rejected
                # A duplicate can independently match a post-transform policy
                # gate. Preserve that admission exclusion even though dedup
                # remains its primary audit relation.
                if (
                    was_rejected
                    and record.rejected
                    and record.rejection_reason
                    and record.rejection_reason != persisted.rejection_reason
                    and record.split in {"blocked", "quarantine"}
                ):
                    persisted.split = record.split
                    persisted.quality_scores["admission_blocked_reason"] = record.rejection_reason

            persisted.dedup_relation = row[1]
            persisted.dedup_cluster = row[2]
            self._write_record(
                record_id,
                persisted,
                rejected=persisted.rejected,
                relation=row[1],
                cluster=row[2],
                canonical_id=int(row[3]) if row[3] is not None else None,
            )
            if not was_rejected and persisted.rejected:
                self._promote_after_policy_rejection(record_id)
        return persisted

    def _promote_after_policy_rejection(self, rejected_canonical_id: int) -> int | None:
        """Promote the best still-eligible duplicate after a later policy block."""

        best_id: int | None = None
        best_rank: tuple[int, str, str, str] | None = None
        cursor = self.conn.execute(
            "SELECT id, document_json, source_priority FROM records "
            "WHERE canonical_id=? AND id<>? AND rejected=1 "
            "AND split NOT IN ('blocked', 'quarantine') ORDER BY id",
            (rejected_canonical_id, rejected_canonical_id),
        )
        for candidate_id, payload, priority in cursor:
            candidate = M17Record.from_json(payload)
            if candidate.quality_scores.get("admission_blocked_reason"):
                continue
            rank = self._rank(candidate, int(priority))
            if best_rank is None or rank < best_rank:
                best_id, best_rank = int(candidate_id), rank

        if best_id is None:
            self.conn.execute(
                "UPDATE records SET canonical_id=NULL WHERE canonical_id=?",
                (rejected_canonical_id,),
            )
            self.conn.execute(
                "DELETE FROM identity_index WHERE record_id=?", (rejected_canonical_id,)
            )
            self._delete_signature_indexes(rejected_canonical_id)
            return None

        candidate = self._read_record(best_id)
        candidate.rejection_reason = None
        cluster = candidate.dedup_cluster
        self._write_record(
            best_id, candidate, rejected=False, relation="canonical",
            cluster=cluster, canonical_id=best_id,
        )
        self._repoint_promoted_indexes(
            rejected_canonical_id, best_id, near_promotion=False
        )
        representations = normalize_record(candidate)
        self._write_record(
            best_id, candidate, rejected=False, relation="canonical",
            cluster=cluster, canonical_id=best_id,
        )
        self._store_canonical_near_signature(best_id, representations.detection)
        return best_id

    def iter_record_rows(self, *, include_rejected: bool = False) -> Iterator[tuple[int, M17Record]]:
        """Keyset-paginate rows so callers may safely update while iterating."""

        last_id = 0
        page_size = 512
        while True:
            query = "SELECT id, document_json FROM records WHERE id>?"
            if not include_rejected:
                query += " AND rejected=0 AND canonical_id=id"
            query += " ORDER BY id ASC LIMIT ?"
            page = self.conn.execute(query, (last_id, page_size)).fetchall()
            if not page:
                return
            for record_id, payload in page:
                last_id = int(record_id)
                yield last_id, M17Record.from_json(payload)

    def iter_records(
        self, *, include_rejected: bool = False, training_only: bool = False
    ) -> Iterator[M17Record]:
        query = "SELECT document_json FROM records"
        clauses: list[str] = []
        if training_only or not include_rejected:
            clauses.append("rejected=0 AND canonical_id=id")
        if training_only:
            clauses.append("split IN ('train', 'validation')")
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id ASC"
        for (payload,) in self.conn.execute(query):
            yield M17Record.from_json(payload)

    def validate_integrity(self) -> dict[str, int]:
        """Cheap indexed/linear integrity audit for CI and pilot checkpoints."""

        errors: list[str] = []
        rows_checked = 0
        for row in self.conn.execute(
            "SELECT id, document_json, split, rejected, relation, cluster, canonical_id FROM records ORDER BY id"
        ):
            record_id, payload, split, rejected, relation, cluster, canonical_id = row
            record = M17Record.from_json(payload)
            rows_checked += 1
            if record.split != split:
                errors.append(f"row {record_id}: split mismatch")
            if record.rejected != bool(rejected):
                errors.append(f"row {record_id}: rejected mismatch")
            if record.dedup_relation != relation:
                errors.append(f"row {record_id}: relation mismatch")
            if record.dedup_cluster != cluster:
                errors.append(f"row {record_id}: cluster mismatch")
            if not rejected and (canonical_id is None or int(canonical_id) != int(record_id)):
                errors.append(f"row {record_id}: admitted row is not self-canonical")
            if not rejected and relation != "canonical":
                errors.append(f"row {record_id}: admitted row relation is not canonical")
            record.validate_json_schema()

        invalid_canonical_refs = int(self.conn.execute(
            "SELECT COUNT(*) FROM records child JOIN records parent ON parent.id=child.canonical_id "
            "WHERE child.canonical_id IS NOT NULL AND child.canonical_id<>child.id "
            "AND (parent.rejected<>0 OR parent.canonical_id<>parent.id)"
        ).fetchone()[0])
        dangling_canonical_refs = int(self.conn.execute(
            "SELECT COUNT(*) FROM records child LEFT JOIN records parent ON parent.id=child.canonical_id "
            "WHERE child.canonical_id IS NOT NULL AND parent.id IS NULL"
        ).fetchone()[0])
        if invalid_canonical_refs:
            errors.append(f"records: {invalid_canonical_refs} invalid canonical references")
        if dangling_canonical_refs:
            errors.append(f"records: {dangling_canonical_refs} dangling canonical references")

        semantic_identity_errors = 0
        for kind, value, observed_id in self.conn.execute(
            "SELECT identity_kind, identity_value, record_id "
            "FROM identity_observations WHERE authoritative=1 ORDER BY 1,2,3"
        ):
            expected = self._resolve_canonical_id(int(observed_id))
            if expected is None:
                continue
            row = self.conn.execute(
                "SELECT record_id FROM identity_index WHERE identity_kind=? AND identity_value=?",
                (kind, value),
            ).fetchone()
            actual = self._resolve_canonical_id(int(row[0])) if row else None
            if actual != expected:
                semantic_identity_errors += 1
        if semantic_identity_errors:
            errors.append(
                f"identity_observations: {semantic_identity_errors} cluster/index mismatches"
            )

        for table in ("identity_index", "lsh_index", "minhash_sigs"):
            count = int(self.conn.execute(
                f"SELECT COUNT(*) FROM {table} i LEFT JOIN records r ON r.id=i.record_id "
                "WHERE r.id IS NULL OR r.rejected<>0 OR r.canonical_id<>r.id"
            ).fetchone()[0])
            if count:
                errors.append(f"{table}: {count} invalid canonical references")
        if errors:
            raise AssertionError("; ".join(errors))
        return {"records_checked": rows_checked, "errors": 0}


def deduplicate_records_to_sqlite(
    records: Iterable[M17Record], db_path: str | Path, cfg: GlobalDedupConfig | None = None
) -> GlobalDedupStore:
    store = GlobalDedupStore(db_path, cfg)
    for record in records:
        store.add(record)
    store.finalize()
    return store


__all__ = [
    "GlobalDedupConfig",
    "GlobalDedupStats",
    "GlobalDedupStore",
    "deduplicate_records_to_sqlite",
    "identity_pairs",
]
