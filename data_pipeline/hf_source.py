"""Bounded ingestion from a HuggingFace-hosted parquet dataset.

M1 shipped `HuggingFaceDatasetSource` as an interface that raises, because the
M1 scope forbade downloads. M1.5 needs *some* real code, so this is the smallest
adapter that can supply it -- and the smallest one that can be trusted not to
pull a terabyte.

Three properties are load-bearing:

* **Bounded by construction.** The unit of download is one parquet shard, and
  every run declares `max_bytes` / `max_records` / `max_shards` explicitly.
  There is no "iterate until done" path. `IngestLimits` has no default that
  would let an unattended run grow without a ceiling.
* **Offline by default.** `allow_download=False` unless a caller says otherwise,
  so tests and accidental imports cannot reach the network. Tests build a local
  parquet fixture and pass it through `local_files`.
* **Provenance is copied, never invented.** `repository_id` and `license` come
  from the dataset's own columns. If a column is absent the field stays `None`
  and the license filter rejects it as unknown -- which is the correct outcome,
  not a problem to work around.

`datasets` is deliberately not a dependency: `huggingface_hub` fetches the shard
and `pyarrow` streams it in record batches, so peak memory is one batch rather
than one shard.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator, Sequence

_SUBSAMPLE_MOD = 1_000_000


def _keep_row(shard: str, row: int, keep_below: int) -> bool:
    """Deterministic uniform subsample gate.

    Keyed on (shard, row index) rather than drawn from an RNG, so the sample is
    identical across runs, machines, batch sizes and interruptions -- and so two
    runs at different sample rates are nested rather than unrelated.
    """
    digest = hashlib.blake2b(f"{shard}:{row}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % _SUBSAMPLE_MOD < keep_below

from .ingest import Source
from .language import classify_source_type, detect_language
from .schema import DataRecord, content_hash


@dataclass(frozen=True)
class IngestLimits:
    """Hard ceilings. Every field is required to be thought about; the defaults
    are small on purpose, so forgetting to set one costs a short run rather than
    a hundred gigabytes."""

    max_bytes: int = 64 * 1024 * 1024
    max_records: int = 50_000
    max_shards: int = 1
    max_repositories: int | None = None
    # Fraction of rows to keep, applied by a deterministic per-row hash across
    # the WHOLE shard rather than by stopping early.
    #
    # This is not a performance knob, it is a correctness one. Rows in
    # codeparrot/github-code are clustered by license: in shard 00000, rows
    # 0-6,000 are ~97% MIT and rows 6,000-10,000 are ~95% GPL. A prefix sample
    # -- which is what any "stop when max_bytes is reached" reader produces --
    # therefore samples the license distribution catastrophically wrongly, and
    # license retention is the headline number of this whole exercise. A
    # 100 MB prefix of this shard measured 99.9% permissive; the shard is 67%.
    sample_rate: float = 1.0
    # Per-file ceiling applied at ingest. The filter chain has its own
    # `max_bytes`, but rejecting a 40 MB minified blob before it is decoded and
    # hashed is cheaper than rejecting it afterwards.
    max_file_bytes: int = 1024 * 1024

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ColumnMap:
    """Dataset column -> DataRecord field.

    `repository` and `license` are the two that matter: the split (§26.4) and
    the license filter both depend on them, and neither can be reconstructed
    after ingestion.
    """

    content: str
    repository: str
    path: str
    license: str | None = None
    language: str | None = None
    size: str | None = None

    def columns(self) -> list[str]:
        names = [self.content, self.repository, self.path]
        names += [c for c in (self.license, self.language, self.size) if c]
        return names


# Layouts verified by reading the parquet schema at the pinned revision, NOT by
# trusting the dataset card. For codeparrot/github-code the card documents
# columns `code` and `language`; the parquet files actually carry `content` and
# have no language column at all (the `datasets` loading script renames the
# first and derives the second from the file extension). A card-derived column
# map would have failed loudly on `code`, but a card-derived *language* column
# would have silently produced None for every record.
KNOWN_LAYOUTS: dict[str, ColumnMap] = {
    "codeparrot/github-code": ColumnMap(
        content="content", repository="repo_name", path="path",
        license="license", language=None, size="size",
    ),
    "codeparrot/github-code-clean": ColumnMap(
        content="content", repository="repo_name", path="path",
        license="license", language=None, size="size",
    ),
}


@dataclass
class IngestStats:
    shards_read: int = 0
    rows_scanned: int = 0
    rows_yielded: int = 0
    rows_skipped_too_large: int = 0
    rows_skipped_empty: int = 0
    rows_skipped_repo_cap: int = 0
    rows_skipped_subsample: int = 0
    bytes_yielded: int = 0
    repositories: int = 0
    stop_reason: str = "not_started"

    @property
    def truncated(self) -> bool:
        """True when a ceiling stopped the scan early.

        A truncated scan is a *prefix* of the shard, and this dataset's shards
        are license-clustered, so a truncated sample's license mix cannot be
        read as representative. Reports must surface this, not bury it.
        """
        return self.stop_reason in ("max_bytes", "max_records")

    def to_dict(self) -> dict:
        return asdict(self)


class HFParquetSource(Source):
    """Stream a bounded prefix of a parquet-backed HuggingFace dataset.

    The sample is a *prefix* of the selected shards, not a random sample of the
    dataset. That is a deliberate trade (a random sample over 1126 shards means
    touching 1126 shards) but it is a real sampling bias: shard-local repository
    clustering will be over-represented relative to the full corpus. Every
    report built on this adapter has to say so.
    """

    name = "hf_parquet"

    def __init__(
        self,
        dataset: str,
        limits: IngestLimits,
        columns: ColumnMap | None = None,
        revision: str = "main",
        shard_files: Sequence[str] | None = None,
        local_files: Sequence[str | Path] | None = None,
        allow_download: bool = False,
        cache_dir: str | Path | None = None,
    ):
        self.dataset = dataset
        self.limits = limits
        self.revision = revision
        self.shard_files = list(shard_files) if shard_files else None
        self.local_files = [Path(p) for p in local_files] if local_files else None
        self.allow_download = allow_download
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.stats = IngestStats()

        if columns is not None:
            self.columns = columns
        elif dataset in KNOWN_LAYOUTS:
            self.columns = KNOWN_LAYOUTS[dataset]
        else:
            raise ValueError(
                f"no column map known for {dataset!r}; pass columns=ColumnMap(...) "
                "explicitly rather than guessing which column holds the license"
            )

    # -- shard resolution ---------------------------------------------------

    def _resolve_shards(self) -> list[Path]:
        if self.local_files:
            return sorted(self.local_files)[: self.limits.max_shards]

        from huggingface_hub import hf_hub_download

        names = self.shard_files
        if names is None:
            raise ValueError(
                "shard_files must be given explicitly. Listing and taking 'the "
                "first N' silently couples the sample to repository ordering; "
                "a run should record exactly which shards it read."
            )
        names = sorted(names)[: self.limits.max_shards]

        paths = []
        for name in names:
            paths.append(
                Path(
                    hf_hub_download(
                        repo_id=self.dataset,
                        filename=name,
                        repo_type="dataset",
                        revision=self.revision,
                        cache_dir=self.cache_dir,
                        local_files_only=not self.allow_download,
                    )
                )
            )
        return paths

    # -- iteration ----------------------------------------------------------

    def records(self) -> Iterator[DataRecord]:
        import pyarrow.parquet as pq

        lim = self.limits
        cols = self.columns
        st = self.stats = IngestStats()
        seen_repos: dict[str, int] = {}

        keep_below = int(max(0.0, min(1.0, lim.sample_rate)) * _SUBSAMPLE_MOD)

        for shard in self._resolve_shards():
            st.shards_read += 1
            pf = pq.ParquetFile(shard)
            shard_name = shard.name
            row_index = -1

            for batch in pf.iter_batches(batch_size=512, columns=cols.columns()):
                table = batch.to_pydict()
                n = len(table[cols.content])
                for i in range(n):
                    row_index += 1
                    if st.rows_yielded >= lim.max_records:
                        st.stop_reason = "max_records"
                        st.repositories = len(seen_repos)
                        return
                    if st.bytes_yielded >= lim.max_bytes:
                        st.stop_reason = "max_bytes"
                        st.repositories = len(seen_repos)
                        return

                    if keep_below < _SUBSAMPLE_MOD and not _keep_row(
                        shard_name, row_index, keep_below
                    ):
                        st.rows_skipped_subsample += 1
                        continue

                    st.rows_scanned += 1
                    text = table[cols.content][i]
                    if not text:
                        st.rows_skipped_empty += 1
                        continue
                    n_bytes = len(text.encode("utf-8", errors="ignore"))
                    if n_bytes > lim.max_file_bytes:
                        st.rows_skipped_too_large += 1
                        continue

                    repo = table[cols.repository][i] or "unknown_repository"
                    if repo not in seen_repos:
                        if (
                            lim.max_repositories is not None
                            and len(seen_repos) >= lim.max_repositories
                        ):
                            st.rows_skipped_repo_cap += 1
                            continue
                        seen_repos[repo] = 1

                    file_path = table[cols.path][i] or ""
                    src_license = table[cols.license][i] if cols.license else None
                    src_language = table[cols.language][i] if cols.language else None

                    language = detect_language(file_path, text)
                    st.rows_yielded += 1
                    st.bytes_yielded += n_bytes

                    yield DataRecord(
                        source=f"{self.name}:{self.dataset}",
                        repository_id=repo,
                        file_path=file_path,
                        content=text,
                        # Copied from the dataset. Repo-level attribution, which
                        # the report must qualify -- it is not per-file review.
                        license=(src_license or "").strip().lower() or None,
                        language=language,
                        source_type=classify_source_type(file_path, language),
                        content_hash=content_hash(text),
                        execution_available=None,
                        extra={
                            "hf_dataset": self.dataset,
                            "hf_revision": self.revision,
                            "hf_shard": shard_name,
                            # None for github-code: the parquet has no language
                            # column, so `language` above is OUR extension-based
                            # label with no independent source label to check it
                            # against. Recorded as None rather than omitted, so
                            # the report can say which it is.
                            "source_language": src_language,
                            "source_license_raw": src_license,
                        },
                    )

        st.stop_reason = "exhausted"
        st.repositories = len(seen_repos)

    def describe(self) -> dict:
        return {
            "adapter": self.name,
            "dataset": self.dataset,
            "revision": self.revision,
            "shards": self.shard_files or [str(p) for p in (self.local_files or [])],
            "limits": self.limits.to_dict(),
            "columns": asdict(self.columns),
            "allow_download": self.allow_download,
        }
