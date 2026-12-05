"""Pipeline orchestration: ingest -> filter -> dedup -> exclude -> split.

Keeps the stages in one place so the ordering constraints are visible:

* filters run **before** dedup, so a rejected file cannot become the
  representative of a near-duplicate cluster;
* dedup runs **before** split, because the split's lineage key uses the
  near-duplicate cluster to stop vendored copies straddling the boundary;
* exclusions are applied inside the split stage, so an excluded repository is
  removed before it can influence any assignment.

Every stage returns statistics. Nothing is dropped without attribution.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .dedup import DedupConfig, Deduplicator, DedupStats
from .exclusions import ExclusionLists, load_exclusions
from .filters import FilterConfig, FilterStats, apply_filters
from .ingest import Source
from .schema import DataRecord, content_hash, write_jsonl
from .split import SplitConfig, SplitStats, split_records, verify_disjoint


@dataclass
class PipelineConfig:
    filters: FilterConfig = field(default_factory=FilterConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    exclusion_dir: str | None = None

    def to_dict(self) -> dict:
        return {
            "filters": self.filters.to_dict(),
            "dedup": {
                "num_perm": self.dedup.num_perm,
                "bands": self.dedup.bands,
                "shingle_size": self.dedup.shingle_size,
                "jaccard_threshold": self.dedup.jaccard_threshold,
                "seed": self.dedup.seed,
            },
            "split": {
                "seed": self.split.seed,
                "validation_fraction": self.split.validation_fraction,
                "time_cutoff": self.split.time_cutoff,
            },
        }


@dataclass
class StageTimings:
    """Per-stage wall clock and peak process memory.

    Separate from the stage statistics on purpose: the statistics describe the
    corpus and must be reproducible, these describe the run and are not.
    """

    ingest_seconds: float = 0.0
    filter_seconds: float = 0.0
    dedup_seconds: float = 0.0
    split_seconds: float = 0.0
    total_seconds: float = 0.0
    peak_rss_bytes: int | None = None

    def to_dict(self) -> dict:
        return {
            "ingest_seconds": round(self.ingest_seconds, 3),
            "filter_seconds": round(self.filter_seconds, 3),
            "dedup_seconds": round(self.dedup_seconds, 3),
            "split_seconds": round(self.split_seconds, 3),
            "total_seconds": round(self.total_seconds, 3),
            "peak_rss_bytes": self.peak_rss_bytes,
            "peak_rss_gib": (
                round(self.peak_rss_bytes / 1024**3, 3)
                if self.peak_rss_bytes is not None
                else None
            ),
        }


def _peak_rss() -> int | None:
    """Peak working set, or None if it cannot be measured honestly.

    Windows exposes a true peak (`peak_wset`); on Linux `memory_info().rss` is
    only the *current* value, so returning it as a peak would be a fabricated
    statistic. None is the correct answer there.
    """
    try:
        import psutil
    except ImportError:
        return None
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    return int(peak) if peak is not None else None


@dataclass
class PipelineResult:
    records: list[DataRecord]
    filter_stats: FilterStats
    dedup_stats: DedupStats
    split_stats: SplitStats
    exclusions: ExclusionLists
    config: PipelineConfig
    timings: StageTimings = field(default_factory=StageTimings)

    @property
    def accepted(self) -> list[DataRecord]:
        return [r for r in self.records if not r.rejected]

    def by_split(self, split: str) -> list[DataRecord]:
        return [r for r in self.records if r.split == split and not r.rejected]


def run_pipeline(
    sources: Sequence[Source] | Source,
    cfg: PipelineConfig | None = None,
) -> PipelineResult:
    cfg = cfg or PipelineConfig()
    if isinstance(sources, Source):
        sources = [sources]

    timings = StageTimings()
    t_start = time.perf_counter()

    # ---- ingest ----
    records: list[DataRecord] = []
    for source in sources:
        for record in source.records():
            if record.content_hash is None and record.content:
                record.content_hash = content_hash(record.content)
            records.append(record)
    t_ingest = time.perf_counter()
    timings.ingest_seconds = t_ingest - t_start

    # ---- filter ----
    filter_stats = FilterStats()
    for record in records:
        if record.rejected:
            # already rejected at ingest (e.g. undecodable); still account for it
            filter_stats.record(record, record.rejection_reason or "ingest_rejected")
            continue
        apply_filters(record, cfg.filters, filter_stats)
    t_filter = time.perf_counter()
    timings.filter_seconds = t_filter - t_ingest

    # ---- dedup ----
    records, dedup_stats = Deduplicator(cfg.dedup).run(records)
    t_dedup = time.perf_counter()
    timings.dedup_seconds = t_dedup - t_filter

    # ---- exclusions + split ----
    exclusions = load_exclusions(cfg.exclusion_dir)
    split_cfg = SplitConfig(
        seed=cfg.split.seed,
        validation_fraction=cfg.split.validation_fraction,
        excluded_repositories=exclusions.repositories or cfg.split.excluded_repositories,
        excluded_content_hashes=exclusions.content_hashes or cfg.split.excluded_content_hashes,
        excluded_path_globs=exclusions.path_globs or cfg.split.excluded_path_globs,
        time_cutoff=cfg.split.time_cutoff,
    )
    records, split_stats = split_records(records, split_cfg)

    # Hard invariant, not a warning: a violation invalidates every downstream
    # validation number (§26.4).
    verify_disjoint(records)

    timings.split_seconds = time.perf_counter() - t_dedup
    timings.total_seconds = time.perf_counter() - t_start
    timings.peak_rss_bytes = _peak_rss()

    return PipelineResult(
        records=records,
        filter_stats=filter_stats,
        dedup_stats=dedup_stats,
        split_stats=split_stats,
        exclusions=exclusions,
        config=cfg,
        timings=timings,
    )


def write_outputs(result: PipelineResult, output_dir: str | Path) -> dict[str, int]:
    """Write train/validation/rejected JSONL. Rejected records are kept so the
    corpus is auditable after the fact."""
    out = Path(output_dir)
    written = {
        "train": write_jsonl(result.by_split("train"), out / "train.jsonl"),
        "validation": write_jsonl(result.by_split("validation"), out / "validation.jsonl"),
        "rejected": write_jsonl(
            [r for r in result.records if r.rejected], out / "rejected.jsonl"
        ),
    }
    return written
