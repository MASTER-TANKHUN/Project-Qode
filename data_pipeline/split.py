"""Train/validation splitting — repository-disjoint, deterministic.

Master plan §26.4:

    Primary validation must be repository-disjoint. A random chunk split is
    inadequate because near-identical code from the same repository can make
    architecture differences look better than they are.

and §13.4: never let before/after versions of the same patch leak across train
and eval.

This module therefore splits on a **lineage key**, not on records:

    lineage = explicit lineage override
              -> else near-duplicate cluster
              -> else repository_id

Assigning by near-dup cluster (not merely by repository) closes a leak the
repository rule alone does not: a file vendored into two different repositories
would otherwise be free to land on both sides of the split. Because the cluster
id is derived from content, both copies share a lineage and therefore a split.

Assignment is a pure function of the lineage key and the seed -- no RNG state,
no ordering dependence, no dependence on how many records exist. Re-running on a
grown corpus leaves previously-assigned lineages where they were.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .schema import DataRecord, stable_hash

TRAIN = "train"
VALIDATION = "validation"
EXCLUDED = "excluded"

_RESOLUTION = 1_000_000  # assignment granularity


@dataclass
class SplitConfig:
    seed: int = 20260809
    validation_fraction: float = 0.05
    # Reserved hooks required by the task spec. Empty by default; the pipeline
    # fills them from local, git-ignored exclusion lists (see exclusions.py).
    excluded_repositories: frozenset[str] = frozenset()
    excluded_content_hashes: frozenset[str] = frozenset()
    excluded_path_globs: tuple[str, ...] = ()
    # Time-based cutoff hook: records with commit_or_time >= cutoff go to
    # validation regardless of hash. None disables it.
    time_cutoff: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in [0, 1)")


def lineage_key(record: DataRecord) -> str:
    """The unit that must not straddle the split.

    Order matters: an explicit lineage wins, then content-derived near-dup
    cluster, then repository. See module docstring for why cluster outranks
    repository.
    """
    explicit = record.extra.get("lineage_id") if record.extra else None
    if explicit:
        return f"lineage:{explicit}"
    if record.near_dup_cluster:
        return f"cluster:{record.near_dup_cluster}"
    return f"repo:{record.repository_id}"


def assign_split(key: str, cfg: SplitConfig) -> str:
    """Pure, seeded, order-independent assignment for one lineage key."""
    bucket = stable_hash(str(cfg.seed), key) % _RESOLUTION
    return VALIDATION if bucket < cfg.validation_fraction * _RESOLUTION else TRAIN


@dataclass
class SplitStats:
    train_records: int = 0
    validation_records: int = 0
    excluded_records: int = 0
    train_repositories: set[str] = field(default_factory=set)
    validation_repositories: set[str] = field(default_factory=set)
    train_lineages: int = 0
    validation_lineages: int = 0
    train_bytes: int = 0
    validation_bytes: int = 0
    exclusion_reasons: Counter = field(default_factory=Counter)

    def to_dict(self) -> dict:
        total = self.train_records + self.validation_records
        return {
            "train_records": self.train_records,
            "validation_records": self.validation_records,
            "excluded_records": self.excluded_records,
            "train_repositories": len(self.train_repositories),
            "validation_repositories": len(self.validation_repositories),
            "train_lineages": self.train_lineages,
            "validation_lineages": self.validation_lineages,
            "train_bytes": self.train_bytes,
            "validation_bytes": self.validation_bytes,
            "validation_record_fraction": (self.validation_records / total) if total else None,
            "repository_overlap": sorted(
                self.train_repositories & self.validation_repositories
            ),
            "exclusion_reasons": dict(self.exclusion_reasons.most_common()),
        }


def _path_excluded(path: str, globs: Sequence[str]) -> bool:
    from fnmatch import fnmatch

    normalized = path.replace("\\", "/")
    return any(fnmatch(normalized, pattern) for pattern in globs)


def split_records(
    records: Iterable[DataRecord], cfg: SplitConfig | None = None
) -> tuple[list[DataRecord], SplitStats]:
    """Assign every record a split. Rejected records get None.

    A repository is assigned as a whole even when its files land in different
    near-dup clusters: the first lineage decision for a repository wins, and
    every later lineage from that repository inherits it. Without this, a
    repository whose files fall into several clusters could be split across the
    boundary -- which is exactly what §26.4 forbids.
    """
    cfg = cfg or SplitConfig()
    stats = SplitStats()
    out: list[DataRecord] = []

    repo_decision: dict[str, str] = {}
    lineages_seen: dict[str, str] = {}

    materialized = list(records)

    # Deterministic pass order so "first lineage wins" is reproducible.
    for record in sorted(
        materialized, key=lambda r: (r.repository_id, r.file_path, r.content_hash or "")
    ):
        if record.rejected:
            record.split = None
            continue

        reason = None
        if record.repository_id in cfg.excluded_repositories:
            reason = "excluded_repository"
        elif record.content_hash and record.content_hash in cfg.excluded_content_hashes:
            reason = "excluded_content_hash"
        elif cfg.excluded_path_globs and _path_excluded(record.file_path, cfg.excluded_path_globs):
            reason = "excluded_path"
        if reason:
            record.split = EXCLUDED
            record.rejected = True
            record.rejection_reason = reason
            stats.excluded_records += 1
            stats.exclusion_reasons[reason] += 1
            continue

        decided = repo_decision.get(record.repository_id)
        if decided is None:
            key = lineage_key(record)
            if cfg.time_cutoff and record.commit_or_time and record.commit_or_time >= cfg.time_cutoff:
                decided = VALIDATION
            else:
                decided = assign_split(key, cfg)
            repo_decision[record.repository_id] = decided
            lineages_seen[key] = decided
        record.split = decided

    # Cluster-level enforcement: a near-dup cluster spanning two repositories
    # that were assigned differently would leak. Collapse such clusters onto a
    # single side (train wins -- keeping validation clean is the priority).
    cluster_sides: dict[str, set[str]] = defaultdict(set)
    for record in materialized:
        if record.split in (TRAIN, VALIDATION) and record.near_dup_cluster:
            cluster_sides[record.near_dup_cluster].add(record.split)
    contested = {c for c, sides in cluster_sides.items() if len(sides) > 1}
    if contested:
        for record in materialized:
            if record.near_dup_cluster in contested and record.split == VALIDATION:
                record.split = TRAIN
                repo_decision[record.repository_id] = TRAIN
        # A repository forced to train must move entirely.
        for record in materialized:
            if record.split == VALIDATION and repo_decision.get(record.repository_id) == TRAIN:
                record.split = TRAIN

    for record in materialized:
        out.append(record)
        if record.split == TRAIN:
            stats.train_records += 1
            stats.train_repositories.add(record.repository_id)
            stats.train_bytes += record.n_bytes
        elif record.split == VALIDATION:
            stats.validation_records += 1
            stats.validation_repositories.add(record.repository_id)
            stats.validation_bytes += record.n_bytes

    stats.train_lineages = sum(1 for v in lineages_seen.values() if v == TRAIN)
    stats.validation_lineages = sum(1 for v in lineages_seen.values() if v == VALIDATION)
    return out, stats


def split_quality_warnings(stats: SplitStats, cfg: SplitConfig) -> list[str]:
    """Non-fatal warnings about a split that is technically valid but unusable.

    Repository-level assignment is coarse: with N repositories the achieved
    fraction can only take N+1 values, so a 5% target over 4 repositories is
    either 0% or 25%. That is not a bug in the splitter -- but on a real corpus
    a large deviation *would* indicate one (a single repository swallowing the
    corpus, or repository_id collapsing to a constant), so it is worth saying
    out loud either way rather than leaving the reader to notice.
    """
    warnings: list[str] = []
    total = stats.train_records + stats.validation_records
    if total == 0:
        return ["split produced no usable records at all"]

    achieved = stats.validation_records / total
    n_repos = len(stats.train_repositories | stats.validation_repositories)

    if stats.validation_records == 0:
        warnings.append(
            f"validation split is EMPTY: {n_repos} repositories cannot be split "
            f"at a {cfg.validation_fraction:.0%} target. Held-out evaluation is "
            "impossible on this corpus."
        )
    elif stats.train_records == 0:
        warnings.append("train split is EMPTY -- every repository landed in validation.")
    elif abs(achieved - cfg.validation_fraction) > max(0.10, cfg.validation_fraction):
        warnings.append(
            f"achieved validation fraction {achieved:.1%} is far from the "
            f"{cfg.validation_fraction:.0%} target, because splitting is "
            f"repository-level and there are only {n_repos} repositories. "
            "Expected on a small corpus; investigate on a large one."
        )
    if 0 < n_repos < 10:
        warnings.append(
            f"only {n_repos} repositories: the achieved fraction is quantized to "
            f"multiples of ~{1 / n_repos:.0%} and cannot track any target closely."
        )
    return warnings


def verify_disjoint(records: Iterable[DataRecord]) -> None:
    """Raise if the repository-disjointness invariant is violated.

    Called by the pipeline after splitting. This is an assertion about the
    corpus, not a test helper -- a violation here invalidates every downstream
    validation number, so it must fail loudly rather than warn.
    """
    sides: dict[str, set[str]] = defaultdict(set)
    clusters: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record.split in (TRAIN, VALIDATION):
            sides[record.repository_id].add(record.split)
            if record.near_dup_cluster:
                clusters[record.near_dup_cluster].add(record.split)

    bad_repos = sorted(r for r, s in sides.items() if len(s) > 1)
    if bad_repos:
        raise AssertionError(
            f"repository-disjointness violated: {len(bad_repos)} repositories in "
            f"both splits, e.g. {bad_repos[:5]}"
        )
    bad_clusters = sorted(c for c, s in clusters.items() if len(s) > 1)
    if bad_clusters:
        raise AssertionError(
            f"near-duplicate cluster spans both splits: e.g. {bad_clusters[:5]}"
        )
