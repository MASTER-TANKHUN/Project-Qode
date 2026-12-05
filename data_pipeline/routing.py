"""Deterministic one-record-one-primary-route classification and accounting."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Callable, Iterable

from .schema_v2 import M17Record

LEVEL1_TARGETS = {
    "language": 42.0,
    "knowledge": 26.0,
    "code": 29.0,
    "specialized_synthetic": 3.0,
}
EFFECTIVE_TARGETS = {
    "thai_natural_language": 17.0,
    "english_natural_language": 45.0,
    "non_synthetic_code_swe": 27.0,
    "non_synthetic_symbolic_math": 6.0,
    "all_synthetic": 5.0,
}


@dataclass(frozen=True)
class PrimaryRoute:
    domain: str
    subroute: str

    @property
    def name(self) -> str:
        return f"{self.domain}.{self.subroute}"


def _looks_wikipedia(record: M17Record) -> bool:
    source = f"{record.source_dataset} {record.source_family} {record.subdomain}".lower()
    return "wiki" in source or "wikidata" in source


def _looks_readme(record: M17Record) -> bool:
    return PurePosixPath((record.file_path or "").replace("\\", "/")).name.lower() in {
        "readme", "readme.md", "readme.rst", "contributing.md", "api.md",
    }


def classify_primary_route(record: M17Record) -> PrimaryRoute:
    """Assign exactly one route using explicit type/domain before heuristics."""

    # Verified synthetic code/repair/execution remains inside the exclusive
    # Code/SWE level-1 mixture. Synthetic exposure is tracked independently.
    if record.record_type == "synthetic_code" or (
        record.synthetic and record.record_type in {"repair", "execution_trace"}
    ):
        mapping = {
            "synthetic_code": "synthetic_verified",
            "repair": "repair",
            "execution_trace": "execution",
        }
        return PrimaryRoute("code", mapping[record.record_type])

    if record.synthetic or record.domain == "specialized_synthetic" or record.record_type == "synthetic_text":
        route = record.subdomain if record.subdomain not in {"", "unknown"} else ("synthetic_code" if record.is_code_like else "grounded_educational")
        return PrimaryRoute("specialized_synthetic", route)

    if record.is_code_like:
        if record.record_type == "documentation" or _looks_readme(record):
            return PrimaryRoute("code", "docs")
        mapping = {
            "source_code": "source",
            "repository_pack": "repository_context",
            "test": "tests",
            "config_build": "config_build",
            "commit_diff": "commits_diffs",
            "issue_pr_review": "issues_pr_review",
            "repair": "repair",
            "execution_trace": "execution",
            "algorithm": "algorithmic",
        }
        return PrimaryRoute("code", mapping.get(record.record_type, record.subdomain if record.subdomain != "unknown" else "source"))

    if record.record_type in {"math", "academic", "knowledge_text", "structured_fact", "algorithm"} or record.domain == "knowledge":
        if record.record_type == "math" or record.subdomain in {"math", "natural_mathematics", "verified_math_reasoning"}:
            return PrimaryRoute("knowledge", "natural_mathematics")
        if record.record_type == "academic" or record.subdomain in {"academic", "academic_papers"}:
            return PrimaryRoute("knowledge", "academic_papers")
        if _looks_wikipedia(record):
            return PrimaryRoute("knowledge", "wikipedia_wikidata")
        return PrimaryRoute("knowledge", record.subdomain if record.subdomain != "unknown" else "general_educational_web")

    if record.language in {"mul", "th-en", "th_en"} or (record.code_switch_score or 0.0) >= 0.25:
        return PrimaryRoute("language", "bilingual_codeswitch")
    if record.language == "th" or (record.thai_script_ratio or 0.0) >= 0.50:
        return PrimaryRoute("language", record.subdomain if record.subdomain != "unknown" else "thai_web")
    return PrimaryRoute("language", record.subdomain if record.subdomain != "unknown" else "english_web")


def assign_primary_route(record: M17Record) -> PrimaryRoute:
    route = classify_primary_route(record)
    previous = record.quality_scores.get("primary_route") or record.extra.get("primary_route")
    if previous is not None and previous != route.name:
        # Reclassification must be explicit; silent double accounting is worse
        # than a hard failure.
        raise ValueError(f"record already has conflicting primary route {previous!r} vs {route.name!r}")
    record.extra["primary_route"] = route.name
    record.quality_scores["primary_route"] = route.name
    record.extra.setdefault("secondary_tags", [])
    return route


def classify_effective_class(record: M17Record) -> str:
    """Assign exactly one effective accounting class, separate from level-1."""

    if record.synthetic or record.record_type in {"synthetic_text", "synthetic_code"}:
        return "all_synthetic"
    route = classify_primary_route(record)
    if route.domain == "code":
        return "non_synthetic_code_swe"
    if route.domain == "knowledge" and (
        record.record_type == "math"
        or record.subdomain in {"math", "mathematics", "natural_mathematics", "verified_math_reasoning", "formal_mathematics"}
    ):
        return "non_synthetic_symbolic_math"
    if record.language == "th" or (record.thai_script_ratio or 0.0) >= 0.50:
        return "thai_natural_language"
    return "english_natural_language"


def assign_effective_class(record: M17Record) -> str:
    effective = classify_effective_class(record)
    previous = record.quality_scores.get("effective_class")
    if previous is not None and previous != effective:
        raise ValueError(f"record already has conflicting effective class {previous!r} vs {effective!r}")
    record.quality_scores["effective_class"] = effective
    return effective


@dataclass
class RouteCounter:
    raw_source: Counter[str] = field(default_factory=Counter)
    accepted_pre_dedup: Counter[str] = field(default_factory=Counter)
    post_intra_source_dedup: Counter[str] = field(default_factory=Counter)
    post_global_dedup: Counter[str] = field(default_factory=Counter)
    route_assigned_unique_tokens: Counter[str] = field(default_factory=Counter)
    sampled_token_exposures: Counter[str] = field(default_factory=Counter)
    effective_post_global: Counter[str] = field(default_factory=Counter)
    effective_unique_tokens: Counter[str] = field(default_factory=Counter)
    effective_sampled_exposures: Counter[str] = field(default_factory=Counter)
    primary_route_records: int = 0

    def observe_raw(self, record: M17Record) -> None:
        # Raw accounting is provisional: language/script enrichment has not
        # run yet, so binding a persistent route here can misclassify Thai or
        # code-switch records and later trigger a false route conflict.
        route = classify_primary_route(record)
        self.raw_source[route.name] += 1

    def observe_accepted_pre_dedup(self, record: M17Record) -> None:
        route = assign_primary_route(record)
        self.accepted_pre_dedup[route.name] += 1

    def observe_post_intra_source(self, record: M17Record) -> None:
        route = assign_primary_route(record)
        self.post_intra_source_dedup[route.name] += 1

    def observe_post_global(self, record: M17Record, token_count: int | None = None) -> None:
        route = assign_primary_route(record)
        # The global-dedup iterator yields each canonical document once.  The
        # route is stored on that record, so a second in-memory identity map is
        # unnecessary and would make accounting scale with corpus cardinality.
        self.primary_route_records += 1
        self.post_global_dedup[route.name] += 1
        effective = assign_effective_class(record)
        self.effective_post_global[effective] += 1
        if token_count is not None:
            self.route_assigned_unique_tokens[route.name] += token_count
            self.effective_unique_tokens[effective] += token_count

    def observe_sampled(self, record: M17Record, token_count: int) -> None:
        route = assign_primary_route(record)
        self.sampled_token_exposures[route.name] += token_count
        self.effective_sampled_exposures[assign_effective_class(record)] += token_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_source": dict(self.raw_source),
            "accepted_pre_dedup": dict(self.accepted_pre_dedup),
            "post_intra_source_dedup": dict(self.post_intra_source_dedup),
            "post_global_dedup": dict(self.post_global_dedup),
            "route_assigned_unique_tokens": dict(self.route_assigned_unique_tokens),
            "sampled_token_exposures": dict(self.sampled_token_exposures),
            "effective_post_global": dict(self.effective_post_global),
            "effective_unique_tokens": dict(self.effective_unique_tokens),
            "effective_sampled_exposures": dict(self.effective_sampled_exposures),
            "primary_route_records": self.primary_route_records,
        }


__all__ = [
    "EFFECTIVE_TARGETS",
    "LEVEL1_TARGETS",
    "PrimaryRoute",
    "RouteCounter",
    "assign_primary_route",
    "assign_effective_class",
    "classify_effective_class",
    "classify_primary_route",
]
