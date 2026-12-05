"""Versioned M1.7 corpus record abstraction.

The original :class:`data_pipeline.schema.DataRecord` is intentionally kept
unchanged for M1--M1.6 parity.  M1.7 records live here so language, knowledge,
code and synthetic records can share one provenance contract without making
code-only fields mandatory on natural-language data.

The adapter is deliberately conservative: metadata that an adapter cannot
observe is represented as ``None`` or the explicit ``UNKNOWN`` marker.  No
field is inferred from a dataset name, a repository root license, or a file
extension unless the source adapter already supplied that fact.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

from .schema import DataRecord, stable_hash

SCHEMA_VERSION_V2 = "2.0.0"
UNKNOWN = "UNKNOWN"

RECORD_TYPES = frozenset(
    {
        "natural_text",
        "knowledge_text",
        "academic",
        "math",
        "source_code",
        "repository_pack",
        "test",
        "documentation",
        "config_build",
        "commit_diff",
        "issue_pr_review",
        "repair",
        "algorithm",
        "execution_trace",
        "synthetic_text",
        "synthetic_code",
        "structured_fact",
    }
)
DOMAINS = frozenset({"language", "knowledge", "code", "specialized_synthetic"})
SPLITS = frozenset({"train", "validation", "holdout", "quarantine", "blocked", "unassigned", "measurement"})
DEDUP_RELATIONS = frozenset({
    "canonical", "exact_duplicate", "normalized_duplicate", "identity_duplicate",
    "near_duplicate", "fork_duplicate", "translation_pair", "unknown",
})
RIGHTS_POLICIES = frozenset({
    "UNKNOWN", "natural_or_knowledge", "source_file_code", "repository_change_code",
    "issue_pr_user_prose", "synthetic_derived_code", "execution_derived",
})

_IDENTITY_ALIASES = {
    "canonical_url": ("canonical_url", "source_url", "url"),
    "wikimedia_page_id": ("wikimedia_page_id",),
    "wikimedia_revision_id": ("wikimedia_revision_id",),
    "doi": ("doi",),
    "pmcid": ("pmcid",),
    "arxiv_id": ("arxiv_id",),
    "repository_id": ("repository_id",),
    "commit_id": ("commit_id", "commit_sha"),
    "issue_id": ("issue_id",),
    "pull_request_id": ("pull_request_id",),
    "programming_problem_id": ("programming_problem_id", "problem_id"),
    "upstream_document_id": ("upstream_document_id", "source_document_id"),
    "file_identity": ("file_identity",),
}


def _canonical_identity_metadata(*mappings: Mapping[str, Any] | None) -> dict[str, str]:
    """Promote legacy adapter aliases into the serializable identity contract."""

    result: dict[str, str] = {}
    for mapping in mappings:
        if not mapping:
            continue
        for canonical, aliases in _IDENTITY_ALIASES.items():
            if canonical in result:
                continue
            for alias in aliases:
                value = mapping.get(alias)
                if value not in (None, ""):
                    result[canonical] = str(value)
                    break
    return result


def _stable_document_id(source: str, repository: str | None, path: str | None, content: str) -> str:
    """Create an ID only from facts already present on a legacy record."""

    raw = "\x00".join((source, repository or UNKNOWN, path or UNKNOWN, content))
    return hashlib.blake2b(raw.encode("utf-8"), digest_size=16).hexdigest()


@dataclass
class M17Record:
    """Canonical schema-v2 record used by the M1.7 pipeline.

    ``content`` is the raw/training representation supplied by the adapter.
    ``text`` and ``code`` are optional schema-compatible aliases for sources
    that explicitly provide them.  Detection and dedup representations are
    computed by ``normalization.py`` and are never written back into the raw
    training content.
    """

    document_id: str
    record_type: str
    source_dataset: str
    source_family: str
    source_revision: str

    dataset_license: str | None = None
    content_license: str | None = None
    commercial_allowed: bool | None = None
    redistribution_allowed: bool | None = None
    provenance_chain: list[str] = field(default_factory=list)
    synthetic: bool = False
    domain: str = "language"
    subdomain: str = "unknown"
    split: str = "unassigned"
    rejected: bool = False
    benchmark_overlap_flags: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION_V2

    content: str | None = None
    text: str | None = None
    code: str | None = None
    content_format: str | None = None
    language: str | None = None
    language_probabilities: dict[str, float] = field(default_factory=dict)
    thai_script_ratio: float | None = None
    latin_script_ratio: float | None = None
    code_switch_score: float | None = None
    programming_language: str | None = None
    repository_id: str | None = None
    file_path: str | None = None
    source_url: str | None = None
    source_timestamp: str | None = None
    publication_timestamp: str | None = None
    attribution: str | None = None
    attribution_required: bool | None = None
    license_policy: str = "UNKNOWN"
    rights_policy: str = "UNKNOWN"
    license_detector_version: str | None = None
    license_confidence: float | None = None
    license_provenance: dict[str, Any] | None = None
    generator_model: str | None = None
    generator_revision: str | None = None
    generator_prompt_hash: str | None = None
    seed_document_ids: list[str] = field(default_factory=list)
    verification: dict[str, Any] | None = None
    quality_scores: dict[str, Any] = field(default_factory=dict)
    content_hash: str | None = None
    normalized_hash: str | None = None
    minhash: list[int] | None = None
    dedup_cluster: str | None = None
    dedup_relation: str | None = None
    fim_eligibility: bool | None = None
    fim_policy: str | None = None
    execution_metadata: dict[str, Any] | None = None
    commit_metadata: dict[str, Any] | None = None
    issue_pr_metadata: dict[str, Any] | None = None
    test_metadata: dict[str, Any] | None = None
    repository_metadata: dict[str, Any] | None = None
    identity_metadata: dict[str, str] = field(default_factory=dict)
    ocr_metadata: dict[str, Any] | None = None
    machine_translation_score: float | None = None
    pii_flags: list[str] = field(default_factory=list)
    safety_flags: list[str] = field(default_factory=list)
    sampling_weight: float | None = None
    rejection_reason: str | None = None
    pipeline_revision: str | None = None

    # Non-schema scratch metadata is intentionally not serialized.  It lets
    # adapters carry observed columns while keeping JSON output valid against
    # additionalProperties=false in corpus_record.schema.json.
    extra: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION_V2:
            raise ValueError(f"unsupported M1.7 schema version: {self.schema_version!r}")
        if self.record_type not in RECORD_TYPES:
            raise ValueError(f"unknown record_type: {self.record_type!r}")
        if self.domain not in DOMAINS:
            raise ValueError(f"unknown domain: {self.domain!r}")
        if self.split not in SPLITS:
            raise ValueError(f"unknown split: {self.split!r}")
        if self.dedup_relation is not None and self.dedup_relation not in DEDUP_RELATIONS:
            raise ValueError(f"unknown dedup_relation: {self.dedup_relation!r}")
        if self.rights_policy not in RIGHTS_POLICIES:
            raise ValueError(f"unknown rights_policy: {self.rights_policy!r}")
        if not self.provenance_chain:
            self.provenance_chain = [self.source_dataset]
        if not any(value is not None and value != "" for value in (self.content, self.text, self.code)):
            raise ValueError("one non-empty content/text/code representation is required")
        if self.synthetic and self.record_type not in {"synthetic_text", "synthetic_code"}:
            # Synthetic structured/repair records are valid; this is only a
            # consistency aid, never a silent rewrite.
            self.extra.setdefault("synthetic_record_type_note", self.record_type)

    @property
    def payload(self) -> str:
        for value in (self.content, self.text, self.code):
            if isinstance(value, str) and value != "":
                return value
        raise ValueError("record has no payload")

    @property
    def is_code_like(self) -> bool:
        return self.domain == "code" or self.record_type in {
            "source_code", "repository_pack", "test", "config_build", "commit_diff",
            "issue_pr_review", "repair", "synthetic_code", "execution_trace",
        }

    @property
    def is_natural_text(self) -> bool:
        return self.domain == "language" and not self.is_code_like

    def to_dict(self) -> dict[str, Any]:
        """Return only fields defined by the checked-in JSON schema."""

        data = asdict(self)
        data.pop("extra", None)
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "M17Record":
        values = dict(data)
        known = {item.name for item in fields(cls)}
        extra = {key: values.pop(key) for key in list(values) if key not in known}
        values["identity_metadata"] = _canonical_identity_metadata(
            values.get("identity_metadata"), values, extra
        )
        record = cls(**values)
        record.extra.update(extra)
        return record

    @classmethod
    def from_json(cls, line: str) -> "M17Record":
        return cls.from_dict(json.loads(line))

    @classmethod
    def from_legacy(
        cls,
        record: DataRecord,
        *,
        source_dataset: str | None = None,
        source_family: str | None = None,
        source_revision: str | None = None,
        domain: str | None = None,
        subdomain: str | None = None,
    ) -> "M17Record":
        """Adapt M1--M1.6 records without fabricating unavailable metadata."""

        type_map = {
            "natural": "natural_text",
            "docs": "documentation",
            "tests": "test",
            "code": "source_code",
            "evolution": "commit_diff",
            "algorithms": "algorithm",
        }
        record_type = type_map.get(record.source_type, "natural_text")
        inferred_domain = domain or ("code" if record_type in {
            "source_code", "documentation", "test", "commit_diff", "repository_pack",
        } else "knowledge" if record_type == "algorithm" else "language")
        source_name = source_dataset or record.source or UNKNOWN
        document_id = record.extra.get("document_id") or _stable_document_id(
            source_name, record.repository_id, record.file_path, record.content
        )
        extra = dict(record.extra)
        extra["legacy_schema_version"] = record.schema_version
        extra["legacy_rejected"] = record.rejected
        identity_metadata = _canonical_identity_metadata(extra.get("identity_metadata"), extra)
        return cls(
            document_id=str(document_id),
            record_type=record_type,
            source_dataset=source_name,
            source_family=source_family or str(extra.get("source_family", UNKNOWN)),
            source_revision=source_revision or str(extra.get("source_revision", UNKNOWN)),
            dataset_license=extra.get("dataset_license"),
            content_license=record.license,
            commercial_allowed=extra.get("commercial_allowed"),
            redistribution_allowed=extra.get("redistribution_allowed"),
            provenance_chain=list(extra.get("provenance_chain", [record.source])),
            synthetic=bool(extra.get("synthetic", False)),
            domain=inferred_domain,
            subdomain=subdomain or str(extra.get("subdomain", record.source_type or UNKNOWN)),
            split=(record.split if record.split in {"train", "validation", "holdout", "quarantine", "blocked"} else "unassigned"),
            rejected=record.rejected,
            benchmark_overlap_flags=list(extra.get("benchmark_overlap_flags", [])),
            content=record.content,
            language=record.language,
            repository_id=record.repository_id,
            file_path=record.file_path,
            identity_metadata=identity_metadata,
            content_hash=record.content_hash,
            dedup_cluster=record.near_dup_cluster,
            rejection_reason=record.rejection_reason,
            quality_scores={"legacy_quality_score": record.quality_score},
            execution_metadata=(
                {"available": record.execution_available}
                if record.execution_available is not None else None
            ),
            pipeline_revision="m1.7-adapter-from-legacy",
            extra=extra,
        )

    def to_legacy(self) -> DataRecord:
        """Project back to the frozen DataRecord contract for old consumers."""

        type_map = {
            "natural_text": "natural",
            "knowledge_text": "natural",
            "academic": "algorithms",
            "math": "algorithms",
            "source_code": "code",
            "repository_pack": "code",
            "test": "tests",
            "documentation": "docs",
            "config_build": "code",
            "commit_diff": "evolution",
            "issue_pr_review": "evolution",
            "repair": "evolution",
            "algorithm": "algorithms",
            "execution_trace": "evolution",
            "synthetic_text": "natural",
            "synthetic_code": "code",
            "structured_fact": "natural",
        }
        extra = dict(self.extra)
        extra.update({
            "document_id": self.document_id,
            "source_family": self.source_family,
            "source_revision": self.source_revision,
            "dataset_license": self.dataset_license,
            "commercial_allowed": self.commercial_allowed,
            "redistribution_allowed": self.redistribution_allowed,
            "domain": self.domain,
            "subdomain": self.subdomain,
            "benchmark_overlap_flags": self.benchmark_overlap_flags,
            "license_policy": self.license_policy,
            "license_provenance": self.license_provenance,
            "identity_metadata": dict(self.identity_metadata),
            "primary_route": self.quality_scores.get("primary_route") or self.extra.get("primary_route"),
        })
        for canonical, value in self.identity_metadata.items():
            extra.setdefault(canonical, value)
        return DataRecord(
            source=self.source_dataset,
            repository_id=self.repository_id or UNKNOWN,
            file_path=self.file_path or UNKNOWN,
            content=self.payload,
            commit_or_time=self.source_timestamp or self.publication_timestamp,
            license=self.content_license,
            language=self.language,
            source_type=type_map.get(self.record_type, "unknown"),
            content_hash=self.content_hash,
            near_dup_cluster=self.dedup_cluster,
            quality_score=(
                float(self.quality_scores["quality_score"])
                if isinstance(self.quality_scores.get("quality_score"), (int, float))
                else None
            ),
            execution_available=(
                self.execution_metadata.get("available")
                if self.execution_metadata else None
            ),
            split=self.split if self.split in {"train", "validation"} else None,
            rejected=self.rejected,
            rejection_reason=self.rejection_reason,
            schema_version="1.0.0",
            extra=extra,
        )

    def validate_json_schema(self, schema_path: str | Path | None = None) -> None:
        """Validate against the authoritative checked-in JSON schema."""

        if schema_path is None:
            schema_path = Path(__file__).resolve().parents[1] / "configs" / "corpus_record.schema.json"
        schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        try:
            import jsonschema
        except ImportError as exc:  # pragma: no cover - dependency is present in CI
            raise RuntimeError("jsonschema is required for schema validation") from exc
        jsonschema.validate(self.to_dict(), schema)


def legacy_to_m17(record: DataRecord, **kwargs: Any) -> M17Record:
    return M17Record.from_legacy(record, **kwargs)


def m17_to_legacy(record: M17Record) -> DataRecord:
    return record.to_legacy()


__all__ = [
    "DOMAINS",
    "DEDUP_RELATIONS",
    "M17Record",
    "RECORD_TYPES",
    "RIGHTS_POLICIES",
    "SCHEMA_VERSION_V2",
    "SPLITS",
    "UNKNOWN",
    "legacy_to_m17",
    "m17_to_legacy",
]
