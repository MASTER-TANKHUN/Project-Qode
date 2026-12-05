"""Provider-blind M1.7 source adapters.

Adapters map observed rows to ``M17Record``.  They do not download data and do
not fill absent metadata with optimistic defaults.  ``HFParquetSource`` can be
passed into ``HFTextDatasetAdapter`` for bounded local/pinned shard ingestion.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Mapping

from .ingest import Source
from .schema_v2 import M17Record, UNKNOWN, _canonical_identity_metadata


def _document_id(source: str, row: Mapping[str, Any], payload: str) -> str:
    value = row.get("document_id")
    if value:
        return str(value)
    raw = "\x00".join(str(row.get(key, UNKNOWN)) for key in ("repository_id", "file_path", "source_url", "doi", "problem_id")) + "\x00" + payload
    return hashlib.blake2b(f"{source}\x00{raw}".encode("utf-8"), digest_size=16).hexdigest()


def record_from_mapping(
    row: Mapping[str, Any],
    *,
    source_dataset: str,
    source_family: str = UNKNOWN,
    source_revision: str = UNKNOWN,
    record_type: str = "natural_text",
    domain: str = "language",
    subdomain: str = "unknown",
    synthetic: bool = False,
) -> M17Record:
    payload = next(
        (row.get(key) for key in ("content", "text", "code")
         if isinstance(row.get(key), str) and row.get(key) != ""),
        None,
    )
    if payload is None:
        raise ValueError("source row must explicitly provide content, text, or code")
    payload = str(payload)
    known = {
        "document_id", "record_type", "content", "text", "code", "content_format", "language",
        "language_probabilities", "thai_script_ratio", "latin_script_ratio", "code_switch_score",
        "programming_language", "repository_id", "file_path", "source_url", "source_timestamp",
        "publication_timestamp", "dataset_license", "content_license", "commercial_allowed",
        "redistribution_allowed", "attribution", "attribution_required", "license_policy", "rights_policy", "license_detector_version",
        "provenance_chain", "synthetic", "generator_model", "generator_revision", "generator_prompt_hash",
        "seed_document_ids", "verification", "quality_scores", "content_hash", "normalized_hash", "minhash",
        "dedup_cluster", "dedup_relation", "fim_eligibility", "fim_policy", "benchmark_overlap_flags",
        "split", "execution_metadata", "commit_metadata", "issue_pr_metadata", "test_metadata",
        "repository_metadata", "identity_metadata", "ocr_metadata", "machine_translation_score", "pii_flags", "safety_flags",
        "sampling_weight", "rejection_reason", "pipeline_revision", "source_dataset", "source_family",
        "source_revision", "domain", "subdomain", "rejected", "license_provenance",
    }
    extra = {key: value for key, value in row.items() if key not in known}
    identity_metadata = _canonical_identity_metadata(row.get("identity_metadata"), row, extra)
    record = M17Record(
        document_id=_document_id(source_dataset, row, payload),
        record_type=str(row.get("record_type", record_type)),
        source_dataset=str(row.get("source_dataset", source_dataset)),
        source_family=str(row.get("source_family", source_family)),
        source_revision=str(row.get("source_revision", source_revision)),
        dataset_license=row.get("dataset_license"),
        content_license=row.get("content_license"),
        commercial_allowed=row.get("commercial_allowed"),
        redistribution_allowed=row.get("redistribution_allowed"),
        provenance_chain=list(row.get("provenance_chain") or [source_dataset]),
        synthetic=bool(row.get("synthetic", synthetic)),
        domain=str(row.get("domain", domain)),
        subdomain=str(row.get("subdomain", subdomain)),
        split=str(row.get("split", "unassigned")),
        rejected=bool(row.get("rejected", False)),
        benchmark_overlap_flags=list(row.get("benchmark_overlap_flags") or []),
        content=row.get("content", payload),
        text=row.get("text"),
        code=row.get("code"),
        content_format=row.get("content_format"),
        language=row.get("language"),
        language_probabilities=dict(row.get("language_probabilities") or {}),
        thai_script_ratio=row.get("thai_script_ratio"),
        latin_script_ratio=row.get("latin_script_ratio"),
        code_switch_score=row.get("code_switch_score"),
        programming_language=row.get("programming_language"),
        repository_id=row.get("repository_id"),
        file_path=row.get("file_path"),
        source_url=row.get("source_url"),
        source_timestamp=row.get("source_timestamp"),
        publication_timestamp=row.get("publication_timestamp"),
        attribution=row.get("attribution"),
        attribution_required=row.get("attribution_required"),
        license_policy=str(row.get("license_policy", "UNKNOWN")),
        rights_policy=str(row.get("rights_policy", "UNKNOWN")),
        license_detector_version=row.get("license_detector_version"),
        license_confidence=row.get("license_confidence"),
        license_provenance=row.get("license_provenance"),
        generator_model=row.get("generator_model"),
        generator_revision=row.get("generator_revision"),
        generator_prompt_hash=row.get("generator_prompt_hash"),
        seed_document_ids=list(row.get("seed_document_ids") or []),
        verification=row.get("verification"),
        quality_scores=dict(row.get("quality_scores") or {}),
        content_hash=row.get("content_hash"),
        normalized_hash=row.get("normalized_hash"),
        minhash=list(row.get("minhash") or []) or None,
        dedup_cluster=row.get("dedup_cluster"),
        dedup_relation=row.get("dedup_relation"),
        fim_eligibility=row.get("fim_eligibility"),
        fim_policy=row.get("fim_policy"),
        execution_metadata=row.get("execution_metadata"),
        commit_metadata=row.get("commit_metadata"),
        issue_pr_metadata=row.get("issue_pr_metadata"),
        test_metadata=row.get("test_metadata"),
        repository_metadata=row.get("repository_metadata"),
        identity_metadata=identity_metadata,
        ocr_metadata=row.get("ocr_metadata"),
        machine_translation_score=row.get("machine_translation_score"),
        pii_flags=list(row.get("pii_flags") or []),
        safety_flags=list(row.get("safety_flags") or []),
        sampling_weight=row.get("sampling_weight"),
        rejection_reason=row.get("rejection_reason"),
        pipeline_revision=row.get("pipeline_revision"),
        extra=extra,
    )
    return record


class M17SourceAdapter(ABC):
    name: str = "m17_abstract"
    source_dataset: str = UNKNOWN
    source_family: str = UNKNOWN
    source_revision: str = UNKNOWN

    @abstractmethod
    def records(self) -> Iterator[M17Record]:
        """Yield canonical records without materializing a corpus."""

    def describe(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "type": type(self).__name__,
            "source_dataset": self.source_dataset,
            "source_family": self.source_family,
            "source_revision": self.source_revision,
        }


@dataclass
class IterableM17Source(M17SourceAdapter):
    rows: Iterable[Mapping[str, Any]]
    source_dataset: str
    source_family: str = UNKNOWN
    source_revision: str = UNKNOWN
    record_type: str = "natural_text"
    domain: str = "language"
    subdomain: str = "unknown"
    synthetic: bool = False
    name: str = "iterable_m17"

    def records(self) -> Iterator[M17Record]:
        for row in self.rows:
            if isinstance(row, M17Record):
                yield row
                continue
            yield record_from_mapping(
                row,
                source_dataset=self.source_dataset,
                source_family=self.source_family,
                source_revision=self.source_revision,
                record_type=self.record_type,
                domain=self.domain,
                subdomain=self.subdomain,
                synthetic=self.synthetic,
            )


class LegacySourceAdapter(M17SourceAdapter):
    name = "legacy_source_adapter"

    def __init__(self, source: Source, *, source_family: str = UNKNOWN, source_revision: str = UNKNOWN):
        self.source = source
        self.source_dataset = getattr(source, "name", UNKNOWN)
        self.source_family = source_family
        self.source_revision = source_revision

    def records(self) -> Iterator[M17Record]:
        for record in self.source.records():
            yield M17Record.from_legacy(
                record,
                source_dataset=self.source_dataset,
                source_family=self.source_family,
                source_revision=self.source_revision,
            )


class HFTextDatasetAdapter(M17SourceAdapter):
    """HF adapter interface; accepts an existing bounded source, never downloads implicitly."""

    name = "hf_text_dataset"

    def __init__(
        self,
        source_dataset: str,
        *,
        source_family: str = UNKNOWN,
        source_revision: str = UNKNOWN,
        source: Source | None = None,
        rows: Iterable[Mapping[str, Any]] | None = None,
    ):
        if source is None and rows is None:
            raise ValueError("HFTextDatasetAdapter requires a bounded source or explicit rows")
        self.source_dataset = source_dataset
        self.source_family = source_family
        self.source_revision = source_revision
        self.source = source
        self.rows = rows

    def records(self) -> Iterator[M17Record]:
        if self.source is not None:
            for record in self.source.records():
                yield M17Record.from_legacy(record, source_dataset=self.source_dataset, source_family=self.source_family, source_revision=self.source_revision)
            return
        assert self.rows is not None
        for row in self.rows:
            yield record_from_mapping(row, source_dataset=self.source_dataset, source_family=self.source_family, source_revision=self.source_revision)


class WikimediaRecordAdapter(IterableM17Source):
    name = "wikimedia"

    def __init__(self, rows, **kwargs):
        super().__init__(rows, record_type="knowledge_text", domain="knowledge", **kwargs)


class AcademicArticleAdapter(IterableM17Source):
    name = "academic_articles"

    def __init__(self, rows, **kwargs):
        super().__init__(rows, record_type="academic", domain="knowledge", subdomain="academic_papers", **kwargs)


class RepositoryCodeAdapter(IterableM17Source):
    name = "repository_code"

    def __init__(self, rows, **kwargs):
        super().__init__(rows, record_type="source_code", domain="code", **kwargs)


class CommitDiffAdapter(IterableM17Source):
    name = "commit_diff"

    def __init__(self, rows, **kwargs):
        super().__init__(rows, record_type="commit_diff", domain="code", subdomain="commits_diffs", **kwargs)


class RepairAlgorithmAdapter(IterableM17Source):
    name = "repair_algorithm"

    def __init__(self, rows, **kwargs):
        super().__init__(rows, record_type="repair", domain="code", subdomain="repair", **kwargs)


class SyntheticRecordAdapter(IterableM17Source):
    name = "synthetic"

    def __init__(self, rows, **kwargs):
        super().__init__(rows, record_type="synthetic_text", domain="specialized_synthetic", synthetic=True, **kwargs)


__all__ = [
    "AcademicArticleAdapter",
    "CommitDiffAdapter",
    "HFTextDatasetAdapter",
    "IterableM17Source",
    "LegacySourceAdapter",
    "M17SourceAdapter",
    "RepairAlgorithmAdapter",
    "RepositoryCodeAdapter",
    "SyntheticRecordAdapter",
    "WikimediaRecordAdapter",
    "record_from_mapping",
]
