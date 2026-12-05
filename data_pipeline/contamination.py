"""Metadata-only protected-evaluation registry and ordered gate hooks."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .schema_v2 import M17Record

_TOKEN_RE = re.compile(r"\w+|[^\s\w]", re.UNICODE)
CHECK_ORDER = (
    "pre_transform",
    "post_normalization_dedup",
    "pre_synthetic_generation",
    "post_synthetic_generation",
    "pre_packing",
    "final",
)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _ngrams(value: str, n: int) -> set[str]:
    tokens = _TOKEN_RE.findall(value)
    if len(tokens) < n:
        return set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


@dataclass(frozen=True)
class BenchmarkMatch:
    benchmark: str
    match_type: str
    action: str
    score: float | None = None
    task_id: str | None = None
    stage: str = "final"

    def as_flag(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "task_id": self.task_id,
            "match_type": self.match_type,
            "score": self.score,
            "action": self.action,
        }


@dataclass(frozen=True)
class BloomFingerprintSet:
    """Read-only deterministic Bloom filter used for protected hash sidecars."""

    bits: bytes
    bit_count: int
    hash_count: int

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "BloomFingerprintSet":
        if value.get("algorithm") != "shake256-bloom-v1":
            raise ValueError("unsupported protected-eval Bloom algorithm")
        bit_count = int(value["bit_count"])
        hash_count = int(value["hash_count"])
        bits = base64.b64decode(str(value["bits_base64"]), validate=True)
        if bit_count <= 0 or hash_count <= 0 or len(bits) != (bit_count + 7) // 8:
            raise ValueError("invalid protected-eval Bloom dimensions")
        return cls(bits=bits, bit_count=bit_count, hash_count=hash_count)

    def __contains__(self, value: str) -> bool:
        digest = hashlib.shake_256(value.encode("ascii")).digest(8 * self.hash_count)
        for index in range(self.hash_count):
            start = index * 8
            position = int.from_bytes(digest[start : start + 8], "big") % self.bit_count
            if not self.bits[position // 8] & (1 << (position % 8)):
                return False
        return True


@dataclass
class ProtectedEvalRegistry:
    exact_hashes: dict[str, str] = field(default_factory=dict)
    normalized_hashes: dict[str, str] = field(default_factory=dict)
    ngram_signatures: dict[str, tuple[dict[str, set[str]], str]] = field(default_factory=dict)
    minhash_signatures: dict[str, tuple[tuple[int, ...], str]] = field(default_factory=dict)
    identity_fields: dict[str, str] = field(default_factory=dict)
    ast_signatures: dict[str, str] = field(default_factory=dict)
    exact_blooms: dict[str, tuple[BloomFingerprintSet, str]] = field(default_factory=dict)
    normalized_blooms: dict[str, tuple[BloomFingerprintSet, str]] = field(default_factory=dict)
    temporal_cutoffs: dict[str, tuple[datetime, str, frozenset[str]]] = field(default_factory=dict)
    family_names: tuple[str, ...] = ()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ProtectedEvalRegistry":
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("PyYAML is required to load the protected registry") from exc
        registry_path = Path(path)
        data = yaml.safe_load(registry_path.read_text(encoding="utf-8")) or {}
        registry = cls()
        families = data.get("families", [])
        registry.family_names = tuple(
            str(row.get("name")) for row in families
            if isinstance(row, dict) and row.get("name")
        )
        for item in data.get("fingerprint_sets", []) or []:
            ngrams = item.get("ngrams")
            if ngrams is None:
                ngrams = item.get("ngram_signatures")
            minhash = item.get("minhash")
            if minhash is None:
                minhash = item.get("minhash_signature")
            identities = item.get("identities", [])
            if isinstance(identities, Mapping):
                identities = [
                    f"{kind}:{value}"
                    for kind, values in identities.items()
                    for value in (values if isinstance(values, list) else [values])
                ]
            registry.add_fixture(
                benchmark=str(item["benchmark"]),
                exact_hashes=item.get("exact_hashes", []),
                normalized_hashes=item.get("normalized_hashes", []),
                ngrams=ngrams,
                minhash=minhash,
                identities=identities,
                ast_signatures=item.get("ast_signatures", item.get("ast", [])),
                temporal_cutoff=item.get("temporal_cutoff"),
                temporal_scopes=item.get("temporal_scopes", []),
                action=str(item.get("action", "block")),
                task_id=item.get("task_id"),
            )
        for item in data.get("fingerprint_bloom_sets", []) or []:
            sidecar_path = Path(str(item["path"]))
            if not sidecar_path.is_absolute():
                sidecar_path = registry_path.parent / sidecar_path
            observed = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
            if observed != str(item["sha256"]):
                raise ValueError(f"protected-eval Bloom SHA256 mismatch: {sidecar_path}")
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if sidecar.get("format") != "protected-eval-bloom-v1":
                raise ValueError("unsupported protected-eval Bloom sidecar format")
            if sidecar.get("payload_text_committed") is not False:
                raise ValueError("protected-eval Bloom sidecar must not contain payload text")
            for benchmark, filters in (sidecar.get("families") or {}).items():
                action = str(filters.get("action", "block"))
                tag = f"{benchmark}|{action}|"
                registry.exact_blooms[str(benchmark)] = (
                    BloomFingerprintSet.from_dict(filters["exact"]), tag,
                )
                registry.normalized_blooms[str(benchmark)] = (
                    BloomFingerprintSet.from_dict(filters["normalized"]), tag,
                )
        return registry

    def add_fixture(
        self,
        *,
        benchmark: str,
        exact_hashes: Iterable[str] = (),
        normalized_hashes: Iterable[str] = (),
        ngrams: Mapping[str, Iterable[str]] | None = None,
        minhash: Iterable[int] | None = None,
        identities: Iterable[str] = (),
        ast_signatures: Iterable[str] = (),
        temporal_cutoff: str | None = None,
        temporal_scopes: Iterable[str] = (),
        action: str = "block",
        task_id: str | None = None,
    ) -> None:
        tag = f"{benchmark}|{action}|{task_id or ''}"
        for value in exact_hashes:
            self.exact_hashes[str(value)] = tag
        for value in normalized_hashes:
            self.normalized_hashes[str(value)] = tag
        if ngrams:
            self.ngram_signatures[benchmark] = (
                {str(key): set(map(str, values)) for key, values in ngrams.items()},
                f"{action}|{task_id or ''}",
            )
        if minhash is not None:
            self.minhash_signatures[benchmark] = (
                tuple(int(value) for value in minhash), f"{action}|{task_id or ''}"
            )
        for value in identities:
            self.identity_fields[str(value)] = tag
        for value in ast_signatures:
            self.ast_signatures[str(value)] = tag
        if temporal_cutoff:
            self.temporal_cutoffs[benchmark] = (
                self._parse_timestamp(str(temporal_cutoff), field_name="temporal_cutoff"),
                f"{action}|{task_id or ''}",
                frozenset(str(value) for value in temporal_scopes),
            )

    @staticmethod
    def _parse_timestamp(value: str, *, field_name: str) -> datetime:
        normalized = value.strip()
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(f"invalid ISO-8601 {field_name}: {value!r}") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @staticmethod
    def _parse_tag(value: str, default_benchmark: str) -> tuple[str, str, str | None]:
        parts = value.split("|", 2)
        benchmark = parts[0] or default_benchmark
        action = parts[1] if len(parts) > 1 else "block"
        task_id = parts[2] if len(parts) > 2 and parts[2] else None
        return benchmark, action, task_id

    def _match_tag(
        self, value: str, match_type: str, stage: str, default_benchmark: str
    ) -> BenchmarkMatch:
        benchmark, action, task_id = self._parse_tag(value, default_benchmark)
        return BenchmarkMatch(benchmark, match_type, action, task_id=task_id, stage=stage)

    def _identities_for(self, record: M17Record) -> set[str]:
        identities: set[str] = set()
        identity = record.identity_metadata
        values = {
            "source_url": record.source_url or identity.get("canonical_url"),
            "repository_id": record.repository_id or identity.get("repository_id"),
            "commit_sha": (record.commit_metadata or {}).get("commit_sha") or identity.get("commit_id"),
            "issue_id": (record.issue_pr_metadata or {}).get("issue_id") or identity.get("issue_id"),
            "pull_request_id": (record.issue_pr_metadata or {}).get("pull_request_id") or identity.get("pull_request_id"),
            "problem_id": identity.get("programming_problem_id") or record.extra.get("problem_id") or (record.test_metadata or {}).get("problem_id"),
            "wikimedia_page_id": identity.get("wikimedia_page_id") or record.extra.get("wikimedia_page_id"),
            "wikimedia_revision_id": identity.get("wikimedia_revision_id") or record.extra.get("wikimedia_revision_id"),
            "doi": identity.get("doi") or record.extra.get("doi"),
            "pmcid": identity.get("pmcid") or record.extra.get("pmcid"),
            "arxiv_id": identity.get("arxiv_id") or record.extra.get("arxiv_id"),
        }
        for key, value in values.items():
            if value:
                identities.add(f"{key}:{value}")
        return identities

    def check(self, record: M17Record, *, stage: str = "final") -> list[BenchmarkMatch]:
        if stage not in CHECK_ORDER:
            raise ValueError(f"unknown registry stage {stage!r}")
        raw = record.payload
        matches: list[BenchmarkMatch] = []
        exact_values = {_sha256(raw)}
        if record.content_hash:
            exact_values.add(record.content_hash)
        for value in exact_values:
            tag = self.exact_hashes.get(value)
            if tag:
                matches.append(self._match_tag(tag, "exact", stage, "unknown"))
            for benchmark, (bloom, bloom_tag) in self.exact_blooms.items():
                if value in bloom:
                    matches.append(self._match_tag(bloom_tag, "exact", stage, benchmark))
        if record.normalized_hash:
            normalized_values = {
                record.normalized_hash,
                _sha256(record.extra.get("detection_representation", raw)),
            }
            for value in normalized_values:
                tag = self.normalized_hashes.get(value)
                if tag:
                    matches.append(self._match_tag(tag, "normalized", stage, "unknown"))
                for benchmark, (bloom, bloom_tag) in self.normalized_blooms.items():
                    if value in bloom:
                        matches.append(self._match_tag(bloom_tag, "normalized", stage, benchmark))
        for identity in sorted(self._identities_for(record)):
            tag = self.identity_fields.get(identity)
            if tag:
                kind = identity.split(":", 1)[0]
                matches.append(self._match_tag(tag, kind, stage, "unknown"))
        for benchmark, (signatures, tag) in self.ngram_signatures.items():
            for label, protected in signatures.items():
                match = re.search(r"(\d+)", label)
                size = int(match.group(1)) if match else 5
                observed = _ngrams(record.extra.get("detection_representation", raw), size)
                overlap = observed.intersection(protected)
                if overlap:
                    score = len(overlap) / max(1, len(protected))
                    action, _, task_id = tag.partition("|")
                    matches.append(
                        BenchmarkMatch(
                            benchmark, "ngram", action or "block", score=score,
                            task_id=task_id or None, stage=stage,
                        )
                    )
        ast_value = record.extra.get("ast_signature")
        if ast_value and str(ast_value) in self.ast_signatures:
            matches.append(self._match_tag(self.ast_signatures[str(ast_value)], "ast", stage, "unknown"))
        for benchmark, (signature, tag) in self.minhash_signatures.items():
            candidate = record.extra.get("minhash_signature")
            if candidate:
                score = sum(a == b for a, b in zip(signature, candidate)) / max(1, min(len(signature), len(candidate)))
                if score >= 0.80:
                    matches.append(self._match_tag(f"{benchmark}|{tag}", "minhash", stage, benchmark))
        # Temporal metadata is a conservative identity gate: an explicitly
        # timestamped record at/after a protected benchmark cutoff is surfaced
        # for block/review. Records with no timestamp are not guessed into a
        # temporal match.
        timestamp = record.source_timestamp or record.publication_timestamp
        if timestamp:
            observed = self._parse_timestamp(str(timestamp), field_name="record timestamp")
            matched_benchmarks = {match.benchmark for match in matches}
            temporal_values = self._identities_for(record) | {
                f"source_dataset:{record.source_dataset}",
                f"source_family:{record.source_family}",
            }
            for benchmark, (cutoff, tag, scopes) in self.temporal_cutoffs.items():
                relevant = benchmark in matched_benchmarks or bool(scopes & temporal_values)
                if relevant and observed >= cutoff:
                    action, _, task_id = tag.partition("|")
                    matches.append(
                        BenchmarkMatch(
                            benchmark, "temporal", action or "block",
                            task_id=task_id or None, stage=stage,
                        )
                    )
        return matches

    def enforce(self, record: M17Record, *, stage: str = "final") -> list[BenchmarkMatch]:
        matches = self.check(record, stage=stage)
        existing = {
            (flag.get("benchmark"), flag.get("task_id"), flag.get("match_type"), flag.get("action"), flag.get("score"))
            for flag in record.benchmark_overlap_flags
        }
        for match in matches:
            flag = match.as_flag()
            key = (
                flag.get("benchmark"), flag.get("task_id"), flag.get("match_type"),
                flag.get("action"), flag.get("score"),
            )
            if key not in existing:
                record.benchmark_overlap_flags.append(flag)
                existing.add(key)
            if match.action == "block":
                record.split = "blocked"
                record.rejected = True
                record.rejection_reason = f"benchmark:{match.benchmark}:{match.match_type}"
            elif match.action in {"quarantine", "review"} and record.split != "blocked":
                record.split = "quarantine"
                record.rejected = True
                record.rejection_reason = f"benchmark:{match.benchmark}:{match.match_type}"
        return matches


@dataclass
class RegistryGate:
    registry: ProtectedEvalRegistry
    events: list[str] = field(default_factory=list)
    matches: list[BenchmarkMatch] = field(default_factory=list)

    def check(self, record: M17Record, stage: str) -> list[BenchmarkMatch]:
        if self.events and CHECK_ORDER.index(stage) < CHECK_ORDER.index(self.events[-1]):
            raise ValueError(f"registry checks out of order: {self.events[-1]} -> {stage}")
        found = self.registry.enforce(record, stage=stage)
        self.events.append(stage)
        self.matches.extend(found)
        return found

    def assert_complete(self) -> None:
        missing = [stage for stage in CHECK_ORDER if stage not in self.events]
        if missing:
            raise AssertionError(f"protected-eval registry checks missing: {missing}")

    def unique_matches(self) -> list[BenchmarkMatch]:
        """Return deterministic findings, distinct from raw per-stage matches."""

        unique: dict[tuple[Any, ...], BenchmarkMatch] = {}
        for match in self.matches:
            key = (
                match.benchmark, match.task_id, match.match_type, match.action, match.score,
            )
            unique.setdefault(key, match)
        return [unique[key] for key in sorted(unique, key=lambda value: tuple(str(part) for part in value))]


def required_registry_check_order() -> tuple[str, ...]:
    return CHECK_ORDER


__all__ = [
    "BenchmarkMatch",
    "CHECK_ORDER",
    "ProtectedEvalRegistry",
    "RegistryGate",
    "required_registry_check_order",
]
