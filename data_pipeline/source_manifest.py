"""Validated loader and training-status gate for corpus_sources.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

STATUS_VALUES = frozenset({"APPROVED", "LICENSE_REVIEW", "PILOT_ONLY", "BLOCKED"})
PRIORITY_VALUES = frozenset({"P0", "P1", "P2", "BLOCKED", "AVOID"})
REQUIRED_SOURCE_FIELDS = (
    "name", "family", "version_revision", "role", "priority", "license_policy",
    "download_mode", "language_domain", "sampling_target", "cross_dedup_family",
    "benchmark_exclusions", "required_filters", "metadata_required", "status",
)


class ManifestValidationError(ValueError):
    pass


@dataclass(frozen=True)
class SourceReadiness:
    """Auditable readiness state; status and immutable revision are separate gates."""

    name: str
    status: str
    revision_ready: bool
    measurement_ready: bool
    training_ready: bool
    reason: str | None = None


@dataclass(frozen=True)
class SourceManifestEntry:
    raw: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.raw["name"])

    @property
    def status(self) -> str:
        return str(self.raw["status"])

    @property
    def priority(self) -> str:
        return str(self.raw["priority"])

    @property
    def family(self) -> str:
        return str(self.raw["family"])

    @property
    def cross_dedup_family(self) -> str:
        return str(self.raw["cross_dedup_family"])

    @property
    def version_revision(self) -> str:
        return str(self.raw["version_revision"])

    @property
    def unresolved_revision(self) -> bool:
        revision = self.version_revision.strip().upper()
        return (
            "PIN_" in revision
            or revision in {"UNKNOWN", "TBD", "CURRENT", "VARIOUS"}
            or revision.startswith("UNRESOLVED")
        )

    @property
    def source_url_or_repo(self) -> str | None:
        for key in ("url_hf_repo", "url_repo", "source_url", "source_repo", "url"):
            if key in self.raw and self.raw[key]:
                return str(self.raw[key])
        return None

    def status_allows_training(self, *, explicit_promotion: bool = False) -> bool:
        if self.status == "APPROVED":
            return True
        if explicit_promotion and self.status in {"LICENSE_REVIEW", "PILOT_ONLY"}:
            return True
        return False

    def status_allows_measurement(self) -> bool:
        return self.status in {"APPROVED", "LICENSE_REVIEW", "PILOT_ONLY"}

    def assert_trainable(self, *, explicit_promotion: bool = False) -> None:
        if self.status == "BLOCKED":
            raise ManifestValidationError(f"source {self.name!r} is BLOCKED and cannot enter training")
        if not self.status_allows_training(explicit_promotion=explicit_promotion):
            raise ManifestValidationError(
                f"source {self.name!r} status {self.status} is not silently promotable"
            )

    def assert_acquisition_ready(self, *, purpose: str = "measurement", explicit_promotion: bool = False) -> None:
        """Require a source with an immutable revision for measurement/training."""

        self._assert_acquisition_ready(purpose=purpose, explicit_promotion=explicit_promotion)

    def _assert_acquisition_ready(self, *, purpose: str, explicit_promotion: bool) -> None:
        if self.status == "BLOCKED":
            raise ManifestValidationError(f"source {self.name!r} is BLOCKED and cannot be acquired")
        if self.unresolved_revision:
            raise ManifestValidationError(
                f"source {self.name!r} has unresolved acquisition revision {self.version_revision!r}"
            )
        if purpose == "training":
            self.assert_trainable(explicit_promotion=explicit_promotion)
        elif purpose != "measurement":
            raise ValueError("purpose must be 'measurement' or 'training'")
        elif not self.status_allows_measurement():
            raise ManifestValidationError(
                f"source {self.name!r} status {self.status} cannot enter measurement"
            )

    def acquisition_ready(self, *, purpose: str = "measurement", explicit_promotion: bool = False) -> bool:
        try:
            self._assert_acquisition_ready(purpose=purpose, explicit_promotion=explicit_promotion)
        except ManifestValidationError:
            return False
        return True

    def readiness(self, *, explicit_promotion: bool = False) -> SourceReadiness:
        reason: str | None = None
        if self.status == "BLOCKED":
            reason = "status_blocked"
        elif self.unresolved_revision:
            reason = "unresolved_revision"
        elif not self.status_allows_measurement():
            reason = "status_not_measurable"
        return SourceReadiness(
            name=self.name,
            status=self.status,
            revision_ready=not self.unresolved_revision,
            measurement_ready=self.acquisition_ready(purpose="measurement"),
            training_ready=self.acquisition_ready(purpose="training", explicit_promotion=explicit_promotion),
            reason=reason,
        )


@dataclass(frozen=True)
class SourceManifest:
    raw: dict[str, Any]
    entries: tuple[SourceManifestEntry, ...]

    def get(self, name: str) -> SourceManifestEntry:
        for entry in self.entries:
            if entry.name == name:
                return entry
        raise KeyError(name)

    def trainable_entries(self, *, explicit_promotion: bool = False) -> tuple[SourceManifestEntry, ...]:
        return tuple(
            entry for entry in self.entries
            if entry.acquisition_ready(purpose="training", explicit_promotion=explicit_promotion)
        )

    def measurement_entries(self) -> tuple[SourceManifestEntry, ...]:
        return tuple(entry for entry in self.entries if entry.acquisition_ready(purpose="measurement"))

    def to_dict(self) -> dict[str, Any]:
        return self.raw


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ManifestValidationError(message)


def validate_manifest_data(data: dict[str, Any]) -> SourceManifest:
    _require(isinstance(data, dict), "manifest root must be a mapping")
    _require(data.get("schema_version") is not None, "manifest schema_version is required")
    sources = data.get("sources")
    _require(isinstance(sources, list) and sources, "manifest sources must be a non-empty list")
    entries: list[SourceManifestEntry] = []
    names: set[str] = set()
    for index, raw in enumerate(sources):
        _require(isinstance(raw, dict), f"sources[{index}] must be a mapping")
        for key in REQUIRED_SOURCE_FIELDS:
            # Blocked/avoid sources may intentionally declare no metadata
            # requirements, so [] is valid for metadata_required; the key must
            # still be present and explicit.
            empty_allowed = key == "metadata_required" and raw.get(key) == []
            _require(key in raw and (empty_allowed or raw[key] not in (None, "", [])), f"sources[{index}] missing required field {key!r}")
        name = str(raw["name"])
        _require(name not in names, f"duplicate source name: {name}")
        names.add(name)
        _require(str(raw["status"]) in STATUS_VALUES, f"{name}: invalid status {raw['status']!r}")
        _require(str(raw["priority"]) in PRIORITY_VALUES, f"{name}: invalid priority {raw['priority']!r}")
        _require(bool(raw.get("language_domain")), f"{name}: language_domain must be non-empty")
        _require(isinstance(raw.get("sampling_target"), dict), f"{name}: sampling_target must be a mapping")
        _require(isinstance(raw.get("benchmark_exclusions"), dict), f"{name}: benchmark_exclusions must be a mapping")
        _require(isinstance(raw.get("required_filters"), list), f"{name}: required_filters must be a list")
        _require(isinstance(raw.get("metadata_required"), list), f"{name}: metadata_required must be a list")
        # A source URL/repo key must be explicit.  Internal generation is
        # allowed to use url_hf_repo: null, but omission is not accepted.
        _require(any(key in raw for key in ("url_hf_repo", "url_repo", "source_url", "source_repo", "url")), f"{name}: source URL/repo field is required")
        has_url = any(raw.get(key) for key in ("url_hf_repo", "url_repo", "source_url", "source_repo", "url"))
        mode = str(raw.get("download_mode", "")).lower()
        family = str(raw.get("family", "")).lower()
        role = str(raw.get("role", "")).lower()
        null_url_allowed = (
            (str(raw.get("status")) == "BLOCKED" and mode == "none")
            or "generate_locally" in mode
            or family == "pqode_derived"
            or "internally_generated" in role
        )
        _require(has_url or null_url_allowed, f"{name}: downloadable external source URL/repo must be non-null")
        entries.append(SourceManifestEntry(dict(raw)))
    return SourceManifest(data, tuple(entries))


def load_source_manifest(path: str | Path) -> SourceManifest:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required to load source manifests") from exc
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return validate_manifest_data(data)


def enforce_source_status(
    manifest: SourceManifest,
    source_name: str,
    *,
    for_training: bool,
    explicit_promotion: bool = False,
) -> SourceManifestEntry:
    entry = manifest.get(source_name)
    if for_training:
        entry.assert_acquisition_ready(purpose="training", explicit_promotion=explicit_promotion)
    else:
        entry.assert_acquisition_ready(purpose="measurement")
    return entry


__all__ = [
    "ManifestValidationError",
    "SourceManifest",
    "SourceManifestEntry",
    "SourceReadiness",
    "enforce_source_status",
    "load_source_manifest",
    "validate_manifest_data",
]
