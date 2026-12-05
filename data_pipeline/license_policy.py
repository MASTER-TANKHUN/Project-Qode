"""M1.7 record-level license resolution and strict code gate.

This module records evidence and provenance; it does not make legal
conclusions.  Repository-root SPDX is one input to the resolver, but it is
not sufficient by itself to license every path in a repository.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from .schema_v2 import M17Record

STRICT_CODE_ALLOWLIST = frozenset({"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"})
OPTIONAL_REVIEW_LICENSES = frozenset({"0BSD", "Zlib", "BSL-1.0", "CC0-1.0"})
SOURCE_FILE_TYPES = frozenset({"source_code", "repository_pack", "test", "documentation", "config_build", "algorithm"})
REPOSITORY_CHANGE_TYPES = frozenset({"commit_diff", "repair"})


def canonical_license(value: str | None) -> str | None:
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None
    aliases = {
        "mit license": "MIT",
        "apache license 2.0": "Apache-2.0",
        "apache-2.0": "Apache-2.0",
        "bsd 2-clause": "BSD-2-Clause",
        "bsd-2-clause": "BSD-2-Clause",
        "bsd 3-clause": "BSD-3-Clause",
        "bsd-3-clause": "BSD-3-Clause",
        "isc license": "ISC",
        "0bsd": "0BSD",
        "zlib license": "Zlib",
        "cc0": "CC0-1.0",
        "cc0-1.0": "CC0-1.0",
        "noassertion": "NOASSERTION",
        "no-license": "no-license",
    }
    return aliases.get(raw.lower(), raw)


@dataclass(frozen=True)
class LicenseEvidence:
    """Observed license signals, with no implicit repository inheritance."""

    repo_spdx: str | None = None
    nearest_path_spdx: str | None = None
    file_header_spdx: str | None = None
    source_access_terms: str | None = None
    dataset_license: str | None = None
    vendor: bool | None = None
    generated: bool | None = None
    third_party: bool | None = None
    copied: bool | None = None
    minified: bool | None = None
    source_access_allowed: bool | None = None
    file_header_absence_high_confidence: bool | None = None
    source_dataset: str | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LicenseDecision:
    policy: str
    content_license: str | None
    commercial_allowed: bool | None
    redistribution_allowed: bool | None
    attribution_required: bool | None
    confidence: float | None
    reason: str
    provenance: dict[str, Any]

    @property
    def trainable(self) -> bool:
        return self.policy in {"ALLOW", "ALLOW_WITH_ATTRIBUTION"}


@dataclass(frozen=True)
class TrustedDatasetException:
    """Operator-controlled dataset exception; row evidence cannot authorize it."""

    license: str
    source_access_allowed: bool = False


class LicenseResolver:
    """Interface-compatible resolver for repo/path/header/source evidence."""

    def __init__(
        self,
        *,
        trusted_dataset_exceptions: Mapping[
            str, str | Mapping[str, Any] | TrustedDatasetException
        ] | None = None,
    ) -> None:
        self.trusted_dataset_exceptions: dict[str, TrustedDatasetException] = {}
        for source, policy in (trusted_dataset_exceptions or {}).items():
            if isinstance(policy, TrustedDatasetException):
                license_name = policy.license
                access_allowed = policy.source_access_allowed
            elif isinstance(policy, Mapping):
                license_name = str(policy.get("license") or "")
                access_allowed = policy.get("source_access_allowed") is True
            else:
                # Backward-compatible parsing of the short-lived string form:
                # it pins a license but deliberately grants no access authority.
                license_name = str(policy)
                access_allowed = False
            self.trusted_dataset_exceptions[str(source)] = TrustedDatasetException(
                license=canonical_license(license_name) or "",
                source_access_allowed=access_allowed,
            )

    def resolve(self, evidence: LicenseEvidence, *, code: bool) -> LicenseDecision:
        trusted_exception = self.trusted_dataset_exceptions.get(evidence.source_dataset or "")
        provenance = {
            **dict(evidence.provenance),
            "repo_spdx_observed": canonical_license(evidence.repo_spdx),
            "nearest_path_spdx_observed": canonical_license(evidence.nearest_path_spdx),
            "file_header_spdx_observed": canonical_license(evidence.file_header_spdx),
            "source_access_allowed": evidence.source_access_allowed,
            "file_header_absence_high_confidence": evidence.file_header_absence_high_confidence,
            "trusted_dataset_exception": (
                {
                    "license": trusted_exception.license,
                    "source_access_allowed": trusted_exception.source_access_allowed,
                }
                if trusted_exception is not None else None
            ),
        }
        if evidence.vendor or evidence.generated or evidence.third_party or evidence.copied or evidence.minified:
            return LicenseDecision(
                "BLOCK", None, False, False, None, 1.0,
                "vendor_third_party_generated_copied_or_minified",
                provenance,
            )

        if not code:
            selected = canonical_license(evidence.dataset_license) or canonical_license(evidence.source_access_terms)
            return LicenseDecision(
                "MANIFEST_GOVERNED", selected, None, None, None, None,
                "natural_or_knowledge_rights_governed_by_source_manifest", provenance,
            )

        if trusted_exception is not None:
            dataset_license = canonical_license(evidence.dataset_license)
            if (
                dataset_license == trusted_exception.license
                and trusted_exception.source_access_allowed
            ):
                return LicenseDecision(
                    "ALLOW", dataset_license, True, True, True, 0.95,
                    "approved_dataset_level_code_exception", provenance,
                )
            return LicenseDecision(
                "BLOCK", dataset_license, False, False, None, 0.0,
                "trusted_dataset_exception_license_or_access_mismatch", provenance,
            )

        observed = {
            "repository": canonical_license(evidence.repo_spdx),
            "nearest_path": canonical_license(evidence.nearest_path_spdx),
            "file_header": canonical_license(evidence.file_header_spdx),
        }
        required_missing = [name for name in ("repository", "nearest_path") if observed[name] is None]
        if observed["file_header"] is None and not evidence.file_header_absence_high_confidence:
            required_missing.append("file_header_or_high_confidence_absence")
        if evidence.source_access_allowed is not True:
            required_missing.append("source_access_permission")
        if required_missing:
            return LicenseDecision(
                "BLOCK", observed["file_header"] or observed["nearest_path"], False, False, None, 0.0,
                "code_strict_v1_missing:" + ",".join(required_missing), provenance,
            )

        for name, selected in observed.items():
            if selected is None:
                continue
            bucket = _license_bucket(selected)
            if bucket == "BLOCK":
                return LicenseDecision(
                    "BLOCK", selected, False, False, None, 1.0,
                    f"code_strict_v1_blocked_{name}_license", provenance,
                )
            if bucket == "QUARANTINE":
                return LicenseDecision(
                    "QUARANTINE", selected, None, None, True, 0.95,
                    f"code_strict_v1_review_{name}_license", provenance,
                )

        selected = observed["file_header"] or observed["nearest_path"]
        return LicenseDecision(
            "ALLOW", selected, True, True, True, 0.98,
            "code_strict_v1_conjunctive_allow", provenance,
        )


def _license_bucket(value: str) -> str:
    if value in STRICT_CODE_ALLOWLIST:
        return "ALLOW"
    if value in OPTIONAL_REVIEW_LICENSES:
        return "QUARANTINE"
    upper = value.upper()
    if re.match(r"^(GPL|AGPL|LGPL)([-+*]|$)", upper):
        return "QUARANTINE"
    if upper.startswith(("MPL", "EPL", "CDDL")):
        return "QUARANTINE"
    marker = re.sub(r"[^A-Z0-9]+", "-", upper).strip("-")
    if (
        marker in {"NOASSERTION", "NO-LICENSE", "CUSTOM", "SOURCE-AVAILABLE", "MIXED-UNRESOLVED"}
        or "SOURCE-AVAILABLE" in marker
        or marker.startswith("MIXED")
    ):
        return "BLOCK"
    return "BLOCK"


def rights_policy_for_record(record: M17Record) -> str:
    if record.record_type == "issue_pr_review":
        return "issue_pr_user_prose"
    if record.record_type == "execution_trace":
        return "execution_derived"
    if record.record_type == "synthetic_code" or (record.synthetic and record.is_code_like):
        return "synthetic_derived_code"
    if record.record_type in REPOSITORY_CHANGE_TYPES:
        return "repository_change_code"
    if record.record_type in SOURCE_FILE_TYPES or record.domain == "code":
        return "source_file_code"
    return "natural_or_knowledge"


def evidence_from_record(record: M17Record) -> LicenseEvidence:
    repo_meta = record.repository_metadata or {}
    return LicenseEvidence(
        repo_spdx=repo_meta.get("repo_license_spdx"),
        nearest_path_spdx=repo_meta.get("nearest_path_license_spdx") or repo_meta.get("nearest_license_file"),
        file_header_spdx=repo_meta.get("file_header_license_spdx"),
        source_access_terms=record.content_license,
        dataset_license=record.dataset_license,
        vendor=repo_meta.get("is_vendor"),
        generated=repo_meta.get("is_generated"),
        third_party=repo_meta.get("is_third_party"),
        copied=repo_meta.get("is_copied"),
        minified=repo_meta.get("is_minified"),
        source_access_allowed=repo_meta.get("source_access_allowed"),
        file_header_absence_high_confidence=repo_meta.get("file_header_absence_high_confidence"),
        source_dataset=record.source_dataset,
        provenance={
            "repository_metadata_present": record.repository_metadata is not None,
            "source_dataset": record.source_dataset,
            "source_family": record.source_family,
        },
    )


def apply_license_policy(record: M17Record, resolver: LicenseResolver | None = None) -> LicenseDecision:
    resolver = resolver or LicenseResolver()
    rights_policy = rights_policy_for_record(record)
    record.rights_policy = rights_policy
    if rights_policy == "natural_or_knowledge":
        decision = resolver.resolve(evidence_from_record(record), code=False)
    elif rights_policy == "issue_pr_user_prose":
        decision = LicenseDecision(
            "QUARANTINE", record.content_license, None, None, None, None,
            "issue_pr_user_prose_requires_independent_rights_review",
            {"source_dataset": record.source_dataset, "repository_root_not_authoritative": True},
        )
    elif rights_policy in {"synthetic_derived_code", "execution_derived"}:
        verification = record.verification or {}
        complete = bool(
            record.seed_document_ids
            and record.generator_model
            and record.generator_revision
            and record.generator_prompt_hash
            and verification.get("seed_rights_resolved") is True
            and verification.get("generator_terms_allow") is True
            and verification.get("passed") is True
        )
        decision = LicenseDecision(
            "ALLOW" if complete else "QUARANTINE",
            record.content_license,
            True if complete else None,
            True if complete else None,
            record.attribution_required,
            0.95 if complete else 0.0,
            "derived_provenance_verified" if complete else "derived_seed_generator_verifier_rights_unresolved",
            {
                "seed_count": len(record.seed_document_ids),
                "generator_revision_present": bool(record.generator_revision),
                "verification_present": record.verification is not None,
            },
        )
    else:
        decision = resolver.resolve(evidence_from_record(record), code=True)
    record.license_policy = decision.policy
    record.content_license = decision.content_license
    record.commercial_allowed = decision.commercial_allowed
    record.redistribution_allowed = decision.redistribution_allowed
    record.attribution_required = decision.attribution_required
    record.license_confidence = decision.confidence
    record.license_provenance = dict(decision.provenance)
    record.extra["license_reason"] = decision.reason
    record.extra["license_provenance"] = dict(decision.provenance)
    if decision.policy in {"BLOCK", "QUARANTINE"}:
        record.split = "quarantine" if decision.policy == "QUARANTINE" else "blocked"
        record.rejected = True
        record.rejection_reason = f"license:{decision.reason}"
    return decision


__all__ = [
    "LicenseDecision",
    "LicenseEvidence",
    "LicenseResolver",
    "OPTIONAL_REVIEW_LICENSES",
    "STRICT_CODE_ALLOWLIST",
    "apply_license_policy",
    "canonical_license",
    "evidence_from_record",
    "rights_policy_for_record",
]
