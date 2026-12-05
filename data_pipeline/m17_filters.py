"""M1.7 language/domain-aware filtering.

The legacy filter chain remains available for M1--M1.6 parity.  This module is
the opt-in M1.7 policy: natural-language decisions use script and corruption
signals, never a global ASCII/non-ASCII ceiling.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from .license_policy import LicenseResolver, apply_license_policy, rights_policy_for_record
from .schema_v2 import M17Record

if TYPE_CHECKING:
    from .m17_engine import FilterFacts

_MOJIBAKE_MARKERS = (
    "\ufffd", "Ã", "Â", "â€", "ðŸ", "â€™", "â€œ", "๏ฟฝ", "ï¿½",
)
_MT_MARKERS = re.compile(r"(?i)\b(?:translated from|machine translation|google translate|翻訳|แปลโดยเครื่อง)\b")


@dataclass(frozen=True)
class ScriptMetrics:
    language: str | None
    language_probabilities: dict[str, float]
    thai_script_ratio: float
    latin_script_ratio: float
    code_switch_score: float
    other_script_ratio: float
    unicode_normalization_quality: float
    mojibake_score: float
    ocr_suspicion: float
    machine_translation_score: float | None


def _is_thai(ch: str) -> bool:
    return "\u0e00" <= ch <= "\u0e7f"


def _is_latin(ch: str) -> bool:
    name = unicodedata.name(ch, "")
    return "LATIN" in name


def measure_script_metrics(record: M17Record) -> ScriptMetrics:
    text = record.payload
    letters = [ch for ch in text if ch.isalpha()]
    thai = sum(_is_thai(ch) for ch in letters)
    latin = sum(_is_latin(ch) for ch in letters)
    other = max(0, len(letters) - thai - latin)
    denom = max(1, len(letters))
    thai_ratio = thai / denom
    latin_ratio = latin / denom
    other_ratio = other / denom
    mixed = min(thai_ratio, latin_ratio) * 2.0
    if thai and latin:
        mixed = min(1.0, mixed + 0.10)

    probs = dict(record.language_probabilities)
    if not probs:
        probs = {"th": thai_ratio, "en": latin_ratio}
        total = sum(probs.values())
        if total:
            probs = {key: value / total for key, value in probs.items()}
    declared = record.language
    language = declared
    if language is None and thai_ratio >= 0.55 and other_ratio <= 0.20:
        language = "th"
    elif language is None and latin_ratio >= 0.75 and other_ratio <= 0.20:
        language = "en"
    elif language is None and thai and latin:
        language = "mul"

    bad_marker_count = sum(text.count(marker) for marker in _MOJIBAKE_MARKERS)
    mojibake_score = min(1.0, bad_marker_count / max(1, len(text) // 80))
    if not unicodedata.is_normalized("NFC", text):
        normalization_quality = 0.0
    else:
        normalization_quality = 1.0

    suspicious_repeats = len(re.findall(r"(.)\1{7,}", text))
    control_chars = sum(1 for ch in text if unicodedata.category(ch) == "Cc" and ch not in "\n\t\r")
    ocr_score = min(1.0, (suspicious_repeats + control_chars) / 5.0)
    mt_score = record.machine_translation_score
    if mt_score is None and _MT_MARKERS.search(text):
        mt_score = 0.90
    return ScriptMetrics(
        language=language,
        language_probabilities=probs,
        thai_script_ratio=thai_ratio,
        latin_script_ratio=latin_ratio,
        code_switch_score=min(1.0, mixed),
        other_script_ratio=other_ratio,
        unicode_normalization_quality=normalization_quality,
        mojibake_score=mojibake_score,
        ocr_suspicion=ocr_score,
        machine_translation_score=mt_score,
    )


@dataclass
class M17FilterConfig:
    min_bytes: int = 16
    max_bytes: int = 8 * 1024 * 1024
    min_alnum_fraction: float = 0.15
    max_other_script_ratio: float = 0.35
    max_mojibake_score: float = 0.05
    max_ocr_suspicion: float = 1.0
    max_machine_translation_score: float = 1.01
    reject_machine_translation: bool = False
    reject_unknown_language: bool = False
    allowed_languages: tuple[str, ...] | None = None
    code_vendor_dirs: tuple[str, ...] = (
        "vendor", "third_party", "thirdparty", "node_modules", "generated", "dist", "build",
    )
    reject_generated_code: bool = True
    reject_empty: bool = True
    enable_license_gate: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class M17FilterStats:
    seen: int = 0
    accepted: int = 0
    rejected: int = 0
    reasons: Counter[str] = field(default_factory=Counter)
    metrics: dict[str, float] = field(default_factory=lambda: {
        "thai_script_ratio_sum": 0.0,
        "latin_script_ratio_sum": 0.0,
        "code_switch_score_sum": 0.0,
        "other_script_ratio_sum": 0.0,
    })

    def to_dict(self) -> dict[str, Any]:
        return {
            "seen": self.seen,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "rejection_reasons": dict(self.reasons.most_common()),
            "metrics": dict(self.metrics),
        }


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((count / n) * math.log2(count / n) for count in counts.values())


def _record_type_is_natural(record: M17Record) -> bool:
    return record.domain in {"language", "knowledge"} and not record.is_code_like


def _path_is_vendor(record: M17Record, cfg: M17FilterConfig) -> bool:
    path = (record.file_path or "").replace("\\", "/").lower()
    return any(part in cfg.code_vendor_dirs for part in path.split("/"))


def _quality_reason(
    record: M17Record,
    cfg: M17FilterConfig,
    facts: "FilterFacts | None" = None,
) -> str | None:
    text = record.payload
    if cfg.reject_empty and (facts.stripped_empty if facts else not text.strip()):
        return "empty"
    byte_count = facts.utf8_bytes if facts else len(text.encode("utf-8"))
    if byte_count < cfg.min_bytes:
        return "too_small"
    if byte_count > cfg.max_bytes:
        return "too_large"
    if facts.has_null if facts else "\x00" in text:
        return "binary_or_corrupt"
    alnum_fraction = (
        facts.alnum_fraction
        if facts
        else (sum(ch.isalnum() for ch in text) / len(text) if text else 0.0)
    )
    if text and alnum_fraction < cfg.min_alnum_fraction:
        return "low_alnum"
    entropy = facts.entropy if facts else _entropy(text)
    if entropy < 1.0:
        return "low_entropy"
    return None


def apply_m17_filters(
    record: M17Record,
    cfg: M17FilterConfig | None = None,
    *,
    stats: M17FilterStats | None = None,
    license_resolver: LicenseResolver | None = None,
    filter_facts: "FilterFacts | None" = None,
) -> str | None:
    """Apply deterministic M1.7 filters and return the first rejection reason."""

    cfg = cfg or M17FilterConfig()
    prior_rejection = record.rejection_reason if record.rejected else None
    metrics = filter_facts.script_metrics if filter_facts else measure_script_metrics(record)
    record.language_probabilities = dict(metrics.language_probabilities)
    record.thai_script_ratio = metrics.thai_script_ratio
    record.latin_script_ratio = metrics.latin_script_ratio
    record.code_switch_score = metrics.code_switch_score
    record.quality_scores.update({
        "unicode_normalization_quality": metrics.unicode_normalization_quality,
        "mojibake_score": metrics.mojibake_score,
        "ocr_suspicion": metrics.ocr_suspicion,
        "code_switch_score": metrics.code_switch_score,
        "other_script_ratio": metrics.other_script_ratio,
    })
    if record.machine_translation_score is None:
        record.machine_translation_score = metrics.machine_translation_score

    reason: str | None = _quality_reason(record, cfg, filter_facts)
    if reason is None and record.rejected:
        reason = prior_rejection or "pre_rejected"
    if reason is None and metrics.mojibake_score > cfg.max_mojibake_score:
        reason = "mojibake"
    if reason is None and metrics.ocr_suspicion > cfg.max_ocr_suspicion:
        reason = "ocr_suspicion"

    # This branch is intentionally only for text-like domains.  Code may have
    # Unicode identifiers/comments, and Thai text is not a corruption signal.
    if reason is None and _record_type_is_natural(record):
        declared = (record.language or metrics.language or "").lower()
        if cfg.reject_unknown_language and not declared:
            reason = "language_unknown"
        elif cfg.allowed_languages is not None and declared and declared not in cfg.allowed_languages and declared != "mul":
            reason = "language_not_allowed"
        elif metrics.other_script_ratio > cfg.max_other_script_ratio and declared in {"th", "en", "mul", "th-en"}:
            # Mixed Thai-English receives a pass when its signal is genuinely
            # bilingual; only unrelated script contamination is blocked.
            reason = "other_script_contamination"
        elif cfg.reject_machine_translation and (record.machine_translation_score or 0.0) > cfg.max_machine_translation_score:
            reason = "machine_translation_suspicion"

    rights_policy = rights_policy_for_record(record)
    record.rights_policy = rights_policy
    if reason is None and rights_policy in {"source_file_code", "repository_change_code"}:
        if _path_is_vendor(record, cfg):
            reason = "vendor_or_generated_dir"
        elif cfg.reject_generated_code and (record.repository_metadata or {}).get("is_generated") is True:
            reason = "generated_code"

    # Strict v1 is mandatory for code.  Natural/knowledge sources may have
    # heterogeneous or unavailable page-level rights; their source manifest
    # status and redistribution policy handle that uncertainty without making
    # an unknown content license look like a Thai quality failure.
    if reason is None and cfg.enable_license_gate:
        decision = apply_license_policy(record, license_resolver)
        if decision.policy == "BLOCK":
            reason = record.rejection_reason or "license:block"
        elif decision.policy == "QUARANTINE":
            reason = record.rejection_reason or "license:quarantine"

    record.rejected = reason is not None
    record.rejection_reason = reason
    if reason is not None and record.split not in {"blocked", "quarantine"}:
        record.split = "blocked"

    if stats is not None:
        stats.seen += 1
        for key, value in {
            "thai_script_ratio_sum": metrics.thai_script_ratio,
            "latin_script_ratio_sum": metrics.latin_script_ratio,
            "code_switch_score_sum": metrics.code_switch_score,
            "other_script_ratio_sum": metrics.other_script_ratio,
        }.items():
            stats.metrics[key] += value
        if reason is None:
            stats.accepted += 1
        else:
            stats.rejected += 1
            stats.reasons[reason] += 1
    return reason


__all__ = [
    "M17FilterConfig",
    "M17FilterStats",
    "ScriptMetrics",
    "apply_m17_filters",
    "measure_script_metrics",
]
