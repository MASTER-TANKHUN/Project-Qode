"""Fill-in-the-Middle transform.

Master plan §14 makes FIM a first-class objective from base training, applied to
30-50% of eligible code samples, in the PSM form:

    <fim_prefix> prefix <fim_suffix> suffix <fim_middle> target_middle

The invariant this module exists to guarantee: **the transform is lossless.**
`prefix + middle + suffix` reconstructs the original document byte-for-byte. A
FIM transform that quietly drops or duplicates a character would corrupt the
objective in a way that only shows up as unexplained loss behaviour, so
`reconstruct()` is tested rather than assumed.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Literal

from .schema import stable_hash
from .tokenizer import FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX

FimMode = Literal["psm", "spm"]


@dataclass
class FimConfig:
    # §14: "30-50% of eligible code samples"
    rate: float = 0.40
    # Fraction of FIM examples using SPM order instead of PSM. Both orders are
    # used at inference by different editors, so the model should see both.
    spm_fraction: float = 0.25
    min_document_chars: int = 64
    min_middle_chars: int = 8
    max_middle_fraction: float = 0.50
    # Split at line boundaries rather than arbitrary offsets: real infill
    # requests arrive at cursor positions, and mid-token splits teach the model
    # to complete fragments it will never see in practice.
    line_aligned: bool = True
    seed: int = 20260809
    # A randomly chosen line span can land entirely on blank lines, producing a
    # middle too short to be a useful target. Without retries such a document is
    # dropped from the FIM objective entirely -- which silently biases the FIM
    # subset toward densely-packed files. Retries are drawn from the same seeded
    # RNG, so the result stays deterministic.
    max_split_attempts: int = 8
    # Versioning preserves M1/M1.6 parity while exposing the M1.7 policy as an
    # explicit opt-in configuration.
    policy_version: str = "m1.0_legacy"
    eligible_record_types: tuple[str, ...] = ()
    allow_cross_file_middle: bool = False
    # M1.7 names the same quantity explicitly.  Kept at the end so legacy
    # positional construction retains its historical argument order.
    candidate_probability: float | None = None

    def __post_init__(self) -> None:
        if self.candidate_probability is None:
            self.candidate_probability = self.rate
        else:
            if not 0.0 <= self.candidate_probability <= 1.0:
                raise ValueError("candidate_probability must be in [0, 1]")
            self.rate = self.candidate_probability
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError("rate must be in [0, 1]")
        if not 0.0 <= self.spm_fraction <= 1.0:
            raise ValueError("spm_fraction must be in [0, 1]")

    @classmethod
    def m17(cls, **overrides) -> "FimConfig":
        explicit_rate = "rate" in overrides
        explicit_candidate = "candidate_probability" in overrides
        if explicit_rate and explicit_candidate:
            if float(overrides["rate"]) != float(overrides["candidate_probability"]):
                raise ValueError("conflicting M1.7 rate and candidate_probability")
        elif explicit_rate:
            overrides["candidate_probability"] = overrides["rate"]
        elif explicit_candidate:
            overrides["rate"] = overrides["candidate_probability"]
        values = {
            "rate": 0.45,
            "candidate_probability": 0.45,
            "spm_fraction": 0.50,
            "policy_version": "m1.7_v1",
            "eligible_record_types": ("source_code", "test", "repository_pack", "config_build", "repair"),
            "allow_cross_file_middle": False,
        }
        values.update(overrides)
        return cls(**values)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FimExample:
    prefix: str
    middle: str
    suffix: str
    mode: FimMode

    def reconstruct(self) -> str:
        """The original document. Must equal the input exactly."""
        return self.prefix + self.middle + self.suffix

    def to_text(self) -> str:
        """Serialized training text with the §6.2 sentinels."""
        if self.mode == "psm":
            return (
                f"{FIM_PREFIX}{self.prefix}"
                f"{FIM_SUFFIX}{self.suffix}"
                f"{FIM_MIDDLE}{self.middle}"
            )
        return (
            f"{FIM_PREFIX}{FIM_SUFFIX}{self.suffix}"
            f"{FIM_MIDDLE}{self.prefix}{self.middle}"
        )


def should_apply_fim(document_id: str, cfg: FimConfig) -> bool:
    """Deterministic per-document decision.

    Keyed on the document id rather than drawn from a stream RNG so that the
    same document gets the same treatment regardless of corpus order, shard
    count, or how many workers processed it.
    """
    bucket = stable_hash(f"fim:{cfg.seed}", document_id) % 1_000_000
    return bucket < cfg.candidate_probability * 1_000_000


def fim_mode_for_document(document_id: str, cfg: FimConfig) -> FimMode:
    """Deterministic PSM/SPM rank; M1.7 uses an exact 50/50 hash partition."""

    bucket = stable_hash(f"fim-mode:{cfg.seed}", document_id) % 1_000_000
    return "spm" if bucket < cfg.spm_fraction * 1_000_000 else "psm"


def make_fim_example(text: str, document_id: str, cfg: FimConfig | None = None) -> FimExample | None:
    """Split one document. Returns None if it is not eligible."""
    cfg = cfg or FimConfig()
    if len(text) < cfg.min_document_chars:
        return None

    rng = random.Random(stable_hash(f"fim-split:{cfg.seed}", document_id))

    prefix = middle = suffix = ""
    for _attempt in range(cfg.max_split_attempts):
        if cfg.line_aligned and "\n" in text:
            lines = text.splitlines(keepends=True)
            if len(lines) < 3:
                return None
            # Choose a contiguous line span for the middle.
            max_span = max(1, int(len(lines) * cfg.max_middle_fraction))
            span = rng.randint(1, max_span)
            start = rng.randint(0, len(lines) - span)
            prefix = "".join(lines[:start])
            middle = "".join(lines[start : start + span])
            suffix = "".join(lines[start + span :])
        else:
            max_middle = max(cfg.min_middle_chars, int(len(text) * cfg.max_middle_fraction))
            length = rng.randint(cfg.min_middle_chars, max_middle)
            start = rng.randint(0, len(text) - length)
            prefix = text[:start]
            middle = text[start : start + length]
            suffix = text[start + length :]

        # A span of blank lines is long enough but carries no target signal.
        if len(middle) >= cfg.min_middle_chars and middle.strip():
            break
    else:
        return None

    mode: FimMode = (
        fim_mode_for_document(document_id, cfg)
        if cfg.policy_version == "m1.7_v1"
        else "spm" if rng.random() < cfg.spm_fraction else "psm"
    )
    example = FimExample(prefix=prefix, middle=middle, suffix=suffix, mode=mode)

    # Cheap, unconditional lossless check. If this ever fires the bug is in this
    # function, and catching it here beats discovering it after a training run.
    if example.reconstruct() != text:
        raise AssertionError(
            f"FIM transform is lossy for document {document_id!r}: "
            f"{len(example.reconstruct())} chars reconstructed vs {len(text)} original"
        )
    return example


def is_fim_eligible(record, cfg: FimConfig | None = None) -> bool:
    """Eligibility gate for M1.7; a record is always treated as one file."""

    cfg = cfg or FimConfig.m17()
    record_type = getattr(record, "record_type", None)
    if cfg.policy_version == "m1.7_v1":
        if record_type not in cfg.eligible_record_types:
            return False
        if getattr(record, "domain", None) != "code":
            return False
        if getattr(record, "file_path", None) in (None, "", "UNKNOWN"):
            return False
    return True


def make_fim_for_record(record, cfg: FimConfig | None = None) -> FimExample | None:
    """Apply FIM to one file only; neighboring files are never concatenated."""

    cfg = cfg or FimConfig.m17()
    if not is_fim_eligible(record, cfg):
        return None
    document_id = getattr(record, "document_id", None) or getattr(record, "file_path", "unknown")
    if cfg.policy_version == "m1.7_v1" and not should_apply_fim(document_id, cfg):
        return None
    return make_fim_example(record.payload if hasattr(record, "payload") else record.content, document_id, cfg)


M17_FIM_CONFIG = FimConfig.m17()
