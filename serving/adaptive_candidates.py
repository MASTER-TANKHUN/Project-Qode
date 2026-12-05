"""CoQTok-v7 default-2, adaptive-to-6 candidate policy.

This is the serving policy frozen in ``10_COQTOK_V6.md`` sections 12-13:

* enumerate two distinct, independent candidates by default;
* use the measured collision agreement ``sum(p**2)``;
* agreement > .8 answers immediately;
* agreement < .2 does not burn more model calls pretending that 24.5% is
  confidence -- it returns an explicit uncertainty and asks for outside
  evidence/verifier;
* the inclusive .2-.8 middle band is the only place that expands, and it
  expands to six independent candidates before role-separated arbitration;
* conditioned refinement is never counted as independent evidence, and a
  refined answer cannot be accepted without a final verifier that sees only
  the original prompt and final answer, never the correction transcript.

The policy is model-agnostic on purpose.  ``model_candidates.py`` provides a
real logits-backed enumerator; tests can use a deterministic source without
loading a checkpoint.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol, Sequence


def prompt_digest(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _answer_key(content: str, token_ids: tuple[int, ...]) -> str:
    # Answers, not tokenisations, are the unit section 13 cares about.  Token
    # ids are only the fallback for a non-text adapter.
    normalized = " ".join(content.split()).casefold()
    payload = normalized.encode("utf-8") if normalized else repr(token_ids).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class Candidate:
    content: str
    score: float
    token_ids: tuple[int, ...] = ()
    conditioning_digest: str = ""
    generation_method: Literal["enumerated", "conditioned_refinement"] = "enumerated"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return _answer_key(self.content, self.token_ids)


@dataclass(frozen=True)
class CandidateBatch:
    candidates: tuple[Candidate, ...]
    agreement: float
    agreement_metric: str = "sum_p_squared"
    trace: dict[str, Any] = field(default_factory=dict)


class CandidateSource(Protocol):
    def enumerate(
        self,
        prompt: str,
        count: int,
        *,
        exclude_keys: frozenset[str] = frozenset(),
    ) -> CandidateBatch: ...


@dataclass(frozen=True)
class ArbitrationDecision:
    candidate_key: str
    reason: str
    critiques: dict[str, str] = field(default_factory=dict)
    role_trace: tuple[str, ...] = ("adversarial_critic", "comparative_judge")


class Arbiter(Protocol):
    def arbitrate(
        self, prompt: str, candidates: Sequence[Candidate]
    ) -> ArbitrationDecision: ...


@dataclass(frozen=True)
class Verification:
    accepted: bool
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)


class BlindVerifier(Protocol):
    def verify(self, prompt: str, candidate: Candidate) -> Verification: ...


class Refiner(Protocol):
    def refine(
        self,
        prompt: str,
        candidate: Candidate,
        decision: ArbitrationDecision,
    ) -> Candidate: ...


Critic = Callable[[str, Candidate], str]
Judge = Callable[[str, Sequence[Candidate], dict[str, str]], tuple[str, str]]


@dataclass
class RoleSeparatedArbiter:
    """Arbitration with deliberately asymmetric roles (§12.6).

    A critic is asked to find a concrete failure in each answer.  A separate
    judge receives all candidates and those critiques and returns
    ``(candidate_key, reason)``.  Merely asking two neutral copies "which is
    best?" is intentionally not exposed as a default.
    """

    critic: Critic
    judge: Judge

    def arbitrate(
        self, prompt: str, candidates: Sequence[Candidate]
    ) -> ArbitrationDecision:
        critiques = {candidate.key: self.critic(prompt, candidate) for candidate in candidates}
        selected, reason = self.judge(prompt, candidates, critiques)
        valid = {candidate.key for candidate in candidates}
        if selected not in valid:
            raise RuntimeError(
                f"arbiter selected unknown candidate {selected!r}; valid keys={sorted(valid)}"
            )
        return ArbitrationDecision(
            candidate_key=selected,
            reason=reason,
            critiques=critiques,
        )


@dataclass(frozen=True)
class AdaptiveCandidateConfig:
    initial_candidates: int = 2
    max_candidates: int = 6
    low_agreement: float = 0.2
    high_agreement: float = 0.8

    def __post_init__(self) -> None:
        if self.initial_candidates != 2:
            raise ValueError("CoQTok-v7 fixes initial_candidates=2")
        if self.max_candidates != 6:
            raise ValueError("CoQTok-v7 fixes max_candidates=6")
        if not 0.0 <= self.low_agreement < self.high_agreement <= 1.0:
            raise ValueError("agreement thresholds must satisfy 0 <= low < high <= 1")


@dataclass(frozen=True)
class AdaptiveResult:
    status: Literal[
        "ANSWERED_HIGH_AGREEMENT",
        "ANSWERED_AFTER_ESCALATION",
        "UNCERTAIN_LOW_AGREEMENT",
        "REJECTED_BY_BLIND_VERIFIER",
    ]
    answer: Candidate | None
    agreement: float
    candidate_count: int
    escalated: bool
    message: str
    arbitration: ArbitrationDecision | None = None
    verification: Verification | None = None
    trace: dict[str, Any] = field(default_factory=dict)


class AdaptiveCandidatePolicy:
    def __init__(
        self,
        source: CandidateSource,
        *,
        arbiter: Arbiter,
        verifier: BlindVerifier | None = None,
        refiner: Refiner | None = None,
        config: AdaptiveCandidateConfig | None = None,
    ) -> None:
        self.source = source
        self.arbiter = arbiter
        self.verifier = verifier
        self.refiner = refiner
        self.config = config or AdaptiveCandidateConfig()
        if refiner is not None and verifier is None:
            raise ValueError(
                "section 13.5 forbids refinement without a blind final verifier"
            )

    @staticmethod
    def _validate_batch(
        batch: CandidateBatch,
        *,
        prompt_hash: str,
        expected_count: int,
        excluded: frozenset[str],
    ) -> None:
        if len(batch.candidates) != expected_count:
            raise RuntimeError(
                f"candidate source returned {len(batch.candidates)}, expected {expected_count}"
            )
        if batch.agreement_metric != "sum_p_squared":
            raise RuntimeError(
                f"v7 requires agreement=sum_p_squared, got {batch.agreement_metric!r}"
            )
        if not math.isfinite(batch.agreement) or not 0.0 <= batch.agreement <= 1.0:
            raise RuntimeError(f"invalid agreement {batch.agreement!r}")

        keys = [candidate.key for candidate in batch.candidates]
        if len(set(keys)) != len(keys):
            raise RuntimeError("candidate enumeration returned duplicate answers")
        overlap = set(keys) & set(excluded)
        if overlap:
            raise RuntimeError(f"expanded enumeration repeated candidates: {sorted(overlap)}")

        for candidate in batch.candidates:
            if candidate.generation_method != "enumerated":
                raise RuntimeError(
                    "independent evidence must be enumerated, not sampled or conditioned"
                )
            if candidate.conditioning_digest != prompt_hash:
                raise RuntimeError(
                    "candidate saw context other than the original prompt; agreement is no "
                    "longer an independent confidence signal"
                )

    @staticmethod
    def _best(candidates: Sequence[Candidate]) -> Candidate:
        return max(candidates, key=lambda candidate: candidate.score)

    def run(self, prompt: str) -> AdaptiveResult:
        cfg = self.config
        p_hash = prompt_digest(prompt)
        initial = self.source.enumerate(prompt, cfg.initial_candidates)
        self._validate_batch(
            initial,
            prompt_hash=p_hash,
            expected_count=cfg.initial_candidates,
            excluded=frozenset(),
        )
        agreement = initial.agreement
        base_trace: dict[str, Any] = {
            "policy": "CoQTok-v7-default2-adaptive6",
            "agreement_metric": initial.agreement_metric,
            "thresholds": {"low": cfg.low_agreement, "high": cfg.high_agreement},
            "initial_source_trace": initial.trace,
            "independent_candidate_keys": [candidate.key for candidate in initial.candidates],
        }

        # The strict inequalities are from §13.6. Exactly .2 or .8 belongs to
        # the measured middle arbitration band.
        if agreement > cfg.high_agreement:
            answer = self._best(initial.candidates)
            return AdaptiveResult(
                status="ANSWERED_HIGH_AGREEMENT",
                answer=answer,
                agreement=agreement,
                candidate_count=2,
                escalated=False,
                message="high agreement; escalation has negligible measured value",
                trace=base_trace,
            )

        if agreement < cfg.low_agreement:
            return AdaptiveResult(
                status="UNCERTAIN_LOW_AGREEMENT",
                answer=None,
                agreement=agreement,
                candidate_count=2,
                escalated=False,
                message=(
                    "low agreement: the correct answer is usually absent from the candidates; "
                    "request an external verifier or state uncertainty"
                ),
                trace=base_trace,
            )

        initial_keys = frozenset(candidate.key for candidate in initial.candidates)
        additional = self.source.enumerate(
            prompt,
            cfg.max_candidates - cfg.initial_candidates,
            exclude_keys=initial_keys,
        )
        self._validate_batch(
            additional,
            prompt_hash=p_hash,
            expected_count=cfg.max_candidates - cfg.initial_candidates,
            excluded=initial_keys,
        )
        candidates = (*initial.candidates, *additional.candidates)
        decision = self.arbiter.arbitrate(prompt, candidates)
        selected = next(
            (candidate for candidate in candidates if candidate.key == decision.candidate_key),
            None,
        )
        if selected is None:
            raise RuntimeError("arbiter decision does not name one of the six candidates")

        final = self.refiner.refine(prompt, selected, decision) if self.refiner else selected
        if self.refiner is not None:
            if final.generation_method != "conditioned_refinement":
                raise RuntimeError("a refiner must label its output conditioned_refinement")
            if final.key in {candidate.key for candidate in candidates}:
                raise RuntimeError("refiner claimed to refine but returned an unchanged answer")

        verification = self.verifier.verify(prompt, final) if self.verifier else None
        trace = {
            **base_trace,
            "expanded_source_trace": additional.trace,
            "independent_candidate_keys": [candidate.key for candidate in candidates],
            "role_trace": list(decision.role_trace),
            "refined": self.refiner is not None,
            "blind_verifier_input": "original_prompt_plus_final_answer_only"
            if verification else None,
        }
        if verification is not None and not verification.accepted:
            return AdaptiveResult(
                status="REJECTED_BY_BLIND_VERIFIER",
                answer=None,
                agreement=agreement,
                candidate_count=6,
                escalated=True,
                message="blind final verification rejected the selected answer",
                arbitration=decision,
                verification=verification,
                trace=trace,
            )

        return AdaptiveResult(
            status="ANSWERED_AFTER_ESCALATION",
            answer=final,
            agreement=agreement,
            candidate_count=6,
            escalated=True,
            message="middle agreement band: enumerated six, then role-separated arbitration",
            arbitration=decision,
            verification=verification,
            trace=trace,
        )
