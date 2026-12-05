"""Concrete model-backed roles for CoQTok-v7 candidate serving.

The adaptive controller deliberately keeps candidate enumeration, criticism,
judging, correction, and final verification as different roles.  This module
wires those roles to a real logits adapter without giving them shared chat
history:

* each critic call sees one candidate and the original task;
* the comparative judge sees the six candidates and their critiques;
* refinement is unavailable without a non-empty external/mechanical evidence
  provider;
* the final verifier starts from a fresh prompt containing only the original
  task and final answer.  It cannot see the critiques, evidence, or correction
  transcript through this API.

These are correctness-reference decoders.  They intentionally avoid hidden
conversation state and KV-cache assumptions; an optimized server may replace
the mechanics while preserving the prompt contracts and parsers.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Protocol, Sequence

import torch

from .adaptive_candidates import (
    ArbitrationDecision,
    Candidate,
    Verification,
)
from .model_candidates import LogitsTextModel


class TextCompleter(Protocol):
    """A stateless completion call: no conversation transcript is retained."""

    def complete(self, prompt: str) -> str: ...


class EvidenceProvider(Protocol):
    """Return executable, structural, retrieval, or test evidence for a correction."""

    def evidence(self, prompt: str, candidate: Candidate) -> str: ...


@dataclass(frozen=True)
class GreedyTextCompleter:
    """Minimal greedy completion adapter shared by PQode and HF models."""

    model: LogitsTextModel
    max_new_tokens: int = 192
    eos_token_id: int | None = None

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

    @torch.no_grad()
    def complete(self, prompt: str) -> str:
        ids = [int(token) for token in self.model.encode(prompt)]
        if not ids:
            raise ValueError("role prompt encoded to no tokens")
        max_prompt = max(1, self.model.max_context - self.max_new_tokens)
        ids = ids[-max_prompt:]
        generated: list[int] = []
        cache = self.model.new_kv_cache() if hasattr(self.model, "new_kv_cache") else None
        tensor = torch.tensor([ids], dtype=torch.long, device=self.model.device)
        next_logits = (
            self.model.cached_logits(tensor, cache)[0, -1]
            if cache is not None else self.model.logits(tensor)[0, -1]
        )
        for _ in range(self.max_new_tokens):
            token = int(next_logits.argmax().item())
            if self.eos_token_id is not None and token == self.eos_token_id:
                break
            generated.append(token)
            token_tensor = torch.tensor(
                [[token]], dtype=torch.long, device=self.model.device
            )
            if cache is not None:
                next_logits = self.model.cached_logits(token_tensor, cache)[0, -1]
            else:
                tensor = torch.tensor(
                    [ids + generated], dtype=torch.long, device=self.model.device
                )
                next_logits = self.model.logits(tensor)[0, -1]
        try:
            return str(self.model.tokenizer.decode(generated))
        except TypeError:
            return str(self.model.tokenizer.decode(tuple(generated)))


_SELECT_RE = re.compile(r"(?im)^\s*SELECT\s*:\s*C([1-6])\s*$")
_VERDICT_RE = re.compile(r"(?im)^\s*VERDICT\s*:\s*(ACCEPT|REJECT)\s*$")


def _bounded(text: str, limit: int) -> str:
    if limit <= 0:
        raise ValueError("text bound must be positive")
    return text if len(text) <= limit else text[:limit] + "\n[TRUNCATED]"


@dataclass(frozen=True)
class ModelRoleArbiter:
    """Run six adversarial critics followed by a separate comparative judge."""

    critic: TextCompleter
    judge: TextCompleter
    max_field_chars: int = 12_000

    def _critic_prompt(self, prompt: str, label: str, candidate: Candidate) -> str:
        return (
            "ROLE: ADVERSARIAL CRITIC\n"
            "Find one concrete, consequential failure. Check claims against the supplied task; "
            "do not choose a winner and do not rewrite the answer. If no failure is demonstrable, "
            "say exactly what remains unverified.\n\n"
            f"ORIGINAL TASK:\n{_bounded(prompt, self.max_field_chars)}\n\n"
            f"{label} ANSWER:\n{_bounded(candidate.content, self.max_field_chars)}\n\n"
            "CRITIQUE:"
        )

    def _judge_prompt(
        self,
        prompt: str,
        candidates: Sequence[Candidate],
        critiques: dict[str, str],
    ) -> str:
        blocks: list[str] = []
        for index, candidate in enumerate(candidates, start=1):
            blocks.append(
                f"C{index} ANSWER:\n{_bounded(candidate.content, self.max_field_chars)}\n"
                f"C{index} ADVERSARIAL CRITIQUE:\n"
                f"{_bounded(critiques[candidate.key], self.max_field_chars)}"
            )
        return (
            "ROLE: COMPARATIVE JUDGE\n"
            "Choose the candidate that best survives the concrete critiques and answers the original "
            "task. You are not the critic and must compare all candidates.\n\n"
            f"ORIGINAL TASK:\n{_bounded(prompt, self.max_field_chars)}\n\n"
            + "\n\n".join(blocks)
            + "\n\nReturn exactly two parts. The first line must be `SELECT: Cn` where n is a "
            "listed candidate. Then give a short reason on later lines.\nSELECT:"
        )

    def arbitrate(
        self, prompt: str, candidates: Sequence[Candidate]
    ) -> ArbitrationDecision:
        if len(candidates) != 6:
            raise ValueError("CoQTok-v7 comparative arbitration requires exactly six candidates")
        critiques: dict[str, str] = {}
        for index, candidate in enumerate(candidates, start=1):
            critique = self.critic.complete(self._critic_prompt(prompt, f"C{index}", candidate)).strip()
            if not critique:
                raise RuntimeError(f"critic returned an empty result for C{index}")
            critiques[candidate.key] = critique

        response = self.judge.complete(self._judge_prompt(prompt, candidates, critiques)).strip()
        match = _SELECT_RE.search(response)
        if match is None:
            raise RuntimeError("comparative judge did not emit a valid `SELECT: C1`...`SELECT: C6`")
        index = int(match.group(1)) - 1
        selected = candidates[index]
        reason = _SELECT_RE.sub("", response, count=1).strip() or "selected by comparative judge"
        return ArbitrationDecision(
            candidate_key=selected.key,
            reason=reason,
            critiques=critiques,
            role_trace=("adversarial_critic", "comparative_judge"),
        )


@dataclass(frozen=True)
class GroundedModelRefiner:
    """Conditioned correction that is impossible to call without real evidence."""

    completer: TextCompleter
    evidence_provider: EvidenceProvider
    max_field_chars: int = 12_000

    def refine(
        self,
        prompt: str,
        candidate: Candidate,
        decision: ArbitrationDecision,
    ) -> Candidate:
        evidence = self.evidence_provider.evidence(prompt, candidate).strip()
        if not evidence:
            raise RuntimeError("refinement requires non-empty grounded evidence")
        critique = decision.critiques.get(candidate.key, decision.reason)
        correction_prompt = (
            "ROLE: GROUNDED CORRECTOR\n"
            "Correct only failures supported by the supplied mechanical/retrieval evidence. "
            "Return the complete final answer, with no discussion of this correction prompt.\n\n"
            f"ORIGINAL TASK:\n{_bounded(prompt, self.max_field_chars)}\n\n"
            f"SELECTED ANSWER:\n{_bounded(candidate.content, self.max_field_chars)}\n\n"
            f"CRITIQUE:\n{_bounded(critique, self.max_field_chars)}\n\n"
            f"GROUNDED EVIDENCE:\n{_bounded(evidence, self.max_field_chars)}\n\n"
            "CORRECTED FINAL ANSWER:"
        )
        corrected = self.completer.complete(correction_prompt).strip()
        if not corrected:
            raise RuntimeError("grounded refiner returned an empty answer")
        conditioning = hashlib.sha256(correction_prompt.encode("utf-8")).hexdigest()
        return Candidate(
            content=corrected,
            score=candidate.score,
            conditioning_digest=conditioning,
            generation_method="conditioned_refinement",
            metadata={
                "source_candidate_key": candidate.key,
                "evidence_sha256": hashlib.sha256(evidence.encode("utf-8")).hexdigest(),
            },
        )


@dataclass(frozen=True)
class PromptedBlindVerifier:
    """Fresh-context final verifier; malformed output is rejected fail-closed."""

    completer: TextCompleter
    max_field_chars: int = 12_000

    def verify(self, prompt: str, candidate: Candidate) -> Verification:
        verifier_prompt = (
            "ROLE: BLIND FINAL VERIFIER\n"
            "Judge the proposed final answer against the original task. You have not seen and must "
            "not infer any critique or correction transcript. The first line must be exactly "
            "`VERDICT: ACCEPT` or `VERDICT: REJECT`; explain briefly on later lines.\n\n"
            f"ORIGINAL TASK:\n{_bounded(prompt, self.max_field_chars)}\n\n"
            f"PROPOSED FINAL ANSWER:\n{_bounded(candidate.content, self.max_field_chars)}\n\n"
            "VERDICT:"
        )
        response = self.completer.complete(verifier_prompt).strip()
        match = _VERDICT_RE.search(response)
        if match is None:
            return Verification(
                accepted=False,
                reason="blind verifier emitted no parseable verdict (fail-closed)",
                evidence={
                    "parser_valid": False,
                    "response_sha256": hashlib.sha256(response.encode("utf-8")).hexdigest(),
                },
            )
        accepted = match.group(1).upper() == "ACCEPT"
        reason = _VERDICT_RE.sub("", response, count=1).strip()
        return Verification(
            accepted=accepted,
            reason=reason or f"blind verifier returned {match.group(1).upper()}",
            evidence={
                "parser_valid": True,
                "input_contract": "original_prompt_plus_final_answer_only",
                "response_sha256": hashlib.sha256(response.encode("utf-8")).hexdigest(),
            },
        )
