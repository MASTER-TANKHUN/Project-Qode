from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from serving.adaptive_candidates import (
    AdaptiveCandidatePolicy,
    ArbitrationDecision,
    Candidate,
    CandidateBatch,
    RoleSeparatedArbiter,
    Verification,
    prompt_digest,
)
from serving.model_candidates import BeamConfig, EnumeratedBeamCandidateSource


@dataclass
class Source:
    agreement: float
    sampled: bool = False
    corrupt_conditioning: bool = False
    calls: list[tuple[int, frozenset[str]]] | None = None

    def __post_init__(self):
        self.calls = []

    def enumerate(self, prompt, count, *, exclude_keys=frozenset()):
        self.calls.append((count, exclude_keys))
        out = []
        index = 0
        while len(out) < count:
            candidate = Candidate(
                content=f"answer-{index}",
                token_ids=(index,),
                score=-float(index),
                conditioning_digest=(
                    "saw-old-answer" if self.corrupt_conditioning else prompt_digest(prompt)
                ),
                generation_method="conditioned_refinement" if self.sampled else "enumerated",
            )
            index += 1
            if candidate.key not in exclude_keys:
                out.append(candidate)
        return CandidateBatch(tuple(out), self.agreement)


class FirstArbiter:
    def arbitrate(self, prompt, candidates):
        return ArbitrationDecision(candidates[0].key, "first after adversarial review")


def policy(source, **kwargs):
    return AdaptiveCandidatePolicy(source, arbiter=FirstArbiter(), **kwargs)


def test_high_agreement_answers_with_exactly_two_and_never_escalates():
    source = Source(0.81)
    result = policy(source).run("prompt")
    assert result.status == "ANSWERED_HIGH_AGREEMENT"
    assert result.candidate_count == 2 and not result.escalated
    assert [call[0] for call in source.calls] == [2]


def test_low_agreement_states_uncertainty_and_does_not_waste_four_candidates():
    source = Source(0.19)
    result = policy(source).run("prompt")
    assert result.status == "UNCERTAIN_LOW_AGREEMENT"
    assert result.answer is None and result.candidate_count == 2
    assert [call[0] for call in source.calls] == [2]


@pytest.mark.parametrize("agreement", [0.2, 0.5, 0.8])
def test_middle_band_including_boundaries_enumerates_to_six(agreement):
    source = Source(agreement)
    result = policy(source).run("prompt")
    assert result.status == "ANSWERED_AFTER_ESCALATION"
    assert result.candidate_count == 6 and result.escalated
    assert [call[0] for call in source.calls] == [2, 4]
    assert len(source.calls[1][1]) == 2


def test_role_separated_arbiter_runs_critic_then_distinct_judge():
    roles = []

    def critic(prompt, candidate):
        roles.append(("critic", candidate.key))
        return f"attack {candidate.content}"

    def judge(prompt, candidates, critiques):
        roles.append(("judge", len(critiques)))
        return candidates[-1].key, "survived the attacks"

    source = Source(0.5)
    result = AdaptiveCandidatePolicy(
        source, arbiter=RoleSeparatedArbiter(critic, judge)
    ).run("prompt")
    assert len([role for role in roles if role[0] == "critic"]) == 6
    assert roles[-1] == ("judge", 6)
    assert result.answer.content == "answer-5"


def test_refinement_requires_and_uses_blind_final_verifier():
    class Refiner:
        def refine(self, prompt, candidate, decision):
            return Candidate(
                content=candidate.content + " fixed",
                score=candidate.score,
                conditioning_digest="conditioned-on-critique",
                generation_method="conditioned_refinement",
            )

    with pytest.raises(ValueError, match="blind final verifier"):
        AdaptiveCandidatePolicy(Source(0.5), arbiter=FirstArbiter(), refiner=Refiner())

    seen = []

    class Verifier:
        def verify(self, prompt, candidate):
            # The API receives no critiques/decision/refinement transcript.
            seen.append((prompt, candidate.content))
            return Verification(True, "independent check passed")

    result = AdaptiveCandidatePolicy(
        Source(0.5), arbiter=FirstArbiter(), refiner=Refiner(), verifier=Verifier()
    ).run("original")
    assert result.status == "ANSWERED_AFTER_ESCALATION"
    assert seen == [("original", "answer-0 fixed")]
    assert result.trace["blind_verifier_input"] == "original_prompt_plus_final_answer_only"


def test_sampled_or_conditioned_candidates_are_rejected_as_confidence_evidence():
    with pytest.raises(RuntimeError, match="enumerated"):
        policy(Source(0.5, sampled=True)).run("prompt")
    with pytest.raises(RuntimeError, match="context other than"):
        policy(Source(0.5, corrupt_conditioning=True)).run("prompt")


def test_real_logits_source_enumerates_distinct_beams_and_reports_sum_p_squared():
    class Tokenizer:
        def decode(self, ids):
            return "-".join(map(str, ids))

    class Model:
        tokenizer = Tokenizer()
        device = "cpu"
        max_context = 16

        def encode(self, text):
            return [0]

        def logits(self, input_ids):
            batch, length = input_ids.shape
            # A deterministic full-vocabulary distribution with at least six
            # distinct two-token paths.
            base = torch.tensor([0.0, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, -1.0])
            return base.view(1, 1, -1).expand(batch, length, -1).clone()

    source = EnumeratedBeamCandidateSource(
        Model(), BeamConfig(max_new_tokens=2, per_beam_topk=6)
    )
    first = source.enumerate("p", 2)
    more = source.enumerate(
        "p", 4, exclude_keys=frozenset(candidate.key for candidate in first.candidates)
    )
    assert len({candidate.key for candidate in (*first.candidates, *more.candidates)}) == 6
    probs = torch.softmax(torch.tensor([0.0, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, -1.0]), 0)
    assert first.agreement == pytest.approx(float((probs * probs).sum()))
    assert first.trace["sampled"] is False
