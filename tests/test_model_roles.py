from __future__ import annotations

from dataclasses import dataclass, field

from serving.adaptive_candidates import ArbitrationDecision, Candidate, prompt_digest
from serving.model_roles import (
    GroundedModelRefiner,
    ModelRoleArbiter,
    PromptedBlindVerifier,
)


@dataclass
class Completer:
    responses: list[str]
    prompts: list[str] = field(default_factory=list)

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.responses.pop(0)


def candidates() -> list[Candidate]:
    return [
        Candidate(
            content=f"answer {index}",
            score=-float(index),
            conditioning_digest=prompt_digest("task"),
        )
        for index in range(1, 7)
    ]


def test_model_role_arbiter_uses_six_isolated_critics_then_comparative_judge():
    critic = Completer([f"failure {index}" for index in range(1, 7)])
    judge = Completer(["SELECT: C3\nC3 survives the concrete failures."])
    items = candidates()
    decision = ModelRoleArbiter(critic, judge).arbitrate("task", items)

    assert decision.candidate_key == items[2].key
    assert len(critic.prompts) == 6 and len(judge.prompts) == 1
    assert all("ROLE: ADVERSARIAL CRITIC" in prompt for prompt in critic.prompts)
    assert all(sum(f"C{i} ANSWER:" in prompt for i in range(1, 7)) == 1 for prompt in critic.prompts)
    assert "ROLE: COMPARATIVE JUDGE" in judge.prompts[0]
    assert all(f"C{i} ANSWER:" in judge.prompts[0] for i in range(1, 7))


def test_grounded_refiner_requires_evidence_and_blind_verifier_sees_no_transcript():
    class Evidence:
        def evidence(self, prompt, candidate):
            return "ACTUAL_TEST_OUTPUT: expected 4, got 5"

    item = candidates()[0]
    decision = ArbitrationDecision(
        item.key,
        "judge reason",
        critiques={item.key: "SECRET_CRITIQUE: off by one"},
    )
    correction = Completer(["the corrected answer is 4"])
    final = GroundedModelRefiner(correction, Evidence()).refine("task", item, decision)
    assert final.generation_method == "conditioned_refinement"
    assert "ACTUAL_TEST_OUTPUT" in correction.prompts[0]
    assert "evidence_sha256" in final.metadata

    blind = Completer(["VERDICT: ACCEPT\nMatches the original task."])
    verification = PromptedBlindVerifier(blind).verify("task", final)
    assert verification.accepted
    assert "ROLE: BLIND FINAL VERIFIER" in blind.prompts[0]
    assert "SECRET_CRITIQUE" not in blind.prompts[0]
    assert "ACTUAL_TEST_OUTPUT" not in blind.prompts[0]
    assert "the corrected answer is 4" in blind.prompts[0]


def test_grounded_refiner_rejects_empty_evidence_and_verifier_fails_closed():
    class NoEvidence:
        def evidence(self, prompt, candidate):
            return ""

    item = candidates()[0]
    decision = ArbitrationDecision(item.key, "reason")
    try:
        GroundedModelRefiner(Completer(["unused"]), NoEvidence()).refine("task", item, decision)
    except RuntimeError as exc:
        assert "grounded evidence" in str(exc)
    else:
        raise AssertionError("empty evidence must reject refinement")

    result = PromptedBlindVerifier(Completer(["looks okay"])).verify("task", item)
    assert not result.accepted
    assert result.evidence["parser_valid"] is False
