"""The effective stage plan, tested mostly on the ways it must refuse to pass.

Replacing "34/34" with "everything we chose to run passes" fixes a gate that
could never say yes and creates one that says yes too easily. These tests are
the difference: an empty plan, a trimmed plan, and a deferral invented to cover
an inconvenient failure all have to be rejected, or the new rule is worse than
the old one.
"""

from __future__ import annotations

import json
from pathlib import Path

from data_pipeline.m17_stage_plan import (
    BLOCKER_BELOW_COVERAGE, BLOCKER_BELOW_FLOOR, BLOCKER_DEFERRED_BUT_PASSING,
    BLOCKER_FACET_UNKNOWN, BLOCKER_NO_COVERAGE, BLOCKER_NO_FLOOR,
    BLOCKER_REASON_MISMATCH, BLOCKER_UNACCEPTED, BLOCKER_UNKNOWN_REASON,
    DEFERRAL_REASONS, evaluate_stage_plan,
)

ROOT = Path(__file__).resolve().parents[1]

#: Coverage the older tests are not about. Declaring it keeps them testing the
#: clause they were written for instead of failing on an undeclared breadth.
ANY_COVERAGE = {"semantic_groups": 0, "distinct_reader_or_acquisition_families": 0}
#: Facets for the placeholder allocations those tests execute. Present because
#: an executed allocation the gate knows nothing about is itself a blocker.
ANY_FACETS = {"runs": {"semantic_group": "some_group", "family": "some_family"}}


def _row(allocation_id: str, *reasons: str) -> dict:
    return {"allocation_id": allocation_id, "eligible": not reasons, "reasons": list(reasons)}


def _blockers(plan: dict) -> set[str]:
    return {row["blocker"] for row in plan["blockers"]}


def test_a_complete_plan_passes() -> None:
    plan = evaluate_stage_plan(
        [_row("runs"), _row("gated", "BLOCKED_GATED_PENDING_MANUAL_TERMS_REVIEW")],
        accepted_deferrals={"gated": {"reason": "DEFERRED_GATED_TERMS",
                                      "covers_gate_reasons":
                                          ["BLOCKED_GATED_PENDING_MANUAL_TERMS_REVIEW"]}},
        minimum_executed_allocations=1,
        minimum_stage_coverage=ANY_COVERAGE, allocation_facets=ANY_FACETS)
    assert plan["plan_complete"]
    assert plan["executed"] == ["runs"]
    assert plan["deferred"]["gated"]["reason"] == "DEFERRED_GATED_TERMS"


def test_an_empty_plan_does_not_pass_trivially() -> None:
    """The failure mode the floor exists for.

    Defer everything and every other condition is satisfied vacuously: nothing
    executed, so nothing executed can fail.
    """

    plan = evaluate_stage_plan(
        [_row("gated", "BLOCKED_GATED_PENDING_MANUAL_TERMS_REVIEW")],
        accepted_deferrals={"gated": {"reason": "DEFERRED_GATED_TERMS",
                                      "covers_gate_reasons":
                                          ["BLOCKED_GATED_PENDING_MANUAL_TERMS_REVIEW"]}},
        minimum_executed_allocations=1,
        minimum_stage_coverage=ANY_COVERAGE)
    assert not plan["plan_complete"]
    assert BLOCKER_BELOW_FLOOR in _blockers(plan)


def test_an_undeclared_floor_is_a_blocker_rather_than_zero() -> None:
    """A floor picked after seeing the pass list is not a floor."""

    plan = evaluate_stage_plan([_row("runs")], accepted_deferrals={},
                               minimum_executed_allocations=None)
    assert not plan["plan_complete"]
    assert BLOCKER_NO_FLOOR in _blockers(plan)


def test_a_failing_allocation_without_an_accepted_deferral_blocks() -> None:
    """Silence is not a deferral: an unexplained failure must stop the stage."""

    plan = evaluate_stage_plan([_row("broken", "READ_CONTRACT_NOT_FROZEN")],
                               accepted_deferrals={}, minimum_executed_allocations=0,
        minimum_stage_coverage=ANY_COVERAGE)
    assert BLOCKER_UNACCEPTED in _blockers(plan)
    assert plan["deferred"] == {}


def test_a_deferral_must_name_a_reason_the_gate_actually_computed() -> None:
    """The teeth. Otherwise the deferral list absorbs any inconvenient failure.

    Here an allocation whose reader is missing is deferred as though it were
    gated. Both are legitimate reasons in general; only one is true of this
    allocation, and the gate is the one that knows which.
    """

    plan = evaluate_stage_plan(
        [_row("no_reader", "PAYLOAD_READER_NOT_IMPLEMENTED")],
        accepted_deferrals={"no_reader": {
            "reason": "DEFERRED_GATED_TERMS",
            "covers_gate_reasons": ["BLOCKED_GATED_PENDING_MANUAL_TERMS_REVIEW"]}},
        minimum_executed_allocations=0,
        minimum_stage_coverage=ANY_COVERAGE)
    assert BLOCKER_REASON_MISMATCH in _blockers(plan)


def test_a_deferral_may_carry_the_downstream_consequences_of_its_reason() -> None:
    """A source with no payload also has no frozen contract and no reader.

    Requiring the deferral to enumerate every consequence would make honest
    deferrals impossible; requiring at least one named reason to be real is what
    keeps it grounded.
    """

    plan = evaluate_stage_plan(
        [_row("recipe_not_corpus", "BLOCKED_PENDING_REPIN", "PAYLOAD_READER_NOT_IMPLEMENTED",
              "READ_CONTRACT_NOT_FROZEN", "UNBOUNDED_FOR_STAGE")],
        accepted_deferrals={"recipe_not_corpus": {
            "reason": "DEFERRED_CORPUS_POLICY",
            "covers_gate_reasons": ["BLOCKED_PENDING_REPIN"]}},
        minimum_executed_allocations=0,
        minimum_stage_coverage=ANY_COVERAGE)
    assert plan["plan_complete"]
    assert plan["deferred"]["recipe_not_corpus"]["supported_by"] == ["BLOCKED_PENDING_REPIN"]


def test_a_deferral_reason_outside_the_vocabulary_is_not_a_deferral() -> None:
    plan = evaluate_stage_plan(
        [_row("broken", "READ_CONTRACT_NOT_FROZEN")],
        accepted_deferrals={"broken": {"reason": "it was being difficult",
                                       "covers_gate_reasons": ["READ_CONTRACT_NOT_FROZEN"]}},
        minimum_executed_allocations=0,
        minimum_stage_coverage=ANY_COVERAGE)
    assert BLOCKER_UNKNOWN_REASON in _blockers(plan)


def test_a_passing_allocation_cannot_be_dropped_under_a_failure_reason() -> None:
    """Trimming the plan changes what the stage measured, so it must be stated.

    Leaving out something that would have run is allowed — under the reason that
    says exactly that, and not under a failure the allocation does not have.
    """

    passing = [_row("runs")]
    disguised = evaluate_stage_plan(
        passing, accepted_deferrals={"runs": {"reason": "DEFERRED_GATED_TERMS",
                                              "covers_gate_reasons": ["anything"]}},
        minimum_executed_allocations=0,
        minimum_stage_coverage=ANY_COVERAGE)
    assert BLOCKER_DEFERRED_BUT_PASSING in _blockers(disguised)

    stated = evaluate_stage_plan(
        passing, accepted_deferrals={"runs": {"reason": "DEFERRED_STAGE_SCOPE"}},
        minimum_executed_allocations=0,
        minimum_stage_coverage=ANY_COVERAGE)
    assert stated["plan_complete"]
    assert stated["executed"] == []


def test_a_deferral_for_an_allocation_outside_the_recipe_blocks() -> None:
    """Catches a stale plan referring to an allocation that no longer exists."""

    plan = evaluate_stage_plan([_row("runs")],
                               accepted_deferrals={"ghost": {"reason": "DEFERRED_STAGE_SCOPE"}},
                               minimum_executed_allocations=1,
        minimum_stage_coverage=ANY_COVERAGE)
    assert BLOCKER_REASON_MISMATCH in _blockers(plan)


FACETS = {
    "thai_a": {"semantic_group": "thai", "family": "jsonl_zst"},
    "thai_b": {"semantic_group": "thai", "family": "jsonl_zst"},
    "thai_c": {"semantic_group": "thai", "family": "jsonl_zst"},
    "knowledge_a": {"semantic_group": "knowledge", "family": "json_gz"},
}


def test_a_count_of_allocations_is_not_by_itself_integration_evidence() -> None:
    """Three allocations, one category, one reader: one path proved three times.

    This is the exploit a scalar floor cannot see. The executed set is the
    declared size and every other clause is satisfied; what it does not do is
    exercise more than a single route through the system.
    """

    plan = evaluate_stage_plan(
        [_row("thai_a"), _row("thai_b"), _row("thai_c")], accepted_deferrals={},
        minimum_executed_allocations=3,
        minimum_stage_coverage={"semantic_groups": 2,
                                "distinct_reader_or_acquisition_families": 2},
        allocation_facets=FACETS)
    assert not plan["plan_complete"]
    below = [row for row in plan["blockers"] if row["blocker"] == BLOCKER_BELOW_COVERAGE]
    assert {row["dimension"] for row in below} == {
        "semantic_groups", "distinct_reader_or_acquisition_families"}
    assert plan["coverage"]["observed"]["semantic_groups"] == ["thai"]


def test_breadth_is_counted_over_the_executed_set_only() -> None:
    """A deferred allocation's category is not breadth the stage demonstrated."""

    plan = evaluate_stage_plan(
        [_row("thai_a"), _row("knowledge_a", "READ_CONTRACT_NOT_FROZEN")],
        accepted_deferrals={"knowledge_a": {"reason": "DEFERRED_PENDING_EVIDENCE",
                                            "covers_gate_reasons": ["READ_CONTRACT_NOT_FROZEN"]}},
        minimum_executed_allocations=1,
        minimum_stage_coverage={"semantic_groups": 2,
                                "distinct_reader_or_acquisition_families": 1},
        allocation_facets=FACETS)
    assert BLOCKER_BELOW_COVERAGE in _blockers(plan)
    assert plan["coverage"]["observed"]["semantic_groups"] == ["thai"]


def test_undeclared_coverage_is_a_blocker_rather_than_no_requirement() -> None:
    """Same reasoning as the floor: declared after the fact it describes, not constrains."""

    plan = evaluate_stage_plan([_row("thai_a")], accepted_deferrals={},
                               minimum_executed_allocations=1, allocation_facets=FACETS)
    assert BLOCKER_NO_COVERAGE in _blockers(plan)


def test_an_executed_allocation_with_no_facets_cannot_count_toward_breadth() -> None:
    """Otherwise ignorance about a source becomes breadth it supplies."""

    plan = evaluate_stage_plan(
        [_row("thai_a"), _row("mystery")], accepted_deferrals={},
        minimum_executed_allocations=2,
        minimum_stage_coverage={"semantic_groups": 1,
                                "distinct_reader_or_acquisition_families": 1},
        allocation_facets=FACETS)
    blocker = next(row for row in plan["blockers"] if row["blocker"] == BLOCKER_FACET_UNKNOWN)
    assert blocker["allocations"] == ["mystery"]


def test_the_declared_floor_is_reachable_under_the_current_eligibility_rule() -> None:
    """A floor nobody can reach is the 34/34 failure at a smaller scale.

    Stage eligibility requires byte-prefix decodability, which admits only some
    reader families. If the declared floor and breadth exceed what those
    families can supply once the accepted deferrals are removed, the new gate is
    unreachable for the same reason the old one was, and that has to fail here
    rather than be discovered after the contracts are written.
    """

    import yaml
    from data_pipeline.m17_read_contract import (
        PREFIX_DECODABLE_FAMILIES, STRUCTURALLY_ADDRESSABLE_FAMILIES,
    )

    plan = json.loads((ROOT / "configs/m17_stage_100mb_plan.json").read_text(encoding="utf-8"))
    contracts = yaml.safe_load(
        (ROOT / "configs/m17_source_read_contracts.yaml").read_text(encoding="utf-8"))["contracts"]
    recipe = yaml.safe_load(
        (ROOT / "configs/m17_pilot_16gb.yaml").read_text(encoding="utf-8"))["sources"]
    category = {source["id"]: source["category"] for source in recipe}

    reachable = {
        allocation_id: contract["reader_family"]
        for allocation_id, contract in contracts.items()
        if contract.get("reader_family") in (PREFIX_DECODABLE_FAMILIES
                                            | STRUCTURALLY_ADDRESSABLE_FAMILIES)
        and allocation_id not in plan["accepted_deferrals"]
    }
    assert len(reachable) >= plan["minimum_executed_allocations"], (
        f"only {len(reachable)} allocations can ever be executed under the current rule: "
        f"{sorted(reachable)}")
    coverage = plan["minimum_stage_coverage"]
    assert len({category[a] for a in reachable}) >= coverage["semantic_groups"]
    assert len(set(reachable.values())) >= coverage["distinct_reader_or_acquisition_families"]


def test_the_committed_plan_defers_only_what_it_can_justify() -> None:
    """The real config, checked against the vocabulary and its own evidence."""

    config = json.loads((ROOT / "configs/m17_stage_100mb_plan.json").read_text(encoding="utf-8"))
    assert config["minimum_executed_allocations"] == 8
    assert config["minimum_stage_coverage"] == {"semantic_groups": 4,
                                                "distinct_reader_or_acquisition_families": 3}
    for allocation_id, row in config["accepted_deferrals"].items():
        assert row["reason"] in DEFERRAL_REASONS, allocation_id
        assert row["covers_gate_reasons"], allocation_id
        assert (ROOT / row["evidence"]).is_file(), allocation_id
    # runbugrun is the case where the two statements have to coexist without
    # either erasing the other: the reader is committed work, and the allocation
    # is out of THIS stage. It may appear in the deferral list only while the
    # decision to build it still stands, and the deferral must say so.
    assert config["decisions_taken"]["repair_runbugrun"]["decision"] == "IMPLEMENT_READER"
    deferral = config["accepted_deferrals"]["repair_runbugrun"]
    assert deferral["reason"] == "DEFERRED_READER_UNAVAILABLE"
    assert "IMPLEMENT_READER" in deferral["detail"], (
        "deferring it must not read as abandoning it")


def test_the_gate_is_admissible_and_says_why_on_the_committed_configuration() -> None:
    """The tripwire that was meant to fire at completion, and has.

    This asserted the gate was NOT admissible, which was the honest state while
    one allocation executed against a floor of eight. It is inverted rather than
    deleted, because what needs guarding now is the opposite failure: that the
    YES rests on the floor and the breadth actually being cleared, and on every
    omission carrying a reason, rather than on a plan that quietly shrank.
    """

    report = json.loads(
        (ROOT / "results/m17_acquisition_layer_gate.json").read_text(encoding="utf-8"))
    plan = report["effective_stage_plan"]
    assert report["one_hundred_mb_stage_admissible"]
    assert plan["blockers"] == []
    assert plan["executed_count"] >= plan["minimum_executed_allocations"] == 8
    assert plan["executed_count"] + plan["deferred_count"] == report["allocation_count"] == 34, (
        "every allocation is either executed or deferred with a reason; none is unaccounted for")
    coverage = plan["coverage"]
    for dimension, required in plan["minimum_stage_coverage"].items():
        assert len(coverage["observed"][dimension]) >= required, dimension
    assert set(coverage["observed"]["semantic_groups"]) >= {"thai", "english", "knowledge"}
