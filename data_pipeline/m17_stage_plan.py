"""The effective stage plan: what a staged run actually executes, and why not the rest.

A 100 MB integration stage was never meant to carry every allocation in the
recipe.  Some cannot be carried by definition — a gated source whose terms are
unreviewed, a source that turned out to be a recipe rather than a corpus — so a
gate that demands 34/34 before it will authorize anything is a gate that can
never say yes, and chasing it means chasing a green counter that some sources
cannot reach by construction.

The obvious replacement is "admissible if everything we chose to run passes",
and that is wrong in the other direction: a plan that runs nothing passes it
trivially, and so does a plan that quietly drops every allocation that turned
out to be inconvenient.  Both are how a stage ends up reporting success for a
corpus it never measured.

So admissibility here is a statement about *both* halves of the recipe:

    every executed allocation passes every gate
  ∧ every omitted allocation has a deferral a human accepted in advance,
    naming a reason the gate independently computed
  ∧ the executed set clears a floor that was declared before the run
  ∧ the executed set spans the breadth that was declared before the run

The third clause is what stops the deferral list becoming a dumping ground.
An accepted deferral must name gate reasons that are actually present: an
allocation cannot be deferred as "gated" when what really failed was its reader.
An allocation failing for a reason nobody accepted blocks the stage rather than
silently leaving it.

The fourth clause exists because a count alone is not integration evidence.
Eight allocations that are all the same category read through the same reader
exercise one path eight times; they demonstrate that the path works, not that
the system does.  So the floor is a shape, not a number: how many allocations,
across how many semantic groups of the recipe, through how many distinct
families.  Breadth requirements must be declared with the floor and for the
same reason — chosen after seeing which allocations happen to pass, they
describe the result rather than constrain it.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

STAGE_PLAN_VERSION = "m17-effective-stage-plan-v1"

#: Why an allocation may be left out of a staged run. Closed vocabulary: a
#: deferral that does not fit one of these is not a deferral, it is a failure
#: that has not been looked at yet.
DEFERRAL_REASONS = frozenset({
    "DEFERRED_GATED_TERMS",           # publisher gates access; terms unreviewed
    "DEFERRED_CORPUS_POLICY",         # what the source is, is a corpus decision
    "DEFERRED_READER_UNAVAILABLE",    # no reader, and writing one is out of scope here
    "DEFERRED_PENDING_EVIDENCE",      # schema evidence not yet gathered
    "DEFERRED_STAGE_SCOPE",           # deliberately not part of this stage
})

BLOCKER_UNACCEPTED = "ALLOCATION_FAILS_WITHOUT_ACCEPTED_DEFERRAL"
BLOCKER_REASON_MISMATCH = "DEFERRAL_REASON_NOT_SUPPORTED_BY_GATE"
BLOCKER_UNKNOWN_REASON = "DEFERRAL_REASON_OUTSIDE_VOCABULARY"
BLOCKER_DEFERRED_BUT_PASSING = "DEFERRAL_DECLARED_FOR_A_PASSING_ALLOCATION"
BLOCKER_NO_FLOOR = "STAGE_PLAN_FLOOR_NOT_DECLARED"
BLOCKER_BELOW_FLOOR = "EXECUTED_SET_BELOW_DECLARED_FLOOR"
BLOCKER_NO_COVERAGE = "STAGE_PLAN_COVERAGE_NOT_DECLARED"
BLOCKER_BELOW_COVERAGE = "EXECUTED_SET_BELOW_DECLARED_COVERAGE"
BLOCKER_FACET_UNKNOWN = "EXECUTED_ALLOCATION_HAS_NO_COVERAGE_FACETS"

#: Breadth dimensions, each mapping to the facet counted over the executed set.
#: ``family`` is the reader family where one exists and the acquisition adapter
#: where one cannot (a composite has no reader of its own, a generated source is
#: never read off a wire), so every executed allocation contributes exactly one
#: family and none contributes two.
COVERAGE_DIMENSIONS = {
    "semantic_groups": "semantic_group",
    "distinct_reader_or_acquisition_families": "family",
}


def evaluate_stage_plan(
    eligibility: Iterable[Mapping[str, Any]],
    *,
    accepted_deferrals: Mapping[str, Mapping[str, Any]],
    minimum_executed_allocations: int | None,
    minimum_stage_coverage: Mapping[str, int] | None = None,
    allocation_facets: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Split the recipe into what runs and what is deliberately left out.

    ``minimum_executed_allocations`` has no default.  A floor chosen after
    seeing which allocations happen to pass is not a floor, so an undeclared one
    is a blocker rather than zero.  ``minimum_stage_coverage`` is required for
    the same reason and states the breadth the count cannot: an executed set of
    the declared size drawn entirely from one semantic group and one reader
    family is one path proved N times, not an integration stage.
    """

    executed: list[str] = []
    deferred: dict[str, dict[str, Any]] = {}
    blockers: list[dict[str, Any]] = []

    seen: set[str] = set()
    for row in eligibility:
        allocation_id = str(row["allocation_id"])
        seen.add(allocation_id)
        reasons = sorted(row.get("reasons") or ())
        accepted = accepted_deferrals.get(allocation_id)

        if row.get("eligible"):
            if not accepted:
                executed.append(allocation_id)
            elif str(accepted.get("reason")) == "DEFERRED_STAGE_SCOPE":
                # Leaving out something that would have run is allowed, but only
                # under the reason that says so. Anything else would let a
                # passing allocation be dropped under a failure it did not have.
                deferred[allocation_id] = {"reason": "DEFERRED_STAGE_SCOPE",
                                           "gate_reasons": reasons, "accepted": True}
            else:
                blockers.append({"allocation_id": allocation_id,
                                 "blocker": BLOCKER_DEFERRED_BUT_PASSING,
                                 "reason": accepted.get("reason"),
                                 "detail": "the allocation passes every gate; leaving it out "
                                           "needs DEFERRED_STAGE_SCOPE, not a failure reason"})
            continue

        if not accepted:
            blockers.append({"allocation_id": allocation_id,
                             "blocker": BLOCKER_UNACCEPTED, "gate_reasons": reasons,
                             "detail": "fails the gate and no deferral was accepted for it"})
            continue

        reason = str(accepted.get("reason") or "")
        if reason not in DEFERRAL_REASONS:
            blockers.append({"allocation_id": allocation_id,
                             "blocker": BLOCKER_UNKNOWN_REASON, "reason": reason})
            continue

        # The teeth: the accepted reason must be grounded in what the gate
        # actually found. Downstream consequences are allowed to accompany it —
        # a source with no payload also has no frozen contract — but at least
        # one named gate reason must genuinely be present.
        covers = [str(value) for value in (accepted.get("covers_gate_reasons") or ())]
        supported = [value for value in covers if value in reasons]
        if not covers or not supported:
            blockers.append({"allocation_id": allocation_id,
                             "blocker": BLOCKER_REASON_MISMATCH, "reason": reason,
                             "claimed": sorted(covers), "gate_reasons": reasons,
                             "detail": "the deferral names no reason the gate computed for "
                                       "this allocation"})
            continue

        deferred[allocation_id] = {"reason": reason, "gate_reasons": reasons,
                                   "supported_by": sorted(supported), "accepted": True}

    for allocation_id in sorted(set(accepted_deferrals) - seen):
        blockers.append({"allocation_id": allocation_id, "blocker": BLOCKER_REASON_MISMATCH,
                         "detail": "a deferral is declared for an allocation that is not in "
                                   "the recipe"})

    if minimum_executed_allocations is None:
        blockers.append({"blocker": BLOCKER_NO_FLOOR,
                         "detail": "the smallest executed set this stage is willing to call a "
                                   "stage was never declared; without it an empty plan would "
                                   "satisfy every other condition"})
    elif len(executed) < int(minimum_executed_allocations):
        blockers.append({"blocker": BLOCKER_BELOW_FLOOR,
                         "detail": f"{len(executed)} executed against a declared floor of "
                                   f"{minimum_executed_allocations}"})

    coverage, coverage_blockers = _evaluate_coverage(
        executed, minimum_stage_coverage, allocation_facets or {})
    blockers.extend(coverage_blockers)

    return {
        "stage_plan_version": STAGE_PLAN_VERSION,
        "executed": sorted(executed),
        "executed_count": len(executed),
        "deferred": dict(sorted(deferred.items())),
        "deferred_count": len(deferred),
        "minimum_executed_allocations": minimum_executed_allocations,
        "minimum_stage_coverage": dict(minimum_stage_coverage or {}),
        "coverage": coverage,
        "blockers": blockers,
        "plan_complete": not blockers,
    }


def _evaluate_coverage(
    executed: list[str],
    required: Mapping[str, int] | None,
    facets: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Count the breadth of the executed set along each declared dimension.

    An executed allocation whose facets are unknown is a blocker rather than a
    group of its own: counting it would let a source with no recorded category
    inflate breadth precisely because nothing is known about it.
    """

    blockers: list[dict[str, Any]] = []
    observed: dict[str, list[str]] = {}
    for dimension, facet in COVERAGE_DIMENSIONS.items():
        values = set()
        for allocation_id in executed:
            value = (facets.get(allocation_id) or {}).get(facet)
            if value:
                values.add(str(value))
        observed[dimension] = sorted(values)

    if required is None:
        blockers.append({"blocker": BLOCKER_NO_COVERAGE,
                         "detail": "the breadth this stage must span was never declared; a floor "
                                   "on count alone is satisfied by one path repeated"})
        return {"observed": observed, "required": {}}, blockers

    missing_facets = sorted(
        allocation_id for allocation_id in executed
        if not any((facets.get(allocation_id) or {}).get(facet)
                   for facet in COVERAGE_DIMENSIONS.values()))
    if missing_facets:
        blockers.append({"blocker": BLOCKER_FACET_UNKNOWN, "allocations": missing_facets,
                         "detail": "these allocations execute but carry no semantic group or "
                                   "family, so the breadth of the stage cannot be counted"})

    for dimension, minimum in sorted(required.items()):
        if dimension not in COVERAGE_DIMENSIONS:
            blockers.append({"blocker": BLOCKER_NO_COVERAGE, "dimension": dimension,
                             "detail": "declared coverage dimension is not one the gate counts"})
            continue
        if len(observed[dimension]) < int(minimum):
            blockers.append({"blocker": BLOCKER_BELOW_COVERAGE, "dimension": dimension,
                             "observed": observed[dimension], "required": int(minimum),
                             "detail": f"the executed set spans {len(observed[dimension])} "
                                       f"{dimension} against a declared minimum of {minimum}"})

    return {"observed": observed, "required": dict(required)}, blockers


__all__ = [
    "BLOCKER_BELOW_COVERAGE", "BLOCKER_BELOW_FLOOR", "BLOCKER_DEFERRED_BUT_PASSING",
    "BLOCKER_FACET_UNKNOWN", "BLOCKER_NO_COVERAGE", "BLOCKER_NO_FLOOR",
    "BLOCKER_REASON_MISMATCH", "BLOCKER_UNACCEPTED", "BLOCKER_UNKNOWN_REASON",
    "COVERAGE_DIMENSIONS", "DEFERRAL_REASONS", "STAGE_PLAN_VERSION", "evaluate_stage_plan",
]
