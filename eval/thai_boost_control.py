"""Thai-boosted BPE control — vocabulary allocation, held fixed by design.

The preregistration names a specific way the Gate-D headline could be wrong:

    "PQ's Thai win is largely the 87 fixed scalar rows plus atom-bounded tokens.
     A Thai BpB win that disappears when BPE is given a Thai-adapted vocabulary
     is a vocabulary-allocation result, not a tokenizer-architecture result."

So the control arm is a plain BPE tokenizer whose vocabulary budget is
deliberately shifted toward Thai.  If PQ still wins against THAT, the win is
architectural.  If it does not, the honest reading is that PQ found a better
allocation, not a better mechanism — and the preregistration requires that be
reported as such.

What this module fixes, before any Gate-D outcome exists:

  * how much of the budget the Thai boost moves, and from where
  * that the boost is applied to the BUILDER corpus composition, never to the
    LM training mixture, which stays byte-identical across all arms
  * that the boosted arm is otherwise the same BPE builder with the same
    parameters, so the only varying factor is allocation

The last point is the one that makes it a control at all.  A "Thai-boosted BPE"
that also changed merge rules or vocabulary size would confound the very thing
it exists to isolate.

`ALLOCATIONS` is preregistered here rather than chosen after seeing Thai BpB.
"""
from __future__ import annotations

from dataclasses import dataclass

# Baseline allocation mirrors the 1:1:1 domain balance of the corpus itself:
# each domain contributes an equal share of builder bytes, so vocabulary falls
# where the data falls.
BASELINE_SHARES = {"thai": 1 / 3, "english": 1 / 3, "code": 1 / 3}

# The boost moves budget to Thai from English and code in equal proportion.
# Taking it from English alone would confound the Thai comparison with an
# English regression; taking it proportionally keeps English and code on the
# same footing relative to each other.
ALLOCATIONS = {
    "bpe_baseline": BASELINE_SHARES,
    "bpe_thai_boost": {"thai": 0.60, "english": 0.20, "code": 0.20},
}


@dataclass(frozen=True)
class BoostPlan:
    arm: str
    shares: dict[str, float]
    builder_bytes: int
    per_domain_bytes: dict[str, int]

    def as_dict(self) -> dict:
        return {"arm": self.arm, "shares": self.shares,
                "builder_bytes": self.builder_bytes,
                "per_domain_bytes": self.per_domain_bytes}


def plan_allocation(arm: str, builder_bytes: int,
                    available: dict[str, int]) -> BoostPlan:
    """Turn a preregistered share table into concrete per-domain byte budgets.

    Raises if a domain cannot supply its share.  Silently shrinking a domain
    would turn the control into a different, unrecorded allocation — the exact
    failure this arm exists to detect.
    """
    if arm not in ALLOCATIONS:
        raise KeyError(f"{arm} is not a preregistered allocation; "
                       f"known: {sorted(ALLOCATIONS)}")
    shares = ALLOCATIONS[arm]
    if abs(sum(shares.values()) - 1.0) > 1e-9:
        raise ValueError(f"shares for {arm} do not sum to 1")

    want = {d: int(round(builder_bytes * s)) for d, s in shares.items()}
    short = {d: (want[d], available.get(d, 0))
             for d in want if available.get(d, 0) < want[d]}
    if short:
        raise ValueError(
            "builder reservoir cannot supply the preregistered allocation: "
            + ", ".join(f"{d} wants {w} has {h}" for d, (w, h) in short.items())
            + ". Reduce builder_bytes rather than re-cutting the shares.")
    return BoostPlan(arm, dict(shares), builder_bytes, want)


def verify_control_validity(baseline: BoostPlan, boosted: BoostPlan) -> dict:
    """Check the control isolates allocation and nothing else."""
    checks = {
        "same_total_builder_bytes":
            baseline.builder_bytes == boosted.builder_bytes,
        "thai_share_increased":
            boosted.shares["thai"] > baseline.shares["thai"],
        "non_thai_reduced_proportionally": abs(
            (baseline.shares["english"] / baseline.shares["code"])
            - (boosted.shares["english"] / boosted.shares["code"])) < 1e-9,
        "shares_sum_to_one": all(
            abs(sum(p.shares.values()) - 1.0) < 1e-9 for p in (baseline, boosted)),
    }
    checks["valid_control"] = all(checks.values())
    return checks


def interpret(pq_vs_bpe_thai: float, pq_vs_boosted_thai: float,
              threshold_pct: float = 1.0) -> str:
    """Preregistered reading of the two Thai intervals' point estimates.

    Both arguments are relative Thai BpB of PQ versus that control, in percent,
    negative meaning PQ is better.
    """
    beats_plain = pq_vs_bpe_thai <= -threshold_pct
    beats_boosted = pq_vs_boosted_thai <= -threshold_pct
    if beats_plain and beats_boosted:
        return "ARCHITECTURAL: PQ's Thai advantage survives a Thai-adapted BPE vocabulary"
    if beats_plain and not beats_boosted:
        return ("ALLOCATION: the Thai advantage disappears once BPE is given the "
                "same vocabulary budget for Thai. Report as a vocabulary-allocation "
                "result, NOT a tokenizer-architecture result")
    if not beats_plain and beats_boosted:
        return "ANOMALOUS: PQ loses to plain BPE but beats the boosted control; investigate before claiming anything"
    return "NO THAI ADVANTAGE at the preregistered threshold"
