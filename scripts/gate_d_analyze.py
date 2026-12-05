"""Gate-D final analysis: paired bootstrap, probes, and the gate decision.

Reads the per-document held-out bits and bytes produced by `gate_d_eval_held.py`
and applies the preregistered statistics.  It does not re-run any model, so the
analysis can be repeated without touching `lm_held` again.

Decision policy is the frozen one and is applied literally.  D-PASS requires the
upper bound of the paired 95% interval on relative overall BpB versus `bpe` to
be no worse than +0.5%, the upper bound for code and for Thai separately to be
no worse than +1.0%, and at least one preregistered improvement of >=1.0% whose
interval excludes zero.  Anything else that is not a D-KILL is INCONCLUSIVE, and
INCONCLUSIVE is reported as INCONCLUSIVE — never rounded to a pass.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.paired_bootstrap import paired_bootstrap  # noqa: E402
from eval.thai_boost_control import interpret  # noqa: E402

DOMAINS = ("thai", "english", "code")
BASELINE = "bpe|16384"
PRIMARY = "pq26|16384"


def load_arm(results: Path, arm: str):
    tag = arm.replace("|", "_")
    p = results / f"held_perdoc_{tag}.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def compare(a_rows, b_rows, replicates: int, seed: int):
    """Paired comparison of arm A against baseline B over identical documents."""
    ids_a = [r["id"] for r in a_rows]
    ids_b = [r["id"] for r in b_rows]
    if ids_a != ids_b:
        raise SystemExit("arms scored different documents or a different order; "
                         "the paired bootstrap requires identical held documents")
    out = {}
    for dom in DOMAINS:
        ia = [i for i, r in enumerate(a_rows) if r["domain"] == dom]
        if not ia:
            continue
        out[dom] = paired_bootstrap([a_rows[i]["bits"] for i in ia],
                                    [b_rows[i]["bits"] for i in ia],
                                    [a_rows[i]["bytes"] for i in ia],
                                    replicates=replicates, seed=seed).as_dict()
    out["overall"] = paired_bootstrap([r["bits"] for r in a_rows],
                                      [r["bits"] for r in b_rows],
                                      [r["bytes"] for r in a_rows],
                                      replicates=replicates, seed=seed).as_dict()
    return out


def decide(cmp_primary: dict) -> tuple[str, list[str]]:
    """Frozen D-PASS / D-KILL policy, applied literally."""
    notes = []
    ov, th, cd = cmp_primary.get("overall"), cmp_primary.get("thai"), cmp_primary.get("code")
    if not (ov and th and cd):
        return "GATE_D_METHODOLOGY_FAILURE", ["missing overall/thai/code intervals"]
    c1 = ov["ci95_hi"] <= 0.5
    notes.append(f"(1) overall CI upper {ov['ci95_hi']:.3f}% <= +0.5%: {c1}")
    c2 = th["ci95_hi"] <= 1.0 and cd["ci95_hi"] <= 1.0
    notes.append(f"(2) thai upper {th['ci95_hi']:.3f}% and code upper "
                 f"{cd['ci95_hi']:.3f}% <= +1.0%: {c2}")
    improvements = [k for k, v in cmp_primary.items()
                    if v["point"] <= -1.0 and v["excludes_zero"]]
    c3 = bool(improvements)
    notes.append(f"(3) preregistered improvement >=1.0% excluding zero: {c3} "
                 f"{improvements}")
    if c1 and c2 and c3:
        return "PASS", notes
    kill = ov["ci95_lo"] > 0 and th["ci95_lo"] > 0 and cd["ci95_lo"] > 0
    notes.append(f"D-KILL check (bpe Pareto better on overall, thai and code): {kill}")
    if kill:
        return "KILL", notes
    return "INCONCLUSIVE", notes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--replicates", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260820)
    args = ap.parse_args()

    evals = {}
    for p in sorted(args.results.glob("held_eval_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        evals[d["arm"]] = d

    perdoc = {arm: load_arm(args.results, arm) for arm in evals}
    comparisons = {}
    if BASELINE in perdoc and perdoc[BASELINE]:
        for arm, rows in perdoc.items():
            if arm == BASELINE or not rows:
                continue
            try:
                comparisons[f"{arm} vs {BASELINE}"] = compare(
                    rows, perdoc[BASELINE], args.replicates, args.seed)
            except SystemExit as exc:
                comparisons[f"{arm} vs {BASELINE}"] = {"error": str(exc)}

    decision, notes = ("GATE_D_METHODOLOGY_FAILURE",
                       ["primary comparison unavailable"])
    key = f"{PRIMARY} vs {BASELINE}"
    if key in comparisons and "error" not in comparisons[key]:
        decision, notes = decide(comparisons[key])

    boost_reading = None
    bkey = f"{PRIMARY} vs bpe_thaiboost|16384"
    if key in comparisons and "thai" in comparisons.get(key, {}):
        pq_vs_bpe_thai = comparisons[key]["thai"]["point"]
        boosted = None
        if "bpe_thaiboost|16384" in perdoc and perdoc["bpe_thaiboost|16384"]:
            try:
                c = compare(perdoc[PRIMARY], perdoc["bpe_thaiboost|16384"],
                            args.replicates, args.seed)
                comparisons[bkey] = c
                boosted = c["thai"]["point"]
            except SystemExit:
                pass
        if boosted is not None:
            boost_reading = interpret(pq_vs_bpe_thai, boosted)

    report = {
        "artifact": "GATE_D_ANALYSIS_V1",
        "baseline": BASELINE, "primary": PRIMARY,
        "bootstrap": {"replicates": args.replicates, "seed": args.seed,
                      "unit": "document", "paired": True,
                      "bpb": "ratio of sums"},
        "held_eval": {a: {"overall_bpb": d["overall"]["bpb"],
                          "by_domain": {k: v["bpb"] for k, v in d["by_domain"].items()},
                          "documents": d["documents"],
                          "checkpoint_global_step": d["checkpoint_global_step"]}
                      for a, d in evals.items()},
        "comparisons": comparisons,
        "thai_boost_control_reading": boost_reading,
        "decision": decision,
        "decision_notes": notes,
        "caveats": [
            "pq253 builder rung is right-censored at 10 MB: the Python reference "
            "enumerator cannot build the 20 or 50 MB rungs on this hardware, so "
            "pq253 was not compared against its own unattained optimum.",
            "Model rung is R16, one rung below the R20 target, because PQ2.6's "
            "own compression advantage set T_min and lowered P_max. The "
            "preregistration warns a model this small may not separate arms from "
            "seed noise, and requires that outcome be reported as inconclusive.",
            "Compression (bytes per token) is reported separately and is NOT "
            "evidence of downstream LM quality.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({"decision": decision, "notes": notes,
                      "held_eval": report["held_eval"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
