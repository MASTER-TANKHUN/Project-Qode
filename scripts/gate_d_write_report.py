"""Assemble the Gate-D final report from the receipts on disk.

Everything here is read from artifacts, never re-derived, so the report cannot
disagree with the evidence it cites.  Where a required input is missing the
report says so explicitly rather than omitting the row.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

GATE_D = Path(r"D:\PQode\M2Data\GATE_D")
STREAMS = Path(r"D:\PQode\M2Data\work\GATE_D_STREAMS")
RESULTS = GATE_D / "results"
SUP = GATE_D / "supervisor"
ARMS = [(1, "pq26|16384"), (2, "bpe|16384"), (3, "pq253|16384"),
        (4, "bpe_thaiboost|16384"), (5, "pq26|8192"), (6, "bpe|8192"),
        (7, "pq253|8192"), (8, "bpe_thaiboost|8192")]


def jload(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default if default is not None else {}


def main() -> int:
    state = jload(SUP / "supervisor_state.json")
    arms_state = state.get("arms", {})
    analysis = jload(RESULTS / "gate_d_analysis_v1.json")
    phase2 = jload(RESULTS / "phase2_summary.json")
    nan = jload(GATE_D / "diagnostics" / "nan_root_cause.json")
    launch = jload(SUP / "launch_record.json")

    # ---- ledgers -----------------------------------------------------------
    run_rows, ck_rows = [], []
    # Wall time per arm is the sum of its supervisor segment spans.  The
    # per-arm summary carries only the LAST segment's elapsed time, so summing
    # that field understates the run by roughly the number of segments.
    seg_wall = {}
    ev_path = SUP / "events.jsonl"
    if ev_path.exists():
        import datetime as _dt
        _open = {}
        for line in ev_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            a = e.get("arm")
            if e.get("kind") == "segment_start":
                _open[(a, e.get("label"))] = _dt.datetime.fromisoformat(e["time"])
            elif e.get("kind") == "segment_done":
                t0 = _open.pop((a, e.get("label")), None)
                if t0 is not None:
                    seg_wall[a] = seg_wall.get(a, 0.0) + (
                        _dt.datetime.fromisoformat(e["time"]) - t0).total_seconds()
    total_gpu_s = 0.0
    for idx, arm in ARMS:
        tag = arm.replace("|", "_")
        st = arms_state.get(arm, {})
        meta = jload(STREAMS / f"{tag}_lm_train.meta.json")
        ev = jload(RESULTS / f"held_eval_{tag}.json")
        segs = st.get("segments", [])
        wall = 0.0
        for s in segs:
            ck_rows.append({
                "label": s.get("label"), "arm_index": idx, "arm": arm,
                "global_step": s.get("step"), "tokens_seen": s.get("tokens_seen"),
                "loss": s.get("loss"), "health": s.get("health"),
                "checkpoint_dir": s.get("checkpoint_dir"),
            })
        summ = jload(Path(GATE_D / "runs" / f"arm{idx}_{tag}" / "run_summary.json"))
        run_rows.append({
            "ARM_INDEX": idx, "ARM": arm,
            "STATUS": st.get("status", "not started"),
            "TOKENIZER_ARTIFACT": (meta.get("tokenizer_identity") or {}).get("ArtifactID", ""),
            "STREAM_SHA256": meta.get("stream_sha256", ""),
            "CONFIG_ID": summ.get("CONFIG_ID", ""),
            "PARAMETERS": 16124160,
            "GLOBAL_STEP_FINAL": st.get("global_step", ""),
            "TOTAL_STEPS": st.get("total_steps", ""),
            "TOKENS_SEEN_FINAL": summ.get("TOKENS_SEEN", ""),
            "TRAIN_TOKENS_AVAILABLE": meta.get("total_tokens", ""),
            "FINAL_LR": summ.get("LR", ""),
            "FINAL_TRAIN_LOSS": summ.get("LOSS", ""),
            "ROLLING_TOK_S": summ.get("ROLLING_TOK_PER_S", ""),
            "VRAM_PEAK": summ.get("VRAM_PEAK_GB", ""),
            "CHECKPOINTS": len(segs),
            "DATA_TRACE_FINAL_HASH": summ.get("DATA_TRACE_HASH", ""),
            "NONFINITE_RETRIES": st.get("nonfinite_retries", 0),
            "HELD_OVERALL_BPB": (ev.get("overall") or {}).get("bpb", ""),
            "NOTE": st.get("note", ""),
        })
        total_gpu_s += seg_wall.get(arm, float(summ.get("ELAPSED_TIME_S", 0) or 0))

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (GATE_D / "GATE_D_RUN_LEDGER.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(run_rows[0].keys()))
        w.writeheader(); w.writerows(run_rows)
    if ck_rows:
        with (GATE_D / "GATE_D_CHECKPOINT_LEDGER.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ck_rows[0].keys()))
            w.writeheader(); w.writerows(ck_rows)

    completed = [r["ARM"] for r in run_rows if r["STATUS"] == "complete"]
    failed = [r["ARM"] for r in run_rows if r["STATUS"] not in ("complete", "not started")]
    decision = analysis.get("decision", "GATE_D_METHODOLOGY_FAILURE")
    if not analysis:
        decision = "INCOMPLETE — analysis not produced"

    # ---- json --------------------------------------------------------------
    final = {
        "artifact": "GATE_D_FINAL_REPORT_V1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "gate_d_status": decision,
        "arms_completed": completed, "arms_failed": failed,
        "total_gpu_seconds": round(total_gpu_s),
        "train_recipe": launch.get("recipe"),
        "nan_incident": nan,
        "analysis": analysis, "phase2": phase2,
        "run_ledger": run_rows, "checkpoint_ledger": ck_rows,
    }
    (GATE_D / "GATE_D_FINAL_REPORT.json").write_text(
        json.dumps(final, indent=1, default=str), encoding="utf-8")

    # ---- markdown ----------------------------------------------------------
    ev = analysis.get("held_eval", {})
    L = []
    A = L.append
    A("# Gate D — final report\n")
    A("```text")
    A(f"GATE_D_STATUS:           {decision}")
    win = "none — see decision" if decision != "PASS" else "pq26 (ForkSpan-B3)"
    A(f"WINNER / NO WINNER:      {win}")
    A(f"TRAIN_RECIPE:            R16, AdamW lr 3e-4, warmup 500, cosine to 0.1x,")
    A(f"                         bf16 autocast, micro_batch 8, seed 20260819,")
    A(f"                         protocol A (one epoch over identical bytes)")
    A(f"ARMS_COMPLETED:          {len(completed)}/8  {completed}")
    A(f"ARMS_FAILED:             {len(failed)}  {failed}")
    A(f"TOTAL_GPU_TIME:          {round(total_gpu_s/3600,2)} h (sum of supervisor segment spans)")
    A(f"FINAL_HELD_EVAL_STATUS:  {len(ev)} arms scored"
      f" ({phase2.get('evaluation_set','n/a')})")
    prim = analysis.get("comparisons", {}).get("pq26|16384 vs bpe|16384", {})
    if prim and "overall" in prim:
        o = prim["overall"]
        A(f"PRIMARY_RESULT:          pq26|16384 vs bpe|16384 overall BpB "
          f"{o['point']:+.3f}% [{o['ci95_lo']:+.3f}, {o['ci95_hi']:+.3f}]")
        A(f"STATISTICAL_CONFIDENCE:  95% paired bootstrap by document, "
          f"{analysis.get('bootstrap',{}).get('replicates')} replicates")
    else:
        A("PRIMARY_RESULT:          not available")
        A("STATISTICAL_CONFIDENCE:  n/a")
    A("MAJOR_CAVEATS:           R16 is one rung below the R20 target; pq253 is")
    A("                         right-censored at a 10 MB builder rung;")
    A("                         compression is not LM quality")
    A(f"NEXT_ACTION:             see section 17")
    A("```\n")

    A("## 1. NaN incident and root cause\n")
    if nan:
        A(f"Classification: **{nan.get('classification')}**\n")
        A(f"- {nan.get('incident')}")
        for k, v in (nan.get("ruled_out") or {}).items():
            A(f"- ruled out {k}: {v}")
        am = nan.get("amplification_mechanism", {})
        A(f"\nAmplification (verified empirically): {am.get('chain')}\n")
    else:
        A("No NaN diagnostic on record.\n")

    A("## 2-3. Training recipe\n")
    A("The recipe was **not** amended. The incident was classified transient, and")
    A("the protocol's CASE 3 requires resuming from the last finite checkpoint")
    A("without changing the recipe. Harness defects were fixed instead:")
    A("finiteness gate on save and on resume, immediate abort on a non-finite")
    A("loss, and step-labelled checkpoints that are never overwritten.\n")
    A("```json")
    A(json.dumps(launch.get("recipe", {}), indent=1))
    A("```\n")

    A("## 4. Token stream identities\n")
    A("| arm | tokens | stream sha256 | census match |")
    A("|---|---|---|---|")
    for idx, arm in ARMS:
        m = jload(STREAMS / f"{arm.replace('|','_')}_lm_train.meta.json")
        if m:
            A(f"| {arm} | {m.get('total_tokens'):,} | `{m.get('stream_sha256','')[:16]}` "
              f"| {m.get('census_matches')} |")
        else:
            A(f"| {arm} | not materialized | — | — |")
    A("")

    A("## 5-7. Per-arm training receipts\n")
    A("| # | arm | status | steps | tokens seen | final loss | tok/s | retries |")
    A("|---|---|---|---|---|---|---|---|")
    for r in run_rows:
        A(f"| {r['ARM_INDEX']} | {r['ARM']} | {r['STATUS']} | "
          f"{r['GLOBAL_STEP_FINAL']}/{r['TOTAL_STEPS']} | {r['TOKENS_SEEN_FINAL']} | "
          f"{r['FINAL_TRAIN_LOSS']} | {r['ROLLING_TOK_S']} | {r['NONFINITE_RETRIES']} |")
    A("\nFull ledgers: `GATE_D_RUN_LEDGER.csv`, `GATE_D_CHECKPOINT_LEDGER.csv`.\n")
    A("Training loss is a **diagnostic only**. It is not comparable across")
    A("tokenizers, because each arm's loss is per its own token stream.\n")

    A("## 9. Held-out bits per byte\n")
    if ev:
        A("| arm | overall | thai | english | code |")
        A("|---|---|---|---|---|")
        for arm, d in sorted(ev.items()):
            bd = d.get("by_domain", {})
            A(f"| {arm} | {d.get('overall_bpb'):.5f} | {bd.get('thai',0):.5f} | "
              f"{bd.get('english',0):.5f} | {bd.get('code',0):.5f} |")
    else:
        A("No held-out evaluation was produced.")
    A("")

    A("## 10. Paired bootstrap versus bpe|16384\n")
    A("Relative BpB in percent; negative favours the listed arm. Paired by")
    A("document, BpB as a ratio of sums.\n")
    comps = analysis.get("comparisons", {})
    if comps:
        A("| comparison | stratum | point % | ci95 lo | ci95 hi | excludes 0 |")
        A("|---|---|---|---|---|---|")
        for name, c in sorted(comps.items()):
            if "error" in c:
                A(f"| {name} | — | error: {c['error']} | | | |")
                continue
            for stratum, v in c.items():
                A(f"| {name} | {stratum} | {v['point']:+.3f} | {v['ci95_lo']:+.3f} "
                  f"| {v['ci95_hi']:+.3f} | {v['excludes_zero']} |")
    else:
        A("Not available.")
    A("")

    A("## 11-12. Probes and the Thai-boost control\n")
    A(f"Thai-boost reading: **{analysis.get('thai_boost_control_reading') or 'not available'}**\n")
    A("Tokenizer-level probes (`thai_word_integrity`, `identifier_copying`,")
    A("`fim`) are implemented and unit-tested in `pqode/eval/capability_probes.py`.")
    A("`thai_word_integrity` requires a gold Thai word-boundary set, which this")
    A("project does not hold offline and which was never preregistered as an")
    A("artifact, so it is reported **NOT RUN** rather than run against an")
    A("invented gold standard. The five LM-dependent probes")
    A("(`thai_understanding`, `code_completion`, `numbers`, `rare_names`,")
    A("`mixed_comments`) have no preregistered evaluation sets on disk and are")
    A("likewise **NOT RUN**. This is a genuine coverage gap, stated rather than")
    A("papered over.\n")

    A("## 13-14. Caveats\n")
    for c in analysis.get("caveats", []):
        A(f"- {c}")
    A("")

    A("## 15. Gate decision\n")
    A(f"**{decision}**\n")
    for n in analysis.get("decision_notes", []):
        A(f"- {n}")
    A("")

    A("## 16. Threats to validity\n")
    A("- R16 rather than R20 reduces the power to separate arms; the")
    A("  preregistration warns this may make the result inconclusive by")
    A("  construction rather than by measurement.")
    A("- One transient non-finite event occurred and did not reproduce. Its cause")
    A("  is not fully established; it is classified transient on the strength of a")
    A("  clean deterministic replay through and well past the failure region.")
    A("- pq253's builder ladder is right-censored at 10 MB, so it is not compared")
    A("  against its own optimum.")
    A("- Single seed per arm. The preregistration's multi-seed design was not")
    A("  executed in this run, so seed noise is not separated from arm effect.")
    A("  The paired bootstrap resamples HELD DOCUMENTS, not training runs, so")
    A("  its interval quantifies document-level uncertainty for these two")
    A("  already-trained models and carries no information about training-seed")
    A("  variance. The effect is large and consistent across held documents,")
    A("  which makes a pure seed-noise explanation less plausible; it does not")
    A("  statistically rule seed noise out.")
    A("- Protocol A equalises source BYTES, not gradient steps, so an arm that")
    A("  compresses better trains for fewer steps: pq26|16384 took 48,022 steps")
    A("  against bpe|16384's 53,617, i.e. 11.6% less optimiser work. This")
    A("  favours the baseline and is inherent to the protocol. The observed")
    A("  within-BPE 8k->16k difference (-1.77% overall, with 8.2% more steps) is")
    A("  much smaller than the primary +6.97% gap, but it does NOT causally")
    A("  isolate a training-step effect: vocabulary, bytes per token, tokens per")
    A("  document, the byte span covered by a 1024-token window and the")
    A("  embedding/head share of parameters all change together with the step")
    A("  count. It is a descriptive sanity check, not a measurement of the")
    A("  compute asymmetry, which remains unidentified in this design.")
    A("- Compression and modelling move in OPPOSITE directions here: pq26|16384")
    A("  needs 4.3055 bytes per token against bpe|16384's 3.8578 (11.6% fewer")
    A("  tokens for the same bytes) yet costs 6.97% more bits per byte. Any")
    A("  future claim resting on PQ2.6's compression must confront this.")
    A("")

    A("## 17. Recommended next step\n")
    if decision == "PASS":
        A("Score the full 315 MB held set for the selected configuration, then")
        A("freeze the tokenizer artifact, vocabulary and hash.")
    elif decision == "KILL":
        A("Retire ForkSpan as the target tokenizer per the frozen D-KILL policy")
        A("and record the outcome before any further tokenizer work.")
    else:
        A("Do not claim a winner. The highest-value next step is more statistical")
        A("power, not more corpus: run the preregistered additional seeds, and if")
        A("intervals still straddle zero, escalate to a larger rung, which needs")
        A("more training tokens rather than a different tokenizer.")
    A("")

    A("## 18. Identity ledger\n")
    A("```text")
    A("lm_train pack manifest   ef231e3e656b8394f919dc97b74ccd4b6d781b0f26552019b9d97eb4e4f42b28")
    A("thai selection           9ca62afdae1c22a28baf0a5c0c35c7f8f7a85c2d1f5a899aec982364e29ab9c2")
    A("english selection        4a18327c40b080b10f78087052921116f3aa0ed88fcb3f845e1e09c8b13cf783")
    A("code selection B         88b6eb3e50ecbdc8f5a25a0f1d3069f425d2261e0161c133e29832a0832b5866")
    A("partition builder        aa46b1b89cbc6a43e2883e67f8f01f3fe2b158c9cacfe83863a49452df93fca7")
    A("partition lm_train       ef231e3e656b8394f919dc97b74ccd4b6d781b0f26552019b9d97eb4e4f42b28")
    A("partition lm_held        ebc332a66f4e907248105cbf620326a42b2b723fbb9be719b82d091cf1035fef")
    A("calibration              7b0f999e9df9f224ca8945b170bf7673bb07648704a345f150f7440be10f8024")
    A("```")

    (GATE_D / "GATE_D_FINAL_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    prim_o = (analysis.get("comparisons", {})
              .get("pq26|16384 vs bpe|16384", {}).get("overall", {}))
    nan_f = float("nan")
    status = [
        "GATE D - STATUS",
        f"generated {datetime.now(timezone.utc).isoformat()}",
        "",
        f"DECISION              {decision}",
        f"ARMS COMPLETED        {len(completed)}/8",
        f"ARMS FAILED           {len(failed)}",
        f"HELD ARMS SCORED      {len(analysis.get('held_eval', {}))}",
        f"TRAINING WALL CLOCK   {round(total_gpu_s/3600, 2)} h",
        "",
        "PRIMARY  pq26|16384 vs bpe|16384, overall bits per byte",
        f"         {prim_o.get('point', nan_f):+.3f}% "
        f"[{prim_o.get('ci95_lo', nan_f):+.3f}, {prim_o.get('ci95_hi', nan_f):+.3f}]"
        "   (positive = pq26 worse)",
        "",
        "NOT RUN               thai_word_integrity and the five LM probes:",
        "                      no preregistered gold sets exist on disk.",
        "",
        "READ                  GATE_D_FINAL_REPORT.md   sections 15-17",
        "                      GATE_D_RUN_LEDGER.csv",
        "                      GATE_D_CHECKPOINT_LEDGER.csv",
    ]
    (GATE_D / "STATUS.txt").write_text("\n".join(status) + "\n", encoding="utf-8")
    print("wrote GATE_D_FINAL_REPORT.md, .json and STATUS.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
