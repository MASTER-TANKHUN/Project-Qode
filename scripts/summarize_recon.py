"""Combine the per-run M1.5 artifacts into the canonical report files.

Two bounded runs were made at different scales, and the interesting question is
not what either says on its own but whether the ratios *moved* between them. A
single pilot cannot distinguish "this is the retention rate" from "this is the
retention rate at 0.8 GB"; two nested pilots at least bound the drift.

Generated, not hand-edited, so `results/real_corpus_recon.json` can be
regenerated from the runs it summarizes:

    python scripts/summarize_recon.py --run shard0 --run 2shard --headline 2shard
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load(results: Path, tag: str) -> dict:
    return json.loads((results / f"real_corpus_recon_{tag}.json").read_text(encoding="utf-8"))


def ratios(r: dict) -> dict:
    f = r["filtering"]
    d = r["dedup"]
    s = r["token_supply"]
    return {
        "raw_gb": round(s["raw_bytes_ingested"] / 1e9, 4),
        "files": f["seen"],
        "accepted_files_pre_dedup": s.get("accepted_files_pre_dedup", f["accepted"]),
        "accepted_unique_files_post_dedup": s.get("accepted_unique_files_post_dedup", r["split"]["train_records"] + r["split"]["validation_records"]),
        "repositories": r["repositories"]["distinct_ingested"],
        "acceptance_rate_files": f["acceptance_rate"],
        "acceptance_rate_bytes": (
            f["bytes_accepted"] / f["bytes_seen"] if f["bytes_seen"] else None
        ),
        "license_permissive_share": (
            r["license_policy"]["classification"].get("permissive_accepted_policy", 0)
            / max(1, sum(r["license_policy"]["classification"].values()))
        ),
        "exact_duplicate_rate": d["exact_duplicate_rate"],
        "near_duplicate_rate": d["near_duplicate_rate"],
        "near_duplicate_rate_among_eligible": d["near_duplicate_rate_among_eligible"],
        "near_dup_eligibility_rate": d["near_dup_eligibility_rate"],
        "mean_candidates_per_eligible_record": d["lsh"]["mean_candidates_per_eligible_record"],
        "peak_bucket_size": d["lsh"]["peak_bucket_size"],
        "bytes_per_token": s.get("bytes_per_token_full_corpus_MEASURED", s.get("bytes_per_token_measured")),
        "unique_tokens": s.get("token_count_exact_MEASURED", s.get("unique_tokens_measured")),
        "unique_tokens_per_raw_gb": s.get("unique_tokens_per_raw_gb_MEASURED", s.get("unique_tokens_per_raw_gb")),
        "byte_retention": s["retention_fraction_bytes"],
        "raw_mb_per_second_single_core": r["runtime"]["raw_mb_per_second"],
        "peak_rss_gib": r["runtime"]["peak_rss_gib"],
    }


def drift(a: dict, b: dict) -> dict:
    out = {}
    for k, va in a.items():
        vb = b.get(k)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va:
            out[k] = {"small_run": va, "large_run": vb, "relative_change": round((vb - va) / va, 4)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--headline", required=True)
    ap.add_argument("--precision-tag", default="shard0")
    args = ap.parse_args()

    results = Path(args.results)
    runs = {tag: load(results, tag) for tag in args.run}
    headline = runs[args.headline]

    per_run = {tag: ratios(r) for tag, r in runs.items()}
    ordered = sorted(per_run.items(), key=lambda kv: kv[1]["raw_gb"])

    precision_path = results / f"real_corpus_filter_precision_{args.precision_tag}.json"
    precision = (
        json.loads(precision_path.read_text(encoding="utf-8"))
        if precision_path.exists()
        else None
    )

    summary = {
        "stage": "M1.5 real-corpus reconnaissance",
        "headline_run": args.headline,
        "runs": {tag: {"source": r["source"], "ratios": per_run[tag]} for tag, r in runs.items()},
        "scale_stability_MEASURED": {
            "note": (
                "Two nested bounded runs, not a scaling law. A ratio that barely "
                "moves between 0.8 GB and 1.7 GB has been shown stable over one "
                "doubling and nothing more."
            ),
            "small_run": ordered[0][0],
            "large_run": ordered[-1][0],
            "drift": drift(ordered[0][1], ordered[-1][1]) if len(ordered) > 1 else {},
        },
        "headline_report": headline,
        "filter_precision_MEASURED": precision,
    }

    out = results / "real_corpus_recon.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")

    for tag, r in per_run.items():
        print(
            f"  {tag:<8} {r['raw_gb']:.3f} GB  accept {r['acceptance_rate_files']:.4f}  "
            f"neardup {r['near_duplicate_rate']:.4f}  bpt {r['bytes_per_token']}  "
            f"tok/GB {r['unique_tokens_per_raw_gb']:,}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
