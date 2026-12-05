"""Deterministic content-retention audit of THAI_WIKIPEDIA_TEXT_POLICY_V1.

Byte counts alone cannot tell you whether stripping preserved prose or shredded
it.  A policy that deleted every third sentence and a policy that removed exactly
the templates would both report "37% removed".  This audit samples documents
deterministically and measures properties that distinguish the two.

No pass/fail threshold is applied.  None was preregistered, and inventing one
after seeing the numbers is the failure mode this project has been avoiding all
along.  The audit collects evidence; a human reads it.

Sampling is by hash rank over `stable_doc_id`, so the sample is reproducible and
independent of file order, document size and admission outcome.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

AUDIT_SALT = "THAI_TEXT_POLICY_AUDIT_V1"
THAI_LO, THAI_HI = 0x0E00, 0x0E7F

RESIDUAL = {
    "template_open": "{{", "template_close": "}}",
    "wikilink_open": "[[", "wikilink_close": "]]",
    "table_open": "{|", "table_close": "|}",
    "ref_tag": "<ref", "html_open": "</",
    "heading_markup": "==",
}
URL_RE = re.compile(r"https?://")
# A Thai sentence-ish unit: Thai runs separated by spaces or newlines.
THAI_RUN = re.compile(r"[฀-๿]+")


def rank(doc_id: str) -> str:
    return hashlib.sha256((AUDIT_SALT + "\x00" + doc_id).encode("utf-8")).hexdigest()


def thai_fraction(text: str) -> float:
    if not text:
        return 0.0
    thai = sum(1 for ch in text if THAI_LO <= ord(ch) <= THAI_HI)
    return thai / len(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", type=Path, required=True)
    ap.add_argument("--text-dir", type=Path, required=True)
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = []
    with args.universe.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["admission_state"] == "ADMITTED":
                rows.append((rank(r["stable_doc_id"]), r["stable_doc_id"],
                             r["title"], r["canonical_bytes"]))
    rows.sort()
    picked = {r[1]: r for r in rows[:args.sample]}
    print(f"universe admitted {len(rows)}, sampling {len(picked)}", flush=True)

    found = {}
    for shard in sorted(args.text_dir.glob("*.jsonl.gz")):
        with gzip.open(shard, "rt", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec["id"] in picked:
                    found[rec["id"]] = rec["text"]
        if len(found) == len(picked):
            break

    per_doc, agg = [], {
        "sampled": 0, "docs_with_any_residual": 0,
        "docs_with_url": 0, "docs_nfc_stable": 0,
        "docs_with_no_thai": 0, "docs_under_100_bytes": 0,
        "residual_token_totals": {k: 0 for k in RESIDUAL},
        "thai_char_fraction_sum": 0.0,
        "thai_run_count_sum": 0, "canonical_bytes_sum": 0,
    }
    for doc_id, text in found.items():
        _, _, title, nbytes = picked[doc_id]
        residual = {k: text.count(v) for k, v in RESIDUAL.items() if text.count(v)}
        tf = thai_fraction(text)
        runs = len(THAI_RUN.findall(text))
        nfc_stable = unicodedata.normalize("NFC", text) == text
        agg["sampled"] += 1
        agg["canonical_bytes_sum"] += nbytes
        agg["thai_char_fraction_sum"] += tf
        agg["thai_run_count_sum"] += runs
        if residual:
            agg["docs_with_any_residual"] += 1
            for k, v in residual.items():
                agg["residual_token_totals"][k] += v
        if URL_RE.search(text):
            agg["docs_with_url"] += 1
        if nfc_stable:
            agg["docs_nfc_stable"] += 1
        if runs == 0:
            agg["docs_with_no_thai"] += 1
        if nbytes < 100:
            agg["docs_under_100_bytes"] += 1
        per_doc.append({
            "stable_doc_id": doc_id, "title": title,
            "canonical_bytes": nbytes,
            "thai_char_fraction": round(tf, 4),
            "thai_runs": runs, "nfc_stable": nfc_stable,
            "residual_tokens": residual,
            "head": text[:220],
        })

    n = max(1, agg["sampled"])
    report = {
        "audit": "THAI_TEXT_POLICY_AUDIT_V1",
        "status": "EVIDENCE ONLY -- no preregistered pass/fail threshold applied",
        "sampling": {"salt": AUDIT_SALT, "rule": "lowest sha256(salt NUL stable_doc_id)",
                     "requested": args.sample, "resolved": agg["sampled"]},
        "aggregate": {
            **{k: v for k, v in agg.items() if k != "thai_char_fraction_sum"},
            "mean_thai_char_fraction": round(agg["thai_char_fraction_sum"] / n, 4),
            "mean_thai_runs_per_doc": round(agg["thai_run_count_sum"] / n, 1),
            "mean_canonical_bytes": int(agg["canonical_bytes_sum"] / n),
            "pct_docs_with_any_residual": round(
                100.0 * agg["docs_with_any_residual"] / n, 2),
        },
        "documents": sorted(per_doc, key=lambda d: d["canonical_bytes"])[:40]
        + sorted(per_doc, key=lambda d: -d["canonical_bytes"])[:10],
    }
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print(json.dumps(report["aggregate"], indent=1, ensure_ascii=False))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
