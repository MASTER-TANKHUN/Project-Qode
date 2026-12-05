#!/usr/bin/env python3
r"""J25-J27: Common Pile open books, cleaned for p676m.

==== ===================== ==== ===============================================
job  source                tier why
==== ===================== ==== ===============================================
J25  doab_filtered         4    academic monographs (DOAB / OAPEN), all subjects
J26  pressbooks_filtered   5    open textbooks written to teach, like LibreTexts
J27  oercommons_filtered   5    open course material
==== ===================== ==== ===============================================

Books extracted from PDFs carry pages that teach nothing. They are removed
**paragraph by paragraph**; whole documents are kept:

* *references*: a reference-list entry (starts like ``[12] Wang F``,
  ``12. Smith``, ``Smith, J.`` and carries a citation marker such as ``(2014)``,
  ``pp.``, ``doi``, ``et al.``), or a short paragraph that is nearly all
  markers. Prose that merely cites is kept;
* *front matter*: copyright and licence boilerplate (``All rights reserved``,
  ``ISBN``, ``Library of Congress``, ``Creative Commons`` licence text);
* *index lines*: ``term, 12, 45, 67``;
* *broken pages*: paragraphs where letters are under 50% of the characters
  (number tables, OCR debris), unless they hold LaTeX math, which is kept.

A document is set aside only when it is not English (stop-word share < 0.12),
or when less than half of it survives the paragraph cleaning. Long documents
stay whole; they are the material for the 16K -> 32K long-context stage.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import MIN_CHARS, OUT, RECEIPTS, hash64, normalize, now_utc  # noqa: E402

RAW = Path(r"D:\PQode\M2Data\raw\common_pile")
JOBS = {
    "J25": ("doab_filtered", "doab-*.json.gz", 4),
    "J26": ("pressbooks_filtered", "pressbooks-*.json.gz", 5),
    "J27": ("oercommons_filtered", "oercommons-*.json.gz", 5),
}
REVIEW_PER_REASON = 10

_STOP = re.compile(r"\b(?:the|and|of|to|in|is|that|for|with|as)\b", re.I)
_CITE = re.compile(
    r"\(\d{4}[a-z]?\)|\b\d{4}[a-z]?\.\s|\bpp?\.\s?\d|\bdoi\b|\bet al\.|\bISBN\b|https?://|\bvol\.\s?\d|"
    r"\bIbid\b|\bop\. cit\b|\bUniversity Press\b|\bJournal of\b", re.I)
_FRONT = re.compile(
    r"all rights reserved|library of congress|\bISBN\b|creative commons attribution|this work is licensed|"
    r"licensed under a creative|printed in|cover (?:design|image)|typeset", re.I)
_INDEX_LINE = re.compile(r"^[^\n,]{2,60}(?:,\s*\d{1,4}(?:[-–]\d{1,4})?){2,}\s*$")
_LETTERS = re.compile(r"[^\W\d_]")
# A reference-list ENTRY, not prose that cites: "[12] Wang F, ...", "12. Smith, J.", "Smith, J. (2014)".
_REF_START = re.compile(r"^(?:\[\d{1,4}\]|\d{1,4}\.\s|[A-Z][A-Za-z'\-]+,\s(?:[A-Z]\.|[A-Z]{1,3}[,.\s]))")
_MATH = re.compile(r"\$|\\[a-zA-Z]+|\\\(|\\\[")


def is_reference(p: str) -> bool:
    cites = len(_CITE.findall(p))
    return (cites >= 1 and len(p) < 800 and bool(_REF_START.match(p))) or (cites >= 3 and len(p) < 300)


def clean_book(text: str) -> tuple[str, Counter]:
    removed: Counter = Counter()
    kept = []
    for para in re.split(r"\n\s*\n", text):
        p = para.strip()
        if not p:
            continue
        lines = p.split("\n")
        if is_reference(p):
            removed["references"] += 1
            continue
        if _FRONT.search(p) and len(p) < 1500:
            removed["front_matter"] += 1
            continue
        if sum(1 for l in lines if _INDEX_LINE.match(l.strip())) >= max(2, len(lines) // 2):
            removed["index"] += 1
            continue
        nonspace = sum(1 for c in p if not c.isspace()) or 1
        if len(p) > 40 and not _MATH.search(p) and len(_LETTERS.findall(p)) / nonspace < 0.5:
            removed["broken_page"] += 1
            continue
        kept.append(p)
    return "\n\n".join(kept), removed


def is_english(text: str) -> bool:
    sample = text[:20000]
    words = len(sample.split()) or 1
    return len(_STOP.findall(sample)) / words >= 0.12


def work(task: tuple[str, str]) -> dict:
    job, src = task
    src_path = Path(src)
    _folder, _glob, tier = JOBS[job]
    out_dir = OUT / job
    base = out_dir / src_path.name.replace(".json.gz", "")
    out_jsonl = base.with_suffix(".jsonl.zst")
    stats_path = base.with_suffix(".stats.json")
    if stats_path.exists() and out_jsonl.exists():
        return json.loads(stats_path.read_text(encoding="utf-8"))
    counters: Counter = Counter()
    paras: Counter = Counter()
    review: dict[str, list] = {}
    hashes, tiers = bytearray(), bytearray()
    bytes_in = bytes_out = 0
    tmp = out_jsonl.with_name(out_jsonl.name + ".incomplete")
    with gzip.open(src_path, "rt", encoding="utf-8") as fin, tmp.open("wb") as fh, \
            zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
        for line in fin:
            r = json.loads(line)
            raw = r.get("text") or ""
            meta = r.get("metadata") or {}
            bytes_in += len(raw)
            reason = ""
            if not is_english(raw):
                reason = "not_english"
            else:
                cleaned, removed = clean_book(raw)
                paras.update(removed)
                text = normalize(cleaned)
                if len(text) < MIN_CHARS:
                    reason = "short"
                elif len(text) < 0.5 * len(raw.strip()):
                    reason = "mostly_removed"
            if reason:
                counters[reason] += 1
                bucket = review.setdefault(reason, [])
                if len(bucket) < REVIEW_PER_REASON:
                    bucket.append({"reason": reason, "title": meta.get("title"), "head": raw[:300]})
                continue
            rec = {"text": text, "src": job, "domain": "book", "lang": "en", "q": tier,
                   "title": meta.get("title"), "license": meta.get("license"), "url": meta.get("url")}
            w.write((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
            hashes += hash64(text).to_bytes(8, "big")
            tiers.append(tier)
            counters["emitted"] += 1
            bytes_out += len(text.encode("utf-8"))
    os.replace(tmp, out_jsonl)
    base.with_suffix(".h64").write_bytes(bytes(hashes))
    base.with_suffix(".q8").write_bytes(bytes(tiers))
    stats = {"job": job, "file": src_path.name, "counters": dict(counters), "paragraphs_removed": dict(paras),
             "chars_in": bytes_in, "text_bytes": bytes_out, "review": review}
    stats_path.write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
    print(f"done {job} {src_path.name}: {dict(counters)}", flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", nargs="*", default=list(JOBS))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.time()
    tasks = []
    for job in args.jobs:
        (OUT / job).mkdir(parents=True, exist_ok=True)
        folder, pattern, _tier = JOBS[job]
        tasks += [(job, str(p)) for p in sorted((RAW / folder).glob(pattern))]
    with Pool(args.workers) as pool:
        results = pool.map(work, tasks, chunksize=1)
    for job in args.jobs:
        mine = [s for s in results if s["job"] == job]
        total, paras = Counter(), Counter()
        for s in mine:
            total.update(s["counters"])
            paras.update(s["paragraphs_removed"])
        with (OUT / job / f"{job}.review.jsonl").open("w", encoding="utf-8") as rv:
            for s in mine:
                for items in s["review"].values():
                    for it in items:
                        rv.write(json.dumps(it, ensure_ascii=False) + "\n")
        receipt = {
            "job": job, "status": "PASS" if total["emitted"] else "EMPTY",
            "source": f"common-pile/{JOBS[job][0]}", "domain": "book", "lang": "en",
            "tier": JOBS[job][2], "docs_emitted": total["emitted"], "documents_on_disk": total["emitted"],
            "files_on_disk": len(list((OUT / job).glob("*.jsonl.zst"))),
            "text_bytes": sum(s["text_bytes"] for s in mine),
            "dropped": {k: v for k, v in total.items() if k != "emitted"},
            "paragraphs_removed": dict(paras),
            "quality_tier_histogram": {str(JOBS[job][2]): total["emitted"]},
            "out_dir": str(OUT / job), "elapsed_seconds": round(time.time() - started, 1),
            "finished_utc": now_utc(),
        }
        RECEIPTS.mkdir(parents=True, exist_ok=True)
        (RECEIPTS / f"{job}.extract.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({k: receipt[k] for k in ("job", "docs_emitted", "text_bytes", "dropped",
                                                  "paragraphs_removed")}), flush=True)
    print("OER BOOKS ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
