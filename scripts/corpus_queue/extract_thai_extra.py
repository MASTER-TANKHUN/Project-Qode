#!/usr/bin/env python3
r"""J20-J24: the extra Thai sources downloaded 2026-10-01, cleaned and graded for p676m.

==== =========================== ==========================================
job  source                      tier
==== =========================== ==========================================
J20  finepdfs-edu ``tha_Thai``   from ``fw_edu_scores``: mean >= 2.5 -> 5,
                                 >= 1.5 -> 4, else 3
J21  pythainlp/thailaw-v1.0      4
J22  pythainlp/thaigov-corpus    4
J23  pythainlp/thai-oldbooks     4
J24  Thai Wiktionary dump        4 (entries grouped, see below)
==== =========================== ==========================================

**Thai PDF repair.** Text pulled out of Thai PDFs breaks in two ways (measured
on finepdfs-edu, 2026-10-02):

* *Sara am split*: ``ส าหรับ``, ``ทํ า``, ``นํ้ า``. A legacy font draws ``ำ`` as
  nikhahit + sara aa, and the extractor keeps the pieces, often with a space in
  between. No Thai word starts with sara aa, so ``consonant [tone] SPACE า``
  and ``ํ [tone] า`` are rebuilt as ``ำ`` without ambiguity. Lines holding
  only a stray mark are dropped. On the worst 5% of documents this cuts the
  breakage score from 36.8 to 1.4 per 1,000 Thai characters.
* *Marks stripped*: ``เปน``, ``อยาง``, ``แลว``: the whole document lost its
  tone marks (old non-Unicode fonts). That cannot be repaired, so the
  document is set aside when the stripped forms of common words outnumber
  the proper ones (``stripped_share >= 0.5``, ~10% of documents). Not applied
  to J23: old books really spell ``เปน``/``แลว`` that way.

Documents that are still broken after repair (breakage > 5) are set aside
too, and embedded base64 runs (images inside law PDFs) are cut out. Nothing is deleted from disk; every set-aside document is counted, and a
few examples per reason go to ``<job>.review.jsonl``.

**Wiktionary.** Most entries are far shorter than ``MIN_CHARS``, so
consecutive entries are grouped into documents of about 4,000 characters.
Markup goes through the same MediaWiki parser as Thai Wikipedia
(``data_pipeline.thai_wikipedia_text_policy``).

Output matches ``extract_to_jsonl.py`` (``.jsonl.zst`` + ``.h64`` + ``.q8``),
so the shard builder reads these jobs like any other source.
"""

from __future__ import annotations

import argparse
import bz2
import json
import os
import re
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import MIN_CHARS, OUT, RECEIPTS, hash64, normalize, now_utc  # noqa: E402

RAW = Path(r"D:\PQode\M2Data\raw\thai_extra")
REVIEW_PER_REASON = 10

# ---------------------------------------------------------------- Thai repair

_THAI = re.compile(r"[\u0e00-\u0e7f]")
_LETTER = re.compile(r"[^\W\d_]")
_LONE_MARK_LINE = re.compile(r"^[ \t]*[\u0e31\u0e34-\u0e3a\u0e47-\u0e4e]+[ \t]*$\n?", re.M)
_AM_TONE_FIRST = re.compile(r"([\u0e48-\u0e4b])\u0e4d\s?\u0e32")       # tone + nikhahit + aa
_AM_NIKHAHIT = re.compile(r"\u0e4d([\u0e48-\u0e4b]?)\s?\u0e32")         # nikhahit (+tone) + aa
_AM_SPACE = re.compile(r"([\u0e01-\u0e2e])([\u0e48-\u0e4b]?) \u0e32")    # consonant (+tone) SPACE aa
_ORPHAN = re.compile(r"(?<![\u0e01-\u0e2e\u0e30-\u0e3a\u0e47-\u0e4e])[\u0e31\u0e34-\u0e3a\u0e47-\u0e4e]")
_ESCAPED_RULE = re.compile(r"^[ \t]*(?:\\[_*\-=]){3,}[ \t]*$", re.M)   # "\_\_\_\_" rules from PDF markdown
_BLOB = re.compile(r"[A-Za-z0-9+/=]{100,}")                          # base64 images inside law PDFs
_STRIPPED_PAIRS = (
    ("เปน", "เป็น"), ("ขอมูล", "ข้อมูล"), ("อยาง", "อย่าง"), ("แลว", "แล้ว"), ("ตอง", "ต้อง"),
    ("ผูที่", "ผู้ที่"), ("ใหกับ", "ให้กับ"), ("ไมได", "ไม่ได้"), ("ตางๆ", "ต่างๆ"),
)


def repair_thai(text: str) -> str:
    text = text.replace("\u200b", "")
    text = _LONE_MARK_LINE.sub("", text)
    text = _AM_TONE_FIRST.sub(lambda m: m.group(1) + "\u0e33", text)
    text = _AM_NIKHAHIT.sub(lambda m: m.group(1) + "\u0e33", text)
    text = _AM_SPACE.sub(lambda m: m.group(1) + m.group(2) + "\u0e33", text)
    text = _BLOB.sub("", text)
    return _ESCAPED_RULE.sub("", text)


def breakage(text: str) -> float:
    """Broken-Thai events per 1,000 Thai characters."""
    n = len(_THAI.findall(text)) or 1
    split_am = len(re.findall(r"[\u0e01-\u0e2e][\u0e48-\u0e4b]? \u0e32", text))
    return (3 * split_am + len(_ORPHAN.findall(text))) / n * 1000


def stripped_share(text: str) -> float:
    """Share of common words written without their tone marks (0 when too few to judge)."""
    stripped = proper = 0
    for bare, full in _STRIPPED_PAIRS:
        n_full = text.count(full)
        n_bare = text.count(bare) - (n_full if bare in full else 0)
        stripped += max(n_bare, 0)
        proper += n_full
    total = stripped + proper
    return stripped / total if total >= 5 else 0.0


def thai_letter_share(text: str) -> float:
    letters = _LETTER.findall(text[:200_000])
    return sum(1 for c in letters if "\u0e00" <= c <= "\u0e7f") / len(letters) if letters else 0.0


def judge(text: str, archaic_ok: bool = False) -> str:
    if thai_letter_share(text) < 0.2:
        return "low_thai"
    if not archaic_ok and stripped_share(text) >= 0.5:
        return "stripped_marks"
    if breakage(text) > 5:
        return "broken_pdf"
    return "keep"


# ---------------------------------------------------------------- sources

def rows_parquet(path: Path, columns: list[str]) -> Iterator[dict]:
    pf = pq.ParquetFile(path)
    for i in range(pf.num_row_groups):
        yield from pf.read_row_group(i, columns=columns).to_pylist()


def edu_tier(scores) -> int:
    mean = statistics.fmean(scores) if scores else 0.0
    return 5 if mean >= 2.5 else 4 if mean >= 1.5 else 3


def docs_finepdfs(path: Path) -> Iterator[tuple[str, int, dict]]:
    for r in rows_parquet(path, ["text", "url", "fw_edu_scores", "id"]):
        yield r["text"] or "", edu_tier(r["fw_edu_scores"]), {"url": r["url"], "id": r["id"]}


def docs_thailaw(path: Path) -> Iterator[tuple[str, int, dict]]:
    for r in rows_parquet(path, ["title", "text"]):
        title = (r["title"] or "").strip()
        body = r["text"] or ""
        yield (f"{title}\n\n{body}" if title and title not in body[:500] else body), 4, {"title": title}


def docs_thaigov(path: Path) -> Iterator[tuple[str, int, dict]]:
    for r in rows_parquet(path, ["title", "context", "url"]):
        title = (r["title"] or "").replace("รัฐบาลไทย-ข่าวทำเนียบรัฐบาล-", "").strip()
        yield f"{title}\n\n{r['context'] or ''}", 4, {"url": r["url"]}


def docs_oldbooks(path: Path) -> Iterator[tuple[str, int, dict]]:
    for r in rows_parquet(path, ["author", "book", "text"]):
        head = f"{r['book'] or ''}\n{r['author'] or ''}".strip()
        yield f"{head}\n\n{r['text'] or ''}", 4, {"book": r["book"]}


def docs_wiktionary(path: Path, group_chars: int = 4000) -> Iterator[tuple[str, int, dict]]:
    from data_pipeline.thai_wikipedia_text_policy import to_plain_text

    ns = ""
    buf: list[str] = []
    size = 0
    first = ""
    with bz2.open(path, "rb") as fh:
        for _event, elem in ET.iterparse(fh, events=("end",)):
            tag = elem.tag.rsplit("}", 1)[-1]
            if not ns and "}" in elem.tag:
                ns = elem.tag.split("}", 1)[0] + "}"
            if tag != "page":
                continue
            title = elem.findtext(f"{ns}title") or ""
            namespace = elem.findtext(f"{ns}ns") or ""
            text = elem.findtext(f"{ns}revision/{ns}text") or ""
            elem.clear()
            if namespace != "0" or text.lstrip().lower().startswith("#redirect") or "#เปลี่ยนทาง" in text[:40]:
                continue
            plain, _ = to_plain_text(text)
            plain = plain.strip()
            if not plain or not _THAI.search(title + plain):
                continue
            entry = f"{title}\n{plain}"
            if not buf:
                first = title
            buf.append(entry)
            size += len(entry)
            if size >= group_chars:
                yield "\n\n".join(buf), 4, {"first_entry": first}
                buf, size = [], 0
    if buf:
        yield "\n\n".join(buf), 4, {"first_entry": first}


JOBS = {
    "J20": ("finepdfs-edu tha_Thai", docs_finepdfs, lambda: sorted((RAW / "finepdfs-edu/data/tha_Thai/train").glob("*.parquet"))),
    "J21": ("pythainlp/thailaw-v1.0", docs_thailaw, lambda: sorted((RAW / "thailaw-v1.0/data").glob("*.parquet"))),
    "J22": ("pythainlp/thaigov-corpus", docs_thaigov, lambda: sorted((RAW / "thaigov-corpus/data").glob("*.parquet"))),
    "J23": ("pythainlp/thai-oldbooks", docs_oldbooks, lambda: sorted((RAW / "thai-oldbooks/data").glob("*.parquet"))),
    "J24": ("thwiktionary pages-articles", docs_wiktionary, lambda: [RAW / "thwiktionary-latest-pages-articles.xml.bz2"]),
}
DOMAIN = {"J20": "edu_pdf", "J21": "law", "J22": "gov_news", "J23": "books", "J24": "dictionary"}


# ---------------------------------------------------------------- worker

def work(task: tuple[str, str]) -> dict:
    job, src = task
    src_path = Path(src)
    out_dir = OUT / job
    base = out_dir / src_path.name.split(".")[0]
    out_jsonl = base.with_suffix(".jsonl.zst")
    stats_path = base.with_suffix(".stats.json")
    if stats_path.exists() and out_jsonl.exists():
        return json.loads(stats_path.read_text(encoding="utf-8"))
    _label, reader, _files = JOBS[job]
    counters, tiers_hist = Counter(), Counter()
    review: dict[str, list] = {}
    hashes, tiers = bytearray(), bytearray()
    bytes_out = repaired = 0
    tmp = out_jsonl.with_name(out_jsonl.name + ".incomplete")
    with tmp.open("wb") as fh, zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
        for raw, tier, meta in reader(src_path):
            fixed = repair_thai(raw)
            if fixed != raw:
                repaired += 1
            text = normalize(fixed)
            if len(text) < MIN_CHARS:
                counters["short"] += 1
                continue
            # Old books really are spelled "เปน", "แลว": archaic orthography, not lost marks.
            verdict = judge(text, archaic_ok=job == "J23")
            if verdict != "keep":
                counters[verdict] += 1
                bucket = review.setdefault(verdict, [])
                if len(bucket) < REVIEW_PER_REASON:
                    mid = len(text) // 2
                    bucket.append({"reason": verdict, **meta, "sample": text[mid:mid + 300]})
                continue
            rec = {"text": text, "src": job, "domain": DOMAIN[job], "lang": "th", "q": tier, **meta}
            w.write((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
            hashes += hash64(text).to_bytes(8, "big")
            tiers.append(tier)
            counters["emitted"] += 1
            tiers_hist[str(tier)] += 1
            bytes_out += len(text.encode("utf-8"))
    os.replace(tmp, out_jsonl)
    base.with_suffix(".h64").write_bytes(bytes(hashes))
    base.with_suffix(".q8").write_bytes(bytes(tiers))
    stats = {"job": job, "file": src_path.name, "counters": dict(counters), "tiers": dict(tiers_hist),
             "repaired_docs": repaired, "text_bytes": bytes_out, "review": review}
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
        tasks += [(job, str(p)) for p in JOBS[job][2]()]
    print(f"{len(tasks)} input files for {args.jobs}", flush=True)
    with Pool(args.workers) as pool:
        results = pool.map(work, tasks, chunksize=1)

    for job in args.jobs:
        mine = [s for s in results if s["job"] == job]
        total, tiers = Counter(), Counter()
        for s in mine:
            total.update(s["counters"])
            tiers.update(s["tiers"])
        with (OUT / job / f"{job}.review.jsonl").open("w", encoding="utf-8") as rv:
            for s in mine:
                for items in s["review"].values():
                    for it in items:
                        rv.write(json.dumps(it, ensure_ascii=False) + "\n")
        receipt = {
            "job": job, "status": "PASS" if total["emitted"] else "EMPTY", "source": JOBS[job][0],
            "domain": DOMAIN[job], "lang": "th",
            "repair_rule": "sara-am rebuild + lone-mark lines dropped (see extract_thai_extra.py)",
            "filter_rule": "low_thai < 0.2 letters, stripped_marks share >= 0.5, broken_pdf breakage > 5",
            "docs_emitted": total["emitted"], "documents_on_disk": total["emitted"],
            "files_on_disk": len(list((OUT / job).glob("*.jsonl.zst"))),
            "text_bytes": sum(s["text_bytes"] for s in mine),
            "repaired_docs": sum(s["repaired_docs"] for s in mine),
            "dropped": {k: v for k, v in total.items() if k != "emitted"},
            "quality_tier_histogram": dict(tiers), "out_dir": str(OUT / job),
            "elapsed_seconds": round(time.time() - started, 1), "finished_utc": now_utc(),
        }
        RECEIPTS.mkdir(parents=True, exist_ok=True)
        (RECEIPTS / f"{job}.extract.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({k: receipt[k] for k in ("job", "status", "docs_emitted", "text_bytes", "dropped",
                                                  "quality_tier_histogram")}, ensure_ascii=False), flush=True)
    print("THAI EXTRA ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
