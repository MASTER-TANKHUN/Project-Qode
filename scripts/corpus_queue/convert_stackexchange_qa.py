#!/usr/bin/env python3
r"""J12 Stack Exchange (Dolma) -> question/answer anneal documents (job J33).

Anneal converter 2 in P676M_PLAN §5b. The raw Dolma record is
``title\nquestion\n\npost\n\npost...`` with ``metadata.sort == "votes"``, so the
first block after the question is the highest-voted post. There are no scores
in the text, so the selection is structural:

* skip meta sites and non-English sites;
* take the question block and the first post only (the top-voted answer);
* keep the pair only if the answer is long enough, is not a "+1"/@reply style
  comment, is not mostly a link, and the text is mostly Latin-script;
* on STEM/tech sites the answer must also carry code, math or numbers;
* exact dedup on the question text.

Known limits: Dolma joins posts with a blank line, so an answer that itself
contains a blank line is cut at it. ``include_comments`` is set on the source,
so a long comment can occasionally pass as the "answer". Near-dedup and the
benchmark decontam gate run later, over every anneal source (§5b step 7).

Half the kept pairs (by question hash) are rendered as plain Question/Answer
documents and half in the PQode1 chat layout (train/anneal_render.py). The
chat rows contain special-token spellings, so the corpus_mix_v2.yaml component
for J33 must list ``anneal_render.SPECIALS`` under ``special_tokens``.

    python scripts/corpus_queue/convert_stackexchange_qa.py --max-mb 300
    python scripts/corpus_queue/convert_stackexchange_qa.py --limit 2000 --dry-run
"""

from __future__ import annotations

import argparse
import ast
import collections
import gzip
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterator

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import OUT, RECEIPTS, hash64, license_ok, normalize, now_utc  # noqa: E402
from train.anneal_render import contains_special_spelling, render_chat, render_qa_plain  # noqa: E402

RAW = Path(r"D:\PQode\M2Data\raw\J12")
JOB, NAME = "J33", "stackexchange_qa"
TIER = 3   # Stack Exchange is tier 3 in the plan; the anneal profile admits it by name

NON_ENGLISH_PREFIXES = ("pt.", "es.", "ru.", "ja.")
STEM_SITES = {
    "math", "mathoverflow", "stats", "physics", "chemistry", "biology", "cs", "cstheory",
    "softwareengineering", "codereview", "unix", "superuser", "askubuntu", "serverfault", "dba",
    "datascience", "ai", "electronics", "engineering", "ethereum", "blender", "3dprinting",
    "gamedev", "security", "networkengineering", "computergraphics", "scicomp", "quant",
    "economics", "astronomy", "earthscience", "robotics", "sitecore", "tex", "gis",
}

MIN_QUESTION_CHARS = 80
MIN_ANSWER_CHARS = 300
MIN_LATIN_SHARE = 0.85
SIGNAL = re.compile(r"```|^ {4}\S|\$[^$]+\$|\\\(|\d", re.M)
URL = re.compile(r"https?://\S+")


def records() -> Iterator[dict[str, Any]]:
    for path in sorted(RAW.glob("stackexchange-dolma-*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)


def metadata(rec: dict[str, Any]) -> dict[str, Any]:
    meta = rec.get("metadata") or {}
    # Older shards store the dict as its Python repr rather than JSON.
    return ast.literal_eval(meta) if isinstance(meta, str) else meta


def site_name(site: str) -> str:
    return site.split(".stackexchange.com")[0].split(".stackoverflow.com")[0]


def site_ok(site: str) -> str | None:
    """None when usable, otherwise the drop reason."""
    if not site:
        return "no_site"
    if ".meta." in site or site.startswith("meta."):
        return "meta_site"
    if site.startswith(NON_ENGLISH_PREFIXES):
        return "non_english_site"
    return None


def se_license_ok(value: Any) -> bool:
    """Dolma spells the licence out ("Creative Commons - Attribution Share-Alike - <url>"), which
    the shared ``license_ok`` prefix match does not recognise, so CC BY / BY-SA is matched here."""
    if license_ok(value):
        return True
    text = str(value or "").lower()
    return ("creative commons" in text and "attribution" in text
            and "noncommercial" not in text and "non-commercial" not in text and "noderiv" not in text)


def latin_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isascii() for c in letters) / len(letters)


def split_pair(text: str) -> tuple[str, str, str] | None:
    blocks = text.split("\n\n")
    if len(blocks) < 2:
        return None
    title, _, body = blocks[0].partition("\n")
    return title.strip(), body.strip(), blocks[1].strip()


def answer_problem(answer: str, stem: bool) -> str | None:
    if len(answer) < MIN_ANSWER_CHARS:
        return "answer_short"
    if answer.startswith(("+1", "@")):
        return "comment_like"
    if len(URL.sub("", answer)) < 0.6 * len(answer):
        return "mostly_links"
    if stem and not SIGNAL.search(answer):
        return "stem_without_signal"
    return None


def convert(rec: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    """Returns (drop_reason, row)."""
    meta = metadata(rec)
    site = str(meta.get("site") or "")
    reason = site_ok(site)
    if reason:
        return reason, None
    if not se_license_ok(meta.get("license")):
        return "license", None
    pair = split_pair(normalize(rec["text"]))
    if pair is None:
        return "no_answer", None
    title, body, answer = pair
    if len(title) + len(body) < MIN_QUESTION_CHARS:
        return "question_short", None
    reason = answer_problem(answer, site_name(site) in STEM_SITES)
    if reason:
        return reason, None
    if latin_share(title + body + answer) < MIN_LATIN_SHARE:
        return "not_english", None
    if contains_special_spelling(title + body + answer):
        return "special_spelling", None

    question = f"{title}\n\n{body}" if body else title
    key = hash64(question)
    if key % 2 == 0:
        text = render_qa_plain(body or title, answer, title=title if body else None)
        style = "plain"
    else:
        text = render_chat([{"role": "user", "content": question},
                            {"role": "assistant", "content": answer}], effort="low")
        style = "chat"
    row = {"text": text, "src": JOB, "domain": "qa", "lang": "en", "q": TIER,
           "site": site, "style": style, "url": meta.get("url"), "qhash": key}
    return None, row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-mb", type=float, default=300.0, help="stop after this many MB of output text")
    # The raw shards are sorted by site, so a size cap alone would fill up on the first few
    # sites. A hash-based sample and a per-site cap spread the output over the whole dump.
    ap.add_argument("--sample", type=float, default=0.15, help="keep this share of eligible pairs (by question hash)")
    ap.add_argument("--max-per-site", type=int, default=12000)
    ap.add_argument("--limit", type=int, default=None, help="read at most N source records")
    ap.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    args = ap.parse_args()

    out_dir = OUT / JOB
    base = out_dir / NAME
    drops: collections.Counter[str] = collections.Counter()
    kept_sites: collections.Counter[str] = collections.Counter()
    styles: collections.Counter[str] = collections.Counter()
    seen: set[int] = set()
    hashes, tiers = bytearray(), bytearray()
    n_in = n_out = n_bytes = 0

    writer = None
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        handle = base.with_suffix(".jsonl.zst").open("wb")
        writer = zstd.ZstdCompressor(level=6).stream_writer(handle)

    try:
        for rec in records():
            if args.limit is not None and n_in >= args.limit:
                break
            n_in += 1
            reason, row = convert(rec)
            if row is not None and row["qhash"] in seen:
                reason, row = "duplicate_question", None
            if row is not None and (row["qhash"] % 10_000) >= args.sample * 10_000:
                reason, row = "not_sampled", None
            if row is not None and kept_sites[row["site"]] >= args.max_per_site:
                reason, row = "site_cap", None
            if row is None:
                drops[reason or "unknown"] += 1
                continue
            seen.add(row.pop("qhash"))
            kept_sites[row["site"]] += 1
            styles[row["style"]] += 1
            n_out += 1
            n_bytes += len(row["text"].encode("utf-8"))
            if writer is not None:
                writer.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                hashes += hash64(row["text"]).to_bytes(8, "big")
                tiers.append(TIER)
            if n_bytes >= args.max_mb * 1e6:
                break
    finally:
        if writer is not None:
            writer.close()

    summary = {
        "job": JOB, "status": "PASS", "source": str(RAW), "records_read": n_in, "docs_emitted": n_out,
        "documents_on_disk": 0 if args.dry_run else n_out, "files_on_disk": 0 if args.dry_run else 1,
        "text_bytes": n_bytes, "quality_tier_histogram": {str(TIER): n_out},
        "styles": dict(styles), "drops": dict(drops.most_common()),
        "top_sites": dict(kept_sites.most_common(40)), "dry_run": args.dry_run,
        "finished_utc": now_utc(),
    }
    if not args.dry_run:
        base.with_suffix(".h64").write_bytes(bytes(hashes))
        base.with_suffix(".q8").write_bytes(bytes(tiers))
        (RECEIPTS / f"{JOB}.extract.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
