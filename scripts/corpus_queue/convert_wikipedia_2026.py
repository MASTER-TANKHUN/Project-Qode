"""Convert the 2026 Wikipedia dumps (en 20260901, th) to extracted/ jsonl.zst shards.

    python scripts/corpus_queue/convert_wikipedia_2026.py th   -> extracted/J40
    python scripts/corpus_queue/convert_wikipedia_2026.py en   -> extracted/J39

Markup is stripped by THAI_WIKIPEDIA_TEXT_POLICY_V1 (data_pipeline/thai_wikipedia_text_policy.py,
mwparserfromhell), the same policy the Gate D Thai text went through, so both languages get one rule.
On top of the policy, three page-level rules:
  - only main-namespace, non-redirect, non-disambiguation pages;
  - the trailing link sections (References, External links, See also, ...) are cut before parsing;
  - the empty parentheses left where a pronunciation template was dropped are removed.

Output matches extract_to_jsonl.py: <name>.jsonl.zst + .h64 (hash64 per doc) + .q8 (tier per doc),
records {text, src, domain, lang, q, id}, text = "title\\n\\nbody" like J06.

Shards are cut by INPUT page count (SHARD_PAGES kept pages per shard), so a restart skips finished
shards without re-parsing them. Parsing runs in a process pool with bounded in-flight batches.
"""
from __future__ import annotations

import bz2
import collections
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import zstandard as zstd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_pipeline.thai_wikipedia_text_policy import policy_identity, to_plain_text  # noqa: E402
from extract_to_jsonl import hash64, normalize  # noqa: E402

RAW = Path("D:/PQode/M2Data/raw/wikipedia_2026")
OUT = Path("D:/PQode/M2Data/extracted")
LANGS = {
    "en": ("J39", RAW / "enwiki-latest-pages-articles.xml.bz2", "enwiki_20260901"),
    "th": ("J40", RAW / "thwiki-latest-pages-articles.xml.bz2", "thwiki_2026"),
    # 2026-10-29 anneal extra (user fallback (b)): Thai Wikibooks + Wikisource, same policy, main namespace only
    "thbooks": ("J49", Path("D:/PQode/M2Data/raw/anneal_extra_v1/thai_wiki/thwikibooks-latest-pages-articles.xml.bz2"),
                "thwikibooks_2026"),
    "thsource": ("J50", Path("D:/PQode/M2Data/raw/anneal_extra_v1/thai_wiki/thwikisource-latest-pages-articles.xml.bz2"),
                 "thwikisource_2026"),
}
TIER = 4
MIN_CHARS = 200
SHARD_PAGES = 100_000
BATCH = 64
MAX_INFLIGHT = 48
WORKERS = 10

TAIL_SECTIONS = (
    "references", "external links", "see also", "further reading", "notes", "notes and references",
    "bibliography", "sources", "citations", "footnotes", "works cited", "explanatory notes",
    "อ้างอิง", "แหล่งข้อมูลอื่น", "ดูเพิ่ม", "หนังสืออ่านเพิ่มเติม", "เชิงอรรถ", "บรรณานุกรม",
    "เอกสารอ้างอิง", "แหล่งอ้างอิง", "ดูเพิ่มเติม",
)
_TAIL = re.compile(r"^==\s*(?:" + "|".join(re.escape(s) for s in TAIL_SECTIONS) + r")\s*==\s*$",
                   re.IGNORECASE | re.MULTILINE)
_DISAMBIG = re.compile(r"\{\{\s*(?:disambiguation|disambig|dab|hndis|geodis|set index|surname|given name"
                       r"|แก้ความกำกวม)\b", re.IGNORECASE)
_EMPTY_PARENS = re.compile(r"\(\s*[;,]?\s*\)")
_LEAD_SEMI = re.compile(r"\(\s*[;,]\s*")


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def convert(batch: list[tuple[str, str, str]]) -> list[tuple[str, str] | None]:
    out = []
    for page_id, title, raw in batch:
        if _DISAMBIG.search(raw):
            out.append(None)
            continue
        m = _TAIL.search(raw)
        if m:
            raw = raw[:m.start()]
        body, _ = to_plain_text(raw)
        body = _LEAD_SEMI.sub("(", _EMPTY_PARENS.sub("", body))
        text = normalize(f"{title}\n\n{body}")
        out.append((page_id, text) if len(text) >= MIN_CHARS + len(title) else None)
    return out


def pages(dump: Path):
    """Yield (page_id, title, wikitext) for main-namespace non-redirect pages."""
    with bz2.open(dump, "rb") as stream:
        ctx = ET.iterparse(stream, events=("start", "end"))
        _, root = next(ctx)
        for event, elem in ctx:
            if event != "end" or local(elem.tag) != "page":
                continue
            ns = redirect = title = pid = text = None
            for child in elem:
                name = local(child.tag)
                if name == "ns":
                    ns = child.text
                elif name == "redirect":
                    redirect = True
                elif name == "title":
                    title = child.text
                elif name == "id":
                    pid = child.text
                elif name == "revision":
                    for sub in child:
                        if local(sub.tag) == "text":
                            text = sub.text
            root.clear()
            if ns == "0" and not redirect and title and text:
                yield pid, title, text


class Shard:
    def __init__(self, base: Path):
        self.base = base
        self.tmp = base.with_name(base.name + ".jsonl.zst.incomplete")
        self.fh = self.tmp.open("wb")
        self.writer = zstd.ZstdCompressor(level=6, threads=2).stream_writer(self.fh)
        self.hashes = bytearray()
        self.docs = 0
        self.chars = 0

    def write(self, record: dict) -> None:
        self.writer.write((json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        self.hashes += hash64(record["text"]).to_bytes(8, "big")
        self.docs += 1
        self.chars += len(record["text"])

    def close(self) -> None:
        self.writer.close()
        os.replace(self.tmp, self.base.with_suffix(".jsonl.zst"))
        self.base.with_suffix(".h64").write_bytes(bytes(self.hashes))
        self.base.with_suffix(".q8").write_bytes(bytes([TIER]) * self.docs)


def main() -> int:
    lang = sys.argv[1]
    job, dump, prefix = LANGS[lang]
    out_dir = OUT / job
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {p.name.split(".")[0] for p in out_dir.glob("*.jsonl.zst")}
    name = lambda i: f"{prefix}_{i:04d}"  # noqa: E731

    stats = collections.Counter()
    shard_stats: dict[str, dict] = {}
    shard: Shard | None = None
    inflight: collections.deque = collections.deque()
    t0 = time.time()

    def drain(limit: int) -> None:
        nonlocal shard
        while len(inflight) > limit:
            idx, res = inflight.popleft()
            if shard is None or shard.base.name != name(idx):
                if shard is not None:
                    finish(shard)
                shard = Shard(out_dir / name(idx))
            for item in res.get():
                if item is None:
                    stats["dropped"] += 1
                    continue
                pid, text = item
                shard.write({"text": text, "src": job, "domain": "encyclopedic", "lang": lang[:2],
                             "q": TIER, "id": f"{prefix}:{pid}"})
                stats["kept"] += 1

    def finish(s: Shard) -> None:
        s.close()
        shard_stats[s.base.name] = {"docs": s.docs, "chars": s.chars}
        print(f"[{time.time() - t0:7.0f}s] {s.base.name}: {s.docs:,} docs {s.chars / 1e6:,.1f}M chars | "
              f"pages {stats['pages']:,} kept {stats['kept']:,} dropped {stats['dropped']:,}", flush=True)

    with Pool(WORKERS) as pool:
        batch: list = []
        batch_idx = 0
        for n, page in enumerate(pages(dump)):
            idx = n // SHARD_PAGES
            stats["pages"] += 1
            if name(idx) in done:
                stats["skipped_done"] += 1
                continue
            if batch and idx != batch_idx:
                inflight.append((batch_idx, pool.apply_async(convert, (batch,))))
                batch = []
            batch_idx = idx
            batch.append(page)
            if len(batch) == BATCH:
                inflight.append((batch_idx, pool.apply_async(convert, (batch,))))
                batch = []
                drain(MAX_INFLIGHT)
        if batch:
            inflight.append((batch_idx, pool.apply_async(convert, (batch,))))
        drain(0)
        if shard is not None:
            finish(shard)

    report = {"job": job, "dump": str(dump), "policy": policy_identity(), "stats": dict(stats),
              "shards_this_run": shard_stats, "seconds": round(time.time() - t0)}
    (out_dir / f"_report_{prefix}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE", json.dumps(dict(stats)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
