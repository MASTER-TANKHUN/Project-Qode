#!/usr/bin/env python3
r"""J29: repo-level code documents for the 16K/32K long-context stage (plan §6, user 2026-10-02).

Files of one repository from J19G (already licence-gated and decontaminated) are concatenated
into one document, StarCoder2-style, so the model sees how files of a project refer to each other:

    <|repo_name|>owner/repo
    <|file_sep|>path/a.py
    ...source...
    <|file_sep|>path/b.py
    ...source...

The ``<|repo_name|>`` / ``<|file_sep|>`` spellings are encoded as the real specials 9 and 10: the
J29 component in corpus_mix_v2.yaml lists them under ``special_tokens``.

Eligible repos: at least ``MIN_FILES`` files and ``MIN_BYTES`` of code. Files are ordered by path.
A repo larger than ``MAX_BYTES`` is split into consecutive parts, each starting with the header.
Two passes keep memory flat: pass 1 counts files and bytes per repo; pass 2 spills eligible files
into 256 on-disk buckets by repo hash; pass 3 groups each bucket and writes the documents.
"""

from __future__ import annotations

import collections
import glob
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import OUT, RECEIPTS, hash64, now_utc  # noqa: E402

JOB = "J29"
SRC = OUT / "J19G"
MIN_FILES, MIN_BYTES, MAX_BYTES = 3, 64_000, 400_000
BUCKETS = 256


def records():
    for f in sorted(glob.glob(str(SRC / "*" / "*.jsonl.zst"))):
        with open(f, "rb") as fh:
            for line in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
                yield json.loads(line)


def split_header(text: str) -> tuple[str, str, str] | None:
    """'# owner/repo/path\\n\\nbody' -> (owner/repo, path, body)."""
    head, _, body = text.partition("\n")
    if not head.startswith("# "):
        return None
    parts = head[2:].split("/", 2)
    if len(parts) < 3:
        return None
    return parts[0] + "/" + parts[1], parts[2], body.lstrip("\n")


def main() -> int:
    started = time.time()
    out_dir = OUT / JOB
    tmp_dir = out_dir / "_buckets"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    count, size = collections.Counter(), collections.Counter()
    for r in records():
        h = split_header(r["text"])
        if h:
            count[h[0]] += 1
            size[h[0]] += len(h[2].encode("utf-8"))
    eligible = {k for k, n in count.items() if n >= MIN_FILES and size[k] >= MIN_BYTES}
    print(f"pass 1: {len(count):,} repos, {len(eligible):,} eligible", flush=True)

    sinks = [open(tmp_dir / f"{i:03d}.jsonl", "w", encoding="utf-8") for i in range(BUCKETS)]
    for r in records():
        h = split_header(r["text"])
        if not h or h[0] not in eligible:
            continue
        b = int(hashlib.blake2b(h[0].encode(), digest_size=2).hexdigest(), 16) % BUCKETS
        sinks[b].write(json.dumps({"repo": h[0], "path": h[1], "body": h[2], "lang": r.get("lang"),
                                   "q": r.get("q", 4), "license": r.get("license")}, ensure_ascii=False) + "\n")
    for s in sinks:
        s.close()
    print("pass 2: bucketed", flush=True)

    base = out_dir / "repo_level"
    hashes, tiers = bytearray(), bytearray()
    n_docs = n_bytes = 0
    langs = collections.Counter()
    tmp = base.with_name(base.name + ".jsonl.zst.incomplete")
    with tmp.open("wb") as fh, zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
        for i in range(BUCKETS):
            by_repo: dict[str, list[dict]] = collections.defaultdict(list)
            with open(tmp_dir / f"{i:03d}.jsonl", encoding="utf-8") as src:
                for line in src:
                    rec = json.loads(line)
                    by_repo[rec["repo"]].append(rec)
            for repo in sorted(by_repo):
                files = sorted(by_repo[repo], key=lambda r: r["path"])
                lic = collections.Counter(f["license"] for f in files).most_common(1)[0][0]
                q = sum(f["q"] for f in files) / len(files)
                lang = collections.Counter(f["lang"] for f in files).most_common(1)[0][0]
                parts, cur, cur_bytes = [], [], 0
                for f in files:
                    piece = f"<|file_sep|>{f['path']}\n{f['body'].rstrip()}\n"
                    if cur and cur_bytes + len(piece.encode("utf-8")) > MAX_BYTES:
                        parts.append(cur)
                        cur, cur_bytes = [], 0
                    cur.append(piece)
                    cur_bytes += len(piece.encode("utf-8"))
                if cur:
                    parts.append(cur)
                for part in parts:
                    text = f"<|repo_name|>{repo}\n" + "".join(part)
                    tier = 5 if q >= 4.5 else 4
                    rec = {"text": text, "src": JOB, "domain": "code", "lang": lang, "q": tier,
                           "repo": repo, "files": len(part), "license": lic}
                    w.write((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                    hashes += hash64(text).to_bytes(8, "big")
                    tiers.append(tier)
                    n_docs += 1
                    n_bytes += len(text.encode("utf-8"))
                    langs[lang] += 1
            (tmp_dir / f"{i:03d}.jsonl").unlink()
    tmp.replace(base.with_suffix(".jsonl.zst"))
    base.with_suffix(".h64").write_bytes(bytes(hashes))
    base.with_suffix(".q8").write_bytes(bytes(tiers))
    tmp_dir.rmdir()
    receipt = {"job": JOB, "status": "PASS" if n_docs else "EMPTY", "domain": "code", "lang": "code",
               "docs_emitted": n_docs, "documents_on_disk": n_docs, "files_on_disk": 1, "text_bytes": n_bytes,
               "eligible_repos": len(eligible), "rule": {"min_files": MIN_FILES, "min_bytes": MIN_BYTES,
                                                          "max_bytes_per_doc": MAX_BYTES},
               "languages": dict(langs.most_common()), "source": str(SRC),
               "quality_tier_histogram": {str(t): tiers.count(t) for t in (4, 5)},
               "elapsed_seconds": round(time.time() - started, 1), "finished_utc": now_utc()}
    (RECEIPTS / f"{JOB}.extract.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
