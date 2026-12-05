#!/usr/bin/env python3
r"""Deny-list Thai PDF documents broken by the sara-am font bug (า extracted as ำ: "ควำม", "กำร", "งำน", "ทำง").

Measured 2026-10-29: 1-3% of J20 docs per tier, 0.3-1% of J51/J52. A doc is dropped when the broken spellings
are >= 20% of (broken + correct) over those four common words and there are >= 10 of them. Hashes come from each
file's ``.h64`` sidecar, so they match what the builder loads. Output: ``thai_pdf_garble.deny.h64``.

    python scripts/corpus_queue/deny_thai_pdf_garble.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import zstandard as zstd

EXTRACTED = Path("D:/PQode/M2Data/extracted")
DENY_DIR = Path("D:/PQode/M2Data/manifests/decontam")
JOBS = ("J20", "J51", "J52")
BROKEN = re.compile(r"ควำม|กำร|งำน|ทำง")
GOOD = re.compile(r"ความ|การ|งาน|ทาง")


def garbled(text: str) -> bool:
    b, g = len(BROKEN.findall(text)), len(GOOD.findall(text))
    return b + g >= 10 and b / (b + g) >= 0.2


def main() -> int:
    deny: set[int] = set()
    for job in JOBS:
        docs = hits = 0
        for zst in sorted((EXTRACTED / job).glob("*.jsonl.zst")):
            hashes = (zst.parent / zst.name.replace(".jsonl.zst", ".h64")).read_bytes()
            i = 0
            with zst.open("rb") as fh:
                reader = zstd.ZstdDecompressor().stream_reader(fh)
                buf = b""
                while chunk := reader.read(1 << 24):
                    buf += chunk
                    *lines, buf = buf.split(b"\n")
                    for line in lines:
                        if garbled(json.loads(line)["text"]):
                            deny.add(int.from_bytes(hashes[8 * i:8 * i + 8], "big"))
                            hits += 1
                        i += 1
            assert not buf.strip() and 8 * i == len(hashes), (zst, i, len(hashes))
            docs += i
        print(f"{job}: {hits:,} of {docs:,} docs garbled ({100 * hits / max(docs, 1):.2f}%)", flush=True)
    (DENY_DIR / "thai_pdf_garble.deny.h64").write_bytes(b"".join(h.to_bytes(8, "big") for h in sorted(deny)))
    print(f"wrote {len(deny):,} hashes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
