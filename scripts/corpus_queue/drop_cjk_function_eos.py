#!/usr/bin/env python3
r"""Drop FUNCTION_EOS_V2 functions that contain CJK text (Chinese docstrings, user 2026-10-03).

The scan found 771 of 32,000. A small model should never learn to slip into Chinese, so:
* anneal (J32): their doc hashes go to ``manifests/decontam/cjk_j32.deny.h64``, which the corpus
  builder drops like any other deny list (the extracted file itself is not changed);
* SFT: ``work/FUNCTION_EOS_V2/functions_nocjk.jsonl`` is written next to the original.
"""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_to_jsonl import hash64  # noqa: E402

D = Path("D:/PQode/M2Data")
REPO = Path(__file__).resolve().parents[2]
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def main() -> int:
    deny = bytearray()
    docs = 0
    for path in sorted((D / "extracted" / "J32").glob("*.jsonl.zst")):
        with path.open("rb") as fh:
            for line in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
                docs += 1
                text = json.loads(line)["text"]
                if CJK.search(text):
                    deny += hash64(text).to_bytes(8, "big")
    out = D / "manifests" / "decontam" / "cjk_j32.deny.h64"  # the builder's DENY_DIR
    out.write_bytes(bytes(deny))
    src = D / "work" / "FUNCTION_EOS_V2" / "functions.jsonl"
    kept = dropped = 0
    with src.with_name("functions_nocjk.jsonl").open("w", encoding="utf-8") as fo:
        for line in src.open(encoding="utf-8"):
            if CJK.search(line) or CJK.search(json.dumps(json.loads(line), ensure_ascii=False)):
                dropped += 1
            else:
                fo.write(line)
                kept += 1
    print(json.dumps({"j32_docs": docs, "j32_denied": len(deny) // 8, "sft_kept": kept, "sft_dropped": dropped}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
