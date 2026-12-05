#!/usr/bin/env python3
"""Recount every extracted source exactly and repair its receipt.

Why this exists: an earlier revision of ``extract_to_jsonl.py`` wrote
``text_bytes`` from the counters of *that invocation*. Re-running the extractor
over a finished source emits nothing, so the zero overwrote the real total, and
several receipts now claim their source holds no text at all. Corpus sizing
reads those receipts, so the error is silent and it points the wrong way --
sources look smaller than they are, which is the direction that makes a corpus
look insufficient when it is not.

The extractor is fixed. This repairs the receipts it already damaged, by
decompressing every shard and counting UTF-8 bytes of the ``text`` field. No
sampling, no extrapolation: the number that gets written is the number that is
there, because a receipt carrying an estimate is a receipt nobody can build on.

    python scripts/corpus_queue/backfill_extract_receipts.py [JOB ...]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import zstandard as zstd

EXTRACTED = Path(r"D:\PQode\M2Data\extracted")
RECEIPTS = Path(r"D:\PQode\M2Data\manifests\CORPUS_QUEUE_V1")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:,.1f} {unit}"
        n /= 1024.0
    return f"{n:,.1f} PB"


def count_job(directory: Path) -> tuple[int, int]:
    """Exact (text_bytes, documents) for one extracted source."""
    dctx = zstd.ZstdDecompressor()
    total = 0
    docs = 0
    for path in sorted(directory.glob("*.jsonl.zst")):
        with path.open("rb") as raw, dctx.stream_reader(raw) as stream:
            for line in io.TextIOWrapper(stream, encoding="utf-8", errors="replace"):
                line = line.strip()
                if not line:
                    continue
                try:
                    total += len(json.loads(line)["text"].encode("utf-8"))
                    docs += 1
                except (json.JSONDecodeError, KeyError):
                    continue
    return total, docs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", nargs="*", help="job ids; default = every extracted source")
    args = ap.parse_args()

    jobs = args.jobs or sorted(p.name for p in EXTRACTED.iterdir() if p.is_dir())
    grand_bytes = 0
    grand_docs = 0
    repaired = 0

    print(f"{'job':6}{'documents':>13}{'text bytes':>18}{'':>4}{'sidecar docs':>14}  receipt")
    for job in jobs:
        directory = EXTRACTED / job
        if not directory.is_dir():
            print(f"{job:6}  no extracted directory")
            continue
        started = time.time()
        text_bytes, docs = count_job(directory)
        sidecar_docs = sum(p.stat().st_size for p in directory.glob("*.q8"))
        grand_bytes += text_bytes
        grand_docs += docs

        receipt_path = RECEIPTS / f"{job}.extract.json"
        state = "no receipt"
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            before = receipt.get("text_bytes")
            receipt["text_bytes"] = text_bytes
            receipt["documents_on_disk"] = sidecar_docs or docs
            receipt["documents_counted"] = docs
            receipt["text_bytes_method"] = "exact recount of every shard"
            receipt["text_bytes_recounted_utc"] = (
                datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            )
            temporary = receipt_path.with_name(receipt_path.name + ".tmp")
            temporary.write_text(
                json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, receipt_path)
            state = "unchanged" if before == text_bytes else f"repaired (was {before:,})"
            repaired += state.startswith("repaired")

        mismatch = "" if (not sidecar_docs or sidecar_docs == docs) else "  <-- SIDECAR MISMATCH"
        print(f"{job:6}{docs:>13,}{text_bytes:>18,}{'':>4}{sidecar_docs:>14,}  "
              f"{state} [{time.time() - started:.0f}s]{mismatch}", flush=True)

    print(f"\nTOTAL {grand_docs:,} documents, {grand_bytes:,} bytes ({human(grand_bytes)}) of text")
    print(f"{repaired} receipt(s) repaired")
    return 0


if __name__ == "__main__":
    sys.exit(main())
