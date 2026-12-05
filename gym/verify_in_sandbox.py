"""Verify KodCode references INSIDE the Docker sandbox (no network, one mounted folder, non-root).

    docker run --rm --network none ... pqode-sandbox python -u /code/gym/verify_in_sandbox.py \
        /work/pending.jsonl /work/verified.jsonl --workers 14

Resumable: rows already in the output file are skipped. Each result is flushed as soon as it arrives.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "corpus_queue"))

import mutate_pqrh  # noqa: E402,F401  -- import here so a missing module fails loudly, not as 280k "runner_exception" rows
from gym.convert_kodcode import verify  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pending", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    done = set()
    if args.out.exists():
        with open(args.out, encoding="utf-8") as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["qid"])
                except (json.JSONDecodeError, KeyError):
                    pass  # a line cut off by a crash
    with open(args.pending, encoding="utf-8") as fh:
        rows = [r for r in map(json.loads, fh) if r["question_id"] not in done]
    log(f"{len(done):,} already verified, {len(rows):,} to go")
    start = time.time()
    with open(args.out, "a", encoding="utf-8") as out, Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(verify, rows, chunksize=16), 1):
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            if i % 5000 == 0 or i == len(rows):
                rate = i / (time.time() - start)
                log(f"verify {i:,}/{len(rows):,}  ({rate:.0f}/s, ~{(len(rows) - i) / rate / 60:.0f} min left)")
    print("SANDBOX_VERIFY_DONE", flush=True)


if __name__ == "__main__":
    main()
