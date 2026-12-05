#!/usr/bin/env python3
"""Re-row packed shards at a shorter context length, without re-tokenizing.

Arm A4 varies context length and nothing else. The honest way to do that is to
feed the *same tokens in the same order* through a different row length, which
is exactly what this does: a 2048-token row becomes two 1024-token rows, and the
token stream is byte-identical.

The alternative — a second tokenization pass over the corpus — would be slower
and would not even be equivalent, because packing decisions (which document
lands at which row boundary) would differ. Then A4 would vary context *and* the
packing, and the arm would answer neither question.

The divisibility requirement is enforced rather than rounded: a source length
that does not divide leaves a tail, and dropping it silently would make A4 train
on marginally different tokens than A1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from train.shards import Shard, write_shard  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    headers = sorted(p for p in args.src.glob(f"{args.split}_*.json"))
    if not headers:
        print(f"FATAL: no {args.split}_*.json under {args.src}", file=sys.stderr)
        return 2
    args.dst.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    for header_path in headers:
        shard = Shard(header_path.with_suffix(""))
        head = shard.header
        if head.sequence_length % args.context:
            print(f"FATAL: {head.sequence_length} is not divisible by {args.context}; "
                  f"a remainder would silently change which tokens A4 sees", file=sys.stderr)
            return 3
        factor = head.sequence_length // args.context

        data = np.asarray(shard._data)  # (n, seq_len); read-only memmap view
        rows = data.reshape(-1, args.context)
        out = args.dst / header_path.stem
        write_shard(
            rows.tolist(), out,
            split=args.split, sequence_length=args.context, vocab_size=head.vocab_size,
            tokenizer_id=head.tokenizer_id, tokenizer_revision=head.tokenizer_revision,
            tokenizer_artifact_sha256=head.tokenizer_artifact_sha256,
            pack_config={
                **(head.pack_config or {}),
                "repacked_from": header_path.stem,
                "repacked_from_context": head.sequence_length,
                "repack_factor": factor,
                "note": "same tokens, same order, shorter rows; for the context arm",
            },
        )
        shard.close()
        total_rows += len(rows)
        print(f"  {header_path.stem}: {data.shape[0]:,} x {head.sequence_length} "
              f"-> {len(rows):,} x {args.context}", flush=True)

    print(f"repacked {len(headers)} shards -> {total_rows:,} rows of {args.context} at {args.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
