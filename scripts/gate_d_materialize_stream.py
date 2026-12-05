"""Materialize one arm's lm_train token stream, once, and verify it.

The stream is the flat id sequence the language model consumes: each document
contributes `[BOS] + encode(document)`, in the frozen manifest order, with BOS =
`arm.vocab_size` (one id above the tokenizer's range, which is why the model is
configured with `vocab_size + 1`).

Verification is not optional.  The token count produced here must equal the
count the census measured for the same arm, or the stream and the model sizing
disagree and every downstream number is built on sand.  A mismatch is fatal.

Stored as uint16: the largest id is BOS = 16,384, which fits, and it halves the
stream to ~790 MB per arm.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(
    r"C:\Users\OS\3D Objects\Project Qode\Tokenizer-Project\CV-BPE-PQ\v2.6")))

from gate_d_builder_ladder import build_arm, ladder_prefix  # noqa: E402
from gate_d_corpus_loader import load_role, resolve_text  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", type=Path, required=True)
    ap.add_argument("--train-pack", type=Path, required=True)
    ap.add_argument("--census", type=Path, required=True)
    ap.add_argument("--arm", required=True, help="e.g. pq26|16384")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    census = json.loads(args.census.read_text(encoding="utf-8"))
    if args.arm not in census["per_arm"]:
        raise SystemExit(f"{args.arm} not in census; have {sorted(census['per_arm'])}")
    expect_tokens = census["per_arm"][args.arm]["train_tokens"]
    rung_mb = census["per_arm"][args.arm]["builder_rung_mb"]

    arm_name, vocab = args.arm.split("|")
    vocab = int(vocab)
    system = "bpe" if arm_name.startswith("bpe") else arm_name
    boost = arm_name.endswith("thaiboost")

    print("loading builder reservoir ...", flush=True)
    b_rows = load_role(args.partition / "gate_d_builder_v1.jsonl")
    prefix = ladder_prefix(b_rows, rung_mb)
    b_text = resolve_text(prefix)
    import pq253_construction as q25
    origins = [q25.Origin(r["domain"], b_text[r["document_id"]]) for r in prefix]

    print("building %s at rung %d MB ..." % (args.arm, rung_mb), flush=True)
    t0 = time.perf_counter()
    arm = build_arm(system, origins, vocab, thai_boost=boost)
    print("  built in %.0fs, realized V=%d" % (time.perf_counter() - t0,
                                               arm.vocab_size), flush=True)

    idx = json.loads(args.train_pack.with_suffix(".idx.json").read_text(
        encoding="utf-8"))
    blob = args.train_pack.with_suffix(".bin").read_bytes()
    if len(blob) != idx["bytes"]:
        raise SystemExit("packed blob disagrees with its index")

    bos = arm.vocab_size
    n_docs = len(idx["index"])
    total = expect_tokens + n_docs
    stream = np.empty(total, dtype=np.uint16)
    if bos > np.iinfo(np.uint16).max:
        raise SystemExit(f"BOS {bos} does not fit in uint16")

    print("encoding %d documents -> %d tokens ..." % (n_docs, total), flush=True)
    pos, encoded, t0 = 0, 0, time.perf_counter()
    doc_spans = []
    for n, e in enumerate(idx["index"], 1):
        data = blob[e["offset"]:e["offset"] + e["length"]]
        ids = arm.encode(data)
        need = pos + 1 + len(ids)
        if need > total:
            raise SystemExit(f"stream overflow at document {n}: token count "
                             f"exceeds the census figure {expect_tokens}")
        stream[pos] = bos
        stream[pos + 1:need] = np.asarray(ids, dtype=np.uint16)
        doc_spans.append((pos, need))
        pos = need
        encoded += len(ids)
        if n % 20000 == 0:
            print("   %7d/%d docs  %12d tokens  %.0fs"
                  % (n, n_docs, pos, time.perf_counter() - t0), flush=True)

    if encoded != expect_tokens:
        raise SystemExit(f"TOKEN COUNT MISMATCH: encoded {encoded}, census says "
                         f"{expect_tokens}. Stream and model sizing disagree.")
    if pos != total:
        raise SystemExit(f"stream underflow: filled {pos} of {total}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bin_path = args.out.with_suffix(".u16")
    stream.tofile(bin_path)
    h = hashlib.sha256()
    with bin_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    stream_sha = h.hexdigest()

    meta = {
        "artifact": "GATE_D_TOKEN_STREAM_V1",
        "arm": args.arm, "realized_V": arm.vocab_size, "bos_id": bos,
        "model_vocab_size": arm.vocab_size + 1,
        "builder_rung_mb": rung_mb,
        "documents": n_docs,
        "content_tokens": encoded,
        "bos_tokens": n_docs,
        "total_tokens": total,
        "census_train_tokens": expect_tokens,
        "census_matches": encoded == expect_tokens,
        "train_bytes": idx["bytes"],
        "dtype": "uint16",
        "stream_path": bin_path.name,
        "stream_sha256": stream_sha,
        "train_pack_manifest_sha256": idx["role_manifest_sha256"],
        "train_pack_blob_sha256": idx["blob_sha256"],
        "tokenizer_identity": arm.identity,
        "encode_seconds": round(time.perf_counter() - t0, 1),
    }
    args.out.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items()
                      if k != "tokenizer_identity"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
