#!/usr/bin/env python3
r"""Shards for the p138m "does our data help?" proof (user, 2026-10-03). Three arms, equal tokens:

* A ``PROOF_A``: rows drawn from the p138m pretrain shards (the control: same tokens, generic data).
* B ``PROOF_B``: our anneal corpus -- J32 function EOS, J35 code explained, J41 hand code, J42 bug-fix
  repairs, topped up with J33 StackExchange QA -- plus 15% pretrain replay. Documents are framed
  BOS+doc+EOS and stream-packed into rows, every token supervised, like the pretrain shards.
* C ``PROOF_C``: the SFT set ``sft_v1/train.jsonl`` (chat_format.encode_conversation; completion rows
  as prompt -> completion + EOS), whole conversations first-fit packed into rows (too long = dropped),
  plus 15% pretrain replay. Trained from the B checkpoint.

Every document hash on any ``manifests/decontam/*.deny.h64`` list is skipped (benchmarks, CJK).

    python scripts/build_proof_shards.py --tokens 20e6
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import zstandard as zstd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts"), str(REPO / "scripts" / "corpus_queue")]
from build_sft_shards import pack  # noqa: E402
from extract_to_jsonl import hash64  # noqa: E402
from train.anneal_render import SPECIALS  # noqa: E402
from train.chat_format import encode_conversation  # noqa: E402
from train.shards import Shard, ShardSet, write_shard  # noqa: E402
from train.tokenizer_qtok import load_qtok  # noqa: E402

D = Path("D:/PQode/M2Data")
PRETRAIN = D / "work/M2_SHARDS_p138m_2048"
SEQ = 2048
BOS, EOS = 1, 2
REPLAY = 0.15
#: share of the non-replay tokens and the epoch cap per source; J33 fills whatever is left
B_SOURCES = (("J32", 0.25, 2), ("J35", 0.30, 3), ("J41", 0.05, 2), ("J42", 0.15, 2), ("J33", 1.00, 1))


def deny_set() -> set[int]:
    out = set()
    for f in (D / "manifests/decontam").glob("*.deny.h64"):
        b = f.read_bytes()
        out.update(int.from_bytes(b[i:i + 8], "big") for i in range(0, len(b), 8))
    return out


def docs(job: str):
    for path in sorted((D / "extracted" / job).glob("*.jsonl.zst")):
        with path.open("rb") as fh:
            for line in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
                yield json.loads(line)["text"]


def encode_doc(tok, text: str) -> list[int]:
    special = {s for s in SPECIALS if s in text}
    return [BOS, *tok.encoding.encode(text, allowed_special=special, disallowed_special=()), EOS]


def common_meta(profile: str) -> dict:
    sha = Shard(next(PRETRAIN.glob("train_0000.json")).with_suffix("")).header.tokenizer_artifact_sha256
    return dict(sequence_length=SEQ, vocab_size=16384, tokenizer_id="QTok-16k", tokenizer_revision="V2",
                tokenizer_artifact_sha256=sha, pack_config={"profile": profile, "seq": SEQ})


def write(out: Path, rows, masks, profile: str, receipt: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    order = list(range(len(rows)))
    random.Random(7).shuffle(order)
    rows = [rows[i] for i in order]
    masks = [masks[i] for i in order]
    for k in range(0, len(rows), 32000):
        write_shard(rows[k:k + 32000], out / f"train_{k // 32000:04d}", split="train",
                    loss_masks=masks[k:k + 32000], **common_meta(profile))
    receipt.update(rows=len(rows), tokens=len(rows) * SEQ, supervised=int(sum(int(m.sum()) for m in masks)))
    (out / "BUILD_RECEIPT.json").write_text(json.dumps(receipt, indent=1), encoding="utf-8")
    print(out.name, json.dumps(receipt), flush=True)


def replay_rows(n: int, rng: random.Random, pre: ShardSet):
    pick = rng.sample(range(len(pre)), n)
    return [pre[i].astype(np.uint16) for i in pick], [np.ones(SEQ, dtype=np.uint8) for _ in pick]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=float, default=20e6)
    ap.add_argument("--seed", type=int, default=20261003)
    ap.add_argument("--c-only", default=None, metavar="NAME",
                    help="rebuild only the SFT arm into work/NAME (e.g. PROOF_C2 after sft_v1 grew)")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tok = load_qtok()
    deny = deny_set()
    pre = ShardSet.from_dir(PRETRAIN, split="train")
    n_rows = int(args.tokens // SEQ)
    if args.c_only:
        build_c(tok, rng, pre, D / "work" / args.c_only)
        return 0

    # ---- B: anneal docs, stream-packed ----
    budget = int(n_rows * (1 - REPLAY)) * SEQ
    stream: list[int] = []
    used, denied = {}, 0
    for job, share, epochs in B_SOURCES:
        want = budget - len(stream) if job == "J33" else int(budget * share)
        got = 0
        for _ in range(epochs):
            for text in docs(job):
                if hash64(text) in deny:
                    denied += 1
                    continue
                ids = encode_doc(tok, text)
                stream += ids
                got += len(ids)
                if got >= want:
                    break
            if got >= want:
                break
        used[job] = got
    k = len(stream) // SEQ
    rows = [np.asarray(stream[i * SEQ:(i + 1) * SEQ], dtype=np.uint16) for i in range(min(k, budget // SEQ))]
    masks = [np.ones(SEQ, dtype=np.uint8) for _ in rows]
    r_rows, r_masks = replay_rows(n_rows - len(rows), rng, pre)
    write(D / "work/PROOF_B", rows + r_rows, masks + r_masks, "proof_b_anneal",
          {"source_tokens": used, "denied_docs": denied, "replay_rows": len(r_rows)})

    # ---- A: control, pretrain rows only ----
    a_rows, a_masks = replay_rows(n_rows, rng, pre)
    write(D / "work/PROOF_A", a_rows, a_masks, "proof_a_control", {"replay_rows": n_rows})
    build_c(tok, rng, pre, D / "work/PROOF_C")
    print("PROOF SHARDS DONE")
    return 0


def build_c(tok, rng: random.Random, pre: ShardSet, out: Path) -> None:
    """C: SFT conversations, first-fit packed, plus pretrain replay."""
    encoded = []
    for line in (D / "sft_v1/train.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["format"] == "chat":
            ids, mask = encode_conversation(tok, r["messages"], effort=r.get("effort", "auto"))
        else:
            p, c = tok.encode(r["prompt"]), tok.encode(r["completion"])
            ids, mask = [BOS, *p, *c, EOS], [0] * (1 + len(p)) + [1] * (len(c) + 1)
        encoded.append((np.asarray(ids, dtype=np.uint16), np.asarray(mask, dtype=np.uint8)))
    rng.shuffle(encoded)
    c_rows, c_masks, dropped = pack(encoded)
    n_rep = int(len(c_rows) * REPLAY / (1 - REPLAY))
    r_rows, r_masks = replay_rows(n_rep, rng, pre)
    write(out, c_rows + r_rows, c_masks + r_masks, "proof_c_sft",
          {"conversations": len(encoded), "dropped_too_long": dropped, "replay_rows": n_rep})


if __name__ == "__main__":
    sys.exit(main())
