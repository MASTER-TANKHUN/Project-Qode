#!/usr/bin/env python3
"""Build ChatML SFT shards (tokens + loss mask) for p138m post-training.

    python scripts/build_sft_shards.py --out D:/PQode/M2Data/work/SFT_p138m_2048

Framing per conversation, matching the pretrain "BOS+doc+EOS" shards:

    <|bos|> <|im_start|>user\\n ... <|im_end|>\\n <|im_start|>assistant\\n ... <|im_end|>\\n <|eos|>

Only assistant content and its closing <|im_end|> carry loss, so the model learns
to answer and to stop, not to imitate the user. Conversations are packed whole
into 2048-token rows (padded with <|pad|>, mask 0); one that does not fit is
dropped rather than split, so no row trains an answer whose question it cannot see.

A slice of pretrain rows (mask all ones) is mixed back in so the base model's
knowledge is not overwritten by a few hundred million chat tokens.

Licences: smol-smoltalk Apache-2.0; scb_mt_enth_2020 CC-BY-SA-4.0;
WangchanThaiInstruct per-row cc-by-nc-4.0 / cc-by-sa-4.0 -- all rows are used by
the user's decision (2026-10-01), so a model trained on this output is
non-commercial.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from train.shards import Shard, ShardSet, write_shard  # noqa: E402
from train.tokenizer_qtok import load_tokenizer_for_id  # noqa: E402

RAW = Path("D:/PQode/M2Data/sft_raw")
PRETRAIN = Path("D:/PQode/M2Data/work/M2_SHARDS_p138m_2048")
SEQ = 2048
ROWS_PER_SHARD = 32000
IM_START, IM_END, BOS, EOS, PAD = 11, 12, 1, 2, 3

TO_TH = [
    "Translate to Thai:\n{src}",
    "แปลเป็นภาษาไทย:\n{src}",
    "Translate the following English text into Thai.\n\n{src}",
    "ช่วยแปลประโยคนี้เป็นภาษาไทยหน่อย\n{src}",
]
TO_EN = [
    "Translate to English:\n{src}",
    "แปลเป็นภาษาอังกฤษ:\n{src}",
    "Translate the following Thai text into English.\n\n{src}",
    "ช่วยแปลประโยคนี้เป็นภาษาอังกฤษหน่อย\n{src}",
]


def read(pattern: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(glob.glob(pattern)):
        rows.extend(pq.read_table(path).to_pylist())
    if not rows:
        raise SystemExit(f"no rows for {pattern}")
    return rows


def smoltalk() -> list[list[tuple[str, str]]]:
    convs = []
    for row in read(str(RAW / "smol-smoltalk/data/train-*.parquet")):
        msgs = [(m["role"], m["content"]) for m in row["messages"] if m["content"]]
        if any(role == "assistant" for role, _ in msgs):
            convs.append(msgs)
    return convs


def wangchan() -> list[list[tuple[str, str]]]:
    convs = []
    for row in read(str(RAW / "WangchanThaiInstruct/data/train-*.parquet")):
        user = row["Instruction"] or ""
        if row.get("Input"):
            user = f"{user}\n\n{row['Input']}"
        if user.strip() and (row["Output"] or "").strip():
            convs.append([("user", user.strip()), ("assistant", row["Output"].strip())])
    return convs


def translation(n: int, rng: random.Random) -> list[list[tuple[str, str]]]:
    rows = read(str(RAW / "scb_mt_enth_2020/enth/train/*.parquet"))
    rng.shuffle(rows)
    convs = []
    for row in rows:
        en, th = row["translation"]["en"].strip(), row["translation"]["th"].strip()
        if not (8 <= len(en) <= 1200 and 4 <= len(th) <= 1200):
            continue
        if rng.random() < 0.5:
            convs.append([("user", rng.choice(TO_TH).format(src=en)), ("assistant", th)])
        else:
            convs.append([("user", rng.choice(TO_EN).format(src=th)), ("assistant", en)])
        if len(convs) >= n:
            break
    return convs


def encode(tok, conv: list[tuple[str, str]]) -> tuple[list[int], list[int]]:
    ids, mask = [BOS], [0]
    for role, text in conv:
        head = [IM_START, *tok.encode(f"{role}\n")]
        body = tok.encode(text)
        tail = [IM_END, *tok.encode("\n")]
        learn = 1 if role == "assistant" else 0
        ids += head + body + tail
        mask += [0] * len(head) + [learn] * len(body) + [learn] + [0] * (len(tail) - 1)
    ids.append(EOS)
    mask.append(0)
    return ids, mask


def pack(encoded: list[tuple[list[int], list[int]]]):
    rows, masks = [], []
    cur_ids: list[int] = []
    cur_mask: list[int] = []
    dropped = 0
    for ids, mask in encoded:
        if len(ids) > SEQ:
            dropped += 1
            continue
        if len(cur_ids) + len(ids) > SEQ:
            pad = SEQ - len(cur_ids)
            rows.append(cur_ids + [PAD] * pad)
            masks.append(cur_mask + [0] * pad)
            cur_ids, cur_mask = [], []
        cur_ids += ids
        cur_mask += mask
    if cur_ids:
        pad = SEQ - len(cur_ids)
        rows.append(cur_ids + [PAD] * pad)
        masks.append(cur_mask + [0] * pad)
    return rows, masks, dropped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--translation-pairs", type=int, default=200_000)
    ap.add_argument("--thai-repeat", type=int, default=2, help="WangchanThaiInstruct epochs")
    ap.add_argument("--replay-fraction", type=float, default=0.15,
                    help="pretrain rows as a fraction of all train rows")
    ap.add_argument("--val-fraction", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=None, help="per-source cap (smoke)")
    ap.add_argument("--seed", type=int, default=20261001)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tok = load_tokenizer_for_id("QTok-16k")
    assert tok.special_tokens["<|im_start|>"] == IM_START and tok.special_tokens["<|im_end|>"] == IM_END

    sources = {
        "smoltalk": smoltalk(),
        "wangchan": wangchan(),
        "translation": translation(args.translation_pairs, rng),
    }
    train, val, receipt = [], [], {"sources": {}}
    for name, convs in sources.items():
        rng.shuffle(convs)
        if args.limit:
            convs = convs[: args.limit]
        n_val = max(1, int(len(convs) * args.val_fraction))
        enc_val = [encode(tok, c) for c in convs[:n_val]]
        enc_train = [encode(tok, c) for c in convs[n_val:]]
        repeat = args.thai_repeat if name == "wangchan" else 1
        val += enc_val
        train += enc_train * repeat
        receipt["sources"][name] = {
            "conversations": len(convs), "val": n_val, "repeat": repeat,
            "train_tokens": sum(len(i) for i, _ in enc_train) * repeat,
            "train_supervised": sum(sum(m) for _, m in enc_train) * repeat,
        }
        print(name, receipt["sources"][name], flush=True)

    rng.shuffle(train)
    rows, masks, dropped = pack(train)
    vrows, vmasks, vdropped = pack(val)

    # Pretrain replay: whole rows from the p138m pretrain shards, every token supervised.
    pre = ShardSet.from_dir(PRETRAIN, split="train")
    n_replay = int(len(rows) * args.replay_fraction / (1 - args.replay_fraction))
    pick = rng.sample(range(len(pre)), n_replay)
    rows += [pre[i].tolist() for i in pick]
    masks += [[1] * SEQ for _ in pick]
    order = list(range(len(rows)))
    rng.shuffle(order)
    rows = [rows[i] for i in order]
    masks = [masks[i] for i in order]

    args.out.mkdir(parents=True, exist_ok=True)
    common = dict(
        sequence_length=SEQ, vocab_size=16384, tokenizer_id="QTok-16k", tokenizer_revision="V2",
        tokenizer_artifact_sha256=Shard(next(PRETRAIN.glob("train_0000.json")).with_suffix("")).header.tokenizer_artifact_sha256,
        pack_config={"framing": "BOS+ChatML+EOS", "loss": "assistant+im_end", "replay_fraction": args.replay_fraction,
                     "seed": args.seed, "profile": "p138m_sft_v1"},
    )
    for k in range(0, len(rows), ROWS_PER_SHARD):
        write_shard(rows[k:k + ROWS_PER_SHARD], args.out / f"train_{k // ROWS_PER_SHARD:04d}",
                    split="train", loss_masks=masks[k:k + ROWS_PER_SHARD], **common)
    write_shard(vrows, args.out / "validation_chat", split="validation", loss_masks=vmasks, **common)

    receipt.update({
        "train_rows": len(rows), "replay_rows": n_replay, "val_rows": len(vrows),
        "train_tokens": len(rows) * SEQ,
        "train_supervised_tokens": int(sum(sum(m) for m in masks)),
        "dropped_too_long": dropped, "val_dropped_too_long": vdropped,
        "licence": "NON-COMMERCIAL: includes WangchanThaiInstruct cc-by-nc-4.0 rows",
    })
    (args.out / "BUILD_RECEIPT.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in receipt.items() if k != "sources"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
