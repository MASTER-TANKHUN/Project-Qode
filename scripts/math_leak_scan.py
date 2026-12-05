#!/usr/bin/env python3
r"""Do the math test problems occur in the shards the model actually trained on?

Scans token ids, not source files, so it also covers anything the per-source deny lists missed.
An item is flagged when any 16-token window of its problem text occurs in a shard. The first and last token of
a problem are dropped because their ids depend on the neighbouring text. A slice cut from a shard is added as a
positive control and must be found. Output: work/math/leak_scan.json. No GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from eval_math import load_gsm, load_math  # noqa: E402
from train.tokenizer_qtok import load_tokenizer_for_id  # noqa: E402

WORK = Path("D:/PQode/M2Data/work")
SHARDS = ["M2_SHARDS_p676m_4k_v2", "M2_SHARDS_p676m_lc16k_v2", "M2_SHARDS_p676m_lc32k_v2", "M2_SHARDS_p676m_lc32k_v3",
          "M2_SHARDS_p676m_lc32k_v4", "M2_SHARDS_p676m_anneal2b_v2"]
W, BASE, CHUNK = 16, np.uint64(0x100000001B3), 64_000_000
BLOOM_BITS = 28


def window_hashes(t: np.ndarray) -> np.ndarray:
    t = t.astype(np.uint64)
    n = len(t) - W + 1
    h = t[:n].copy()
    for k in range(1, W):
        h = h * BASE + t[k:k + n]
    return h * np.uint64(0x9E3779B97F4A7C15)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=SHARDS, help="shard folders under work/")
    ap.add_argument("--out", type=Path, default=WORK / "math/leak_scan.json")
    args = ap.parse_args()
    tok = load_tokenizer_for_id("QTok-16k")
    items = [("gsm8k", i, r["problem"]) for i, r in enumerate(load_gsm())]
    items += [("math500", i, r["problem"]) for i, r in enumerate(load_math())]
    owner: dict[int, set[int]] = {}
    too_short = 0
    item_windows: dict[int, int] = {}
    for idx, (_, _, text) in enumerate(items):
        ids = np.array(tok.encode(text)[1:-1], dtype=np.uint16)
        if len(ids) < W:
            too_short += 1
            continue
        hs = set(window_hashes(ids).tolist())
        item_windows[idx] = len(hs)
        for h in hs:
            owner.setdefault(h, set()).add(idx)
    first = np.memmap(WORK / args.dirs[-1] / "train_0000.bin", dtype=np.uint16, mode="r")
    control = window_hashes(np.array(first[100_000:100_000 + W]))
    CONTROL_ID = -1
    owner.setdefault(int(control[0]), set()).add(CONTROL_ID)
    needles = np.array(sorted(owner), dtype=np.uint64)
    bloom = np.zeros(1 << BLOOM_BITS, dtype=bool)
    bloom[(needles >> np.uint64(64 - BLOOM_BITS)).astype(np.int64)] = True
    print(f"[{time.strftime('%H:%M:%S')}] items {len(items)} short {too_short} windows {len(needles):,}", flush=True)

    hits: dict[int, dict[str, set[int]]] = {}
    where: dict[int, tuple[Path, int]] = {}  # first train location of each flagged item, to read and to trace
    control_found = False
    for s in args.dirs:
        bins = sorted(b for b in (WORK / s).glob("*.bin") if not b.name.endswith(".mask.bin"))
        for b_i, b in enumerate(bins):
            is_train = b.name.startswith("train")
            key = f"{s}/{'train' if is_train else 'validation'}"
            data = np.memmap(b, dtype=np.uint16, mode="r")
            for start in range(0, len(data), CHUNK):
                part = np.array(data[start:start + CHUNK + W - 1])
                if len(part) < W:
                    continue
                h = window_hashes(part)
                pos = np.nonzero(bloom[(h >> np.uint64(64 - BLOOM_BITS)).astype(np.int64)])[0]
                for p in pos[np.isin(h[pos], needles)].tolist():
                    v = int(h[p])
                    for idx in owner[v]:
                        if idx == CONTROL_ID:
                            control_found = True
                            continue
                        hits.setdefault(idx, {}).setdefault(key, set()).add(v)
                        if is_train:
                            where.setdefault(idx, (b, start + p))
            if b_i % 20 == 19 or b_i + 1 == len(bins):
                print(f"[{time.strftime('%H:%M:%S')}] {s} {b_i + 1}/{len(bins)} flagged {len(hits)}", flush=True)
    assert control_found, "positive control not found: scan is broken"
    flagged = []
    for i, d in sorted(hits.items()):
        row = {"set": items[i][0], "i": items[i][1], "windows": {k: len(v) for k, v in d.items()},
               "coverage": round(len(set().union(*d.values())) / item_windows[i], 3), "problem": items[i][2][:200]}
        if i in where:
            b, off = where[i]
            data = np.memmap(b, dtype=np.uint16, mode="r")
            row["train_bin"], row["train_offset"] = f"{b.parent.name}/{b.name}", off
            row["context"] = tok.decode(np.array(data[max(0, off - 80):off + 120]).tolist())
        flagged.append(row)
    train = [f for f in flagged if "train_bin" in f]
    summary = {st: {"any": sum(f["set"] == st for f in flagged),
                    "train": sum(f["set"] == st for f in train),
                    "train_cov50": sum(f["set"] == st and f["coverage"] >= 0.5 for f in train)}
               for st in ("gsm8k", "math500")}
    args.out.write_text(json.dumps({"window": W, "shards": args.dirs, "too_short": too_short, "flagged_count": summary,
                                    "flagged": flagged}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("LEAK_SCAN_DONE", summary, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
