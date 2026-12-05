#!/usr/bin/env python3
r"""Count assistant think blocks per effort in built chat shards (SFT2 thinking collapse, report.md P2).

    python scripts/corpus_queue/audit_think.py D:/PQode/M2Data/work/M2_SHARDS_p676m_sft2r [--split train]

Per conversation (BOS) the effort is read from the system turn ("effort: X"). Each assistant turn is
counted as empty think (15 then 16), real think (15 then text), or no think. Rule since 2026-12-01: an
empty think is allowed ONLY with effort low; exits 1 if any medium/high/auto turn has an empty think.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO)]
from train.chat_format import BOS, IM_END, IM_START  # noqa: E402
from train.shards import ShardSet  # noqa: E402
from train.tokenizer_qtok import load_tokenizer_for_id  # noqa: E402

THINK_START, THINK_END = 15, 16


def audit(rows, decode) -> Counter:
    c: Counter = Counter()
    for ids in rows:
        bos = np.flatnonzero(ids == BOS)
        ends = np.flatnonzero(ids == IM_END)
        efforts = {}
        for b in bos:
            after = ends[ends > b]
            if len(after):
                m = re.search(r"effort: (\w+)$", decode(ids[max(b, after[0] - 8):after[0]].tolist()))
                efforts[int(b)] = m[1] if m else "none"
        starts = np.flatnonzero(ids == IM_START)
        for s in starts:
            head = decode(ids[s + 1:s + 3].tolist())
            if not head.startswith("assistant"):
                continue
            prior = bos[bos < s]
            effort = efforts.get(int(prior[-1]), "none") if len(prior) else "none"
            # the body starts after "assistant\n"; find the first think token within a few positions
            body = ids[s + 1:s + 6]
            if THINK_START in body:
                j = s + 1 + int(np.flatnonzero(body == THINK_START)[0])
                kind = "empty" if j + 1 < len(ids) and ids[j + 1] == THINK_END else "real"
            else:
                kind = "none"
            c[(effort, kind)] += 1
    return c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", type=Path)
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    tok = load_tokenizer_for_id("QTok-16k")
    s = ShardSet.from_dir(a.shards, split=a.split)
    c = audit((s[i] for i in range(len(s))), tok.decode)
    s.close()
    print(f"{a.shards.name} {a.split}: {len(s):,} rows")
    print(f"{'effort':8} {'empty':>9} {'real':>9} {'none':>9}  empty%")
    bad = 0
    for e in sorted({e for e, _ in c}):
        em, re_, no = c[(e, "empty")], c[(e, "real")], c[(e, "none")]
        tot = em + re_ + no
        print(f"{e:8} {em:9,} {re_:9,} {no:9,}  {100 * em / max(tot, 1):5.1f}")
        if e != "low":
            bad += em
    print("THINK_AUDIT_OK" if not bad else f"THINK_AUDIT_FAIL: {bad:,} empty think outside effort low")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
