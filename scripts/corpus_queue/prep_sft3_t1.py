#!/usr/bin/env python3
r"""T1 DeepSeek stdio rows (verified in Docker by verify_t1_deepseek.py) -> SFT3 parts.

    python prep_sft3_t1.py

Reads D:/PQode/M2Data/raw/t1_deepseek_v1/final.jsonl and writes D:/PQode/M2Data/work/sft3_parts/
t1_deepseek.jsonl (train: id/lang/category/effort/messages only) and t1_deepseek_holdout.jsonl (1 row in 40 by
id hash, tests kept: an own stdio eval set that never enters training). The builder still applies think_rule,
the CJK reject and decontam.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SRC = Path("D:/PQode/M2Data/raw/t1_deepseek_v1/final.jsonl")
OUT = Path("D:/PQode/M2Data/work/sft3_parts")
CTRL = re.compile(r"<think>|</think>|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<tool_call>")
KEEP = ("id", "lang", "category", "effort", "messages")


def held(rid: str) -> bool:
    return int(hashlib.sha1(rid.encode()).hexdigest(), 16) % 40 == 0


def main() -> None:
    train, hold, bad = [], [], 0
    for line in SRC.open(encoding="utf-8"):
        r = json.loads(line)
        a = r["messages"][1]
        if CTRL.search(r["messages"][0]["content"] + a["content"] + a["thinking"]) or not a["thinking"].strip():
            bad += 1
            continue
        (hold if held(r["id"]) else train).append(r if held(r["id"]) else {k: r[k] for k in KEEP})
    for name, rows in (("t1_deepseek", train), ("t1_deepseek_holdout", hold)):
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"train {len(train)} holdout {len(hold)} dropped {bad}")


if __name__ == "__main__":
    main()
