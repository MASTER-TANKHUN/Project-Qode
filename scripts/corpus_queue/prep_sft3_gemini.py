#!/usr/bin/env python3
r"""Gemini chat v2 (A2-K2) + voice v1 -> D:/PQode/M2Data/work/sft3_parts/{gemini_v2,gemini_v2_holdout,voice_v1}.jsonl.

    python scripts/corpus_queue/prep_sft3_gemini.py

Gemini's own report says PASS; this re-checks it independently (verify relayed claims) and prints the counts:
think rule per effort, control tokens, ครับ, Gemini/Google self-claims, ```python blocks that do not parse,
calculator results that do not match, opening prompts already in chat v1. Rows in DROP and repeated opening
prompts are dropped; the rest of the flags were read by hand 2026-12-04 and are fine (self_claim = product names
like Google Maps + "I am PQode, not Gemini" denials; krub_unasked = text drafted for a male sender).
The builder still applies think_rule, the CJK reject and decontam. 1 row in 40 of v2 goes to the holdout (as v1).
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_sft_676m import calc_values, h32  # noqa: E402
from prep_sft2_parts import empty_think  # noqa: E402

RAW = Path("D:/PQode/M2Data/raw")
OUT = Path("D:/PQode/M2Data/work/sft3_parts")
CTRL = re.compile(r"<think>|</think>|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<tool_call>")
SELF = re.compile(r"Gemini|Google|Bard|DeepMind")
PY = re.compile(r"```python\n(.*?)```", re.S)
#: checked 2026-12-04: tool result 4334.61 should be 4334.06 and the whole answer builds on it
DROP = {"gm2-H2-0232"}
STATS: Counter = Counter()
BAD: dict[str, list[str]] = {}


def jsonl(p: Path):
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def flag(kind: str, rid: str) -> None:
    STATS[kind] += 1
    BAD.setdefault(kind, []).append(rid)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def check(r: dict) -> None:
    rid, eff, msgs = r["id"], r.get("effort", "auto"), r["messages"]
    if not msgs or msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant" or not msgs[-1].get("content"):
        flag("shape", rid)
    for prev, m in zip([{"role": "user"}, *msgs], msgs):
        if m["role"] != "assistant":
            continue
        think, text = (m.get("thinking") or "").strip(), m.get("content") or ""
        if eff == "low" and think:
            flag("think_on_low", rid)
        if eff in ("medium", "high") and prev["role"] == "user" and not think:
            flag("no_think_med_high", rid)
        if CTRL.search(text + think):
            flag("control_token", rid)
        if "ครับ" in text and "ครับ" not in json.dumps(msgs[:msgs.index(m)], ensure_ascii=False) + (r.get("system") or ""):
            flag("krub_unasked", rid)
        if SELF.search(text + think):
            flag("self_claim", rid)
        for block in PY.findall(text):
            try:
                ast.parse(block)
            except SyntaxError:
                flag("py_syntax", rid)
        if m.get("tool_call", {}).get("name") == "calculator":
            nxt = msgs[msgs.index(m) + 1] if msgs.index(m) + 1 < len(msgs) else {}
            try:
                want = calc_values(m["tool_call"]["arguments"]["expression"])
                got = [float(x) for x in (nxt.get("content") or "").split(",")]
                ok = want is not None and len(want) == len(got) and all(abs(a - b) <= 1e-6 * max(1, abs(a)) for a, b in zip(want, got))
            except (ValueError, KeyError, TypeError, ZeroDivisionError):
                ok = False
            STATS["calc_checked"] += 1
            if not ok:
                flag("calc_mismatch", rid)


def main() -> None:
    v1 = {norm(r["messages"][0]["content"]) for f in (RAW / "chat_gemini_v1").glob("cat_*.jsonl") for r in jsonl(f)}
    seen: set[str] = set()
    out: dict[str, list[dict]] = {"gemini_v2": [], "gemini_v2_holdout": [], "voice_v1": []}
    for name, files in (("gemini_v2", sorted((RAW / "chat_gemini_v2").glob("cat_*.jsonl"))),
                        ("voice_v1", sorted((RAW / "voice_gemini_v1").glob("voice_*.jsonl")))):
        for f in files:
            for r in jsonl(f):
                STATS[f"rows_{name}"] += 1
                check(r)
                first = norm(r["messages"][0]["content"])
                if first in v1:
                    flag("dup_of_v1", r["id"])
                if first in seen:
                    flag("dup_within", r["id"])
                if first in v1 or first in seen or r["id"] in DROP:
                    STATS["dropped"] += 1
                    continue
                seen.add(first)
                hold = name == "gemini_v2" and h32("gm-hold" + r["id"]) % 40 == 0
                out["gemini_v2_holdout" if hold else name].append(empty_think(r))
    for name, rows in out.items():
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{name}: {len(rows):,} rows", flush=True)
    print(dict(STATS))
    for kind, ids in BAD.items():
        print(f"{kind}: {ids[:15]}{' ...' if len(ids) > 15 else ''}")
    print("PREP_SFT3_GEMINI_DONE")


if __name__ == "__main__":
    assert calc_values("2^3, (1+2)*4") == [8, 12]
    main()
