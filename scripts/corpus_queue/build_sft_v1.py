#!/usr/bin/env python3
r"""Merge the own post-train sets into one SFT file in the chat_format.py message shape (user, 2026-10-03).

Re-runnable: several sources are still being written (realworld, PQR-H fixes, mutation languages), so
run it again whenever they grow; the report says how many rows each source gave.

Row shape (one JSON per line)::

    {"id", "source", "lang", "effort", "format": "chat", "messages": [...]}     # chat_format.encode_conversation
    {"id", "source", "lang", "format": "completion", "prompt", "completion"}   # function -> body + EOS

Sources:
* identity_v0 draft (100) + identity_v1 batches: messages as written.
* realworld_v1/work.jsonl: messages as written (thinking / tool_call / tool turns).
* PQR-H main items (easy/medium/hard/very_hard; the fixed copy in work/pqr_h_fixed wins when it exists): the
  PQR-CODE/1 trace becomes thinking, every S#n/J#n pair becomes a ``run_tests`` tool call and its real
  runner result (tool turns are never trained), and the answer is the final solution.
  Repair twins are NOT included yet: their X#1 is a deliberately broken draft written in the assistant's
  voice, which a whole-turn loss mask would train on.
* mutation_handcode_v1 + mutation_pqrh_v1 (train split): the broken code is in the USER turn, the
  repair trace is split the same way, the answer is the fix list.
* FUNCTION_EOS_V2 functions_nocjk.jsonl: completion rows.
* sft_competitive_v1 (verified weight 1.0; unverified 0.5, rStar synthetic sampled 1 in 29) and
  sft_swe_v1_clip4000 (rows carry their own "system" prompt). A row's "weight" (default 1.0) is for
  the shard builder: the share of the mix, not a loss scale.

Held rows (mutation held split; 10% of PQR-H/identity/realworld by id hash) go to held.jsonl.
Output: D:/PQode/M2Data/sft_v1/{train.jsonl, held.jsonl, report.json}.
"""

from __future__ import annotations

import glob
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from train.chat_format import encode_conversation  # noqa: E402
from train.tokenizer_qtok import load_qtok  # noqa: E402

D = Path("D:/PQode/M2Data")
OUT = D / "sft_v1"
TAG = re.compile(r"(?m)^\[([A-Z])(?:#(\d+))?\][ \t]*")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
KEEP_KEYS = ("role", "content", "thinking", "tool_call")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def held_by_hash(key: str) -> bool:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 10 == 0


def clean_messages(msgs):
    return [{k: m[k] for k in KEEP_KEYS if m.get(k) is not None} for m in msgs]


def trace_turns(body: str, final_answer: str) -> list[dict]:
    """Split a PQR-CODE/1 body into assistant thinking + run_tests tool calls + tool results."""
    blocks, last = [], None
    for m in TAG.finditer(body):
        if last:
            blocks.append((last[0], last[1], body[last[2]:m.start()].strip()))
        last = (m.group(1), m.group(2), m.start())
    if last:
        blocks.append((last[0], last[1], body[last[2]:].strip()))
    turns, thinking = [], []
    for tag, n, text in blocks:
        if tag == "S":
            continue  # the tool call itself is the submission
        if tag == "J":
            result = re.sub(r"^\[J#\d+\]\s*", "", text)
            turns.append({"role": "assistant", "thinking": "\n\n".join(thinking),
                          "tool_call": {"name": "run_tests", "arguments": {"attempt": int(n or 1)}}})
            turns.append({"role": "tool", "content": result})
            thinking = []
        else:
            thinking.append(text)
    turns.append({"role": "assistant", "thinking": "\n\n".join(thinking) if thinking else None,
                  "content": final_answer})
    return [{k: v for k, v in t.items() if v is not None} for t in turns]


def jsonl(path):
    p = Path(path)
    if not p.is_file():
        return
    for line in p.open(encoding="utf-8"):
        if line.strip():
            yield json.loads(line)


def identity():
    files = [D / "raw/identity_v0/identity_draft_v0.jsonl"] + sorted(D.glob("raw/identity_v1/identity_batch*.jsonl"))
    for f in files:
        for r in jsonl(f):
            yield {"id": r["id"], "source": "identity", "lang": r.get("lang", "th"), "effort": r.get("effort", "auto"),
                   "messages": clean_messages(r["messages"])}, held_by_hash(r["id"])


# voice-fixed copies by id (raw/ stays read-only): 1-500 pass of 2026-10-04 + 501-1000 pass of 2026-10-24
REALWORLD_FIX = D / "work/realworld_v1_voicefix/pass_0501_1000/merged_0001_1000.jsonl"


def realworld():
    fixed = {r["id"]: r for r in jsonl(REALWORLD_FIX)} if REALWORLD_FIX.is_file() else {}
    for r in jsonl(D / "raw/realworld_v1/work.jsonl"):
        r = fixed.get(r["id"], r)
        yield {"id": r["id"], "source": "realworld", "lang": r.get("lang", "th"), "effort": r.get("effort", "auto"),
               "messages": clean_messages(r["messages"])}, held_by_hash(r["id"])


def pqr_h():
    # very_hard added 2026-10-04: its J# lines come from the real runner (build_vh_common.runner_json)
    for tier in ("easy", "medium", "hard", "very_hard"):
        for raw in sorted((D / "raw/pqr_h_v1" / tier).glob("[0-9][0-9][0-9].json")):
            fixed = D / "work/pqr_h_fixed" / tier / raw.name
            d = json.loads((fixed if fixed.is_file() else raw).read_text(encoding="utf-8"))
            answer = f"```python\n{d['solution'].rstrip()}\n```"
            msgs = [{"role": "user", "content": d["prompt"].strip()}] + trace_turns(d["trace"]["body"], answer)
            rid = f"pqrh_{tier}_{raw.stem}"
            yield {"id": rid, "source": f"pqr_h_{tier}" + ("_fixed" if fixed.is_file() else ""),
                   "lang": d.get("prompt_lang", "en"), "effort": "high", "messages": msgs}, \
                held_by_hash(f"{tier}_{raw.stem}")  # same key as mutate_pqrh, so a held problem is held everywhere


def mutations():
    files = sorted(f for f in D.glob("mutation_handcode_*/*/items.jsonl") if f.parent.name != "pilot_python")
    files.append(D / "mutation_pqrh_v1/items.jsonl")
    for f in files:
        src = "mutation_pqrh" if "pqrh" in str(f) else f"mutation_{f.parent.name}"
        for it in jsonl(f):
            msgs = [{"role": "user", "content": it["prompt"]}] + trace_turns(it["trace"]["body"], it["final_answer"])
            yield {"id": it["id"], "source": src, "lang": "en", "effort": "high", "messages": msgs}, it["split"] == "held"


#: function EOS was 65% of the SFT tokens at full size; kept ~1 in 10 at first (user, 2026-10-03) so the
#: chat, repair and identity sets lead. Raised to 1 in 4 the same day: p138m never stops on its own, and
#: the user asked for a bigger SFT arm. The full set stays in the anneal (J32).
FUNCTION_EOS_KEEP_MOD = 4


def linewise():
    """The user's own Thai e-learning course (Python + C practice, explanations, MCQ), tier S."""
    for r in jsonl(D / "work/LINEWISE_V1/sft.jsonl"):
        rid = f"linewise_{r.get('course', 'x')}_{r['kind']}_{r['id']}"
        yield {"id": rid, "source": "linewise", "lang": "th", "effort": "auto",
               "messages": clean_messages(r["messages"])}, held_by_hash(rid)


def function_eos():
    for i, r in enumerate(jsonl(D / "work/FUNCTION_EOS_V2/functions_nocjk.jsonl")):
        rid = r.get("id") or f"feos_{i}"
        held = r.get("split") in ("val", "validation", "held")
        if int(hashlib.sha1(rid.encode()).hexdigest()[:8], 16) % FUNCTION_EOS_KEEP_MOD:
            continue
        yield {"id": rid, "source": "function_eos", "lang": "code", "format": "completion",
               "prompt": r["prompt"], "completion": r["completion"]}, held


COMP = D / "sft_competitive_v1"
RSTAR_SYN_KEEP_MOD = 29     # rStar synthetic is ~2.9B tokens; keep 1 in 29 by id hash -> ~100M (user 2026-10-04)
ID_RE = re.compile(r'^\{"id": "([^"]+)", "source": "([^"]+)"')


def competitive():
    """Competitive traces (competitive_v1_select.py). User 2026-10-04 "whatever makes the model smartest":
    verified at full weight; OCR + cots-unverified + a ~100M-token rStar-synthetic sample at weight 0.5."""
    for name in ("verified", "unverified", "held_verified", "held_unverified"):
        with (COMP / f"{name}.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                mo = ID_RE.match(line)
                if mo and mo.group(2) == "competitive_rstar_syn" and \
                        int(hashlib.sha1(mo.group(1).encode()).hexdigest()[:8], 16) % RSTAR_SYN_KEEP_MOD:
                    continue
                r = json.loads(line)
                r["weight"] = 1.0 if r["verified"] else 0.5
                yield r, name.startswith("held")


def swe():
    """SWE-rebench OpenHands trajectories, tool output clipped to 4000 chars (convert_swe_v1.py --clip 4000)."""
    for name in ("train", "held"):
        for r in jsonl(D / "sft_swe_v1_clip4000" / f"{name}.jsonl"):
            yield r, name == "held"


def main() -> int:
    tok = load_qtok()
    OUT.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(lambda: defaultdict(int))
    bad = defaultdict(list)
    with (OUT / "train.jsonl").open("w", encoding="utf-8") as ft, (OUT / "held.jsonl").open("w", encoding="utf-8") as fh:
        for gen in (identity, realworld, pqr_h, mutations, linewise, function_eos, competitive, swe):
            log(f"{gen.__name__}: start")
            for n, (row, held) in enumerate(gen(), 1):
                if n % 20000 == 0:
                    log(f"{gen.__name__}: {n:,} rows")
                row.setdefault("format", "chat")
                s = stats[row["source"]]
                try:
                    if row["format"] == "chat":
                        ids, mask = encode_conversation(tok, row["messages"], system=row.get("system"),
                                                        effort=row["effort"])
                        trained = sum(mask)
                    else:
                        ids = tok.encode(row["prompt"] + row["completion"])
                        trained = len(tok.encode(row["completion"])) + 1
                except Exception as e:  # noqa: BLE001 - report, do not crash the merge
                    bad[row["source"]].append(f"{row['id']}: {e!r}"[:200])
                    continue
                if CJK.search(json.dumps(row, ensure_ascii=False)):
                    bad[row["source"]].append(f"{row['id']}: CJK")
                    continue
                s["held" if held else "train"] += 1
                s["tokens"] += len(ids)
                s["trained_tokens"] += trained
                s["weighted_trained"] += trained * row.get("weight", 1.0)
                s["max_tokens"] = max(s["max_tokens"], len(ids))
                (fh if held else ft).write(json.dumps(row, ensure_ascii=False) + "\n")
    total = {k: sum(s[k] for s in stats.values()) for k in ("train", "held", "tokens", "trained_tokens")}
    report = {"sources": {k: dict(v) for k, v in stats.items()}, "total": total,
              "rejected": {k: {"n": len(v), "examples": v[:5]} for k, v in bad.items()},
              "tokenizer": "QTok-16k"}
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in sorted(stats.items()):
        print(f"{k:24s} train {v['train']:6d} held {v['held']:5d} tokens {v['tokens']:>10,d} "
              f"trained {v['trained_tokens']:>10,d} max {v['max_tokens']:>6d}")
    print("TOTAL", total, "rejected", {k: len(v) for k, v in bad.items()})
    print("SFT V1 DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
