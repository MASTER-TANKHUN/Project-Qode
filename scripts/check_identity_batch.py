"""Check identity/voice chat batches (raw/identity_v1/identity_batchNN.jsonl) before they are accepted.

Usage: python scripts/check_identity_batch.py <batch.jsonl> [...]

Hard errors (the batch must be fixed):
- bad JSON, missing id/lang/messages, lang not th/en, duplicate id (also against earlier batches);
- turn order: user first; tool turn only right after an assistant tool_call; chat ends with an assistant answer;
- tool_call is {name, arguments} with name in calculator/web_search/ask_user;
- text containing a control-token spelling ("<|...|>");
- the rendered chat does not encode to the SFT token layout (train.anneal_render.matches_chat_format);
- a user prompt that already appears in an earlier batch or in identity_v0.
Soft stats (compare with the voice sheet's targets): TH/EN mix, thinking, tools, Master T / Claude mentions,
assistant "ครับ" (allowed only when the user asked for it).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train.anneal_render import contains_special_spelling, matches_chat_format  # noqa: E402
from train.tokenizer_qtok import load_tokenizer_for_id  # noqa: E402

IDENTITY = Path("D:/PQode/M2Data/raw")
TOOLS = {"calculator", "web_search", "ask_user"}


def earlier(exclude: set[Path]) -> tuple[set[str], set[str]]:
    ids, prompts = set(), set()
    files = [IDENTITY / "identity_v0/identity_draft_v0.jsonl", *sorted((IDENTITY / "identity_v1").glob("identity_batch*.jsonl"))]
    for f in files:
        if f.resolve() in exclude or not f.is_file():
            continue
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            ids.add(r.get("id"))
            prompts.add(r["messages"][0]["content"].strip())
    return ids, prompts


def check(path: Path, tok, seen_ids: set[str], seen_prompts: set[str]) -> int:
    errors, stats = [], Counter()
    rows = 0
    for n, line in enumerate(path.open(encoding="utf-8"), 1):
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"line {n}: bad JSON ({e})")
            continue
        rows += 1
        rid, msgs = r.get("id"), r.get("messages") or []
        where = f"{rid or 'line ' + str(n)}"
        if not rid or r.get("lang") not in ("th", "en") or not msgs:
            errors.append(f"{where}: missing id/lang/messages")
            continue
        if rid in seen_ids:
            errors.append(f"{where}: duplicate id")
        seen_ids.add(rid)
        first = msgs[0].get("content", "").strip()
        if msgs[0].get("role") != "user":
            errors.append(f"{where}: first turn is not user")
        if first in seen_prompts:
            errors.append(f"{where}: user prompt already used earlier: {first[:50]!r}")
        seen_prompts.add(first)
        for i, m in enumerate(msgs):
            role = m.get("role")
            if role == "tool" and not (i and msgs[i - 1].get("tool_call")):
                errors.append(f"{where}: tool turn {i} not after a tool_call")
            if role == "assistant" and m.get("tool_call"):
                tc = m["tool_call"]
                if tc.get("name") not in TOOLS or not isinstance(tc.get("arguments"), dict):
                    errors.append(f"{where}: bad tool_call {tc}")
                stats["tool_calls"] += 1
            for key in ("content", "thinking"):
                if contains_special_spelling(m.get(key) or ""):
                    errors.append(f"{where}: control-token spelling in turn {i}")
        last = msgs[-1]
        if last.get("role") != "assistant" or not (last.get("content") or "").strip() or last.get("tool_call"):
            errors.append(f"{where}: does not end with an assistant answer")
        try:
            if not matches_chat_format(tok, msgs):
                errors.append(f"{where}: rendered text does not match the SFT token layout")
        except Exception as e:  # malformed turns raise inside the encoder
            errors.append(f"{where}: chat format error {type(e).__name__}: {e}")
        assistant = " ".join(m.get("content") or "" for m in msgs if m.get("role") == "assistant")
        users = " ".join(m.get("content") or "" for m in msgs if m.get("role") == "user")
        stats[f"lang:{r['lang']}"] += 1
        stats["thinking"] += any(m.get("thinking") for m in msgs)
        stats["multi_turn"] += sum(m.get("role") == "user" for m in msgs) > 1
        stats["master_t"] += ("Master T" in assistant or "แทนคุณ" in assistant or "คุณแทน" in assistant)
        stats["claude"] += "Claude" in assistant
        if "ครับ" in assistant and "ครับ" not in users:
            # allowed inside templates the user will send ("ค่ะ/ครับ" in a letter); review by eye
            stats["krab_unasked"] += 1
            print(f"  WARN {where}: assistant text contains ครับ (ok only inside a template/translation)")
    print(f"{path.name}: {rows} chats  " + "  ".join(f"{k} {v}" for k, v in sorted(stats.items())))
    for e in errors:
        print("  ERROR", e)
    print(f"  {'OK' if not errors else str(len(errors)) + ' errors'}", flush=True)
    return len(errors)


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    seen_ids, seen_prompts = earlier({p.resolve() for p in paths})
    tok = load_tokenizer_for_id("QTok-16k")
    bad = sum(check(p, tok, seen_ids, seen_prompts) for p in paths)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
