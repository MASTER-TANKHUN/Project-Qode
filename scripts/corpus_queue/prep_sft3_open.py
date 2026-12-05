#!/usr/bin/env python3
r"""Convert the open SFT3 corpora (user approved 2026-12-02) into the SFT parts schema, one jsonl per source.

    python scripts/corpus_queue/prep_sft3_open.py [--only ocr st2_think ...]   -> D:/PQode/M2Data/work/sft3_parts/
    python scripts/corpus_queue/prep_sft3_open.py --selftest

Row: {"id", "source", "licence", "effort", "messages": [{"role", "content", "thinking"?}]}.
Think rule (build_sft_676m.think_rule): a reply with a real think -> effort high; no think -> effort auto (no
thinking key). Decontamination (13-gram + math leak) and other-model identity filters run later in the builder.
Dropped here: tool-call subsets (other tool format), LongAlign (> 16K), think > MAX_THINK chars (long R1 traces
hurt think-off code, effort test 2026-11-30), empty answers, duplicate prompts across OCR and Nemotron code.
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import random
import re
import time
from pathlib import Path

RAW = Path("D:/PQode/M2Data/raw/sft3_open")
OUT = Path("D:/PQode/M2Data/work/sft3_parts")
MAX_THINK = 24000   # chars, ~6.5K tokens (16000 kept only 7.2K OCR rows)
MAX_TOTAL = 40000   # chars per conversation
THINK = re.compile(r"^\s*<think>\n?(.*?)\n?</think>\s*(.*)$", re.S)
ST2 = RAW / "smoltalk2/SFT"
#: source -> (file glob, row cap). think subsets become effort high, no_think subsets effort auto.
ST2_SOURCES = {
    "st2_think": (["smoltalk_everyday_convs_reasoning_Qwen3_32B_think", "smoltalk_systemchats_Qwen3_32B_think",
                   "multi_turn_reasoning_if_think", "s1k_1.1_think", "table_gpt_Qwen3_32B_think",
                   "aya_dataset_Qwen3_32B_think", "smoltalk_multilingual8_Qwen3_32B_think"], 120_000),
    "st2_chat": (["smoltalk_smollm3_everyday_conversations_no_think", "smoltalk_smollm3_systemchats_30k_no_think",
                  "smoltalk_smollm3_smol_magpie_ultra_no_think", "smoltalk_smollm3_explore_instruct_rewriting_no_think",
                  "tulu_3_sft_personas_instruction_following_no_think", "smoltalk_smollm3_smol_rewrite_no_think",
                  "smoltalk_smollm3_smol_summarize_no_think", "table_gpt_no_think",
                  "smoltalk_multilingual_8languages_lang_5_no_think"], 150_000),
    "st2_reason_nothink": (["OpenThoughts3_1.2M_no_think_no_think", "Mixture_of_Thoughts_science_no_think",
                            "OpenHermes_2.5_no_think"], 120_000),
}


def t(msg: str) -> None:
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def split_think(text: str) -> tuple[str | None, str]:
    m = THINK.match(text or "")
    return (m[1].strip(), m[2].strip()) if m else (None, (text or "").strip())


def reply(text: str) -> dict | None:
    think, answer = split_think(text)
    if not answer or (think and len(think) > MAX_THINK):
        return None
    return {"role": "assistant", "content": answer, **({"thinking": think} if think else {})}


def row(rid: str, source: str, licence: str, msgs: list[dict]) -> dict | None:
    if not msgs or msgs[-1]["role"] != "assistant" or sum(len(m["content"]) + len(m.get("thinking", "")) for m in msgs) > MAX_TOTAL:
        return None
    replies = [m for m in msgs if m["role"] == "assistant"]
    effort = "high" if all(m.get("thinking") for m in replies) else "auto"
    if effort == "auto":   # mixed or no think: drop partial thinking, the think rule allows none at auto
        msgs = [{k: v for k, v in m.items() if k != "thinking"} for m in msgs]
    return {"id": rid, "source": source, "licence": licence, "effort": effort, "messages": msgs}


def convert_msgs(raw: list[dict]) -> list[dict] | None:
    out = []
    for m in raw:
        role, content = m.get("role"), m.get("content") or ""
        if role == "system":
            if content.strip() and not content.startswith("detailed thinking"):
                out.append({"role": "system", "content": content.strip()})
        elif role == "user":
            out.append({"role": "user", "content": content.strip()})
        elif role == "assistant":
            r = reply(content)
            if r is None:
                return None
            out.append(r)
        else:
            return None   # tool / function turns: other format
    return out


def write(name: str, rows) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    t(f"{name}: {n:,} rows -> {OUT / (name + '.jsonl')}")


def key(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", text[:2000]).encode()).hexdigest()


SEEN: set[str] = set()


def ocr():
    import pyarrow.parquet as pq
    files = sorted(glob.glob(str(RAW / "OpenCodeReasoning/split_0/*.parquet")))
    for i, f in enumerate(files, 1):
        for r in pq.read_table(f, columns=["id", "input", "output", "license"]).to_pylist():
            k = key(r["input"])
            if k in SEEN:
                continue
            a = reply(r["output"])
            if a is None or not a.get("thinking") or "```" not in a["content"]:
                continue
            SEEN.add(k)
            out = row(f"ocr-{r['id']}", "ocr", r["license"] or "cc-by-4.0", [{"role": "user", "content": r["input"].strip()}, a])
            if out:
                yield out
        t(f"ocr file {i}/{len(files)}, kept so far {len(SEEN):,}")


def nemotron(part: str):
    path = {"code": RAW / "nemotron/SFT/code/code_v1.1.head3g.jsonl", "chat": RAW / "nemotron/SFT/chat/chat.jsonl",
            "safety": next((RAW / "nemotron/SFT/safety").glob("*.jsonl"))}[part]
    for i, l in enumerate(open(path, encoding="utf-8")):
        r = json.loads(l)
        msgs = r["input"]
        if isinstance(msgs, str):   # some versions store a Python repr string
            try:
                msgs = ast.literal_eval(msgs)
            except (ValueError, SyntaxError):
                continue
        if part == "code":
            k = key(msgs[-1].get("content", ""))
            if k in SEEN:
                continue
            SEEN.add(k)
        conv = convert_msgs([*msgs, {"role": "assistant", "content": r["output"]}])
        out = row(f"nem-{part}-{i}", f"nemotron_{part}", r.get("license") or "cc-by-4.0", conv) if conv else None
        if out:
            yield out


def st2(name: str):
    import pyarrow.parquet as pq
    globs, cap = ST2_SOURCES[name]
    rows = []
    for g in globs:
        for f in sorted(ST2.glob(g + "-*.parquet")):
            for j, r in enumerate(pq.read_table(f, columns=["messages"]).to_pylist()):
                conv = convert_msgs(r["messages"])
                out = row(f"st2-{g[:40]}-{f.stem[-14:]}-{j}", name, f"smoltalk2:{g}", conv) if conv else None
                if out and out["effort"] == ("high" if name == "st2_think" else "auto"):
                    rows.append(out)
        t(f"{name}: {g} done, {len(rows):,} rows")
    random.Random(20261202).shuffle(rows)
    return rows[:cap]


def selftest() -> None:
    assert split_think("<think>\nplan\n</think>\n\nans") == ("plan", "ans")
    assert split_think("just ans") == (None, "just ans")
    r = row("x", "s", "l", [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "thinking": "p"}])
    assert r["effort"] == "high"
    r = row("x", "s", "l", [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "thinking": "p"},
                            {"role": "user", "content": "q2"}, {"role": "assistant", "content": "b"}])
    assert r["effort"] == "auto" and all("thinking" not in m for m in r["messages"])
    assert convert_msgs([{"role": "system", "content": "detailed thinking on"}, {"role": "user", "content": "q"},
                         {"role": "assistant", "content": "<think>\nx\n</think>\ny"}])[0]["role"] == "user"
    assert convert_msgs([{"role": "tool", "content": "x"}]) is None
    print("SELFTEST_OK")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    jobs = {"ocr": ocr, "nemotron_code": lambda: nemotron("code"), "nemotron_chat": lambda: nemotron("chat"),
            "nemotron_safety": lambda: nemotron("safety"), **{n: (lambda n=n: st2(n)) for n in ST2_SOURCES}}
    for name, fn in jobs.items():   # ocr before nemotron_code: SEEN dedups the code prompts across both
        if not a.only or name in a.only:
            t(f"start {name}")
            write(name, fn())
    t("PREP_SFT3_OPEN_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
