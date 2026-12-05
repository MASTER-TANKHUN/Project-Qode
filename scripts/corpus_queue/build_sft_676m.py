#!/usr/bin/env python3
r"""Build the p676m SFT round 1 shards (16K rows, loss on the assistant only) from every post-train pool.

    python scripts/corpus_queue/build_sft_676m.py --measure          # sample each pool -> work/sft1_measure.json
    python scripts/corpus_queue/build_sft_676m.py --limit 2000 --out D:/PQode/M2Data/work/sft1_smoke
    python scripts/corpus_queue/build_sft_676m.py --out D:/PQode/M2Data/work/M2_SHARDS_p676m_sft1

Conversations go through train/chat_format.py, so think blocks, tool calls and the supervised EOS match the chat
the web UI will send. They are packed whole into 16K rows: one that does not fit is dropped, not split. The trainer
needs --doc-mask so packed conversations cannot see each other.

Every selected row must pass, for the reasons in P676M_PLAN "State 2026-11-02":
* no CJK; third-party rows must not claim another model's identity, and Thai third-party answers must not use ครับ;
* decontam_anneal rule: word 13-grams and Thai windows of all eval sets, stock windows (> MAX_DF rows) ignored;
* math_leak_scan rule: no 16-token window of a GSM8K or MATH-500 test problem. Replay rows pass this one too.
Dropped counts per source and reason are in BUILD_RECEIPT.json. F6_math_open is left out until its leak is traced.
SWE trajectories are left out: almost every one is longer than a 16K row.
HE+ and MBPP+ are scored on raw text with no chat template, so gym/raw_shapes.py adds verified KodCode tasks in that shape.
Licence: includes CC-BY-NC rows (KodCode, WangchanThaiInstruct), so the model is non-commercial.
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from build_sft_shards import TO_EN, TO_TH, wangchan  # noqa: E402
from eval_math import load_gsm, load_math  # noqa: E402
from gym.raw_shapes import convert as raw_convert  # noqa: E402
from math_leak_scan import W, window_hashes  # noqa: E402
from scripts.corpus_queue import decontam_anneal as dc  # noqa: E402
from scripts.corpus_queue.decontam_anneal import thai  # noqa: E402
from train.chat_format import BOS, EOS, encode_conversation  # noqa: E402
from train.shards import Shard, ShardSet, write_shard  # noqa: E402
from train.tokenizer_qtok import load_tokenizer_for_id  # noqa: E402

D = Path("D:/PQode/M2Data")
WORK = D / "work"
REPLAY_FROM = WORK / "M2_SHARDS_p676m_anneal2b_v2"
MEASURE = WORK / "sft1_measure.json"
SEQ, ROWS_PER_SHARD, PAD = 16384, 8192, 3
HELD_MOD = 200  # pools without their own held split give 1 row in 200 to validation
SAMPLE_MOD = 50

CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
OTHER_MODEL = re.compile(r"SmolLM|Hugging ?Face|OpenAI|ChatGPT|\bGPT-?[34]|Qwen|DeepSeek|Anthropic|\bClaude\b|Gemini|\bLlama\b")
OWN = ("identity", "realworld", "linewise", "pqr_h", "mutation", "function_eos")  # sft_v1 source prefixes
WEB_TOOLS = ("You can call these tools. To call one, reply with <tool_call>{\"name\": ..., \"arguments\": {...}} and nothing else. "
             "Call a tool only when it is really needed; otherwise answer directly.\n"
             "- web_search(query: str): search the web; returns titles and short snippets.\n"
             "- calculator(expression: str): evaluate an arithmetic expression (+ - * / ^ and parentheses); "
             "several expressions may be separated by commas.\n"
             "- ask_user(question: str): ask the user for missing information.\n"
             "- self_compact(): summarise the conversation when it becomes too long.")
RUN_TESTS_TOOL = ("You can call these tools. To call one, reply with <tool_call>{\"name\": ..., \"arguments\": {...}} and nothing else.\n"
                  "- run_tests(attempt: int): run the program and return the verdict.")
FIX_COUNTS: Counter = Counter()

#: target = tokens in rows before padding (None: everything), repeat = copies of each kept row.
#: Review of 2026-11-02: mutation was 80% of the own tokens at 5 copies; the chats made for PQode were 0.06% of the mix.
SOURCES = {
    "identity": {"repeat": 20},
    "realworld": {"repeat": 10},
    "linewise": {"repeat": 10},
    "pqr_h": {"repeat": 5},
    "mutation": {},
    "function_eos": {},
    "competitive": {},  # verified rows only (user, 2026-11-02): up to 24% of the unverified ones read as giving up
    "kodcode_r1": {"target": 200e6},
    "f1_he_raw": {"repeat": 2},  # all of it: only about 28M and 46M tokens survive the conversion
    "f1_mbpp_raw": {"repeat": 2},
    "exercise_oci": {"target": 40e6},
    "exercise_edu": {"target": 30e6},
    "smoltalk": {"target": 200e6},
    "wangchan": {"repeat": 3},
    "translation": {"target": 100e6},
    "f6_generated": {},
    "f8_logic": {},
    "f10_tool": {"repeat": 3},
    "f4_exec": {},
}
REPLAY_TOKENS = 100e6

#: SFT2 (pqode/SFT2_PLAN.md). target_sup = supervised tokens after masks, before repeats (advisor 2026-11-30: build
#: to supervised tokens). PROVISIONAL numbers from the advisor mix; the user has not approved the mix yet.
#: Left out on purpose: pqr_h (template-copy traces, plan row 2), kodcode_r1 / competitive (long R1 traces hurt
#: think-off code, effort test 11-30), sentineldesk (SFT3), anneal text replay (only math-leak scanned).
SOURCES_SFT2 = {
    "f1_chat": {"target_sup": 44e6},  # KodCode gold in the bench chat shapes, think-off prefix
    "f1_he_raw": {"target_sup": 4e6},
    "f1_mbpp_raw": {"target_sup": 4e6},
    "exercise_oci": {"target_sup": 14e6},
    "exercise_edu": {"target_sup": 6e6},
    "mutation": {"target_sup": 1.5e6},
    "f4_exec": {},
    "rollouts_r1": {},
    "pqr_code_v5": {},
    "gemini": {"repeat": 3},
    "gemini_b": {"repeat": 2},
    "kibo7th": {"target_sup": 3.5e6},  # all of it was 12.1M (~10% of the mix); user 12-01: cut it
    "hand_v1": {"repeat": 3},
    "arith": {},
    "f6_generated": {"target_sup": 6e6},
    "f8_logic": {"target_sup": 0.6e6},
    "f10_tool": {},
    "identity": {},
    "realworld": {},
    "linewise": {},
    "wangchan": {"target_sup": 15e6},
    "translation": {"target_sup": 12e6},  # fake_reviews / task_master capped, see translation_convs
    "smoltalk": {"target_sup": 4e6},
}
#: SFT3 (user 2026-12-02): SFT2r mix + open corpora from prep_sft3_open.py (sft3_parts). Goal > 60 CU (~1.1B
#: train tokens). User: ocr (stdin R1 code) only ~10M tokens; nemotron_safety NOT used (over-refuses, breaks B2).
#: Thai is almost absent from the open sets, so wangchan / translation are repeated 2x to hold the Thai share.
#: PROVISIONAL targets; Gemini v2 / reason v1 / voice v1 get added when they land.
SOURCES_SFT3 = {
    **SOURCES_SFT2,
    "wangchan": {"target_sup": 15e6, "repeat": 2},
    "translation": {"target_sup": 12e6, "repeat": 2},
    "ocr": {"target_sup": 9e6},
    "st2_think": {"target_sup": 200e6},
    "st2_chat": {"target_sup": 110e6},
    "st2_reason_nothink": {"target_sup": 55e6},
    "nemotron_chat": {"target_sup": 45e6},
    # user picks 2026-12-02 ~19:40: own corpora (prep_sft3_own.py) + native Thai (prep_sft3_thai.py)
    "mutation": {},  # all 6,726 incl. mutation_pqrh (SFT2 took 1.5M of 4.7M sup)
    "pqr_h": {"repeat": 2},  # user: teaches planning (see problem -> step, step, step)
    "kibo7th": {},  # user 12-02: all of it (12.1M sup, ~2% of SFT3; SFT2 cut it to 3.5M because it was ~10% there)
    "j46_SentinelDesk": {},
    "j46_NasaSat_TYSC2026": {},  # user 12-02: + NasaSat, Ai_Route (+ai_route_2); kibo7th stays as in SFT2
    "j46_Ai_Route": {},
    "j46_ai_route_2": {},
    "own_ui": {},
    "hand_code": {},
    "th_han": {"repeat": 2},
    "th_iapp": {},
    "th_aya": {"repeat": 2},
    "th_thaisum": {},
    "th_wisesight": {},
    # 2026-12-04 prep_sft3_gemini.py (checked by hand). PROVISIONAL repeats, user has not set them.
    "gemini_v2": {"repeat": 2},
    "voice_v1": {"repeat": 3},
    # 2026-12-05 prep_sft3_t1.py: DeepSeek stdio problems, fast==brute in Docker, clean thinking. PROVISIONAL repeat.
    "t1_deepseek": {"repeat": 2},
}
SFT3_PARTS = WORK / "sft3_parts"
#: rows written for PQode (no third-party identity claims, PQode voice): skip the other_model / ครับ filters
TRUSTED_SFT2 = ("gemini", "gemini_b", "kibo7th", "hand_v1", "arith", "pqr_code_v5", "own_ui", "hand_code", "j46_SentinelDesk",
                "j46_NasaSat_TYSC2026", "j46_Ai_Route", "j46_ai_route_2", "gemini_v2", "voice_v1")
SFT2_PARTS = D / "sft2_parts"
PROFILE = "sft1"
FMT = "Return the complete solution in one ```python code block."  # eval/chat_code_gen.py
CODE_ONLY = ["ตอบแค่โค้ด ไม่ต้องอธิบาย", "ขอแค่โค้ดในบล็อก ```python อันเดียว", "Output only the code.",
             "เขียนเป็นโค้ด Python อย่างเดียว", "Reply with the code only, in one ```python block."]


def h32(key: str) -> int:
    return int(hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()[:8], 16)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def from_convs(name: str, convs):
    for conv in convs:
        system = "\n".join(t for r, t in conv if r == "system") or None
        msgs = [{"role": r, "content": t} for r, t in conv if r != "system"]
        yield {"id": f"{name}:{h32(json.dumps(conv, ensure_ascii=False)):08x}", "messages": msgs, "system": system}


def sft_v1(file: str, want):
    for r in jsonl(D / "sft_v1" / file):
        if want(r["source"]):
            yield r


_CALC_FUNCS = {"exp": math.exp, "sqrt": math.sqrt, "log": math.log, "ln": math.log, "log10": math.log10,
               "abs": abs, "round": round, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil}
_CALC_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
             ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b, ast.Mod: lambda a, b: a % b}


def _calc_node(n: ast.expr) -> float:
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
        return n.value
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        v = _calc_node(n.operand)
        return -v if isinstance(n.op, ast.USub) else v
    if isinstance(n, ast.BinOp) and type(n.op) in _CALC_OPS:
        a, b = _calc_node(n.left), _calc_node(n.right)
        if isinstance(n.op, ast.Pow) and abs(b) > 64:
            raise ValueError("exponent too large")
        return _CALC_OPS[type(n.op)](a, b)
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _CALC_FUNCS and not n.keywords:
        return _CALC_FUNCS[n.func.id](*[_calc_node(a) for a in n.args])
    raise ValueError(f"not arithmetic: {type(n).__name__}")


def calc_values(expression: str) -> list[float] | None:
    """Parsed, never executed: the expressions are corpus text. Commas split expressions only outside brackets."""
    parts, depth, cur = [], 0, ""
    for ch in expression.replace("^", "**"):
        depth += (ch in "([") - (ch in ")]")
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    try:
        return [float(_calc_node(ast.parse(p.strip(), mode="eval").body)) for p in parts]
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None


def numeric_calculator_results(row: dict) -> dict | None:
    """A real calculator returns numbers, so prose results become numbers. None: the row cannot be trusted that way,
    because the thinking and the answer after it were written from the prose figures."""
    msgs, call = [], None
    for m in row["messages"]:
        m = dict(m)
        if m["role"] == "assistant" and m.get("tool_call"):
            call = m["tool_call"]
        elif m["role"] == "tool" and call:
            text = (m.get("content") or "").strip()
            if call.get("name") == "calculator" and not re.fullmatch(r"[\s\d,.\-+eE%()]+", text):
                values = calc_values(str(call["arguments"].get("expression", "")))
                seen = [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)]
                if not values or not all(any(abs(p - v) <= max(0.01 * abs(v), 0.01) or abs(p - 100 * v) <= max(abs(v), 0.01)
                                             for p in seen) for v in values):
                    return None
                m["content"] = ", ".join(f"{v:.10g}" for v in values)
                FIX_COUNTS["calculator_rewritten"] += 1
            call = None
        msgs.append(m)
    return {**row, "messages": msgs}


def fix_own(name: str, r: dict) -> dict | None:
    """The fixes from the 2026-11-02 review. The web has four tools; a model that learns run_tests with none listed
    would call it there and make up the result."""
    if name in ("identity", "realworld"):
        fixed = numeric_calculator_results(r)
        if fixed is None:
            FIX_COUNTS["calculator_row_dropped"] += 1
            return None
        return {**fixed, "system": WEB_TOOLS}
    if name == "mutation":
        return {**r, "system": RUN_TESTS_TOOL}
    if name == "pqr_h":
        # every PQR-H row passes on its first run, so the call adds no skill: keep the thinking and the answer
        think = [m["thinking"] for m in r["messages"] if m["role"] == "assistant" and m.get("thinking")]
        user = next(m for m in r["messages"] if m["role"] == "user")
        final = next(m for m in reversed(r["messages"]) if m["role"] == "assistant")
        assert sum(m["role"] == "tool" for m in r["messages"]) == 1, r["id"]
        FIX_COUNTS["pqr_run_tests_removed"] += 1
        return {**r, "messages": [user, {"role": "assistant", "thinking": "\n\n".join(think), "content": final["content"]}]}
    if name == "linewise":
        msgs = [{**m, "content": m["content"].replace("นะครับ", "นะคะ").replace("ครับ", "ค่ะ")}
                if m["role"] == "assistant" and m.get("content") else m for m in r["messages"]]
        return {**r, "messages": msgs}
    if name == "function_eos":
        src = r["prompt"] + r["completion"]
        if re.search(r"def \w+\(\s*(self|cls)\b", r["prompt"]):
            why = "feos_method"
        elif re.search(r"\bpass\s*$|raise NotImplementedError", r["completion"].strip()):
            why = "feos_stub"
        else:
            try:
                ast.parse(src)
                return r
            except (SyntaxError, ValueError):
                why = "feos_syntax"
        FIX_COUNTS[why] += 1
        return None
    return r


def own_rows(name: str, file: str):
    for r in sft_v1(file, lambda s: s.startswith(name)):
        fixed = fix_own(name, r)
        if fixed is not None:
            yield fixed


def selftest() -> None:
    assert calc_values("480+0.08*8000, (900-480)/(0.08-0.03)") == [1120.0, 8400.0]
    assert calc_values("3^2+max(1, 2)") == [11.0]
    assert calc_values("__import__('os')") is None and calc_values("1/0") is None and calc_values("2^999") is None
    row = {"id": "r", "messages": [{"role": "user", "content": "q"},
                                   {"role": "assistant", "tool_call": {"name": "calculator", "arguments": {"expression": "6/(6+9)"}}},
                                   {"role": "tool", "content": "0.4, or 40%."}, {"role": "assistant", "content": "40%"}]}
    assert numeric_calculator_results(row)["messages"][2]["content"] == "0.4"
    row["messages"][2] = {"role": "tool", "content": "Plan A is 77 dollars."}
    assert numeric_calculator_results(row) is None, "a prose figure that disagrees must drop the row"
    row["messages"][2] = {"role": "tool", "content": "0.4"}
    assert numeric_calculator_results(row)["messages"][2]["content"] == "0.4", "numeric results stay as written"
    pqr = {"id": "p", "messages": [{"role": "user", "content": "q"},
                                   {"role": "assistant", "thinking": "t1", "tool_call": {"name": "run_tests", "arguments": {"attempt": 1}}},
                                   {"role": "tool", "content": "{}"}, {"role": "assistant", "thinking": "t2", "content": "a"}]}
    assert fix_own("pqr_h", pqr)["messages"] == [{"role": "user", "content": "q"},
                                                 {"role": "assistant", "thinking": "t1\n\nt2", "content": "a"}]
    lw = {"messages": [{"role": "assistant", "content": "ได้นะครับ ดีครับ"}, {"role": "user", "content": "ครับ"}]}
    assert fix_own("linewise", lw)["messages"] == [{"role": "assistant", "content": "ได้นะคะ ดีค่ะ"}, {"role": "user", "content": "ครับ"}]
    feos = lambda p, c: fix_own("function_eos", {"prompt": p, "completion": c})  # noqa: E731
    assert feos("def f(x):\n", "    return x\n") is not None
    assert feos("def f(self, x):\n", "    return x\n") is None
    assert feos("def f(x):\n", "    pass\n") is None
    assert feos("def f(x):\n", "    return (x\n") is None

    class Chars:
        def encode(self, s):
            return [ord(c) for c in s]
    seg = {"format": "segments", "segments": [("ab", 0), ("c", 1)]}
    assert encode(Chars(), seg) == ([BOS, 97, 98, 99, EOS], [0, 0, 0, 1, 1])
    assert strings(seg) == ("abc", "c")
    # SFT2 think-off rows must start exactly like the code bench's think-off prompt (eval/chat_code_gen.py)
    from train.chat_format import generation_prompt, THINK_END
    tok = load_tokenizer_for_id("QTok-16k")
    user = [{"role": "user", "content": "q"}]
    bench = generation_prompt(tok, user, effort="low", think=True) + [THINK_END]
    ids, mask = encode(tok, {"effort": "low", "messages": [*user, {"role": "assistant", "thinking": "", "content": "a"}]})
    assert ids[:len(bench)] == bench, "think-off prefix differs from the bench"
    assert not any(mask[:len(bench) - 2]) and mask[len(bench) - 2:len(bench)] == [1, 1]  # the model learns <think></think>
    # think rule: empty think only with effort low
    a = lambda **m: {"role": "assistant", "content": "a", **m}  # noqa: E731
    assert think_rule({"effort": "low", "messages": [*user, a()]})["messages"][1]["thinking"] == ""
    hi = think_rule({"effort": "high", "messages": [*user, a(thinking="")]})
    assert hi["effort"] == "auto" and "thinking" not in hi["messages"][1]
    assert think_rule({"effort": "medium", "messages": [*user, a()]})["effort"] == "auto"
    keep = {"effort": "high", "messages": [*user, a(thinking="plan")]}
    assert think_rule(keep) is keep
    mixed = think_rule({"effort": "high", "messages": [*user, a(thinking="plan"), *user, a(thinking=" ")]})
    assert mixed["effort"] == "auto" and mixed["messages"][1]["thinking"] == "plan" and "thinking" not in mixed["messages"][3]
    agent = {"effort": "high", "messages": [*user, a(thinking="plan"), {"role": "tool", "content": "ok"}, a()]}
    assert think_rule(agent) is agent, "a turn after a tool result may skip thinking"
    print("SELFTEST_OK")


def verified_competitive(file: str):
    return (r for r in sft_v1(file, lambda s: s.startswith("competitive")) if r.get("verified"))


def parquet_rows(pattern: str):
    """Batch by batch: to_pylist on a whole table took about 10 GB for smol-smoltalk."""
    for path in sorted(glob.glob(str(D / pattern))):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            yield from batch.to_pylist()


def smoltalk_convs():
    for row in parquet_rows("sft_raw/smol-smoltalk/data/train-*.parquet"):
        msgs = [(m["role"], m["content"]) for m in row["messages"] if m["content"]]
        if any(role == "assistant" for role, _ in msgs):
            yield msgs


def translation_convs():
    for row in parquet_rows("sft_raw/scb_mt_enth_2020/enth/train/*.parquet"):
        en, th = row["translation"]["en"].strip(), row["translation"]["th"].strip()
        if not (8 <= len(en) <= 1200 and 4 <= len(th) <= 1200):
            continue
        k = h32(en)
        # SFT2: Yelp-style reviews and food-ordering dialogues were 66% of SCB and taught restaurant drift
        # (SFT2_PLAN row 9); 1 in 20 of them leaves them near 9% of the source.
        if PROFILE in ("sft2", "sft3") and row["subdataset"].startswith(("fake_reviews", "task_master")) and k % 20:
            continue
        if k & 1:
            yield [("user", TO_TH[(k >> 1) % len(TO_TH)].format(src=en)), ("assistant", th)]
        else:
            yield [("user", TO_EN[(k >> 1) % len(TO_EN)].format(src=th)), ("assistant", en)]


def f1_raw(shape: str):
    for r in jsonl(D / "gym_v1/F1_kodcode.jsonl"):
        if r["split"] == "train" and r["bench_shape"] == shape:
            got = raw_convert(r)
            if got:
                yield {"id": f"{shape}:{r['task_id']}", "format": "completion", "prompt": got[0], "completion": got[1]}


def f1_chat():
    """The verified F1 references in the exact chat prompts of eval/chat_code_gen.py; 4 in 5 with the think-off
    prefix the bench sends (effort low + empty think), 1 in 5 as web Auto; 1 in 10 asks for code only instead.
    group = the raw row's id, so a task's raw and chat rows land in the same split."""
    for shape in ("mbpp_plus", "humaneval_plus"):
        for r in f1_raw(shape):
            k = h32(r["id"])
            ask = FMT if k % 10 else CODE_ONLY[(k >> 4) % len(CODE_ONLY)]
            if shape == "humaneval_plus":
                user = f"Complete this Python function. Keep the signature.\n\n```python\n{r['prompt'].rstrip()}\n```\n\n{ask}"
                code = r["prompt"] + r["completion"]
            else:
                user, code = f"{r['prompt'].strip()}\n\n{ask}", r["completion"]
            eff = "auto" if (k >> 8) % 5 == 0 else "low"
            msg = {"role": "assistant", "content": f"```python\n{code.rstrip()}\n```"}
            if eff == "low":
                msg["thinking"] = ""
            yield {"id": "chat:" + r["id"], "group": r["id"], "effort": eff,
                   "messages": [{"role": "user", "content": user}, msg]}


def gym(file: str):
    for r in jsonl(D / "gym_v1" / file):
        if r["split"] != "train":
            continue
        if r["prompt_mode"] == "completion":
            yield {"id": r["task_id"], "format": "completion", "prompt": r["prompt"], "completion": r["reference"]}
            continue
        system = "\n".join(m["content"] for m in r["prompt"] if m["role"] == "system") or None
        msgs = [m for m in r["prompt"] if m["role"] != "system"]
        ref = r["reference"]
        turn = {"role": "assistant", "content": ref}
        if ref.startswith("<tool_call>"):
            turn = {"role": "assistant", "tool_call": json.loads(ref[len("<tool_call>"):])}
        elif r["family"] == "F10":  # the "no tool" rows hold a note to the writer, not an answer
            continue
        yield {"id": r["task_id"], "messages": [*msgs, turn], "system": system}


def source_rows(name: str):
    if name in OWN:
        return own_rows(name, "train.jsonl")
    if name == "competitive":
        return verified_competitive("train.jsonl")
    if name == "kodcode_r1":
        return jsonl(D / "sft_kodcode/r1.jsonl")
    if name == "f1_he_raw":
        return f1_raw("humaneval_plus")
    if name == "f1_mbpp_raw":
        return f1_raw("mbpp_plus")
    if name == "exercise_oci":
        return jsonl(D / "sft_exercise_v2/oci.jsonl")
    if name == "exercise_edu":
        return jsonl(D / "sft_exercise_v2/opc_edu.jsonl")
    if name == "smoltalk":
        return from_convs(name, smoltalk_convs())
    if name == "wangchan":
        return from_convs(name, wangchan())
    if name == "translation":
        return from_convs(name, translation_convs())
    if name == "f1_chat":
        return f1_chat()
    if name in ("gemini", "gemini_b"):  # category B (identity) gets fewer copies, so it is its own source
        return (r for r in jsonl(SFT2_PARTS / "gemini_v1.jsonl") if (r["category"] == "B") == (name == "gemini_b"))
    if name in ("ocr", "st2_think", "st2_chat", "st2_reason_nothink", "nemotron_chat", "own_ui", "hand_code",
                "gemini_v2", "voice_v1", "t1_deepseek") \
            or name.startswith(("j46_", "th_")):
        return jsonl(SFT3_PARTS / f"{name}.jsonl")
    if name in ("rollouts_r1", "pqr_code_v5", "kibo7th", "hand_v1", "arith"):
        return jsonl(SFT2_PARTS / f"{name}.jsonl")
    return gym({"f6_generated": "F6_math_generated.jsonl", "f8_logic": "F8_logic.jsonl",
                "f10_tool": "F10_tool.jsonl", "f4_exec": "F4_exec_predict.jsonl"}[name])


def held_rows(name: str):
    """Only the sft_v1 sets have their own held split; the others are held by id hash in build()."""
    if name in OWN:
        return own_rows(name, "held.jsonl")
    if name == "competitive":
        return verified_competitive("held.jsonl")
    return None


def strings(row: dict) -> tuple[str, str]:
    """(everything, the assistant's text)."""
    if row.get("format") == "completion":
        return row["prompt"] + row["completion"], row["completion"]
    if row.get("format") == "segments":
        return "".join(t for t, _ in row["segments"]), "".join(t for t, learn in row["segments"] if learn)
    asst =[m.get("thinking") or "" for m in row["messages"] if m["role"] == "assistant"]
    asst += [m.get("content") or "" for m in row["messages"] if m["role"] == "assistant"]
    rest = [m.get("content") or "" for m in row["messages"] if m["role"] != "assistant"]
    return "\n".join([row.get("system") or "", *rest, *asst]), "\n".join(asst)


def light_reject(name: str, row: dict) -> str | None:
    text, asst = strings(row)
    if CJK.search(text):
        return "cjk"
    if name not in OWN and name not in TRUSTED_SFT2:
        if OTHER_MODEL.search(asst):
            return "other_model"
        if name != "translation" and "ครับ" in asst:
            return "krub"
    return None


def think_rule(row: dict) -> dict:
    """Empty think only with effort low (report.md P2: empty think on medium/high rows collapsed SFT2-old's
    thinking). Medium/high: every reply turn (assistant right after a user message) needs real thinking,
    else the row becomes effort auto; empty think pairs are removed either way. Turns after a tool result
    are continuations and may skip thinking (mutation's final answer after its run_tests turns).
    Low rows get the empty pair on turns without one (the served prefix)."""
    eff = row.get("effort") or "auto"
    if eff == "auto" or "messages" not in row:
        return row
    msgs = row["messages"]
    if eff == "low":
        return {**row, "messages": [{**m, "thinking": ""} if m["role"] == "assistant" and m.get("thinking") is None
                                    else m for m in msgs]}
    replies = [m for prev, m in zip([{"role": "user"}, *msgs], msgs) if m["role"] == "assistant" and prev["role"] == "user"]
    blank = lambda m: m["role"] == "assistant" and "thinking" in m and not (m["thinking"] or "").strip()  # noqa: E731
    if all((m.get("thinking") or "").strip() for m in replies) and not any(map(blank, msgs)):
        return row
    return {**row, "effort": eff if all((m.get("thinking") or "").strip() for m in replies) else "auto",
            "messages": [{k: v for k, v in m.items() if k != "thinking"} if blank(m) else m for m in msgs]}


def encode(tok, row: dict) -> tuple[list[int], list[int]]:
    if row.get("format") == "completion":
        head, body = [BOS, *tok.encode(row["prompt"])], list(tok.encode(row["completion"]))
        return [*head, *body, EOS], [0] * len(head) + [1] * (len(body) + 1)
    if row.get("format") == "segments":  # PQR-Code: loss only where the record marks the segment trainable
        ids, mask = [BOS], [0]
        for text, learn in row["segments"]:
            got = list(tok.encode(text))
            ids += got
            mask += [int(learn)] * len(got)
        return [*ids, EOS], [*mask, 1]
    row = think_rule(row)
    return encode_conversation(tok, row["messages"], system=row.get("system"), effort=row.get("effort") or "auto")


_TOK = None
_NEEDLES = None


def _math_needles(tok) -> np.ndarray:
    hs: set[int] = set()
    for r in [*load_gsm(), *load_math()]:
        ids = np.array(tok.encode(r["problem"])[1:-1], dtype=np.uint16)
        if len(ids) >= W:
            hs.update(window_hashes(ids).tolist())
    return np.array(sorted(hs), dtype=np.uint64)


def _leaks(ids: np.ndarray) -> bool:
    return len(ids) >= W and bool(np.isin(window_hashes(ids), _NEEDLES).any())


def _init_measure() -> None:
    global _TOK
    _TOK = load_tokenizer_for_id("QTok-16k")


def _init_build() -> None:
    global _TOK, _NEEDLES
    _TOK = load_tokenizer_for_id("QTok-16k")
    _NEEDLES = _math_needles(_TOK)
    dc._init()


def _measure_one(job: tuple[str, dict]) -> tuple[str | None, int, int, int]:
    name, row = job
    why = light_reject(name, row)
    if why:
        return why, 0, 0, 0
    ids, mask = encode(_TOK, row)
    thai_chars = len(re.findall(r"[\u0e00-\u0e7f]", strings(row)[1]))
    return None, len(ids), sum(mask), thai_chars


def _build_chunk(job: tuple[str, list[dict]]) -> list[tuple]:
    name, rows = job
    out = []
    for row in rows:
        why = light_reject(name, row)
        if why:
            out.append((why, None, None, None, None))
            continue
        ids, mask = encode(_TOK, row)
        if len(ids) > SEQ:
            out.append(("too_long", None, None, None, None))
            continue
        arr = np.array(ids, dtype=np.uint16)
        if _leaks(arr):
            out.append(("math_leak", None, None, None, None))
            continue
        text = strings(row)[0]
        w = dc.words(text)
        grams = [g for g in (dc._GRAMS.get(hash(tuple(w[i:i + dc.N]))) for i in range(len(w) - dc.N + 1)) if g is not None]
        t = thai.norm(text)
        th = [x for x in (thai._WINDOWS.get(hash(t[i:i + thai.WIN])) for i in range(0, len(t) - thai.WIN + 1, thai.STRIDE)
                          if len(set(t[i:i + thai.WIN])) >= dc.MIN_DISTINCT_CHARS) if x is not None]
        out.append((None, arr.tobytes(), np.array(mask, dtype=np.uint8).tobytes(), grams, th))
    return out


def measure(workers: int) -> int:
    report = {}
    with Pool(workers, initializer=_init_measure) as pool:
        for name in SOURCES:
            log(f"{name}: sampling 1 in {SAMPLE_MOD}")
            n, reasons, tokens, trained, thai_chars, bytes_ = 0, Counter(), 0, 0, 0, 0
            sample = []
            for row in source_rows(name):
                n += 1
                if h32(row["id"]) % SAMPLE_MOD == 0:
                    sample.append((name, row))
            for why, a, b, c in pool.imap(_measure_one, sample, chunksize=64):
                if why:
                    reasons[why] += 1
                tokens += a
                trained += b
                thai_chars += c
            kept = len(sample) - sum(reasons.values())
            scale = SAMPLE_MOD
            report[name] = {"rows": n, "sampled": len(sample), "rejected": dict(reasons),
                            "tokens_est": tokens * scale, "trained_est": trained * scale,
                            "thai_chars_per_trained": round(thai_chars / max(trained, 1), 3),
                            "mean_tokens": round(tokens / max(kept, 1), 1)}
            log(f"{name}: {json.dumps(report[name], ensure_ascii=False)}")
    MEASURE.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("MEASURE_DONE", flush=True)
    return 0


def chunks(name: str, rows, size: int = 256):
    buf = []
    for r in rows:
        buf.append(r)
        if len(buf) == size:
            yield name, buf
            buf = []
    if buf:
        yield name, buf


def pack(encoded: list[tuple[np.ndarray, np.ndarray]]):
    """Yields whole rows; a conversation is never split, the row's tail is padding with no loss."""
    ids, mask = np.full(SEQ, PAD, dtype=np.uint16), np.zeros(SEQ, dtype=np.uint8)
    at = 0
    for a, m in encoded:
        if at + len(a) > SEQ:
            yield ids, mask
            ids, mask = np.full(SEQ, PAD, dtype=np.uint16), np.zeros(SEQ, dtype=np.uint8)
            at = 0
        ids[at:at + len(a)], mask[at:at + len(m)] = a, m
        at += len(a)
    if at:
        yield ids, mask


def build(args) -> int:
    assert MEASURE.is_file(), "run --measure first"
    est = json.loads(MEASURE.read_text(encoding="utf-8"))
    tok = load_tokenizer_for_id("QTok-16k")
    global _NEEDLES
    _NEEDLES = _math_needles(tok)
    train, val = {}, {}
    drops: dict[str, Counter] = defaultdict(Counter)
    df_word, df_thai = Counter(), Counter()
    with Pool(args.workers, initializer=_init_build) as pool:
        for name, spec in SOURCES.items():
            keep = 1.0
            if spec.get("target"):
                keep = min(1.0, spec["target"] / max(est[name]["tokens_est"], 1))
            elif spec.get("target_sup"):
                keep = min(1.0, spec["target_sup"] / max(est[name]["trained_est"], 1))
            has_held = held_rows(name) is not None

            def picked():
                n = 0
                for r in source_rows(name):
                    # group: renderings of one task (think on/off, raw/chat, file pieces) share a split
                    if not has_held and h32("h" + r.get("group", r["id"])) % HELD_MOD == 0:
                        continue
                    if h32(r["id"]) / 2**32 < keep:
                        yield r
                        n += 1
                        if args.limit and n >= args.limit:
                            return

            def held():
                if has_held:
                    yield from held_rows(name)
                    return
                n = 0
                for r in source_rows(name):
                    if h32("h" + r.get("group", r["id"])) % HELD_MOD == 0:
                        yield r
                        n += 1
                        if args.limit and n >= args.limit // 10 + 1:
                            return

            for store, gen in ((train, picked), (val, held)):
                got = []
                for chunk_out in pool.imap(_build_chunk, chunks(name, gen())):
                    for why, a, m, grams, th in chunk_out:
                        if why:
                            drops[name][why] += 1
                            continue
                        got.append((np.frombuffer(a, dtype=np.uint16), np.frombuffer(m, dtype=np.uint8), grams, th))
                        df_word.update(set(grams))
                        df_thai.update(set(th))
                    if len(got) % 50_000 < 256:
                        log(f"{name} {'train' if store is train else 'val'}: {len(got):,} rows")
                store[name] = got
            log(f"{name}: keep {keep:.3f} train {len(train[name]):,} val {len(val[name]):,} drops {dict(drops[name])}")

    stock_word = {g for g, k in df_word.items() if k > dc.MAX_DF}
    stock_thai = {g for g, k in df_thai.items() if k > dc.MAX_DF}

    def clean(name: str, rows):
        for a, m, grams, th in rows:
            n_w = sum(g not in stock_word for g in grams)
            n_t = sum(x not in stock_thai for x in th)
            if n_w >= dc.MIN_WORD_HITS or n_t >= thai.MIN_HITS:
                drops[name]["decontam"] += 1
                continue
            yield a, m

    rng = random.Random(20261102)
    conv: list[tuple[np.ndarray, np.ndarray]] = []
    stats = {}
    for name, spec in SOURCES.items():
        rows = list(clean(name, train[name]))
        repeat = spec.get("repeat", 1)
        conv += rows * repeat
        stats[name] = {"rows": len(rows), "repeat": repeat, "tokens": sum(len(a) for a, _ in rows) * repeat,
                       "trained": int(sum(m.sum() for _, m in rows)) * repeat, "dropped": dict(drops[name])}
        log(f"{name}: {stats[name]}")
    val_conv = [x for name in SOURCES for x in clean(name, val[name])]
    train.clear()
    val.clear()
    rng.shuffle(conv)
    rows = list(pack(conv))
    del conv

    replay = []
    if not args.limit and PROFILE == "sft1":  # SFT2: anneal text was only math-leak scanned, so no LM replay
        pre = ShardSet.from_dir(REPLAY_FROM, split="train")
        want = int(REPLAY_TOKENS / SEQ)
        leaked = 0
        for i in rng.sample(range(len(pre)), min(len(pre), want * 2)):
            row = np.array(pre[i], dtype=np.uint16)
            if _leaks(row):
                leaked += 1
                continue
            replay.append((row, np.ones(SEQ, dtype=np.uint8)))
            if len(replay) == want:
                break
        stats["replay"] = {"rows": len(replay), "tokens": len(replay) * SEQ, "trained": len(replay) * SEQ,
                           "dropped": {"math_leak": leaked}}
        log(f"replay: {stats['replay']}")
    rows += replay
    rng.shuffle(rows)

    args.out.mkdir(parents=True, exist_ok=True)
    common = dict(sequence_length=SEQ, vocab_size=16384, tokenizer_id="QTok-16k", tokenizer_revision="V2",
                  tokenizer_artifact_sha256=Shard(REPLAY_FROM / "train_0000").header.tokenizer_artifact_sha256,
                  pack_config={"framing": "chat_format", "loss": "assistant+eos", "profile": f"p676m_{PROFILE}", "seed": 20261102})
    for k in range(0, len(rows), ROWS_PER_SHARD):
        part = rows[k:k + ROWS_PER_SHARD]
        write_shard((r.tolist() for r, _ in part), args.out / f"train_{k // ROWS_PER_SHARD:04d}", split="train",
                    loss_masks=(m.tolist() for _, m in part), **common)
        log(f"shard {k // ROWS_PER_SHARD} written ({k + len(part):,}/{len(rows):,} rows)")
    vrows = list(pack(val_conv))
    write_shard((r.tolist() for r, _ in vrows), args.out / "validation_chat", split="validation",
                loss_masks=(m.tolist() for _, m in vrows), **common)

    supervised = int(sum(m.sum() for _, m in rows))
    receipt = {"sources": stats, "train_rows": len(rows), "train_tokens": len(rows) * SEQ,
               "supervised_tokens": supervised, "fill": round(sum(s["tokens"] for s in stats.values()) / (len(rows) * SEQ), 4),
               "val_rows": len(vrows), "licence": "NON-COMMERCIAL: includes CC-BY-NC rows", "own_fixes": dict(FIX_COUNTS),
               "stock_windows_ignored": {"word": len(stock_word), "thai": len(stock_thai)}}
    (args.out / "BUILD_RECEIPT.json").write_text(json.dumps(receipt, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in receipt.items() if k != "sources"}), flush=True)
    print(f"{PROFILE.upper()}_BUILD_DONE", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--limit", type=int, default=None, help="rows per source (smoke)")
    ap.add_argument("--workers", type=int, default=3)  # ~0.9 GB RAM each, for the n-gram index
    ap.add_argument("--profile", choices=("sft1", "sft2", "sft3"), default="sft1")
    args = ap.parse_args()
    global PROFILE, SOURCES, MEASURE
    PROFILE = args.profile
    if PROFILE == "sft2":
        SOURCES, MEASURE = SOURCES_SFT2, WORK / "sft2_measure.json"
    if PROFILE == "sft3":
        SOURCES, MEASURE = SOURCES_SFT3, WORK / "sft3_measure.json"
    if args.selftest:
        selftest()
        return 0
    if args.measure:
        return measure(args.workers)
    assert args.out, "--out is required"
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
