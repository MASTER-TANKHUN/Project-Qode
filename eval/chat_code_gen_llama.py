#!/usr/bin/env python3
r"""eval/chat_code_gen.py, think OFF only, decoded by a running llama-server (~15x faster than the PyTorch loop).

Prompts are QTok ids built exactly as chat_code_gen.PQodeChat.prompt_ids (so tokenization is exact); greedy
(top_k 1); the answer is cut at the first IM_END/EOS id. Same output rows, scored by eval/chat_code_score.py.
Start the server first, e.g.:

    D:/PQode/llamacpp/bin/llama-server.exe -m D:/PQode/llamacpp/gguf/<name>-f16.gguf -ngl 99 -c 16384 -np 4 -fa on --port 8091
    python eval/chat_code_gen_llama.py --checkpoint <dir> --bench humaneval_plus mbpp_plus --out results/chat_code/<name>_nothink.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval.chat_code_gen import problems  # noqa: E402
from train import chat_format as cf  # noqa: E402
from train.tokenizer_qtok import load_tokenizer_for_id  # noqa: E402
from run_benchmarks import model_config_payload  # noqa: E402


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True, help="for the tokenizer id and the row's model name")
    ap.add_argument("--bench", nargs="+", default=["humaneval_plus", "mbpp_plus"])
    ap.add_argument("--answer-budget", type=int, default=1024)
    ap.add_argument("--think", choices=("on", "off"), default="off")
    ap.add_argument("--think-budget", type=int, default=4096)
    # "plain": think off as most SFT1 rows were built (effort auto, no <think></think>) to measure the prefix mismatch
    ap.add_argument("--prefix", choices=("bench", "plain"), default="bench")
    ap.add_argument("--effort", choices=("low", "medium", "high", "auto"), default=None,
                    help="think-on effort (default high); SFT1 KodCode R1 rows were medium, competitive high")
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hf", type=Path, default=None, help="HF baseline dir: its own chat template, think off only")
    ap.add_argument("--hf-format", choices=("chat", "base"), default="chat")
    a = ap.parse_args()
    if a.hf:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(a.hf))
    else:
        tok = load_tokenizer_for_id(model_config_payload(a.checkpoint)["tokenizer_id"])
    probs = problems(a.bench, "2024-08-01")
    if a.limit:
        per: dict[str, int] = {}
        probs = [p for p in probs if per.__setitem__(p["bench"], per.get(p["bench"], 0) + 1) or per[p["bench"]] <= a.limit]
    done = set()
    if a.out.exists():
        done = {(r["bench"], r["task_id"]) for r in map(json.loads, a.out.open(encoding="utf-8"))}
    todo = [p for p in probs if (p["bench"], p["task_id"]) not in done]
    stops = {cf.IM_END, cf.EOS}
    if a.hf:
        v = tok.get_vocab()
        stops = {tok.eos_token_id, *(v[t] for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>") if t in v)}

    def gen(ids: list[int], n: int) -> list[int]:
        return post(a.url, {"prompt": ids, "n_predict": n, "temperature": 0, "top_k": 1,
                            "return_tokens": True, "cache_prompt": False})["tokens"]

    def one(p: dict) -> dict:
        # same ids and budget forcing as chat_code_gen.PQodeChat.prompt_ids + generate()
        if a.hf:   # baseline: own template, Qwen3 no-think switch, answer only
            if a.hf_format == "base":   # LCB's own base-model prompt; Qwen3-Base loops on its chat template
                text = f"### Question:\n{p['user']}\n\n### Answer: (use the provided format with backticks)\n"
            else:
                text = tok.apply_chat_template([{"role": "user", "content": p["user"]}], add_generation_prompt=True,
                                               enable_thinking=False, tokenize=False)
            out = gen(tok(text, add_special_tokens=False)["input_ids"], a.answer_budget)
            row = {k: v for k, v in p.items() if k != "user"}
            row.update(model=str(a.hf), think="off", think_budget=0, think_tokens=0, forced_close=False, backend="llama.cpp",
                       answer=tok.decode(out[:next((i for i, t in enumerate(out) if t in stops), len(out))]))
            return row
        think = a.think == "on"
        plain = a.prefix == "plain" and not think
        ids = cf.generation_prompt(tok, [{"role": "user", "content": p["user"]}],
                                   effort="auto" if plain else (a.effort or "high") if think else "low", think=not plain)
        thinking, forced, answer = ([] if not plain else None), False, []
        if plain:
            out = gen(ids, a.answer_budget)
            answer = out[:next((i for i, t in enumerate(out) if t in stops), len(out))]
        if think:
            out = gen(ids, a.think_budget)
            end = next((i for i, t in enumerate(out) if t == cf.THINK_END or t in stops), None)
            if end is None:
                thinking, forced = out[:a.think_budget], True
            else:
                thinking = out[:end]
                if out[end] in stops:   # ended without an answer
                    thinking = None
        if thinking is not None:
            out = gen(ids + (thinking or []) + [cf.THINK_END], a.answer_budget)
            answer = out[:next((i for i, t in enumerate(out) if t in stops), len(out))]
        row = {k: v for k, v in p.items() if k != "user"}
        row.update(model=str(a.checkpoint), think=a.think, think_budget=a.think_budget if think else 0,
                   think_tokens=len(thinking or []), forced_close=forced,
                   answer=tok.decode(answer), backend="llama.cpp")
        return row

    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {len(todo)} of {len(probs)} to go", flush=True)
    with open(a.out, "a", encoding="utf-8") as fh, ThreadPoolExecutor(a.parallel) as ex:
        for i, row in enumerate(ex.map(one, todo), 1):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print("GEN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
