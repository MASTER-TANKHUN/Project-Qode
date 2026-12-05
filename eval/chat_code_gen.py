#!/usr/bin/env python3
r"""Post-train code benchmarks in CHAT mode, think-on and think-off (user 2026-10-04: "let it think").

Phase 1 of 2, on the GPU. Generates one answer per problem and writes candidates; it runs NO code.
Phase 2 (eval/chat_code_score.py) executes the answers inside the Docker sandbox.

    python eval/chat_code_gen.py --checkpoint <dir> --think on  --out results/chat_code/<name>_think.jsonl
    python eval/chat_code_gen.py --checkpoint <dir> --think off --out results/chat_code/<name>_nothink.jsonl
    python eval/chat_code_gen.py --hf D:/PQode/M2Data/baseline_models/Qwen__Qwen3-0.6B --think on ...

Think on: the prompt ends with ``<think>``; the model thinks up to --think-budget tokens. If it has not
closed the block by then, ``</think>`` is forced (budget forcing) and it answers within --answer-budget.
Think off: the prompt ends with an empty ``<think></think>``, the same trick Qwen3 uses for no-think.
HF baselines go through their own chat template (``enable_thinking`` for Qwen3) and the same budgets.

Benches: humaneval_plus, mbpp_plus (full sets), livecodebench (problems dated on/after --lcb-after,
all difficulties; the date keeps it after our training cutoff). Greedy decoding (pass@1).
Each row: bench, task_id, think, think_tokens, forced_close, answer (text after the think block).
Resumable (task ids already in --out are skipped); timestamped progress every 10 problems.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

EVAL = Path("D:/PQode/M2Data/eval_reserve/code_benchmarks")
LCB_FILES = sorted(Path("D:/PQode/M2Data/hf_cache/hub/datasets--livecodebench--code_generation_lite/snapshots")
                   .glob("*/test*.jsonl"))

FMT = "Return the complete solution in one ```python code block."


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- problems
def problems(benches: list[str], lcb_after: str) -> list[dict[str, Any]]:
    out = []
    if "humaneval_plus" in benches:
        with gzip.open(EVAL / "evalplus/HumanEvalPlus-v0.1.10.jsonl.gz", "rt", encoding="utf-8") as fh:
            for r in map(json.loads, fh):
                out.append({"bench": "humaneval_plus", "task_id": r["task_id"],
                            "user": "Complete this Python function. Keep the signature.\n\n```python\n"
                                    f"{r['prompt'].rstrip()}\n```\n\n{FMT}"})
    if "mbpp_plus" in benches:
        with gzip.open(EVAL / "evalplus/MbppPlus-v0.2.0.jsonl.gz", "rt", encoding="utf-8") as fh:
            for r in map(json.loads, fh):
                out.append({"bench": "mbpp_plus", "task_id": r["task_id"],
                            "user": f"{r['prompt'].strip()}\n\n{FMT}"})
    if "livecodebench" in benches:
        seen = set()
        for path in LCB_FILES:
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    if r["contest_date"][:10] < lcb_after or r["question_id"] in seen:
                        continue
                    seen.add(r["question_id"])
                    if r["starter_code"].strip():
                        how = ("Complete the class below.\n\n```python\n" + r["starter_code"].rstrip() + "\n```")
                    else:
                        how = "Read the input from standard input and print the answer."
                    out.append({"bench": "livecodebench", "task_id": r["question_id"],
                                "difficulty": r["difficulty"], "contest_date": r["contest_date"][:10],
                                "user": f"{r['question_content'].strip()}\n\n{how}\n\n{FMT}"})
    return out


# ---------------------------------------------------------------- models
class PQodeChat:
    def __init__(self, checkpoint: Path, device: str):
        from run_benchmarks import load_pqode
        from train import chat_format as cf
        self.cf, self.adapter, self.device = cf, load_pqode(checkpoint, device), device
        self.tok = self.adapter.tokenizer
        self.think_end, self.stops = cf.THINK_END, {cf.IM_END, cf.EOS}
        self.context = self.adapter.max_context

    def prompt_ids(self, user: str, think: bool) -> list[int]:
        ids = self.cf.generation_prompt(self.tok, [{"role": "user", "content": user}],
                                        effort="high" if think else "low", think=True)
        return ids if think else ids + [self.cf.THINK_END]

    def start(self, ids: list[int]):
        cache = self.adapter.new_kv_cache()
        t = torch.tensor([ids], device=self.device)
        return cache, self.adapter.cached_logits(t, cache)[0, -1]

    def step(self, state, token: int):
        cache, _ = state
        logits = self.adapter.cached_logits(torch.tensor([[token]], device=self.device), cache)[0, -1]
        return cache, logits

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)


class HFChat:
    def __init__(self, path: Path, device: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=torch.bfloat16).to(device).eval()
        self.device = device
        self.think_end = self.tok.convert_tokens_to_ids("</think>")
        self.stops = {i for i in (self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")) if i is not None}
        self.context = int(getattr(self.model.config, "max_position_embeddings", 32768))

    def prompt_ids(self, user: str, think: bool) -> list[int]:
        kw = {"enable_thinking": think} if "enable_thinking" in (self.tok.chat_template or "") else {}
        text = self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                            add_generation_prompt=True, **kw)
        return self.tok.encode(text, add_special_tokens=False)

    @torch.no_grad()
    def start(self, ids: list[int]):
        out = self.model(torch.tensor([ids], device=self.device), use_cache=True)
        return out.past_key_values, out.logits[0, -1].float()

    @torch.no_grad()
    def step(self, state, token: int):
        out = self.model(torch.tensor([[token]], device=self.device), past_key_values=state[0], use_cache=True)
        return out.past_key_values, out.logits[0, -1].float()

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)


@torch.no_grad()
def generate(m, user: str, think: bool, think_budget: int, answer_budget: int) -> dict[str, Any]:
    ids = m.prompt_ids(user, think)
    room = m.context - len(ids) - answer_budget - 1
    budget = max(0, min(think_budget, room)) if think else 0
    state = m.start(ids)
    thinking, answer, forced = [], [], False
    in_think = think
    while True:
        nxt = int(state[1].argmax().item())
        if in_think:
            if nxt == m.think_end:
                in_think = False
            elif len(thinking) >= budget:
                nxt, in_think, forced = m.think_end, False, True     # budget forcing
            elif nxt in m.stops:
                break                                                # ended without an answer
            else:
                thinking.append(nxt)
            state = m.step(state, nxt)
            continue
        if nxt in m.stops or len(answer) >= answer_budget:
            break
        answer.append(nxt)
        state = m.step(state, nxt)
    return {"think_tokens": len(thinking), "forced_close": forced, "answer": m.decode(answer)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path)
    src.add_argument("--hf", type=Path)
    ap.add_argument("--think", choices=("on", "off"), required=True)
    ap.add_argument("--think-budget", type=int, default=4096)
    ap.add_argument("--answer-budget", type=int, default=1024)
    ap.add_argument("--bench", nargs="+", default=["humaneval_plus", "mbpp_plus", "livecodebench"])
    ap.add_argument("--lcb-after", default="2024-08-01")
    ap.add_argument("--limit", type=int, default=None, help="first N problems per bench (smoke tests)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    probs = problems(a.bench, a.lcb_after)
    if a.limit:
        kept, per = [], {}
        for p in probs:
            per[p["bench"]] = per.get(p["bench"], 0) + 1
            if per[p["bench"]] <= a.limit:
                kept.append(p)
        probs = kept
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.exists():
        done = {(r["bench"], r["task_id"]) for r in map(json.loads, a.out.open(encoding="utf-8"))}
    todo = [p for p in probs if (p["bench"], p["task_id"]) not in done]
    m = PQodeChat(a.checkpoint, a.device) if a.checkpoint else HFChat(a.hf, a.device)
    model_name = str(a.checkpoint or a.hf)
    log(f"{model_name}: think {a.think}, {len(todo)} of {len(probs)} problems to go")
    start = time.time()
    with open(a.out, "a", encoding="utf-8") as fh:
        for i, p in enumerate(todo, 1):
            r = generate(m, p["user"], a.think == "on", a.think_budget, a.answer_budget)
            row = {k: v for k, v in p.items() if k != "user"}
            row.update(model=model_name, think=a.think, think_budget=a.think_budget, **r)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 10 == 0 or i == len(todo):
                log(f"{i}/{len(todo)} ({(time.time() - start) / i:.1f}s per problem)")
    log("GEN_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
