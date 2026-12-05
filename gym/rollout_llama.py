#!/usr/bin/env python3
r"""Rollouts for SFT round 2 (user-approved 2026-11-30): K sampled think-on answers per gym task from a running
llama-server. Generation ONLY: no answer is executed here. Verify with gym/rollout_verify.py inside Docker.

    python gym/rollout_llama.py --checkpoint <dir> --tasks D:/PQode/M2Data/gym_v1/F1_kodcode.jsonl:300 \
        D:/PQode/M2Data/gym_v1/F6_math_generated.jsonl:200 --samples 4 --out D:/PQode/M2Data/rollouts/r1/cands.jsonl

``file:N`` picks N train-split tasks at random (seed fixed). One output row per task: the task itself plus
``samples`` = [{thinking, answer, think_tokens, forced_close, finished}]. Resumable by task_id.
Same prompt ids as chat_code_gen (effort high, think on), so tokenization is exact.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train import chat_format as cf  # noqa: E402
from train.tokenizer_qtok import load_tokenizer_for_id  # noqa: E402
from run_benchmarks import model_config_payload  # noqa: E402

DEF = re.compile(r"^def (\w+)\(", re.M)


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def user_text(task: dict) -> str:
    text = task["prompt"][-1]["content"]
    # KodCode prompts often omit the function name the hidden tests call; name it from the reference.
    if task["verifier"]["name"] == "py_tests" and task.get("reference"):
        names = DEF.findall(task["reference"])
        if names and f"{names[0]}(" not in text and f"`{names[0]}`" not in text:
            text += f"\n\nName the function `{names[0]}`."
    return text


def pick(spec: str, seed: int) -> list[dict]:
    path, n = spec.rsplit(":", 1)
    # chat tasks only: completion-mode tasks (34% of F1) have a raw string prompt and no chat turn to sample
    rows = [r for r in map(json.loads, open(path, encoding="utf-8"))
            if r.get("split") == "train" and r.get("prompt_mode") == "chat"]
    random.Random(seed).shuffle(rows)
    return rows[:int(n)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", required=True, help="file.jsonl:N")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--think-budget", type=int, default=3072)
    ap.add_argument("--answer-budget", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-think", type=int, default=0, help="force at least N think tokens (0 = off)")
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tok = load_tokenizer_for_id(model_config_payload(a.checkpoint)["tokenizer_id"])
    stops = {cf.IM_END, cf.EOS}
    tasks = [t for spec in a.tasks for t in pick(spec, a.seed)]
    done = set()
    if a.out.exists():
        done = {json.loads(l)["task"]["task_id"] for l in a.out.open(encoding="utf-8") if l.strip()}
    todo = [t for t in tasks if t["task_id"] not in done]

    def sample(ids: list[int], k: int) -> dict:
        common = {"temperature": a.temperature, "top_p": a.top_p, "top_k": 0, "seed": a.seed + k,
                  "return_tokens": True, "cache_prompt": True}
        head = []
        if a.min_think:   # SFT2r closes </think> at once on code: ban the close/stop tokens for the first N tokens
            head = post(a.url, {"prompt": ids, "n_predict": a.min_think, **common,
                                "logit_bias": [[cf.THINK_END, False], *[[s, False] for s in stops]]})["tokens"]
        out = head + post(a.url, {"prompt": ids + head, "n_predict": a.think_budget - len(head), **common})["tokens"]
        end = next((i for i, t in enumerate(out) if t == cf.THINK_END or t in stops), None)
        if end is not None and out[end] in stops:
            return {"thinking": tok.decode(out[:end]), "answer": "", "think_tokens": end, "forced_close": False,
                    "finished": False}
        thinking, forced = (out, True) if end is None else (out[:end], False)
        out = post(a.url, {"prompt": ids + thinking + [cf.THINK_END], "n_predict": a.answer_budget, **common})["tokens"]
        cut = next((i for i, t in enumerate(out) if t in stops), None)
        return {"thinking": tok.decode(thinking), "answer": tok.decode(out[:cut]), "think_tokens": len(thinking),
                "forced_close": forced, "finished": cut is not None}

    def one(task: dict) -> dict:
        user = user_text(task)
        ids = cf.generation_prompt(tok, [{"role": "user", "content": user}], effort="high", think=True)
        return {"task": task, "user": user, "samples": [sample(ids, k) for k in range(a.samples)]}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {len(todo)} of {len(tasks)} tasks to go, {a.samples} samples each", flush=True)
    # Checkpoint = the output file: each task is appended + fsynced the moment it finishes (any order), so a crash
    # loses only tasks still in flight; a rerun skips every task_id already in the file. A failing task is logged
    # and skipped (retried on the next run) instead of killing the run.
    failed = 0
    with open(a.out, "a", encoding="utf-8") as fh, ThreadPoolExecutor(a.parallel) as ex:
        futs = {ex.submit(one, t): t["task_id"] for t in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001 - server hiccup, bad task: skip, retry next run
                failed += 1
                print(f"[{time.strftime('%H:%M:%S')}] TASK_FAILED {futs[fut]}: {type(e).__name__}: {e}", flush=True)
                continue
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} ({el:.0f}s, {el / i:.1f}s per task, "
                      f"failed {failed})", flush=True)
    if failed:
        print(f"ROLLOUT_GEN_INCOMPLETE {failed} failed: rerun the same command to retry them", flush=True)
        return 1
    print("ROLLOUT_GEN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
