#!/usr/bin/env python3
r"""Full HE+ (164) / MBPP+ (378) in RAW completion mode (no chat template), generation only, runs NO code.

Same prompts, stops and greedy decoding as eval/progress_suite.py (the 20-item numbers in past reports),
but every task. Rows match eval/chat_code_score.py, which scores them inside the Docker sandbox
(base + plus inputs, the evalplus way):

    python eval/raw_code_gen.py --checkpoint <dir> --out results/chat_code/<name>_raw.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval.progress_suite import (HUMANEVAL_STOPS, MBPP_STOPS, greedy_complete,  # noqa: E402
                                 load_humaneval_plus, load_mbpp_plus)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--url", default=None, help="running llama-server (same GGUF); decode there, ~15x faster")
    ap.add_argument("--parallel", type=int, default=4)
    a = ap.parse_args()
    if a.url:
        return via_llama(a)
    from run_benchmarks import load_pqode
    model = load_pqode(a.checkpoint, a.device)
    jobs = [("humaneval_plus", r, r["prompt"], HUMANEVAL_STOPS) for r in load_humaneval_plus()[:a.limit]]
    jobs += [("mbpp_plus", r, r["prompt"].rstrip() + "\n", MBPP_STOPS) for r in load_mbpp_plus()[:a.limit]]
    done = set()
    if a.out.exists():
        done = {json.loads(l)["task_id"] for l in a.out.open(encoding="utf-8") if l.strip()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with a.out.open("a", encoding="utf-8") as fh:
        for i, (bench, row, prompt, stops) in enumerate(jobs, 1):
            if row["task_id"] in done:
                continue
            completion = greedy_complete(model, prompt, a.device, a.max_new_tokens, stops)
            fh.write(json.dumps({"bench": bench, "task_id": row["task_id"], "model": str(a.checkpoint),
                                 "think": "raw", "think_tokens": 0, "forced_close": False,
                                 "answer": prompt + completion}, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 10 == 0 or i == len(jobs):
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    print("GEN_DONE", flush=True)
    return 0


def via_llama(a) -> int:
    """Same prompts/stops; greedy on llama-server from QTok ids (exact tokenization); text cut like greedy_complete."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from eval.progress_suite import truncate_at_stop
    from run_benchmarks import model_config_payload
    from train.tokenizer_qtok import load_tokenizer_for_id
    cfg = model_config_payload(a.checkpoint)
    tok, ctx = load_tokenizer_for_id(cfg["tokenizer_id"]), cfg["native_context"]
    eos = getattr(tok, "eos_id", 2)
    jobs = [("humaneval_plus", r, r["prompt"], HUMANEVAL_STOPS) for r in load_humaneval_plus()[:a.limit]]
    jobs += [("mbpp_plus", r, r["prompt"].rstrip() + "\n", MBPP_STOPS) for r in load_mbpp_plus()[:a.limit]]
    done = set()
    if a.out.exists():
        done = {json.loads(l)["task_id"] for l in a.out.open(encoding="utf-8") if l.strip()}
    todo = [j for j in jobs if j[1]["task_id"] not in done]

    def one(job):
        bench, row, prompt, stops = job
        ids = tok.encode(prompt)[-(ctx - a.max_new_tokens):]
        body = {"prompt": ids, "n_predict": a.max_new_tokens, "temperature": 0, "top_k": 1,
                "return_tokens": True, "cache_prompt": False}
        req = urllib.request.Request(a.url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.loads(r.read())["tokens"]
        out = out[:next((i for i, t in enumerate(out) if t == eos), len(out))]
        completion = truncate_at_stop(tok.decode(out), stops)
        return {"bench": bench, "task_id": row["task_id"], "model": str(a.checkpoint), "think": "raw",
                "think_tokens": 0, "forced_close": False, "answer": prompt + completion, "backend": "llama.cpp"}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with a.out.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(a.parallel) as ex:
        for i, row in enumerate(ex.map(one, todo), 1):
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print("GEN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
