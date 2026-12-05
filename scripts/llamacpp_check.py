#!/usr/bin/env python3
r"""Check a running llama-server (GGUF from llamacpp_convert.py) against the PQode checkpoint.

    python scripts/llamacpp_check.py <checkpoint> [--url http://127.0.0.1:8091]

1. Tokenizer drift: llama.cpp's /tokenize vs QTok-16k on held-out th/en/code docs
   (the GGUF uses the nearest built-in pre-tokenizer, see llamacpp_convert.py).
2. Greedy agreement: the same prompt ids, 64 greedy tokens from the server vs the
   PyTorch model in fp32. Exact ids means the GGUF is the same model; f16/q8_0
   may drift late in a sequence, which is reported, not failed.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from eval.progress_suite import greedy_complete, load_held_docs  # noqa: E402
from run_benchmarks import load_pqode, resolve_checkpoint  # noqa: E402

PROMPTS = ("ประเทศไทยมีภูมิอากาศแบบร้อนชื้น เพราะ", "The main causes of the French Revolution were",
           "def is_prime(n: int) -> bool:\n    ", "สูตรการหาพื้นที่วงกลมคือ", "import numpy as np\n\ndef softmax(x):\n")


def post(url: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args()
    model = load_pqode(resolve_checkpoint(a.checkpoint), "cuda")

    print("tokenizer drift (llama.cpp k2-horizon pre-tokenizer vs QTok-16k):")
    for dom, docs in load_held_docs(40, 3000).items():
        same = q_tok = l_tok = 0
        for d in docs:
            q = model.encode(d)
            lt = post(a.url, "/tokenize", {"content": d, "add_special": False})["tokens"]
            same += q == lt
            q_tok += len(q)
            l_tok += len(lt)
        print(f"  {dom:8} docs identical {same}/{len(docs)}  tokens qtok {q_tok:,} llama {l_tok:,} "
              f"({100 * (l_tok - q_tok) / q_tok:+.2f}%)", flush=True)

    print(f"greedy agreement, {a.n} tokens from the same prompt ids:")
    for p in PROMPTS:
        ids = model.encode(p)
        ref = model.encode(greedy_complete(model, p, "cuda", a.n, []))[: a.n]
        out = post(a.url, "/completion", {"prompt": ids, "n_predict": a.n, "temperature": 0, "top_k": 1,
                                          "return_tokens": True, "cache_prompt": False})
        got = out["tokens"][: a.n]
        first = next((i for i, (x, y) in enumerate(zip(ref, got)) if x != y), min(len(ref), len(got)))
        print(f"  same first {first}/{min(len(ref), len(got))}  {p[:28]!r}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
