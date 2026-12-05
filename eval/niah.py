#!/usr/bin/env python3
r"""Needle-in-a-haystack for base checkpoints: can the model fetch one fact from L tokens back?

    python eval/niah.py --checkpoint <dir> --lengths 2048 4096 8192 16384 32768 --out results/niah/<name>.json
    python eval/niah.py --hf D:/PQode/M2Data/baseline_models/Qwen__Qwen3-0.6B-Base ...

Filler: LAMBADA test passages (eval_reserve; read only as filler, nothing trains on it), shuffled
with a fixed seed. Needle: "The secret code of <name> is <6 digits>." placed at depth 0%, 25%, 50%,
75%, 100% of the haystack. Query, completion style so base models can answer: "... The secret code
of <name> is" -> greedy 8 tokens; a hit when the 6 digits appear. Lengths above the model's context
are skipped. Prints timestamped progress; writes hit rates per (length, depth) and per length.
No code is executed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

LAMBADA = Path("D:/PQode/M2Data/eval_reserve/EleutherAI__lambada_openai/data/lambada_test.jsonl")
NAMES = ["Arin", "Bodhi", "Chana", "Dario", "Elin", "Faris", "Gita", "Hoku", "Ines", "Jalen", "Kiri", "Lumi"]
DEPTHS = (0.0, 0.25, 0.5, 0.75, 1.0)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Model:
    def __init__(self, a):
        self.device = a.device
        if a.checkpoint:
            from run_benchmarks import load_pqode
            ad = load_pqode(a.checkpoint, a.device)
            # bf16 like the HF baselines: an fp32 32K KV cache plus torch.cat spilled past 12 GB (~2 min/trial
            # vs 4.4 s); argmax agrees with fp32 on 98% of positions (2026-10-31)
            ad.model.to(torch.bfloat16)
            self.encode, self.decode = ad.tokenizer.encode, ad.tokenizer.decode
            self.context = ad.max_context
            self.cache, self.step = ad.new_kv_cache, ad.cached_logits
            self.hf = None
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import transformers.integrations.sdpa_attention as sdpa
            # Repeat KV heads: on torch 2.6 here enable_gqa only runs on the math kernel (8K: 11.6 GiB,
            # 32K: OOM asking 64 GiB); repeated it is 0.7 s / 2.2 GiB at 8K, 4.5 s / 5.5 GiB at 32K
            sdpa.use_gqa_in_sdpa = lambda *args, **kwargs: False
            tok = AutoTokenizer.from_pretrained(str(a.hf))
            self.hf = AutoModelForCausalLM.from_pretrained(str(a.hf), torch_dtype=torch.bfloat16).to(a.device).eval()
            self.encode = lambda t: tok.encode(t, add_special_tokens=False)
            self.decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
            self.context = int(getattr(self.hf.config, "max_position_embeddings", 32768))

    @torch.no_grad()
    def greedy(self, ids: list[int], n: int) -> str:
        out = []
        if self.hf is None:
            cache = self.cache()
            logits = self.step(torch.tensor([ids], device=self.device), cache)[0, -1]
            for _ in range(n):
                t = int(logits.argmax())
                out.append(t)
                logits = self.step(torch.tensor([[t]], device=self.device), cache)[0, -1]
        else:
            # logits_to_keep=1: full-prompt logits over a 152K vocab spilled past 12 GB at 8K
            r = self.hf(torch.tensor([ids], device=self.device), use_cache=True, logits_to_keep=1)
            past, logits = r.past_key_values, r.logits[0, -1]
            for _ in range(n):
                t = int(logits.argmax())
                out.append(t)
                r = self.hf(torch.tensor([[t]], device=self.device), past_key_values=past, use_cache=True)
                past, logits = r.past_key_values, r.logits[0, -1]
        return self.decode(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path)
    src.add_argument("--hf", type=Path)
    ap.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--trials", type=int, default=4, help="needles per (length, depth)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    m = Model(a)
    texts = [json.loads(l)["text"] for l in LAMBADA.open(encoding="utf-8")]
    rng = random.Random(20261004)
    rng.shuffle(texts)
    filler = m.encode("\n\n".join(texts))
    log(f"model context {m.context}; filler {len(filler):,} tokens")
    cells, start = {}, time.time()
    for L in a.lengths:
        if L > m.context:
            log(f"skip {L}: above the model context")
            continue
        for d in DEPTHS:
            hits = 0
            for t in range(a.trials):
                name, code = rng.choice(NAMES), f"{rng.randrange(10**5, 10**6)}"
                needle = m.encode(f" The secret code of {name} is {code}. ")
                query = m.encode(f"\n\nQuestion: what is the secret code of {name}?\nAnswer: The secret code of {name} is")
                room = L - len(needle) - len(query) - 8     # the 8 answer tokens must fit too
                off = rng.randrange(0, len(filler) - room)
                hay = filler[off:off + room]
                cut = int(len(hay) * d)
                ids = hay[:cut] + needle + hay[cut:] + query
                hits += code in m.greedy(ids, 8)
            cells[f"{L}@{int(d * 100)}"] = hits / a.trials
            log(f"len {L} depth {int(d * 100)}%: {hits}/{a.trials}  ({time.time() - start:.0f}s)")
    per_len = {}
    for key, v in cells.items():
        per_len.setdefault(key.split("@")[0], []).append(v)
    report = {"model": str(a.checkpoint or a.hf), "trials": a.trials, "cells": cells,
              "per_length": {k: round(sum(v) / len(v), 3) for k, v in per_len.items()}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"per length {report['per_length']}")
    log("NIAH_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
