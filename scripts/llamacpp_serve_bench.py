#!/usr/bin/env python3
r"""End-to-end decode speed of llama-server configurations, greedy, single stream.

    python scripts/llamacpp_serve_bench.py

Each config starts its own llama-server, sends the same prompts (QTok ids, so
tokenization is exact), and reports generated tokens/s from the server's own
timings. Speculative configs must reproduce the baseline's greedy tokens
exactly; any mismatch is printed.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO)]
from train.tokenizer_qtok import load_qtok  # noqa: E402

LL = Path("D:/PQode/llamacpp")
G = LL / "gguf"
PORT = 8093
N = 256
PROMPTS = (
    "ประเทศไทยมีภูมิอากาศแบบร้อนชื้น เพราะ",
    "The main causes of the French Revolution were",
    "def is_prime(n: int) -> bool:\n    ",
    "สูตรการหาพื้นที่วงกลมคือ",
    "import numpy as np\n\ndef softmax(x):\n",
    "class LinkedList:\n    def __init__(self):\n        self.head = None\n\n    def append(self, value):\n",
)
BASE = ["-ngl", "99", "-c", "4096", "-np", "1", "-fa", "on"]
CONFIGS = {
    "f16": ["-m", G / "p676m_3842-f16.gguf"],
    "q8_0": ["-m", G / "p676m_3842-q8_0.gguf"],
    "Q4_K_M": ["-m", G / "p676m_3842-Q4_K_M.gguf"],
    "q8_0 + draft p138m (n4)": ["-m", G / "p676m_3842-q8_0.gguf", "-md", G / "p138m-q8_0.gguf", "-ngld", "99",
                                "--spec-type", "draft-simple", "--spec-draft-n-max", "4"],
    "q8_0 + draft p138m (n8)": ["-m", G / "p676m_3842-q8_0.gguf", "-md", G / "p138m-q8_0.gguf", "-ngld", "99",
                                "--spec-type", "draft-simple", "--spec-draft-n-max", "8"],
    "q8_0 + ngram-mod": ["-m", G / "p676m_3842-q8_0.gguf", "--spec-type", "ngram-mod"],
}


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def wait_ready(proc: subprocess.Popen) -> None:
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if b"ok" in r.read():
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("llama-server not ready")


def main() -> int:
    only = set(sys.argv[1:])
    tok = load_qtok()
    ids = [tok.encode(p) for p in PROMPTS]
    reference: list[list[int]] | None = None
    for name, args in CONFIGS.items():
        if only and name not in only:
            continue
        log = open(LL / "serve_bench.log", "a", encoding="utf-8")
        proc = subprocess.Popen([str(LL / "bin/llama-server.exe"), *map(str, args), *BASE,
                                 "--host", "127.0.0.1", "--port", str(PORT)], stdout=log, stderr=log)
        try:
            wait_ready(proc)
            post("/completion", {"prompt": ids[0], "n_predict": 16, "temperature": 0, "top_k": 1})  # warm-up
            rates, outs, accepted = [], [], []
            for p in ids:
                r = post("/completion", {"prompt": p, "n_predict": N, "temperature": 0, "top_k": 1,
                                         "return_tokens": True, "cache_prompt": False, "ignore_eos": True})
                rates.append(r["timings"]["predicted_per_second"])
                outs.append(r["tokens"])
                if "draft_n" in r["timings"]:
                    accepted.append((r["timings"].get("draft_n_accepted", 0), r["timings"]["draft_n"]))
            mean = sum(rates) / len(rates)
            note = ""
            if accepted:
                a, d = map(sum, zip(*accepted))
                note = f"  draft accepted {a}/{d} ({100 * a / max(d, 1):.0f}%)"
            if name.startswith("q8_0") and reference is None:
                reference = outs
            if reference is not None and name.startswith("q8_0 +"):
                same = sum(o == ref for o, ref in zip(outs, reference))
                note += f"  same tokens as q8_0: {same}/{len(outs)}"
            per = " ".join(f"{x:.0f}" for x in rates)
            print(f"{name:26} {mean:7.1f} tok/s  (per prompt {per}){note}", flush=True)
        finally:
            proc.terminate()
            proc.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
