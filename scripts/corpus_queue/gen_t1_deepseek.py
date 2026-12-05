#!/usr/bin/env python3
r"""T1 data: original Codeforces-style stdio problems written by DeepSeek (thinking OFF), verified in Docker.

The `thinking` field is written by the teacher as a clean plan (understand -> key idea -> algorithm + cost ->
edge cases -> check the sample -> code plan), not its own raw reasoning: short, correct, no loops.

    python gen_t1_deepseek.py --n 20 --out D:/PQode/M2Data/raw/t1_deepseek_v1 --budget 0.05     # host, API only
    then verify_t1_deepseek.py in pqode-sandbox (see its docstring)

Writes rows.jsonl (chat rows, schema of chat_gemini_v2) and pending.jsonl ({uid, code, brute, tests}) for the
verifier, which writes verified.jsonl + final.jsonl. Pilot 1 (no brute, hand-computed test outputs): 6/17 kept;
the example passed in all 17, the failures were the teacher's own wrong outputs on later tests. Resumable (done ids skipped). Stops at --budget USD (off-peak prices).
The API key is read from DEEPSEEK_API_KEY (env or the Windows user env); it is never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://api.deepseek.com/v1/chat/completions"
PRICE = {"hit": 0.003e-6, "miss": 0.15e-6, "out": 0.6e-6}  # deepseek-flash off-peak USD/token (peak = x2)

TOPICS = [
    "prefix sums", "two pointers", "sliding window", "binary search on the answer", "sorting + greedy",
    "greedy with a priority queue", "stack / monotonic stack", "hash map counting", "string processing",
    "palindromes", "simulation", "math: gcd/lcm", "math: primes and sieve", "math: modular arithmetic",
    "combinatorics with modulo", "bit manipulation", "BFS on a grid", "BFS/DFS on a graph",
    "connected components / DSU", "shortest paths (Dijkstra)", "topological sort", "trees: DFS, subtree sizes",
    "1D dynamic programming", "knapsack-style DP", "DP on strings (LCS/edit distance)", "intervals and sweeps",
    "constructive output with a unique answer", "matrices / 2D arrays", "dates, clocks and time",
    "games (who wins)", "geometry with integers", "brackets", "counting pairs", "minimum/maximum queries",
    "coordinate compression", "digits of numbers",
]
LEVELS = [("easy", 0.4, "300-700"), ("medium", 0.4, "600-1100"), ("hard", 0.2, "900-1500")]
SETTINGS = ["a school", "a shop", "a farm", "a train line", "a game", "a library", "a city map", "a robot",
            "a music playlist", "a sports league", "a bakery", "a space station", "a river", "a chess club",
            "an exam", "a parking lot", "a festival", "a warehouse", "a hiking trail", "a bank queue"]

PROMPT = """Write ONE original competitive-programming problem and its solution as a JSON object.

Topic: {topic}. Story setting: {setting}. Difficulty: {level} (Codeforces ~{rating}).
Statement language: {lang_name}. It must be a NEW problem: do not copy or lightly reword any known problem
(Codeforces, AtCoder, LeetCode, HumanEval, MBPP, LiveCodeBench, USACO).
The output for every input must be unique (no "print any valid answer"); only exact-match checking is used.

JSON keys:
- "statement": the full problem as a user would paste it, in {lang_name}: story, task, Input format, Output format,
  Constraints, one Example with input and output. Plain text, examples in ``` blocks.
- "thinking": IN ENGLISH, {think} tokens. This is the reasoning a strong programmer writes BEFORE coding, already
  clean and correct: 1) what is asked, in one or two lines; 2) the key observation; 3) the algorithm and its time
  complexity vs the constraints; 4) edge cases (n=1, equal values, max sizes, empty answers); 5) walk the example by
  hand and confirm the expected output; 6) a short code plan (fast input via sys.stdin, what to print).
  Solve the problem fully FIRST, then write "thinking" as the final clean plan: every sentence is already correct,
  in order, stated once. Never show a wrong idea and then fix it. Banned words: wait, hmm, actually, hold on, oops,
  "no,", "let me re", "on second thought". No code blocks.
- "answer": in {lang_name}: 2-4 sentences explaining the idea, then exactly ONE ```python block with the full
  solution. The code reads all input from sys.stdin, and either runs at top level or defines main() and calls it
  under if __name__ == "__main__":. Minimal, correct, fast enough for the max constraints.
- "brute": a SEPARATE, obviously-correct slow Python solution (exhaustive search / direct simulation), same stdin
  format, for small inputs only. Written independently of the fast idea: it is used to cross-check the answer.
- "tests": 8-12 objects {{"input": "...", "output": "..."}}: the example first, then SMALL edge cases the brute can
  run in under a second. Outputs may be left as your best guess: they are recomputed by running the code.
"""
RATING = {"easy": "800-1200", "medium": "1300-1700", "hard": "1800-2200"}
CODE_RE = re.compile(r"```python\n(.*?)```", re.S)
HESITATE = re.compile(r"\b(wait|hmm+|hold on|actually|oops|let me re\w*|scratch that|on second thought)\b|\bno,", re.I)


def api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key and os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            key = winreg.QueryValueEx(k, "DEEPSEEK_API_KEY")[0]
    if not key:
        raise SystemExit("DEEPSEEK_API_KEY not set")
    return key


def spec(i: int, seed: int) -> dict:
    """Deterministic per index, so a resumed run asks for the same mix."""
    rnd = random.Random(seed * 1_000_003 + i)
    level = rnd.choices([lv for lv, _, _ in LEVELS], [w for _, w, _ in LEVELS])[0]
    th = rnd.random() < 0.4
    return {"id": f"t1ds-{i:05d}", "topic": rnd.choice(TOPICS), "setting": rnd.choice(SETTINGS), "level": level,
            "lang": "th" if th else "en", "effort": "high" if rnd.random() < 0.7 else "medium"}


def call(key: str, prompt: str, temperature: float) -> tuple[dict, dict]:
    body = {"model": "deepseek-flash", "messages": [{"role": "user", "content": prompt}],
            "thinking": {"type": "disabled"}, "response_format": {"type": "json_object"},
            "temperature": temperature, "max_tokens": 8192}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json",
                                                                   "Authorization": f"Bearer {key}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            return json.loads(d["choices"][0]["message"]["content"]), d.get("usage") or {}
        except Exception as exc:  # noqa: BLE001 - network/JSON hiccups: retry, then give up on this row
            err = exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(str(err)[:200])


REWRITE = """Below is a programming problem, a messy draft of the reasoning, and the final correct solution.
Rewrite the reasoning as the clean plan a strong programmer writes BEFORE coding, in English, as a JSON object
{{"thinking": "..."}}. Keep every correct fact the solution needs, in order: what is asked; the key observation;
the algorithm and its complexity vs the constraints; edge cases; walking the example to its expected output;
a short code plan. Each sentence correct and stated once. Never show a wrong idea and then fix it. Banned words:
wait, hmm, actually, hold on, oops, "no,", "let me re", "on second thought". No code blocks. Similar length to
the draft or shorter.

PROBLEM:
{statement}

DRAFT REASONING:
{thinking}

FINAL SOLUTION:
{answer}
"""


def clean_thinking(key: str, row: dict) -> tuple[str | None, dict]:
    """Rewrite a hesitating draft into a finished plan; the verified code stays as it is."""
    user, asst = row["messages"]
    j, u = call(key, REWRITE.format(statement=user["content"], thinking=asst["thinking"], answer=asst["content"]), 0.3)
    t = str(j.get("thinking", "")).strip()
    ok = len(t) >= 400 and "```" not in t and not HESITATE.search(t)
    return (t if ok else None), u


def cost(u: dict) -> float:
    hit = u.get("prompt_cache_hit_tokens", 0)
    return (hit * PRICE["hit"] + (u.get("prompt_tokens", 0) - hit) * PRICE["miss"]
            + u.get("completion_tokens", 0) * PRICE["out"])


def to_row(s: dict, j: dict) -> dict | None:
    """Shape check only; correctness is the Docker verifier's job."""
    try:
        stmt, think, ans, tests = j["statement"].strip(), j["thinking"].strip(), j["answer"].strip(), j["tests"]
        brute = str(j["brute"]).strip().removeprefix("```python").removesuffix("```").strip()
        tests = [{"input": str(t["input"]), "output": str(t["output"])} for t in tests]
    except (KeyError, TypeError, AttributeError):
        return None
    m = CODE_RE.findall(ans)
    if len(m) != 1 or "stdin" not in m[0] or len(tests) < 5 or "```" in think or len(think) < 400:
        return None
    code = m[0]
    if "def main" in code and "__main__" not in code:
        return None  # the exact failure SFT2 learned (149 LCB answers never called main)
    return {"id": s["id"], "lang": s["lang"], "category": "T1", "effort": s["effort"], "level": s["level"],
            "topic": s["topic"], "source": "deepseek-flash-nothink",
            "messages": [{"role": "user", "content": stmt},
                         {"role": "assistant", "thinking": think, "content": ans}],
            "tests": tests, "_code": code, "_brute": brute}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True, help="problem indices 0..n-1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget", type=float, required=True, help="stop starting new calls at this USD spend")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows_p, pend_p, ledger_p = a.out / "rows.jsonl", a.out / "pending.jsonl", a.out / "ledger.json"
    done = {json.loads(l)["id"] for l in rows_p.open(encoding="utf-8")} if rows_p.exists() else set()
    led = json.loads(ledger_p.read_text()) if ledger_p.exists() else {"usd": 0.0, "calls": 0, "bad": 0, "out_tok": 0}
    todo = [spec(i, a.seed) for i in range(a.n) if f"t1ds-{i:05d}" not in done]
    key, lock, t0 = api_key(), threading.Lock(), time.time()
    print(f"[{time.strftime('%H:%M:%S')}] {len(done)} done, {len(todo)} to go, spent ${led['usd']:.4f}", flush=True)

    def work(s: dict) -> None:
        if led["usd"] >= a.budget:
            return
        lang_name = "Thai" if s["lang"] == "th" else "English"
        think = next(t for lv, _, t in LEVELS if lv == s["level"])
        prompt = PROMPT.format(topic=s["topic"], setting=s["setting"], level=s["level"], rating=RATING[s["level"]],
                               lang_name=lang_name, think=think)
        u2, rewritten = {}, False
        try:
            j, u = call(key, prompt, 1.0)
            row = to_row(s, j)
            if row and HESITATE.search(row["messages"][1]["thinking"]):  # user rule: a finished plan, no U-turns
                t, u2 = clean_thinking(key, row)
                rewritten = True
                if t is None:
                    row = None
                else:
                    row["messages"][1]["thinking"], row["thinking_rewritten"] = t, True
        except RuntimeError as exc:
            u, row = {}, None
            print(f"  {s['id']} api error: {exc}", flush=True)
        with lock:
            led["usd"] += cost(u) + cost(u2)
            led["rewrites"] = led.get("rewrites", 0) + rewritten
            led["calls"] += 1
            led["out_tok"] += u.get("completion_tokens", 0)
            if row is None:
                led["bad"] += 1
            else:
                code, brute = row.pop("_code"), row.pop("_brute")
                with rows_p.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                with pend_p.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"uid": row["id"], "code": code, "brute": brute, "tests": row["tests"]},
                                       ensure_ascii=False) + "\n")
            ledger_p.write_text(json.dumps(led))
            n = led["calls"]
            if n % 10 == 0 or n == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {n} calls, bad {led['bad']}, rewrites {led['rewrites']}, ${led['usd']:.4f}, "
                      f"{led['out_tok'] / max(n, 1):.0f} out tok/call, {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print(f"GEN_DONE ${led['usd']:.4f}", flush=True)


if __name__ == "__main__":
    main()