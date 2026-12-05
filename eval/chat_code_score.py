#!/usr/bin/env python3
r"""Phase 2 of the chat code benchmarks: execute the generated answers INSIDE the Docker sandbox only.

    docker run --rm --network none --memory 8g --cpus 8 \
        -v "<pqode>:/code:ro" -v "D:/PQode/M2Data/eval_reserve:/eval:ro" \
        -v "D:/PQode/M2Data/hf_cache/hub/datasets--livecodebench--code_generation_lite/snapshots:/lcb:ro" \
        -v "<pqode>/results/chat_code:/out" \
        pqode-sandbox python -u /code/eval/chat_code_score.py /out/<name>_think.jsonl --workers 8

HumanEval+ / MBPP+: the evalplus way. Every base + plus input is run through the canonical solution and
the candidate in one subprocess; outputs must match (floats within the task's atol, else 1e-6).
LiveCodeBench: public + private tests (private ones are base64/zlib/pickle; unpickled here, in the
sandbox, never on the host). stdin tests compare whitespace-split output; functional tests call
``Solution().<method>(*args)`` and compare JSON values.

Writes ``<input>.scores.json``: pass@1 per bench (x/N), and think stats (mean think tokens, forced closes).
"""

from __future__ import annotations

import argparse
import base64
import glob
import gzip
import json
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

FENCE = re.compile(r"```(?:python|py|python3)?\s*\n(.*?)```", re.S)
EVAL, LCB = Path("/eval/code_benchmarks"), Path("/lcb")
TIMEOUT_EVALPLUS, TIMEOUT_LCB_TEST = 120, 10
EXCLUDE = Path("/out/evalplus_excluded.json")   # written by --self-test; results/chat_code is mounted at /out
DETAIL = False   # --self-test: return (ok, returncode, stdout tail) so reference failures can be read

EVALPLUS_RUNNER = r'''
import json, math, sys
data = json.load(open(sys.argv[1]))
ref, cand = {}, {}
exec(data["canonical"], ref)
exec(data["candidate"], cand)
f_ref, f_cand = ref[data["entry"]], cand[data["entry"]]
atol = data["atol"] or 1e-6
def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=atol)
        except Exception:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b
import copy
for i, args in enumerate(data["inputs"]):
    want = f_ref(*copy.deepcopy(args))
    got = f_cand(*copy.deepcopy(args))
    if not same(want, got):
        print("FAIL", i); sys.exit(1)
print("PASS")
'''


def code_of(answer: str) -> str:
    blocks = FENCE.findall(answer or "")
    return blocks[-1] if blocks else (answer or "")


def load_evalplus() -> dict[tuple[str, str], dict]:
    out = {}
    for bench, name in (("humaneval_plus", "HumanEvalPlus-v0.1.10.jsonl.gz"), ("mbpp_plus", "MbppPlus-v0.2.0.jsonl.gz")):
        with gzip.open(EVAL / "evalplus" / name, "rt", encoding="utf-8") as fh:
            for r in map(json.loads, fh):
                out[(bench, r["task_id"])] = r
    return out


def load_lcb(ids: set[str]) -> dict[str, dict]:
    out = {}
    for path in sorted(glob.glob(str(LCB / "*" / "test*.jsonl"))):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["question_id"] in ids and r["question_id"] not in out:
                    tests = json.loads(r["public_test_cases"])
                    try:
                        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(r["private_test_cases"]))))
                    except Exception:  # noqa: BLE001 - older rows store plain JSON
                        priv = json.loads(r["private_test_cases"])
                    out[r["question_id"]] = {"starter": r["starter_code"], "tests": tests + priv,
                                             "metadata": json.loads(r.get("metadata") or "{}")}
    return out


def run(cmd: list[str], cwd: str, stdin: str = "", timeout: int = 10) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=cwd, input=stdin, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return -9, ""


def score_evalplus(job: tuple[dict, dict]) -> bool:
    row, task = job
    code = code_of(row["answer"])
    prompt_imports = "\n".join(l for l in task["prompt"].splitlines() if l.startswith(("import ", "from ")))
    data = {"canonical": prompt_imports + "\n" + task["prompt"] + task["canonical_solution"]
            if row["bench"] == "humaneval_plus" else task["prompt"] + "\n" + task["canonical_solution"],
            "candidate": prompt_imports + "\n" + code, "entry": task["entry_point"],
            "atol": task.get("atol") or 0,
            # one MBPP+ task stores plus_input as an empty dict
            "inputs": list(task["base_input"] or []) + (task["plus_input"] if isinstance(task["plus_input"], list) else [])}
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "data.json").write_text(json.dumps(data), encoding="utf-8")
        Path(tmp, "run.py").write_text(EVALPLUS_RUNNER, encoding="utf-8")
        rc, out = run([sys.executable, "run.py", "data.json"], tmp, timeout=TIMEOUT_EVALPLUS)
    ok = rc == 0 and out.strip().endswith("PASS")
    return ok if not DETAIL else (ok, rc, out.strip()[-80:])


def _detail(job: tuple[dict, dict]):
    global DETAIL
    DETAIL = True
    return score_evalplus(job)


def score_lcb(job: tuple[dict, dict]) -> bool:
    row, task = job
    code = code_of(row["answer"])
    with tempfile.TemporaryDirectory() as tmp:
        if not task["starter"].strip():
            Path(tmp, "cand.py").write_text(code, encoding="utf-8")
            for t in task["tests"]:
                rc, out = run([sys.executable, "cand.py"], tmp, stdin=t["input"], timeout=TIMEOUT_LCB_TEST)
                if rc != 0 or out.split() != t["output"].split():
                    return False
            return True
        method = re.search(r"def (\w+)\(self", task["starter"]).group(1)
        for i, t in enumerate(task["tests"]):
            args = ", ".join(l for l in t["input"].split("\n") if l.strip())
            src = ("from typing import *\nimport math, collections, itertools, heapq, bisect, functools\n" + code +
                   f"\n\nimport json\n_got = Solution().{method}({args})\n"
                   f"print('OK' if json.loads(json.dumps(_got)) == json.loads({t['output']!r}) else 'BAD')\n")
            Path(tmp, f"t{i}.py").write_text(src, encoding="utf-8")
            rc, out = run([sys.executable, f"t{i}.py"], tmp, timeout=TIMEOUT_LCB_TEST)
            if rc != 0 or out.strip().splitlines()[-1:] != ["OK"]:
                return False
        return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--self-test", action="store_true",
                    help="replace every HumanEval+/MBPP+ answer with its canonical solution: all must pass")
    a = ap.parse_args()
    rows = [json.loads(l) for l in a.candidates.open(encoding="utf-8")]
    ep = load_evalplus()
    if a.self_test:
        rows = [r for r in rows if r["bench"] != "livecodebench"]
        for r in rows:
            t = ep[(r["bench"], r["task_id"])]
            body = t["prompt"] + t["canonical_solution"] if r["bench"] == "humaneval_plus" else t["canonical_solution"]
            r["answer"] = f"```python\n{body}\n```"
        a.candidates = a.candidates.with_name(a.candidates.stem + "_selftest.jsonl")
        with Pool(a.workers) as pool:
            res = pool.map(_detail, [(r, ep[(r["bench"], r["task_id"])]) for r in rows])
        bad = [(r["task_id"], rc, tail) for r, (ok, rc, tail) in zip(rows, res) if not ok]
        print(f"self-test: {len(rows) - len(bad)}/{len(rows)} references pass")
        for b in bad:
            print("  FAIL", b)
        # Tasks whose own reference fails here (evalplus converts some MBPP inputs to tuples by a
        # hard-coded list we do not have) are excluded for EVERY model, so scores stay comparable.
        EXCLUDE.write_text(json.dumps(sorted(t for t, _, _ in bad), indent=1), encoding="utf-8")
        return 0
    excluded = set(json.loads(EXCLUDE.read_text(encoding="utf-8"))) if EXCLUDE.exists() else set()
    rows = [r for r in rows if r["bench"] == "livecodebench" or r["task_id"] not in excluded]
    lcb = load_lcb({r["task_id"] for r in rows if r["bench"] == "livecodebench"})
    jobs, fns = [], []
    for r in rows:
        if r["bench"] == "livecodebench":
            jobs.append((r, lcb[r["task_id"]]))
            fns.append(score_lcb)
        else:
            jobs.append((r, ep[(r["bench"], r["task_id"])]))
            fns.append(score_evalplus)
    with Pool(a.workers) as pool:
        res = [pool.apply_async(f, (j,)) for f, j in zip(fns, jobs)]
        passed = [x.get() for x in res]
    agg: dict[str, dict] = defaultdict(lambda: {"n": 0, "pass": 0, "think_tokens": 0, "forced": 0})
    for r, ok in zip(rows, passed):
        for key in (r["bench"], f"{r['bench']}:{r.get('difficulty')}" if r["bench"] == "livecodebench" else None):
            if key:
                g = agg[key]
                g["n"] += 1
                g["pass"] += int(ok)
                g["think_tokens"] += r["think_tokens"]
                g["forced"] += int(r["forced_close"])
    report = {k: {"score": f"{v['pass']}/{v['n']}", "pass_at_1": round(v["pass"] / v["n"], 4),
                  "mean_think_tokens": round(v["think_tokens"] / v["n"]), "forced_close": v["forced"]}
              for k, v in sorted(agg.items())}
    report["_meta"] = {"model": rows[0]["model"] if rows else None, "think": rows[0]["think"] if rows else None,
                       "think_budget": rows[0].get("think_budget") if rows else None,
                       "evalplus_excluded": sorted(excluded)}
    out = a.candidates.with_suffix(".scores.json")
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    print("SCORE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
