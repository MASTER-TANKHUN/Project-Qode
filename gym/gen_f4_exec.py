#!/usr/bin/env python3
r"""PQ-Gym F4 exec-predict (CRUXEval-O / CRUXEval-I shape) from our own functions (user, 2026-10-03).

Source: FUNCTION_EOS_V2 standalone pure functions (the same safety screen as gen_function_tests.py).
Each function is renamed to ``f`` with its docstring removed (the CRUXEval look); inputs come from typed
pools (the most frequent successful argument-type pattern is kept), and the REAL run gives the answer.
A buggy function is no problem here: the task asks what the code does, not what it should do.

* cruxeval_o: ``assert f(<input>) == ??``  -> predict the output; checked by running the assert.
* cruxeval_i: ``assert f(??) == <output>`` -> any input that produces the output is accepted.
Both in completion mode (base eval shape) and chat mode (EN, and TH for ~25%).
Items whose code shares a 13-gram with CRUXEval are dropped.

    python -m gym.gen_f4_exec [--limit N]
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "corpus_queue"))
from gen_function_tests import POOLS, TRIES, run, screen  # noqa: E402
from gym.schema import GYM_OUT, make_task, write_tasks  # noqa: E402
from gym.verifiers import verify  # noqa: E402

SRC = Path("D:/PQode/M2Data/work/FUNCTION_EOS_V2/functions_nocjk.jsonl")
CRUX = Path("D:/PQode/M2Data/eval_reserve/code_benchmarks/cruxeval/test.jsonl")
PER_FN = 3
MAX_REPR = 80
MAX_LINES = 30
WORKERS = 8
WORD = re.compile(r"\w+|[^\w\s]")

ASK_O = {"en": "What does `f` return for the call below? Answer with the completed assert line.",
         "th": "ฟังก์ชัน `f` ด้านล่างคืนค่าอะไรเมื่อเรียกแบบนี้ ตอบเป็นบรรทัด assert ที่เติมคำตอบแล้ว"}
ASK_I = {"en": "Find an input such that `f` returns the value below. Answer with the completed assert line.",
         "th": "หา input ที่ทำให้ `f` คืนค่าตามด้านล่าง ตอบเป็นบรรทัด assert ที่เติมคำตอบแล้ว"}


def grams(text: str, n: int = 13) -> set[tuple]:
    toks = WORD.findall(text)
    return {tuple(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1))}


def crux_grams() -> set[tuple]:
    out = set()
    for line in CRUX.open(encoding="utf-8"):
        out |= grams(json.loads(line)["code"])
    return out


class Rename(ast.NodeTransformer):
    def __init__(self, old: str):
        self.old = old

    def visit_Name(self, node):
        if node.id == self.old:
            node.id = "f"
        return node


def crux_code(src: str, name: str) -> str | None:
    tree = ast.parse(src)
    fn = tree.body[-1]
    if (fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant)
            and isinstance(fn.body[0].value.value, str)):
        fn.body = fn.body[1:] or [ast.Pass()]
    fn.name = "f"
    if any(isinstance(n, ast.Name) and n.id == "f" for n in ast.walk(fn)):
        return None  # a local called f would clash
    Rename(name).visit(tree)
    code = ast.unparse(tree)
    return code if len(code.splitlines()) <= MAX_LINES else None


def calls_for(i: int, src: str, name: str, pools: list) -> list[tuple[str, str]]:
    rng = random.Random(f"f4:{i}")
    calls, seen = [], set()
    for _ in range(TRIES * 3):
        key = repr(tuple(rng.choice(POOLS[rng.choice(pl)]) for pl in pools))
        if key not in seen:
            seen.add(key)
            calls.append(key)
        if len(calls) >= TRIES:
            break
    res = run(src, name, calls, GYM_OUT / "_work")
    if res is None:
        return []
    good = [(c, o) for c, o in zip(calls, res["outs"]) if o is not None and len(o) <= MAX_REPR]
    if not good:
        return []
    best = Counter(tuple(type(x).__name__ for x in ast.literal_eval(c)) for c, _ in good).most_common(1)[0][0]
    good = [(c, o) for c, o in good if tuple(type(x).__name__ for x in ast.literal_eval(c)) == best]
    picked, outs = [], set()
    for c, o in good:  # distinct outputs first: a function that always returns 0 gives at most one item
        if o not in outs:
            picked.append((c, o))
            outs.add(o)
    return picked[:PER_FN]


def build(i: int, r: dict, deny: set) -> list[dict]:
    src, pools, why = screen(r)
    if src is None:
        return []
    name = r["name"]
    code = crux_code(src, name)
    if code is None or grams(code) & deny:
        return []
    picked = calls_for(i, code, "f", pools)
    tasks, rng = [], random.Random(f"f4lang:{i}")
    group = f"f4/{r.get('doc')}/{name}"
    for k, (c, o) in enumerate(picked):
        args = c[1:-1].rstrip(",")
        for mode in ("o", "i"):
            shape = f"cruxeval_{mode}"
            hole = f"assert f({args}) == ??" if mode == "o" else f"assert f(??) == {o}"
            lang = "th" if rng.random() < 0.25 else "en"
            ask = (ASK_O if mode == "o" else ASK_I)[lang]
            verifier = {"name": "exec_match", "args": {"code": code, "entry": "f", "mode": "output" if mode == "o" else "input",
                                                       "input": args, "output": o}}
            ref = f"assert f({args}) == {o}"
            common = dict(family="F4", bench_shape=shape, code_lang="python", reference=ref, verifier=verifier,
                          reward_spec="exec", group=group, tags=[f"mode:{mode}"],
                          provenance={"source": "FUNCTION_EOS_V2", "doc": r.get("doc"), "license": r.get("license")})
            tasks.append(make_task(task_id=f"f4-{mode}-{i}-{k}-c", prompt=f"{code}\n{hole}\n", prompt_mode="completion",
                                   **common))
            tasks.append(make_task(task_id=f"f4-{mode}-{i}-{k}-{lang}", lang=lang, prompt_mode="chat",
                                   prompt=[{"role": "user", "content": f"{ask}\n\n```python\n{code}\n{hole}\n```"}],
                                   **common))
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    (GYM_OUT / "_work").mkdir(parents=True, exist_ok=True)
    deny = crux_grams()
    rows = [json.loads(l) for l in SRC.open(encoding="utf-8")][:args.limit]
    with ThreadPoolExecutor(WORKERS) as ex:
        tasks = [t for ts in ex.map(lambda ir: build(ir[0], ir[1], deny), enumerate(rows)) for t in ts]
    # self-check: the reference assert must pass its own verifier (sampled per function: completion-O items)
    checks = [t for t in tasks if t["task_id"].endswith("-c")]
    with ThreadPoolExecutor(WORKERS) as ex:
        ok = list(ex.map(lambda t: verify(t, t["reference"])["pass"], checks))
    bad_groups = {t["split_group"] for t, good in zip(checks, ok) if not good}
    tasks = [t for t in tasks if t["split_group"] not in bad_groups]
    counts = write_tasks("F4_exec_predict", tasks)
    report = {"functions_used": len({t["split_group"] for t in tasks}), "tasks": len(tasks),
              "selfcheck_failed_groups": len(bad_groups), "counts": counts}
    (GYM_OUT / "report_f4.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))
    print("GYM F4 DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
