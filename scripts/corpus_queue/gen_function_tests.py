#!/usr/bin/env python3
r"""Verifiable function tasks from FUNCTION_EOS (user, 2026-10-03): signature + docstring + tests.

The reference body is the oracle. For every standalone pure function (no self/cls, no I/O, only safe
stdlib names) candidate argument tuples are drawn from small typed pools (type hints narrow the pool),
the reference is run on each in a subprocess with a timeout, and the calls that return a plain value
become ``assert name(args) == value`` tests. A function is kept when at least MIN_TESTS calls succeed,
the outputs are not all equal, and a second run gives the same outputs (determinism).

    python gen_function_tests.py [--limit N]
Output: D:/PQode/M2Data/function_tests_v1/{items.jsonl, report.json}
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SRC = Path("D:/PQode/M2Data/work/FUNCTION_EOS_V2/functions_nocjk.jsonl")
OUT = Path("D:/PQode/M2Data/function_tests_v1")
TIMEOUT = 10
WORKERS = 8
TRIES = 40
MIN_TESTS, MAX_TESTS = 5, 8

SAFE_MODULES = {"math", "re", "collections", "itertools", "functools", "string", "heapq", "bisect",
                "typing", "operator", "statistics", "fractions", "decimal", "copy"}
UNSAFE_NAMES = {"open", "eval", "exec", "compile", "__import__", "input", "globals", "locals", "vars",
                "getattr", "setattr", "delattr", "exit", "quit", "breakpoint", "memoryview", "help"}
TYPING = ("List", "Dict", "Optional", "Tuple", "Any", "Union", "Set", "Iterable", "Sequence")

POOLS = {
    "int": [0, 1, 2, 3, 5, 7, 10, 12, -1, -4, 100],
    "float": [0.5, 2.5, -1.5, 3.0, 10.25],
    "str": ["", "a", "abc", "hello world", "Hello", "racecar", "a,b,c", "123", "aAbB", "  padded  "],
    "bool": [True, False],
    "list_int": [[], [1], [1, 2, 3], [3, 1, 2], [5, 5, 1, 0], [-2, 4, -6, 8], [10, 20, 30, 40, 50]],
    "list_str": [[], ["a", "b"], ["apple", "banana", "cherry"], ["x", "x", "y"]],
    "dict": [{}, {"a": 1, "b": 2}, {"x": 10, "y": -3, "z": 0}],
}
ANY = [k for k in POOLS]
HINT = {"int": ["int"], "float": ["float", "int"], "str": ["str"], "bool": ["bool"], "list": ["list_int", "list_str"],
        "List": ["list_int", "list_str"], "dict": ["dict"], "Dict": ["dict"]}

HARNESS = r'''
import copy, json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
ns = {}
exec(compile(d["src"], "candidate", "exec"), ns)
f = ns[d["name"]]
out = []
for args in d["calls"]:
    a = eval(args)
    try:
        r = f(*copy.deepcopy(a))
        s = repr(r)
        ok = eval(s) == r and not callable(r) and len(s) <= 200
        out.append(s if ok else None)
    except BaseException:
        out.append(None)
import doctest, io, contextlib
runner = doctest.DocTestRunner(verbose=False)
with contextlib.redirect_stdout(io.StringIO()):
    for t in doctest.DocTestFinder(recurse=False).find(f, d["name"], globs=dict(ns)):
        runner.run(t, out=lambda s: None)
res = runner.summarize(verbose=False)
print(json.dumps({"outs": out, "doctest": [res.failed, res.attempted]}))
'''


def hint_pools(ann: ast.expr | None) -> list[str]:
    if ann is None:
        return ANY
    name = ast.unparse(ann)
    for k, v in HINT.items():
        if name == k or name.startswith(k + "["):
            if k in ("list", "List") and "str" in name:
                return ["list_str"]
            if k in ("list", "List") and ("int" in name or "float" in name):
                return ["list_int"]
            return v
    return ANY


def screen(r: dict) -> tuple[str | None, list | None, str]:
    """(source with the imports it needs, per-arg pool names, reason when rejected)"""
    if r.get("method_of"):
        return None, None, "method"
    src = r["prompt"] + r["completion"]
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None, None, "syntax"
    fn = tree.body[-1] if tree.body else None
    if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
        return None, None, "not a plain def"
    a = fn.args
    if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs:
        return None, None, "varargs"
    params = a.args[:len(a.args) - len(a.defaults)] if a.defaults else a.args
    if not 1 <= len(params) <= 3 or params[0].arg in ("self", "cls"):
        return None, None, "arity"
    used, local = set(), {fn.name} | {p.arg for p in a.args}
    for node in ast.walk(fn):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Yield, ast.YieldFrom,
                             ast.AsyncFunctionDef, ast.Await)):
            return None, None, "imports/generators"
        if isinstance(node, ast.Name):
            if node.id in UNSAFE_NAMES:
                return None, None, "unsafe name"
            used.add(node.id)
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return None, None, "dunder access"
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            local |= {x.arg for x in node.args.args}
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For, ast.comprehension, ast.With)):
            for t in ast.walk(node):
                if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                    local.add(t.id)
    builtins = set(dir(__builtins__)) if isinstance(__builtins__, type(sys)) else set(__builtins__)
    free = used - local - builtins
    header = [f"import {m}" for m in sorted(free & SAFE_MODULES)]
    typing_names = sorted(free & set(TYPING))
    if typing_names:
        header.append(f"from typing import {', '.join(typing_names)}")
    if free - SAFE_MODULES - set(TYPING):
        return None, None, "free names"
    if "print" in used:
        return None, None, "prints"
    full = ("\n".join(header) + "\n\n" if header else "") + src
    return full, [hint_pools(p.annotation) for p in params], ""


def run(src: str, name: str, calls: list[str], work: Path) -> list | None:
    p = work / f"{name}_{abs(hash(src)) % 10**9}.json"
    p.write_text(json.dumps({"src": src, "name": name, "calls": calls}), encoding="utf-8")
    try:
        r = subprocess.run([sys.executable, "-I", "-c", HARNESS, str(p)], capture_output=True, timeout=TIMEOUT,
                           stdin=subprocess.DEVNULL, cwd=work)
    except subprocess.TimeoutExpired:
        return None
    finally:
        p.unlink(missing_ok=True)  # our own temp case file
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def process(i: int, r: dict, work: Path) -> tuple[dict | None, str]:
    src, pools, why = screen(r)
    if src is None:
        return None, why
    rng = random.Random(f"ftests:{i}")
    calls, seen = [], set()
    for _ in range(TRIES * 3):
        args = tuple(rng.choice(POOLS[rng.choice(pl)]) for pl in pools)
        key = repr(args)
        if key not in seen:
            seen.add(key)
            calls.append(key)
        if len(calls) >= TRIES:
            break
    name = r["name"]
    res = run(src, name, calls, work)
    if res is None:
        return None, "crash/timeout"
    first, (dt_failed, dt_attempted) = res["outs"], res["doctest"]
    if dt_failed:
        return None, "fails its own doctest"
    good = [(c, o) for c, o in zip(calls, first) if o is not None]
    # untyped code accepts many types by accident (quick_sort({}) == {}); keep the argument-type pattern
    # that succeeds most often, which is almost always the intended one
    by_types = Counter(tuple(type(x).__name__ for x in ast.literal_eval(c)) for c, _ in good)
    if by_types:
        best = by_types.most_common(1)[0][0]
        good = [(c, o) for c, o in good if tuple(type(x).__name__ for x in ast.literal_eval(c)) == best]
    if len(good) < MIN_TESTS:
        return None, "too few passing calls"
    if len({o for _, o in good}) < 3:
        return None, "outputs not varied"
    second = run(src, name, [c for c, _ in good], work)
    if second is None or second["outs"] != [o for _, o in good]:
        return None, "non-deterministic"
    # prefer distinct outputs, then fill up
    picked, outs = [], set()
    for c, o in good:
        if o not in outs:
            picked.append((c, o))
            outs.add(o)
    picked += [g for g in good if g not in picked]
    tests = [f"assert {name}({c[1:-1].rstrip(',')}) == {o}" for c, o in picked[:MAX_TESTS]]
    head = src[:len(src) - len(r["completion"])]
    return {"id": f"ftest_{i}", "entry_point": name, "prompt": head, "solution": src, "tests": tests,
            "split": "held" if r.get("split") in ("val", "validation", "held") else "train",
            # "doctest": the reference passes its own docstring examples, so the oracle is checked against
            # the author's spec; "reference": the tests only pin what the reference does (it may be buggy)
            "trust": "doctest" if dt_attempted else "reference",
            "doc": r.get("doc"), "license": r.get("license"), "source": "FUNCTION_EOS_V2"}, "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    rows = [json.loads(l) for l in SRC.open(encoding="utf-8")][:args.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / "_work"
    work.mkdir(exist_ok=True)
    reasons = Counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        results = list(ex.map(lambda ir: process(ir[0], ir[1], work), enumerate(rows)))
    items = [it for it, _ in results if it]
    reasons.update(why for _, why in results)
    with (OUT / "items.jsonl").open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    report = {"rows": len(rows), "items": len(items), "held": sum(it["split"] == "held" for it in items),
              "reasons": dict(reasons.most_common())}
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))
    print("FUNCTION_TESTS DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
