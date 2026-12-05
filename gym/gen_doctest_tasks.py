"""PQ-Gym tasks from doctested human Python (J43 sss_code): phi-1 shaped bodies and bug-injection repairs.

For every top-level function that has doctest examples, in a Python source file (not a test file) of J43:

* **F1 body** (completion, ``humaneval_plus`` shape): prompt = the module up to and including the function's
  docstring; the model writes the body. Verified by running that function's doctests. The reference body
  must pass in exactly this setting (helpers defined later in the module are not visible), else dropped.
* **F3 repair** (chat, ``lcb_repair`` shape): modules of at most 300 lines; 1-2 mutants from
  ``mutate_handcode.gen_python`` inside the function, kept only when its doctests then fail. The whole
  module is shown; every doctested function of the module must pass afterwards.

Decontam: function source vs HumanEval+/MBPP+/LCB/CRUXEval 13-gram windows (``gym/code_decontam.py``).
Splits are by source file, so all tasks of one file stay on one side.

Usage: python -m gym.gen_doctest_tasks [--workers 14]  ->  gym_v1/F1F3_doctest.jsonl (+ .report.json)
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import random
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "corpus_queue"))

from gym import code_decontam as dc  # noqa: E402
from gym.convert_existing import REPAIR_PROMPT  # noqa: E402
from gym.schema import GYM_OUT, make_task, write_tasks  # noqa: E402

J43 = Path("D:/PQode/M2Data/extracted/J43/sss_code.jsonl.zst")
MAX_REPAIR_LINES, REPAIRS_PER_FUNC, MAX_BODY_LINES = 300, 2, 80
SEMANTIC = {"CMP_FLIP", "NUM_OFF", "ARITH", "BOOL_OP", "AUG", "NOT_DROP", "BOOL_CONST", "WRONG_VAR", "SWAP_ARGS"}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def doctest_test(name: str) -> str:
    """Harness test: run one function's doctests in the candidate's namespace; fail on any failure."""
    return ("import doctest\n"
            f"_tests = doctest.DocTestFinder(recurse=False).find({name}, {name!r}, globs=dict(globals()))\n"
            "_r = doctest.DocTestRunner(verbose=False, optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)\n"
            "for _t in _tests:\n"
            "    _r.run(_t, out=lambda s: None)\n"
            "_res = _r.summarize(False)\n"
            f"assert _res.attempted > 0 and _res.failed == 0, f'{name}: {{_res.failed}} of {{_res.attempted}} doctest examples failed'\n")


def doctested_functions(src: str) -> list[ast.FunctionDef]:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.decorator_list:
            doc = ast.get_docstring(node, clean=False) or ""
            body = node.body[1:] if node.body and isinstance(node.body[0], ast.Expr) else []
            if ">>>" in doc and body and 3 <= node.end_lineno - body[0].lineno + 1 <= MAX_BODY_LINES:
                out.append(node)
    return out


#: Modules are executed to run their doctests, so anything with side effects outside the process is
#: skipped: GUI windows (matplotlib/tkinter/turtle popped up on the user's screen, 2026-10-04), the
#: browser (CPython's antigravity opened xkcd 353), network, subprocesses, file deletion, input().
SIDE_EFFECTS = re.compile(r"\b(webbrowser|antigravity|tkinter|turtle|matplotlib|pyplot|pygame|cv2|PIL|"
                          r"subprocess|socket|urllib|http\.client|requests|smtplib|ftplib|asyncio|threading|"
                          r"multiprocessing|ctypes|winreg|shutil|tempfile|os\.(remove|unlink|rmdir|system|"
                          r"popen|kill|startfile|_exit)|input\s*\(|open\s*\(|sys\.exit)")


def load_sources() -> list[dict]:
    rows = []
    with J43.open("rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as st:
        for line in io.TextIOWrapper(st, encoding="utf-8"):
            r = json.loads(line)
            if r.get("pl") == "python" and r.get("shape", "source") == "source" and r["id"].endswith(".py") \
                    and ">>>" in r["text"] and not SIDE_EFFECTS.search(r["text"]):
                rows.append({"id": r["id"], "text": r["text"], "licence": r.get("licence")})
    return rows


# -- worker -------------------------------------------------------------------------------------------

def work(row: dict) -> dict:
    from mutate_handcode import apply, gen_python
    from mutate_pqrh import run_function

    src = row["text"]
    lines = src.splitlines(keepends=True)
    funcs = doctested_functions(src)
    out = {"id": row["id"], "body": [], "repair": [], "drop": Counter()}
    all_tests = [doctest_test(f.name) for f in funcs]
    whole_ok = bool(funcs) and run_function(src, all_tests)["verdict"] == "ACCEPTED"
    rng = random.Random(row["id"])
    mutants = gen_python(src, rng) if whole_ok and len(lines) <= MAX_REPAIR_LINES else []
    for f in funcs:
        test = doctest_test(f.name)
        first_body = f.body[1].lineno
        prefix = "".join(lines[:first_body - 1])
        body = "".join(lines[first_body - 1:f.end_lineno])
        if run_function(prefix + body, [test])["verdict"] == "ACCEPTED":
            out["body"].append({"name": f.name, "prefix": prefix, "body": body, "test": test,
                                "func_src": "".join(lines[f.lineno - 1:f.end_lineno])})
        else:
            out["drop"]["body_ref_fails_alone"] += 1
        if not mutants:
            continue
        mine = [m for m in mutants if m["func"] == f.name and m["op"] in SEMANTIC]
        rng.shuffle(mine)
        made = 0
        for m in mine:
            if made >= REPAIRS_PER_FUNC:
                break
            picks = [m]
            others = [x for x in mine if x is not m and x["row"] != m["row"]]
            if others and rng.random() < 0.3:
                picks.append(rng.choice(others))
            buggy = apply(lines, picks)
            if run_function(buggy, [test])["verdict"] != "ACCEPTED":
                out["repair"].append({"name": f.name, "buggy": buggy, "tests": all_tests,
                                      "bugs": [{k: p[k] for k in ("row", "op", "old", "new")} for p in picks],
                                      "func_src": "".join(lines[f.lineno - 1:f.end_lineno])})
                made += 1
            else:
                out["drop"]["mutant_survived"] += 1
    if funcs and not whole_ok:
        out["drop"]["module_doctests_fail"] += 1
    return out


# -- main ---------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--name", default="F1F3_doctest")
    args = ap.parse_args()

    rows = load_sources()
    log(f"{len(rows):,} python source files with doctests")
    results, start = [], time.time()
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(work, rows, chunksize=4), 1):
            results.append(r)
            if i % 200 == 0:
                log(f"  {i:,}/{len(rows):,} files  ({time.time() - start:.0f}s)")

    index = dc.build_index()
    funcs = [b["func_src"] for r in results for b in r["body"]]
    stock = dc.stock_windows(index, funcs)
    drop: Counter = Counter()
    lic = {r["id"]: r["licence"] for r in rows}
    text_of = {r["id"]: r["text"] for r in rows}
    tasks = []
    for r in results:
        drop.update(r["drop"])
        group = f"sss/{r['id']}"
        src_tag = r["id"].split("/")[0][4:]
        prov = {"source": r["id"], "licence": lic.get(r["id"])}
        for b in r["body"]:
            if dc.hits(index, stock, b["func_src"]):
                drop["decontam_body"] += 1
                continue
            tasks.append(make_task(
                task_id=f"doctest-body-{r['id'][4:]}-{b['name']}".replace("/", "-").replace("_", "-"),
                family="F1", bench_shape="humaneval_plus", code_lang="python", prompt=b["prefix"],
                prompt_mode="completion", reference=b["body"],
                verifier={"name": "py_tests", "args": {"prefix": b["prefix"]}}, tests={"hidden": [b["test"]]},
                reward_spec="code", group=group, tags=["doctest_body", f"repo:{src_tag}"], provenance=prov))
        for k, rp in enumerate(r["repair"]):
            if dc.hits(index, stock, rp["func_src"]):
                drop["decontam_repair"] += 1
                continue
            goal = "Its doctest examples must pass."
            tasks.append(make_task(
                task_id=f"doctest-repair-{r['id'][4:]}-{rp['name']}-{k}".replace("/", "-").replace("_", "-"),
                family="F3", bench_shape="lcb_repair", code_lang="python",
                prompt=[{"role": "user", "content": REPAIR_PROMPT.format(goal=goal, fence="python", code=rp["buggy"].rstrip())}],
                prompt_mode="chat", reference=f"```python\n{text_of[r['id']]}```",
                verifier={"name": "py_tests", "args": {}}, tests={"hidden": rp["tests"]}, reward_spec="code",
                group=group, tags=["doctest_repair", f"repo:{src_tag}", f"n_bugs:{len(rp['bugs'])}",
                                   *sorted({f"op:{b['op']}" for b in rp["bugs"]})],
                provenance=dict(prov, bugs=rp["bugs"])))
    counts = write_tasks(args.name, tasks)
    report = {"files": len(rows), "tasks": len(tasks), "dropped": dict(drop), "counts": counts,
              "by_repo": dict(Counter(t["tags"][1] for t in tasks))}
    (GYM_OUT / f"{args.name}.report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"tasks {len(tasks):,}  dropped {dict(drop)}")
    log(f"counts {counts}")
    print("DOCTEST_TASKS_DONE", flush=True)


if __name__ == "__main__":
    main()
