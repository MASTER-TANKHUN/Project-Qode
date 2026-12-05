"""KodCode-V1 → PQ-Gym tasks (F1 py_tests, F2 stdio), every reference re-run here before it is kept.

Source: ``raw/kodcode_v1/KodCode-V1`` (CC-BY-NC-4.0; usable because PQode is non-commercial, tagged ``nc``).
Solutions and tests were written by GPT-4o (OpenAI terms also apply); the `use_with_caution` split is skipped.

Per row:
1. Decontam. Drop when KodCode's own ``benchmark_similarity`` >= 0.85 (embedding cosine to HumanEval/MBPP/
   BigCodeBench/LCB), or when question+solution+test shares a 13-word window with HumanEval+, MBPP+,
   LiveCodeBench v6 or CRUXEval (``gym/code_decontam.py``; boilerplate windows that hit > 20 rows ignored).
2. Tests. pytest files become harness tests: the ``from solution import`` line is dropped (the candidate's
   names are already in scope), each zero-argument undecorated ``test_*`` becomes one test string
   (preamble + function + call). Fixture/parametrized tests and ``import solution`` rows are skipped.
   online_judge rows carry stdin/stdout lists and go to F2.
3. Verify. The reference must pass all kept tests with our runner, else the row is dropped.

One problem appears in up to three styles (instruct / complete / online_judge); all styles of one problem
share a split group, so they never straddle train and private_eval.

Usage: python -m gym.convert_kodcode [--limit N] [--workers 14]
Output: gym_v1/F1_kodcode.jsonl (+ F1_kodcode.report.json). Progress lines are timestamped.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "corpus_queue"))

from gym import code_decontam as dc  # noqa: E402
from gym.schema import GYM_OUT, make_task, write_tasks  # noqa: E402

SRC = Path("D:/PQode/M2Data/raw/kodcode_v1/KodCode-V1/data")
COLUMNS = ["style", "subset", "question_id", "question", "solution", "test", "gpt_pass_percentage",
           "benchmark_similarity"]
SIM_MAX = 0.85
TYPING = "from typing import *\n"
PROVENANCE = {"source": "KodCode/KodCode-V1", "licence": "cc-by-nc-4.0", "nc": True,
              "generator": "gpt-4o-0513 (OpenAI terms)"}


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def problem_key(question_id: str) -> str:
    """'Leetcode_3_I' / 'Leetcode_3_C' / 'Leetcode_3_OJ' -> 'Leetcode_3' (one problem, several styles)."""
    return re.sub(r"_[A-Z]+$", "", question_id)


def pytest_to_tests(src: str) -> list[str] | None:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    pre: list[str] = []
    tests: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "solution":
            pre += [f"{a.asname} = {a.name}" for a in node.names if a.asname]
            continue
        if isinstance(node, ast.Import) and any(a.name == "solution" for a in node.names):
            return None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            if isinstance(node, ast.FunctionDef) and not node.decorator_list and not (
                    node.args.args or node.args.vararg or node.args.kwonlyargs or node.args.kwarg):
                tests.append((node.name, ast.get_source_segment(src, node)))
            continue
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            continue
        seg = ast.get_source_segment(src, node)
        if node_has_decorators(node):
            seg = "\n".join("@" + ast.get_source_segment(src, d) for d in node.decorator_list) + "\n" + seg
        pre.append(seg)
    preamble = "\n".join(pre)
    return [f"{preamble}\n\n{body}\n\n{name}()\n" for name, body in tests] or None


def node_has_decorators(node: ast.AST) -> bool:
    return bool(getattr(node, "decorator_list", None))


def stdio_tests(src: str) -> list[dict] | None:
    try:
        d = ast.literal_eval(src)
        pairs = list(zip(d["stdin"], d["stdout"]))
    except Exception:
        return None
    return [{"input": i, "output": o} for i, o in pairs] or None


# -- worker side --------------------------------------------------------------------------------------

_INDEX: dict = {}


def _init() -> None:
    global _INDEX
    _INDEX = dc.build_index()


def bench_windows(text: str) -> list:
    return [g for g in dc.windows(text) if g in _INDEX]


def screen(row: dict) -> dict:
    """Benchmark windows of one row (decided later, once document frequencies are known)."""
    text = "\n".join((row["question"] or "", row["solution"] or "", row["test"] or ""))
    return {"qid": row["question_id"], "wins": bench_windows(text)}


def verify(row: dict) -> dict:
    """One bad row must never kill a multi-hour run: any runner exception drops just that row."""
    try:
        return _verify(row)
    except Exception as e:  # noqa: BLE001
        return {"qid": row["question_id"], "ok": False, "why": f"runner_exception:{type(e).__name__}"}


def _verify(row: dict) -> dict:
    from mutate_pqrh import run_function, run_stdin

    if row["style"] == "online_judge":
        tests = stdio_tests(row["test"])
        if not tests:
            return {"qid": row["question_id"], "ok": False, "why": "tests_unparsed"}
        r = run_stdin(row["solution"], tests)
    else:
        tests = pytest_to_tests(row["test"])
        if not tests:
            return {"qid": row["question_id"], "ok": False, "why": "tests_unusable"}
        r = run_function(TYPING + row["solution"], tests)
    ok = r["verdict"] == "ACCEPTED"
    return {"qid": row["question_id"], "ok": ok, "why": "" if ok else r["verdict"], "tests": tests if ok else None}


# -- main ---------------------------------------------------------------------------------------------

def load(limit: int | None) -> list[dict]:
    rows: list[dict] = []
    for f in sorted(glob.glob(str(SRC / "train-*.parquet"))):
        rows += pq.read_table(f, columns=COLUMNS).to_pylist()
        if limit and len(rows) >= limit:
            return rows[:limit]
    return rows


def to_task(row: dict, tests) -> dict:
    style, subset = row["style"], row["subset"]
    common = dict(code_lang="python", reward_spec="code", group=f"kodcode/{problem_key(row['question_id'])}",
                  difficulty=round(1.0 - float(row["gpt_pass_percentage"] or 0.0), 2),
                  tags=["kodcode", "nc", f"subset:{subset}", f"style:{style}"],
                  provenance=dict(PROVENANCE, question_id=row["question_id"],
                                  benchmark_similarity=round(float(row["benchmark_similarity"] or 0.0), 3)))
    tid = f"kodcode-{row['question_id']}".replace("_", "-")
    if style == "online_judge":
        return make_task(task_id=tid, family="F2", bench_shape="lcb_gen", prompt_mode="chat",
                         prompt=[{"role": "user", "content": row["question"].strip()}], reference=row["solution"],
                         verifier={"name": "stdio_tests", "args": {}}, tests={"hidden": tests}, **common)
    if style == "complete":
        stub = row["question"].rstrip() + "\n"
        return make_task(task_id=tid, family="F1", bench_shape="humaneval_plus", prompt_mode="completion",
                         prompt=stub, reference=row["solution"],
                         verifier={"name": "py_tests", "args": {"prefix": TYPING + stub}},
                         tests={"hidden": tests}, **common)
    return make_task(task_id=tid, family="F1", bench_shape="mbpp_plus", prompt_mode="chat",
                     prompt=[{"role": "user", "content": row["question"].strip()}], reference=row["solution"],
                     verifier={"name": "py_tests", "args": {}}, tests={"hidden": tests}, **common)


def run_pool(pool: Pool, fn, rows: list[dict], label: str, every: int = 10_000, cache_path: Path | None = None) -> list[dict]:
    needed_qids = {r["question_id"] for r in rows}
    cached_map = {}
    if cache_path and cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    qid = item.get("qid")
                    if qid in needed_qids:
                        if "wins" in item:
                            item["wins"] = [tuple(w) if isinstance(w, list) else w for w in item["wins"]]
                        cached_map[qid] = item
        log(f"  {label} loaded {len(cached_map):,} cached items from {cache_path.name}")

    out = list(cached_map.values())
    pending = [r for r in rows if r["question_id"] not in cached_map]
    if not pending:
        return out

    cache_fh = open(cache_path, "a", encoding="utf-8") if cache_path else None
    start = time.time()
    try:
        for i, r in enumerate(pool.imap_unordered(fn, pending, chunksize=32), 1):
            out.append(r)
            if cache_fh:
                cache_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % every == 0:
                if cache_fh:
                    cache_fh.flush()
                rate = i / (time.time() - start)
                total_done = len(cached_map) + i
                log(f"  {label} {total_done:,}/{len(rows):,}  ({rate:.0f}/s, ~{(len(pending) - i) / rate / 60:.0f} min left)")
    finally:
        if cache_fh:
            cache_fh.flush()
            cache_fh.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--name", default="F1_kodcode")
    # Reference code is executed only inside the Docker sandbox (gym/verify_in_sandbox.py): on 2026-10-04 a
    # KodCode test ran `shutdown /r` and others littered/deleted files. On Windows: --export-pending, run the
    # sandbox, append its output to the verify cache, then --no-exec to build the tasks.
    ap.add_argument("--export-pending", type=Path, help="write rows still needing verification as JSONL, then stop")
    ap.add_argument("--no-exec", action="store_true", help="refuse to execute any reference code here")
    args = ap.parse_args()

    rows = load(args.limit)
    log(f"loaded {len(rows):,} rows")
    drop: Counter = Counter()
    keep = []
    for r in rows:
        if float(r["benchmark_similarity"] or 0.0) >= SIM_MAX:
            drop["benchmark_similarity>=0.85"] += 1
        else:
            keep.append(r)
    log(f"similarity screen: kept {len(keep):,}, dropped {drop['benchmark_similarity>=0.85']:,}")

    CACHE_DIR = Path("D:/PQode/M2Data/gym_v1/_work")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    screen_cache = CACHE_DIR / f"{args.name}_screen_cache.jsonl"
    verify_cache = CACHE_DIR / f"{args.name}_verify_cache.jsonl"

    with Pool(args.workers, initializer=_init) as pool:
        log("13-gram screen against HE+/MBPP+/LCB/CRUXEval")
        screened = run_pool(pool, screen, keep, "screen", cache_path=screen_cache)
        df = Counter(g for s in screened for g in set(s["wins"]))
        stock = {g for g, n in df.items() if n > dc.MAX_DF}
        flagged = {s["qid"]: sorted({_name(g) for g in s["wins"] if g not in stock})
                   for s in screened if any(g not in stock for g in s["wins"])}
        log(f"  {len(stock):,} boilerplate windows ignored; {len(flagged):,} rows flagged")
        drop["ngram_hit"] = len(flagged)
        keep = [r for r in keep if r["question_id"] not in flagged]

        if args.export_pending or args.no_exec:
            done = set()
            if verify_cache.exists():
                with open(verify_cache, encoding="utf-8") as fh:
                    done = {json.loads(line)["qid"] for line in fh if line.strip()}
            pending = [r for r in keep if r["question_id"] not in done]
            if args.export_pending:
                with open(args.export_pending, "w", encoding="utf-8") as fh:
                    for r in pending:
                        fh.write(json.dumps({k: r[k] for k in ("question_id", "style", "solution", "test")},
                                            ensure_ascii=False) + "\n")
                log(f"exported {len(pending):,} pending rows to {args.export_pending}")
                print("KODCODE_EXPORTED", flush=True)
                return
            if pending:
                raise SystemExit(f"--no-exec: {len(pending):,} rows are not verified yet; run the sandbox first")

        log(f"verifying {len(keep):,} references")
        verdicts = {v["qid"]: v for v in run_pool(pool, verify, keep, "verify", cache_path=verify_cache)}

    for v in verdicts.values():
        if not v["ok"]:
            drop[f"verify:{v['why']}"] += 1
    tasks = [to_task(r, verdicts[r["question_id"]]["tests"]) for r in keep if verdicts[r["question_id"]]["ok"]]
    counts = write_tasks(args.name, tasks)
    report = {"loaded": len(rows), "kept": len(tasks), "dropped": dict(drop), "counts": counts,
              "by_subset": dict(Counter(t["tags"][2] for t in tasks)),
              "flagged_examples": dict(list(flagged.items())[:50]),
              # reviewed by hand: a real leak repeated in > MAX_DF rows would hide here
              "top_ignored_windows": [[n, _name(g), " ".join(g)] for g, n in
                                      sorted(((g, df[g]) for g in stock), key=lambda x: -x[1])[:60]]}
    (GYM_OUT / f"{args.name}.report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"kept {len(tasks):,}/{len(rows):,}  dropped {dict(drop)}")
    log(f"counts {counts}")
    print("KODCODE_DONE", flush=True)


_NAMES: dict = {}


def _name(g) -> str:
    if not _NAMES:
        _NAMES.update(dc.build_index())
    return _NAMES.get(g, "?").split(":")[0]


if __name__ == "__main__":
    main()
