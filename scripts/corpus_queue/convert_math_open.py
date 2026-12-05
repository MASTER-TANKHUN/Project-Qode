#!/usr/bin/env python3
r"""Open math sets with worked solutions -> verified anneal documents (job J36).

P676M_PLAN §5b step 3(b). The user approved Orca-Math 200k, OpenMathInstruct-2
and TinyGSM (2026-10-03) and left the selection and the amounts to Claude. None of
these sets ships a trustworthy check, so every kept row passes our own:

* **arithmetic check (Orca, OMI-2):** every plain binary equation in the
  solution ("12 × 3 = 36", "$45 / 5 = $9", "4 \times 7 = 28") is recomputed.
  One wrong equation drops the row. Chains ("2 + 3 + 4 = 9") are skipped, not
  half-checked.
* **answer agreement (OMI-2):** the solution's last \boxed{} must equal the
  set's expected_answer (both normalized). Only the *augmented_* sources are
  used; the original GSM8K/MATH train problems in the set are benchmark items
  and are dropped.
* **execution (TinyGSM):** the code solution is run in a worker process with
  restricted builtins, a small import allowlist and a line-count limit. Only a
  finite numeric result is kept, and it is written into the document.
* **GSM8K 13-gram filter:** any problem sharing a 13-word window with a GSM8K
  train or test question is dropped. This is a first pass; the full decontam
  gate (13-gram vs every eval set + semantic check) still runs over all anneal
  sources later.

Amounts (chosen to fit ~12% instruction-style data in a ~1.0B-token anneal):
Orca up to 120k, OMI-2 up to 150k (100k math-style + 50k GSM-style), TinyGSM up
to 80k. Rows are rendered half as plain Problem/Solution documents and half in
the chat layout (solution in <think>, a one-line answer after it). The J36
component must list ``anneal_render.SPECIALS`` under ``special_tokens``.

    python scripts/corpus_queue/convert_math_open.py --limit 3000 --dry-run --preview 2
    python scripts/corpus_queue/convert_math_open.py
"""

from __future__ import annotations

import argparse
import builtins
import collections
import json
import math
import multiprocessing as mp
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq
import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import OUT, RECEIPTS, hash64, normalize, now_utc  # noqa: E402
from train.anneal_render import contains_special_spelling, render_chat  # noqa: E402

RAW = Path(r"D:\PQode\M2Data\raw\math_open")
GSM8K = Path(r"D:\PQode\M2Data\eval_reserve\openai__gsm8k\main")
WORK = Path(r"D:\PQode\M2Data\work\MATH_OPEN_V1")
JOB, NAME = "J36", "math_open"
SEED = 20261003

CAPS = {"orca": 120_000, "omi_math": 100_000, "omi_gsm": 50_000, "tinygsm": 80_000}
TIER = {"orca": 4, "omi_math": 4, "omi_gsm": 4, "tinygsm": 4}

# ---------------------------------------------------------------------------
# GSM8K 13-gram filter
# ---------------------------------------------------------------------------

WORD = re.compile(r"[a-z0-9]+")


def grams13(text: str) -> set[int]:
    words = WORD.findall(text.lower())
    return {hash(" ".join(words[i:i + 13])) for i in range(max(0, len(words) - 12))}


def load_gsm8k_grams() -> set[int]:
    grams: set[int] = set()
    for path in sorted(GSM8K.glob("*.parquet")):
        for question in pq.read_table(path, columns=["question"]).column("question").to_pylist():
            grams |= grams13(question)
    return grams


# ---------------------------------------------------------------------------
# Arithmetic check
# ---------------------------------------------------------------------------

NUM = r"\$?-?\d[\d,]*(?:\.\d+)?"
OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "−": lambda a, b: a - b,
       "×": lambda a, b: a * b, "x": lambda a, b: a * b, "*": lambda a, b: a * b,
       "\\times": lambda a, b: a * b, "\\cdot": lambda a, b: a * b,
       "/": lambda a, b: a / b if b else math.nan, "÷": lambda a, b: a / b if b else math.nan,
       "\\div": lambda a, b: a / b if b else math.nan}
# Atomic groups stop the regex from backtracking into "10,000" to match "10"; [ \t]
# instead of \s keeps an equation on one line ("2 x 45\n = 2 x 3" is two lines).
EQUATION = re.compile(
    rf"(?>({NUM}))[ \t]*(\\times|\\cdot|\\div|[+\-−×*/÷]| x )[ \t]*(?>({NUM}))[ \t]*=[ \t]*(?>({NUM}))"
    rf"(?![ \t]*[+\-−×*/÷^%(:\\])(?![a-zA-Z(])")
INTEGER_DIVISION = re.compile(r"remainder|\bwith\b|\bleft\b|\bfull\b|\bwhole\b|\bcomplete\b|\bR\b", re.I)
CHAIN_BEFORE = re.compile(r"[+\-−×*/÷^(:\\][ \t]*$|\d[ \t]*$|[a-zA-Z_][ \t]*$")


def to_float(s: str) -> float:
    return float(s.replace("$", "").replace(",", ""))


def arithmetic_ok(text: str) -> tuple[bool, int]:
    """(all checked equations hold, number checked)."""
    checked = 0
    for m in EQUATION.finditer(text):
        if CHAIN_BEFORE.search(text[max(0, m.start() - 3):m.start()]):
            continue   # part of a longer expression; checking a fragment would be wrong
        a, op, b, c = to_float(m.group(1)), m.group(2).strip(), to_float(m.group(3)), to_float(m.group(4))
        got = OPS[op](a, b)
        if (op in ("/", "÷", "\\div") and b and c == a // b
                and INTEGER_DIVISION.search(text[m.end():m.end() + 40])):
            got = c   # "999 ÷ 7 = 142 with a remainder of 5": integer division, stated as such
        checked += 1
        if math.isnan(got) or abs(got - c) > max(0.011, 0.005 * abs(c)):
            return False, checked
    return True, checked


# ---------------------------------------------------------------------------
# Answer normalization (OMI-2)
# ---------------------------------------------------------------------------


def last_boxed(text: str) -> str | None:
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, i = 0, start + len("\\boxed{")
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            if depth == 0:
                return text[i:j]
            depth -= 1
    return None


def norm_answer(s: str) -> str:
    s = s.strip().strip("$").replace(" ", "").replace("\\!", "").replace("\\,", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s).replace("\\left", "").replace("\\right", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").rstrip(".")
    try:
        return repr(round(float(s.replace(",", "")), 6))
    except ValueError:
        return s


# ---------------------------------------------------------------------------
# TinyGSM execution
# ---------------------------------------------------------------------------

ALLOWED_IMPORTS = {"math", "fractions", "decimal", "statistics", "itertools", "datetime"}
SAFE_BUILTINS = {k: getattr(builtins, k) for k in (
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "int", "len", "list",
    "map", "max", "min", "pow", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip",
    "isinstance", "ValueError", "ZeroDivisionError", "Exception")}
LINE_LIMIT = 200_000


def _guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
    if name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name} not allowed")
    return __import__(name, *args, **kwargs)


def run_tinygsm(code: str) -> float | None:
    """Executes in a worker process; returns the finite numeric result or None."""
    namespace: dict[str, Any] = {"__builtins__": {**SAFE_BUILTINS, "__import__": _guarded_import}}
    budget = [LINE_LIMIT]

    def tracer(frame: Any, event: str, arg: Any) -> Any:
        if event == "line":
            budget[0] -= 1
            if budget[0] <= 0:
                raise TimeoutError("line limit")
        return tracer

    sys.settrace(tracer)
    try:
        exec(compile(code, "<tinygsm>", "exec"), namespace)
        fn = namespace.get("simple_math_problem")
        value = fn() if callable(fn) else None
    except BaseException:  # noqa: BLE001 -- any failure means the row is dropped
        return None
    finally:
        sys.settrace(None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def show_number(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return f"{int(round(x)):,}"
    return f"{x:,.4f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


def parquet_rows(pattern: str, columns: list[str]) -> Iterator[dict[str, Any]]:
    for path in sorted(RAW.glob(pattern)):
        table = pq.read_table(path, columns=columns)
        yield from table.to_pylist()


def orca_items() -> Iterator[tuple[str, dict[str, Any]]]:
    for row in parquet_rows("microsoft__orca-math-word-problems-200k/data/*.parquet", ["question", "answer"]):
        yield "orca", {"problem": row["question"], "solution": row["answer"], "answer": None}


def omi_items() -> Iterator[tuple[str, dict[str, Any]]]:
    cols = ["problem", "generated_solution", "expected_answer", "problem_source"]
    for row in parquet_rows("nvidia__OpenMathInstruct-2/data/*.parquet", cols):
        src = row["problem_source"]
        bucket = {"augmented_math": "omi_math", "augmented_gsm8k": "omi_gsm"}.get(src, "omi_original")
        yield bucket, {"problem": row["problem"], "solution": row["generated_solution"],
                       "answer": row["expected_answer"]}


def tinygsm_items() -> Iterator[tuple[str, dict[str, Any]]]:
    for row in parquet_rows("TinyGSM__TinyGSM/data/*.parquet", ["question", "code"]):
        yield "tinygsm", {"problem": row["question"], "code": row["code"], "answer": None}


# ---------------------------------------------------------------------------
# Selection and rendering
# ---------------------------------------------------------------------------


def screen(bucket: str, item: dict[str, Any], gsm_grams: set[int]) -> str | None:
    """Drop reason, or None. TinyGSM execution happens later, in the pool."""
    if bucket == "omi_original":
        return "benchmark_train_item"
    text = item["problem"] + "\n" + (item.get("solution") or item.get("code") or "")
    if contains_special_spelling(text):
        return "special_spelling"
    if grams13(item["problem"]) & gsm_grams:
        return "gsm8k_13gram"
    if bucket.startswith("omi"):
        boxed = last_boxed(item["solution"])
        if boxed is None or norm_answer(boxed) != norm_answer(item["answer"]):
            return "boxed_disagrees"
    if bucket in ("orca", "omi_math", "omi_gsm"):
        ok, _ = arithmetic_ok(item["solution"])
        if not ok:
            return "arithmetic_wrong"
    return None


def render(bucket: str, item: dict[str, Any], key: int) -> str:
    problem = item["problem"].strip()
    if bucket == "tinygsm":
        code = item["code"].strip()
        result = show_number(item["result"])
        if key % 2 == 0:
            return f"Problem:\n{problem}\n\nSolution in Python:\n```python\n{code}\n```\n\nRunning it gives {result}.\n"
        content = f"I'll compute it with a short program:\n\n```python\n{code}\n```\n\nThe answer is **{result}**."
        return render_chat([{"role": "user", "content": problem},
                            {"role": "assistant", "content": content}], effort="low")
    solution = item["solution"].strip()
    if key % 2 == 0:
        return f"Problem:\n{problem}\n\nSolution:\n{solution}\n"
    final = item["answer"] or ""
    content = f"The answer is ${final}$." if final and bucket.startswith("omi") else solution
    thinking = solution if final and bucket.startswith("omi") else None
    return render_chat([{"role": "user", "content": problem},
                        {"role": "assistant", "thinking": thinking, "content": content}], effort="medium")


def tinygsm_worker(job: tuple[int, str]) -> tuple[int, float | None]:
    idx, code = job
    return idx, run_tinygsm(code)


def collect(limit: int | None, gsm_grams: set[int], drops: collections.Counter) -> dict[str, list[dict]]:
    """Screened candidates per bucket, before sampling to the caps."""
    pools: dict[str, list[dict]] = collections.defaultdict(list)
    seen: set[int] = set()
    for source in (orca_items, omi_items, tinygsm_items):
        for n, (bucket, item) in enumerate(source()):
            if limit is not None and n >= limit:
                break
            item["problem"] = normalize(item["problem"])
            key = hash64(item["problem"])
            if key in seen:
                drops[f"{bucket}:duplicate"] += 1
                continue
            reason = screen(bucket, item, gsm_grams)
            if reason:
                drops[f"{bucket}:{reason}"] += 1
                continue
            seen.add(key)
            item["key"] = key
            pools[bucket].append(item)
    return pools


def sample_caps(pools: dict[str, list[dict]], margin: float = 1.0) -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    out = {}
    for bucket, items in pools.items():
        cap = int(CAPS[bucket] * margin)
        out[bucket] = items if len(items) <= cap else rng.sample(items, cap)
    return out


def execute_tinygsm(items: list[dict], drops: collections.Counter, workers: int) -> list[dict]:
    jobs = [(i, it["code"]) for i, it in enumerate(items)]
    kept = []
    with mp.Pool(workers) as pool:
        for idx, value in pool.imap_unordered(tinygsm_worker, jobs, chunksize=64):
            if value is None:
                drops["tinygsm:run_failed"] += 1
                continue
            items[idx]["result"] = value
            kept.append(items[idx])
    kept.sort(key=lambda it: it["key"])
    return kept


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="read at most N rows per source")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preview", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    drops: collections.Counter[str] = collections.Counter()
    gsm_grams = load_gsm8k_grams()
    pools = collect(args.limit, gsm_grams, drops)
    candidates = {b: len(v) for b, v in pools.items()}

    # TinyGSM is sampled with a margin first, so execution failures do not leave it short.
    chosen = sample_caps(pools)
    if "tinygsm" in pools:
        margin_pool = sample_caps({"tinygsm": pools["tinygsm"]}, margin=1.15)["tinygsm"]
        ran = execute_tinygsm(margin_pool, drops, args.workers)
        chosen["tinygsm"] = ran[: CAPS["tinygsm"]]

    rows = []
    for bucket, items in sorted(chosen.items()):
        for item in items:
            text = render(bucket, item, item["key"])
            rows.append({"text": text, "src": JOB, "domain": "math", "lang": "en", "q": TIER[bucket],
                         "set": bucket, "answer": item.get("answer") or (
                             show_number(item["result"]) if "result" in item else None)})
    for row in rows[: args.preview]:
        print("=" * 60)
        print(row["text"][:1500])

    per_set = collections.Counter(r["set"] for r in rows)
    n_bytes = sum(len(r["text"].encode("utf-8")) for r in rows)
    summary = {"job": JOB, "status": "PASS", "source": str(RAW), "candidates_after_screen": candidates,
               "docs_emitted": len(rows), "per_set": dict(per_set), "text_bytes": n_bytes,
               "drops": dict(drops.most_common()), "caps": CAPS, "dry_run": args.dry_run,
               "finished_utc": now_utc()}
    if not args.dry_run:
        out_dir = OUT / JOB
        out_dir.mkdir(parents=True, exist_ok=True)
        base = out_dir / NAME
        hashes, tiers = bytearray(), bytearray()
        with base.with_suffix(".jsonl.zst").open("wb") as fh, zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
            for row in rows:
                w.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                hashes += hash64(row["text"]).to_bytes(8, "big")
                tiers.append(row["q"])
        base.with_suffix(".h64").write_bytes(bytes(hashes))
        base.with_suffix(".q8").write_bytes(bytes(tiers))
        WORK.mkdir(parents=True, exist_ok=True)
        with (WORK / "verified_answers.jsonl").open("w", encoding="utf-8") as handle:
            for bucket, items in sorted(chosen.items()):
                for item in items:
                    answer = item.get("answer") or (show_number(item["result"]) if "result" in item else None)
                    if answer is not None:
                        handle.write(json.dumps({"set": bucket, "problem": item["problem"], "answer": answer},
                                                ensure_ascii=False) + "\n")
        summary.update({"documents_on_disk": len(rows), "files_on_disk": 1,
                        "quality_tier_histogram": {"4": len(rows)}})
        (RECEIPTS / f"{JOB}.extract.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
