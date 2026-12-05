"""Word 13-gram index over the code benchmarks, for screening imported exercise sets.

Same rule as ``scripts/corpus_queue/decontam_anneal.py`` (lower-cased [a-z0-9]+ words, 13-word windows,
windows with < 7 distinct words ignored) but over the code sets only, plus CRUXEval:
HumanEval+ and MBPP+ (prompt + canonical solution), LiveCodeBench v6 (problem + starter code),
CRUXEval (function code). MultiPL-E is a translation of HumanEval/MBPP, so it adds nothing here.

Windows that occur in many candidate documents are stock phrases (``if __name__ ...``), not leaks; the
caller counts document frequency and drops windows above ``MAX_DF`` before deciding (see
``stock_windows``).
"""

from __future__ import annotations

import gzip
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable

EVAL = Path(r"D:\PQode\M2Data\eval_reserve\code_benchmarks")
N, MIN_DISTINCT_WORDS, MAX_DF = 13, 7, 20
_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text or "").lower())


def windows(text: str) -> set[tuple[str, ...]]:
    w = words(text)
    out = set()
    for i in range(len(w) - N + 1):
        g = tuple(w[i:i + N])
        if len(set(g)) >= MIN_DISTINCT_WORDS:
            out.add(g)
    return out


def benchmark_texts() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for name, path in (("humaneval_plus", "HumanEvalPlus-v0.1.10.jsonl.gz"), ("mbpp_plus", "MbppPlus-v0.2.0.jsonl.gz")):
        with gzip.open(EVAL / "evalplus" / path, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out.append((f"{name}:{r.get('task_id')}", (r.get("prompt") or "") + "\n" + (r.get("canonical_solution") or "")))
    for line in (EVAL / "livecodebench_v6" / "test6.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        out.append((f"livecodebench:{r.get('question_id')}", (r.get("question_content") or "") + "\n" + (r.get("starter_code") or "")))
    for line in (EVAL / "cruxeval" / "test.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        out.append((f"cruxeval:{r.get('id')}", r.get("code") or ""))
    return out


def build_index() -> dict[tuple[str, ...], str]:
    index: dict[tuple[str, ...], str] = {}
    for name, text in benchmark_texts():
        for g in windows(text):
            index.setdefault(g, name)
    return index


def stock_windows(index: dict, docs: Iterable[str]) -> set[tuple[str, ...]]:
    """Benchmark windows that hit more than MAX_DF candidate documents (boilerplate, not leaks)."""
    df: Counter = Counter()
    for text in docs:
        df.update(g for g in windows(text) if g in index)
    return {g for g, n in df.items() if n > MAX_DF}


def hits(index: dict, stock: set, text: str) -> list[str]:
    return sorted({index[g] for g in windows(text) if g in index and g not in stock})
