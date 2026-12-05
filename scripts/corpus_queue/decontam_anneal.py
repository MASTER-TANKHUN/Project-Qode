#!/usr/bin/env python3
r"""Find anneal documents (J33-J38) that contain text from any evaluation set.

Why: the anneal jobs are instruction-shaped (StackExchange answers, worked math,
explained code), the exact shape of the benchmarks, and they are seen last at a
low learning rate. A leaked test item there is worth more than one in the 4K mix.

Two indexes, both built only to make the deny list (eval text never trains):

* **English / code, word 13-grams.** Lower-cased ``[a-z0-9]+`` tokens, every
  13-token window. Sets: HellaSwag (val+test), ARC Easy/Challenge (val+test),
  PIQA (val+test), WinoGrande XL (val+test), MMLU (test+dev+val), LAMBADA,
  GSM8K (train+test), HumanEval+ and MBPP+ (prompt + reference solution),
  LiveCodeBench v6 (problem text). A document is flagged at **>= 1** hit.
* **Thai, 40-character windows.** The same index and rule as
  ``decontam_thai_exams.py`` (A-level 68, ThaiExam, Belebele, XCOPA, XNLI;
  probe stride 20, flag at >= 3 hits), imported from there.

Windows that hit more than ``MAX_DF`` candidate documents are stock phrases
(code idioms, instruction lines), not leaked items, and are not counted.

Output: ``manifests/decontam/anneal.deny.h64`` (big-endian uint64 doc hashes, the
same hash as the ``.h64`` sidecars), which ``build_corpus_v2_shards.py`` drops in
its dedup pass; ``anneal.report.json``; and every flagged document in
``extracted/_decontam/anneal_flagged.jsonl`` for review. The extracted files
themselves are not changed.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq
import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue import decontam_thai_exams as thai  # noqa: E402
from scripts.corpus_queue.extract_to_jsonl import OUT, hash64, now_utc  # noqa: E402

EVAL = Path(r"D:\PQode\M2Data\eval_reserve")
DENY_DIR = Path(r"D:\PQode\M2Data\manifests\decontam")
SOURCES = ("J33", "J34", "J35", "J36", "J37", "J38")
N, MIN_WORD_HITS, MAX_DF = 13, 1, 20
# Degenerate windows ("1 1 1 ...", "0 1 2 ... a b c", runs of dots or "x") match by
# accident, not by leakage. Measured 2026-10-03: they were most first-pass hits.
MIN_DISTINCT_WORDS, MIN_DISTINCT_CHARS = 7, 8
_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text or "").lower())


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


def _parquet(name: str, pattern: str, fields: tuple[str, ...]) -> list[tuple[str, str]]:
    out = []
    for path in sorted(EVAL.glob(pattern)):
        if "train" in path.relative_to(EVAL).as_posix() and name != "gsm8k":
            continue
        for r in pq.read_table(path, columns=list(fields)).to_pylist():
            out.append((name, " ".join(s for f in fields for s in _strings(r.get(f)))))
    return out


def english_texts() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    out += _parquet("hellaswag", "Rowan__hellaswag/data/*.parquet", ("ctx", "endings"))
    out += _parquet("arc", "allenai__ai2_arc/ARC-*/*.parquet", ("question", "choices"))
    out += _parquet("piqa", "ybisk__piqa/plain_text/*/*.parquet", ("goal", "sol1", "sol2"))
    out += _parquet("winogrande", "allenai__winogrande/winogrande_xl/*.parquet", ("sentence", "option1", "option2"))
    out += _parquet("mmlu", "cais__mmlu/all/*.parquet", ("question", "choices"))
    out += _parquet("gsm8k", "openai__gsm8k/main/*.parquet", ("question", "answer"))
    # 2026-10-24: post-train math evals, added with the OpenR1 traces (J47)
    out += _parquet("aime", "math_reasoning/aime_*.parquet", ("problem",))
    for line in (EVAL / "math_reasoning" / "math500_test.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        out.append(("math500", r["problem"] + "\n" + r["solution"]))
    for line in (EVAL / "EleutherAI__lambada_openai" / "data" / "lambada_test.jsonl").open(encoding="utf-8"):
        out.append(("lambada", json.loads(line)["text"]))
    evalplus = EVAL / "code_benchmarks" / "evalplus"
    for name, path, code in (("humaneval_plus", "HumanEvalPlus-v0.1.10.jsonl.gz", "canonical_solution"),
                             ("mbpp_plus", "MbppPlus-v0.2.0.jsonl.gz", "canonical_solution")):
        with gzip.open(evalplus / path, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out.append((name, (r.get("prompt") or "") + "\n" + (r.get(code) or "")))
    for line in (EVAL / "code_benchmarks" / "livecodebench_v6" / "test6.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        out.append(("livecodebench", (r.get("question_content") or "") + "\n" + (r.get("starter_code") or "")))
    return out


# hash(window) -> stable id; ids are assigned in a fixed enumeration order, so they
# agree across worker processes even though str/tuple hashes are salted per process.
_GRAMS: dict[int, int] = {}
_GRAM_NAMES: list[str] = []


def _init() -> None:
    for name, text in english_texts():
        w = words(text)
        for i in range(0, len(w) - N + 1):
            gram = tuple(w[i:i + N])
            if len(set(gram)) < MIN_DISTINCT_WORDS:
                continue
            key = hash(gram)
            if key not in _GRAMS:
                _GRAMS[key] = len(_GRAM_NAMES)
                _GRAM_NAMES.append(name)
    thai._init()


def scan_file(path_str: str) -> dict:
    path = Path(path_str)
    candidates: list[dict] = []
    n = 0
    with path.open("rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as st:
        for line in io.TextIOWrapper(st, encoding="utf-8"):
            if not line.strip():
                continue
            text = json.loads(line)["text"]
            n += 1
            w = words(text)
            word_hits = [g for g in (_GRAMS.get(hash(tuple(w[i:i + N]))) for i in range(0, len(w) - N + 1))
                         if g is not None]
            t = thai.norm(text)
            thai_hits = [x for x in (thai._WINDOWS.get(hash(t[i:i + thai.WIN]))
                                     for i in range(0, len(t) - thai.WIN + 1, thai.STRIDE)
                                     if len(set(t[i:i + thai.WIN])) >= MIN_DISTINCT_CHARS) if x is not None]
            if len(word_hits) >= MIN_WORD_HITS or len(thai_hits) >= thai.MIN_HITS:
                candidates.append({"h": hash64(text), "wg": word_hits, "th": thai_hits, "text": text})
    return {"source": path.parent.name, "file": path.name, "docs": n, "candidates": candidates}


def main() -> int:
    # Optional: decontam_anneal.py <name> <JOB...>, e.g. "wiki2026 J39 J40" -> wiki2026.deny.h64 etc.
    global SOURCES
    name = "anneal"
    if len(sys.argv) > 2:
        name, SOURCES = sys.argv[1], tuple(sys.argv[2:])
    started = time.time()
    files = [str(p) for s in SOURCES for p in sorted((OUT / s).glob("*.jsonl.zst"))]
    print(f"{len(files)} files from {SOURCES}", flush=True)
    _init()
    print(f"index: {len(_GRAMS):,} word 13-grams, {len(thai._WINDOWS):,} Thai windows", flush=True)
    # ~0.9 GB RAM per worker (each holds the n-gram index)
    with Pool(int(os.environ.get("DECONTAM_WORKERS", "3")), initializer=_init) as pool:
        results = pool.map(scan_file, files, chunksize=1)

    df_word: Counter = Counter()
    df_thai: Counter = Counter()
    for r in results:
        for c in r["candidates"]:
            df_word.update(set(c["wg"]))
            df_thai.update(set(c["th"]))
    boiler_word = {g for g, k in df_word.items() if k > MAX_DF}
    boiler_thai = {g for g, k in df_thai.items() if k > MAX_DF}

    DENY_DIR.mkdir(parents=True, exist_ok=True)
    flagged_dir = OUT / "_decontam"
    flagged_dir.mkdir(parents=True, exist_ok=True)
    deny_set: set[int] = set()
    by_source: Counter = Counter()
    by_eval: Counter = Counter()
    docs_by_source: Counter = Counter()
    examples: list[dict] = []
    # every output carries <name>: before 2026-10-24 the files were always "anneal.*", so each named run
    # overwrote the J33-J38 deny list (and the previous named run's)
    with (flagged_dir / f"{name}_flagged.jsonl").open("w", encoding="utf-8") as out:
        for r in results:
            docs_by_source[r["source"]] += r["docs"]
            for c in r["candidates"]:
                wg = [g for g in c["wg"] if g not in boiler_word]
                th = [g for g in c["th"] if g not in boiler_thai]
                if len(wg) < MIN_WORD_HITS and len(th) < thai.MIN_HITS:
                    continue
                names = Counter(_GRAM_NAMES[g] for g in wg) + Counter(thai._NAMES[g] for g in th)
                top = names.most_common(1)[0][0]
                deny_set.add(c["h"])
                by_source[r["source"]] += 1
                by_eval[top] += 1
                row = {"source": r["source"], "eval": top, "word_hits": len(wg), "thai_hits": len(th),
                       "evals": dict(names), "text": c["text"]}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                if sum(1 for e in examples if e["eval"] == top) < 3:
                    examples.append({k: row[k] for k in ("source", "eval", "word_hits", "thai_hits")}
                                    | {"head": c["text"][:300]})

    deny = sorted(deny_set)
    (DENY_DIR / f"{name}.deny.h64").write_bytes(b"".join(h.to_bytes(8, "big") for h in deny))
    report = {
        "rule": (f"word {N}-grams of [a-z0-9]+ tokens, flag at >= {MIN_WORD_HITS} hit; "
                 f"Thai {thai.WIN}-char windows, stride {thai.STRIDE}, flag at >= {thai.MIN_HITS} hits; "
                 f"windows in > {MAX_DF} candidate docs ignored as boilerplate"),
        "sources": list(SOURCES), "docs_scanned": dict(docs_by_source),
        "flagged": len(deny), "flagged_by_source": dict(by_source), "flagged_by_eval": dict(by_eval),
        "index_word_grams": len(_GRAMS), "index_thai_windows": len(thai._WINDOWS),
        "boilerplate_ignored": {"word": len(boiler_word), "thai": len(boiler_thai)},
        "examples": examples,
        "elapsed_seconds": round(time.time() - started, 1), "finished_utc": now_utc(),
    }
    (DENY_DIR / f"{name}.report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("docs_scanned", "flagged", "flagged_by_source", "flagged_by_eval",
                                             "boilerplate_ignored")}, ensure_ascii=False), flush=True)
    print("ANNEAL DECONTAM DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
