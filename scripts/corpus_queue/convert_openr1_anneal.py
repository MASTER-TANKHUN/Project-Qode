#!/usr/bin/env python3
r"""OpenR1-Math-220k reasoning traces, filtered -> anneal documents (job J47).

J07 was excluded on 2026-08-22 (NuminaMath lineage, olympiad sources). Re-checked
2026-10-24 against MATH-500, AIME 2024/2025, GSM8K and MMLU math: verbatim leaks
were 311/93,733 problems at word 13-grams, concentrated in amc_aime and aops_forum.
The user approved this filtered return (2026-10-24):

* drop the sources ``amc_aime`` and ``aops_forum`` whole;
* drop any problem sharing a word 8-gram with MATH-500, AIME 24/25, GSM8K
  (train+test) or MMLU math (stricter than the 13-gram anneal gate, which still runs);
* keep one trace per problem: the shortest generation that is complete
  (``is_reasoning_complete``) and correct by math-verify;
* keep only documents of at most ``MAX_TOKENS`` QTok tokens, so a trace is never
  split across 4K training sequences;
* sample (seeded) up to ``TARGET_TOKENS``.

Half the documents are plain Problem/Solution text, half the PQode1 chat layout
(trace in the think block, the final write-up as the answer), chosen by row hash.

    python scripts/corpus_queue/convert_openr1_anneal.py --limit 2000 --dry-run --preview 1
    python scripts/corpus_queue/convert_openr1_anneal.py
    python scripts/corpus_queue/decontam_anneal.py openr1 J47
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import OUT, RECEIPTS, hash64, normalize, now_utc  # noqa: E402
from train.anneal_render import SPECIALS, contains_special_spelling, render_chat  # noqa: E402
from train.tokenizer_qtok import load_qtok  # noqa: E402

RAW = Path(r"D:\PQode\M2Data\raw\J07\data")
EVAL = Path(r"D:\PQode\M2Data\eval_reserve")
JOB, NAME = "J47", "openr1_traces"
SEED = 20261024
DROP_SOURCES = {"amc_aime", "aops_forum"}
GRAM = 8
MAX_TOKENS = 4000          # 4096 minus room for BOS/EOS
TARGET_TOKENS = 100_000_000
TIER = 4
WORD = re.compile(r"[a-z0-9]+")
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def grams(text: str) -> set[str]:
    w = WORD.findall((text or "").lower())
    return {" ".join(w[i:i + GRAM]) for i in range(len(w) - GRAM + 1)}


def eval_grams() -> set[str]:
    texts = [json.loads(line)["problem"] for line in (EVAL / "math_reasoning" / "math500_test.jsonl").open(encoding="utf-8")]
    for path in sorted((EVAL / "math_reasoning").glob("aime_*.parquet")):
        texts += pq.read_table(path, columns=["problem"]).column("problem").to_pylist()
    for path in sorted((EVAL / "openai__gsm8k" / "main").glob("*.parquet")):
        texts += pq.read_table(path, columns=["question"]).column("question").to_pylist()
    for path in sorted(EVAL.glob("cais__mmlu/*mathematics/*.parquet")):
        texts += pq.read_table(path, columns=["question"]).column("question").to_pylist()
    out: set[str] = set()
    for t in texts:
        out |= grams(t)
    return out


def best_trace(row: dict) -> str | None:
    ok = [g for g, c, done in zip(row["generations"] or [], row["correctness_math_verify"] or [],
                                  row["is_reasoning_complete"] or []) if c and done and g]
    return min(ok, key=len) if ok else None


def split_trace(trace: str) -> tuple[str, str] | None:
    """(thinking, final answer text) from an R1 '<think>...</think> answer' generation."""
    head, sep, tail = trace.partition("</think>")
    if not sep or not tail.strip():
        return None
    return head.replace("<think>", "", 1).strip(), tail.strip()


def render(problem: str, thinking: str, final: str, key: int) -> str:
    if key % 2 == 0:
        return f"Problem:\n{problem}\n\nSolution:\n{thinking}\n\n{final}\n"
    return render_chat([{"role": "user", "content": problem},
                        {"role": "assistant", "thinking": thinking, "content": final}], effort="high")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="read at most N rows")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preview", type=int, default=0)
    args = ap.parse_args()

    bench = eval_grams()
    enc = load_qtok().encoding
    drops: collections.Counter[str] = collections.Counter()
    by_source: collections.Counter[str] = collections.Counter()
    seen: set[int] = set()
    docs: list[dict] = []
    n = 0
    cols = ["problem", "source", "generations", "correctness_math_verify", "is_reasoning_complete"]
    for path in sorted(glob.glob(str(RAW / "*.parquet"))):
        for row in pq.read_table(path, columns=cols).to_pylist():
            if args.limit is not None and n >= args.limit:
                break
            n += 1
            src = row["source"]
            if src in DROP_SOURCES:
                drops[f"source:{src}"] += 1
                continue
            problem = normalize(row["problem"] or "").strip()
            key = hash64(problem)
            if not problem or key in seen:
                drops["empty_or_duplicate"] += 1
                continue
            if grams(problem) & bench:
                drops["benchmark_8gram"] += 1
                continue
            trace = best_trace(row)
            parts = split_trace(trace) if trace else None
            if parts is None:
                drops["no_verified_complete_trace"] += 1
                continue
            text = render(problem, *parts, key)
            if contains_special_spelling(problem + parts[0] + parts[1]):
                drops["special_spelling"] += 1
                continue
            if CJK.search(text):   # R1 sometimes drifts into Chinese mid-trace; not a TH/EN/code target
                drops["cjk"] += 1
                continue
            seen.add(key)
            docs.append({"key": key, "text": text, "set": src})

    lengths = enc.encode_batch([d["text"] for d in docs], num_threads=8,
                               allowed_special=set(SPECIALS), disallowed_special=())
    fitting = []
    for d, ids in zip(docs, lengths):
        if len(ids) > MAX_TOKENS:
            drops["over_4k_tokens"] += 1
            continue
        d["tokens"] = len(ids)
        fitting.append(d)
    random.Random(SEED).shuffle(fitting)
    rows, total = [], 0
    for d in fitting:
        if total + d["tokens"] > TARGET_TOKENS:
            drops["over_target"] += 1
            continue
        total += d["tokens"]
        rows.append(d)
    rows.sort(key=lambda d: d["key"])
    for d in rows:
        by_source[d["set"]] += 1

    for d in rows[: args.preview]:
        print("=" * 60)
        print(d["text"][:2000])

    summary = {"job": JOB, "status": "PASS", "source": str(RAW), "rows_read": n, "candidates": len(docs),
               "fit_4k": len(fitting), "docs_emitted": len(rows), "tokens_emitted": total,
               "per_source": dict(by_source), "drops": dict(drops.most_common()),
               "rules": {"drop_sources": sorted(DROP_SOURCES), "benchmark_gram": GRAM, "max_tokens": MAX_TOKENS,
                         "target_tokens": TARGET_TOKENS, "trace": "shortest complete + math-verify correct"},
               "dry_run": args.dry_run, "finished_utc": now_utc()}
    if not args.dry_run:
        out_dir = OUT / JOB
        out_dir.mkdir(parents=True, exist_ok=True)
        base = out_dir / NAME
        hashes = bytearray()
        with base.with_suffix(".jsonl.zst").open("wb") as fh, zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
            for d in rows:
                row = {"text": d["text"], "src": JOB, "domain": "math", "lang": "en", "q": TIER, "set": d["set"]}
                w.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                hashes += hash64(d["text"]).to_bytes(8, "big")
        base.with_suffix(".h64").write_bytes(bytes(hashes))
        base.with_suffix(".q8").write_bytes(bytes([TIER]) * len(rows))
        summary.update({"documents_on_disk": len(rows), "files_on_disk": 1,
                        "quality_tier_histogram": {str(TIER): len(rows)}})
        (RECEIPTS / f"{JOB}.extract.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
