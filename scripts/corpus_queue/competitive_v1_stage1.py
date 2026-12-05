#!/usr/bin/env python3
r"""Competitive-programming traces, stage 1: normalise, decontaminate, date-cut, measure (user GO 2026-10-04).

Reads ``raw/lcb_v1`` (downloaded 2026-10-04, all cc-by-4.0 or apache-2.0) and writes one candidate row per
(problem, response) to ``work/competitive_v1/stage1/<src>.jsonl.zst``. Nothing is selected here; stage 2
runs tests in the Docker sandbox and stage 3 picks the shortest passing trace per problem (think cap ~16K).

Sources (Python only):
* ``cots_py`` / ``cots_py_ed``: open-r1/codeforces-cots, R1 traces; tests are in the row (public/private/
  generated). Kept only with finish_reason == "stop".
* ``ocr0`` / ``ocr1``: nvidia/OpenCodeReasoning, R1 traces, no tests. split_1 rows carry no problem text
  ("-"); the TACO ones are filled from TACO train by index, the APPS ones are dropped (APPS not downloaded).
  Rows from a test/valid split are dropped (those are eval sets).
* ``rstar_seed``: microsoft/rStar-Coder seed_sft, QwQ traces with the authors' test result ``is_passed``.
* ``rstar_syn``: rStar-Coder synthetic_sft, QwQ traces on synthetic problems, no test result.
* ``leetcode``: newfacade/LeetCodeDataset train, short non-think answers with tests and dates.

Row: uid, src, licence, pkey (problem hash), problem, thinking, answer, code, date, passed (True/False/None),
think_tok, answer_tok, problem_tok, decon_hits, drop (None or the reason).

Decontamination: word 13-grams (as decontam_anneal.py) over HumanEval+, MBPP+, LiveCodeBench test..test6,
BigCodeBench, LBPP (all languages) and LeetCodeDataset test (not TACO test; see eval_items). A gram that
appears in >= 3 different eval items is a stock phrase ("the first line contains ...") and is not counted.
A row whose problem + answer share >= 20% of ONE eval item's counted grams (and >= 3), or >= 50 of
them, is dropped as ``decontam``. Date cut: a dated problem on or after
LCB_CUTOFF is dropped (those months are the LiveCodeBench window we score on).

Prints timestamped progress; ends with STAGE1_DONE and writes report.json.
"""

from __future__ import annotations

import glob
import gzip
import hashlib
import io
import json
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

RAW = Path("D:/PQode/M2Data/raw/lcb_v1")
EVAL = Path("D:/PQode/M2Data/eval_reserve/code_benchmarks")
LCB_HF = Path("D:/PQode/M2Data/hf_cache/hub/datasets--livecodebench--code_generation_lite/snapshots")
OUT = Path("D:/PQode/M2Data/work/competitive_v1/stage1")
LCB_CUTOFF = "2024-08-01"
N, STOCK_DF, MIN_HITS, MIN_DISTINCT, MIN_SHARE = 13, 3, 3, 7, 0.2
_WORD = re.compile(r"[a-z0-9]+")
_CODE = re.compile(r"```(?:python|py|python3)?\s*\n(.*?)```", re.S)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text or "").lower())


def gram_hash(gram) -> int:
    return int.from_bytes(hashlib.blake2b(" ".join(gram).encode(), digest_size=8).digest(), "big")


def grams(text: str) -> set[int]:
    w = words(text)
    return {gram_hash(w[i:i + N]) for i in range(len(w) - N + 1) if len(set(w[i:i + N])) >= MIN_DISTINCT}


def pkey(problem: str) -> str:
    return hashlib.sha1(" ".join(words(problem)[:400]).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- eval index
def eval_items() -> list[tuple[str, str]]:
    out = []
    for name, path in (("humaneval_plus", "evalplus/HumanEvalPlus-v0.1.10.jsonl.gz"),
                       ("mbpp_plus", "evalplus/MbppPlus-v0.2.0.jsonl.gz")):
        with gzip.open(EVAL / path, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out.append((name, (r.get("prompt") or "") + "\n" + (r.get("canonical_solution") or "")))
    lcb = sorted(glob.glob(str(LCB_HF / "*" / "test*.jsonl"))) + [str(EVAL / "livecodebench_v6" / "test6.jsonl")]
    for path in lcb:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out.append(("livecodebench", r.get("question_content") or ""))
    for path in glob.glob(str(EVAL / "bigcodebench" / "data" / "v0.1.4-*.parquet")):
        for r in pq.read_table(path, columns=["complete_prompt", "canonical_solution"]).to_pylist():
            out.append(("bigcodebench", r["complete_prompt"] + "\n" + r["canonical_solution"]))
    for path in glob.glob(str(EVAL / "lbpp" / "*" / "*.parquet")):
        for r in pq.read_table(path, columns=["instruction", "completion"]).to_pylist():
            out.append(("lbpp", (r["instruction"] or "") + "\n" + (r["completion"] or "")))
    with open(RAW / "LeetCodeDataset" / "LeetCodeDataset-test.jsonl", encoding="utf-8") as fh:
        for line in fh:
            out.append(("leetcode_test", json.loads(line)["problem_description"]))
    # TACO test is NOT here (decided 2026-10-04): it is 1,000 old Codeforces/AtCoder problems, we never
    # score on it, and as a deny list it removed 37% of codeforces-cots. TACO test ROWS stay out of
    # training anyway (ocr "eval_split" drop; TACO itself is read from train files only).
    return out


def build_index(path: Path) -> dict:
    """Saves (gram, item) pairs for every non-stock gram; a gram in >= STOCK_DF items is stock."""
    items = eval_items()
    owners: dict[int, set[int]] = defaultdict(set)
    for i, (_, text) in enumerate(items):
        for g in grams(text):
            owners[g].add(i)
    pairs = [(g, i) for g, its in owners.items() if len(its) < STOCK_DF for i in its]
    np.save(path, np.array(pairs, dtype=np.uint64).reshape(-1, 2))
    np.save(path.with_name("eval_item_sizes.npy"), np.bincount([i for _, i in pairs], minlength=len(items)))
    by = Counter(n for n, _ in items)
    return {"items": dict(by), "grams": len(owners), "stock_dropped": sum(len(v) >= STOCK_DF for v in owners.values())}


# ---------------------------------------------------------------- workers
_TOK = None
_IDX: dict[int, tuple[int, ...]] = {}


def _init(index_path: str) -> None:
    global _TOK, _IDX
    from train.tokenizer_qtok import load_qtok
    _TOK = load_qtok()
    acc: dict[int, list[int]] = defaultdict(list)
    for g, i in np.load(index_path).tolist():
        acc[g].append(i)
    _IDX = {g: tuple(v) for g, v in acc.items()}
    global _SIZE
    _SIZE = np.load(Path(index_path).with_name("eval_item_sizes.npy"))


_SIZE = None


def item_hits(*texts: str) -> tuple[int, float]:
    """(grams, share of that item's grams) for the ONE eval item these texts overlap most.

    A leak copies one item, so it shares most of that item's grams; stock problem phrasing
    ("each test case contains n integers a 1 a 2 ...") shares a handful."""
    per: Counter = Counter()
    for g in set().union(*(grams(t) for t in texts)):
        for i in _IDX.get(g, ()):
            per[i] += 1
    if not per:
        return 0, 0.0
    i, n = max(per.items(), key=lambda kv: kv[1] / max(1, _SIZE[kv[0]]))
    return n, n / max(1, int(_SIZE[i]))


def _ntok(text: str) -> int:
    return len(_TOK.encode(text)) if text else 0


def split_trace(resp: str) -> tuple[str | None, str]:
    if "</think>" not in resp:
        return None, resp.strip()
    head, _, tail = resp.rpartition("</think>")
    head = head.strip()
    if head.startswith("<think>"):
        head = head[len("<think>"):].strip()
    return head, tail.strip()


def finish(row: dict) -> dict:
    """Shared tail: split, extract code, count tokens, decontam, date cut."""
    if row.get("drop"):
        return row
    if row["thinking"] is None and row["answer"] is None:
        row["thinking"], row["answer"] = split_trace(row.pop("response"))
    else:
        row.pop("response", None)
    codes = _CODE.findall(row["answer"] or "")
    row["code"] = codes[-1].strip() if codes else None
    row["think_tok"] = _ntok(row["thinking"] or "")
    row["answer_tok"] = _ntok(row["answer"])
    row["problem_tok"] = _ntok(row["problem"])
    hits, share = item_hits(row["problem"], row["answer"] or "")
    row["decon_hits"], row["decon_share"] = hits, round(share, 3)
    if row["src"] != "leetcode" and row["thinking"] is None:
        row["drop"] = "no_think_end"
    elif not row["code"]:
        row["drop"] = "no_code"
    elif hits >= MIN_HITS and (share >= MIN_SHARE or hits >= 50):
        row["drop"] = "decontam"
    elif row["date"] and row["date"] >= LCB_CUTOFF:
        row["drop"] = "after_lcb_cutoff"
    return row


def work(batch: list[dict]) -> list[dict]:
    return [finish(r) for r in batch]


# ---------------------------------------------------------------- readers
def base(src, uid, licence, problem, response, date=None, passed=None, thinking=None, answer=None, drop=None):
    return {"uid": uid, "src": src, "licence": licence, "pkey": pkey(problem or ""), "problem": problem or "",
            "response": response or "", "thinking": thinking, "answer": answer, "date": date,
            "passed": passed, "drop": drop}


def day(ts) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%d")


def batches(files, columns, size=2000):
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=size, columns=columns):
            yield b.to_pylist()


def read_cots(sub: str, src: str):
    files = sorted(glob.glob(str(RAW / "codeforces-cots" / sub / "*.parquet")))
    for rows in batches(files, ["id", "prompt", "generation", "finish_reason", "contest_start"]):
        yield [base(src, f"{src}:{r['id']}:{i}", "cc-by-4.0", r["prompt"], r["generation"],
                    date=day(r["contest_start"]),
                    drop=None if r["finish_reason"] == "stop" else "not_finished") for i, r in enumerate(rows)]


def taco_train_questions() -> list[str]:
    qs: list[str] = []
    for f in sorted(glob.glob(str(RAW / "TACO" / "ALL" / "train-*.parquet"))):
        qs += pq.read_table(f, columns=["question"]).column("question").to_pylist()
    return qs


def read_ocr(split_dir: str, src: str, taco_q: list[str]):
    files = sorted(glob.glob(str(RAW / "OpenCodeReasoning" / split_dir / "*.parquet")))
    cols = ["id", "input", "output", "license", "dataset", "split"] + (["index"] if split_dir == "split_1" else [])
    for rows in batches(files, cols):
        out = []
        for r in rows:
            problem, drop = r["input"], None
            if r["split"] not in ("train", None):
                drop = "eval_split"
            if problem == "-":
                if r["dataset"] == "taco" and r.get("index") is not None and int(r["index"]) < len(taco_q):
                    problem = taco_q[int(r["index"])]
                else:
                    problem, drop = "", drop or "no_problem_text"
            out.append(base(src, f"{src}:{r['id']}", r["license"] or "cc-by-4.0", problem, r["output"], drop=drop))
        yield out


def read_rstar_seed():
    files = sorted(glob.glob(str(RAW / "rStar-Coder" / "seed_sft" / "*.parquet")))
    n = 0
    for rows in batches(files, ["question_id", "question", "response", "is_passed"]):
        out = []
        for r in rows:
            n += 1
            out.append(base("rstar_seed", f"rstar_seed:{r['question_id']}:{n}", "cc-by-4.0", r["question"],
                            r["response"], passed=bool(r["is_passed"]),
                            drop=None if r["is_passed"] else "failed_tests"))
        yield out


def read_rstar_syn():
    files = sorted(glob.glob(str(RAW / "rStar-Coder" / "synthetic_sft" / "*.parquet")))
    n = 0
    for rows in batches(files, ["question", "response"]):
        out = []
        for r in rows:
            n += 1
            out.append(base("rstar_syn", f"rstar_syn:{n}", "cc-by-4.0", r["question"], r["response"]))
        yield out


def read_leetcode():
    rows = []
    with open(RAW / "LeetCodeDataset" / "LeetCodeDataset-train.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            problem = r["problem_description"] + "\n\n" + r["starter_code"]
            rows.append(base("leetcode", f"leetcode:{r['task_id']}", "apache-2.0", problem, None,
                             date=r.get("estimated_date"), thinking=None, answer=r["response"]))
    for i in range(0, len(rows), 2000):
        yield rows[i:i + 2000]


# ---------------------------------------------------------------- main
def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    index_path = OUT / "eval_grams.npy"
    log("build eval 13-gram index")
    report = {"cutoff": LCB_CUTOFF, "index": build_index(index_path), "sources": {}}
    log(f"index {report['index']}")
    taco_q = taco_train_questions()
    log(f"TACO train questions {len(taco_q)}")
    jobs = [
        ("cots_py", lambda: read_cots("solutions_py_decontaminated", "cots_py")),
        ("cots_py_ed", lambda: read_cots("solutions_w_editorials_py_decontaminated", "cots_py_ed")),
        ("leetcode", read_leetcode),
        ("rstar_seed", read_rstar_seed),
        ("ocr0", lambda: read_ocr("split_0", "ocr0", taco_q)),
        ("ocr1", lambda: read_ocr("split_1", "ocr1", taco_q)),
        ("rstar_syn", read_rstar_syn),
    ]
    force = "--force" in sys.argv          # rewrite sources whose .done marker exists
    only = set(sys.argv[1:]) - {"--force"}
    with Pool(8, initializer=_init, initargs=(str(index_path),)) as pool:
        for k, (src, reader) in enumerate(jobs, 1):
            if only and src not in only:
                continue
            done = OUT / f"{src}.done"
            if done.exists() and not force:
                log(f"{k}/{len(jobs)} {src} already done")
                report["sources"][src] = json.loads(done.read_text())
                continue
            log(f"{k}/{len(jobs)} start {src}")
            stats = {"rows": 0, "drop": Counter(), "kept": 0, "kept_problems": set(), "think_tok": []}
            with open(OUT / f"{src}.jsonl.zst", "wb") as raw_fh:
                with zstd.ZstdCompressor(level=6).stream_writer(raw_fh) as zfh:
                    w = io.TextIOWrapper(zfh, encoding="utf-8")
                    for rows in pool.imap(work, reader(), chunksize=1):
                        for r in rows:
                            stats["rows"] += 1
                            stats["drop"][r["drop"] or "kept"] += 1
                            if not r["drop"]:
                                stats["kept"] += 1
                                stats["kept_problems"].add(r["pkey"])
                                stats["think_tok"].append(r.get("think_tok", 0))
                            w.write(json.dumps(r, ensure_ascii=False) + "\n")
                        if stats["rows"] % 50000 < len(rows):
                            log(f"   {src} {stats['rows']:,} rows, kept {stats['kept']:,}")
                    w.flush()
            tt = np.array(stats["think_tok"] or [0])
            summary = {"rows": stats["rows"], "kept": stats["kept"], "kept_problems": len(stats["kept_problems"]),
                       "drop": dict(stats["drop"]),
                       "think_tok_p50": int(np.percentile(tt, 50)), "think_tok_p90": int(np.percentile(tt, 90)),
                       "think_tok_le16k": int((tt <= 16384).sum())}
            done.write_text(json.dumps(summary))
            report["sources"][src] = summary
            log(f"{k}/{len(jobs)} done {src} {summary}")
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    log("STAGE1_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
