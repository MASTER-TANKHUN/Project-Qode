#!/usr/bin/env python3
r"""Competitive traces, stage 2: run each kept answer's code against the problem's tests.

Two modes:

    python competitive_v1_verify.py export                     # host: no code runs
    docker run --rm --network none --memory 8g --cpus 12 \
        -v "<pqode>:/code:ro" -v "D:/PQode/M2Data/work/competitive_v1/verify:/work" \
        -v "D:/PQode/M2Data/raw/handoff_other_account:/handoff:ro" \
        pqode-sandbox python -u /code/scripts/corpus_queue/competitive_v1_verify.py run --workers 12

``export`` writes ``verify/pending.jsonl`` ({uid, code, tests}) for stage-1 rows that are kept and have
tests in hand: codeforces-cots (public + private + generated tests; problem_type "diff" only, since
checker/interactive problems cannot be judged by comparing output). At most MAX_TESTS tests per problem.
``run`` (inside the sandbox only) writes ``verify/verified.jsonl`` ({uid, verdict, passed, total});
resumable, flushed per row. Ends with VERIFY_DONE.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

MAX_TESTS = 40


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def export() -> None:
    import pyarrow.parquet as pq
    import zstandard as zstd

    raw = Path("D:/PQode/M2Data/raw/lcb_v1/codeforces-cots")
    stage1 = Path("D:/PQode/M2Data/work/competitive_v1/stage1")
    out_dir = Path("D:/PQode/M2Data/work/competitive_v1/verify")
    out_dir.mkdir(parents=True, exist_ok=True)
    tests: dict[str, list[dict]] = {}
    cols = ["id", "problem_type", "public_tests", "private_tests", "generated_tests"]
    for f in sorted(glob.glob(str(raw / "*" / "*.parquet"))):
        for r in pq.read_table(f, columns=cols).to_pylist():
            if r["id"] in tests or r["problem_type"] != "diff":
                continue
            ts = []
            for key in ("public_tests", "private_tests", "generated_tests"):
                t = r[key] or {}
                ts += [{"input": i, "output": o} for i, o in zip(t.get("input") or [], t.get("output") or [])]
            if ts:
                tests[r["id"]] = ts[:MAX_TESTS]
    log(f"problems with diff tests: {len(tests):,}")
    n = 0
    with open(out_dir / "pending.jsonl", "w", encoding="utf-8") as out:
        for src in ("cots_py", "cots_py_ed"):
            with open(stage1 / f"{src}.jsonl.zst", "rb") as fh:
                for line in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
                    r = json.loads(line)
                    pid = r["uid"].split(":")[1]
                    if r["drop"] or pid not in tests:
                        continue
                    out.write(json.dumps({"uid": r["uid"], "code": r["code"], "tests": tests[pid]}) + "\n")
                    n += 1
    log(f"pending rows: {n:,}")
    print("EXPORT_DONE", flush=True)


def _verify(row: dict) -> dict:
    from mutate_pqrh import run_stdin
    try:
        r = run_stdin(row["code"], row["tests"])
    except Exception as exc:  # noqa: BLE001 - one bad row must not stop the pool
        r = {"verdict": "RUNNER_EXCEPTION", "error": str(exc)[:200]}
    return {"uid": row["uid"], "verdict": r.get("verdict"), "passed": r.get("passed"), "total": r.get("total")}


def run(workers: int) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, "/handoff")   # check_handcode.py (imported by mutate_handcode) lives in raw/handoff_other_account
    work = Path("/work")
    out_path = work / "verified.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["uid"])
            except (json.JSONDecodeError, KeyError):
                pass
    rows = [r for r in map(json.loads, (work / "pending.jsonl").open(encoding="utf-8")) if r["uid"] not in done]
    log(f"{len(done):,} done, {len(rows):,} to go")
    start = time.time()
    with open(out_path, "a", encoding="utf-8") as out, Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_verify, rows, chunksize=4), 1):
            out.write(json.dumps(r) + "\n")
            out.flush()
            if i % 1000 == 0 or i == len(rows):
                rate = i / (time.time() - start)
                log(f"verify {i:,}/{len(rows):,} ({rate:.1f}/s, ~{(len(rows) - i) / rate / 60:.0f} min left)")
    print("VERIFY_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("export", "run"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    export() if a.mode == "export" else run(a.workers)
