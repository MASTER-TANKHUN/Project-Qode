#!/usr/bin/env python3
r"""T1 DeepSeek rows, stage 2 (INSIDE pqode-sandbox only: runs model-written code).

    docker run --rm --network none --memory 8g --cpus 8 -v "<pqode>:/code:ro" \
        -v "D:/PQode/M2Data/raw/t1_deepseek_v1:/work" pqode-sandbox \
        python -u /code/scripts/corpus_queue/verify_t1_deepseek.py --workers 8

A row is kept when: the fast code reproduces the statement's example (test 0) exactly, the brute and the fast
code print the same thing on every test the brute finishes, no test makes the fast code fail, and at least
MIN_AGREE tests agree. Kept tests are the agreed inputs with the RUN output (the teacher's hand-computed
outputs are not trusted). Writes verified.jsonl (per row verdict) and final.jsonl (kept chat rows).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

MIN_AGREE = 5
TIMEOUT = 5


def run(code_path: str, inp: str) -> str | None:
    try:
        p = subprocess.run([sys.executable, code_path], input=inp, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return None
    return p.stdout if p.returncode == 0 else None


def norm(s: str) -> list[str]:
    return s.split()


def check(row: dict) -> dict:
    with tempfile.TemporaryDirectory() as d:
        fast, brute = Path(d, "fast.py"), Path(d, "brute.py")
        fast.write_text(row["code"], encoding="utf-8")
        brute.write_text(row["brute"], encoding="utf-8")
        kept = []
        for i, t in enumerate(row["tests"]):
            f = run(str(fast), t["input"])
            if f is None:
                return {"uid": row["uid"], "ok": False, "why": f"fast failed/timeout on test {i}"}
            if i == 0 and norm(f) != norm(t["output"]):
                return {"uid": row["uid"], "ok": False, "why": "example output mismatch"}
            b = run(str(brute), t["input"])
            if b is None:
                continue  # brute too slow or broken on this input: not evidence either way
            if norm(b) != norm(f):
                return {"uid": row["uid"], "ok": False, "why": f"fast != brute on test {i}"}
            kept.append({"input": t["input"], "output": f.strip() + "\n"})
    if len(kept) < MIN_AGREE:
        return {"uid": row["uid"], "ok": False, "why": f"only {len(kept)} agreed tests"}
    return {"uid": row["uid"], "ok": True, "why": "", "tests": kept}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--work", type=Path, default=Path("/work"))
    a = ap.parse_args()
    pend = [json.loads(l) for l in (a.work / "pending.jsonl").open(encoding="utf-8")]
    with Pool(a.workers) as pool:
        res = pool.map(check, pend)
    with (a.work / "verified.jsonl").open("w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps({k: v for k, v in r.items() if k != "tests"}) + "\n")
    good = {r["uid"]: r["tests"] for r in res if r["ok"]}
    n = 0
    with (a.work / "final.jsonl").open("w", encoding="utf-8") as f:
        for line in (a.work / "rows.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            if row["id"] in good:
                row["tests"] = good[row["id"]]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
    why = {}
    for r in res:
        if not r["ok"]:
            k = r["why"].split(" on test")[0]
            why[k] = why.get(k, 0) + 1
    print(f"VERIFY_DONE kept {n}/{len(pend)} rejected {why}", flush=True)


if __name__ == "__main__":
    main()
