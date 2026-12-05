#!/usr/bin/env python3
r"""Competitive traces, stage 3: one trace per problem -> SFT pool (user rules 2026-10-04).

Rules: think <= THINK_CAP tokens; per problem keep the SHORTEST trace that is known correct; when no
trace of a problem is known correct, keep its shortest trace in the UNVERIFIED pool (lower tier).
Shortest-correct already mixes lengths: easy problems get short thinking, hard ones long.

"Known correct":
* cots_py / cots_py_ed: ACCEPTED on its problem's tests in the sandbox (stage 2, verify/verified.jsonl).
  A trace that FAILED there is never used; a checker/interactive problem (not run) is unverified.
* rstar_seed: the authors' is_passed (stage 1 already dropped the failed ones).
* leetcode: the dataset's own answer (no thinking; it becomes an effort-low row).
* ocr0, ocr1, rstar_syn: no tests in hand -> unverified.

Output D:/PQode/M2Data/sft_competitive_v1/{verified,unverified}.jsonl in the build_sft_v1 row shape
(+ licence, think_tokens) and report.json. 2% of problems (by key) go to held_*.jsonl.
"""

from __future__ import annotations

import io
import json
import hashlib
import sys
import time
from collections import Counter
from pathlib import Path

import zstandard as zstd

D = Path("D:/PQode/M2Data")
STAGE1 = D / "work/competitive_v1/stage1"
VERIFIED = D / "work/competitive_v1/verify/verified.jsonl"
OUT = D / "sft_competitive_v1"
THINK_CAP = 16384
SOURCES = ("cots_py", "cots_py_ed", "rstar_seed", "leetcode", "ocr0", "ocr1", "rstar_syn")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rows(src: str):
    with open(STAGE1 / f"{src}.jsonl.zst", "rb") as fh:
        for line in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
            yield json.loads(line)


def held(key: str) -> bool:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 50 == 0


def main() -> int:
    verdict = {}
    for line in VERIFIED.open(encoding="utf-8"):
        r = json.loads(line)
        verdict[r["uid"]] = r["verdict"]
    log(f"sandbox verdicts: {Counter(verdict.values())}")
    # pass 1: the winning uid per problem (only ranks and ids in memory; the texts are ~40 GB)
    best: dict[str, tuple] = {}            # pkey -> (rank, uid, verified)
    stats: Counter = Counter()

    def eligible(src: str, r: dict):
        if r["drop"]:
            return None
        if r["think_tok"] > THINK_CAP:
            stats[f"{src}:over_cap"] += 1
            return None
        if src.startswith("cots"):
            v = verdict.get(r["uid"])
            if v is not None and v != "ACCEPTED":
                stats[f"{src}:failed_tests"] += 1
                return None
            return v == "ACCEPTED"
        return src in ("rstar_seed", "leetcode")

    for src in SOURCES:
        for r in rows(src):
            stats[f"{src}:rows"] += 1
            ok = eligible(src, r)
            if ok is None:
                continue
            stats[f"{src}:eligible"] += 1
            rank = (0 if ok else 1, r["think_tok"] + r["answer_tok"])
            if r["pkey"] not in best or rank < best[r["pkey"]][0]:
                best[r["pkey"]] = (rank, r["uid"], ok)
        log(f"pass 1: {src} read; {len(best):,} problems so far")
    chosen = {uid: ok for _, uid, ok in best.values()}
    # pass 2: write the chosen rows
    OUT.mkdir(parents=True, exist_ok=True)
    files = {(v, h): open(OUT / f"{'held_' if h else ''}{'verified' if v else 'unverified'}.jsonl", "w", encoding="utf-8")
             for v in (True, False) for h in (True, False)}
    tokens: Counter = Counter()
    for src in SOURCES:
        for r in rows(src):
            if r["uid"] not in chosen:
                continue
            r["verified"] = chosen.pop(r["uid"])
            write_row(r, files, stats, tokens)
        log(f"pass 2: {src} written")
    for f in files.values():
        f.close()
    report = {"think_cap": THINK_CAP, "problems": len(best), "stats": dict(stats), "trained_tokens": dict(tokens),
              "trained_tokens_verified": sum(v for k, v in tokens.items() if k.startswith("verified")),
              "trained_tokens_unverified": sum(v for k, v in tokens.items() if k.startswith("unverified"))}
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"report {json.dumps(report)}")
    log("SELECT_DONE")
    return 0


def write_row(r: dict, files: dict, stats: Counter, tokens: Counter) -> None:
    think = r["thinking"]
    row = {"id": f"comp_{r['uid']}", "source": f"competitive_{r['src']}", "licence": r["licence"],
           "lang": "en", "effort": "high" if think else "low", "format": "chat",
           "verified": r["verified"], "think_tokens": r["think_tok"],
           "messages": [{"role": "user", "content": r["problem"].strip()},
                        {"role": "assistant", **({"thinking": think} if think else {}), "content": r["answer"]}]}
    files[(r["verified"], held(r["pkey"]))].write(json.dumps(row, ensure_ascii=False) + "\n")
    key = ("verified" if r["verified"] else "unverified") + ":" + r["src"]
    stats[f"pick:{key}"] += 1
    tokens[key] += r["think_tok"] + r["answer_tok"]


if __name__ == "__main__":
    sys.exit(main())
