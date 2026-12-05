#!/usr/bin/env python3
r"""Verify rollout samples INSIDE the Docker sandbox (code answers are executed here), then write SFT rows.

    docker run --rm --network none --memory 8g --cpus 8 -v "<pqode>:/code:ro" -v "D:/PQode/M2Data/rollouts/r1:/w" \
        pqode-sandbox python -u /code/gym/rollout_verify.py /w/cands.jsonl --workers 8

Writes ``<cands>.verified.jsonl`` (per task: pass list, pass rate), ``<cands>.sft.jsonl`` (chat rows, same schema as
the identity chats: id, lang, effort, messages with thinking) and ``<cands>.stats.json``.
Selection: tasks with 0 < pass rate; mid pass rate (<= 0.75) keeps up to 2 distinct passing samples, easy tasks
(> 0.75) keep 1. Samples that were force-closed or did not finish are never kept.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.verifiers import verify  # noqa: E402


def check(job: tuple[dict, str]) -> bool:
    task, answer = job
    try:
        return bool(verify(task, answer)["pass"])
    except Exception:  # a crashing verifier counts as a fail, never as a pass
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cands", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rows = [json.loads(l) for l in a.cands.open(encoding="utf-8") if l.strip()]
    jobs = [(r["task"], s["answer"]) for r in rows for s in r["samples"]]
    with Pool(a.workers) as pool:
        flat = pool.map(check, jobs, chunksize=4)
    stem = a.cands.with_suffix("")
    stats: dict = defaultdict(Counter)
    sft = []
    it = iter(flat)
    with open(f"{stem}.verified.jsonl", "w", encoding="utf-8") as fv:
        for r in rows:
            t, ss = r["task"], r["samples"]
            ok = [next(it) and s["finished"] and not s["forced_close"] for s in ss]
            rate = sum(ok) / len(ss)
            fv.write(json.dumps({"task_id": t["task_id"], "family": t["family"], "pass": ok, "pass_rate": rate}) + "\n")
            f = stats[t["family"]]
            f["tasks"] += 1
            f["samples"] += len(ss)
            f["passed_samples"] += sum(ok)
            f["forced_close"] += sum(s["forced_close"] for s in ss)
            f["rate_0"] += rate == 0
            f["rate_mid"] += 0 < rate <= 0.75
            f["rate_high"] += rate > 0.75
            keep, seen = (2 if rate <= 0.75 else 1), set()
            for k, s in enumerate(ss):
                if ok[k] and s["answer"] not in seen and len(seen) < keep:
                    seen.add(s["answer"])
                    sft.append({"id": f"ro1-{t['task_id']}-{k}", "lang": t.get("lang", "en"), "effort": "high",
                                "source": f"rollout_{t['family']}", "pass_rate": rate,
                                "messages": [{"role": "user", "content": r["user"]},
                                             {"role": "assistant", "thinking": s["thinking"].strip(),
                                              "content": s["answer"].strip()}]})
                    f["kept_rows"] += 1
    with open(f"{stem}.sft.jsonl", "w", encoding="utf-8") as fs:
        for row in sft:
            fs.write(json.dumps(row, ensure_ascii=False) + "\n")
    out = {fam: dict(c) for fam, c in stats.items()}
    Path(f"{stem}.stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    print("VERIFY_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
