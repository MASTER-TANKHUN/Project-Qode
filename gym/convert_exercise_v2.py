r"""raw/exercise_v2 -> sft_exercise_v2/<source>.jsonl: verified instruction->code chats, 13-gram screened.

Nothing is executed here: every kept row was already execution-checked upstream.

* ``oci``: nvidia/OpenCodeInstruct (CC-BY-4.0), rows whose ``average_test_score`` is 1.0 and whose LLM
  judgement scores are all >= 4; the first ``--oci-max`` such rows in file order.
* ``sc2``: bigcode/self-oss-instruct-sc2-exec-filter-50k (ODC-BY), all rows (exec-filtered upstream).
* ``opc_edu`` / ``opc_pkg`` / ``opc_mceval``: OpenCoder opc-sft-stage2 (MIT) educational / package /
  multi-language subsets. ``evol_instruct`` is skipped (its responses carry OpenAI terms).

Rows with CJK text are dropped (same rule as sft_v1). A row is dropped when it shares a 13-word window
with HE+/MBPP+/LCB/CRUXEval that is not a stock phrase (document frequency > MAX_DF over all rows).

    python -m gym.convert_exercise_v2 [--oci-max 600000] [--workers 14]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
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
from gym import code_decontam as dc  # noqa: E402

RAW = Path("D:/PQode/M2Data/raw/exercise_v2")
OUT = Path("D:/PQode/M2Data/sft_exercise_v2")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
SOURCES = {
    "oci": (RAW / "nvidia__OpenCodeInstruct/data/*.parquet", "CC-BY-4.0", "input", "output"),
    "sc2": (RAW / "bigcode__self-oss-instruct-sc2-exec-filter-50k/data/*.parquet", "ODC-BY", "instruction", "response"),
    "opc_edu": (RAW / "OpenCoder-LLM__opc-sft-stage2/educational_instruct/*.parquet", "MIT", "instruction", "output"),
    "opc_pkg": (RAW / "OpenCoder-LLM__opc-sft-stage2/package_instruct/*.parquet", "MIT", "instruction", "output"),
    "opc_mceval": (RAW / "OpenCoder-LLM__opc-sft-stage2/mceval_instruct/*.parquet", "MIT", "instruction", "output"),
}
OCI_COLS = ["id", "input", "output", "domain", "generation_algorithm", "llm_judgement", "average_test_score"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def oci_ok(r: dict) -> bool:
    if r["average_test_score"] is None or float(r["average_test_score"]) < 1.0:
        return False
    try:
        j = json.loads(r["llm_judgement"] or "{}")
        return bool(j) and all(int(v.get("score", 0)) >= 4 for v in j.values() if isinstance(v, dict))
    except (ValueError, AttributeError, TypeError):
        return False


def rows(name: str, oci_max: int):
    pattern, _, q, a = SOURCES[name]
    n = 0
    for f in sorted(glob.glob(str(pattern))):
        cols = OCI_COLS if name == "oci" else None
        for r in pq.read_table(f, columns=cols).to_pylist():
            if name == "oci" and not oci_ok(r):
                continue
            user, asst = (r.get(q) or "").strip(), (r.get(a) or "").strip()
            if not user or not asst or CJK.search(user + asst):
                continue
            key = r.get("id") or r.get("seq_id") or hashlib.sha1(user.encode()).hexdigest()[:16]
            yield {"id": f"{name}:{key}", "user": user, "assistant": asst,
                   "extra": {k: r[k] for k in ("domain", "generation_algorithm") if k in r} | (
                       {"tag": r["tag"]} if "tag" in r else {})}
            n += 1
            if name == "oci" and n >= oci_max:
                return


_INDEX: dict = {}


def _init() -> None:
    global _INDEX
    _INDEX = dc.build_index()


def bench(text: str) -> list:
    return [g for g in dc.windows(text) if g in _INDEX]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oci-max", type=int, default=600_000)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    with Pool(args.workers, initializer=_init) as pool:
        for name in SOURCES:
            log(f"{name}: loading")
            data = list(rows(name, args.oci_max))
            log(f"{name}: {len(data):,} candidate rows; 13-gram screen")
            hits = list(pool.imap(bench, (d["user"] + "\n" + d["assistant"] for d in data), chunksize=256))
            df = Counter(g for h in hits for g in set(h))
            stock = {g for g, n in df.items() if n > dc.MAX_DF}
            kept, flagged = 0, 0
            licence = SOURCES[name][1]
            with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as fh:
                for d, h in zip(data, hits):
                    if any(g not in stock for g in h):
                        flagged += 1
                        continue
                    fh.write(json.dumps({"id": d["id"], "source": f"exercise_v2/{name}", "lang": "en",
                                         "licence": licence, **d["extra"],
                                         "messages": [{"role": "user", "content": d["user"]},
                                                      {"role": "assistant", "content": d["assistant"]}]},
                                        ensure_ascii=False) + "\n")
                    kept += 1
            chars = sum(len(d["user"]) + len(d["assistant"]) for d in data)
            report[name] = {"candidates": len(data), "kept": kept, "flagged": flagged,
                            "stock_windows": len(stock), "chars_candidates": chars, "licence": licence}
            log(f"{name}: kept {kept:,}, flagged {flagged:,}, {chars / 1e6:.0f}M chars")
            del data, hits
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("EXERCISE_V2_DONE", flush=True)


if __name__ == "__main__":
    main()
