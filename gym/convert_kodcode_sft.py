r"""KodCode-V1-SFT-R1 / -4o -> sft_kodcode/{r1,4o}.jsonl: correct responses to TRAIN-split KodCode tasks only.

A question is used only when gym_v1/F1_kodcode.jsonl holds it with split == "train", so it passed our own
re-verification and the 13-gram screen, and no val/private_eval question leaks into SFT. Only rows the
dataset marks correct (``r1_correctness`` / ``4o_correctness`` == "True") are kept. R1 rows keep their
``<think>`` text as the assistant ``thinking`` (English, as the PQode1 format wants) and are dropped when
it is longer than ``--max-think-chars`` (~3.5k tokens by default): very long, looping traces teach a
small model little. CC-BY-NC (hobby use only; tagged ``nc``).

    python -m gym.convert_kodcode_sft [--max-think-chars 12000]
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

RAW = Path("D:/PQode/M2Data/raw/kodcode_v1")
GYM = Path("D:/PQode/M2Data/gym_v1/F1_kodcode.jsonl")
OUT = Path("D:/PQode/M2Data/sft_kodcode")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
THINK = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.S)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def train_qids() -> set[str]:
    out = set()
    with GYM.open(encoding="utf-8") as fh:
        for line in fh:
            t = json.loads(line)
            if t["split"] == "train":
                out.add(t["provenance"]["question_id"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-think-chars", type=int, default=12_000)
    args = ap.parse_args()
    qids = train_qids()
    log(f"{len(qids):,} train-split KodCode questions")
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, flag in (("r1", "r1_correctness"), ("4o", "4o_correctness")):
        drops, kept = Counter(), 0
        files = sorted(glob.glob(str(RAW / f"KodCode-V1-SFT-{name.upper() if name == 'r1' else name}/data/train-*.parquet")))
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for f in files:
                for r in pq.read_table(f, columns=["question_id", "style", "subset", flag, "conversations"]).to_pylist():
                    if r[flag] != "True":
                        drops["not_correct"] += 1
                        continue
                    if r["question_id"] not in qids:
                        drops["not_train_task"] += 1
                        continue
                    conv = r["conversations"]
                    user = next((c["value"] for c in conv if c["from"] == "human"), "").strip()
                    reply = next((c["value"] for c in conv if c["from"] == "gpt"), "").strip()
                    thinking = None
                    if name == "r1":
                        m = THINK.match(reply)
                        if not m:
                            drops["no_think_block"] += 1
                            continue
                        thinking, reply = m.group(1).strip(), m.group(2).strip()
                        if len(thinking) > args.max_think_chars:
                            drops["think_too_long"] += 1
                            continue
                    if not user or not reply or CJK.search(user + reply + (thinking or "")):
                        drops["empty_or_cjk"] += 1
                        continue
                    asst = {"role": "assistant", "content": reply}
                    if thinking is not None:
                        asst["thinking"] = thinking
                    fh.write(json.dumps({"id": f"kodcode_{name}:{r['question_id']}", "source": f"kodcode_sft/{name}",
                                         "lang": "en", "licence": "CC-BY-NC-4.0", "tags": ["nc", f"subset:{r['subset']}",
                                                                                          f"style:{r['style']}"],
                                         "effort": "medium" if thinking else "low",
                                         "messages": [{"role": "user", "content": user}, asst]},
                                        ensure_ascii=False) + "\n")
                    kept += 1
        report[name] = {"kept": kept, "dropped": dict(drops)}
        log(f"{name}: kept {kept:,}  dropped {dict(drops)}")
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("KODCODE_SFT_DONE", flush=True)


if __name__ == "__main__":
    main()
