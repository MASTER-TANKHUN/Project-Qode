#!/usr/bin/env python3
r"""J44 ``code_exercise``: sft_exercise_v2 (verified instruction -> code) as anneal documents.

Input is ``gym/convert_exercise_v2.py``'s output (already execution-checked upstream, CJK dropped,
13-gram screened against HE+/MBPP+/LCB/CRUXEval). Half the rows are plain ``Task:/Solution:`` documents
and half are rendered in the PQode1 chat layout (effort low), chosen by row hash like J36. Rows whose
text spells a special token are dropped. Tier per set (TIERS). Run ``decontam_anneal.py exercise J44`` afterwards.

    python scripts/corpus_queue/convert_exercise_anneal.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.corpus_queue.extract_to_jsonl import OUT, hash64  # noqa: E402
from train.anneal_render import contains_special_spelling, render_chat  # noqa: E402

SRC = Path("D:/PQode/M2Data/sft_exercise_v2")
JOB, NAME = "J44", "code_exercise"
# Tier per set (2026-10-04): 4 = upstream tests passed (OCI score 1.0 + judge >= 4; opc_edu has testcases);
# 3 = weaker evidence (sc2: simple self-generated; pkg/mceval: never executed). The anneal keeps q >= 4.
TIERS = {"oci": 4, "opc_edu": 4, "sc2": 3, "opc_pkg": 3, "opc_mceval": 3}
SETS = tuple(TIERS)


def main() -> int:
    out_dir = OUT / JOB
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / NAME
    hashes, tiers, per_set, drops, chars = bytearray(), bytearray(), Counter(), Counter(), 0
    with base.with_suffix(".jsonl.zst").open("wb") as fh, zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
        for name in SETS:
            for line in (SRC / f"{name}.jsonl").open(encoding="utf-8"):
                r = json.loads(line)
                user, asst = r["messages"][0]["content"], r["messages"][1]["content"]
                if contains_special_spelling(user + asst):
                    drops[f"{name}:special_spelling"] += 1
                    continue
                if hash64(user) % 2 == 0:
                    text = f"Task:\n{user}\n\nSolution:\n{asst}\n"
                else:
                    text = render_chat([{"role": "user", "content": user},
                                        {"role": "assistant", "content": asst}], effort="low")
                row = {"text": text, "src": JOB, "domain": "code", "lang": "code", "q": TIERS[name], "set": name,
                       "id": r["id"], "licence": r["licence"]}
                w.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                hashes += hash64(text).to_bytes(8, "big")
                tiers.append(TIERS[name])
                per_set[name] += 1
                chars += len(text)
    base.with_suffix(".h64").write_bytes(bytes(hashes))
    base.with_suffix(".q8").write_bytes(bytes(tiers))
    report = {"job": JOB, "docs": sum(per_set.values()), "chars": chars, "per_set": dict(per_set),
              "drops": dict(drops)}
    (out_dir / f"_report_{NAME}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report), flush=True)
    print("EXERCISE ANNEAL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
