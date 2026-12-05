#!/usr/bin/env python3
r"""PQ-Gym F6 math tasks (GSM8K / MATH-500 shape) from math we already verified (user, 2026-10-03).

* ``MATH_GEN_V1/problems.jsonl``: 100k generated word problems (TH 42%), answers computed twice.
* ``MATH_OPEN_V1/verified_answers.jsonl``: OMI-2 GSM/MATH-augmented and TinyGSM, re-verified, GSM8K
  13-gram hits already dropped.

Every task here is split "train": the same problems are also anneal text (J34, J36), so none of them
may serve as a private eval. A private F6 eval needs a fresh generator seed (TODO_MASTER B).

    python -m gym.gen_f6_math
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.schema import GYM_OUT, make_task, write_tasks  # noqa: E402
from gym.verifiers import to_number, verify  # noqa: E402

D = Path("D:/PQode/M2Data/work")
ASK = {"gsm8k": {"en": "Solve the problem. Show your steps, then give the final answer as \"Answer: <number>\".",
                 "th": "แก้โจทย์นี้ แสดงวิธีทำ แล้วตอบท้ายสุดว่า \"คำตอบ: <ตัวเลข>\""},
       "math500": {"en": "Solve the problem. Put the final answer in \\boxed{}.",
                   "th": "แก้โจทย์นี้ แล้วใส่คำตอบสุดท้ายใน \\boxed{}"}}


def gen_tasks():
    for line in (D / "MATH_GEN_V1/problems.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        lang = r["lang"]
        steps = r["steps"]
        ref = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)) + f"\n\n{'คำตอบ' if lang == 'th' else 'Answer'}: {r['answer_value']}"
        yield make_task(
            task_id=f"f6-gen-{r['id']}", family="F6", bench_shape="gsm8k", lang=lang,
            prompt=[{"role": "user", "content": f"{r['question']}\n\n{ASK['gsm8k'][lang]}"}], prompt_mode="chat",
            reference=ref, verifier={"name": "math_answer", "args": {"answer": r["answer_value"],
                                                                    "money": "baht" in r["answer"] or "บาท" in r["answer"]}},
            reward_spec="math", group=f"mathgen/{r['family']}", split="train", difficulty=r.get("difficulty"),
            tags=[f"family:{r['family']}"], generator=r.get("generator"),
            provenance={"source": "MATH_GEN_V1", "id": r["id"]})


def open_tasks():
    for i, line in enumerate((D / "MATH_OPEN_V1/verified_answers.jsonl").open(encoding="utf-8")):
        r = json.loads(line)
        shape = "math500" if r["set"] == "omi_math" else "gsm8k"
        ans = str(r["answer"]).strip()
        if shape == "gsm8k" and to_number(ans) is None:
            continue
        yield make_task(
            task_id=f"f6-open-{r['set']}-{i}", family="F6", bench_shape=shape,
            prompt=[{"role": "user", "content": f"{r['problem'].strip()}\n\n{ASK[shape]['en']}"}], prompt_mode="chat",
            reference=f"\\boxed{{{ans}}}" if shape == "math500" else f"Answer: {ans}",
            verifier={"name": "math_answer", "args": {"answer": ans}}, reward_spec="math",
            group=f"mathopen/{r['set']}", split="train", tags=[f"set:{r['set']}"],
            provenance={"source": "MATH_OPEN_V1", "set": r["set"], "license": {"omi_gsm": "CC-BY-4.0",
                        "omi_math": "CC-BY-4.0", "tinygsm": "MIT"}.get(r["set"])})


def main() -> int:
    report = {}
    for name, gen in (("F6_math_generated", gen_tasks), ("F6_math_open", open_tasks)):
        tasks = list(gen())
        bad = [t["task_id"] for t in tasks if not verify(t, t["reference"])["pass"]]
        keep = [t for t in tasks if t["task_id"] not in set(bad)]
        report[name] = {"counts": write_tasks(name, keep), "selfcheck_failed": len(bad), "examples": bad[:10]}
        print(name, json.dumps(report[name]), flush=True)
    (GYM_OUT / "report_f6.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("GYM F6 DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
