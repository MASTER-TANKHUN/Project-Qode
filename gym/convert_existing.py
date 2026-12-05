#!/usr/bin/env python3
r"""PQ-Gym step 1 (user, 2026-10-03): existing verified data -> Task records.

* F1 function / F2 stdin  <- PQR-H main problems (easy/medium/hard, fixed copies preferred), chat mode.
* F1 function             <- function_tests_v1 (FUNCTION_EOS + oracle tests), completion mode (HumanEval shape).
                             Tagged trust:doctest / trust:reference; only doctest items are fit for RL.
* F3 repair               <- mutation_pqrh_v1 (tests) and mutation_handcode_v1/v2 (7 languages, expected stdout of
                             the clean program). The model returns the whole corrected program.

Splits keep the split each source already has (held -> private_eval), so nothing that SFT trains on lands
in private_eval and no held item lands in train. Every task is self-checked: the reference must pass its
own verifier, otherwise the task is dropped and counted.

    python -m gym.convert_existing [--no-selfcheck]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.schema import GYM_OUT, make_task, write_tasks  # noqa: E402
from gym.verifiers import run_program, verify  # noqa: E402

D = Path("D:/PQode/M2Data")
FENCE = {"python": "python", "c": "c", "cpp": "cpp", "java": "java", "javascript": "javascript",
         "csharp": "csharp", "rust": "rust"}
WORKERS = 8


def held_key(key: str) -> bool:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 10 == 0


def jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def pqr_h_tasks():
    for tier in ("easy", "medium", "hard", "very_hard"):   # very_hard added 2026-10-04 (80 done, real runner)
        for raw in sorted((D / "raw/pqr_h_v1" / tier).glob("[0-9][0-9][0-9].json")):
            fixed = D / "work/pqr_h_fixed" / tier / raw.name
            d = json.loads((fixed if fixed.is_file() else raw).read_text(encoding="utf-8"))
            stdin = d["style"] == "stdin"
            yield make_task(
                task_id=f"pqrh-{tier}-{raw.stem}", family="F2" if stdin else "F1",
                bench_shape="lcb_gen" if stdin else "humaneval_plus", lang=d.get("prompt_lang") or "en",
                code_lang="python", prompt=[{"role": "user", "content": d["prompt"].strip()}], prompt_mode="chat",
                reference=d["solution"], verifier={"name": "stdio_tests" if stdin else "py_tests", "args": {}},
                tests={"hidden": d["tests"]}, reward_spec="code", group=f"pqrh/{tier}_{raw.stem}",
                split="private_eval" if held_key(f"{tier}_{raw.stem}") else "train",
                tags=[f"tier:{tier}", d["style"]], difficulty={"easy": 0.2, "medium": 0.5, "hard": 0.8, "very_hard": 0.95}[tier],
                provenance={"source": f"pqr_h_v1/{tier}/{raw.name}", "fixed_copy": fixed.is_file()})


def function_test_tasks():
    for it in jsonl(D / "function_tests_v1/items.jsonl"):
        yield make_task(
            task_id=f"ftest-{it['id'].split('_')[-1]}", family="F1", bench_shape="humaneval_plus",
            code_lang="python", prompt=it["prompt"], prompt_mode="completion",
            reference=it["solution"][len(it["prompt"]):],
            verifier={"name": "py_tests", "args": {"prefix": it["prompt"]}}, tests={"hidden": it["tests"]},
            reward_spec="code", group=f"ftest/{it['doc']}/{it['entry_point']}",
            split="private_eval" if it["split"] == "held" else "train",
            tags=[f"trust:{it['trust']}"], provenance={"source": "function_tests_v1", "license": it.get("license")})


REPAIR_PROMPT = ("The program below has bugs, or may already be correct. {goal} Return the whole corrected "
                 "program in one code block, changing as little as possible.\n\n```{fence}\n{code}\n```")


def buggy_code(prompt: str) -> str:
    body = prompt.split("```", 2)[1].split("\n", 1)[1]
    return "\n".join(line[6:] for line in body.rstrip("\n").split("\n")) + "\n"


def repair_tasks_pqrh():
    for it in jsonl(D / "mutation_pqrh_v1/items.jsonl"):
        stdin = it["style"] == "stdin"
        task_text = it["prompt"].split("\n\nCandidate solution", 1)[0]
        code = buggy_code(it["prompt"])
        goal = f"It should solve this task:\n\n{task_text}\n\nIt must pass the task's tests."
        yield make_task(
            task_id=it["id"].replace("_", "-"), family="F3", bench_shape="lcb_repair", lang=it.get("prompt_lang") or "en",
            code_lang="python", prompt=[{"role": "user", "content": REPAIR_PROMPT.format(goal=goal, fence="python", code=code.rstrip())}],
            prompt_mode="chat", reference=f"```python\n{it['solution']}```",
            verifier={"name": "stdio_tests" if stdin else "py_tests", "args": {}}, tests={"hidden": it["tests"]},
            reward_spec="code", group=f"pqrh/{it['tier']}_{it['source'].rsplit('/', 1)[1][:3]}",
            split="private_eval" if it["split"] == "held" else "train",
            tags=[f"n_bugs:{it['n_bugs']}", *sorted({f"op:{b['op']}" for b in it["bugs"]})],
            provenance={"source": it["source"], "item": it["id"]})


def golden_outputs(items: list[dict]) -> dict[str, str | None]:
    """stdout of each clean hand-code program, run once per file."""
    srcs = {}
    for it in items:
        srcs.setdefault(it["source"], (it["lang"], it["solution"]))

    def run(key):
        lang, src = srcs[key]
        r = run_program(lang, src, key.split("/", 1)[1])
        ok = not r["timeout"] and r["phase"] == "run" and r["exit"] == 0
        return key, (r["stdout"] if ok else None)

    with ThreadPoolExecutor(WORKERS) as ex:
        return dict(ex.map(run, sorted(srcs)))


def repair_tasks_handcode():
    items = []
    for f in sorted(D.glob("mutation_handcode_v[0-9]/*/items.jsonl")):
        if f.parent.name != "pilot_python":
            items += [dict(it, _ver=f.parent.parent.name) for it in jsonl(f)]
    gold = golden_outputs(items)
    for it in items:
        out = gold.get(it["source"])
        if out is None:
            continue
        lang, name = it["lang"], it["source"].split("/", 1)[1]
        code = buggy_code(it["prompt"])
        goal = f"When it is correct, `{name}` builds and prints exactly:\n\n```\n{out.rstrip()}\n```\n"
        yield make_task(
            task_id=f"{it['_ver']}-{it['id']}".replace("_", "-"), family="F3", bench_shape="lcb_repair",
            code_lang=lang, prompt=[{"role": "user", "content": REPAIR_PROMPT.format(goal=goal, fence=FENCE[lang], code=code.rstrip())}],
            prompt_mode="chat", reference=f"```{FENCE[lang]}\n{it['solution']}```",
            verifier={"name": "multi_lang", "args": {"code_lang": lang, "name": name, "expected_stdout": out}},
            reward_spec="code", group=f"handcode/{lang}/{Path(name).stem}",
            split="private_eval" if it["split"] == "held" else "train",
            tags=[f"n_bugs:{it['n_bugs']}", *sorted({f"op:{b['op']}" for b in it["bugs"]})],
            provenance={"source": f"{it['_ver']}/{it['source']}", "item": it["id"]})


def selfcheck(tasks: list[dict]) -> tuple[list[dict], list[str]]:
    def one(t):
        # multi_lang expected output IS the reference's own run (golden_outputs), so re-running proves nothing
        if t["verifier"]["name"] == "multi_lang":
            return t, True
        return t, verify(t, t["reference"])["pass"]

    with ThreadPoolExecutor(WORKERS) as ex:
        res = list(ex.map(one, tasks))
    return [t for t, ok in res if ok], [t["task_id"] for t, ok in res if not ok]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-selfcheck", action="store_true")
    args = ap.parse_args()
    report = {}
    for name, gen in (("F1F2_pqr_h", pqr_h_tasks), ("F1_function_tests", function_test_tasks),
                      ("F3_repair_pqrh", repair_tasks_pqrh), ("F3_repair_handcode", repair_tasks_handcode)):
        tasks = list(gen())
        failed = []
        if not args.no_selfcheck:
            tasks, failed = selfcheck(tasks)
        report[name] = {"counts": write_tasks(name, tasks), "selfcheck_failed": len(failed), "failed_ids": failed[:20]}
        print(name, json.dumps(report[name]), flush=True)
    (GYM_OUT / "report_convert_existing.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("GYM CONVERT DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
