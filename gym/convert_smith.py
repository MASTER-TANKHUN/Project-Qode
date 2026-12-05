#!/usr/bin/env python3
r"""SWE-smith-style bugs (scripts/corpus_queue/smith_v1_bugs.py) -> PQ-Gym F13 tasks, three shapes.

    python -m gym.convert_smith

Each kept bug is already proven in the sandbox: the clean repo passes every baseline test and the bug
makes FAIL_TO_PASS fail (PASS_TO_PASS still pass), so the reference (the original code) is correct by
construction; nothing is executed here.

Shapes (one bug gives all three):
* swe_func_repair  (difficulty 0.4): the buggy function(s) + the failing test lines -> the fixed function(s).
* swe_file_repair  (0.6): the whole buggy file (<= MAX_FILE_LINES) + failing tests -> the fixed function(s);
  the model must find the bug itself.
* swe_repo_agent   (0.85): an issue written from the failing tests; the model works in the repo with tools
  (agent harness) and the repo's tests judge it.
Two-bug combos add 0.1.

The answer is the corrected function(s), whole, in one ```python block. Verifier `repo_func_patch`
(gym/repo_verifier.py, Docker only): clean tree + bug_patch, then every `def` in the answer replaces the
function of that name (inside the same class) in `file`, then FAIL_TO_PASS + PASS_TO_PASS must pass.

Split by REPO (3 private_eval + 2 val repos by sha1 rank, see main), so private_eval/val repos are never seen in training at all.
Source text comes from the read-only tarballs in raw/swe_smith_v1, never from the live work tree.
Output gym_v1/F13_smith_v1.jsonl + F13_smith_v1.report.json.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import sys
import tarfile
import textwrap
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.repo_verifier import code_blocks, replace_funcs, scope_defs  # noqa: E402
from gym.schema import GYM_OUT, make_task, write_tasks  # noqa: E402

D = Path("D:/PQode/M2Data")
RAW = D / "raw/swe_smith_v1"
TASKS = D / "work/swe_smith_v1/tasks"
MAX_FUNC_LINES = 150
MAX_FILE_LINES = 400
MAX_FAIL_SHOWN = 8

FUNC_PROMPTS = [
    "Some tests in `{repo}` fail. The bug is in the code below, from `{file}`.\n\n{code}\n\nFailing tests:\n{fails}\n\n"
    "Find the bug and give the corrected function(s), complete, in one ```python block.",
    "After a change to `{file}` in {repo}, these tests fail:\n{fails}\n\nThe change was in this code:\n\n{code}\n\n"
    "Fix it. Reply with the whole fixed function(s) in a single ```python block.",
]
FILE_PROMPTS = [
    "This is `{file}` from {repo}. With it, these tests fail:\n{fails}\n\n{f}python\n{text}{f}\n\n"
    "Find the bug. Give only the corrected function(s), whole, in one ```python block.",
    "The test suite of {repo} reports:\n{fails}\n\nThe bug is somewhere in `{file}`:\n\n{f}python\n{text}{f}\n\n"
    "Return the function(s) that need to change, fixed and complete, in a single ```python block.",
]
ISSUE = [
    "Tests are failing in {repo} after a recent change.\n\n{fails}\n\nPlease find the cause and fix it without breaking other tests.",
    "Bug report: running the test suite of {repo} gives these failures:\n\n{fails}\n\nThey passed before. Fix the library code (not the tests).",
]


def member_text(m: dict, rel: str) -> str:
    with tarfile.open(RAW / "tarballs" / m["file"]) as tf:
        top = tf.getmembers()[0].name.split("/")[0]
        text = tf.extractfile(f"{top}/{rel}").read().decode("utf-8")
    # the bug worker read with read_text (universal newlines), so its edit offsets are on \n text
    return text.replace("\r\n", "\n").replace("\r", "\n")


def apply(text: str, edits: list) -> str:
    for a, b, new in sorted(edits, key=lambda e: e[0], reverse=True):
        text = text[:a] + new + text[b:]
    return text


def funcs_at(tree: ast.AST, lines: set[int]) -> list[tuple[str | None, ast.AST]]:
    """(class, def) at module or class level covering each changed line; a nested def gives its outer
    function, since only module/class-level defs can be swapped back by name."""
    found = {}

    def walk(node, cls):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                walk(ch, ch.name)
            elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if any(ch.lineno <= ln <= ch.end_lineno for ln in lines):
                    found[(cls, ch.name, ch.lineno)] = (cls, ch)
            elif not isinstance(ch, ast.Lambda):
                walk(ch, cls)
    walk(tree, None)
    return list(found.values())


def def_index(tree: ast.AST, cls: str | None, f: ast.AST) -> int:
    """Which of the same-named defs in its scope `f` is (@overload stubs come before the real one)."""
    # the verifier takes the FIRST class of that name, so the index must be counted there too
    body = tree.body if cls is None else next(c.body for c in ast.walk(tree)
                                              if isinstance(c, ast.ClassDef) and c.name == cls)
    same = [n for n in scope_defs(body) if n.name == f.name]
    return same.index(f) if f in same else -99


def source_of(text: str, node: ast.AST) -> str:
    lines = text.splitlines(keepends=True)
    first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return "".join(lines[first - 1:node.end_lineno])


def changed_lines(old: str, new: str) -> set[int]:
    import difflib
    out = set()
    sm = difflib.SequenceMatcher(a=old.splitlines(), b=new.splitlines(), autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "delete":                  # nothing left on the new side: the lines around the hole
            out.update((max(j1, 1), j1 + 1))
        elif tag != "equal":
            out.update(range(j1 + 1, j2 + 1))
    return out


def norm(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in s.splitlines())


def fails_text(t: dict) -> str:
    shown = [ln.replace("FAILED ", "", 1).replace("ERROR ", "", 1) for ln in t["fail_log"][:MAX_FAIL_SHOWN]]
    more = t["n_fail"] - len(shown)
    return "\n".join(f"- {s}" for s in shown) + (f"\n- ... and {more} more" if more > 0 else "")


def main() -> int:
    manifest = {m["repo"]: m for m in json.loads((RAW / "manifest.json").read_text(encoding="utf-8")).values()}
    # split_of's 5% per group gives ~0 repos out of ~35: fix it by rank of sha1(repo) over all 43 manifest
    # repos (stable as more repos finish): first 3 private_eval, next 2 val
    ranked = sorted(manifest, key=lambda r: hashlib.sha1(r.encode()).hexdigest())
    split_by_repo = {r: "private_eval" if i < 3 else "val" if i < 5 else "train" for i, r in enumerate(ranked)}
    # bugs that failed a one-at-a-time recheck (repo_verifier.py --validate-repo)
    drop_file = D / "work/swe_smith_v1/verify/drop.json"
    dropped = {b for ids in json.loads(drop_file.read_text(encoding="utf-8")).values() for b in ids} \
        if drop_file.exists() else set()
    rng = random.Random(20261009)
    stats: Counter = Counter()
    cache: dict = {}
    out = []
    for path in sorted(TASKS.glob("*.jsonl")):
        if path.name.endswith(".tried.jsonl"):
            continue
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        # a test in FAIL_TO_PASS of >= 90% of a repo's bugs fails from the worker's run state, not the bug
        # (model_bakery's file-field tests fail for 106/106): drop it, and bugs left with no F2P
        freq = Counter(x for t in rows for x in t["FAIL_TO_PASS"])
        env_fail = {x for x, c in freq.items() if len(rows) >= 10 and c >= 0.9 * len(rows)}
        stats["env_fail_tests"] += len(env_fail)
        for t in rows:
            if env_fail:
                t["FAIL_TO_PASS"] = [x for x in t["FAIL_TO_PASS"] if x not in env_fail]
                t["PASS_TO_PASS"] = [x for x in t["PASS_TO_PASS"] if x not in env_fail]
                t["fail_log"] = [x for x in t["fail_log"] if x.split()[1] not in env_fail]
                t["n_fail"] = len(t["FAIL_TO_PASS"])
                if not t["FAIL_TO_PASS"]:
                    stats["env_fail_only"] += 1
                    continue
            if t["id"] in dropped:
                stats["dropped_by_recheck"] += 1
                continue
            if re.search(r"(^|/)[^/]*tests?[^/]*/|(^|/)test_|_test\.py$", t["file"]):
                stats["bug_in_test_file"] += 1     # e.g. yapftests/: the worker's skip list missed it
                continue
            m = manifest[t["repo"]]
            ck = (t["repo"], t["file"])
            if ck not in cache:
                cache[ck] = member_text(m, t["file"])
            clean = cache[ck]
            buggy = apply(clean, t["_edits"])
            if buggy == clean:
                stats["noop"] += 1
                continue
            btree, ctree = ast.parse(buggy), ast.parse(clean)
            bf = funcs_at(btree, changed_lines(clean, buggy))
            if not bf:
                stats["no_func"] += 1
                continue
            cf = {(c, f.name): f for c, f in funcs_at(ctree, {f.lineno for _, f in bf} |
                                                     changed_lines(buggy, clean))}
            ref_parts, bug_parts = [], []
            for cls, f in bf:
                g = cf.get((cls, f.name))
                if g is None:
                    break
                # dedented: a combo can mix a module function and a method; every def comes out top level
                bug_parts.append(textwrap.dedent(source_of(buggy, f)))
                ref_parts.append(textwrap.dedent(source_of(clean, g)))
            else:
                g = None
            if len(ref_parts) != len(bf):
                stats["no_ref"] += 1
                continue
            if sum(p.count("\n") for p in bug_parts) > MAX_FUNC_LINES:
                stats["func_too_long"] += 1
                continue
            idx = [def_index(btree, c, f) for c, f in bf]
            if -99 in idx:                       # two classes of one name: the verifier cannot tell them apart
                stats["ambiguous_class"] += 1
                continue
            combo = 0.1 if len(t["kinds"]) > 1 else 0.0
            classes = [c for c, _ in bf]
            fails = fails_text(t)
            fe = "````" if "```" in clean else "```"     # the code itself holds ``` (markdown tools)
            code = "\n".join(f"{fe}python\n{'# in class ' + c + chr(10) if c else ''}{p}{fe}" for c, p in zip(classes, bug_parts))
            ref = f"{fe}python\n" + "\n".join(ref_parts) + fe
            # offline proof of the verifier's swap: the reference gives back the clean file, the buggy
            # functions given back give the buggy file (trailing spaces aside)
            back = replace_funcs(buggy, code_blocks(ref)[-1], classes, idx)
            same = replace_funcs(buggy, "".join(code_blocks(code)), classes, idx)
            if back is None or norm(back) != norm(clean) or same is None or norm(same) != norm(buggy):
                stats["swap_check_failed"] += 1
                continue
            verifier = {"name": "repo_func_patch", "repo": t["repo"], "commit": t["commit"], "file": t["file"],
                        "classes": classes, "def_index": idx,
                        "bug_edits": t["_edits"], "bug_patch": t["bug_patch"],
                        "FAIL_TO_PASS": t["FAIL_TO_PASS"], "PASS_TO_PASS": t["PASS_TO_PASS"]}
            prov = {"source": "swe_smith_v1", "repo": t["repo"], "commit": t["commit"], "licence": t["licence"],
                    "bug_id": t["id"], "kinds": t["kinds"]}
            common = dict(family="F13", reference=ref, verifier=verifier, reward_spec="binary_all_tests",
                          group=f"smith:{t['repo']}", split=split_by_repo[t["repo"]], provenance=prov, code_lang="python", prompt_mode="chat",
                          tags=["swe", "repo", *t["kinds"]])
            out.append(make_task(task_id=f"F13.smith.func.{t['id']}", bench_shape="swe_func_repair",
                                 prompt=rng.choice(FUNC_PROMPTS).format(repo=t["repo"], file=t["file"], code=code, fails=fails),
                                 difficulty=0.4 + combo, **common))
            stats["func"] += 1
            if buggy.count("\n") <= MAX_FILE_LINES:
                out.append(make_task(task_id=f"F13.smith.file.{t['id']}", bench_shape="swe_file_repair",
                                     prompt=rng.choice(FILE_PROMPTS).format(repo=t["repo"], file=t["file"], text=buggy, fails=fails, f=fe),
                                     difficulty=0.6 + combo, **common))
                stats["file"] += 1
            out.append(make_task(task_id=f"F13.smith.agent.{t['id']}", bench_shape="swe_repo_agent",
                                 prompt=rng.choice(ISSUE).format(repo=t["repo"], fails=fails),
                                 difficulty=0.85 + combo, **{**common, "tags": common["tags"] + ["agent"]}))
            stats["agent"] += 1
    counts = write_tasks("F13_smith_v1", out)
    report = {"tasks": len(out), "stats": dict(stats), "counts": counts,
              "repos_by_split": {s: sorted({t["provenance"]["repo"] for t in out if t["split"] == s})
                                 for s in ("train", "val", "private_eval")}}
    (GYM_OUT / "F13_smith_v1.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
