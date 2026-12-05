#!/usr/bin/env python3
r"""Verifier `repo_func_patch` for F13 SWE-smith tasks (gym/convert_smith.py). DOCKER ONLY: it runs repo tests.

Mounts as in smith_v1_env.py: /code = pqode (ro), /raw = raw/swe_smith_v1 (ro), /work = work/swe_smith_v1 (rw),
--network none. The live /work/src/<key> tree is NOT used (the bug workers edit it in place): each check
copies a clean tree extracted once from the tarball to /work/verify/clean/<key>.

check(task, answer): clean copy + verifier.bug_edits, then each top-level `def` in the answer's last ```python
block replaces the function of the same name (inside the same class when the bug was in a method) in
verifier.file; then FAIL_TO_PASS + PASS_TO_PASS run with the repo venv; pass = every one PASSED.
Imports go to the copy: PYTHONPATH puts copy/src and copy first, ahead of the editable install.

Self-check (proves the mechanism per task, the gate before RL uses it):
    docker run --rm --network none --memory 8g --cpus 8 -v "<pqode>:/code:ro" \
      -v "D:/PQode/M2Data/raw/swe_smith_v1:/raw:ro" -v "D:/PQode/M2Data/work/swe_smith_v1:/work" \
      -v "D:/PQode/M2Data/gym_v1:/gym:ro" pqode-sandbox python -u /code/gym/repo_verifier.py --per-repo 3
  For sampled tasks: the reference must pass AND the buggy function given back unchanged must fail.
  Writes /work/verify/selfcheck.json.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import shutil
import sys
import tarfile
import textwrap
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/corpus_queue"))
from smith_v1_env import PYTEST, RAW, WORK, key, parse_ra, sh  # noqa: E402

FENCE = re.compile(r"(`{3,})(?:python|py)?[^\n]*\n(.*?)\1", re.S)   # ```` when the code holds ```


def code_blocks(text: str) -> list[str]:
    return [body for _, body in FENCE.findall(text)]
VERIFY = WORK / "verify"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean_tree(repo: str) -> Path:
    k = key(repo)
    dst = VERIFY / "clean" / k
    if dst.exists():
        return dst
    m = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))[repo]
    tmp = VERIFY / "clean" / f"_tmp_{k}_{uuid.uuid4().hex[:6]}"
    with tarfile.open(RAW / "tarballs" / m["file"]) as tf:
        tf.extractall(tmp, filter="data")
    try:
        next(tmp.iterdir()).rename(dst)
    except OSError:                    # another thread won the race
        pass
    shutil.rmtree(tmp, ignore_errors=True)
    return dst


def apply(text: str, edits: list) -> str:
    for a, b, new in sorted(edits, key=lambda e: e[0], reverse=True):
        text = text[:a] + new + text[b:]
    return text


def scope_defs(body: list) -> list:
    """Defs of one scope in source order, also those under if/try/with (not inside other defs/classes)."""
    out = []
    for n in body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(n)
        elif not isinstance(n, ast.ClassDef):
            for field in ("body", "orelse", "finalbody", "handlers"):
                out += scope_defs(getattr(n, field, []) or [])
    return out


def replace_funcs(text: str, code: str, classes: list, def_index: list | None = None) -> str | None:
    """Every top-level def in `code` replaces the same-named def (in one of `classes`, or module level).
    def_index[i]: which same-named def the i-th one is (@overload stubs); else the last, the one in effect."""
    code = textwrap.dedent(code)       # a method may come back indented as it sat in its class
    try:
        tree = ast.parse(code)
    except SyntaxError:                # mixed: each def at its own indent; dedent def by def
        chunks = re.split(r"\n(?=[ \t]*(?:@|def |async def ))", code)
        code = "\n".join(textwrap.dedent(c).rstrip("\n") for c in chunks) + "\n"
    try:
        new_defs = [n for n in ast.parse(code).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    except SyntaxError:
        return None
    if not new_defs:
        return None
    code_lines = code.splitlines(keepends=True)
    for i, nd in enumerate(new_defs):
        tree = ast.parse(text)
        target = None
        # the i-th def belongs to classes[i] when the answer keeps the order (same method name in two classes)
        paired = len(new_defs) == len(classes)
        order = ([classes[i]] if paired else []) + list(classes)
        for cls in dict.fromkeys(order):
            body = tree.body if cls is None else next(
                (c.body for c in ast.walk(tree) if isinstance(c, ast.ClassDef) and c.name == cls), [])
            same = [n for n in scope_defs(body) if n.name == nd.name]
            if same:
                j = def_index[i] if paired and def_index and cls == classes[i] else -1
                target = same[j] if -len(same) <= j < len(same) else same[-1]
                break
        if target is None:
            return None
        first = min([target.lineno] + [d.lineno for d in target.decorator_list])
        indent = re.match(r"[ \t]*", text.splitlines()[first - 1]).group(0)
        nfirst = min([nd.lineno] + [d.lineno for d in nd.decorator_list])
        block = "".join(code_lines[nfirst - 1:nd.end_lineno])
        base = re.match(r"[ \t]*", block).group(0)
        block = "".join(indent + ln[len(base):] if ln.startswith(base) and ln.strip() else
                        (indent + ln.lstrip(" \t") if ln.strip() else ln) for ln in block.splitlines(keepends=True))
        if not block.endswith("\n"):
            block += "\n"
        lines = text.splitlines(keepends=True)
        text = "".join(lines[:first - 1]) + block + "".join(lines[target.end_lineno:])
    try:
        ast.parse(text)
    except SyntaxError:
        return None
    return text


SERIAL = {"aio-libs/aiosmtpd"}              # its tests bind fixed ports: two runs at once break each other
_serial_lock = threading.Lock()


def check(task: dict, answer: str, timeout: int = 900) -> dict:
    if task["verifier"]["repo"] in SERIAL:
        with _serial_lock:
            return _check(task, answer, timeout)
    return _check(task, answer, timeout)


def _check(task: dict, answer: str, timeout: int) -> dict:
    v = task["verifier"]
    k = key(v["repo"])
    blocks = code_blocks(answer)
    if not blocks:
        return {"pass": False, "verdict": "NO_CODE"}
    # dir name = a plain identifier: a repo with a root __init__.py (cint) makes pytest import the dir
    # itself as a package, so no dots or dashes
    run = VERIFY / "runs" / f"r{uuid.uuid4().hex[:12]}"
    shutil.copytree(clean_tree(v["repo"]), run)
    try:
        f = run / v["file"]
        clean = f.read_text(encoding="utf-8")
        new = replace_funcs(apply(clean, v["bug_edits"]), blocks[-1], v["classes"], v.get("def_index"))
        if new is None:
            return {"pass": False, "verdict": "UNPARSEABLE"}
        f.write_text(new, encoding="utf-8", newline="")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HOME=str(WORK / "home"),
                   PYTHONPATH=":".join(str(p) for p in (run / "src", run) if p.is_dir()))
        tests = v["FAIL_TO_PASS"] + v["PASS_TO_PASS"]
        logf = run / "_pytest.log"
        # node ids go on the command line in chunks would be faster for huge P2P; files keep argv small
        files = sorted({t.split("::")[0] for t in tests})
        sh([str(WORK / "venvs" / k / "bin/python")] + PYTEST + files, run, logf, timeout, env)
        text = logf.read_text(encoding="utf-8", errors="replace")
        res = parse_ra(text)
        bad = [t for t in tests if res.get(t) != "PASSED"]
        f2p_ok = sum(res.get(t) == "PASSED" for t in v["FAIL_TO_PASS"])
        out = {"pass": not bad, "verdict": "ACCEPTED" if not bad else "TESTS_FAILED",
               "f2p": f"{f2p_ok}/{len(v['FAIL_TO_PASS'])}", "n_bad": len(bad), "bad": bad[:10]}
        if len(bad) == len(tests):     # nothing passed: a crash, keep the end of the log
            out["log_tail"] = text[-1500:]
        return out
    finally:
        shutil.rmtree(run, ignore_errors=True)


def selfcheck(per_repo: int, workers: int, gym: Path) -> int:
    by_repo = defaultdict(list)
    for line in (gym / "F13_smith_v1.jsonl").open(encoding="utf-8"):
        t = json.loads(line)
        if t["bench_shape"] == "swe_func_repair":
            by_repo[t["verifier"]["repo"]].append(t)
    rng = random.Random(7)
    sample = [t for r in sorted(by_repo) for t in rng.sample(by_repo[r], min(per_repo, len(by_repo[r])))]
    for r in sorted(by_repo):
        clean_tree(r)
    log(f"selfcheck: {len(sample)} tasks over {len(by_repo)} repos, {workers} workers")

    def one(t):
        ref = check(t, t["reference"])
        # the buggy code given back unchanged: the prompt's own blocks, joined
        bug = "`````python\n" + "".join(code_blocks(t["prompt"])) + "`````"
        neg = check(t, bug)
        return {"id": t["task_id"], "repo": t["verifier"]["repo"], "ref": ref["verdict"], "ref_f2p": ref.get("f2p"),
                "ref_bad": ref.get("bad"), "bug": neg["verdict"], "ok": ref["pass"] and not neg["pass"]}

    out, good = [], 0
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one, sample), 1):
            out.append(r)
            good += r["ok"]
            if i % 10 == 0 or i == len(sample):
                log(f"{i}/{len(sample)} ok {good}")
    (VERIFY / "selfcheck.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    log(f"selfcheck ok {good}/{len(sample)}")
    log("SELFCHECK_DONE")
    return 0


def validate_repo(repo: str, gym: Path) -> int:
    """Every bug of one repo, one at a time: the reference must pass and the buggy code must fail.
    For repos whose F2P could come from run noise (aiosmtpd: fixed ports while the bug workers ran in
    parallel). Bug ids that fail go to /work/verify/drop.json, which convert_smith skips."""
    tasks = [t for t in map(json.loads, (gym / "F13_smith_v1.jsonl").open(encoding="utf-8"))
             if t["bench_shape"] == "swe_func_repair" and t["verifier"]["repo"] == repo]
    log(f"validate {repo}: {len(tasks)} bugs")
    drop_file = VERIFY / "drop.json"
    drop = json.loads(drop_file.read_text(encoding="utf-8")) if drop_file.exists() else {}
    bad = []
    for i, t in enumerate(tasks, 1):
        ref = check(t, t["reference"])
        neg = check(t, "`````python\n" + "".join(code_blocks(t["prompt"])) + "`````")
        if not ref["pass"] or neg["pass"]:
            bad.append(t["provenance"]["bug_id"])
        if i % 10 == 0 or i == len(tasks):
            log(f"{i}/{len(tasks)} bad {len(bad)}")
    drop[repo] = bad
    drop_file.write_text(json.dumps(drop, indent=1), encoding="utf-8")
    log(f"validate ok {len(tasks) - len(bad)}/{len(tasks)}")
    log("VALIDATE_DONE")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-repo", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gym", default="/gym")
    ap.add_argument("--validate-repo", help="check every bug of this repo, one at a time")
    a = ap.parse_args()
    for d in ("clean", "runs"):
        (VERIFY / d).mkdir(parents=True, exist_ok=True)
    if a.validate_repo:
        return validate_repo(a.validate_repo, Path(a.gym))
    return selfcheck(a.per_repo, a.workers, Path(a.gym))


if __name__ == "__main__":
    sys.exit(main())
