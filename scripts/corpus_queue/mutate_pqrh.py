#!/usr/bin/env python3
r"""Bug-injection repair items from the PQR-H main solutions (easy + medium), judged by their REAL tests.

Same design as mutate_handcode.py (whose mutator, templates and repair loop are reused), but the judge
runs the item's tests instead of comparing stdout: function items exec each assert, stdin items compare
the output of every test input. Duplicate tests are removed first (156 stdin files repeat 1-4 tests).
Hard items are skipped until their minified code is reformatted. Only main items are used, not the
`.repair.json` twins. The task prompt is shown, so the model has the spec, not just the code.
run_function / run_stdin are also the sandboxed runner behind the gym verifiers and the KodCode/doctest converters.

    python mutate_pqrh.py [--seed 0]

Restored 2026-10-04 from transcripts after a KodCode task deleted scripts/corpus_queue.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import secrets
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mutate_handcode import (BUG_COUNTS, ROUTINE, apply, build_trace, bump, change_text,  # noqa: E402
                             gen_python, numbered, pick_mutants, repair)

RAW = Path("D:/PQode/M2Data/raw/pqr_h_v1")
OUT = Path("D:/PQode/M2Data/mutation_pqrh_v1")
TIERS = ("easy", "medium")
RUNNER = "pqr_runner/1"
TIMEOUT = 20
PER_ITEM = 4
MAX_SCREEN = 30
WORKERS = 8
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1")


def env_for(work: str) -> dict:
    # Tasks wrote ~/.netrc, ~/.pythonstartup and a user-site usercustomize.py; point every home dir at the temp dir.
    return dict(ENV, HOME=work, USERPROFILE=work, APPDATA=work, LOCALAPPDATA=work, TEMP=work, TMP=work,
                PYTHONUSERBASE=work)

# KodCode Filter_5306_I runs os.system("shutdown /r /t 0") inside its own test; it restarted the PC three
# times on 2026-10-04. Code that names a power command is never run, and every run starts behind GUARD.
DANGER = re.compile(r"""["'][^"'\n]*\b(shutdown|reboot|poweroff|logoff|halt|restart-computer|stop-computer)\b"""
                    r"|ExitWindows|InitiateSystemShutdown|NtShutdownSystem|SetSuspendState|LockWorkStation"
                    r"|\bwinreg\b|\bctypes\b", re.I)

GUARD = r'''
import os as _os, subprocess as _sp
def _blocked(*a, **k):
    raise PermissionError("blocked by sandbox")
for _n in ("system", "popen", "startfile", "kill", "killpg", "execv", "execve", "execl", "execle", "execlp",
           "execlpe", "execvp", "execvpe", "spawnl", "spawnle", "spawnv", "spawnve", "spawnlp", "spawnvp"):
    if hasattr(_os, _n):
        setattr(_os, _n, _blocked)
_sp.Popen.__init__ = _blocked
try:
    import _winapi
    _winapi.CreateProcess = _winapi.TerminateProcess = _blocked
except ImportError:
    pass
try:  # Linux (Docker sandbox): one runaway task must not OOM-kill the whole container (exit 137, 2026-10-04)
    import resource as _rs
    _rs.setrlimit(_rs.RLIMIT_AS, (3 << 30, 3 << 30))
except (ImportError, ValueError, OSError):
    pass
'''

STDIN_RUN = GUARD + r'''
import runpy, sys
_p = sys.argv[1]
sys.argv = [_p]
runpy.run_path(_p, run_name="__main__")
'''

HARNESS = GUARD + r'''
import json, os, sys, traceback
with open(sys.argv[1], encoding="utf-8") as _fh:
    d = json.load(_fh)
_nonce = d.pop("nonce", "")
os.remove(sys.argv[1])
sys.argv = ["candidate"]
import webbrowser as _wb
_wb.open = _wb.open_new = _wb.open_new_tab = lambda *a, **k: False
os.environ["MPLBACKEND"] = "Agg"
_out = sys.stdout
def print_verdict(obj):
    _out.write(_nonce + json.dumps(obj) + "\n"); _out.flush()
def where(e):
    return [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "candidate"]
ns = {"__name__": "candidate"}
try:
    exec(compile(d["code"], "candidate", "exec"), ns)
except SyntaxError as e:
    print_verdict({"verdict": "SYNTAX_ERROR", "error": "SyntaxError: " + str(e.msg), "lines": [e.lineno] if e.lineno else []}); sys.exit()
except BaseException as e:
    print_verdict({"verdict": "RUNTIME_ERROR", "error": (type(e).__name__ + ": " + str(e))[:200], "lines": where(e)}); sys.exit()
passed, fail = 0, None
for i, t in enumerate(d["tests"]):
    try:
        exec(t, dict(ns)); passed += 1
    except AssertionError:
        fail = fail or {"verdict": "WRONG_ANSWER", "first_fail": i, "test": t[:200]}
        break
    except BaseException as e:
        fail = fail or {"verdict": "RUNTIME_ERROR", "first_fail": i, "test": t[:200],
                        "error": (type(e).__name__ + ": " + str(e))[:200], "lines": where(e)}
        break
print_verdict(dict(fail or {"verdict": "ACCEPTED"}, passed=passed, total=len(d["tests"])))
'''

FRAME = re.compile(r'File "[^"]*cand\.py", line (\d+)')


def norm_out(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.replace("\r\n", "\n").rstrip().split("\n"))


def finish(r: dict) -> dict:
    j = {"verdict": r["verdict"]}
    for k in ("passed", "total", "first_fail", "test", "error"):
        if r.get(k) is not None:
            j[k] = r[k]
    if r.get("lines"):
        j["line"] = r["lines"][0]
        j["trace_lines"] = r["lines"]
    j["runner"] = RUNNER
    return j


def blocked(code: str, tests) -> dict | None:
    m = DANGER.search(code + "\n" + json.dumps(tests))
    return {"verdict": "BLOCKED", "error": f"unsafe: {m.group(0)[:60]}", "runner": RUNNER} if m else None


def run_function(code: str, tests: list[str]) -> dict:
    if (b := blocked(code, tests)):
        return b
    with tempfile.TemporaryDirectory(prefix="pqrh_", ignore_cleanup_errors=True) as work:
        p = Path(work) / "case.json"
        nonce = secrets.token_hex(8)
        p.write_text(json.dumps({"code": code, "tests": tests, "nonce": nonce}), encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-c", HARNESS, str(p)], env=env_for(work), capture_output=True,
                               timeout=TIMEOUT, stdin=subprocess.DEVNULL, cwd=work)
        except subprocess.TimeoutExpired:
            return {"verdict": "TIMEOUT", "limit_s": TIMEOUT, "runner": RUNNER}
        out = [l for l in r.stdout.decode("utf-8", "replace").splitlines() if l.startswith(nonce)]
        if not out:
            return {"verdict": "RUNTIME_ERROR", "error": f"no verdict (exit {r.returncode})", "runner": RUNNER}
        return finish(json.loads(out[-1][len(nonce):]))


def run_stdin(code: str, tests: list[dict]) -> dict:
    if (b := blocked(code, [])):
        return b
    with tempfile.TemporaryDirectory(prefix="pqrh_", ignore_cleanup_errors=True) as work:
        p = Path(work) / "cand.py"
        p.write_text(code, encoding="utf-8")
        passed, fail = 0, None
        for i, t in enumerate(tests):
            try:
                r = subprocess.run([sys.executable, "-c", STDIN_RUN, str(p)], input=t["input"].encode("utf-8"),
                                   env=env_for(work), capture_output=True, timeout=TIMEOUT, cwd=work)
            except subprocess.TimeoutExpired:
                return {"verdict": "TIMEOUT", "limit_s": TIMEOUT, "runner": RUNNER}
            got = r.stdout.decode("utf-8", "replace")
            if r.returncode != 0:
                err = [l for l in r.stderr.decode("utf-8", "replace").strip().splitlines() if l.strip()]
                last = err[-1].strip() if err else f"exit {r.returncode}"
                kind = "SYNTAX_ERROR" if re.match(r"(SyntaxError|IndentationError)", last) else "RUNTIME_ERROR"
                lines = [int(x) for x in FRAME.findall(r.stderr.decode("utf-8", "replace"))]
                fail = fail or {"verdict": kind, "first_fail": i, "error": last[:200], "lines": lines}
                break
            if norm_out(got) != norm_out(t.get("output", "")):
                fail = fail or {"verdict": "WRONG_ANSWER", "first_fail": i}
                break
            passed += 1
        return finish(dict(fail or {"verdict": "ACCEPTED"}, passed=passed, total=len(tests)))


def unique_tests(tests):
    seen, out = set(), []
    for t in tests:
        key = json.dumps(t, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def process(path: Path, seed: int, stats: dict) -> list[dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    code = d["solution"]
    if not code.endswith("\n"):
        code += "\n"
    tests = unique_tests(d["tests"])
    judge = (lambda c: run_stdin(c, tests)) if d["style"] == "stdin" else (lambda c: run_function(c, tests))
    if judge(code)["verdict"] != "ACCEPTED":
        stats["skipped"].append(path.name)
        return []
    rng = random.Random(f"{seed}:{path}")
    lines = code.splitlines(keepends=True)
    try:
        muts = gen_python(code, rng, module_name="main program" if d["style"] == "stdin" else None)
    except SyntaxError:
        stats["skipped"].append(path.name)
        return []
    rng.shuffle(muts)
    by_op = {}
    for m in muts:
        by_op.setdefault(m["op"], []).append(m)
    screen = []
    while len(screen) < MAX_SCREEN and any(by_op.values()):
        for op in sorted(by_op):
            if by_op[op] and len(screen) < MAX_SCREEN:
                screen.append(by_op[op].pop())
    verdicts = [judge(apply(lines, [m]))["verdict"] for m in screen]
    pool = [m for m, v in zip(screen, verdicts) if v != "ACCEPTED"]
    for m, v in zip(screen, verdicts):
        s = stats["screen"].setdefault(m["op"], [0, 0])
        s[0] += 1
        s[1] += v != "ACCEPTED"
    tier = path.parent.name
    item_id = f"{tier}_{path.stem}"
    held = int(hashlib.sha1(item_id.encode()).hexdigest()[:8], 16) % 10 == 0
    task = d["prompt"].strip()
    purpose_text = re.split(r"(?<=[.!?。])\s", task.splitlines()[0])[0][:140]
    name = d.get("entry_point") or "the program"
    items, used = [], set()
    for idx in range(PER_ITEM):
        k = min(rng.choices([c for c, _ in BUG_COUNTS], [w for _, w in BUG_COUNTS])[0], 3)
        chosen = [] if k == 0 else pick_mutants(pool, k, rng)
        if chosen is None:
            bump(stats["dropped"], "not enough mutants")
            continue
        key = tuple(sorted((m["row"], m["line_new"]) for m in chosen))
        if key in used:
            bump(stats["dropped"], "duplicate")
            continue
        used.add(key)
        steps, why = repair("python", name, lines, chosen, None, check=lambda ms: judge(apply(lines, ms)))
        if steps is None:
            bump(stats["dropped"], why)
            continue
        irng = random.Random(f"{seed}:{path}:{idx}")
        body, trainable, masked = build_trace(name, code, steps, irng, purpose_text=purpose_text)
        fixes = [m for _, m, _ in steps if m]
        answer = ("No change needed: the candidate passes every test." if not fixes else
                  f"Fixed {len(fixes)} fault{'s' if len(fixes) > 1 else ''}:\n" +
                  "\n".join(f"- line {m['row']} in `{m['func']}`: {change_text(m)}" for m in fixes))
        items.append({
            "id": f"mq_{item_id}_{idx}", "source": f"pqr_h_v1/{tier}/{path.name}", "lang": "python",
            "style": d["style"], "prompt_lang": d.get("prompt_lang"), "tier": tier,
            "split": "held" if held else "train", "kind": "controlled_mutation", "routine_version": ROUTINE,
            "execution_grounded": True, "n_bugs": len(chosen),
            "bugs": [{k2: m[k2] for k2 in ("row", "op", "func", "old", "new")} for m in chosen],
            "prompt": f"{task}\n\nCandidate solution (it may contain bugs):\n```python\n{numbered(apply(lines, chosen))}\n```\n"
                      "Fix it with minimal changes, or say that it is already correct.",
            "trace": {"body": body, "loss_policy": {"trainable": trainable, "masked": masked,
                                                    "reason": "runner output is an environment observation"}},
            "final_answer": answer, "solution": code, "tests": tests,
        })
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-item", type=int, default=PER_ITEM,
                    help="items per PQR-H solution; draws are sequential, so a larger value is a superset")
    args = ap.parse_args()
    globals()["PER_ITEM"] = args.per_item
    files = [p for t in TIERS for p in sorted((RAW / t).glob("*.json")) if ".repair" not in p.name]
    stats = {"skipped": [], "screen": {}, "dropped": {}}
    with ThreadPoolExecutor(WORKERS) as ex:
        results = list(ex.map(lambda p: process(p, args.seed, stats), files))
    items = [it for r in results for it in r]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "items.jsonl").open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    stats.update(files=len(files), items=len(items), held_items=sum(it["split"] == "held" for it in items),
                 by_n_bugs={n: sum(it["n_bugs"] == n for it in items) for n in range(4)}, by_op={})
    for it in items:
        for b in it["bugs"]:
            bump(stats["by_op"], b["op"])
    (OUT / "report.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    samples = []
    for n in range(4):
        it = next((x for x in items if x["n_bugs"] == n), None)
        if it:
            samples.append(f"## {it['id']} ({n} bugs)\n\n{it['prompt']}\n\n### trace\n\n{it['trace']['body']}\n\n"
                           f"### answer\n\n{it['final_answer']}\n")
    (OUT / "samples.md").write_text("\n".join(samples), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("files", "items", "held_items", "by_n_bugs", "dropped")}))
    print(f"skipped {len(stats['skipped'])}")
    print("MUTATE_PQRH DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
