#!/usr/bin/env python3
r"""SWE-smith-style bug tasks, step 3: plant bugs in real repos, keep the ones the tests catch. DOCKER ONLY.

    docker run --rm --network none --memory 12g --cpus 8 -v "<pqode>:/code:ro" \
      -v "D:/PQode/M2Data/raw/swe_smith_v1:/raw:ro" -v "D:/PQode/M2Data/work/swe_smith_v1:/work" \
      pqode-sandbox python -u /code/scripts/corpus_queue/smith_v1_bugs.py --workers 6 --tries 300

Needs step 2 (smith_v1_env.py install + baseline). Per repo (one worker owns one repo, so edits in
/work/src/<key> never collide): parse every non-test source file, list mutation sites, try up to
--tries of them (at most 2 per function, functions named in the tests first), and for each: edit the
file, run the full suite, restore the file. A bug is KEPT when >= 1 baseline-passing test now fails
and <= 50% of them do (more than that is an import-time break, not a bug to hunt for).
FAIL_TO_PASS = baseline tests that fail with the bug; PASS_TO_PASS = the rest of the baseline.
Then up to --combos pairs of kept bugs in the same file are merged and run again (harder tasks).

Edits are made on the source text at AST positions (only the changed span differs, so the patch is
clean). Kinds (after SWE-smith's procedural modifiers): op_flip, compare_flip, bool_flip, const_off,
invert_if, drop_stmt, swap_stmts, swap_if_else, swap_args.

Output /work/tasks/<key>.jsonl: id, repo, commit, file, func, kinds, bug_patch (clean -> buggy),
fix_patch (buggy -> clean), FAIL_TO_PASS, PASS_TO_PASS, n_fail, fail_log (the failing summary lines),
sec. Crash-safe: the original bytes of a file being edited sit in /work/inflight/<key>.json and are
put back on the next start. Logs with timestamps.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smith_v1_env import WORK, RAW, key, parse_ra, sh, test_env, PYTEST  # noqa: E402

SKIP_DIRS = {"tests", "test", "testing", "docs", "doc", "examples", "example", "benchmarks", "bench",
             "scripts", "tools", "build", "dist", ".github", "venv", "site-packages"}
OPS = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult,
       ast.Div: ast.Mult, ast.Mod: ast.FloorDiv, ast.LShift: ast.RShift, ast.RShift: ast.LShift,
       ast.BitAnd: ast.BitOr, ast.BitOr: ast.BitAnd}
CMP = {ast.Eq: "!=", ast.NotEq: "==", ast.Lt: "<=", ast.LtE: "<", ast.Gt: ">=", ast.GtE: ">",
       ast.Is: "is not", ast.IsNot: "is", ast.In: "not in", ast.NotIn: "in"}
CMP_TXT = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
           ast.Is: "is", ast.IsNot: "is not", ast.In: "in", ast.NotIn: "not in"}
OP_TXT = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//", ast.Div: "/", ast.Mod: "%",
          ast.LShift: "<<", ast.RShift: ">>", ast.BitAnd: "&", ast.BitOr: "|"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Src:
    """One source file: text, line offsets, AST; edits are (start, end, new_text) char spans."""

    def __init__(self, path: Path, rel: str):
        self.path, self.rel = path, rel
        self.text = path.read_text(encoding="utf-8")
        self.tree = ast.parse(self.text)
        self.starts = [0]
        for line in self.text.splitlines(keepends=True):
            self.starts.append(self.starts[-1] + len(line))

    def off(self, line: int, col: int) -> int:
        """ast col_offset is in UTF-8 bytes; convert to a char offset."""
        line_text = self.text[self.starts[line - 1]:self.starts[line]]
        return self.starts[line - 1] + len(line_text.encode("utf-8")[:col].decode("utf-8", "replace"))

    def span(self, n: ast.AST) -> tuple[int, int]:
        return self.off(n.lineno, n.col_offset), self.off(n.end_lineno, n.end_col_offset)

    def line_span(self, first: ast.stmt, last: ast.stmt) -> tuple[int, int]:
        return self.starts[first.lineno - 1], self.starts[last.end_lineno]


def whole_lines(s: Src, st: ast.stmt) -> bool:
    """The statement owns its lines (nothing else before/after it on them)."""
    a, b = s.span(st)
    return s.text[s.starts[st.lineno - 1]:a].strip() == "" and s.text[b:s.starts[st.end_lineno]].strip() in ("", "\\")


def sites(s: Src) -> list[dict]:
    """Every mutation site in every function: {func, kind, edits:[(a, b, text)]}."""
    out = []
    for fn in ast.walk(s.tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or fn.end_lineno - fn.lineno < 2:
            continue
        name = fn.name
        for n in ast.walk(fn):
            if n is not fn and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue        # nested defs are walked on their own
            if isinstance(n, ast.BinOp) and type(n.op) in OPS:
                a, b = s.span(n.left)[1], s.span(n.right)[0]
                mid = s.text[a:b]
                sym = OP_TXT[type(n.op)]
                if mid.count(sym) == 1 and not (sym == "*" and "**" in mid) and not (sym == "/" and "//" in mid):
                    out.append({"func": name, "kind": "op_flip",
                                "edits": [(a, b, mid.replace(sym, OP_TXT[OPS[type(n.op)]]))]})
            elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in CMP:
                a, b = s.span(n.left)[1], s.span(n.comparators[0])[0]
                mid, sym = s.text[a:b], CMP_TXT[type(n.ops[0])]
                if re.fullmatch(r"\s*" + re.escape(sym).replace(r"\ ", r"\s+") + r"\s*", mid):
                    out.append({"func": name, "kind": "compare_flip", "edits": [(a, b, f" {CMP[type(n.ops[0])]} ")]})
            elif isinstance(n, ast.BoolOp) and len(n.values) == 2:
                a, b = s.span(n.values[0])[1], s.span(n.values[1])[0]
                mid = s.text[a:b]
                old, new = ("and", "or") if isinstance(n.op, ast.And) else ("or", "and")
                if re.fullmatch(rf"\s*\)*\s*{old}\s*\(*\s*", mid) and mid.count(old) == 1:
                    out.append({"func": name, "kind": "bool_flip", "edits": [(a, b, mid.replace(old, new))]})
            elif isinstance(n, ast.Constant) and type(n.value) is int and 0 <= n.value <= 1000:
                a, b = s.span(n)
                if s.text[a:b].isdigit():
                    new = n.value + 1 if n.value in (0, 1) else n.value - 1
                    out.append({"func": name, "kind": "const_off", "edits": [(a, b, str(new))]})
            elif isinstance(n, (ast.If, ast.While)):
                a, b = s.span(n.test)
                t = n.test       # write it the way a person would (a Compare is compare_flip's job)
                if isinstance(t, (ast.Name, ast.Attribute, ast.Call, ast.Subscript)):
                    out.append({"func": name, "kind": "invert_if", "edits": [(a, b, f"not {s.text[a:b]}")]})
                elif isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not):
                    oa, ob = s.span(t.operand)
                    out.append({"func": name, "kind": "invert_if", "edits": [(a, b, s.text[oa:ob])]})
                elif isinstance(t, ast.BoolOp):
                    out.append({"func": name, "kind": "invert_if", "edits": [(a, b, f"not ({s.text[a:b]})")]})
                if (isinstance(n, ast.If) and n.orelse and not (len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If))
                        and all(whole_lines(s, x) for x in n.body + n.orelse)
                        and n.body[0].col_offset == n.orelse[0].col_offset):
                    ba, bb = s.line_span(n.body[0], n.body[-1])
                    ea, eb = s.line_span(n.orelse[0], n.orelse[-1])
                    out.append({"func": name, "kind": "swap_if_else",
                                "edits": [(ba, bb, s.text[ea:eb]), (ea, eb, s.text[ba:bb])]})
            elif isinstance(n, ast.Call) and len(n.args) >= 2 and not any(isinstance(x, ast.Starred) for x in n.args):
                x, y = n.args[0], n.args[1]
                xa, xb = s.span(x)
                ya, yb = s.span(y)
                if s.text[xa:xb] != s.text[ya:yb]:
                    out.append({"func": name, "kind": "swap_args",
                                "edits": [(xa, xb, s.text[ya:yb]), (ya, yb, s.text[xa:xb])]})
            for field in ("body", "orelse", "finalbody"):
                block = getattr(n, field, None)
                if not isinstance(block, list) or len(block) < 2:
                    continue
                for i, st in enumerate(block):
                    simple = isinstance(st, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr, ast.Return))
                    if simple and not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant)) and whole_lines(s, st):
                        a, b = s.line_span(st, st)
                        if not isinstance(st, ast.Return) or i < len(block) - 1:
                            out.append({"func": name, "kind": "drop_stmt", "edits": [(a, b, "")]})
                        if i + 1 < len(block):
                            nx = block[i + 1]
                            if (isinstance(nx, (ast.Assign, ast.AugAssign, ast.Expr)) and whole_lines(s, nx)
                                    and nx.col_offset == st.col_offset and not isinstance(st, ast.Return)):
                                c, d = s.line_span(nx, nx)
                                if b == c:
                                    out.append({"func": name, "kind": "swap_stmts",
                                                "edits": [(a, d, s.text[c:d] + s.text[a:b])]})
    return out


def apply(text: str, edits: list) -> str:
    for a, b, new in sorted(edits, key=lambda e: e[0], reverse=True):
        text = text[:a] + new + text[b:]
    return text


def diff(rel: str, old: str, new: str) -> str:
    return "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                        f"a/{rel}", f"b/{rel}", n=3))


class Repo:
    def __init__(self, m: dict, args):
        self.m, self.k, self.args = m, key(m["repo"]), args
        self.src, self.venv = WORK / "src" / self.k, WORK / "venvs" / self.k
        base = json.loads((WORK / "env" / f"{self.k}.baseline.json").read_text(encoding="utf-8"))
        self.base, self.base_sec, self.targets = set(base["passing"]), base["sec"], base.get("targets")
        self.inflight = WORK / "inflight" / f"{self.k}.json"
        self.out = WORK / "tasks" / f"{self.k}.jsonl"
        self.tried = WORK / "tasks" / f"{self.k}.tried.jsonl"
        self.restore()

    def restore(self) -> None:
        if self.inflight.exists():
            for rel, text in json.loads(self.inflight.read_text(encoding="utf-8")).items():
                (self.src / rel).write_text(text, encoding="utf-8", newline="")
            self.inflight.unlink()

    def files(self) -> list[Src]:
        out = []
        for p in sorted(self.src.rglob("*.py")):
            rel = p.relative_to(self.src).as_posix()
            parts = set(rel.split("/")[:-1])
            if parts & SKIP_DIRS or p.name in ("setup.py", "conftest.py", "noxfile.py") or p.name.startswith("test"):
                continue
            try:
                out.append(Src(p, rel))
            except (SyntaxError, UnicodeDecodeError, ValueError):
                continue
        return out

    def test_text(self) -> str:
        parts = []
        for p in self.src.rglob("*.py"):
            rel = p.relative_to(self.src).as_posix()
            if p.name.startswith("test") or "/tests/" in f"/{rel}" or "/test/" in f"/{rel}":
                parts.append(p.read_text(encoding="utf-8", errors="replace"))
        return "\n".join(parts)

    def run_with(self, changes: dict[str, tuple[Src, str]], tag: str) -> tuple[dict | None, float, str]:
        """changes: rel -> (Src, new text). Edit, test, restore."""
        self.inflight.write_text(json.dumps({r: s.text for r, (s, _) in changes.items()}), encoding="utf-8")
        for rel, (s, new) in changes.items():
            s.path.write_text(new, encoding="utf-8", newline="")
        logf = WORK / "logs" / f"{self.k}.bug.log"
        logf.unlink(missing_ok=True)
        env = test_env(self.k)
        limit = int(max(120, 5 * self.base_sec))
        t0 = time.time()
        rc = sh([str(self.venv / "bin/python")] + PYTEST + (self.targets or []), self.src, logf, limit, env)
        sec = time.time() - t0
        for rel, (s, _) in changes.items():
            s.path.write_text(s.text, encoding="utf-8", newline="")
        self.inflight.unlink()
        text = logf.read_text(encoding="utf-8", errors="replace")
        if rc == -9:
            return None, sec, "timeout"
        return parse_ra(text), sec, text

    def judge(self, res: dict | None) -> tuple[list, list] | None:
        if res is None:
            return None
        f2p = sorted(t for t in self.base if res.get(t) != "PASSED")
        if not f2p or len(f2p) > 0.5 * len(self.base):
            return None
        return f2p, sorted(self.base - set(f2p))

    def task(self, tid: str, s: Src, func: str, kinds: list, new: str, f2p, p2p, log_text: str, sec: float) -> dict:
        fail_lines = [ln for ln in log_text.splitlines() if ln.startswith(("FAILED ", "ERROR "))][:40]
        return {"id": tid, "repo": self.m["repo"], "commit": self.m["commit"], "licence": self.m["licence"],
                "file": s.rel, "func": func, "kinds": kinds, "bug_patch": diff(s.rel, s.text, new),
                "fix_patch": diff(s.rel, new, s.text), "FAIL_TO_PASS": f2p, "PASS_TO_PASS": p2p,
                "n_fail": len(f2p), "fail_log": fail_lines, "sec": round(sec, 1)}

    def run(self) -> dict:
        rng = random.Random(int(hashlib.sha1(self.k.encode()).hexdigest()[:8], 16))
        random.seed(rng.random())
        tried = set()
        if self.tried.exists():
            tried = {json.loads(l)["sid"] for l in self.tried.open(encoding="utf-8")}
        kept = [json.loads(l) for l in self.out.open(encoding="utf-8")] if self.out.exists() else []
        files = self.files()
        tests = self.test_text()
        cands = []
        for s in files:
            for c in sites(s):
                c["src"] = s
                c["sid"] = hashlib.sha1(f"{s.rel}|{c['func']}|{c['kind']}|{c['edits']}".encode()).hexdigest()[:12]
                c["hot"] = re.search(rf"\b{re.escape(c['func'])}\b", tests) is not None
                cands.append(c)
        rng.shuffle(cands)
        cands.sort(key=lambda c: not c["hot"])
        per_func: dict = {}
        plan = []
        for c in cands:
            fk = (c["src"].rel, c["func"])
            if per_func.get(fk, 0) >= 2:
                continue
            per_func[fk] = per_func.get(fk, 0) + 1
            plan.append(c)
            if len(plan) >= self.args.tries:
                break
        log(f"{self.m['repo']}: {len(files)} files, {len(cands)} sites, trying {len(plan)} ({len(tried)} done before)")
        with self.tried.open("a", encoding="utf-8") as tf, self.out.open("a", encoding="utf-8") as of:
            for i, c in enumerate(plan, 1):
                if c["sid"] in tried:
                    continue
                s = c["src"]
                new = apply(s.text, c["edits"])
                try:
                    ast.parse(new)
                except SyntaxError:
                    continue
                res, sec, text = self.run_with({s.rel: (s, new)}, c["sid"])
                j = self.judge(res)
                tf.write(json.dumps({"sid": c["sid"], "kind": c["kind"], "kept": bool(j)}) + "\n")
                tf.flush()
                if j:
                    t = self.task(f"{self.k}.{c['sid']}", s, c["func"], [c["kind"]], new, *j, text, sec)
                    t["_edits"] = c["edits"]
                    kept.append(t)
                    of.write(json.dumps(t) + "\n")
                    of.flush()
                if i % 25 == 0:
                    log(f"{self.m['repo']}: {i}/{len(plan)} tried, {len(kept)} kept")
            # combos: two kept single bugs in the same file, different functions
            singles = [t for t in kept if len(t["kinds"]) == 1]
            by_file: dict = {}
            for t in singles:
                by_file.setdefault(t["file"], []).append(t)
            pairs = [(x, y) for ts in by_file.values() for i, x in enumerate(ts) for y in ts[i + 1:]
                     if x["func"] != y["func"]]
            rng.shuffle(pairs)
            srcs = {s.rel: s for s in files}
            n_combo = 0
            for x, y in pairs[:self.args.combos]:
                sid = f"c{x['id'][-12:]}{y['id'][-12:]}"
                if sid in tried:
                    continue
                s = srcs[x["file"]]
                edits = [tuple(e) for e in x["_edits"] + y["_edits"]]
                spans = sorted((a, b) for a, b, _ in edits)
                if any(spans[i][1] > spans[i + 1][0] for i in range(len(spans) - 1)):
                    continue
                new = apply(s.text, edits)
                res, sec, text = self.run_with({s.rel: (s, new)}, sid)
                j = self.judge(res)
                tf.write(json.dumps({"sid": sid, "kind": "combo", "kept": bool(j)}) + "\n")
                tf.flush()
                if j and len(j[0]) > max(x["n_fail"], y["n_fail"]):
                    t = self.task(f"{self.k}.{sid}", s, f"{x['func']}+{y['func']}", x["kinds"] + y["kinds"],
                                  new, *j, text, sec)
                    t["_edits"] = edits
                    of.write(json.dumps(t) + "\n")
                    of.flush()
                    n_combo += 1
        return {"repo": self.m["repo"], "kept": len(kept), "combos": n_combo}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tries", type=int, default=300, help="single-bug attempts per repo")
    ap.add_argument("--combos", type=int, default=40, help="pair attempts per repo")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--max-base-sec", type=float, default=300, help="skip repos whose suite is slower")
    a = ap.parse_args()
    for d in ("tasks", "inflight"):
        (WORK / d).mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    todo = []
    for r, m in manifest.items():
        bp = WORK / "env" / f"{key(r)}.baseline.json"
        if (a.only and r not in a.only) or not bp.exists():
            continue
        b = json.loads(bp.read_text(encoding="utf-8"))
        if b["ok"] and b["sec"] <= a.max_base_sec:
            todo.append(m)
    log(f"bugs: {len(todo)} repos, {a.workers} workers, {a.tries} tries + {a.combos} combos each")

    def one(m):
        try:
            return Repo(m, a).run()
        except Exception as e:  # noqa: BLE001 - one repo failing must not stop the others
            log(f"{m['repo']}: ERROR {type(e).__name__}: {e}")
            return {"repo": m["repo"], "kept": 0, "combos": 0, "error": str(e)}

    total = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, res in enumerate(ex.map(one, todo), 1):
            total += res["kept"] + res["combos"]
            log(f"{i}/{len(todo)} {res['repo']}: kept {res['kept']} + {res['combos']} combos (total {total})")
    log("BUGS_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
