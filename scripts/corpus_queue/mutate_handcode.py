r"""Bug-injection repair items from the verified hand code (raw/claude_code_v1), all 7 languages.

Design (user-approved 2026-10-03, memory pqode-mutation-handcode-plan):
  * the clean file's stdout is the golden reference; files whose two clean runs differ are skipped
  * single-line token mutations; comments and strings are never touched (Python: also f-string internals)
  * a mutant is kept only if it fails ALONE (build error / exit / stdout / timeout differs)
  * items per file: 0 bugs 10%, 1 bug 55%, 2 bugs 25%, 3-4 bugs 10%; bugs sit on distinct lines;
    the operator is drawn before the site, so operators with many sites (WRONG_VAR) do not dominate
  * the repair trace is written from REAL reruns: S -> J -> O -> G -> K -> F, repeated until ACCEPTED;
    which bug to fix is chosen from the evidence (error line) or by the revert that moves the evidence forward;
    an item is dropped if the evidence never singles out a bug or a partial fix already passes
  * tag letters follow PQR-CODE/1 (repair subset, no X/D/V because the candidate is given); J is masked
  * the trace never says the bug was planted; train/held split is by source file
Python uses the ast/tokenize mutator; the C-family languages use a small lexer plus line heuristics
(function names and local variables come from regexes, so they are approximate).

    python mutate_handcode.py <python|c|cpp|java|javascript|csharp|rust|all> [...] [--n-files N] [--seed 0]
"""

from __future__ import annotations

import argparse
import ast
import bisect
import hashlib
import io
import json
import keyword
import random
import re
import subprocess
import sys
import tempfile
import tokenize
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "D:/PQode/M2Data/raw/handoff_other_account")
from check_handcode import CARGO_BIN, CSPROJ, ENV as TOOL_ENV, EXT, MINGW, RUST_TOOLCHAIN  # noqa: E402

SRC_ROOT = Path("D:/PQode/M2Data/raw/claude_code_v1")
OUT_ROOT = Path("D:/PQode/M2Data/mutation_handcode_v1")
RUNNER = "handcode_runner/1"
ROUTINE = "PQR-CODE/1-PATCH"
TIMEOUT = 15
BUILD_TIMEOUT = 180
PER_FILE = 8
MAX_SCREEN = 60
WORKERS = 8
BUG_COUNTS = ((0, .10), (1, .55), (2, .25), (3, .06), (4, .04))
CATEGORY = {"CMP_FLIP": "semantic", "NUM_OFF": "semantic", "ARITH": "semantic", "BOOL_OP": "semantic",
            "NOT_DROP": "semantic", "WRONG_VAR": "semantic", "AUG": "semantic", "BOOL_CONST": "semantic",
            "SWAP_ARGS": "semantic", "SYNTAX_COLON": "syntax", "SYNTAX_SEMI": "syntax", "SYNTAX_PAREN": "syntax",
            "NAME_TYPO": "name"}
CATEGORY_WEIGHT = {"semantic": .70, "syntax": .15, "name": .15}
FENCE = {"python": "python", "c": "c", "cpp": "cpp", "java": "java", "javascript": "javascript",
         "csharp": "csharp", "rust": "rust"}
ENV = dict(TOOL_ENV, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1")  # a KodCode task planted a printing usercustomize.py
FS = getattr(tokenize, "FSTRING_START", -1)
FE = getattr(tokenize, "FSTRING_END", -1)
BLOCK_KW = ("if ", "elif ", "else", "for ", "while ", "def ", "class ", "with ", "try", "except", "finally")
CSPROJ_LOOSE = CSPROJ.replace("<TreatWarningsAsErrors>true</TreatWarningsAsErrors>", "")

# ---------- building and running ----------


def _run(cmd, cwd, timeout) -> dict:
    try:
        p = subprocess.run(cmd, cwd=cwd, env=ENV, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"timeout": True}
    dec = lambda b: b.decode("utf-8", "replace").replace("\r\n", "\n")
    return {"timeout": False, "exit": p.returncode, "stdout": dec(p.stdout), "stderr": dec(p.stderr)}


def build_cmd(lang, path: Path, work: Path):
    exe = str(work / "prog.exe")
    return {"c": [f"{MINGW}/gcc.exe", "-std=c11", str(path), "-o", exe, "-lm"],
            "cpp": [f"{MINGW}/g++.exe", "-std=c++17", str(path), "-o", exe],
            "rust": [f"{CARGO_BIN}/rustc.exe", RUST_TOOLCHAIN, "--edition", "2021", "-A", "warnings",
                     str(path), "-o", exe],
            "csharp": ["dotnet", "build", "-nologo", "-v", "q", "-clp:NoSummary"]}.get(lang)


def run_cmd(lang, path: Path, work: Path):
    return {"python": [sys.executable, str(path)], "javascript": ["node", str(path)],
            "java": ["java", "-Dfile.encoding=UTF-8", "-Dstdout.encoding=UTF-8", str(path)],
            "csharp": ["dotnet", "run", "--no-build"]}.get(lang, [str(work / "prog.exe")])


def run_program(lang: str, src: str, name: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="mut_", ignore_cleanup_errors=True) as work:
        w = Path(work)
        if lang == "csharp":
            (w / "Check.csproj").write_text(CSPROJ_LOOSE, encoding="utf-8")
            path = w / "Program.cs"
        else:
            path = w / name
        path.write_text(src, encoding="utf-8")
        cmd = build_cmd(lang, path, w)
        if cmd:
            r = _run(cmd, w, BUILD_TIMEOUT)
            if r["timeout"] or r["exit"] != 0:
                r["phase"] = "build"
                return r
        r = _run(run_cmd(lang, path, w), w, TIMEOUT)
        r["phase"] = "run"
        return r


CRASH = {3221225477: "access violation (0xC0000005)", 3221225620: "integer divide by zero (0xC0000094)",
         3221225725: "stack overflow (0xC00000FD)", 3221226505: "stack buffer overrun (0xC0000409)"}


def diagnose(lang: str, name: str, res: dict) -> tuple[str, str, list[int]]:
    """verdict, error text, error lines (outermost first, innermost last)."""
    err, out = res["stderr"], res["stdout"]
    n = re.escape(name)
    if res["phase"] == "build":
        text = err + "\n" + out
        if lang in ("c", "cpp"):
            m = re.search(n + r":(\d+):\d+: (?:fatal )?error: (.*)", text)
        elif lang == "rust":
            m1 = re.search(r"^error(?:\[\w+\])?: (.*)$", text, re.M)
            m2 = re.search(n + r":(\d+):\d+", text[m1.start():] if m1 else text)
            line = [int(m2.group(1))] if m2 else []
            return "COMPILE_ERROR", (m1.group(1) if m1 else "build failed")[:200], line
        else:  # csharp
            m = re.search(r"Program\.cs\((\d+),\d+\): error (\w+: .*?)(?: \[|$)", text, re.M)
        if m:
            return "COMPILE_ERROR", m.group(2)[:200], [int(m.group(1))]
        return "COMPILE_ERROR", "build failed", []
    if lang == "python":
        last = [l for l in err.strip().splitlines() if l.strip()]
        last = last[-1].strip() if last else f"exit {res['exit']}"
        kind = "SYNTAX_ERROR" if re.match(r"(SyntaxError|IndentationError|TabError)", last) else "RUNTIME_ERROR"
        return kind, last[:200], [int(x) for x in re.findall(r'File "[^"]*' + n + r'", line (\d+)', err)]
    if lang == "java":
        m = re.search(n + r":(\d+): error: (.*)", err)
        if m and "Exception in thread" not in err:
            return "COMPILE_ERROR", m.group(2)[:200], [int(m.group(1))]
        m = re.search(r'Exception in thread "main" (.*)', err)
        lines = [int(x) for x in re.findall(r"\(" + n + r":(\d+)\)", err)][::-1]
        return "RUNTIME_ERROR", (m.group(1) if m else f"exit {res['exit']}")[:200], lines
    if lang == "javascript":
        first = err.strip().splitlines()[0] if err.strip() else ""
        m = re.search(r"^\s*(\w*(?:Error|Exception)\b.*)$", err, re.M)
        msg = (m.group(1) if m else f"exit {res['exit']}")[:200]
        lines = [int(x) for x in re.findall(n + r":(\d+)", err)]
        if re.search(n + r":\d+$", first) and msg.startswith("SyntaxError"):
            return "SYNTAX_ERROR", msg, lines[:1]
        return "RUNTIME_ERROR", msg, lines[::-1]
    if lang == "csharp":
        m = re.search(r"Unhandled exception\. (.*)", err + out)
        lines = [int(x) for x in re.findall(r"Program\.cs:line (\d+)", err + out)][::-1]
        return "RUNTIME_ERROR", (m.group(1) if m else f"exit {res['exit']}")[:200], lines
    if lang == "rust":
        m = re.search(r"panicked at [^\n]*?" + n + r":(\d+):\d+:\n(.*)", err)
        if m:
            return "RUNTIME_ERROR", ("panic: " + m.group(2))[:200], [int(m.group(1))]
        return "RUNTIME_ERROR", f"exit {res['exit']}", []
    code = res["exit"] & 0xFFFFFFFF
    return "RUNTIME_ERROR", CRASH.get(code, f"exit code {res['exit']}"), []


def judge(lang: str, name: str, res: dict, golden: str) -> dict:
    if res["timeout"]:
        return {"verdict": "TIMEOUT", "limit_s": TIMEOUT, "runner": RUNNER}
    if res["phase"] == "build" or res["exit"] != 0:
        verdict, error, lines = diagnose(lang, name, res)
        j = {"verdict": verdict, "error": error}
        if res["phase"] == "run":
            j = {"verdict": verdict, "exit": res["exit"], "error": error}
        if lines:
            j["line"] = lines[-1]
            j["trace_lines"] = lines
        j["runner"] = RUNNER
        return j
    out, exp = res["stdout"].splitlines(), golden.splitlines()
    if out == exp:
        return {"verdict": "ACCEPTED", "stdout_lines": len(exp), "runner": RUNNER}
    n = min(len(out), len(exp))
    i = next((k for k in range(n) if out[k] != exp[k]), n)
    return {"verdict": "WRONG_OUTPUT", "stdout_lines": len(exp), "first_diff": i + 1,
            "expected": exp[i][:160] if i < len(exp) else "<end of output>",
            "got": out[i][:160] if i < len(out) else "<end of output>", "runner": RUNNER}


def apply(lines: list[str], muts) -> str:
    new = list(lines)
    for m in muts:
        new[m["row"] - 1] = m["line_new"]
    return "".join(new)

# ---------- Python mutants (ast + tokenize) ----------


def char_col(line: str, byte_off: int) -> int:
    return len(line.encode("utf-8")[:byte_off].decode("utf-8", "ignore"))


def gen_python(src: str, rng: random.Random, module_name: str | None = None) -> list[dict]:
    """module_name: also mutate top-level lines, labelled with this name (stdin scripts have no functions)."""
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    func_of: dict[int, str] = {i: module_name for i in range(1, len(lines) + 1)} if module_name else {}
    load_at: dict[tuple[int, int], list[str]] = {}
    all_names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    calls = []
    for fn in ast.walk(tree):  # breadth-first, so inner functions overwrite outer ones
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for ln in range(fn.lineno, fn.end_lineno + 1):
            func_of[ln] = fn.name
        a = fn.args
        names = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
        names |= {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        names = sorted(names - {"self", "cls", "_"})
        for n in ast.walk(fn):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in names:
                load_at[(n.lineno, char_col(lines[n.lineno - 1], n.col_offset))] = names
            if isinstance(n, ast.Call) and len(n.args) >= 2 and not getattr(n.func, "id", "") == "print":
                calls.append(n)
    guard = {i + 1 for i, l in enumerate(lines) if l.startswith("if __name__")}
    muts = Mutants(lines, func_of, guard)
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    depth = 0
    paren_rows = set()
    for i, t in enumerate(toks):
        if t.type == FS:
            depth += 1
        elif t.type == FE:
            depth -= 1
        if depth or t.type in (FS, FE) or t.start[0] != t.end[0]:
            continue
        row, c0 = t.start
        c1 = t.end[1]
        s = t.string
        prev = toks[i - 1] if i else None
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if t.type == tokenize.OP:
            unary = prev is None or (prev.type == tokenize.OP and prev.string not in ")]}") or \
                (prev.type == tokenize.NAME and keyword.iskeyword(prev.string))
            muts.operator(row, c0, c1, s, unary)
            if s == ":" and nxt is not None and nxt.type in (tokenize.NEWLINE, tokenize.COMMENT) \
                    and lines[row - 1].lstrip().startswith(BLOCK_KW):
                muts.add(row, c0, c1, "", "SYNTAX_COLON", ":", "")
            if s == ")" and row not in paren_rows and "(" in lines[row - 1][:c0]:
                paren_rows.add(row)
                muts.add(row, c0, c1, "", "SYNTAX_PAREN", ")", "")
        elif t.type == tokenize.NUMBER:
            muts.number(row, c0, c1, s, prev is not None and prev.string == "[")
        elif t.type == tokenize.NAME:
            if s in ("and", "or"):
                other = "or" if s == "and" else "and"
                muts.add(row, c0, c1, other, "BOOL_OP", s, other)
            elif s == "not" and nxt is not None and nxt.string != "in" and not (prev and prev.string == "is"):
                end = c1 + 1 if lines[row - 1][c1:c1 + 1] == " " else c1
                muts.add(row, c0, end, "", "NOT_DROP", "not", "")
            elif s in ("True", "False"):
                other = "False" if s == "True" else "True"
                muts.add(row, c0, c1, other, "BOOL_CONST", s, other)
            elif (row, c0) in load_at:
                muts.variable(row, c0, c1, s, load_at[(row, c0)], all_names, rng)
    for c in calls:
        a, b = c.args[0], c.args[1]
        if a.lineno != a.end_lineno or a.lineno != b.end_lineno or b.lineno != a.lineno:
            continue
        if not all(isinstance(x, (ast.Name, ast.Constant, ast.Attribute)) for x in (a, b)):
            continue
        line = lines[a.lineno - 1]
        s0, e0 = char_col(line, a.col_offset), char_col(line, a.end_col_offset)
        s1, e1 = char_col(line, b.col_offset), char_col(line, b.end_col_offset)
        muts.swap(a.lineno, s0, e0, s1, e1)
    return muts.unique()


class Mutants:
    def __init__(self, lines, func_of, skip_rows):
        self.lines, self.func_of, self.skip, self.items = lines, func_of, skip_rows, []

    def add(self, row, c0, c1, new_text, op, old, new):
        line = self.lines[row - 1]
        if row in self.skip or not self.func_of.get(row):
            return
        self.items.append({"row": row, "op": op, "old": old, "new": new, "func": self.func_of[row],
                           "line_old": line, "line_new": line[:c0] + new_text + line[c1:]})

    def operator(self, row, c0, c1, s, unary):
        flip = {"<": "<=", "<=": "<", ">": ">=", ">=": ">", "==": "!=", "!=": "==",
                "===": "!==", "!==": "==="}.get(s)
        if flip:
            self.add(row, c0, c1, flip, "CMP_FLIP", s, flip)
        arith = {"+": "-", "-": "+", "*": "/", "/": "*", "//": "/"}.get(s)
        if arith and not unary:
            self.add(row, c0, c1, arith, "ARITH", s, arith)
        for new in {"+=": ("=", "-="), "-=": ("=", "+="), "*=": ("=",)}.get(s, ()):
            self.add(row, c0, c1, new, "AUG", s, new)
        if s in ("&&", "||"):
            other = "||" if s == "&&" else "&&"
            self.add(row, c0, c1, other, "BOOL_OP", s, other)

    def number(self, row, c0, c1, s, after_bracket):
        if not re.fullmatch(r"\d+", s):
            return
        v = int(s)
        line = self.lines[row - 1]
        if v <= 2 or "range(" in line or re.search(r"\bfor\b", line) or after_bracket:
            for new in ([v + 1] if v == 0 else [v - 1, v + 1]):
                self.add(row, c0, c1, str(new), "NUM_OFF", s, str(new))

    def variable(self, row, c0, c1, s, names, all_names, rng):
        others = [n for n in names if n != s]
        if others:
            pick = rng.choice(others)
            self.add(row, c0, c1, pick, "WRONG_VAR", s, pick)
        if len(s) >= 4:
            typo = s[:len(s) // 2] + s[len(s) // 2 + 1:]
            if typo not in all_names and not keyword.iskeyword(typo):
                self.add(row, c0, c1, typo, "NAME_TYPO", s, typo)

    def swap(self, row, s0, e0, s1, e1):
        line = self.lines[row - 1]
        x, y = line[s0:e0], line[s1:e1]
        if x != y:
            self.add(row, s0, e1, y + line[e0:s1] + x, "SWAP_ARGS", f"{x}, {y}", f"{y}, {x}")

    def unique(self):
        seen, out = set(), []
        for m in self.items:
            key = (m["row"], m["line_new"])
            if key not in seen and m["line_new"] != m["line_old"]:
                seen.add(key)
                out.append(m)
        return out

# ---------- C-family mutants (lexer + line heuristics) ----------


TOK_RE = re.compile(r"""
 (?P<cm>//[^\n]*|/\*.*?\*/)
|(?P<st>r(?P<h>\#*)".*?"(?P=h)|@"(?:""|[^"])*"|\$?"(?:\\.|[^"\\\n])*"|`(?:\\.|[^`\\])*`|'(?:\\.|[^'\\\n])')
|(?P<id>[A-Za-z_]\w*)
|(?P<num>\d[\w.]*)
|(?P<op>===|!==|>>=|<<=|\.\.\.|->|=>|::|==|!=|<=|>=|&&|\|\||\+\+|--|\+=|-=|\*=|/=|%=|<<|>>|[^\s\w])
|(?P<ws>\s+)""", re.S | re.X)
CONTROL = {"if", "for", "while", "switch", "return", "else", "new", "catch", "sizeof", "match", "loop", "do",
           "throw", "typeof", "await", "using", "lock", "foreach", "when", "case"}
PRINTLIKE = {"printf", "fprintf", "sprintf", "snprintf", "println", "print", "format", "log", "WriteLine",
             "Write", "puts", "assert", "assert_eq", "write", "writeln", "eprintln", "Format", "error", "warn"}
FUNC_RE = {
    "rust": re.compile(r"\bfn\s+(\w+)"),
    "javascript": re.compile(r"\bfunction\s*\*?\s*(\w+)|^\s*(?:static\s+|async\s+|get\s+|set\s+)*(\w+)\s*\([^;]*\)\s*\{\s*$"
                             r"|\b(\w+)\s*=\s*(?:async\s+)?(?:\([^)]*\)|\w+)\s*=>"),
    "c": re.compile(r"^\s*(?:[\w:<>\[\],*&]+\s+)+\**(\w+)\s*\([^;]*$"),
}
DECL_RE = {
    "c": re.compile(r"\b(?:int|long|short|unsigned|double|float|char|bool|size_t|auto|\w+_t|std::\w+(?:<[^;=]*?>)?|[A-Z]\w*)"
                    r"\s*[*&]*\s*(\w+)\s*(?=[=;,\[)]|:(?!:))"),
    "java": re.compile(r"\b(?:int|long|double|float|char|boolean|bool|byte|short|String|string|var|decimal|"
                       r"[A-Z]\w*(?:<[^;=]*?>)?(?:\[\])*)\s+(\w+)\s*(?=[=;,):])"),
    "javascript": re.compile(r"\b(?:let|const|var)\s+(\w+)"),
    "rust": re.compile(r"\blet\s+(?:mut\s+)?(\w+)|\bfor\s+(\w+)\s+in\b|[(,]\s*(?:mut\s+)?(\w+)\s*:\s*[&\w]"),
}
DECL_BEFORE = re.compile(r"\b(?:let|mut|var|const|int|long|double|float|char|bool|boolean|String|string|auto|"
                         r"usize|isize|i32|i64|u8|u32|u64|f64|size_t|decimal)\s*[*&]*\s*$")


def clike_family(lang):
    return {"cpp": "c", "csharp": "java"}.get(lang, lang)


def gen_clike(lang: str, src: str, rng: random.Random) -> list[dict]:
    lines = src.splitlines(keepends=True)
    starts = [0]
    for l in lines:
        starts.append(starts[-1] + len(l))
    fam = clike_family(lang)
    func_re = FUNC_RE.get(fam, FUNC_RE["c"])
    decl_re = DECL_RE.get(fam, DECL_RE["c"])
    func_of: dict[int, str] = {}
    current = None
    for i, l in enumerate(lines, 1):
        s = l.strip()
        if not s.startswith(("//", "/*", "*", "#")):
            m = func_re.search(l)
            if m:
                name = next(g for g in m.groups() if g)
                if name not in CONTROL:
                    current = name
        func_of[i] = current
    locals_of: dict[str, set] = {}
    for i, l in enumerate(lines, 1):
        if func_of[i]:
            for m in decl_re.finditer(l):
                name = next((g for g in m.groups() if g), None)
                if name and name not in CONTROL and not name[0].isupper():
                    locals_of.setdefault(func_of[i], set()).add(name)
    skip = {i for i, l in enumerate(lines, 1) if l.lstrip().startswith(("#", "import ", "using ", "use ", "package "))}
    muts = Mutants(lines, func_of, skip)
    code = []
    for m in TOK_RE.finditer(src):
        kind = m.lastgroup if m.lastgroup != "h" else "st"
        if kind in ("ws", "cm"):
            continue
        row = bisect.bisect_right(starts, m.start())
        code.append((kind, m.group(), m.start(), m.end(), row))
    all_ids = {t[1] for t in code if t[0] == "id"}
    paren_rows = set()
    for i, (kind, s, a, b, row) in enumerate(code):
        if kind == "st" or "\n" in s:
            continue
        c0, c1 = a - starts[row - 1], b - starts[row - 1]
        prev = code[i - 1] if i else None
        nxt = code[i + 1] if i + 1 < len(code) else None
        spaced = src[a - 1:a] == " " and src[b:b + 1] == " "
        if kind == "op":
            if s in ("<", "<=", ">", ">=", "+", "-", "*", "/") and not spaced:
                pass
            else:
                muts.operator(row, c0, c1, s, unary=False)
            if s == "!" and prev and not (prev[0] in ("id", "num") or prev[1] in (")", "]")) and nxt and \
                    (nxt[0] == "id" or nxt[1] == "("):
                muts.add(row, c0, c1, "", "NOT_DROP", "!", "")
            if s == ";" and lang != "javascript" and (nxt is None or nxt[4] != row) \
                    and not lines[row - 1].lstrip().startswith("for"):
                muts.add(row, c0, c1, "", "SYNTAX_SEMI", ";", "")
            if s == ")" and row not in paren_rows and "(" in lines[row - 1][:c0] and (nxt is None or nxt[4] != row
                                                                                    or nxt[1] in (";", "{")):
                paren_rows.add(row)
                muts.add(row, c0, c1, "", "SYNTAX_PAREN", ")", "")
        elif kind == "num":
            muts.number(row, c0, c1, s, prev is not None and prev[1] == "[")
        elif kind == "id":
            if s in ("true", "false"):
                other = "false" if s == "true" else "true"
                muts.add(row, c0, c1, other, "BOOL_CONST", s, other)
                continue
            names = sorted(locals_of.get(func_of.get(row) or "", ()))
            if s in names and not (prev and prev[1] in (".", "->", "::")) and \
                    not (nxt and nxt[1] in ("(", "!")) and not DECL_BEFORE.search(lines[row - 1][:c0]):
                muts.variable(row, c0, c1, s, names, all_ids, rng)
            if s not in PRINTLIKE and s not in CONTROL and i + 5 < len(code) and code[i + 1][1] == "(":
                x, comma, y, close = code[i + 2], code[i + 3], code[i + 4], code[i + 5]
                if x[0] in ("id", "num") and comma[1] == "," and y[0] in ("id", "num") and close[1] in (")", ",") \
                        and x[4] == y[4] == row:
                    muts.swap(row, x[2] - starts[row - 1], x[3] - starts[row - 1],
                              y[2] - starts[row - 1], y[3] - starts[row - 1])
    return muts.unique()

# ---------- text templates (evidence-only wording; never mentions planting) ----------


CAUSE = {
    "CMP_FLIP": ["The comparison on line {row} uses `{new}` but the intended test is `{old}`, so the condition picks the wrong cases.",
                 "Line {row} compares with `{new}`; the logic of `{func}` needs `{old}` here.",
                 "`{new}` on line {row} is the wrong comparison operator; it should be `{old}`."],
    "NUM_OFF": ["The constant `{new}` on line {row} is off by one; it should be `{old}`.",
                "Line {row} uses `{new}` where `{old}` is needed, shifting a count or bound by one.",
                "An off-by-one in `{func}`: `{new}` on line {row} should be `{old}`."],
    "ARITH": ["Line {row} uses `{new}` where the formula needs `{old}`, so the computed value is wrong.",
              "The arithmetic on line {row} is wrong: `{new}` should be `{old}`.",
              "In `{func}`, line {row} applies `{new}` instead of `{old}`."],
    "BOOL_OP": ["The condition on line {row} joins its parts with `{new}`; it needs `{old}`.",
                "`{new}` on line {row} makes the condition true in the wrong cases; it should be `{old}`."],
    "NOT_DROP": ["Line {row} is missing a `{old}`, so the test is inverted.",
                 "The condition on line {row} is the opposite of what `{func}` needs; it must be negated with `{old}`."],
    "WRONG_VAR": ["Line {row} reads `{new}` but the value needed here is `{old}`.",
                  "`{new}` on line {row} is the wrong variable; `{func}` should use `{old}` at this point.",
                  "Line {row} mixes up two variables of `{func}`: it uses `{new}` instead of `{old}`."],
    "AUG": ["`{new}` on line {row} updates the running value the wrong way; it should be `{old}`.",
            "Line {row} uses `{new}` instead of `{old}`, so the accumulated value is wrong."],
    "BOOL_CONST": ["Line {row} uses `{new}` where the value must be `{old}`.",
                   "The flag on line {row} has the wrong value: `{new}` should be `{old}`."],
    "SWAP_ARGS": ["The call on line {row} passes its arguments in the wrong order: `{new}` should be `{old}`.",
                  "Line {row} swaps two arguments; the call needs `{old}`, not `{new}`."],
    "SYNTAX_COLON": ["Line {row} opens a block but is missing its trailing `:`.",
                     "The block header on line {row} has no `:`, so the file cannot be parsed."],
    "SYNTAX_SEMI": ["The statement on line {row} is missing its terminating `;`.",
                    "Line {row} ends without `;`, so the compiler reads it together with the next line."],
    "SYNTAX_PAREN": ["Line {row} opens a `(` that is never closed.",
                     "A closing `)` is missing on line {row}."],
    "NAME_TYPO": ["`{new}` on line {row} is not defined; it is a misspelling of `{old}`.",
                  "Line {row} refers to `{new}`, which does not exist; the variable is `{old}`."],
}
CLAIM = {
    "at": ["The error is reported on line {row} itself, so fixing that line should clear it; the next run shows whether anything else is wrong.",
           "The failure points straight at line {row}; correcting it should let the program get past this point."],
    "through": ["The error trace passes through line {row}; correcting it should remove the bad value that fails at line {line}.",
                "Line {line} only fails because of what line {row} produces; fixing line {row} should clear the error."],
    "search_test": ["The first failing test (#{first_fail}) exercises `{func}`; correcting line {row} should make it pass.",
                    "Working back from failing test #{first_fail}, the wrong result comes from line {row} in `{func}`."],
    "search_out": ["The first wrong stdout line ({first_diff}) depends on `{func}`; correcting line {row} should make that line match.",
                   "Working back from stdout line {first_diff}, the wrong value comes from `{func}`; fixing line {row} should correct it."],
    "search_err": ["The error at line {line} is caused by line {row} in `{func}`; correcting it should remove the error.",
                   "Line {line} is only where the problem surfaces; the cause is line {row} in `{func}`."],
    "search_crash": ["The program stops without a line number; the cause is line {row} in `{func}`, and correcting it should stop the crash.",
                     "The failure carries no location, but working through `{func}` shows line {row} is wrong; fixing it should let the run finish."],
    "search_timeout": ["The run never finishes; correcting line {row} in `{func}` should let the loop terminate.",
                       "A loop never ends because of line {row} in `{func}`; fixing it should let the run finish."],
}
PRESERVE = ["every other line and the exact output format.",
            "the rest of `{func}` and all other functions as they are.",
            "names, structure and printed text; only this one spot changes."]
PROMPTS = ["Check this program. If it has bugs, fix them with minimal changes; if it is already correct, say so.",
           "This program may be broken. Run it, find any faults, and patch them without rewriting it. If nothing is wrong, leave it unchanged.",
           "Review and repair the program below if needed. Keep the changes minimal, or report that no change is needed."]
U = ["Check `{name}` ({purpose}) and repair it so it runs cleanly and prints the expected output; if it is already correct, leave it unchanged.",
     "Make `{name}` ({purpose}) run correctly with minimal edits, or confirm that it already does."]
B = ["A build and run take only seconds, so the cheap loop is: run, read the first failure, patch one line, run again. Rewriting whole functions costs more and risks new faults.",
     "Each run is cheap and gives exact evidence; one small patch per run is safer than a broad rewrite, which could add new faults."]
P = ["1. Run the program exactly as given.\n2. If it fails, read only the first failure.\n3. Patch the single cause and run again.\n4. Stop when the run is accepted.",
     "1. Run it unchanged to get real evidence.\n2. Locate the line the evidence points to.\n3. Apply one minimal patch and rerun.\n4. Repeat until the output matches."]


def risks(src: str, rng: random.Random) -> str:
    pool = []
    if "range(" in src or re.search(r"\bfor\s*\(", src) or re.search(r"\[[^\]]*[-+] ?1\]", src):
        pool.append("OFF_BY_ONE: loop bounds and indexes are the usual place for a one-step error.")
    if re.search(r"Decimal|float|double|f64|round\(", src):
        pool.append("PRECISION: rounding or float formatting can change printed digits.")
    if re.search(r"split|parse|int\(|atoi|strtol", src, re.I):
        pool.append("INPUT_PARSE: a parsing step can drop or mis-split a field.")
    if re.search(r'f"|printf|format!|String\.format|\$"|`', src):
        pool.append("OUTPUT_FORMAT: one wrong character in a format string changes stdout.")
    pool.append("EDGE_CASE: a patch can break a branch the first run does not reach, so rerun the whole program after each fix.")
    rng.shuffle(pool)
    return "\n".join(pool[:3])


def purpose(src: str) -> str:
    out = []
    for line in src.splitlines()[:15]:
        s = line.strip()
        if not s or s.startswith("#!") or re.match(r"(import|#include|using|use|package)\b", s):
            if out and not s:
                break
            continue
        if not re.match(r"(#|//|/\*|\*)", s):
            break
        s = re.sub(r"^(#+|/{2,3}|/\*+|\*+/?)\s*", "", s).rstrip("*/ ").strip()
        if s:
            out.append(s)
    text = " ".join(out) or "a small command-line program"
    return text.split(". ")[0].rstrip(".")[:160]


def observe(j: dict) -> str:
    v = j["verdict"]
    if v == "WRONG_OUTPUT":
        return f"OBSERVED verdict=WRONG_OUTPUT at stdout line {j['first_diff']}/{j['stdout_lines']}: expected `{j['expected']}` got `{j['got']}`."
    if v == "WRONG_ANSWER":
        return (f"OBSERVED verdict=WRONG_ANSWER passed={j['passed']}/{j['total']}; first failing test "
                f"#{j['first_fail']}: `{j['test']}`" + (f" ({j['error']})" if j.get("error") else "") + ".")
    if v == "TIMEOUT":
        return f"OBSERVED verdict=TIMEOUT: no exit within {j['limit_s']} s."
    where = f" at line {j['line']}" if "line" in j else ""
    return f"OBSERVED verdict={v} `{j['error']}`{where}."

# ---------- repair loop ----------


RANK = {"SYNTAX_ERROR": 0, "COMPILE_ERROR": 0, "TIMEOUT": 1, "RUNTIME_ERROR": 2, "WRONG_OUTPUT": 3,
        "WRONG_ANSWER": 3, "ACCEPTED": 5}


def progress(j: dict, j2: dict) -> float:
    if RANK[j2["verdict"]] > RANK[j["verdict"]]:
        return 10 + RANK[j2["verdict"]] - RANK[j["verdict"]]
    if j["verdict"] == j2["verdict"] == "WRONG_OUTPUT" and j2["first_diff"] > j["first_diff"]:
        return 1 + (j2["first_diff"] - j["first_diff"]) / 1000
    if j["verdict"] == j2["verdict"] == "WRONG_ANSWER" and j2["passed"] > j["passed"]:
        return 1 + (j2["passed"] - j["passed"]) / 1000
    return 0


def repair(lang, name, lines, chosen, golden, check=None):
    """check(muts) -> judge dict; default runs the whole program and compares stdout with golden."""
    remaining = {m["row"]: m for m in chosen}
    steps = []
    check = check or (lambda muts: judge(lang, name, run_program(lang, apply(lines, muts), name), golden))
    for _ in range(len(chosen) + 1):
        j = check(remaining.values())
        if j["verdict"] == "ACCEPTED":
            if remaining:
                return None, "partial fix already passes"
            steps.append((j, None, None))
            return steps, None
        target, how = None, None
        for ln in reversed(j.get("trace_lines", [])):
            if ln in remaining:
                target, how = remaining[ln], ("at" if ln == j.get("line") else "through")
                break
        if target is None:
            best = None
            for m in sorted(remaining.values(), key=lambda m: m["row"]):
                score = progress(j, check([x for x in remaining.values() if x is not m]))
                if score > 0 and (best is None or score > best[0]):
                    best = (score, m)
            if best is None:
                return None, "evidence does not single out a bug"
            target = best[1]
            if j["verdict"] == "WRONG_OUTPUT":
                how = "search_out"
            elif j["verdict"] == "WRONG_ANSWER":
                how = "search_test"
            elif j["verdict"] == "TIMEOUT":
                how = "search_timeout"
            else:
                how = "search_err" if "line" in j else "search_crash"
        steps.append((j, target, how))
        del remaining[target["row"]]
    return None, "too many attempts"


def change_text(m):
    return f"insert `{m['old']}`" if not m["new"] else f"`{m['new']}` -> `{m['old']}`"


def build_trace(name, src, steps, rng, purpose_text=None):
    blocks = [("U", rng.choice(U).format(name=name, purpose=purpose_text or purpose(src))),
              ("C", "IN: the program source as given, run with no input\n"
                    "OUT: one minimal patch per fault, or no change if the run is accepted\n"
                    "LIMITS: standard library only; keep structure, names and output format\n"
                    "EDGE: the file may contain zero, one, or several independent faults"),
              ("B", rng.choice(B)), ("P", rng.choice(P)), ("R", risks(src, rng))]
    for n, (j, m, how) in enumerate(steps, 1):
        blocks.append((f"S#{n}", f"SUBMIT attempt {n}"))
        blocks.append((f"J#{n}", json.dumps(j, ensure_ascii=False, separators=(",", ":"))))
        if m is None:
            break
        f = dict(m, line=j.get("line", "?"), first_diff=j.get("first_diff", "?"), first_fail=j.get("first_fail", "?"))
        blocks.append((f"O#{n}", observe(j)))
        blocks.append((f"G#{n}", "CAUSE: " + rng.choice(CAUSE[m["op"]]).format(**f) + "\n"
                       "CLAIM: " + rng.choice(CLAIM[how]).format(**f) + "\n"
                       f"LOCATION: line {m['row']} in `{m['func']}`: `{m['line_new'].strip()}`"))
        blocks.append((f"K#{n}", f"PATCH - line {m['row']}: {change_text(m)}\n```diff\n@@ line {m['row']} @@\n"
                       f"-{m['line_new'].rstrip()}\n+{m['line_old'].rstrip()}\n```"))
        blocks.append((f"F#{n}", f"CHANGE: line {m['row']} only. PRESERVE: " + rng.choice(PRESERVE).format(**f)))
    body = "\n\n".join(f"[{tag}]\n{text}" if "\n" in text else f"[{tag}] {text}" for tag, text in blocks)
    tags = [t for t, _ in blocks]
    return body, [t for t in tags if not t.startswith("J#")], [t for t in tags if t.startswith("J#")]

# ---------- driver ----------


def pick_mutants(pool, k, rng):
    chosen, rows = [], set()
    for _ in range(k):
        by_cat = {}
        for m in pool:
            if m["row"] not in rows:
                by_cat.setdefault(CATEGORY[m["op"]], []).append(m)
        if not by_cat:
            return None
        cats = list(by_cat)
        cat = rng.choices(cats, [CATEGORY_WEIGHT[c] for c in cats])[0]
        # pick the operator first, so a common one (WRONG_VAR has the most sites) does not dominate
        op = rng.choice(sorted({x["op"] for x in by_cat[cat]}))
        m = rng.choice([x for x in by_cat[cat] if x["op"] == op])
        chosen.append(m)
        rows.add(m["row"])
    return chosen


def numbered(src: str) -> str:
    return "\n".join(f"{i:>4}  {l}" for i, l in enumerate(src.splitlines(), 1))


def bump(d, key, by=1):
    d[key] = d.get(key, 0) + by


def process_file(lang: str, path: Path, seed: int, stats: dict) -> list[dict]:
    src = path.read_text(encoding="utf-8")
    name = path.name
    a, b = run_program(lang, src, name), run_program(lang, src, name)
    if a.get("timeout") or a["phase"] != "run" or a["exit"] != 0 or a["stdout"] != b.get("stdout"):
        stats["skipped_files"].append(name)
        return []
    golden = a["stdout"]
    rng = random.Random(f"{seed}:{lang}:{name}")
    lines = src.splitlines(keepends=True)
    muts = gen_python(src, rng) if lang == "python" else gen_clike(lang, src, rng)
    for m in muts:
        bump(stats["generated"], m["op"])
    rng.shuffle(muts)
    # screen: operator-balanced within each category, up to MAX_SCREEN per file
    screen = []
    for cat, w in CATEGORY_WEIGHT.items():
        by_op = {}
        for m in muts:
            if CATEGORY[m["op"]] == cat:
                by_op.setdefault(m["op"], []).append(m)
        quota = int(MAX_SCREEN * w)
        while quota > 0 and any(by_op.values()):
            for op in sorted(by_op):
                if by_op[op] and quota > 0:
                    screen.append(by_op[op].pop())
                    quota -= 1
    with ThreadPoolExecutor(WORKERS) as ex:
        verdicts = list(ex.map(
            lambda m: judge(lang, name, run_program(lang, apply(lines, [m]), name), golden)["verdict"], screen))
    pool = [m for m, v in zip(screen, verdicts) if v != "ACCEPTED"]
    for m, v in zip(screen, verdicts):
        s = stats["screen"].setdefault(m["op"], [0, 0])
        s[0] += 1
        s[1] += v != "ACCEPTED"
    held = int(hashlib.sha1(f"{lang}/{path.stem}".encode()).hexdigest()[:8], 16) % 10 == 0
    plans, used = [], set()
    for idx in range(PER_FILE):
        k = rng.choices([c for c, _ in BUG_COUNTS], [w for _, w in BUG_COUNTS])[0]
        chosen = [] if k == 0 else pick_mutants(pool, k, rng)
        if chosen is None:
            bump(stats["dropped"], "not enough mutants")
            continue
        key = tuple(sorted((m["row"], m["line_new"]) for m in chosen))
        if key in used:
            bump(stats["dropped"], "duplicate")
            continue
        used.add(key)
        plans.append((idx, chosen, random.Random(f"{seed}:{lang}:{name}:{idx}")))
    with ThreadPoolExecutor(WORKERS) as ex:
        results = list(ex.map(lambda p: repair(lang, name, lines, p[1], golden), plans))
    items = []
    for (idx, chosen, irng), (steps, why) in zip(plans, results):
        if steps is None:
            bump(stats["dropped"], why)
            continue
        body, trainable, masked = build_trace(name, src, steps, irng)
        fixes = [m for _, m, _ in steps if m]
        answer = ("No change needed: the program runs and its output matches the expected output." if not fixes else
                  f"Fixed {len(fixes)} fault{'s' if len(fixes) > 1 else ''}:\n" +
                  "\n".join(f"- line {m['row']} in `{m['func']}`: {change_text(m)}" for m in fixes))
        items.append({
            "id": f"mh_{lang}_{path.stem}_{idx}", "source": f"{lang}/{name}", "lang": lang,
            "split": "held" if held else "train", "kind": "controlled_mutation", "routine_version": ROUTINE,
            "execution_grounded": True, "n_bugs": len(chosen),
            "bugs": [{k2: m[k2] for k2 in ("row", "op", "func", "old", "new")} for m in chosen],
            "prompt": irng.choice(PROMPTS) + f"\n\n`{name}`:\n```{FENCE[lang]}\n{numbered(apply(lines, chosen))}\n```",
            "trace": {"body": body, "loss_policy": {"trainable": trainable, "masked": masked,
                                                    "reason": "runner output is an environment observation"}},
            "final_answer": answer, "solution": src,
        })
    return items


def run_lang(lang: str, n_files: int | None, seed: int) -> None:
    files = sorted(p for p in (SRC_ROOT / lang).glob("*" + EXT[lang]) if p.name[:3].isdigit())
    if n_files:
        files = random.Random(seed).sample(files, min(n_files, len(files)))
    out = OUT_ROOT / lang
    out.mkdir(parents=True, exist_ok=True)
    stats = {"skipped_files": [], "generated": {}, "screen": {}, "dropped": {}}
    items = []
    for path in files:
        got = process_file(lang, path, seed, stats)
        items += got
        print(f"{lang}/{path.name}: {len(got)} items", flush=True)
    with (out / "items.jsonl").open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    stats["files"] = len(files)
    stats["items"] = len(items)
    stats["by_n_bugs"] = {n: sum(it["n_bugs"] == n for it in items) for n in range(5)}
    stats["by_op"] = {}
    for it in items:
        for bug in it["bugs"]:
            bump(stats["by_op"], bug["op"])
    stats["held_items"] = sum(it["split"] == "held" for it in items)
    (out / "report.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    samples = []
    for n in range(5):
        it = next((x for x in items if x["n_bugs"] == n), None)
        if it:
            head = "\n".join(it["prompt"].splitlines()[:6])
            samples.append(f"## {it['id']} ({n} bugs)\n\n{head}\n...\n\n### trace\n\n{it['trace']['body']}\n\n"
                           f"### answer\n\n{it['final_answer']}\n")
    (out / "samples.md").write_text("\n".join(samples), encoding="utf-8")
    print(lang, json.dumps({k: stats[k] for k in ("files", "items", "by_n_bugs", "dropped", "skipped_files", "held_items")},
                           ensure_ascii=False), flush=True)


def quiet_crash_dialogs() -> None:
    """A mutant can overflow the stack; Windows then pops a modal "System Error" box for the child
    (seen 2026-10-03 with C#). Child processes inherit the error mode, so set it once here."""
    if sys.platform == "win32":
        import ctypes
        SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SEM_NOOPENFILEERRORBOX = 0x0001, 0x0002, 0x8000
        ctypes.windll.kernel32.SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("langs", nargs="+", choices=list(EXT) + ["all"])
    ap.add_argument("--n-files", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-file", type=int, default=PER_FILE,
                    help="items per source file; draws are sequential, so a larger value is a superset")
    ap.add_argument("--version", default="v1",
                    help="v2 = raw/claude_code_v2 -> mutation_handcode_v2 (250-400 line files, 2026-10-03)")
    ap.add_argument("--src", type=Path, default=None,
                    help="source root (<src>/<lang>/NNN_*.ext) instead of raw/claude_code_<version>; "
                         "ext1 = work/ext_code_v1 (web-AI + teacher 'Golden' files, 2026-10-04)")
    args = ap.parse_args()
    globals()["PER_FILE"] = args.per_file
    globals()["SRC_ROOT"] = args.src or Path(f"D:/PQode/M2Data/raw/claude_code_{args.version}")
    globals()["OUT_ROOT"] = Path(f"D:/PQode/M2Data/mutation_handcode_{args.version}")
    quiet_crash_dialogs()
    for lang in (list(EXT) if "all" in args.langs else args.langs):
        run_lang(lang, args.n_files, args.seed)
    print("MUTATE_HANDCODE DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
