#!/usr/bin/env python3
r"""Turn verified F1 KodCode tasks into the raw prompts that HE+ and MBPP+ are scored on (user, 2026-11-02).

The progress suite completes text with no chat template, so chat rows do not practise that task. This keeps the
shape only; the problems stay KodCode's and still go through decontam in build_sft_676m.py.

    humaneval_plus: typing import, def f(...), its docstring   -> the body of f
    mbpp_plus:      docstring holding the question and one assert -> the whole function

Rows that cannot be converted cleanly are skipped, not repaired. References are foreign code: this module only
parses them. Running them is left to --docker-check, inside the sandbox:

    python gym/raw_shapes.py --selftest
    docker run --rm --network none -v <repo>:/code:ro -v D:/PQode/M2Data/gym_v1:/gym:ro pqode-sandbox \
        python -u /code/gym/raw_shapes.py --docker-check /gym/F1_kodcode.jsonl --per-shape 300
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TYPING = ("List", "Dict", "Tuple", "Optional", "Any", "Set", "Union", "Callable", "Iterable", "Sequence")
MAX_ASSERT_CHARS = 200


def _top_level(tree: ast.Module, src: str) -> tuple[list[str], ast.FunctionDef | None, list[ast.stmt]]:
    """(import lines, the only def or None, other statements)."""
    imports, defs, other = [], [], []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(ast.get_source_segment(src, node))
        elif isinstance(node, ast.FunctionDef):
            defs.append(node)
        else:
            other.append(node)
    return imports, defs[0] if len(defs) == 1 else None, other


def _body_lines(src: str, fn: ast.FunctionDef) -> list[str]:
    """The function's body lines without its docstring, comments included."""
    lines = src.splitlines()
    first = fn.body[0]
    has_doc = isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
    if has_doc and len(fn.body) == 1:
        return []
    start = first.end_lineno if has_doc else fn.body[0].lineno - 1
    if not has_doc:  # comments between the signature and the first statement belong to the body
        while start > fn.lineno and lines[start - 1].lstrip().startswith("#"):
            start -= 1
    return lines[start:fn.end_lineno]


def to_he(prompt: str, reference: str) -> tuple[str, str] | None:
    try:
        tree = ast.parse(reference)
    except (SyntaxError, ValueError):
        return None
    imports, fn, other = _top_level(tree, reference)
    if fn is None or other or not re.search(rf"^def {re.escape(fn.name)}\b", prompt, re.M):
        return None
    body = _body_lines(reference, fn)
    if not body:
        return None
    text = prompt.rstrip()
    if not text.endswith('"""'):
        return None
    used = [t for t in TYPING if re.search(rf"\b{t}\b", text)]
    head = [i for i in imports if i.strip()]
    if used and not re.search(r"^from typing import", text, re.M):
        head.insert(0, f"from typing import {', '.join(used)}")
    if head:
        text = "\n".join(head) + "\n\n\n" + text
    return text + "\n", re.sub(r"\n{3,}", "\n\n", "\n".join(body).rstrip()) + "\n"


def _literal(node: ast.expr) -> bool:
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False


def first_assert(tests: list[str], names: set[str]) -> str | None:
    """The first assert that stands alone: name(literals...) == literal, on one short line."""
    for src in tests:
        try:
            tree = ast.parse(src)
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assert) or not isinstance(node.test, ast.Compare):
                continue
            t = node.test
            if len(t.ops) != 1 or not isinstance(t.ops[0], ast.Eq) or not isinstance(t.left, ast.Call):
                continue
            if not isinstance(t.left.func, ast.Name) or t.left.func.id not in names or t.left.keywords:
                continue
            if not all(_literal(a) for a in t.left.args) or not _literal(t.comparators[0]):
                continue
            text = ast.get_source_segment(src, node)
            if text and "\n" not in text and len(text) <= MAX_ASSERT_CHARS:
                return text
    return None


def to_mbpp(question: str, reference: str, tests: list[str]) -> tuple[str, str] | None:
    try:
        tree = ast.parse(reference)
    except (SyntaxError, ValueError):
        return None
    parts, names = [], set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            parts.append(ast.get_source_segment(reference, node))
        elif isinstance(node, ast.FunctionDef):
            names.add(node.name)
            first_line = (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1
            header = reference.splitlines()[first_line:node.body[0].lineno - 1]
            body = _body_lines(reference, node)
            if not body:
                return None
            if not header:  # one-line def: "def f(x): return x"
                return None
            parts.append("\n".join([*header[:_header_len(header, node)], *body]))
        else:
            return None
    check = first_assert(tests, names)
    if check is None or not parts:
        return None
    code = re.sub(r"\n{3,}", "\n\n", "\n\n".join(parts)).rstrip() + "\n"
    # these strings end a completion in the MBPP+ scorer, so a row holding one could never be produced whole
    if re.search(r'\n(assert|print|if __name__|"""|# )', "\n" + code):
        return None
    if '"""' in question:
        return None
    return f'"""\n{question.strip()}\n{check}\n"""\n', code


def _header_len(header: list[str], node: ast.FunctionDef) -> int:
    """Signature lines only: everything up to and including the line that ends the def statement."""
    end = 0
    depth = 0
    for i, line in enumerate(header):
        code = line.split("#")[0]
        depth += sum(code.count(c) for c in "([{") - sum(code.count(c) for c in ")]}")
        if depth <= 0 and code.rstrip().endswith(":"):
            end = i + 1
            break
    return end or len(header)


def convert(task: dict) -> tuple[str, str] | None:
    if task["bench_shape"] == "humaneval_plus":
        return to_he(task["prompt"], task["reference"])
    if task["bench_shape"] == "mbpp_plus":
        return to_mbpp(task["prompt"][-1]["content"], task["reference"], task["tests"]["hidden"])
    return None


def selftest() -> None:
    ref = 'import math\n\ndef f(x):\n    """Doc."""\n    # keep this\n    y = math.floor(x)\n\n\n    return y + 1\n'
    he = to_he('def f(x: float) -> Optional[int]:\n    """ Add.\n    >>> f(1)\n    2\n    """\n', ref)
    assert he is not None and he[0].startswith("import math\nfrom typing") is False
    assert he[0].startswith("from typing import Optional\nimport math\n\n\ndef f(x"), he[0]
    assert he[0].endswith('"""\n') and he[1] == "    # keep this\n    y = math.floor(x)\n\n    return y + 1\n", he[1]
    ns: dict = {}
    exec(he[0] + he[1] + "\nassert f(1.5) == 2\n", ns)  # own strings, not corpus code
    tests = ["\ndef t():\n    x = 1\n    assert f(x) == 2\n", "\n\ndef t2():\n    assert f(1) == 2\n"]
    assert first_assert(tests, {"f"}) == "assert f(1) == 2"
    m = to_mbpp("Add one.", ref, tests)
    assert m == ('"""\nAdd one.\nassert f(1) == 2\n"""\n',
                 "import math\n\ndef f(x):\n    # keep this\n    y = math.floor(x)\n\n    return y + 1\n"), m
    exec(m[0] + m[1] + "\nassert f(1.5) == 2\n", {})
    assert to_he('def g(x):\n    """ d """\n', ref) is None, "the def must match"
    assert to_he('def f(x):\n    """ d """\n', 'def f(x):\n    """Only a doc."""\n') is None
    assert to_mbpp("q", "def f(x):\n    return x\nprint(f(1))\n", ["assert f(1) == 1"]) is None
    assert to_mbpp("q", "def f(x):\n    return x\n", ["assert f(y) == 1"]) is None
    two = to_mbpp("q", "def g(x):\n    return x\n\n\n\ndef f(x):\n    return g(x)\n", ["assert f(1) == 1"])
    assert two is not None and "\n\n\n" not in two[1]
    exec(two[1], {})
    print("SELFTEST_OK")


def docker_check(path: str, per_shape: int) -> int:
    """Rebuild each program from prompt + completion and run the row's own tests. Docker only."""
    assert Path("/.dockerenv").exists(), "corpus code runs only in the sandbox"
    seen: dict[str, int] = {}
    stats: dict[str, dict[str, int]] = {}
    fails = []
    for line in open(path, encoding="utf-8"):
        t = json.loads(line)
        shape = t["bench_shape"]
        if t["split"] != "train" or shape not in ("humaneval_plus", "mbpp_plus"):
            continue
        seen[shape] = seen.get(shape, 0) + 1
        if seen[shape] % 300:  # spread over the file, which is ordered by subset
            continue
        st = stats.setdefault(shape, {"tried": 0, "converted": 0, "passed": 0})
        if st["tried"] >= per_shape:
            continue
        st["tried"] += 1
        got = convert(t)
        if got is None:
            continue
        st["converted"] += 1
        src = got[0] + got[1] + "\n" + "\n".join(t["tests"]["hidden"][:20]) + "\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(src)
        try:
            r = subprocess.run([sys.executable, f.name], capture_output=True, timeout=20, text=True)
            ok = r.returncode == 0
            err = r.stderr[-300:]
        except subprocess.TimeoutExpired:
            ok, err = False, "timeout"
        st["passed"] += ok
        if not ok and len(fails) < 15:
            fails.append({"id": t["task_id"], "shape": shape, "err": err})
        Path(f.name).unlink()
    print(json.dumps({"stats": stats, "fails": fails}, indent=1))
    print("DOCKER_CHECK_DONE", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--docker-check")
    ap.add_argument("--per-shape", type=int, default=300)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return 0
    if args.docker_check:
        return docker_check(args.docker_check, args.per_shape)
    ap.error("nothing to do")
    return 2


if __name__ == "__main__":
    sys.exit(main())
