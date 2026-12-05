"""Verifier registry + reward profiles (PQ_GYM_PLAN.md §3-§4).

``verify(task, answer)`` runs the verifier named in ``task["verifier"]["name"]`` and returns a verdict dict
with at least ``pass`` (bool). ``reward(task, verdict, terminated)`` maps it to a number with the gated
profile named in ``task["reward_spec"]``. Code runs in a subprocess with a timeout and a temp dir; the
runners are the ones the mutation sets were built and checked with (mutate_pqrh / mutate_handcode).
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "corpus_queue"))
from mutate_handcode import run_program  # noqa: E402
from mutate_pqrh import run_function, run_stdin  # noqa: E402

FENCE = re.compile(r"```[a-zA-Z0-9_+#-]*\n(.*?)```", re.S)


def extract_code(answer: str) -> str:
    """Last fenced block if any, else the raw text (completion mode)."""
    blocks = FENCE.findall(answer)
    return blocks[-1] if blocks else answer


def all_tests(task: dict) -> list:
    t = task.get("tests") or {}
    return [*t.get("public", []), *t.get("hidden", []), *t.get("property", [])]


def v_py_tests(task: dict, answer: str) -> dict:
    prefix = task["verifier"].get("args", {}).get("prefix", "")
    code = extract_code(answer) if task["prompt_mode"] == "chat" else prefix + answer
    r = run_function(code, all_tests(task))
    return {"pass": r["verdict"] == "ACCEPTED", **r}


def v_stdio_tests(task: dict, answer: str) -> dict:
    r = run_stdin(extract_code(answer), all_tests(task))
    return {"pass": r["verdict"] == "ACCEPTED", **r}


def crux_answer(answer: str) -> str | None:
    """The literal after '==' on the last assert line, or the whole (single-line) answer."""
    text = answer.strip().replace("[ANSWER]", "").replace("[/ANSWER]", "").strip()
    text = extract_code(text).strip() if "```" in text else text
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines:
        return None
    asserts = [l for l in lines if l.lstrip().startswith("assert ")]
    line = asserts[-1] if asserts else lines[-1]
    if line.lstrip().startswith("assert ") and "==" in line:
        line = line.split("==", 1)[1]
    line = line.strip()
    try:
        ast.parse(line, mode="eval")
    except SyntaxError:
        return None
    return line


def crux_input(answer: str, entry: str) -> str | None:
    """CRUX-I: the argument text inside the last 'entry(...)' call, or the bare argument list."""
    text = answer.strip().replace("[ANSWER]", "").replace("[/ANSWER]", "").strip()
    text = extract_code(text).strip() if "```" in text else text
    calls = re.findall(rf"\b{re.escape(entry)}\((.*)\)", text)
    args = calls[-1] if calls else text.splitlines()[-1] if text else ""
    if "==" in args:
        args = args.split("==", 1)[0].rstrip().removesuffix(")")
    try:
        ast.parse(f"({args},)", mode="eval")
    except SyntaxError:
        return None
    return args


def v_exec_match(task: dict, answer: str) -> dict:
    a = task["verifier"]["args"]
    entry = a["entry"]
    if a["mode"] == "output":
        lit = crux_answer(answer)
        if lit is None:
            return {"pass": False, "verdict": "UNPARSEABLE"}
        test = f"assert {entry}({a['input']}) == {lit}"
    else:
        args = crux_input(answer, entry)
        if args is None:
            return {"pass": False, "verdict": "UNPARSEABLE"}
        test = f"assert {entry}({args}) == {a['output']}"
    r = run_function(a["code"], [test])
    return {"pass": r["verdict"] == "ACCEPTED", **r}


def v_multi_lang(task: dict, answer: str) -> dict:
    a = task["verifier"]["args"]
    res = run_program(a["code_lang"], extract_code(answer), a.get("name", "Main"))
    if res["timeout"]:
        return {"pass": False, "verdict": "TIMEOUT"}
    if res["phase"] == "build" or res["exit"] != 0:
        return {"pass": False, "verdict": "BUILD_OR_RUNTIME_ERROR", "error": (res["stderr"] or res["stdout"])[-300:]}
    norm = lambda s: "\n".join(l.rstrip() for l in s.replace("\r\n", "\n").rstrip().split("\n"))  # noqa: E731
    ok = norm(res["stdout"]) == norm(a["expected_stdout"])
    return {"pass": ok, "verdict": "ACCEPTED" if ok else "WRONG_OUTPUT"}


# ---------- math (F6) ----------
BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
ANSWER_LINE = re.compile(r"(?:answer|คำตอบ)\s*(?:is|คือ)?\s*[:：]?\s*\**\s*([^\n*]+)", re.I)
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


def to_number(text: str) -> float | None:
    t = text.strip().replace("\\$", "").replace("$", "").replace(" ", "")
    m = re.fullmatch(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", t)
    if m:
        return int(m.group(1)) / int(m.group(2))
    nums = NUM.findall(t)
    if len(nums) != 1:
        return None
    n = nums[0].replace(",", "")
    try:
        if "/" in n:
            a, b = n.split("/")
            return int(a) / int(b)
        return float(n)
    except (ValueError, ZeroDivisionError):
        return None


def final_answer(answer: str) -> str | None:
    """Last \\boxed{}, else the last 'Answer:' line, else the last number in the text."""
    boxed = BOXED.findall(answer)
    if boxed:
        return boxed[-1]
    lines = ANSWER_LINE.findall(answer)
    if lines:
        return lines[-1]
    nums = NUM.findall(answer)
    return nums[-1] if nums else None


def norm_expr(s: str) -> str:
    return re.sub(r"\s+|\\left|\\right|\\!|\\,|\$", "", s).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")


def v_math_answer(task: dict, answer: str) -> dict:
    got = final_answer(answer)
    if got is None:
        return {"pass": False, "verdict": "UNPARSEABLE"}
    gold = task["verifier"]["args"]["answer"]
    g, a = to_number(gold), to_number(got)
    if g is not None and a is not None:
        ok = abs(g - a) <= 1e-6 * max(1.0, abs(g)) or abs(g - a) <= 0.005 and task["verifier"]["args"].get("money")
    else:
        ok = norm_expr(got) == norm_expr(gold)
    return {"pass": bool(ok), "verdict": "ACCEPTED" if ok else "WRONG_ANSWER", "got": got[:80]}


# ---------- logic (F8): exact match of a normalised answer ----------
def norm_words(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s,]", " ", s.lower()).split())


def v_logic_exact(task: dict, answer: str) -> dict:
    a = task["verifier"]["args"]
    got = final_answer(answer) if a.get("numeric") else None
    text = answer.strip()
    m = re.search(r"(?:answer|คำตอบ)\s*(?:is|คือ)?\s*[:：]\s*(.+)", text, re.I)
    cand = norm_words(got if got is not None else (m.group(1) if m else text.splitlines()[-1] if text else ""))
    if a.get("set"):  # an unordered set of names
        ok = sorted(x.strip() for x in cand.replace(" and ", ",").replace(" และ ", ",").split(",") if x.strip()) == sorted(a["set"])
    else:
        ok = cand == norm_words(a["answer"])
    return {"pass": ok, "verdict": "ACCEPTED" if ok else "WRONG_ANSWER", "got": cand[:80]}


# ---------- instruction following (F9): every constraint must hold ----------
def _words(t: str) -> int:
    return len(re.findall(r"\w+", t))


IF_CHECKS: dict[str, Callable[[str, dict], bool]] = {
    "min_words": lambda t, a: _words(t) >= a["n"],
    "max_words": lambda t, a: _words(t) <= a["n"],
    "paragraphs": lambda t, a: len([p for p in re.split(r"\n\s*\*\*\*\s*\n", t.strip()) if p.strip()]) == a["n"],
    "bullets": lambda t, a: len(re.findall(r"^\s*[*-] ", t, re.M)) == a["n"],
    "include_keywords": lambda t, a: all(k.lower() in t.lower() for k in a["words"]),
    "exclude_word": lambda t, a: re.search(rf"\b{re.escape(a['word'])}\b", t, re.I) is None,
    "keyword_count": lambda t, a: len(re.findall(rf"\b{re.escape(a['word'])}\b", t, re.I)) >= a["n"],
    "lowercase": lambda t, a: t == t.lower() and any(c.isalpha() for c in t),
    "uppercase": lambda t, a: t == t.upper() and any(c.isalpha() for c in t),
    "no_commas": lambda t, a: "," not in t,
    "end_phrase": lambda t, a: t.strip().endswith(a["phrase"]),
    "start_phrase": lambda t, a: t.strip().startswith(a["phrase"]),
    "title": lambda t, a: re.search(r"<<[^<>\n]+>>", t) is not None,
    "postscript": lambda t, a: re.search(rf"^\s*{re.escape(a['marker'])}", t, re.M) is not None,
    "highlights": lambda t, a: len(re.findall(r"\*[^*\n]+\*", t)) >= a["n"],
    "placeholders": lambda t, a: len(re.findall(r"\[[^\[\]\n]+\]", t)) >= a["n"],
    "json": lambda t, a: _is_json(t),
    "quoted": lambda t, a: len(t.strip()) > 1 and t.strip()[0] == '"' and t.strip()[-1] == '"',
    "language_th": lambda t, a: len(re.findall(r"[\u0e00-\u0e7f]", t)) > 0.5 * max(1, len(re.findall(r"[^\W\d_]", t))),
    "language_en": lambda t, a: re.search(r"[\u0e00-\u0e7f]", t) is None and _words(t) > 0,
    "sections": lambda t, a: len(re.findall(rf"^{re.escape(a['marker'])} \d+", t, re.M)) == a["n"],
}


def _is_json(t: str) -> bool:
    import json
    s = t.strip()
    if s.startswith("```"):
        s = extract_code(s).strip()
    try:
        json.loads(s)
        return True
    except ValueError:
        return False


def v_if_constraints(task: dict, answer: str) -> dict:
    results = [IF_CHECKS[c["id"]](answer, c) for c in task["verifier"]["args"]["constraints"]]
    ok = all(results)
    return {"pass": ok, "verdict": "ACCEPTED" if ok else "CONSTRAINT_FAILED", "per_constraint": results}


# ---------- tool calls (F10) ----------
TOOL_CALL_RE = re.compile(r"<\|?tool_call\|?>\s*(\{.*\})", re.S)


def parse_tool_call(answer: str) -> dict | None | str:
    """The first tool call as a dict, None when the answer makes no call, 'BAD' when the call is not valid JSON."""
    import json
    m = TOOL_CALL_RE.search(answer)
    if not m:
        return None
    raw = m.group(1)
    for end in range(len(raw), 0, -1):  # trailing text after the JSON object
        if raw[end - 1] == "}":
            try:
                call = json.loads(raw[:end])
                return call if isinstance(call, dict) and "name" in call else "BAD"
            except ValueError:
                continue
    return "BAD"


def _calc(expr: str) -> float | None:
    if not re.fullmatch(r"[\d\s.+\-*/()%^]+", expr or ""):
        return None
    try:
        return float(eval(expr.replace("^", "**"), {"__builtins__": {}}, {}))  # digits and operators only
    except Exception:  # noqa: BLE001
        return None


def v_tool_call(task: dict, answer: str) -> dict:
    a = task["verifier"]["args"]
    call = parse_tool_call(answer)
    if call == "BAD":
        return {"pass": False, "verdict": "UNPARSEABLE"}
    if a["expect"] is None:
        ok = call is None
        return {"pass": ok, "verdict": "ACCEPTED" if ok else "CALLED_WHEN_NONE_NEEDED"}
    if call is None:
        return {"pass": False, "verdict": "NO_CALL"}
    if call["name"] != a["expect"]:
        return {"pass": False, "verdict": "WRONG_TOOL"}
    args = call.get("arguments") or {}
    if a["expect"] == "calculator":
        v = _calc(str(args.get("expression", "")))
        ok = v is not None and abs(v - a["value"]) <= 1e-6 * max(1.0, abs(a["value"]))
    elif a["expect"] == "web_search":
        q = str(args.get("query", "")).lower()
        ok = all(k.lower() in q for k in a["keywords"])
    elif a["expect"] == "ask_user":
        ok = len(str(args.get("question", "")).strip()) >= 5
    else:
        ok = True
    return {"pass": ok, "verdict": "ACCEPTED" if ok else "WRONG_ARGS", "partial": 0.2}


REGISTRY: dict[str, Callable[[dict, str], dict]] = {
    "py_tests": v_py_tests,
    "stdio_tests": v_stdio_tests,
    "exec_match": v_exec_match,
    "multi_lang": v_multi_lang,
    "math_answer": v_math_answer,
    "logic_exact": v_logic_exact,
    "if_constraints": v_if_constraints,
    "tool_call": v_tool_call,
}


def verify(task: dict, answer: str) -> dict:
    return REGISTRY[task["verifier"]["name"]](task, answer)


# ---------- reward profiles (§4): gated on the outcome, never on length ----------
NON_TERMINATING = -0.5

PROFILES: dict[str, dict[str, float]] = {
    "code": {"pass": 1.0, "fail": 0.0, "violation": -0.5},
    "exec": {"pass": 1.0, "fail": 0.0, "violation": -0.2},   # unparseable prediction
    "math": {"pass": 1.0, "fail": 0.0, "violation": -0.2},
    "mcq": {"pass": 1.0, "fail": 0.0, "violation": -0.2},
    "if": {"pass": 1.0, "fail": 0.0, "violation": 0.0},
    "tool": {"pass": 1.0, "fail": 0.0, "violation": 0.0},
    "long": {"pass": 1.0, "fail": 0.0, "violation": 0.0},
}
VIOLATIONS = {"UNPARSEABLE", "SANDBOX_VIOLATION"}


def reward(task: dict, verdict: dict, terminated: bool = True) -> float:
    """Non-terminating answers (no EOS, loop, max tokens) always get NON_TERMINATING, which is below every
    outcome of every profile, so looping is never safer than answering."""
    if not terminated:
        return NON_TERMINATING
    p = PROFILES[task["reward_spec"]]
    if verdict.get("verdict") in VIOLATIONS:
        return p["violation"]
    if task["reward_spec"] == "tool" and verdict.get("verdict") == "WRONG_ARGS":
        return 0.2  # right function, wrong arguments (§4)
    return p["pass"] if verdict["pass"] else p["fail"]
