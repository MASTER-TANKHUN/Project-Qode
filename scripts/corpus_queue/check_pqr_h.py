"""Audit raw/pqr_h_v1 (PQR-H) before it goes anywhere near a corpus (user, 2026-10-03).

    python scripts/corpus_queue/check_pqr_h.py

Per file (easy/medium/hard; very_hard is not written yet):
  - re-run `solution` against every test, in a fresh subprocess (function: exec + asserts;
    stdin: feed input, compare lines with trailing whitespace stripped);
  - repair twins: the mutated candidate (first ```python block after [X#1]) must FAIL;
  - count duplicate tests;
  - the last code block of the trace must equal `solution`;
  - 13-gram / Thai-window overlap with the eval sets (decontam_anneal's index).
Trace boilerplate is measured across files: how many [G#1] CAUSE lines and [U] openings are shared.

Writes D:/PQode/M2Data/work/pqr_h_check/report.json + per_file.jsonl.
"""
from __future__ import annotations

import collections
import json
import re
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decontam_anneal as dc  # noqa: E402
import decontam_thai_exams as thai  # noqa: E402

RAW = Path("D:/PQode/M2Data/raw/pqr_h_v1")
OUT = Path("D:/PQode/M2Data/work/pqr_h_check")
TIERS = ("easy", "medium", "hard", "very_hard")
TIMEOUT = 30

FUNCTION_HARNESS = r"""
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
code = d["solution"] if sys.argv[2] == "solution" else open(sys.argv[2], encoding="utf-8").read()
ns = {"__name__": "pqr_check"}
try:
    exec(compile(code, "candidate", "exec"), ns)
except BaseException as e:
    print(json.dumps({"passed": 0, "total": len(d["tests"]), "error": "load: " + repr(e)[:200]})); sys.exit()
passed, first = 0, None
for i, t in enumerate(d["tests"]):
    try:
        exec(t, dict(ns)); passed += 1
    except BaseException as e:
        if first is None: first = f"{i}: {repr(e)[:200]}"
print(json.dumps({"passed": passed, "total": len(d["tests"]), "error": first}))
"""


def norm_out(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.replace("\r\n", "\n").rstrip().split("\n"))


def run_function(path: Path, code_path: str) -> dict:
    try:
        r = subprocess.run([sys.executable, "-c", FUNCTION_HARNESS, str(path), code_path],
                           capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT)
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:  # timeout or crash of the harness itself
        return {"passed": 0, "total": -1, "error": repr(e)[:200]}


def run_stdin(code: str, tests: list[dict]) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(code)
    passed, first = 0, None
    for i, t in enumerate(tests):
        try:
            r = subprocess.run([sys.executable, fh.name], input=t["input"], capture_output=True,
                               text=True, encoding="utf-8", timeout=TIMEOUT)
            ok = norm_out(r.stdout) == norm_out(t["output"])
        except Exception as e:
            ok, r = False, None
            first = first or f"{i}: {repr(e)[:200]}"
        if ok:
            passed += 1
        elif first is None:
            first = f"{i}: got {r.stdout[:80]!r} want {t['output'][:80]!r}" if r else first
    Path(fh.name).unlink()
    return {"passed": passed, "total": len(tests), "error": first}


_BLOCK = re.compile(r"```python\n(.*?)```", re.S)


def blocks(body: str) -> list[str]:
    return [b.strip() for b in _BLOCK.findall(body)]


def run(code: str, d: dict, path: Path) -> dict:
    if d["style"] == "stdin":
        return run_stdin(code, d["tests"])
    if code == d["solution"]:
        return run_function(path, "solution")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(code)
    try:
        return run_function(path, fh.name)
    finally:
        Path(fh.name).unlink()


def contamination(text: str) -> dict:
    w = dc.words(text)
    word_hits = [dc._GRAM_NAMES[g] for g in (dc._GRAMS.get(hash(tuple(w[i:i + dc.N])))
                                              for i in range(0, len(w) - dc.N + 1)) if g is not None]
    t = thai.norm(text)
    thai_hits = [x for x in (thai._WINDOWS.get(hash(t[i:i + thai.WIN]))
                             for i in range(0, len(t) - thai.WIN + 1, thai.STRIDE)
                             if len(set(t[i:i + thai.WIN])) >= dc.MIN_DISTINCT_CHARS) if x is not None]
    return {"word_hits": collections.Counter(word_hits), "thai_hits": len(thai_hits)}


def check(path_str: str) -> dict:
    path = Path(path_str)
    d = json.loads(path.read_text(encoding="utf-8"))
    body = d["trace"]["body"] if isinstance(d["trace"], dict) else str(d["trace"])
    tests = [json.dumps(t, sort_keys=True, ensure_ascii=False) for t in d["tests"]]
    res = {"file": f"{path.parent.name}/{path.name}", "id": d["id"], "tier": d["tier"], "style": d["style"],
           "lang": d["prompt_lang"], "kind": d.get("kind", "main"), "author_model": d.get("author_model"),
           "tests": len(tests), "unique_tests": len(set(tests)),
           "solution": run(d["solution"], d, path)}
    bs = blocks(body)
    res["trace_final_equals_solution"] = bool(bs) and bs[-1] == d["solution"].strip()
    if res["kind"] != "main":
        mutant = bs[0] if bs else ""
        res["mutant"] = run(mutant, d, path) if mutant else {"passed": 0, "total": 0, "error": "no X#1 block"}
        res["mutant_fails"] = bool(mutant) and res["mutant"]["passed"] < res["mutant"]["total"]
    c = contamination("\n".join((d["prompt"], d["solution"], body)))
    res["decontam_word_hits"] = dict(c["word_hits"])
    res["decontam_thai_hits"] = c["thai_hits"]
    cause = re.search(r"\[G#1\]\nCAUSE: (.*)", body)
    res["cause_line"] = cause.group(1) if cause else None
    res["u_line"] = body.split("\n", 1)[0]
    return res


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    files = [str(p) for t in TIERS for p in sorted((RAW / t).glob("*.json"))]
    with Pool(4, initializer=dc._init) as pool:
        rows = pool.map(check, files, chunksize=4)
    with (OUT / "per_file.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def count(pred) -> int:
        return sum(1 for r in rows if pred(r))

    repairs = [r for r in rows if r["kind"] != "main"]
    causes = collections.Counter(r["cause_line"] for r in repairs)
    report = {
        "files": len(rows),
        "by_tier_kind": collections.Counter(f"{r['tier']}/{r['kind']}" for r in rows),
        "author_model": collections.Counter(r["author_model"] for r in rows),
        "solution_all_pass": count(lambda r: r["solution"]["passed"] == r["solution"]["total"] > 0),
        "solution_failures": [(r["file"], r["solution"]) for r in rows
                              if not r["solution"]["passed"] == r["solution"]["total"] > 0],
        "repair_mutant_fails": sum(1 for r in repairs if r["mutant_fails"]),
        "repair_mutant_passes_anyway": [r["file"] for r in repairs if not r["mutant_fails"]],
        "trace_final_equals_solution": count(lambda r: r["trace_final_equals_solution"]),
        "files_with_duplicate_tests": count(lambda r: r["unique_tests"] < r["tests"]),
        "unique_tests_min_median": (min(r["unique_tests"] for r in rows),
                                    sorted(r["unique_tests"] for r in rows)[len(rows) // 2]),
        "decontam_flagged": [(r["file"], r["decontam_word_hits"], r["decontam_thai_hits"]) for r in rows
                             if r["decontam_word_hits"] or r["decontam_thai_hits"] >= thai.MIN_HITS],
        "repair_distinct_cause_lines": len(causes),
        "repair_top_cause_lines": causes.most_common(5),
        "distinct_u_lines": len({r["u_line"] for r in rows}),
    }
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
