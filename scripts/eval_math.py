#!/usr/bin/env python3
r"""Base-model math benchmarks: GSM8K 8-shot CoT (Wei et al.) and MATH-500 4-shot (Minerva), greedy.

    python scripts/eval_math.py --selftest
    python scripts/eval_math.py <checkpoint> <label> [--limit N]
    python scripts/eval_math.py --hf <Hugging Face model dir> <label> [--limit N]

Nothing generated is executed; answers are compared as strings/numbers. Scores are appended to
results/progress/math.jsonl (only for full runs), raw outputs go to work/math/<label>/<set>.jsonl.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

ROOT = Path("D:/PQode/M2Data")
GSM_MAX_NEW, MATH_MAX_NEW = 256, 400

GSM_SHOTS = [
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
     "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6."),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
     "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39."),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
     "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8."),
    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
     "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The answer is 9."),
    ("There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
     "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29."),
    ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
     "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33."),
    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
     "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8."),
]

MATH_SHOTS = [
    ("Find the domain of the expression  $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.",
     "The expressions inside each square root must be non-negative. Therefore, $x-2 \\ge 0$, so $x\\ge2$, and $5 - x \\ge 0$, so $x \\le 5$. Also, the denominator cannot be equal to zero, so $5-x>0$, which gives $x<5$. Therefore, the domain of the expression is $\\boxed{[2,5)}$.\nFinal Answer: The final answer is $[2,5)$. I hope it is correct."),
    ("If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12,$ then find $\\det (\\mathbf{A} \\mathbf{B}).$",
     "We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = \\boxed{24}.$\nFinal Answer: The final answer is $24$. I hope it is correct."),
    ("Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?",
     "If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2\\cdot 12\\cdot20=480$ pounds of weight.  If he lifts two 15-pound weights instead for $n$ times, he will lift a total of $2\\cdot15\\cdot n=30n$ pounds of weight.  Equating this to 480 pounds, we can solve for $n$:\n\\begin{align*}\n30n&=480\\\n\\Rightarrow\\qquad n&=480/30=\\boxed{16}\n\\end{align*}\nFinal Answer: The final answer is $16$. I hope it is correct."),
    ("If the system of equations\n\n\\begin{align*}\n6x-4y&=a,\\\n6y-9x &=b.\n\\end{align*}has a solution $(x, y)$ where $x$ and $y$ are both nonzero,\nfind $\\frac{a}{b},$ assuming $b$ is nonzero.",
     "If we multiply the first equation by $-\\frac{3}{2}$, we obtain\n\n$$6y-9x=-\\frac{3}{2}a.$$Since we also know that $6y-9x=b$, we have\n\n$$-\\frac{3}{2}a=b\\Rightarrow\\frac{a}{b}=\\boxed{-\\frac{2}{3}}.$$\nFinal Answer: The final answer is $-\\frac{2}{3}$. I hope it is correct."),
]

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
# Minerva appendix D.
_SUBS = [("an ", ""), ("a ", ""), (".$", "$"), ("\\$", ""), (r"\ ", ""), (" ", ""), ("mbox", "text"),
         (",\\text{and}", ","), ("\\text{and}", ","), ("\\text{m}", "\\text{}")]
_REMOVED = ["square", "ways", "integers", "dollars", "mph", "inches", "ft", "hours", "km", "units", "\\ldots", "sue",
            "points", "feet", "minutes", "digits", "cents", "degrees", "cm", "gm", "pounds", "meters", "meals", "edges",
            "students", "childrentickets", "multiples", "\\text{s}", "\\text{.}", "\\text{\ns}", "\\text{}^2",
            "\\text{}^3", "\\text{\n}", "\\text{}", r"\mathrm{th}", r"^\circ", r"^{\circ}", r"\;", r",\!", "{,}", '"',
            "\\dots"]


def normalize_math(s: str) -> str:
    s = s.split("=")[-1]
    for a, b in _SUBS:
        s = s.replace(a, b)
    for r in _REMOVED:
        s = s.replace(r, "")
    s = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", s)
    s = re.sub(r"(\\text\{)(.*?)(\})", "\\2", s)
    s = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", s)
    s = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", s)
    s = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", s)
    s = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", s)
    s = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", s)
    s = s.replace("$", "").replace("dfrac", "frac").replace("tfrac", "frac")
    if s.replace(",", "").isdigit():
        s = s.replace(",", "")
    return s.strip()


def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    start = i + len("\\boxed{")
    depth = 1
    for j in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[start:j]
    return None


def extract_math(text: str) -> str | None:
    m = re.search(r"final answer is (.*?)(?:\. I hope|\n|$)", text, re.I)
    return m.group(1) if m else last_boxed(text)


def math_correct(text: str, gold: str) -> bool:
    got = extract_math(text)
    return got is not None and normalize_math(got) == normalize_math(gold)


def _num(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def extract_gsm(text: str) -> float | None:
    m = re.search(r"answer is[^\d-]*(-?\d[\d,]*(?:\.\d+)?)", text)
    found = [m.group(1)] if m else _NUM.findall(text)
    return _num(found[-1]) if found else None


def gsm_correct(text: str, answer_field: str) -> bool:
    got = extract_gsm(text)
    return got is not None and got == _num(answer_field.split("####")[-1].strip())


def load_gsm() -> list[dict]:
    rows = pq.read_table(ROOT / "eval_reserve/openai__gsm8k/main/test-00000-of-00001.parquet").to_pylist()
    return [{"problem": r["question"], "gold": r["answer"]} for r in rows]


def load_math() -> list[dict]:
    rows = [json.loads(l) for l in (ROOT / "eval_reserve/math_reasoning/math500_test.jsonl").open(encoding="utf-8")]
    return [{"problem": r["problem"], "gold": r["answer"], "id": r["unique_id"], "level": r["level"]} for r in rows]


def gsm_prompt(q: str) -> str:
    return "".join(f"Q: {a}\nA: {b}\n\n" for a, b in GSM_SHOTS) + f"Q: {q}\nA:"


def math_prompt(q: str) -> str:
    return "".join(f"Problem:\n{a}\n\nSolution:\n{b}\n\n" for a, b in MATH_SHOTS) + f"Problem:\n{q}\n\nSolution:\n"


def selftest() -> None:
    assert gsm_correct(" 2 + 2 = 4. The answer is 1,200.", "x\n#### 1200")
    assert gsm_correct("so we get 7 then 18", "#### 18")
    assert not gsm_correct("The answer is 18. Later 3", "#### 3")
    assert not gsm_correct("no digits", "#### 3")
    assert math_correct("x\nFinal Answer: The final answer is $\\dfrac{1}{2}$. I hope it is correct.", "\\frac{1}{2}")
    assert math_correct("so $\\boxed{\\frac{3}{4}}$", "\\frac34")
    assert math_correct("Final Answer: The final answer is $1,000$. I hope", "1000")
    assert math_correct("Final Answer: The final answer is $x=5$. I hope", "5")
    assert not math_correct("Final Answer: The final answer is $6$. I hope", "5")
    assert not math_correct("no answer here", "5")
    assert last_boxed("\\boxed{\\frac{1}{2}} x") == "\\frac{1}{2}"
    for shots, make, rows in ((GSM_SHOTS, gsm_prompt, load_gsm()), (MATH_SHOTS, math_prompt, load_math())):
        test = {r["problem"].strip() for r in rows}
        assert not any(a.strip() in test for a, _ in shots), "exemplar is a test item"
        assert make("Z").endswith(("Z\nA:", "Z\n\nSolution:\n"))
    assert len(load_gsm()) == 1319 and len(load_math()) == 500
    print("SELFTEST_OK")


def run(model, label: str, name: str, rows: list[dict], prompt, correct, max_new: int, stops: list[str]) -> float:
    from eval.progress_suite import greedy_complete

    out = ROOT / "work/math" / label.replace("/", "__") / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    hit = 0
    with out.open("w", encoding="utf-8") as fh:
        for i, r in enumerate(rows):
            text = greedy_complete(model, prompt(r["problem"]), "cuda", max_new, stops)
            ok = bool(correct(text, r["gold"]))
            hit += ok
            fh.write(json.dumps({"i": i, "ok": ok, "output": text, **r}, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 50 == 49 or i + 1 == len(rows):
                print(f"[{time.strftime('%H:%M:%S')}] {name} {i + 1}/{len(rows)} hit {hit}", flush=True)
    return 100 * hit / len(rows)


def main() -> int:
    args = sys.argv[1:]
    if args == ["--selftest"]:
        selftest()
        return 0
    limit = None
    if "--limit" in args:
        k = args.index("--limit")
        limit = int(args[k + 1])
        del args[k:k + 2]
    use_hf = args[0] == "--hf"
    if use_hf:
        args = args[1:]
    ck, label = Path(args[0]), args[1]
    from run_benchmarks import load_hf, load_pqode, resolve_checkpoint

    model = load_hf(ck, "cuda") if use_hf else load_pqode(resolve_checkpoint(ck), "cuda")
    gsm, mth = load_gsm()[:limit], load_math()[:limit]
    m = {
        "gsm8k_8shot": run(model, label, "gsm8k", gsm, gsm_prompt, gsm_correct, GSM_MAX_NEW, ["\nQ:", "\n\n"]),
        "math500_4shot": run(model, label, "math500", mth, math_prompt, math_correct, MATH_MAX_NEW, ["\nProblem:", "I hope it is correct"]),
    }
    print(label, m, f"n={len(gsm)}/{len(mth)} chance~0", flush=True)
    if limit is None:
        with (REPO / "results/progress/math.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "source": str(ck), "metrics": m, "n": {"gsm8k": len(gsm), "math500": len(mth)},
                                 "note": f"greedy, GSM {GSM_MAX_NEW} tok, MATH {MATH_MAX_NEW} tok ({time.strftime('%Y-%m-%d')})"}) + "\n")
    print("MATH_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
