#!/usr/bin/env python3
r"""DeepMind mathematics_dataset (answers only) -> worked solutions written by our solvers (job J37).

P676M_PLAN §5b step 3(b). The set ships question/answer pairs with no working.
For ten modules this script writes the working itself:

* Euclid's algorithm for gcd / lcm;
* a = q·b + r for remainders;
* trial division for primality and prime factors;
* term-by-term power rule for derivatives;
* substitution term by term for polynomial evaluation;
* collect-and-isolate for linear equations, elimination for 2×2 systems;
* factoring for polynomial roots.

Each solution is kept only if our own final answer equals the dataset's answer,
so the two serve as independent checks on each other.

Only ``train-easy`` and ``train-medium`` are used (Apache-2.0). The dataset's
``interpolate`` / ``extrapolate`` splits are its test sets and are never
extracted (see scratchpad extract script and ``raw/math_open/deepmind``).

Up to ``--per-file`` problems are sampled from each module file. The output is
half plain Problem/Solution/Answer documents and half chat layout (working
inside <think>). The J37 component must list ``anneal_render.SPECIALS`` under
``special_tokens``.

    python scripts/corpus_queue/gen_deepmind_worked.py --per-file 300 --dry-run --preview 4
    python scripts/corpus_queue/gen_deepmind_worked.py --per-file 3000
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import string
import sys
from pathlib import Path
from typing import Callable

import sympy as sp
import zstandard as zstd
from sympy.parsing.sympy_parser import parse_expr

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import OUT, RECEIPTS, hash64, now_utc  # noqa: E402
from train.anneal_render import render_chat  # noqa: E402

SRC = Path(r"D:\PQode\M2Data\raw\math_open\deepmind")
JOB, NAME = "J37", "deepmind_worked"
TIER = 4
SEED = 20261003
SYMBOLS = {c: sp.Symbol(c) for c in string.ascii_letters}


def P(text: str) -> sp.Expr:
    """Parse with every letter a plain symbol (E, I, S, N, O, Q are special in sympy)."""
    return parse_expr(text, local_dict=SYMBOLS, evaluate=True)


def show(expr: sp.Expr | int) -> str:
    return str(expr).replace("**", "^")


Solved = tuple[list[str], str]   # (steps, our final answer)

# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

INTS = re.compile(r"-?\d+")


def euclid_steps(a: int, b: int) -> tuple[list[str], int]:
    steps, x, y = [], max(a, b), min(a, b)
    while y:
        q, r = divmod(x, y)
        steps.append(f"{x} = {q} × {y} + {r}")
        x, y = y, r
    return steps, x


def solve_gcd(q: str) -> Solved:
    a, b = map(int, INTS.findall(q)[-2:])
    steps, g = euclid_steps(a, b)
    return ["Use Euclid's algorithm:"] + steps + [f"The last non-zero remainder is {g}."], str(g)


FRACTION_DEN = re.compile(r"-?\d+/(\d+)")


def solve_lcm(q: str) -> Solved:
    # "common denominator of -79/12 and 23/30" is an lcm of the denominators
    dens = FRACTION_DEN.findall(q)
    a, b = map(int, dens[-2:] if len(dens) >= 2 else INTS.findall(q)[-2:])
    steps, g = euclid_steps(a, b)
    lcm = a * b // g
    return (["First find gcd(%d, %d) with Euclid's algorithm:" % (a, b)] + steps
            + [f"gcd = {g}, so lcm = {a} × {b} ÷ {g} = {lcm}."]), str(lcm)


def solve_div_remainder(q: str) -> Solved:
    a, b = map(int, INTS.findall(q)[-2:])
    quot, rem = divmod(a, b)
    return [f"{a} ÷ {b} = {quot} remainder {a - quot * b}, since {b} × {quot} = {b * quot}.",
            f"{a} − {b * quot} = {rem}."], str(rem)


def smallest_factor(n: int) -> int | None:
    if n % 2 == 0:
        return 2
    for d in range(3, math.isqrt(n) + 1, 2):
        if n % d == 0:
            return d
    return None


def solve_is_prime(q: str) -> Solved:
    n = int(INTS.findall(q)[-1])
    asks_composite = "composite" in q
    d = smallest_factor(n) if n > 1 else None
    if n < 2:
        steps, prime = [f"{n} is less than 2, so it is not prime (and not composite)."], False
    elif d is None or d == n:
        steps, prime = [f"√{n} ≈ {math.isqrt(n)}. No prime up to {math.isqrt(n)} divides {n}.",
                        f"So {n} is prime."], True
    else:
        steps, prime = [f"Trial division: {n} ÷ {d} = {n // d} exactly, so {n} = {d} × {n // d}.",
                        f"So {n} is composite."], False
    answer = (not prime and n > 1) if asks_composite else prime
    return steps, str(answer)


def solve_prime_factors(q: str) -> Solved:
    n = int(INTS.findall(q)[-1])
    steps, m, found = [], n, []
    while m > 1:
        d = smallest_factor(m) or m
        if m // d > 1:
            steps.append(f"{m} = {d} × {m // d}")
        found.append(d)
        m //= d
    primes = sorted(set(found))
    if not steps:
        steps = [f"No prime up to √{n} ≈ {math.isqrt(n)} divides {n}, so {n} is itself prime."]
    else:
        steps.append(f"So {n} = " + " × ".join(map(str, found)) + ".")
    return steps, ", ".join(map(str, primes))


# ---------------------------------------------------------------------------
# Algebra and calculus
# ---------------------------------------------------------------------------

LINEAR_1D = re.compile(r"Solve (.+) = (.+) for (\w)\.$")
LINEAR_2D = re.compile(r"Solve (.+) = (.+), (.+) = (.+) for (\w)\.$")


def solve_linear_1d(q: str) -> Solved:
    lhs, rhs, var = LINEAR_1D.match(q).groups()
    v = SYMBOLS[var]
    expr = sp.expand(P(lhs) - P(rhs))
    a, b = expr.coeff(v, 1), expr.subs(v, 0)
    root = sp.Rational(-b, a)
    return [f"Move everything to one side: ({lhs}) − ({rhs}) = 0.",
            f"Collect terms: {show(a)}·{var} + ({show(b)}) = 0.",
            f"{show(a)}·{var} = {show(-b)}, so {var} = {show(-b)} / {show(a)} = {show(root)}."], show(root)


def standard_form(lhs: str, rhs: str, x: sp.Symbol, y: sp.Symbol) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    expr = sp.expand(P(lhs) - P(rhs))
    a, b = expr.coeff(x, 1), expr.coeff(y, 1)
    c = -expr.subs({x: 0, y: 0})
    return a, b, c


def solve_linear_2d(q: str) -> Solved:
    l1, r1, l2, r2, var = LINEAR_2D.match(q).groups()
    names = sorted(s.name for s in (P(l1) - P(r1) + P(l2) - P(r2)).free_symbols)
    x = SYMBOLS[var]
    y = SYMBOLS[next(n for n in names if n != var)]
    a1, b1, c1 = standard_form(l1, r1, x, y)
    a2, b2, c2 = standard_form(l2, r2, x, y)
    det = a1 * b2 - a2 * b1
    xv = sp.Rational(c1 * b2 - c2 * b1, det)
    yv = sp.Rational(a1 * c2 - a2 * c1, det)
    return [f"Write both in the form A·{var} + B·{y} = C:",
            f"(1) {show(a1)}·{var} + {show(b1)}·{y} = {show(c1)}",
            f"(2) {show(a2)}·{var} + {show(b2)}·{y} = {show(c2)}",
            f"Eliminate {y}: (1)×{show(b2)} − (2)×{show(b1)} gives {show(det)}·{var} = {show(c1 * b2 - c2 * b1)}.",
            f"{var} = {show(xv)}. (Then {y} = {show(yv)}; check in (1): "
            f"{show(a1 * xv + b1 * yv)} = {show(c1)}.)"], show(xv)


ORDINALS = {"first": 1, "second": 2, "third": 3}
DIFF_VAR = re.compile(r"(?:with respect to|wrt) (\w)")
DIFF_EXPR = re.compile(r"(?:Differentiate|derivative of) (.+?)(?: (?:with respect to|wrt) \w)?[.?]$")


def solve_differentiate(q: str) -> Solved:
    order = next((v for k, v in ORDINALS.items() if k in q), 1)
    expr = P(DIFF_EXPR.search(q).group(1))
    var_match = DIFF_VAR.search(q)
    if var_match:
        v = SYMBOLS[var_match.group(1)]
    else:
        free = sorted(expr.free_symbols, key=lambda s: s.name)
        if len(free) != 1:
            raise ValueError("ambiguous variable")
        v = free[0]
    steps = []
    current = expr
    for k in range(1, order + 1):
        parts = [f"d/d{v}[{show(t)}] = {show(sp.diff(t, v))}" for t in sp.Add.make_args(current)]
        current = sp.expand(sp.diff(current, v))
        label = "Derivative" if order == 1 else f"Derivative {k}"
        steps.append(f"{label}, term by term with the power rule: " + "; ".join(parts) + f". Result: {show(current)}.")
    return steps, str(current)


EVAL = re.compile(r"Let (\w)\((\w)\) = (.+)\. (?:Give|Determine|What is|Calculate|Calculate the value of|Find|"
                  r"What is the value of)? ?\1\((-?\d+)\)\??\.?$")


def solve_evaluate(q: str) -> Solved:
    fname, var, body, val = EVAL.match(q).groups()
    v, k = SYMBOLS[var], int(val)
    terms = sp.Add.make_args(sp.expand(P(body)))
    values = [t.subs(v, k) for t in terms]
    total = sum(values)
    parts = " + ".join(f"({show(t)} → {show(x)})" for t, x in zip(terms, values))
    return [f"Substitute {var} = {k} into each term: {parts}.",
            f"Add: {' + '.join(f'({show(x)})' for x in values)} = {show(total)}."], str(total)


ROOTS = re.compile(r"(?:Solve|Find \w such that|Determine \w so that|Suppose) (.+) = 0(?: for (\w))?\.$")


def solve_roots(q: str) -> Solved:
    if q.startswith("Factor "):
        expr = P(q[len("Factor "):].rstrip("."))
        factored = sp.factor(expr)
        return [f"Take out common factors and factor what is left: {show(expr)} = {show(factored)}."], str(factored)
    m = ROOTS.match(q)
    expr = P(m.group(1))
    v = SYMBOLS[m.group(2)] if m.group(2) else sorted(expr.free_symbols, key=lambda s: s.name)[0]
    factored = sp.factor(expr)
    roots = sorted(set(sp.solve(sp.Eq(expr, 0), v)), key=lambda r: float(r))
    return [f"Factor: {show(expr)} = {show(factored)} = 0.",
            f"A product is 0 when one factor is 0, so {v} = " + ", ".join(show(r) for r in roots) + "."], \
        ", ".join(str(r) for r in roots)


SOLVERS: dict[str, Callable[[str], Solved]] = {
    "numbers__gcd": solve_gcd, "numbers__lcm": solve_lcm, "numbers__div_remainder": solve_div_remainder,
    "numbers__is_prime": solve_is_prime, "numbers__list_prime_factors": solve_prime_factors,
    "algebra__linear_1d": solve_linear_1d, "algebra__linear_2d": solve_linear_2d,
    "calculus__differentiate": solve_differentiate, "polynomials__evaluate": solve_evaluate,
    "algebra__polynomial_roots": solve_roots,
}


def same_answer(ours: str, theirs: str) -> bool:
    if ours.replace(" ", "") == theirs.replace(" ", ""):
        return True
    try:
        a = [P(x) for x in ours.split(",")]
        b = [P(x) for x in theirs.split(",")]
        return len(a) == len(b) and all(sp.simplify(x - y) == 0 for x, y in zip(a, b))
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def read_pairs(path: Path) -> list[tuple[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return list(zip(lines[0::2], lines[1::2]))


def render(module: str, question: str, steps: list[str], answer: str, key: int) -> str:
    if key % 2 == 0:
        working = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
        return f"Problem:\n{question}\n\nSolution:\n{working}\n\nAnswer: {answer}\n"
    return render_chat([{"role": "user", "content": question},
                        {"role": "assistant", "thinking": " ".join(steps),
                         "content": f"The answer is **{answer}**."}], effort="medium")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-file", type=int, default=3000)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preview", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(SEED)
    stats: collections.Counter[str] = collections.Counter()
    rows: list[dict] = []
    for path in sorted(SRC.glob("train-*/*.txt")):
        module, split = path.stem, path.parent.name
        solver = SOLVERS[module]
        pairs = read_pairs(path)
        # Oversample, because unparsed or disagreeing items are dropped.
        for question, answer in rng.sample(pairs, min(len(pairs), args.per_file * 2)):
            if stats[f"kept:{module}:{split}"] >= args.per_file:
                break
            try:
                steps, ours = solver(question)
            except Exception:  # noqa: BLE001 -- an unparsed question is skipped, not guessed
                stats[f"unparsed:{module}"] += 1
                continue
            if not same_answer(ours, answer):
                stats[f"disagrees:{module}"] += 1
                continue
            stats[f"kept:{module}:{split}"] += 1
            key = hash64(question)
            rows.append({"text": render(module, question, steps, answer, key), "src": JOB, "domain": "math",
                         "lang": "en", "q": TIER, "module": module, "split": split, "answer": answer})
        print(f"{module} {split}: kept {stats[f'kept:{module}:{split}']}", flush=True)

    for row in rows[: args.preview]:
        print("=" * 60)
        print(row["text"])
    n_bytes = sum(len(r["text"].encode("utf-8")) for r in rows)
    summary = {"job": JOB, "status": "PASS", "source": str(SRC), "docs_emitted": len(rows), "text_bytes": n_bytes,
               "per_file": args.per_file, "stats": dict(sorted(stats.items())), "dry_run": args.dry_run,
               "licence": "Apache-2.0 (google-deepmind/mathematics_dataset)", "finished_utc": now_utc()}
    if not args.dry_run:
        out_dir = OUT / JOB
        out_dir.mkdir(parents=True, exist_ok=True)
        base = out_dir / NAME
        hashes, tiers = bytearray(), bytearray()
        with base.with_suffix(".jsonl.zst").open("wb") as fh, zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
            for row in rows:
                w.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                hashes += hash64(row["text"]).to_bytes(8, "big")
                tiers.append(TIER)
        base.with_suffix(".h64").write_bytes(bytes(hashes))
        base.with_suffix(".q8").write_bytes(bytes(tiers))
        summary.update({"documents_on_disk": len(rows), "files_on_disk": 1,
                        "quality_tier_histogram": {str(TIER): len(rows)}})
        (RECEIPTS / f"{JOB}.extract.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
