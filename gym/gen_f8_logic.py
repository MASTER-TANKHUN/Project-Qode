#!/usr/bin/env python3
r"""PQ-Gym F8 logic puzzles (ZebraLogic / BBH shape), generated and solved by brute force (user, 2026-10-03).

Three generators, each puzzle checked to have exactly ONE solution before it is kept:
* zebra   -- N houses x K attributes, clues added until unique, then redundant clues removed.
* order   -- who is k-th tallest/oldest/...: pairwise comparisons whose closure fixes one total order.
* knights -- knights always tell the truth, knaves always lie; find the knights.
EN and TH (~30%). The answer is one name/value (or a set of names), after "Answer:" / "คำตอบ:".

    python -m gym.gen_f8_logic [--n 6000]
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.schema import GYM_OUT, make_task, write_tasks  # noqa: E402
from gym.verifiers import verify  # noqa: E402

NAMES = {"en": ["Alice", "Ben", "Chloe", "David", "Emma", "Frank", "Grace", "Henry"],
         "th": ["มานี", "มานะ", "ปิติ", "ชูใจ", "วีระ", "ดวงใจ", "สมชาย", "สมหญิง"]}
ATTRS = {
    "color": {"en": ["red", "green", "blue", "white", "yellow"], "th": ["แดง", "เขียว", "น้ำเงิน", "ขาว", "เหลือง"],
              "q": {"en": "What color is the house of {n}?", "th": "บ้านของ{n}สีอะไร"}},
    "pet": {"en": ["cat", "dog", "bird", "fish", "rabbit"], "th": ["แมว", "หมา", "นก", "ปลา", "กระต่าย"],
            "q": {"en": "Which pet does {n} keep?", "th": "{n}เลี้ยงสัตว์อะไร"}},
    "drink": {"en": ["tea", "coffee", "milk", "juice", "water"], "th": ["ชา", "กาแฟ", "นม", "น้ำผลไม้", "น้ำเปล่า"],
              "q": {"en": "What does {n} drink?", "th": "{n}ดื่มอะไร"}},
    "job": {"en": ["teacher", "doctor", "chef", "pilot", "farmer"], "th": ["ครู", "หมอ", "เชฟ", "นักบิน", "ชาวนา"],
            "q": {"en": "What is the job of {n}?", "th": "{n}ทำอาชีพอะไร"}},
}
END = {"en": "Think it through, then end with \"Answer: <answer>\".",
       "th": "คิดให้ครบ แล้วตอบท้ายด้วย \"คำตอบ: <คำตอบ>\""}
ANS = {"en": "Answer", "th": "คำตอบ"}


# ---------------- zebra ----------------
def zebra(rng: random.Random, lang: str):
    # brute force checks (n!)^(k+1) grids per call, so keep it under ~15k: 3x3, 4x2, 5x1
    n = rng.choice([3, 4, 4, 5])
    k = {3: rng.choice([1, 2, 3]), 4: rng.choice([1, 2]), 5: 1}[n]
    names = rng.sample(NAMES[lang], n)
    attrs = rng.sample(sorted(ATTRS), k)
    vals = {a: rng.sample(ATTRS[a][lang], n) for a in attrs}
    # solution: house i holds person perm[0][i], and attribute values perm[a][i]
    sol = {"name": rng.sample(names, n), **{a: rng.sample(vals[a], n) for a in attrs}}
    cats = ["name", *attrs]
    th = lang == "th"

    def pos(assign, cat, v):
        return assign[cat].index(v)

    def clue_ok(c, assign):
        kind = c[0]
        if kind == "at":
            return pos(assign, c[1], c[2]) == c[3]
        if kind == "notat":
            return pos(assign, c[1], c[2]) != c[3]
        if kind == "same":
            return pos(assign, c[1], c[2]) == pos(assign, c[3], c[4])
        if kind == "left":
            return pos(assign, c[1], c[2]) + 1 == pos(assign, c[3], c[4])
        if kind == "next":
            return abs(pos(assign, c[1], c[2]) - pos(assign, c[3], c[4])) == 1
        return False

    def random_clue():
        kind = rng.choice(["at", "notat", "same", "same", "left", "next"])
        c1, c2 = rng.choice(cats), rng.choice(cats)
        i, j = rng.randrange(n), rng.randrange(n)
        v1, v2 = sol[c1][i], sol[c2][j]
        if kind == "at":
            return ("at", c1, v1, i)
        if kind == "notat":
            other = rng.choice([x for x in range(n) if x != i])
            return ("notat", c1, v1, other)
        if kind == "same":
            if c1 == c2:
                return None
            return ("same", c1, v1, c2, sol[c2][i])
        if kind == "left":
            if i + 1 >= n:
                return None
            return ("left", c1, v1, c2, sol[c2][i + 1]) if (c1, v1) != (c2, sol[c2][i + 1]) else None
        if abs(i - j) != 1:
            return None
        return ("next", c1, v1, c2, v2)

    def solutions(clues, limit=2):
        out = []
        perms = {c: list(itertools.permutations(sol[c])) for c in cats}
        for combo in itertools.product(*(perms[c] for c in cats)):
            assign = dict(zip(cats, combo))
            if all(clue_ok(c, assign) for c in clues):
                out.append(assign)
                if len(out) >= limit:
                    break
        return out

    clues = []
    for _ in range(60):
        c = random_clue()
        if c is None or c in clues:
            continue
        clues.append(c)
        if len(clues) >= n and len(solutions(clues)) == 1:
            break
    else:
        return None
    if len(solutions(clues)) != 1:
        return None
    for c in list(clues):  # drop clues that are not needed
        rest = [x for x in clues if x != c]
        if len(solutions(rest)) == 1:
            clues = rest

    def says(c):
        def ref(cat, v):
            if cat == "name":
                return v
            if th:
                return {"color": f"คนที่อยู่บ้านสี{v}", "pet": f"คนที่เลี้ยง{v}", "drink": f"คนที่ดื่ม{v}", "job": f"คนที่เป็น{v}"}[cat]
            return {"color": f"the person in the {v} house", "pet": f"the {v} owner", "drink": f"the person who drinks {v}",
                    "job": f"the {v}"}[cat]
        kind = c[0]
        if kind == "at":
            return f"{ref(c[1], c[2])} อยู่บ้านหลังที่ {c[3] + 1}" if th else f"{ref(c[1], c[2]).capitalize()} lives in house {c[3] + 1}."
        if kind == "notat":
            return f"{ref(c[1], c[2])} ไม่ได้อยู่บ้านหลังที่ {c[3] + 1}" if th else f"{ref(c[1], c[2]).capitalize()} does not live in house {c[3] + 1}."
        if kind == "same":
            return f"{ref(c[1], c[2])} คือ{ref(c[3], c[4])}" if th else f"{ref(c[1], c[2]).capitalize()} is {ref(c[3], c[4])}."
        if kind == "left":
            return (f"{ref(c[1], c[2])} อยู่ติดทางซ้ายของ{ref(c[3], c[4])}" if th else
                    f"{ref(c[1], c[2]).capitalize()} lives directly left of {ref(c[3], c[4])}.")
        return f"{ref(c[1], c[2])} อยู่บ้านติดกับ{ref(c[3], c[4])}" if th else f"{ref(c[1], c[2]).capitalize()} lives next to {ref(c[3], c[4])}."

    if th:
        intro = f"มีบ้าน {n} หลังเรียงจากซ้ายไปขวา (หลังที่ 1 ถึง {n}) แต่ละหลังมีคนอยู่หนึ่งคน คือ {', '.join(names)}"
        for a in attrs:
            intro += f"\nแต่ละคน{ {'color': 'อยู่บ้านสี', 'pet': 'เลี้ยง', 'drink': 'ดื่ม', 'job': 'เป็น'}[a] }ต่างกัน: {', '.join(vals[a])}"
    else:
        intro = f"There are {n} houses in a row, numbered 1 to {n} from left to right. One person lives in each: {', '.join(names)}."
        for a in attrs:
            intro += f"\nEach has a different {a}: {', '.join(vals[a])}."
    qa = rng.choice(attrs)
    who = rng.choice(names)
    i = sol["name"].index(who)
    answer = sol[qa][i]
    question = ATTRS[qa]["q"][lang].format(n=who)
    grid = "\n".join(f"{'บ้าน' if th else 'House'} {h + 1}: " + ", ".join(sol[c][h] for c in cats) for h in range(n))
    prompt = intro + "\n\n" + "\n".join(f"{j}. {says(c)}" for j, c in enumerate(clues, 1)) + f"\n\n{question}\n{END[lang]}"
    return prompt, f"{grid}\n\n{ANS[lang]}: {answer}", {"answer": answer}, f"zebra/n{n}k{k}", len(clues)


# ---------------- ordering ----------------
ORDER = {"en": [("taller", "tallest"), ("older", "oldest"), ("faster", "fastest"), ("heavier", "heaviest")],
         "th": [("สูงกว่า", "สูง"), ("อายุมากกว่า", "อายุมาก"), ("วิ่งเร็วกว่า", "วิ่งเร็ว"), ("หนักกว่า", "หนัก")]}
ORD_TH = ["ที่สุด", "เป็นอันดับ 2", "เป็นอันดับ 3", "เป็นอันดับ 4", "เป็นอันดับ 5", "เป็นอันดับ 6"]
ORD_EN = ["", "2nd ", "3rd ", "4th ", "5th ", "6th "]


def order(rng: random.Random, lang: str):
    n = rng.randint(4, 6)
    people = rng.sample(NAMES[lang], n)  # people[0] is the "most"
    comp, sup = rng.choice(ORDER[lang])
    pairs = {(people[i], people[i + 1]) for i in range(n - 1)}
    extra = [(people[i], people[j]) for i in range(n) for j in range(i + 2, n)]
    rng.shuffle(extra)
    facts = list(pairs) + extra[:rng.randint(0, 3)]
    # hide one chain link that the extras already imply? keep it simple: chain links are always given
    rng.shuffle(facts)
    k = rng.randrange(n)
    th = lang == "th"
    lines = [f"{a} {comp} {b}" if th else f"{a} is {comp} than {b}." for a, b in facts]
    q = (f"ใคร{sup}{ORD_TH[k]}" if th else f"Who is the {ORD_EN[k]}{sup}?")
    prompt = ("ข้อมูล:\n" if th else "Facts:\n") + "\n".join(lines) + f"\n\n{q}\n{END[lang]}"
    ref = (" > ".join(people)) + f"\n\n{ANS[lang]}: {people[k]}"
    return prompt, ref, {"answer": people[k]}, f"order/n{n}", len(facts)


# ---------------- knights and knaves ----------------
def knights(rng: random.Random, lang: str):
    n = rng.randint(2, 4)
    people = rng.sample(NAMES[lang], n)
    th = lang == "th"
    for _ in range(200):
        stmts = []
        for p in people:
            kind = rng.choice(["is", "same", "diff", "atleast", "exactly"])
            others = [q for q in people if q != p]
            q = rng.choice(others)
            role = rng.choice([True, False])
            stmts.append((p, kind, q, role))

        def holds(s, assign):
            p, kind, q, role = s
            if kind == "is":
                return assign[q] == role
            if kind == "same":
                return assign[p] == assign[q]
            if kind == "diff":
                return assign[p] != assign[q]
            if kind == "atleast":
                return not all(assign.values())
            return sum(assign.values()) == 1

        sols = []
        for bits in itertools.product([True, False], repeat=n):
            assign = dict(zip(people, bits))
            if all(holds(s, assign) == assign[s[0]] for s in stmts):
                sols.append(assign)
        if len(sols) == 1 and any(sols[0].values()):
            break
    else:
        return None
    sol = sols[0]
    kn = sorted(p for p in people if sol[p])

    def say(s):
        p, kind, q, role = s
        if th:
            r = "อัศวิน" if role else "คนโกหก"
            body = {"is": f"{q} เป็น{r}", "same": f"ฉันกับ{q} เป็นพวกเดียวกัน", "diff": f"ฉันกับ{q} เป็นคนละพวกกัน",
                    "atleast": "พวกเรามีคนโกหกอย่างน้อยหนึ่งคน", "exactly": "พวกเรามีอัศวินเพียงคนเดียว"}[kind]
            return f"{p} พูดว่า \"{body}\""
        r = "a knight" if role else "a knave"
        body = {"is": f"{q} is {r}.", "same": f"{q} and I are the same kind.", "diff": f"{q} and I are different kinds.",
                "atleast": "At least one of us is a knave.", "exactly": "Exactly one of us is a knight."}[kind]
        return f"{p} says: \"{body}\""

    intro = (f"บนเกาะนี้ อัศวินพูดความจริงเสมอ และคนโกหกพูดเท็จเสมอ มี {n} คน: {', '.join(people)}" if th else
             f"On this island, knights always tell the truth and knaves always lie. You meet {n} people: {', '.join(people)}.")
    q = "ใครบ้างเป็นอัศวิน (ตอบชื่อคั่นด้วยจุลภาค)" if th else "Who are the knights? (names separated by commas)"
    prompt = intro + "\n" + "\n".join(say(s) for s in stmts) + f"\n\n{q}\n{END[lang]}"
    ref = "\n".join(f"{p}: {('อัศวิน' if sol[p] else 'คนโกหก') if th else ('knight' if sol[p] else 'knave')}" for p in people)
    from gym.verifiers import norm_words
    return prompt, ref + f"\n\n{ANS[lang]}: {', '.join(kn)}", {"set": sorted(norm_words(x) for x in kn)}, f"knights/n{n}", n


GENS = {"zebra": zebra, "order": order, "knights": knights}
SHAPE = {"zebra": "zebralogic", "order": "bbh_ordering", "knights": "bbh_knights"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000, help="puzzles per generator")
    args = ap.parse_args()
    tasks, failed = [], 0
    for gname, gen in GENS.items():
        rng = random.Random(f"f8:{gname}")
        made, tries = 0, 0
        while made < args.n and tries < args.n * 5:
            tries += 1
            lang = "th" if rng.random() < 0.3 else "en"
            out = gen(rng, lang)
            if out is None:
                continue
            prompt, ref, vargs, template, size = out
            t = make_task(task_id=f"f8-{gname}-{made}", family="F8", bench_shape=SHAPE[gname], lang=lang,
                          prompt=[{"role": "user", "content": prompt}], prompt_mode="chat", reference=ref,
                          verifier={"name": "logic_exact", "args": vargs}, reward_spec="mcq",
                          group=f"{gname}/{template}/{made % 40}", tags=[f"gen:{gname}", f"size:{size}"],
                          generator={"family": f"gen_{gname}_v1", "template": template, "seed": f"f8:{gname}"},
                          provenance={"source": "gen_f8_logic.py"})
            if not verify(t, ref)["pass"]:
                failed += 1
                continue
            tasks.append(t)
            made += 1
    counts = write_tasks("F8_logic", tasks)
    report = {"tasks": len(tasks), "selfcheck_failed": failed, "counts": counts}
    (GYM_OUT / "report_f8.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))
    print("GYM F8 DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
