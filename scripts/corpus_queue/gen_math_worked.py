#!/usr/bin/env python3
r"""Generate Thai/English math word problems with worked solutions (anneal converter 3a).

P676M_PLAN §5b step 3(a): J03 is web pages, not problem -> solution pairs, so worked
math for the anneal is generated locally. Every family draws its numbers from a seeded
RNG, writes the steps from those numbers, and is then checked by a *second*,
independent computation (enumeration, a loop, or another formula). An item whose two
answers disagree is dropped and counted, so a template bug shows up in the receipt
instead of in the corpus.

The same records serve PQ-Gym F6 later: ``answer_value`` is the canonical answer
(an integer, a decimal string, or a fraction "a/b").

Outputs:
    work/MATH_GEN_V1/problems.jsonl          one record per problem (both uses)
    extracted/J34/math_worked.jsonl.zst      anneal documents (+ .h64/.q8), with --emit-anneal

Anneal documents are half plain ("Problem / Solution / Answer" in the item's language)
and half chat (English steps inside <think>, a short answer in the user's language).
The chat rows contain special-token spellings, so the J34 component must list
``anneal_render.SPECIALS`` under ``special_tokens``.

    python scripts/corpus_queue/gen_math_worked.py --n 2000 --preview 3
    python scripts/corpus_queue/gen_math_worked.py --n 100000 --emit-anneal
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import random
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import OUT, RECEIPTS, hash64, now_utc  # noqa: E402
from train.anneal_render import render_chat  # noqa: E402

WORK = Path(r"D:\PQode\M2Data\work\MATH_GEN_V1")
JOB, NAME = "J34", "math_worked"
TIER = 4
TH_SHARE = 0.4

NAMES_EN = ["Anna", "Ben", "Carlos", "Dara", "Emma", "Farid", "Grace", "Hiro", "Ines", "Jon", "Kemi", "Leo", "Mina", "Nora"]
NAMES_TH = ["สมชาย", "มาลี", "วิชัย", "นภา", "ต้น", "แพรว", "กานต์", "ภพ", "ฟ้า", "บอส", "น้ำ", "ปิ่น", "เจมส์", "ข้าวหอม"]
ITEMS = [("shirt", "เสื้อ"), ("pair of shoes", "รองเท้า"), ("rice cooker", "หม้อหุงข้าว"), ("backpack", "กระเป๋าเป้"),
         ("desk lamp", "โคมไฟตั้งโต๊ะ"), ("electric fan", "พัดลม"), ("headphone set", "หูฟัง"), ("watch", "นาฬิกา")]
PAIRS = [(("pen", "pens"), "ปากกา", ("notebook", "notebooks"), "สมุด"),
         (("mango", "mangoes"), "มะม่วง", ("orange", "oranges"), "ส้ม"),
         (("coffee", "coffees"), "กาแฟ", ("sandwich", "sandwiches"), "แซนด์วิช"),
         (("ruler", "rulers"), "ไม้บรรทัด", ("eraser", "erasers"), "ยางลบ")]


@dataclass
class Problem:
    family: str
    q_en: str
    q_th: str
    steps_en: list[str]
    steps_th: list[str]
    answer_en: str
    answer_th: str
    value: Fraction                      # main computation
    check: Fraction                      # independent computation; must equal value
    difficulty: int = 1
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Number formatting
# ---------------------------------------------------------------------------


def num(x: Fraction | int | float, places: int = 2) -> str:
    """Integers with thousands separators; other values rounded to ``places``."""
    x = Fraction(x)
    if x.denominator == 1:
        return f"{x.numerator:,}"
    return f"{float(x):,.{places}f}"


def canon(x: Fraction) -> str:
    """Canonical answer_value: int, else a 2-decimal string (money/measures)."""
    return str(x.numerator) if x.denominator == 1 else f"{float(x):.2f}"


def hhmm(minutes: int) -> str:
    minutes %= 24 * 60
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def dur_en(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    return " ".join(p for p in (f"{h} h" if h else "", f"{m} min" if m else "") if p) or "0 min"


def dur_th(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    return " ".join(p for p in (f"{h} ชั่วโมง" if h else "", f"{m} นาที" if m else "") if p) or "0 นาที"


# ---------------------------------------------------------------------------
# Families. Each returns a Problem or None (rejected draw; the caller redraws).
# ---------------------------------------------------------------------------


def discount_chain(rng: random.Random) -> Problem:
    item_en, item_th = rng.choice(ITEMS)
    price = rng.randrange(20, 501) * 10
    d1, d2 = rng.choice([10, 15, 20, 25, 30]), rng.choice([5, 10, 15, 20])
    after1 = Fraction(price * (100 - d1), 100)
    after2 = after1 * Fraction(100 - d2, 100)
    single = Fraction(price) * Fraction(100 - d1, 100) * Fraction(100 - d2, 100)
    total_off = 100 - (100 - d1) * (100 - d2) / 100
    return Problem(
        "discount_chain",
        f"A {item_en} costs {num(price)} baht. The shop takes {d1}% off, then gives an extra {d2}% off the reduced "
        f"price. How much do you pay?",
        f"{item_th}ราคา {num(price)} บาท ร้านลดราคา {d1}% แล้วลดเพิ่มอีก {d2}% จากราคาที่ลดแล้ว ต้องจ่ายเท่าไร",
        [f"After {d1}% off: {num(price)} × {100 - d1}/100 = {num(after1)} baht.",
         f"The extra {d2}% is taken from {num(after1)}: {num(after1)} × {100 - d2}/100 = {num(after2)} baht.",
         f"Note this is {total_off:g}% off in total, not {d1 + d2}%."],
        [f"ลด {d1}% ครั้งแรก: {num(price)} × {100 - d1}/100 = {num(after1)} บาท",
         f"ลดอีก {d2}% จาก {num(after1)}: {num(after1)} × {100 - d2}/100 = {num(after2)} บาท",
         f"รวมแล้วลดไป {total_off:g}% ไม่ใช่ {d1 + d2}%"],
        f"{num(after2)} baht", f"{num(after2)} บาท", after2, single, difficulty=1)


def vat_reverse(rng: random.Random) -> Problem:
    base = rng.randrange(5, 400) * 100
    total = Fraction(base * 107, 100)
    vat = total - base
    back = total / Fraction(107, 100)
    return Problem(
        "vat_reverse",
        f"A receipt shows a total of {num(total)} baht, and this already includes 7% VAT. What was the price before "
        f"VAT, and how much is the VAT?",
        f"ใบเสร็จระบุยอดรวม {num(total)} บาท ซึ่งรวมภาษีมูลค่าเพิ่ม 7% แล้ว ราคาก่อน VAT เท่าไร และ VAT เป็นเงินเท่าไร",
        [f"The total is the price × 1.07, so price = {num(total)} ÷ 1.07 = {num(back)} baht.",
         f"VAT = {num(total)} − {num(back)} = {num(vat)} baht.",
         f"Check: {num(back)} × 0.07 = {num(Fraction(base) * Fraction(7, 100))}."],
        [f"ยอดรวม = ราคา × 1.07 ดังนั้น ราคา = {num(total)} ÷ 1.07 = {num(back)} บาท",
         f"VAT = {num(total)} − {num(back)} = {num(vat)} บาท",
         f"ตรวจ: {num(back)} × 0.07 = {num(Fraction(base) * Fraction(7, 100))}"],
        f"{num(back)} baht before VAT; VAT {num(vat)} baht", f"ราคาก่อน VAT {num(back)} บาท, VAT {num(vat)} บาท",
        back, Fraction(base), difficulty=2, extra={"vat": canon(vat)})


def recipe_scale(rng: random.Random) -> Problem | None:
    serves = rng.choice([2, 3, 4, 5, 6, 8])
    target = rng.choice([s for s in (2, 3, 4, 6, 9, 10, 12, 15, 20) if s != serves])
    grams = rng.randrange(4, 60) * 25
    need = Fraction(grams * target, serves)
    if need.denominator != 1:
        return None
    per = Fraction(grams, serves)
    ingredient_en, ingredient_th = rng.choice([("flour", "แป้ง"), ("sugar", "น้ำตาล"), ("rice", "ข้าว"), ("pork", "หมู"), ("noodles", "เส้น")])
    return Problem(
        "recipe_scale",
        f"A recipe for {serves} people uses {grams} g of {ingredient_en}. How much {ingredient_en} is needed for {target} people?",
        f"สูตรอาหารสำหรับ {serves} คน ใช้{ingredient_th} {grams} กรัม ถ้าทำให้ {target} คน ต้องใช้{ingredient_th}กี่กรัม",
        [f"Per person: {grams} ÷ {serves} = {num(per)} g.",
         f"For {target} people: {num(per)} × {target} = {num(need)} g."],
        [f"ต่อคน: {grams} ÷ {serves} = {num(per)} กรัม",
         f"สำหรับ {target} คน: {num(per)} × {target} = {num(need)} กรัม"],
        f"{num(need)} g", f"{num(need)} กรัม", need, Fraction(grams) * Fraction(target, serves), difficulty=1)


def trip_arrival(rng: random.Random) -> Problem | None:
    speed = rng.choice([40, 48, 50, 60, 72, 75, 80, 90, 100])
    minutes = rng.randrange(6, 60) * 5
    dist = Fraction(speed * minutes, 60)
    if dist.denominator != 1:
        return None
    stop = rng.choice([0, 10, 15, 20, 30, 45])
    depart = rng.randrange(5 * 12, 20 * 12) * 5
    arrive = depart + minutes + stop
    by_loop = depart + sum(1 for _ in range(minutes)) + stop   # minute-by-minute count
    stop_en = f" It stops for {stop} minutes on the way." if stop else ""
    stop_th = f" ระหว่างทางแวะพัก {stop} นาที" if stop else ""
    return Problem(
        "trip_arrival",
        f"A bus leaves at {hhmm(depart)} and travels {num(dist)} km at an average of {speed} km/h.{stop_en} "
        f"What time does it arrive?",
        f"รถโดยสารออกเวลา {hhmm(depart)} น. วิ่งระยะทาง {num(dist)} กม. ด้วยความเร็วเฉลี่ย {speed} กม./ชม.{stop_th} "
        f"จะถึงปลายทางกี่โมง",
        [f"Driving time = {num(dist)} ÷ {speed} h = {minutes} min = {dur_en(minutes)}."]
        + ([f"Add the {stop}-minute stop: {minutes} + {stop} = {minutes + stop} min."] if stop else [])
        + [f"{hhmm(depart)} + {dur_en(minutes + stop)} = {hhmm(arrive)}."],
        [f"เวลาขับ = {num(dist)} ÷ {speed} ชม. = {minutes} นาที = {dur_th(minutes)}"]
        + ([f"บวกเวลาพัก {stop} นาที: {minutes} + {stop} = {minutes + stop} นาที"] if stop else [])
        + [f"{hhmm(depart)} + {dur_th(minutes + stop)} = {hhmm(arrive)} น."],
        hhmm(arrive), f"{hhmm(arrive)} น.", Fraction(arrive), Fraction(by_loop), difficulty=2,
        extra={"answer_text": hhmm(arrive)})


def work_together(rng: random.Random) -> Problem | None:
    a, b = rng.sample([2, 3, 4, 5, 6, 8, 10, 12], 2)
    together = Fraction(a * b, a + b)
    minutes = together * 60
    if minutes.denominator != 1:
        return None
    rate_sum = Fraction(1, a) + Fraction(1, b)
    m = int(minutes)
    name1, name2 = rng.sample(NAMES_EN, 2)
    th1, th2 = rng.sample(NAMES_TH, 2)
    return Problem(
        "work_together",
        f"{name1} can paint a fence alone in {a} hours, and {name2} can do it alone in {b} hours. "
        f"How long does it take if they work together?",
        f"{th1}ทาสีรั้วคนเดียวเสร็จใน {a} ชั่วโมง ส่วน{th2}ทำคนเดียวเสร็จใน {b} ชั่วโมง ถ้าช่วยกันทำจะเสร็จในเวลาเท่าไร",
        [f"Per hour, {name1} does 1/{a} of the fence and {name2} does 1/{b}.",
         f"Together: 1/{a} + 1/{b} = {rate_sum.numerator}/{rate_sum.denominator} of the fence per hour.",
         f"Time = {rate_sum.denominator}/{rate_sum.numerator} h = {m} min = {dur_en(m)}."],
        [f"ใน 1 ชั่วโมง {th1}ทำได้ 1/{a} ของรั้ว และ{th2}ทำได้ 1/{b}",
         f"ช่วยกัน: 1/{a} + 1/{b} = {rate_sum.numerator}/{rate_sum.denominator} ของรั้วต่อชั่วโมง",
         f"เวลา = {rate_sum.denominator}/{rate_sum.numerator} ชม. = {m} นาที = {dur_th(m)}"],
        dur_en(m), dur_th(m), minutes, 60 / rate_sum, difficulty=2)


def compound_interest(rng: random.Random) -> Problem:
    principal = rng.randrange(10, 200) * 1000
    rate = rng.choice([1, 1.5, 2, 2.5, 3, 4, 5])
    years = rng.randrange(2, 7)
    r = Fraction(rate).limit_denominator(10) / 100
    value = principal * (1 + r) ** years
    loop = Fraction(principal)
    lines_en, lines_th = [], []
    for y in range(1, years + 1):
        loop = loop * (1 + r)
        lines_en.append(f"End of year {y}: {num(loop)}")
        lines_th.append(f"สิ้นปีที่ {y}: {num(loop)}")
    return Problem(
        "compound_interest",
        f"You deposit {num(principal)} baht at {rate:g}% interest per year, compounded yearly. How much is in the "
        f"account after {years} years (before tax)?",
        f"ฝากเงิน {num(principal)} บาท ดอกเบี้ย {rate:g}% ต่อปี ทบต้นทุกปี ครบ {years} ปีจะมีเงินเท่าไร (ยังไม่หักภาษี)",
        [f"Each year the balance is multiplied by {1 + float(r):g}."] + lines_en
        + [f"Same as {num(principal)} × {1 + float(r):g}^{years} = {num(value)} baht."],
        [f"ทุกปียอดเงินคูณด้วย {1 + float(r):g}"] + lines_th
        + [f"เท่ากับ {num(principal)} × {1 + float(r):g}^{years} = {num(value)} บาท"],
        f"{num(value)} baht", f"{num(value)} บาท", value, loop, difficulty=2)


def two_item_prices(rng: random.Random) -> Problem | None:
    (a_en, a_pl), a_th, (b_en, b_pl), b_th = rng.choice(PAIRS)
    p, q = rng.randrange(5, 60), rng.randrange(5, 60)
    a1, b1, a2, b2 = (rng.randrange(1, 6) for _ in range(4))
    det = a1 * b2 - a2 * b1
    if det == 0:
        return None
    t1, t2 = a1 * p + b1 * q, a2 * p + b2 * q
    found = [(x, y) for x in range(1, 200) for y in range(1, 200) if a1 * x + b1 * y == t1 and a2 * x + b2 * y == t2]
    if found != [(p, q)]:
        return None
    # Eliminate the first item: multiply eq1 by a2 and eq2 by a1.
    e1b, e1t, e2b, e2t = a2 * b1, a2 * t1, a1 * b2, a1 * t2
    plural = lambda n, s, pl: f"{n} {s if n == 1 else pl}"  # noqa: E731
    return Problem(
        "two_item_prices",
        f"{plural(a1, a_en, a_pl)} and {plural(b1, b_en, b_pl)} cost {t1} baht. {plural(a2, a_en, a_pl)} and "
        f"{plural(b2, b_en, b_pl)} cost {t2} baht. Find the price of one {a_en} and one {b_en}.",
        f"{a_th} {a1} ชิ้นกับ{b_th} {b1} ชิ้น ราคา {t1} บาท และ{a_th} {a2} ชิ้นกับ{b_th} {b2} ชิ้น ราคา {t2} บาท "
        f"จงหาราคา{a_th}และ{b_th}อย่างละ 1 ชิ้น",
        [f"Let x = price of a {a_en}, y = price of a {b_en}: {a1}x + {b1}y = {t1} and {a2}x + {b2}y = {t2}.",
         f"Multiply the first by {a2} and the second by {a1}: {a1 * a2}x + {e1b}y = {e1t}, {a1 * a2}x + {e2b}y = {e2t}.",
         f"Subtract: {e2b - e1b}y = {e2t - e1t}, so y = {q}.",
         f"Then {a1}x = {t1} − {b1}×{q} = {t1 - b1 * q}, so x = {p}.",
         f"Check the second: {a2}×{p} + {b2}×{q} = {t2}."],
        [f"ให้ x = ราคา{a_th}, y = ราคา{b_th}: {a1}x + {b1}y = {t1} และ {a2}x + {b2}y = {t2}",
         f"คูณสมการแรกด้วย {a2} และสมการที่สองด้วย {a1}: {a1 * a2}x + {e1b}y = {e1t}, {a1 * a2}x + {e2b}y = {e2t}",
         f"ลบกัน: {e2b - e1b}y = {e2t - e1t} ได้ y = {q}",
         f"แทนค่า: {a1}x = {t1} − {b1}×{q} = {t1 - b1 * q} ได้ x = {p}",
         f"ตรวจสมการที่สอง: {a2}×{p} + {b2}×{q} = {t2}"],
        f"{a_en} {p} baht, {b_en} {q} baht", f"{a_th} {p} บาท, {b_th} {q} บาท",
        Fraction(p * 1000 + q), Fraction(found[0][0] * 1000 + found[0][1]), difficulty=3,
        extra={"answer_text": f"{p},{q}"})


def saving_series(rng: random.Random) -> Problem:
    first, step, weeks = rng.randrange(1, 11) * 10, rng.randrange(1, 6) * 5, rng.randrange(8, 53)
    last = first + (weeks - 1) * step
    total = Fraction(weeks * (first + last), 2)
    loop = sum(first + i * step for i in range(weeks))
    name, th = rng.choice(NAMES_EN), rng.choice(NAMES_TH)
    return Problem(
        "saving_series",
        f"{name} saves {first} baht in the first week and {step} baht more each week than the week before. "
        f"How much has {name} saved after {weeks} weeks?",
        f"{th}ออมเงินสัปดาห์แรก {first} บาท และสัปดาห์ต่อ ๆ ไปออมเพิ่มขึ้นสัปดาห์ละ {step} บาท ครบ {weeks} สัปดาห์มีเงินออมรวมเท่าไร",
        [f"This is an arithmetic series: first term {first}, difference {step}, {weeks} terms.",
         f"Last week: {first} + ({weeks} − 1)×{step} = {last}.",
         f"Sum = {weeks} × ({first} + {last}) ÷ 2 = {num(total)} baht."],
        [f"เป็นอนุกรมเลขคณิต พจน์แรก {first} ผลต่างร่วม {step} จำนวน {weeks} พจน์",
         f"สัปดาห์สุดท้าย: {first} + ({weeks} − 1)×{step} = {last}",
         f"ผลรวม = {weeks} × ({first} + {last}) ÷ 2 = {num(total)} บาท"],
        f"{num(total)} baht", f"{num(total)} บาท", total, Fraction(loop), difficulty=2)


TRIPLES = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (20, 21, 29)]


def ladder(rng: random.Random) -> Problem | None:
    a, b, c = rng.choice(TRIPLES)
    k = Fraction(rng.choice([1, 2, 3, 4, 5]), rng.choice([1, 2, 10]))
    base, height, length = a * k, b * k, c * k
    if length > 15 or base < Fraction(1, 2):
        return None
    root = Fraction(math.isqrt(int((length * length - base * base) * 10000)), 100)
    name, th = rng.choice(NAMES_EN), rng.choice(NAMES_TH)
    return Problem(
        "ladder",
        f"{name} leans a {num(length)} m ladder against a wall, with its foot {num(base)} m from the wall. "
        f"How high up the wall does it reach?",
        f"{th}พาดบันไดยาว {num(length)} เมตรกับกำแพง ปลายล่างห่างจากกำแพง {num(base)} เมตร ปลายบนสูงจากพื้นกี่เมตร",
        ["The ladder, the wall and the ground form a right triangle; the ladder is the hypotenuse.",
         f"height² = {num(length)}² − {num(base)}² = {num(length * length)} − {num(base * base)} = {num(height * height)}.",
         f"height = √{num(height * height)} = {num(height)} m."],
        ["บันได กำแพง และพื้น เป็นสามเหลี่ยมมุมฉาก โดยบันไดเป็นด้านตรงข้ามมุมฉาก",
         f"ความสูง² = {num(length)}² − {num(base)}² = {num(length * length)} − {num(base * base)} = {num(height * height)}",
         f"ความสูง = √{num(height * height)} = {num(height)} เมตร"],
        f"{num(height)} m", f"{num(height)} เมตร", height, root, difficulty=2)


def score_needed(rng: random.Random) -> Problem | None:
    k = rng.randrange(3, 7)
    scores = [rng.randrange(55, 96) for _ in range(k)]
    target = rng.randrange(65, 91)
    need = target * (k + 1) - sum(scores)
    if not 0 <= need <= 100:
        return None
    by_search = next(s for s in range(101) if Fraction(sum(scores) + s, k + 1) >= target)
    name, th = rng.choice(NAMES_EN), rng.choice(NAMES_TH)
    listed = ", ".join(map(str, scores))
    return Problem(
        "score_needed",
        f"{name}'s test scores so far are {listed}. What score on the next test makes the average of all "
        f"{k + 1} tests exactly {target}?",
        f"คะแนนสอบของ{th}ที่ผ่านมาคือ {listed} สอบครั้งถัดไปต้องได้กี่คะแนน ค่าเฉลี่ยของทั้ง {k + 1} ครั้งจึงจะเท่ากับ {target} พอดี",
        [f"An average of {target} over {k + 1} tests needs a total of {target} × {k + 1} = {target * (k + 1)}.",
         f"Current total: {' + '.join(map(str, scores))} = {sum(scores)}.",
         f"Needed: {target * (k + 1)} − {sum(scores)} = {need}."],
        [f"ค่าเฉลี่ย {target} จาก {k + 1} ครั้ง ต้องได้คะแนนรวม {target} × {k + 1} = {target * (k + 1)}",
         f"คะแนนรวมตอนนี้: {' + '.join(map(str, scores))} = {sum(scores)}",
         f"ต้องได้: {target * (k + 1)} − {sum(scores)} = {need}"],
        str(need), f"{need} คะแนน", Fraction(need), Fraction(by_search), difficulty=1)


COLOURS = [("red", "แดง"), ("blue", "น้ำเงิน"), ("green", "เขียว"), ("yellow", "เหลือง"), ("white", "ขาว"), ("black", "ดำ")]


def marbles(rng: random.Random) -> Problem:
    (c1, t1), (c2, t2) = rng.sample(COLOURS, 2)
    red, blue = rng.randrange(2, 16), rng.randrange(2, 16)
    total = red + blue
    p = Fraction(red, total) * Fraction(red - 1, total - 1)
    bag = ["r"] * red + ["b"] * blue
    pairs = list(itertools.combinations(range(total), 2))
    enum = Fraction(sum(1 for i, j in pairs if bag[i] == bag[j] == "r"), len(pairs))
    return Problem(
        "marbles",
        f"A bag has {red} {c1} and {blue} {c2} marbles. Two are drawn at random without putting the first back. "
        f"What is the probability that both are {c1}?",
        f"ในถุงมีลูกแก้วสี{t1} {red} ลูก สี{t2} {blue} ลูก หยิบสุ่ม 2 ลูกโดยไม่ใส่คืน ความน่าจะเป็นที่ได้สี{t1}ทั้งคู่เป็นเท่าไร",
        [f"First {c1}: {red}/{total}.",
         f"Then {red - 1} {c1} remain among {total - 1}: {red - 1}/{total - 1}.",
         f"Both: {red}/{total} × {red - 1}/{total - 1} = {p.numerator}/{p.denominator}."],
        [f"ลูกแรกเป็นสี{t1}: {red}/{total}",
         f"เหลือสี{t1} {red - 1} ลูกจาก {total - 1} ลูก: {red - 1}/{total - 1}",
         f"ทั้งคู่: {red}/{total} × {red - 1}/{total - 1} = {p.numerator}/{p.denominator}"],
        f"{p.numerator}/{p.denominator}", f"{p.numerator}/{p.denominator}", p, enum, difficulty=2,
        extra={"answer_text": f"{p.numerator}/{p.denominator}"})


def buses_together(rng: random.Random) -> Problem | None:
    a, b = rng.sample([6, 8, 9, 10, 12, 15, 18, 20, 24, 25, 30], 2)
    lcm = a * b // math.gcd(a, b)
    if lcm > 240 or lcm in (a, b):
        return None
    start = rng.randrange(6 * 12, 10 * 12) * 5
    first_common = next(t for t in range(1, 10000) if t % a == 0 and t % b == 0)
    return Problem(
        "buses_together",
        f"Bus A leaves the terminal every {a} minutes and bus B every {b} minutes. Both leave together at "
        f"{hhmm(start)}. When do they next leave together?",
        f"รถสาย A ออกจากสถานีทุก {a} นาที สาย B ทุก {b} นาที ทั้งสองออกพร้อมกันเวลา {hhmm(start)} น. "
        f"จะออกพร้อมกันอีกครั้งเวลาเท่าไร",
        [f"They meet again after the least common multiple of {a} and {b}.",
         f"gcd({a}, {b}) = {math.gcd(a, b)}, so lcm = {a} × {b} ÷ {math.gcd(a, b)} = {lcm} minutes.",
         f"{hhmm(start)} + {dur_en(lcm)} = {hhmm(start + lcm)}."],
        [f"จะออกพร้อมกันอีกครั้งหลังจาก ค.ร.น. ของ {a} และ {b}",
         f"ห.ร.ม.({a}, {b}) = {math.gcd(a, b)} ดังนั้น ค.ร.น. = {a} × {b} ÷ {math.gcd(a, b)} = {lcm} นาที",
         f"{hhmm(start)} + {dur_th(lcm)} = {hhmm(start + lcm)} น."],
        hhmm(start + lcm), f"{hhmm(start + lcm)} น.", Fraction(lcm), Fraction(first_common), difficulty=2,
        extra={"answer_text": hhmm(start + lcm)})


def fence_cost(rng: random.Random) -> Problem:
    w, l = rng.randrange(4, 30), rng.randrange(5, 40)
    gate = rng.choice([1, 2, 3])
    price = rng.randrange(8, 40) * 10
    perimeter = 2 * (w + l)
    fence = perimeter - gate
    cost = fence * price
    walk = (w + l + w + l - gate) * price
    return Problem(
        "fence_cost",
        f"A rectangular garden is {w} m wide and {l} m long. It needs a fence all the way round except for a "
        f"{gate} m gate. Fencing costs {price} baht per metre. What does the fence cost?",
        f"สวนสี่เหลี่ยมผืนผ้ากว้าง {w} เมตร ยาว {l} เมตร ต้องการล้อมรั้วรอบสวน ยกเว้นช่องประตูกว้าง {gate} เมตร "
        f"รั้วราคาเมตรละ {price} บาท ค่ารั้วทั้งหมดเท่าไร",
        [f"Perimeter = 2 × ({w} + {l}) = {perimeter} m.",
         f"Minus the gate: {perimeter} − {gate} = {fence} m of fence.",
         f"Cost = {fence} × {price} = {num(cost)} baht."],
        [f"ความยาวรอบรูป = 2 × ({w} + {l}) = {perimeter} เมตร",
         f"หักช่องประตู: {perimeter} − {gate} = {fence} เมตร",
         f"ค่ารั้ว = {fence} × {price} = {num(cost)} บาท"],
        f"{num(cost)} baht", f"{num(cost)} บาท", Fraction(cost), Fraction(walk), difficulty=1)


FAMILIES: dict[str, Callable[[random.Random], Problem | None]] = {
    "discount_chain": discount_chain, "vat_reverse": vat_reverse, "recipe_scale": recipe_scale,
    "trip_arrival": trip_arrival, "work_together": work_together, "compound_interest": compound_interest,
    "two_item_prices": two_item_prices, "saving_series": saving_series, "ladder": ladder,
    "score_needed": score_needed, "marbles": marbles, "buses_together": buses_together, "fence_cost": fence_cost,
}


# ---------------------------------------------------------------------------
# Records and anneal rendering
# ---------------------------------------------------------------------------


def to_record(idx: int, prob: Problem, lang: str, seed: int) -> dict:
    th = lang == "th"
    return {
        "id": f"mg1-{idx:06d}", "family": prob.family, "lang": lang, "difficulty": prob.difficulty,
        "question": prob.q_th if th else prob.q_en,
        "steps": prob.steps_th if th else prob.steps_en,
        "steps_en": prob.steps_en,
        "answer": prob.answer_th if th else prob.answer_en,
        "answer_value": prob.extra.get("answer_text") or canon(prob.value),
        "extra": {k: v for k, v in prob.extra.items() if k != "answer_text"},
        "generator": {"name": "gen_math_worked", "version": 1, "seed": seed},
    }


def render_anneal(rec: dict) -> str:
    th = rec["lang"] == "th"
    if hash64(rec["id"]) % 2 == 0:
        head = ("โจทย์", "วิธีทำ", "ตอบ") if th else ("Problem", "Solution", "Answer")
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(rec["steps"], 1))
        return f"{head[0]}:\n{rec['question']}\n\n{head[1]}:\n{steps}\n\n{head[2]}: {rec['answer']}\n"
    think = " ".join(rec["steps_en"])
    shown = "\n".join(f"- {s}" for s in rec["steps"])
    lead = "คำตอบคือ" if th else "The answer is"
    answer = f"{lead} **{rec['answer']}**\n\n{shown}"
    return render_chat([{"role": "user", "content": rec["question"]},
                        {"role": "assistant", "thinking": think, "content": answer}], effort="medium")


MAX_FAIL_STREAK = 500   # a family that keeps producing duplicates has run out of distinct items


def generate(n: int, seed: int) -> tuple[list[dict], collections.Counter]:
    rng = random.Random(seed)
    active = list(FAMILIES)
    streak: collections.Counter[str] = collections.Counter()
    stats: collections.Counter[str] = collections.Counter()
    seen: set[str] = set()
    out: list[dict] = []
    while len(out) < n and active:
        family = rng.choice(active)
        prob = FAMILIES[family](rng)
        lang = "th" if rng.random() < TH_SHARE else "en"
        if prob is None:
            stats["redraw"] += 1
            reason = "redraw"
        elif prob.value != prob.check:
            stats[f"check_failed:{family}"] += 1
            continue
        elif (prob.q_th if lang == "th" else prob.q_en) in seen:
            stats["duplicate"] += 1
            reason = "duplicate"
        else:
            reason = ""
        if reason:
            streak[family] += 1
            if streak[family] >= MAX_FAIL_STREAK:
                active.remove(family)
                stats[f"exhausted:{family}"] = len(out)
            continue
        streak[family] = 0
        rec = to_record(len(out) + 1, prob, lang, seed)
        seen.add(rec["question"])
        out.append(rec)
        stats[f"family:{family}"] += 1
        stats[f"lang:{lang}"] += 1
    return out, stats


def write_anneal(records: list[dict]) -> int:
    out_dir = OUT / JOB
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / NAME
    hashes, tiers, n_bytes = bytearray(), bytearray(), 0
    with base.with_suffix(".jsonl.zst").open("wb") as fh, zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
        for rec in records:
            text = render_anneal(rec)
            row = {"text": text, "src": JOB, "domain": "math", "lang": rec["lang"], "q": TIER,
                   "family": rec["family"], "id": rec["id"]}
            w.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
            hashes += hash64(text).to_bytes(8, "big")
            tiers.append(TIER)
            n_bytes += len(text.encode("utf-8"))
    base.with_suffix(".h64").write_bytes(bytes(hashes))
    base.with_suffix(".q8").write_bytes(bytes(tiers))
    return n_bytes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261002)
    ap.add_argument("--emit-anneal", action="store_true", help="also write extracted/J34 anneal documents")
    ap.add_argument("--preview", type=int, default=0, help="print N rendered anneal documents")
    ap.add_argument("--dry-run", action="store_true", help="generate and check only, write nothing")
    args = ap.parse_args()

    records, stats = generate(args.n, args.seed)
    for rec in records[: args.preview]:
        print("=" * 60)
        print(render_anneal(rec))

    summary = {"job": JOB, "status": "PASS" if not any(k.startswith("check_failed") for k in stats) else "CHECK_FAILURES",
               "docs_emitted": len(records), "seed": args.seed, "stats": dict(sorted(stats.items())),
               "finished_utc": now_utc()}
    if not args.dry_run:
        WORK.mkdir(parents=True, exist_ok=True)
        with (WORK / "problems.jsonl").open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if args.emit_anneal:
            summary["text_bytes"] = write_anneal(records)
            summary.update({"documents_on_disk": len(records), "files_on_disk": 1,
                            "quality_tier_histogram": {str(TIER): len(records)}})
            (RECEIPTS / f"{JOB}.extract.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
