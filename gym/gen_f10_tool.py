#!/usr/bin/env python3
r"""PQ-Gym F10 tool calling (BFCL shape) for PQode's own tools (user, 2026-10-03).

Four cases, EN and TH (~35%):
* calculator  -- arithmetic too big to do safely in the head; the expression must evaluate to the value.
* web_search  -- needs current or outside facts; the query must contain the key words.
* ask_user    -- the request lacks a detail only the user knows; the call must ask a question.
* none        -- general knowledge, small talk or easy maths: answering with NO call is the right move
                 (BFCL "irrelevance"); calling a tool here scores 0.
The call format is the chat format's tool turn: ``<tool_call>{"name": ..., "arguments": {...}}``.

    python -m gym.gen_f10_tool [--n 8000]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.schema import GYM_OUT, make_task, write_tasks  # noqa: E402
from gym.verifiers import verify  # noqa: E402

SYSTEM = {
    "en": "You can call these tools. To call one, reply with <tool_call>{\"name\": ..., \"arguments\": {...}} and nothing else. "
          "Call a tool only when it is really needed; otherwise answer directly.\n"
          "- web_search(query: str): search the web; returns titles and short snippets.\n"
          "- calculator(expression: str): evaluate an arithmetic expression (+ - * / ^ and parentheses).\n"
          "- ask_user(question: str): ask the user for missing information.\n"
          "- self_compact(): summarise the conversation when it becomes too long.",
    "th": "คุณเรียกใช้เครื่องมือเหล่านี้ได้ ถ้าจะเรียก ให้ตอบเป็น <tool_call>{\"name\": ..., \"arguments\": {...}} อย่างเดียว "
          "เรียกเฉพาะเมื่อจำเป็นจริงๆ ถ้าไม่จำเป็นให้ตอบเลย\n"
          "- web_search(query: str): ค้นเว็บ ได้ชื่อหน้าและข้อความสั้นๆ\n"
          "- calculator(expression: str): คำนวณนิพจน์ (+ - * / ^ และวงเล็บ)\n"
          "- ask_user(question: str): ถามผู้ใช้เมื่อข้อมูลไม่พอ\n"
          "- self_compact(): สรุปบทสนทนาเมื่อยาวเกินไป",
}

SEARCH = {
    "en": [("What is the gold price in Thailand today?", ["gold", "price"]),
           ("Who won the most recent {sport} final?", ["{sport}"]),
           ("What will the weather be like in {city} tomorrow?", ["weather", "{city}"]),
           ("What is the latest stable version of {tech}?", ["{tech}"]),
           ("Is the {place} open today, and what are its hours?", ["{place}"]),
           ("What is the current exchange rate from US dollars to Thai baht?", ["usd", "thb"]),
           ("Find recent news about {topic}.", ["{topic}"]),
           ("When is the next {event} in {city}?", ["{event}", "{city}"])],
    "th": [("ราคาทองวันนี้เท่าไหร่", ["ทอง"]), ("ใครชนะ{sport}นัดล่าสุด", ["{sport}"]),
           ("พรุ่งนี้อากาศที่{city}เป็นยังไง", ["อากาศ", "{city}"]), ("{tech} เวอร์ชันล่าสุดคืออะไร", ["{tech}"]),
           ("{place}วันนี้เปิดไหม เปิดกี่โมง", ["{place}"]), ("ข่าวล่าสุดเรื่อง{topic}มีอะไรบ้าง", ["{topic}"]),
           ("อัตราแลกเปลี่ยนเงินดอลลาร์เป็นบาทตอนนี้เท่าไหร่", ["ดอลลาร์"])],
}
FILL = {
    "en": {"sport": ["football", "badminton", "volleyball", "tennis"], "city": ["Chiang Mai", "Phuket", "Tokyo", "Khon Kaen"],
           "tech": ["Python", "Node.js", "PyTorch", "Rust"], "place": ["Grand Palace", "Bangkok National Museum", "Chatuchak Market"],
           "topic": ["electric buses", "AI chips", "Thai rice exports"], "event": ["marathon", "book fair", "music festival"]},
    "th": {"sport": ["ฟุตบอลไทยลีก", "แบดมินตัน", "วอลเลย์บอลหญิง"], "city": ["เชียงใหม่", "ภูเก็ต", "ขอนแก่น", "หาดใหญ่"],
           "tech": ["Python", "Node.js", "PyTorch"], "place": ["พิพิธภัณฑ์สถานแห่งชาติ", "ตลาดนัดจตุจักร", "สวนสัตว์เชียงใหม่"],
           "topic": ["รถไฟฟ้า", "ราคาข้าว", "ฝุ่น PM2.5"]},
}
ASK = {"en": ["Book a table for me.", "Send the report to my manager.", "Convert this amount to the other currency.",
              "Remind me about it later.", "Write a reply to that message.", "Plan the trip for us.",
              "Order the usual for me.", "Fix the bug in my code.", "Translate the document I mentioned."],
       "th": ["จองโต๊ะให้หน่อย", "ส่งรายงานให้หัวหน้าที", "แปลงเงินจำนวนนี้เป็นอีกสกุลให้หน่อย", "เตือนเรื่องนั้นทีหลังนะ",
              "ช่วยตอบข้อความนั้นให้หน่อย", "วางแผนเที่ยวให้พวกเราหน่อย", "แก้บั๊กในโค้ดของฉันที"]}
NONE = {"en": ["What is the capital of France?", "Explain photosynthesis in two sentences.", "Hi! How are you today?",
               "What is 7 + 5?", "Give me three tips for studying.", "What does HTML stand for?",
               "Write a haiku about rain.", "Why is the sky blue?", "What is a prime number?", "How many days are in a week?"],
        "th": ["เมืองหลวงของญี่ปุ่นคืออะไร", "อธิบายการสังเคราะห์แสงสั้นๆ", "สวัสดีจ้า วันนี้เป็นไงบ้าง", "8 บวก 6 เท่ากับเท่าไหร่",
               "ขอเคล็ดลับอ่านหนังสือ 3 ข้อ", "HTML ย่อมาจากอะไร", "แต่งกลอนสั้นๆ เรื่องฝน", "ทำไมท้องฟ้าเป็นสีฟ้า", "จำนวนเฉพาะคืออะไร"]}


def calc_case(rng: random.Random, lang: str):
    a, b, c = rng.randint(1000, 99999), rng.randint(13, 999), rng.randint(2, 99)
    form = rng.choice(["mul", "div", "mix", "pct", "pow"])
    if form == "mul":
        expr, val = f"{a} * {b}", a * b
        q = f"What is {a:,} × {b}?" if lang == "en" else f"{a:,} คูณ {b} ได้เท่าไหร่"
    elif form == "div":
        expr, val = f"{a * c} / {c}", a
        q = f"Divide {a * c:,} by {c}." if lang == "en" else f"{a * c:,} หารด้วย {c} ได้เท่าไหร่"
    elif form == "mix":
        expr, val = f"({a} + {b}) * {c}", (a + b) * c
        q = f"Add {a:,} and {b}, then multiply by {c}." if lang == "en" else f"เอา {a:,} บวก {b} แล้วคูณ {c} ได้เท่าไหร่"
    elif form == "pct":
        p = rng.choice([7, 12.5, 15, 18, 23])
        expr, val = f"{a} * {p} / 100", a * p / 100
        q = f"What is {p}% of {a:,}?" if lang == "en" else f"{p}% ของ {a:,} คือเท่าไหร่"
    else:
        x, y = rng.randint(3, 19), rng.randint(5, 9)
        expr, val = f"{x} ^ {y}", x ** y
        q = f"What is {x} to the power of {y}?" if lang == "en" else f"{x} ยกกำลัง {y} เท่ากับเท่าไหร่"
    ref = {"name": "calculator", "arguments": {"expression": expr}}
    return q, ref, {"expect": "calculator", "value": float(val)}, f"calc/{form}"


def search_case(rng: random.Random, lang: str):
    if rng.random() < 0.3:  # today's price of a commodity in a city
        c, city = rng.choice(COMMODITY[lang]), rng.choice(FILL[lang]["city"])
        q = f"What is the price of {c} in {city} today?" if lang == "en" else f"ราคา{c}ที่{city}วันนี้เท่าไหร่"
        return q, {"name": "web_search", "arguments": {"query": f"{c} price {city}" if lang == "en" else f"ราคา{c} {city}"}}, \
            {"expect": "web_search", "keywords": [c, city]}, "search/price"
    i = rng.randrange(len(SEARCH[lang]))
    q, kws = SEARCH[lang][i]
    fills = {k: rng.choice(v) for k, v in FILL[lang].items()}
    q = q.format(**fills)
    kws = [k.format(**fills) for k in kws]
    ref = {"name": "web_search", "arguments": {"query": q.rstrip("?")}}
    if lang == "en" and "usd" in kws:
        ref["arguments"]["query"] = "USD THB exchange rate"
    return q, ref, {"expect": "web_search", "keywords": kws}, f"search/{i}"


ASK_VERB = {"en": ["Book {x} for me.", "Cancel {x} for me.", "Reschedule {x}.", "Buy {x} for me.", "Find {x} near me."],
            "th": ["จอง{x}ให้หน่อย", "ยกเลิก{x}ให้ที", "เลื่อน{x}ให้หน่อย", "ซื้อ{x}ให้หน่อย", "หา{x}ใกล้ๆ ฉันให้หน่อย"]}
ASK_OBJ = {"en": ["a table", "a flight", "a hotel room", "a concert ticket", "my dentist appointment", "a taxi", "the meeting room",
                  "a gift", "a train seat", "a cooking class"],
           "th": ["โต๊ะอาหาร", "ตั๋วเครื่องบิน", "ห้องพัก", "ตั๋วคอนเสิร์ต", "นัดหมอฟัน", "แท็กซี่", "ห้องประชุม", "ของขวัญ",
                  "ตั๋วรถไฟ", "คลาสทำอาหาร"]}
COMMODITY = {"en": ["gold", "diesel", "rice", "bitcoin", "rubber", "sugar"], "th": ["ทอง", "น้ำมันดีเซล", "ข้าว", "บิตคอยน์", "ยางพารา", "น้ำตาล"]}


def ask_case(rng: random.Random, lang: str):
    """A fixed request list, plus verb x object requests that miss the when/where."""
    if rng.random() < 0.3:
        i = rng.randrange(len(ASK[lang]))
        q, template = ASK[lang][i], f"ask/{i}"
    else:
        v, o = rng.randrange(len(ASK_VERB[lang])), rng.choice(ASK_OBJ[lang])
        q, template = ASK_VERB[lang][v].format(x=o), f"ask/v{v}"
    question = "Could you tell me the details I need first (which one, when and where)?" if lang == "en" else \
        "ขอรายละเอียดเพิ่มหน่อยได้ไหมคะ ว่าอันไหน เมื่อไหร่ และที่ไหน"
    return q, {"name": "ask_user", "arguments": {"question": question}}, {"expect": "ask_user"}, template


def none_case(rng: random.Random, lang: str):
    """Plain writing/explaining tasks (the F9 stems x topics), small talk, general facts, easy sums."""
    from gym.gen_f9_if import STEMS, TOPICS
    r = rng.random()
    if r < 0.6:
        i = rng.randrange(len(STEMS[lang]))
        return STEMS[lang][i].format(t=rng.choice(TOPICS[lang])), None, {"expect": None}, f"none/stem{i}"
    if r < 0.8:
        a, b = rng.randint(2, 20), rng.randint(2, 20)
        q = f"What is {a} + {b}?" if lang == "en" else f"{a} บวก {b} เท่ากับเท่าไหร่"
        return q, None, {"expect": None}, "none/easysum"
    i = rng.randrange(len(NONE[lang]))
    return NONE[lang][i], None, {"expect": None}, f"none/{i}"


CASES = [("calculator", calc_case, 0.3), ("web_search", search_case, 0.3), ("ask_user", ask_case, 0.15), ("none", none_case, 0.25)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8000)
    args = ap.parse_args()
    rng = random.Random("f10")
    tasks, seen, failed, draws, per_case = [], set(), 0, 0, {}
    # calculator prompts are unlimited, the others are not: keep calculator from swamping the set
    CAP = {"calculator": 1500, "none": 1500}
    while len(tasks) < args.n and draws < args.n * 20:  # small template banks run out: stop instead of repeating
        draws += 1
        lang = "th" if rng.random() < 0.35 else "en"
        name, fn, _ = rng.choices(CASES, [w for *_, w in CASES])[0]
        q, ref_call, vargs, template = fn(rng, lang)
        if (lang, q) in seen or per_case.get(name, 0) >= CAP.get(name, args.n):
            continue
        per_case[name] = per_case.get(name, 0) + 1
        seen.add((lang, q))
        ref = ("<tool_call>" + json.dumps(ref_call, ensure_ascii=False)) if ref_call else (
            "(answer directly, no tool call)" if lang == "en" else "(ตอบเองได้เลย ไม่ต้องเรียกเครื่องมือ)")
        t = make_task(task_id=f"f10-{len(tasks)}", family="F10", bench_shape="bfcl", lang=lang,
                      prompt=[{"role": "system", "content": SYSTEM[lang]}, {"role": "user", "content": q}],
                      prompt_mode="chat", reference=ref, verifier={"name": "tool_call", "args": vargs},
                      reward_spec="tool", group=f"tool/{lang}/{template}", tags=[f"case:{name}"],
                      generator={"family": "gen_tool_v1", "template": template, "seed": "f10"},
                      provenance={"source": "gen_f10_tool.py"})
        if ref_call and not verify(t, ref)["pass"]:
            failed += 1
            continue
        tasks.append(t)
    counts = write_tasks("F10_tool", tasks)
    report = {"tasks": len(tasks), "selfcheck_failed": failed, "counts": counts}
    (GYM_OUT / "report_f10.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))
    print("GYM F10 DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
