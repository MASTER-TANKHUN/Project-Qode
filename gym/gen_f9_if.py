#!/usr/bin/env python3
r"""PQ-Gym F9 instruction following (IFEval shape): a plain task + 1-3 verifiable constraints (user, 2026-10-03).

The task stems are ours (not IFEval prompts); the constraint kinds follow IFEval's families (length,
paragraphs, bullets, keywords, case, punctuation, start/end phrase, title, postscript, highlights,
placeholders, JSON, quotes, language). Constraints that clash (lowercase + uppercase, JSON + bullets...)
are never drawn together; case and word-count constraints are not used on Thai prompts (no case, no spaces).
There is no gold answer: the verifier checks the response. For SFT a teacher writes answers later and
only answers that pass ``if_constraints`` are kept.

    python -m gym.gen_f9_if [--n 12000]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gym.schema import GYM_OUT, make_task, write_tasks  # noqa: E402
from gym.verifiers import IF_CHECKS  # noqa: E402

STEMS = {
    "en": ["Write a short story about {t}.", "Explain {t} to a high-school student.", "Write an email to a friend about {t}.",
           "Give advice for someone who wants to learn about {t}.", "Describe {t} for a travel blog.",
           "Write a product description for something related to {t}.", "Summarize the pros and cons of {t}.",
           "Write a short speech about {t} for a school assembly.", "Write a poem about {t}.",
           "Write a FAQ answer about {t}.", "Plan a one-day activity around {t}.", "Write a review of a book about {t}."],
    "th": ["เขียนเรื่องสั้นเกี่ยวกับ{t}", "อธิบายเรื่อง{t}ให้นักเรียน ม.ปลาย เข้าใจ", "เขียนอีเมลถึงเพื่อนเรื่อง{t}",
           "ให้คำแนะนำสำหรับคนที่อยากเริ่มเรียนรู้เรื่อง{t}", "เล่าเรื่อง{t}สำหรับบล็อกท่องเที่ยว",
           "สรุปข้อดีข้อเสียของ{t}", "เขียนสุนทรพจน์สั้นๆ เรื่อง{t}สำหรับหน้าเสาธง", "แต่งกลอนเกี่ยวกับ{t}",
           "วางแผนกิจกรรมหนึ่งวันเกี่ยวกับ{t}", "เขียนรีวิวหนังสือที่พูดถึง{t}"],
}
TOPICS = {
    "en": ["learning to code", "a rainy day in Bangkok", "saving money", "electric cars", "street food", "climate change",
           "a first job interview", "space travel", "healthy sleep", "volunteering", "board games", "a school science fair",
           "recycling", "online privacy", "learning a new language", "a family trip", "time management", "robots",
           "ocean life", "music practice", "public libraries", "cycling to work", "a small coffee shop", "exam stress"],
    "th": ["การเขียนโปรแกรม", "วันฝนตกในกรุงเทพ", "การออมเงิน", "รถยนต์ไฟฟ้า", "อาหารริมทาง", "โลกร้อน", "การสัมภาษณ์งานครั้งแรก",
           "การนอนหลับที่ดี", "งานอาสา", "บอร์ดเกม", "การแยกขยะ", "ความเป็นส่วนตัวออนไลน์", "การเรียนภาษาใหม่",
           "เที่ยวกับครอบครัว", "การจัดการเวลา", "หุ่นยนต์", "ทะเลไทย", "การซ้อมดนตรี", "ห้องสมุด", "ร้านกาแฟเล็กๆ",
           "ความเครียดก่อนสอบ", "เทศกาลสงกรานต์", "ตลาดน้ำ", "การปลูกผักในบ้าน"],
}
KEYWORDS = {"en": ["plan", "simple", "future", "friend", "habit", "practice", "careful", "bright", "honest", "quiet"],
            "th": ["แผน", "ง่าย", "อนาคต", "เพื่อน", "นิสัย", "ฝึก", "ระวัง", "สดใส", "ซื่อสัตย์", "เงียบ"]}


def draw(rng: random.Random, kind: str, lang: str) -> tuple[dict, str]:
    th = lang == "th"
    if kind == "min_words":
        n = rng.choice([80, 120, 150, 200])
        return {"id": kind, "n": n}, f"Your answer must be at least {n} words long."
    if kind == "max_words":
        n = rng.choice([40, 60, 80, 100])
        return {"id": kind, "n": n}, f"Use at most {n} words."
    if kind == "paragraphs":
        n = rng.randint(2, 5)
        return {"id": kind, "n": n}, (f"ตอบเป็น {n} ย่อหน้าพอดี คั่นแต่ละย่อหน้าด้วยบรรทัดที่มีแค่ ***" if th else
                                      f"Write exactly {n} paragraphs, separated by a line containing only ***.")
    if kind == "bullets":
        n = rng.randint(3, 6)
        return {"id": kind, "n": n}, (f"ตอบเป็นรายการหัวข้อย่อย {n} ข้อพอดี โดยขึ้นต้นแต่ละข้อด้วย * " if th else
                                      f"Answer with exactly {n} bullet points, each starting with \"* \".")
    if kind == "include_keywords":
        ws = rng.sample(KEYWORDS[lang], 2)
        return {"id": kind, "words": ws}, (f"ต้องมีคำว่า \"{ws[0]}\" และ \"{ws[1]}\" ในคำตอบ" if th else
                                           f"Include the words \"{ws[0]}\" and \"{ws[1]}\".")
    if kind == "exclude_word":
        w = rng.choice(["very", "really", "good", "thing"])
        return {"id": kind, "word": w}, f"Do not use the word \"{w}\"."
    if kind == "keyword_count":
        w, n = rng.choice(KEYWORDS["en"]), rng.randint(2, 4)
        return {"id": kind, "word": w, "n": n}, f"Use the word \"{w}\" at least {n} times."
    if kind == "lowercase":
        return {"id": kind}, "Write your entire answer in lowercase letters; no capital letters at all."
    if kind == "uppercase":
        return {"id": kind}, "Write your entire answer in capital letters."
    if kind == "no_commas":
        return {"id": kind}, "ห้ามใช้เครื่องหมายจุลภาค (,) ในคำตอบ" if th else "Do not use any commas in your answer."
    if kind == "end_phrase":
        p = rng.choice(["ขอบคุณที่อ่านนะ", "แล้วพบกันใหม่"] if th else ["Is there anything else I can help with?", "That is all."])
        return {"id": kind, "phrase": p}, (f"จบคำตอบด้วยประโยค \"{p}\" พอดี ห้ามมีอะไรต่อท้าย" if th else
                                           f"End your answer with the exact phrase \"{p}\" and nothing after it.")
    if kind == "start_phrase":
        p = rng.choice(["สวัสดีค่ะ", "เรื่องนี้น่าสนใจมาก"] if th else ["Here is", "Let me explain"])
        return {"id": kind, "phrase": p}, (f"ขึ้นต้นคำตอบด้วย \"{p}\"" if th else f"Start your answer with \"{p}\".")
    if kind == "title":
        return {"id": kind}, ("ตั้งชื่อเรื่องโดยใส่ไว้ใน << >> เช่น <<ชื่อเรื่อง>>" if th else
                              "Give your answer a title wrapped in double angular brackets, like <<my title>>.")
    if kind == "postscript":
        m = rng.choice(["P.S.", "P.P.S."])
        return {"id": kind, "marker": m}, (f"ปิดท้ายด้วยบรรทัดที่ขึ้นต้นด้วย {m}" if th else f"At the end, add a postscript starting with {m}")
    if kind == "highlights":
        n = rng.randint(1, 3)
        return {"id": kind, "n": n}, (f"เน้นข้อความอย่างน้อย {n} ส่วนด้วย markdown แบบ *ข้อความ*" if th else
                                      f"Highlight at least {n} sections with markdown, i.e. *highlighted section*.")
    if kind == "placeholders":
        n = rng.randint(1, 3)
        return {"id": kind, "n": n}, (f"ใส่ช่องว่างให้เติมอย่างน้อย {n} จุดในวงเล็บเหลี่ยม เช่น [ชื่อ]" if th else
                                      f"Include at least {n} placeholders in square brackets, such as [name].")
    if kind == "json":
        return {"id": kind}, ("ตอบทั้งหมดเป็น JSON ที่ถูกต้อง" if th else "Wrap your entire output in valid JSON format.")
    if kind == "quoted":
        return {"id": kind}, ("ครอบคำตอบทั้งหมดด้วยเครื่องหมายคำพูด \"\"" if th else "Wrap your entire response in double quotation marks.")
    if kind == "language_th":
        return {"id": kind}, "Answer in Thai only, no other language."
    if kind == "language_en":
        return {"id": kind}, "ตอบเป็นภาษาอังกฤษเท่านั้น"
    if kind == "sections":
        n, m = rng.randint(2, 4), rng.choice(["Section", "SECTION", "Part"])
        return {"id": kind, "marker": m, "n": n}, (f"แบ่งคำตอบเป็น {n} ส่วน แต่ละส่วนขึ้นต้นบรรทัดด้วย {m} X (X คือเลขลำดับ)" if th else
                                                   f"Your response must have {n} sections. Mark the beginning of each section with {m} X.")
    raise KeyError(kind)


CLASH = [{"lowercase", "uppercase"}, {"json", "bullets"}, {"json", "paragraphs"}, {"json", "title"}, {"json", "postscript"},
         {"json", "sections"}, {"json", "quoted"}, {"json", "end_phrase"}, {"json", "start_phrase"}, {"quoted", "end_phrase"},
         {"quoted", "start_phrase"}, {"min_words", "max_words"}, {"bullets", "paragraphs"}, {"sections", "paragraphs"},
         {"sections", "bullets"}, {"language_th", "language_en"}, {"postscript", "end_phrase"}, {"uppercase", "language_th"},
         {"lowercase", "language_th"}, {"json", "highlights"}, {"json", "placeholders"}]
EN_ONLY = {"min_words", "max_words", "lowercase", "uppercase", "exclude_word", "keyword_count", "language_th"}
TH_ONLY = {"language_en"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12000)
    args = ap.parse_args()
    rng = random.Random("f9")
    kinds = sorted(IF_CHECKS)
    tasks, seen = [], set()
    while len(tasks) < args.n:
        lang = "th" if rng.random() < 0.3 else "en"
        stem_i = rng.randrange(len(STEMS[lang]))
        topic = rng.choice(TOPICS[lang])
        k = rng.choice([1, 1, 2, 2, 3])
        allowed = [x for x in kinds if not (lang == "th" and x in EN_ONLY) and not (lang == "en" and x in TH_ONLY)]
        picked: list[str] = []
        for x in rng.sample(allowed, len(allowed)):
            if len(picked) == k:
                break
            if all({x, y} not in CLASH for y in picked):
                picked.append(x)
        key = (lang, stem_i, topic, tuple(sorted(picked)))
        if key in seen:
            continue
        seen.add(key)
        specs, texts = zip(*(draw(rng, x, lang) for x in picked))
        prompt = STEMS[lang][stem_i].format(t=topic) + "\n\n" + " ".join(texts)
        i = len(tasks)
        tasks.append(make_task(
            task_id=f"f9-{i}", family="F9", bench_shape="ifeval", lang=lang,
            prompt=[{"role": "user", "content": prompt}], prompt_mode="chat",
            reference={"constraints": list(specs), "note": "no gold text; the verifier checks the response"},
            verifier={"name": "if_constraints", "args": {"constraints": list(specs)}}, reward_spec="if",
            group=f"if/{lang}/{stem_i}/{'+'.join(sorted(picked))}", tags=[f"c:{x}" for x in picked],
            generator={"family": "gen_if_v1", "template": f"{lang}-{stem_i}", "seed": "f9"},
            provenance={"source": "gen_f9_if.py"}))
    counts = write_tasks("F9_ifeval", tasks)
    report = {"tasks": len(tasks), "counts": counts}
    (GYM_OUT / "report_f9.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))
    print("GYM F9 DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
