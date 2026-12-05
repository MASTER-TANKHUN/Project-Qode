#!/usr/bin/env python3
r"""Native-Thai SFT3 parts (user picks 2026-12-02) -> D:/PQode/M2Data/work/sft3_parts/th_*.jsonl.

    python scripts/corpus_queue/prep_sft3_thai.py

All rows effort auto, no thinking. Train splits only. The builder later drops rows whose answer says ครับ
(PQode voice is ค่ะ), CJK rows and benchmark overlaps.
* th_han       han-instruct v2: q -> a (3,200, CC-BY-SA)
* th_iapp      iapp wiki QA: Wikipedia passage + question -> answer span (MIT)
* th_aya       aya dataset, language Thai: inputs -> targets (Apache-2.0)
* th_thaisum   thaisum sample: news body -> summary (70%) or headline (30%) (news text, hobby / non-commercial use)
* th_wisesight wisesight sentiment: social post -> label (CC0)
"""

from __future__ import annotations

import ast
import glob
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

RAW = Path("D:/PQode/M2Data/raw/sft3_thai")
OUT = Path("D:/PQode/M2Data/work/sft3_parts")
RNG = random.Random(20261202)
THAISUM_N, WISESIGHT_N, MAX_BODY = 20_000, 5_000, 6000
IAPP_T = ["อ่านข้อความต่อไปนี้แล้วตอบคำถาม\n\n{c}\n\nคำถาม: {q}", "{c}\n\nจากข้อความข้างบน {q}",
          "ข้อมูล:\n{c}\n\nตอบสั้น ๆ: {q}"]
SUM_T = ["สรุปข่าวนี้ให้หน่อย\n\n{b}", "{b}\n\nช่วยสรุปใจความสำคัญของข่าวนี้", "สรุปเนื้อหาต่อไปนี้ให้สั้นและครบ:\n\n{b}"]
TITLE_T = ["ตั้งหัวข้อข่าวให้เนื้อหานี้\n\n{b}", "{b}\n\nข่าวนี้ควรพาดหัวว่าอะไร"]
SENT_T = "ข้อความนี้แสดงความรู้สึกแบบไหน ตอบ บวก กลาง ลบ หรือ คำถาม\n\n{t}"
SENT = {"0": "บวก", "1": "กลาง", "2": "ลบ", "3": "คำถาม", 0: "บวก", 1: "กลาง", 2: "ลบ", 3: "คำถาม"}


def chat(rid: str, src: str, user: str, answer: str) -> dict:
    return {"id": rid, "source": src, "effort": "auto",
            "messages": [{"role": "user", "content": user.strip()}, {"role": "assistant", "content": answer.strip()}]}


def write(name: str, rows: list[dict]) -> None:
    rows = [r for r in rows if r["messages"][0]["content"] and r["messages"][1]["content"]]
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows):,} rows", flush=True)


def table(pattern: str) -> list[dict]:
    return [r for f in sorted(glob.glob(str(RAW / pattern))) for r in pq.read_table(f).to_pylist()]


def main() -> None:
    write("th_han", [chat(f"han-{i}", "th_han", r["q"], r["a"]) for i, r in enumerate(table("han_instruct_v2/data/train-*"))])
    rows = []
    for r in table("iapp_wiki_qa/data/train-*"):
        ans = r["answers"] if isinstance(r["answers"], dict) else ast.literal_eval(r["answers"])
        if ans["text"] and len(r["context"]) <= MAX_BODY:
            rows.append(chat(f"iapp-{r['question_id']}", "th_iapp",
                             RNG.choice(IAPP_T).format(c=r["context"].strip(), q=r["question"].strip()), ans["text"][0]))
    write("th_iapp", rows)
    write("th_aya", [chat(f"aya-{i}", "th_aya", r["inputs"], r["targets"])
                     for i, r in enumerate(table("aya/data/train-*")) if r["language"] == "Thai"])
    news = [r for r in table("thaisum/data/train-*") if r["body"] and len(r["body"]) <= MAX_BODY and r["summary"]]
    RNG.shuffle(news)
    rows = []
    for i, r in enumerate(news[:THAISUM_N]):
        if i % 10 < 7:
            rows.append(chat(f"tsum-{i}", "th_thaisum", RNG.choice(SUM_T).format(b=r["body"].strip()), r["summary"]))
        else:
            rows.append(chat(f"ttitle-{i}", "th_thaisum", RNG.choice(TITLE_T).format(b=r["body"].strip()), r["title"]))
    write("th_thaisum", rows)
    ws = table("wisesight/wisesight_sentiment/train-*")
    RNG.shuffle(ws)
    write("th_wisesight", [chat(f"ws-{i}", "th_wisesight", SENT_T.format(t=r["texts"]), SENT[r["category"]])
                           for i, r in enumerate(ws[:WISESIGHT_N]) if r["category"] in SENT])
    print("PREP_SFT3_THAI_DONE")


if __name__ == "__main__":
    main()
