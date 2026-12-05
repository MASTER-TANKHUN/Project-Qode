#!/usr/bin/env python3
r"""Greedy chat answers to a fixed prompt list (Thai, English, identity, code), for a human to read. No code runs.

    python eval/chat_samples.py --checkpoint <dir> --out results/<name>_chat_samples.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.chat_code_gen import PQodeChat, generate  # noqa: E402

PROMPTS = [
    "สวัสดีครับ คุณคือใคร ใครสร้างคุณ",
    "อธิบายว่าทำไมท้องฟ้าถึงเป็นสีฟ้า ให้เด็ก ม.ต้น เข้าใจ",
    "ช่วยเขียนอีเมลลาป่วยถึงหัวหน้า สั้นๆ สุภาพ",
    "สรุปข้อดีข้อเสียของการทำงานที่บ้าน เป็นข้อๆ",
    "แปลเป็นภาษาอังกฤษ: วันนี้ฝนตกหนัก ฉันเลยไปทำงานสาย",
    "Translate to Thai: The meeting has been moved to next Tuesday afternoon.",
    "ถ้ามีเงิน 500 บาท ซื้อของ 3 ชิ้น ชิ้นละ 120 บาท จะเหลือเงินเท่าไร",
    "เขียนฟังก์ชัน Python หาเลขฟีโบนักชีตัวที่ n พร้อมอธิบายสั้นๆ เป็นภาษาไทย",
    "Who are you and what can you do?",
    "Explain the difference between a list and a tuple in Python.",
    "Write a short poem about the sea.",
    "แนะนำวิธีอ่านหนังสือสอบให้จำได้นาน",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--answer-budget", type=int, default=400)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    m = PQodeChat(a.checkpoint, a.device)
    parts = [f"# Chat samples: {a.checkpoint}\n\nGreedy, think off, answer budget {a.answer_budget} tokens.\n"]
    for i, p in enumerate(PROMPTS, 1):
        r = generate(m, p, False, 0, a.answer_budget)
        parts.append(f"## {i}. {p}\n\n{r['answer'].strip()}\n")
        print(f"{i}/{len(PROMPTS)}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(parts), encoding="utf-8")
    print("SAMPLES_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
