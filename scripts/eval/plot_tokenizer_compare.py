#!/usr/bin/env python3
"""PNG of tokenizer_compare.json for the post / model card: tokens for the same content, QTok-16k vs Qwen3."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORK = Path("D:/PQode/M2Data/work")
d = json.loads((WORK / "tokenizer_compare.json").read_text(encoding="utf-8"))
ours, qwen = d["tokens"]["PQode QTok-16k"], d["tokens"]["Qwen3 (152k)"]  # Qwen2.5 counts are identical
rows = [("thai", "ภาษาไทย"), ("english", "ภาษาอังกฤษ"), ("code", "โค้ด Python")]

plt.rcParams.update({"font.family": "Leelawadee UI", "font.size": 12})
SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
h = 0.36
for i, (key, label) in enumerate(rows):
    y = len(rows) - 1 - i
    for off, val, color in ((h / 2 + 0.02, ours[key], "#2a78d6"), (-h / 2 - 0.02, qwen[key], "#eb6834")):
        ax.barh(y + off, val, height=h, color=color)
        ax.text(val + 1500, y + off, f"{val:,}", va="center", color=INK, fontsize=11)
    diff = (ours[key] / qwen[key] - 1) * 100
    ax.text(-2000, y - 0.42, f"{'น้อยกว่า' if diff < 0 else 'มากกว่า'} {abs(diff):.0f}%", ha="right", color=MUTED, fontsize=10)
ax.set_yticks(range(len(rows)), [r[1] for r in reversed(rows)], color=INK)
ax.set_xlim(0, max(qwen["thai"], ours["thai"]) * 1.15)
ax.tick_params(axis="x", colors=MUTED)
ax.grid(axis="x", color="#e6e5e1", linewidth=0.8)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel("จำนวน token สำหรับเนื้อหาเดียวกัน (น้อย = ดี)", color=MUTED)
fig.suptitle("Tokenizer: PQode QTok-16k vs Qwen3", x=0.02, ha="left", fontsize=15, color=INK, weight="bold")
ax.set_title("คลังคำ 16,384 vs 151,936 (เล็กกว่า 9 เท่า) · ไทย/อังกฤษ = 488 บทความ FLORES เดียวกัน · โค้ด = HumanEval+ 164 ข้อ",
             loc="left", fontsize=9.5, color=MUTED)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#2a78d6"), plt.Rectangle((0, 0), 1, 1, color="#eb6834")],
          labels=["PQode QTok-16k", "Qwen3 / Qwen2.5"], loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(WORK / "tokenizer_compare.png", dpi=180, facecolor=SURFACE)
print(WORK / "tokenizer_compare.png")
