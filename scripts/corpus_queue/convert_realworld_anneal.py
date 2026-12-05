#!/usr/bin/env python3
r"""J45 ``realworld_chat``: the 1,000 teacher-written real-world conversations as anneal documents.

Source is the voice-fixed merge (1-500 pass of 2026-10-04 + 501-1000 pass of 2026-10-24), Docker-validated.
Every row is rendered in the PQode1 chat layout (thinking, tool calls, tool results) with ``render_chat``.
Held rows use the same id hash as ``build_sft_v1.py`` and are left out, so the SFT held split stays unseen.
Rows with CJK text (build_sft_v1 drops them too) or a special-token spelling are dropped.
Run ``decontam_anneal.py realworld J45`` afterwards.

    python scripts/corpus_queue/convert_realworld_anneal.py [--verify-chat N]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.corpus_queue.build_sft_v1 import CJK, REALWORLD_FIX, clean_messages, held_by_hash  # noqa: E402
from scripts.corpus_queue.extract_to_jsonl import OUT, hash64  # noqa: E402
from train.anneal_render import contains_special_spelling, render_chat  # noqa: E402

JOB, NAME, TIER = "J45", "realworld_chat", 4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-chat", type=int, default=0, help="check N sampled rows token for token")
    args = ap.parse_args()
    rows = [json.loads(l) for l in REALWORLD_FIX.open(encoding="utf-8") if l.strip()]
    assert len(rows) == 1000 and len({r["id"] for r in rows}) == 1000, len(rows)
    out_dir = OUT / JOB
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / NAME
    hashes, kept, drops, per_lang, chars = bytearray(), [], Counter(), Counter(), 0
    with base.with_suffix(".jsonl.zst").open("wb") as fh, zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
        for r in rows:
            if held_by_hash(r["id"]):
                drops["held"] += 1
                continue
            msgs = clean_messages(r["messages"])
            flat = json.dumps(msgs, ensure_ascii=False)
            if CJK.search(flat):
                drops["cjk"] += 1
                continue
            if contains_special_spelling(flat):
                drops["special_spelling"] += 1
                continue
            text = render_chat(msgs, effort=r.get("effort", "auto"))
            row = {"text": text, "src": JOB, "domain": "chat", "lang": r.get("lang", "th"), "q": TIER,
                   "id": r["id"], "category": r.get("category"), "difficulty": r.get("difficulty")}
            w.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
            hashes += hash64(text).to_bytes(8, "big")
            kept.append((r, msgs))
            per_lang[row["lang"]] += 1
            chars += len(text)
    base.with_suffix(".h64").write_bytes(bytes(hashes))
    base.with_suffix(".q8").write_bytes(bytes([TIER]) * len(kept))
    report = {"job": JOB, "docs": len(kept), "chars": chars, "per_lang": dict(per_lang), "drops": dict(drops)}
    if args.verify_chat:
        from train.anneal_render import matches_chat_format
        from train.tokenizer_qtok import load_qtok
        tok = load_qtok()
        sample = random.Random(0).sample(kept, min(args.verify_chat, len(kept)))
        report["verify_chat"] = f"{sum(matches_chat_format(tok, m, effort=r.get('effort', 'auto')) for r, m in sample)}/{len(sample)}"
    (out_dir / f"_report_{NAME}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report), flush=True)
    print("REALWORLD ANNEAL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
