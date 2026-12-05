#!/usr/bin/env python3
r"""Turn the new SFT2 pools into rows build_sft_676m.py --profile sft2 reads (D:/PQode/M2Data/sft2_parts/).

    python scripts/corpus_queue/prep_sft2_parts.py            # all parts
    python scripts/corpus_queue/prep_sft2_parts.py --selftest

Parts (SFT2_PLAN.md):
* gemini_v1      Gemini Thai chats after the 2026-11-30 review; 100 rows held out untouched (memorise check).
* rollouts_r1    SFT1 think-on answers that passed the gym verifiers; each also as a think-off copy (same group).
* kibo7th        own project files as completion rows, long files cut into pieces at line ends.
* pqr_code_v5    PQR-Code traces as segment rows: loss only on the segments the record marks trainable.
* arith          short exact arithmetic in Thai and English (row 14), answers computed here.
* hand_v1        hand-written declines, live-fact "don't know", format following and multi-turn recall.

Prefix rule: effort low turns with no thinking get an empty thinking string, so the rows end in the same
<think></think> pair the web chat and the code bench send. Since 2026-12-01 (report.md P2) ONLY effort low:
an empty think on medium/high collapsed SFT2-old's thinking; the builder turns such rows into effort auto.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from scripts.corpus_queue import sft2_hand_rows as hand  # noqa: E402

D = Path("D:/PQode/M2Data")
OUT = D / "sft2_parts"
GEMINI = D / "raw/chat_gemini_v1"
J46 = D / "extracted/J46/own_projects.jsonl.zst"
PQR = REPO / "md for extra m2/PQR-Code/PQR-Train.production.execution-gated.v5.jsonl"
WEB_TOOLS = ("You can call these tools. To call one, reply with <tool_call>{\"name\": ..., \"arguments\": {...}} and nothing else. "
             "Call a tool only when it is really needed; otherwise answer directly.\n"
             "- web_search(query: str): search the web; returns titles and short snippets.\n"
             "- calculator(expression: str): evaluate an arithmetic expression (+ - * / ^ and parentheses); "
             "several expressions may be separated by commas.\n"
             "- ask_user(question: str): ask the user for missing information.\n"
             "- self_compact(): summarise the conversation when it becomes too long.")
OTHER_SYSTEMS = ["ตอบสั้น ๆ เป็นกันเอง", "You are a helpful assistant.", "ตอบเป็นภาษาไทยเสมอ"]
PIECE_CHARS = 18_000  # Thai-heavy text is ~0.55 QTok tokens/char, so a piece stays under the 16K row
# advisor caps high-effort plans at 512 tokens; longer R1-style traces held wrong steps ("largest at 0, 2, 4")
ROLLOUT_THINK_CHARS = 1_500
STATS: Counter = Counter()


def h32(key: str) -> int:
    return int(hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()[:8], 16)


def jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write(name: str, rows) -> int:
    n = 0
    with (OUT / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    STATS[name] = n
    print(f"{name}: {n} rows", flush=True)
    return n


def empty_think(row: dict) -> dict:
    """Effort low only: every assistant turn without thinking gets an empty one (the served prefix).
    Medium/high rows are left as they are; build_sft_676m.think_rule turns any medium/high row lacking real
    thinking into effort auto (report.md P2, user 2026-12-01)."""
    if row.get("effort", "auto") != "low":
        return row
    msgs = [{**m, "thinking": ""} if m["role"] == "assistant" and m.get("thinking") is None else m for m in row["messages"]]
    return {**row, "messages": msgs}


# ------------------------------------------------------------------ gemini
GEMINI_DROP = {"gm1-H-0334"}  # pointless calculator call for 9 + 11 (user agreed 11-30)
GEMINI_FIX = {  # id -> [(old, new)] in assistant content
    "gm1-C-0260": [("หลงใหลใคร่ขอดู", "มิหลงใหลใครขอดู")],  # the standard line of the ไม้ม้วน poem
    "gm1-C-0299": [(", ผิวพรรณ (อันนี้ ร หัน)", "")],  # พรรณ is a different word, not พันธุ์
}


def gemini_fix(r: dict) -> dict | None:
    if r["id"] in GEMINI_DROP:
        STATS["gemini_dropped"] += 1
        return None
    for old, new in GEMINI_FIX.get(r["id"], []):
        msgs, hit = [], False
        for m in r["messages"]:
            if m["role"] == "assistant" and old in (m.get("content") or ""):
                m = {**m, "content": m["content"].replace(old, new)}
                hit = True
            msgs.append(m)
        assert hit, (r["id"], old)
        r = {**r, "messages": msgs}
        STATS["gemini_fixed"] += 1
    return empty_think(r)


def gemini():
    train, held = [], []
    for f in sorted(GEMINI.glob("cat_*.jsonl")):
        for r in jsonl(f):
            r = gemini_fix(r)
            if r is not None:
                (held if h32("gm-hold" + r["id"]) % 40 == 0 else train).append(r)
    write("gemini_v1", train)
    write("gemini_v1_holdout", held)


# ------------------------------------------------------------------ rollouts
def rollouts():
    out = []
    for r in jsonl(D / "rollouts/r1/cands.sft.jsonl"):
        final = r["messages"][-1]
        assert final["role"] == "assistant" and r["messages"][0]["role"] == "user", r["id"]
        user = r["messages"][0]
        if len(final.get("thinking") or "") <= ROLLOUT_THINK_CHARS:
            out.append({"id": r["id"] + ":on", "group": r["id"], "effort": "high", "messages": r["messages"]})
        else:
            STATS["rollout_think_too_long"] += 1
        out.append({"id": r["id"] + ":off", "group": r["id"], "effort": "low",
                    "messages": [user, {"role": "assistant", "thinking": "", "content": final["content"]}]})
    write("rollouts_r1", out)


# ------------------------------------------------------------------ kibo
def pieces(body: str, limit: int = PIECE_CHARS) -> list[str]:
    out, cur = [], ""
    for line in body.splitlines(keepends=True):
        while len(line) > limit:  # one huge line (minified file): hard cut
            if cur:
                out.append(cur)
                cur = ""
            out.append(line[:limit])
            line = line[limit:]
        if len(cur) + len(line) > limit:
            out.append(cur)
            cur = ""
        cur += line
    if cur:
        out.append(cur)
    return out


def kibo():
    import zstandard
    out = []
    with J46.open("rb") as fh:
        for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
            r = json.loads(line)
            if r.get("project") != "Kibo7th" or r.get("kind") == "third_party_permissive":  # own style only
                continue
            head, _, body = r["text"].lstrip("\ufeff").partition("\n")
            body = body.lstrip("\ufeff")
            if not head.startswith("# Kibo7th") or not body.strip():  # "# Kibo7th/<path>" or "# Kibo7th commit <sha>"
                STATS["kibo_skipped"] += 1
                continue
            parts = pieces(body)
            for k, part in enumerate(parts, 1):
                tag = f" (part {k}/{len(parts)})" if len(parts) > 1 else ""
                out.append({"id": f"{r['id']}#{k}", "group": r["id"], "format": "completion",
                            "prompt": f"{head}{tag}\n", "completion": part})
    write("kibo7th", out)


# ------------------------------------------------------------------ PQR-Code v5
def pqr_segments(r: dict) -> list[tuple[str, int]]:
    """(text, learn) covering the whole record text. [U] restates the problem, so it is the prompt (no loss);
    gaps between segments and every segment the record marks untrainable carry no loss."""
    text, at, out = r["text"], 0, []
    for s in sorted(r["segments"], key=lambda s: s["char_start"]):
        if s["char_start"] > at:
            out.append((text[at:s["char_start"]], 0))
        learn = int(bool(s["trainable"]) and s["tag"] != "U")
        out.append((text[s["char_start"]:s["char_end"]], learn))
        at = s["char_end"]
    if at < len(text):
        out.append((text[at:], 0))
    assert "".join(t for t, _ in out) == text
    return out


def pqr():
    out = []
    for r in jsonl(PQR):
        segs = pqr_segments(r)
        if not any(l for _, l in segs):
            STATS["pqr_no_trainable"] += 1
            continue
        out.append({"id": "pqr5:" + r["artifact_id"], "group": "pqr5:" + r["problem_id"], "format": "segments", "segments": segs})
    write("pqr_code_v5", out)


# ------------------------------------------------------------------ arithmetic
OPS = {"+": (lambda a, b: a + b, "บวก", "plus"), "-": (lambda a, b: a - b, "ลบ", "minus"),
       "×": (lambda a, b: a * b, "คูณ", "times"), "÷": (lambda a, b: a // b, "หาร", "divided by")}
ASK_TH = ["{a} {o} {b} = ?", "{a} {o} {b} เท่ากับเท่าไหร่", "{a} {w} {b} ได้เท่าไร", "ช่วยคิดหน่อย {a} {w} {b}",
          "{a}{o}{b}", "{a} {w} {b} เท่ากับ"]
ASK_EN = ["{a} {o} {b} = ?", "What is {a} {w} {b}?", "What's {a} {o} {b}?", "Calculate {a} {o} {b}", "{a}{o}{b}"]
ANS_TH = ["{a} {o} {b} = {r}", "{r} ค่ะ", "ได้ {r} ค่ะ", "{a} {o} {b} = {r} ค่ะ", "เท่ากับ {r} ค่ะ"]
ANS_EN = ["{a} {o} {b} = {r}", "{r}", "It's {r}.", "{a} {o} {b} = {r}."]


def fmt(n: int) -> str:
    return f"{n:,}" if abs(n) >= 10_000 else str(n)


def arith_row(i: int, rng: random.Random) -> dict:
    op = rng.choice(list(OPS))
    big = rng.random() < 0.3
    a, b = rng.randint(0, 999 if big else 20), rng.randint(0, 999 if big else 20)
    if op == "×":
        b = rng.randint(0, 12) if big else b
    if op == "÷":
        b = rng.randint(1, 12)
        a = b * rng.randint(0, 99 if big else 12)
    if op == "-" and rng.random() < 0.7:
        a, b = max(a, b), min(a, b)
    f, w_th, w_en = OPS[op]
    r = f(a, b)
    th = rng.random() < 0.7
    sym = rng.choice([op, "*" if op == "×" else op, "/" if op == "÷" else op])
    v = {"a": fmt(a), "b": fmt(b), "o": sym, "w": w_th if th else w_en, "r": fmt(r)}
    user = rng.choice(ASK_TH if th else ASK_EN).format(**v)
    answer = rng.choice(ANS_TH if th else ANS_EN).format(**v)
    eff = rng.choices(["auto", "low", "medium", "high"], [50, 25, 15, 10])[0]
    msg = {"role": "assistant", "content": answer}
    if eff in ("medium", "high"):
        msg["thinking"] = f"{a} {op} {b} = {r}."
    sysr = rng.random()
    row = {"id": f"arith:{i}", "lang": "th" if th else "en", "effort": eff,
           "messages": [{"role": "user", "content": user}, msg]}
    if sysr >= 0.6:  # 25% tools listed (easy sums still get a direct answer), 15% another short system text
        row["system"] = WEB_TOOLS if sysr < 0.85 else rng.choice(OTHER_SYSTEMS)
    return empty_think(row)


def arith(n: int = 5000):
    rng = random.Random(20261201)
    write("arith", (arith_row(i, rng) for i in range(n)))


# ------------------------------------------------------------------ hand rows
def hand_rows():
    out = []
    for kind, items in (("dec", hand.DECLINE), ("live", hand.LIVE_FACTS), ("fmt", hand.FORMAT), ("rec", hand.RECALL)):
        for it in items:
            turns = it.get("turns") or [("user", it["user"]), ("assistant", it["answer"])]
            msgs = [{"role": r, "content": t} for r, t in turns]
            k = h32(it["id"])
            eff = ["low", "medium", "high"][k % 3]
            # live facts: with tools listed the right move is web_search, so those rows stay tool-free
            sys_b = WEB_TOOLS if kind != "live" and (k >> 2) % 3 == 0 else None
            on = [dict(m) for m in msgs]
            on[-1]["thinking"] = it["think"] if eff != "low" else ""
            out.append({"id": f"hand:{it['id']}:a", "group": it["id"], "effort": "auto", "messages": msgs})
            out.append(empty_think({"id": f"hand:{it['id']}:b", "group": it["id"], "effort": eff, "messages": on,
                                    **({"system": sys_b} if sys_b else {})}))
    for r in out:
        assert not any("ครับ" in (m.get("content") or "") for m in r["messages"] if m["role"] == "assistant"), r["id"]
    write("hand_v1", out)


# ------------------------------------------------------------------ checks
def selftest() -> None:
    row = {"effort": "low", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    assert empty_think(row)["messages"][1]["thinking"] == ""
    assert "thinking" not in empty_think({**row, "effort": "auto"})["messages"][1]
    keep = {**row, "effort": "high", "messages": [row["messages"][0], {"role": "assistant", "thinking": "t", "content": "a"}]}
    assert empty_think(keep)["messages"][1]["thinking"] == "t"
    assert "thinking" not in empty_think({**row, "effort": "high"})["messages"][1], "no empty think on high"
    assert pieces("a\nbb\nccc\n", 4) == ["a\n", "bb\n", "ccc\n"] and "".join(pieces("x" * 9, 4)) == "x" * 9
    rec = {"text": "[U] q\n[C] c\n[X] bad", "segments": [
        {"char_start": 0, "char_end": 5, "tag": "U", "trainable": True},
        {"char_start": 6, "char_end": 11, "tag": "C", "trainable": True},
        {"char_start": 12, "char_end": 19, "tag": "X", "trainable": False}]}
    assert pqr_segments(rec) == [("[U] q", 0), ("\n", 0), ("[C] c", 1), ("\n", 0), ("[X] bad", 0)]
    rng = random.Random(1)
    for i in range(2000):
        r = arith_row(i, rng)
        u, a = r["messages"][0]["content"], r["messages"][1]["content"]
        m = re.search(r"(\d[\d,]*)\s*(?:([-+×÷*/])|(บวก|ลบ|คูณ|หาร|plus|minus|times|divided by))\s*(\d[\d,]*)", u)
        x, y = int(m[1].replace(",", "")), int(m[4].replace(",", ""))
        o = m[2] or {"บวก": "+", "plus": "+", "ลบ": "-", "minus": "-", "คูณ": "×", "times": "×"}.get(m[3], "÷")
        if o in "÷/":
            assert y and x % y == 0, r
        want = {"+": x + y, "-": x - y, "×": x * y, "*": x * y}[o] if o not in "÷/" else x // y
        assert int(re.findall(r"-?\d[\d,]*", a)[-1].replace(",", "")) == want, r
        assert "ครับ" not in a
    print("SELFTEST_OK")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    parts = {"gemini": gemini, "rollouts": rollouts, "kibo": kibo, "pqr": pqr, "arith": arith, "hand": hand_rows}
    for name, fn in parts.items():
        if not a.only or name in a.only:
            fn()
    (OUT / "PREP_RECEIPT.json").write_text(json.dumps(dict(STATS), indent=1), encoding="utf-8")
    print(json.dumps(dict(STATS)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
