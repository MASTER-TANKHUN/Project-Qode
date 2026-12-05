#!/usr/bin/env python3
r"""J51 ``thai_stem_pdf``: science / math / computing documents picked out of J20 (finepdfs-edu Thai), for the ~2B anneal.

User fallback (a), 2026-10-28: ThaiJO turned out ~98% ND or unlicensed (survey 2026-10-29), so the Thai academic
share comes from the best existing Thai PDFs instead, science/math/computing first.

Rule: J20 documents of tier >= 4, >= 3,000 chars, scored by STEM vocabulary: ``density`` = term hits per 1,000
Thai characters, ``distinct`` = how many different terms appear. Kept when distinct >= MIN_DISTINCT and density >=
MIN_DENSITY (a page that says "คอมพิวเตอร์" twelve times is not a textbook; one that uses twenty different terms is).
Tier is kept from J20 (4 or 5). Every kept doc is a copy of a J20 doc, so the builder's exact-hash dedupe would drop
it if both J20 and J51 are drawn in one build -- J51 is meant to REPLACE part of thai_edu_pdf's share, not add to it.

    python scripts/corpus_queue/select_thai_stem_pdf.py            # writes J51 + _report
"""

from __future__ import annotations

import io
import json
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.corpus_queue.extract_to_jsonl import OUT, hash64  # noqa: E402

SRC, JOB = OUT / "J20", "J51"
MIN_CHARS, MIN_DISTINCT, MIN_DENSITY = 3000, 10, 4.0  # calibrated on 4,000 J20 docs 2026-10-29
TERMS = (
    # math
    "สมการ ฟังก์ชัน อนุพันธ์ ปริพันธ์ อินทิกรัล เมทริกซ์ เวกเตอร์ ความน่าจะเป็น ทฤษฎีบท พิสูจน์ ลอการิทึม "
    "ตรีโกณมิติ จำนวนเชิงซ้อน อนุกรม ลิมิต เรขาคณิต พหุนาม เซต ความแปรปรวน ส่วนเบี่ยงเบนมาตรฐาน กราฟ สัมประสิทธิ์ "
    # physics
    "ความเร่ง ความเร็ว โมเมนตัม พลังงานจลน์ พลังงานศักย์ แรงโน้มถ่วง สนามไฟฟ้า สนามแม่เหล็ก กระแสไฟฟ้า ความต่างศักย์ "
    "ความต้านทาน วงจร ความถี่ ความยาวคลื่น แอมพลิจูด ความดัน ความหนาแน่น อุณหภูมิ ความร้อน นิวตัน จูล โฟตอน "
    # chemistry
    "อะตอม โมเลกุล ไอออน อิเล็กตรอน โปรตอน พันธะ ปฏิกิริยา สารละลาย ความเข้มข้น โมล กรด เบส ออกซิเดชัน "
    "ตัวเร่งปฏิกิริยา สมดุลเคมี ตารางธาตุ ไอโซโทป "
    # biology
    "เซลล์ ดีเอ็นเอ อาร์เอ็นเอ โครโมโซม พันธุกรรม ยีน โปรตีน เอนไซม์ ไมโทซิส ไมโอซิส การสังเคราะห์ด้วยแสง "
    "ระบบนิเวศ วิวัฒนาการ ฮอร์โมน แบคทีเรีย ไวรัส "
    # computing / engineering
    "อัลกอริทึม อัลกอริธึม โปรแกรม ตัวแปร ฟังก์ชั่น ฐานข้อมูล เครือข่าย ซอฟต์แวร์ ฮาร์ดแวร์ คอมไพเลอร์ "
    "ภาษาโปรแกรม ไบนารี ตรรกศาสตร์ โครงสร้างข้อมูล อาร์เรย์ ลูป เงื่อนไข หน่วยประมวลผล หน่วยความจำ "
    "ระบบปฏิบัติการ ไมโครคอนโทรลเลอร์ เซนเซอร์ สัญญาณ วิศวกรรม "
    # method
    "สมมติฐาน การทดลอง ตัวแปรต้น ตัวแปรตาม ผลการทดลอง วิเคราะห์ข้อมูล"
).split()
# 2026-10-29 user: Thai to ~150M -> "academic" mode (J52): tier 5 only, other subjects, docs the STEM rule already took
# are left to J51. Usage: python select_thai_stem_pdf.py academic
ACADEMIC_TERMS = (
    # research / textbook structure
    "บทคัดย่อ บทนำ วัตถุประสงค์ ทบทวนวรรณกรรม กรอบแนวคิด วิธีดำเนินการวิจัย ระเบียบวิธีวิจัย กลุ่มตัวอย่าง ประชากร "
    "เครื่องมือที่ใช้ในการวิจัย ผลการวิจัย อภิปรายผล ข้อเสนอแนะ สรุปผล นัยสำคัญทางสถิติ ค่าเฉลี่ย แบบสอบถาม "
    "ทฤษฎี แนวคิด หลักการ นิยาม องค์ประกอบ ปัจจัย กระบวนการ ประสิทธิภาพ "
    # social science / economics / law / politics
    "เศรษฐกิจ เศรษฐศาสตร์ อุปสงค์ อุปทาน เงินเฟ้อ ผลิตภัณฑ์มวลรวม การคลัง นโยบายสาธารณะ รัฐธรรมนูญ นิติบัญญัติ "
    "ตุลาการ ประชาธิปไตย อธิปไตย สังคมวิทยา มานุษยวิทยา ประวัติศาสตร์ โบราณคดี ภูมิศาสตร์ จิตวิทยา ปรัชญา "
    "จริยธรรม วัฒนธรรม ศาสนา ภาษาศาสตร์ วรรณคดี วรรณกรรม ไวยากรณ์ "
    # health / education / management
    "ระบาดวิทยา พยาธิสภาพ สาธารณสุข โภชนาการ เภสัชวิทยา การพยาบาล หลักสูตร การจัดการเรียนรู้ ผลสัมฤทธิ์ทางการเรียน "
    "การบริหาร การจัดการ กลยุทธ์ การตลาด บัญชี การเงิน"
).split()
MODE = sys.argv[1] if len(sys.argv) > 1 else "stem"  # spawn workers get the parent's argv
MIN_TIER = 4
NAME = "thai_stem_pdf"
ACAD_MIN_DISTINCT, ACAD_MIN_DENSITY = 10, 3.0  # calibrated on 8,346 tier-5 docs 2026-10-29: ~10% pass
if MODE == "academic":
    JOB, MIN_TIER, NAME = "J52", 5, "thai_academic_pdf"
TERM_RE = re.compile("|".join(sorted(map(re.escape, TERMS), key=len, reverse=True)))
ACAD_RE = re.compile("|".join(sorted(map(re.escape, ACADEMIC_TERMS), key=len, reverse=True)))
THAI = re.compile(r"[฀-๿]")


def score(text: str, regex: re.Pattern = TERM_RE) -> tuple[float, int]:
    hits = regex.findall(text)
    thai = len(THAI.findall(text)) or 1
    return len(hits) * 1000 / thai, len(set(hits))


def work(path: str) -> tuple[list[str], Counter]:
    p = Path(path)
    q8 = p.with_name(p.name.replace(".jsonl.zst", ".q8")).read_bytes()
    kept, c = [], Counter()
    with p.open("rb") as fh:
        for i, line in enumerate(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8")):
            if q8[i] < MIN_TIER:
                continue
            c["seen_q4plus"] += 1
            d = json.loads(line)
            t = d["text"]
            if len(t) < MIN_CHARS:
                c["short"] += 1
                continue
            density, distinct = score(t)
            stem = distinct >= MIN_DISTINCT and density >= MIN_DENSITY
            if MODE == "academic":
                if stem:  # already in J51
                    c["left_to_j51"] += 1
                    continue
                density, distinct = score(t, ACAD_RE)
                stem = distinct >= ACAD_MIN_DISTINCT and density >= ACAD_MIN_DENSITY
            if stem:
                d["src"], d["stem_density"], d["stem_distinct"] = JOB, round(density, 2), distinct
                kept.append(json.dumps(d, ensure_ascii=False, separators=(",", ":")))
                c[f"kept_q{q8[i]}"] += 1
                c[f"chars_q{q8[i]}"] += len(t)
    return kept, c


def main() -> int:
    files = sorted(str(p) for p in SRC.glob("*.jsonl.zst"))
    out_dir = OUT / JOB
    out_dir.mkdir(parents=True, exist_ok=True)
    total, hashes, tiers = Counter(), bytearray(), bytearray()
    t0 = time.time()
    print(f"[{time.strftime('%F %T')}] START {len(files)} J20 files", flush=True)
    with (out_dir / f"{NAME}.jsonl.zst").open("wb") as fh, zstd.ZstdCompressor(level=6).stream_writer(fh) as w, \
            Pool(7) as pool:
        for i, (kept, c) in enumerate(pool.imap(work, files), 1):
            for row in kept:
                w.write((row + "\n").encode("utf-8"))
                d = json.loads(row)
                hashes += hash64(d["text"]).to_bytes(8, "big")
                tiers.append(d["q"])
            total.update(c)
            print(f"[{time.strftime('%F %T')}] {i}/{len(files)} kept {len(kept)} ({time.time() - t0:.0f}s)", flush=True)
    (out_dir / f"{NAME}.h64").write_bytes(bytes(hashes))
    (out_dir / f"{NAME}.q8").write_bytes(bytes(tiers))
    report = {"job": JOB, "rule": {"min_chars": MIN_CHARS, "min_distinct": MIN_DISTINCT, "min_density": MIN_DENSITY,
                                   "terms": len(TERMS)}, "docs": len(tiers), "stats": dict(total)}
    (out_dir / f"_report_{NAME}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print("THAI STEM DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
