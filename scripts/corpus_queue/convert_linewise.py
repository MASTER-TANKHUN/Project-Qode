#!/usr/bin/env python3
r"""Convert the user's own Linewise e-learning site (Python 148 lessons, C 60 lessons, MCQ banks,
Junior real-job tasks) into pretrain documents and SFT pairs. User 2026-10-02: "ทั้งหมดเลย".

Source: ``D:/PQode/my_own_Ui_dataset/linewise-elearning-final`` (read live through node, so any
later lesson edit is picked up). Out: ``D:/PQode/M2Data/work/LINEWISE_V1/``

* ``pretrain_docs.jsonl``  one doc per lesson (Thai + English sections, example, walkthrough,
  pitfalls, practice with starter and tests), per MCQ stage bank, per Junior task.
* ``sft.jsonl``            chat pairs: practice -> verified solution (only where a reference
  passes every test, re-run here), MCQ -> answer + why, "explain <topic>" -> concept,
  Junior brief -> reference solution.
* ``practice_unsolved.jsonl``  practices with no verified reference (prompt, starter, tests),
  waiting for solutions.
* ``receipt.json``

Tier S (the user's own material). Not a benchmark source; decontam still runs in the builder.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

SITE = Path(r"D:\PQode\my_own_Ui_dataset\linewise-elearning-final")
OUT = Path(r"D:\PQode\M2Data\work\LINEWISE_V1")
GRADER = Path(os.environ.get("TEMP", "")) / "lw" / "grade.py"   # the audit grader (mirror of pyworker.js)

DUMP_JS = r"""
global.window = {};
require(process.argv[2] + "/js/curriculum.js");
require(process.argv[2] + "/js/curriculum-c.js");
require("fs").writeFileSync(process.argv[3], JSON.stringify({py: window.LINEWISE_COURSE, c: window.LINEWISE_C_COURSE}), "utf8");
"""


def load_site() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        js, out = Path(tmp) / "dump.js", Path(tmp) / "site.json"
        js.write_text(DUMP_JS, encoding="utf-8")
        subprocess.run(["node", str(js), SITE.as_posix(), str(out)], check=True)
        return json.loads(out.read_text(encoding="utf-8"))


def code_of(example) -> str:
    return example if isinstance(example, str) else (example or {}).get("code", "")


def section(title: str, body) -> str:
    if not body:
        return ""
    if isinstance(body, list):
        body = "\n".join(f"- {x}" for x in body)
    return f"## {title}\n\n{body.strip()}\n"


def tests_text(practice: dict) -> str:
    # one test per line: readable, and far fewer tokens than an indented dump
    rows = [json.dumps(t, ensure_ascii=False) for t in practice.get("tests", [])]
    return "[\n" + ",\n".join(rows) + "\n]"


def lesson_doc(lesson: dict, lang: str, course: str) -> str:
    fence = "python" if lang == "python" else "c"
    p = lesson.get("practice") or {}
    parts = [
        f"# {course} บทที่ {lesson['id']}: {lesson.get('titleTh', '')}",
        f"*{lesson.get('titleEn', '')}* · ระดับ {lesson.get('stage', '')}\n",
        section("เป้าหมาย", lesson.get("focusTh")), section("Goal", lesson.get("focusEn")),
        section("แนวคิด", lesson.get("conceptTh")), section("Concept", lesson.get("conceptEn")),
        section("ภาพในหัว", lesson.get("mentalTh")), section("Mental model", lesson.get("mentalEn")),
        section("ประเด็นสำคัญ", lesson.get("keyPointsTh")), section("Key points", lesson.get("keyPointsEn")),
        f"## ตัวอย่างโค้ด\n\n```{fence}\n{code_of(lesson.get('example')).rstrip()}\n```\n",
        section("อธิบายตัวอย่างทีละขั้น", lesson.get("exampleWalkthroughTh")),
        section("Walkthrough", lesson.get("exampleWalkthroughEn")),
        section("กับดักที่พบบ่อย", lesson.get("pitfallTh")), section("Common pitfalls", lesson.get("pitfallEn")),
        section("เคล็ดลับการฝึก", lesson.get("practiceTipTh")), section("Practice tip", lesson.get("practiceTipEn")),
    ]
    if p:
        parts.append(f"## แบบฝึกหัด\n\n{p.get('promptTh', '')}\n\n{p.get('promptEn', '')}\n\n"
                     f"```{fence}\n{p.get('starter', '').rstrip()}\n```\n\nชุดทดสอบ:\n```json\n{tests_text(p)}\n```\n")
        if solution:
            parts.append(f"## เฉลยแบบฝึกหัด\n\n```{fence}\n{solution.rstrip()}\n```\n")
    return "\n".join(x for x in parts if x).strip() + "\n"


def mcq_doc(stage: str, items: list[dict]) -> str:
    out = [f"# แบบทดสอบ Python ระดับ {stage} (Python quiz, {stage})\n"]
    for i, q in enumerate(items, 1):
        opts = "\n".join(f"{'ABCD'[j]}. {o}" for j, o in enumerate(q["options"]))
        ans = q["answer"]
        why_th = "\n".join(f"- {'ABCD'[j]}: {w}" for j, w in enumerate(q.get("whyTh", [])))
        out.append(f"## ข้อ {i}\n\n{q['qTh']}\n\n{q.get('qEn', '')}\n\n{opts}\n\n"
                   f"**คำตอบ: {'ABCD'[ans]}. {q['options'][ans]}**\n\nเหตุผลของแต่ละตัวเลือก:\n{why_th}\n")
    return "\n".join(out)


def grade(code: str, practice: dict) -> bool:
    """Run the audit grader on (code, practice) in a subprocess; True if every test passes."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump({"code": code, "p": practice}, fh, ensure_ascii=False)
        name = fh.name
    try:
        r = subprocess.run([sys.executable, str(GRADER), "one", name], capture_output=True, text=True,
                           timeout=30, encoding="utf-8", errors="replace")
        line = (r.stdout.strip().splitlines() or ["null"])[-1]
        res = json.loads(line) if line.startswith("[") else None
        return bool(res and not res[1] and res[0] and all(res[0]) and len(res[0]) == len(practice.get("tests", [])))
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(name)


def junior_tasks() -> list[dict]:
    tasks = []
    root = SITE / "junior-real-job"
    for d in sorted(p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"J\d+", p.name)):
        files = {}
        for f in sorted(d.rglob("*")):
            if not f.is_file() or "__pycache__" in f.parts or ".pytest_cache" in f.parts:
                continue
            if f.stat().st_size > 200_000:
                continue
            try:
                files[f.relative_to(d).as_posix()] = f.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
        tasks.append({"id": d.name, "files": files})
    return tasks


def lang_of(path: str) -> str:
    ext = path.rsplit(".", 1)[-1]
    return {"py": "python", "md": "markdown", "csv": "csv", "json": "json", "txt": "text"}.get(ext, "")


def main() -> int:
    site = load_site()
    py, c = site["py"], site["c"]
    OUT.mkdir(parents=True, exist_ok=True)
    docs, sft, unsolved = [], [], []
    stats = Counter()

    for lesson in py["lessons"]:
        docs.append({"text": lesson_doc(lesson, "python", "Python"), "kind": "lesson_python", "id": lesson["id"]})
        p = lesson["practice"]
        ex = code_of(lesson["example"])
        fn = p.get("fn")
        solved = bool(fn and re.search(r"\bdef\s+" + re.escape(fn) + r"\b", ex) and grade(ex, p))
        if solved:
            sft.append({"messages": [
                {"role": "user", "content": f"{p['promptTh']}\n\n```python\n{p['starter'].rstrip()}\n```"},
                {"role": "assistant", "content": f"```python\n{ex.rstrip()}\n```"}],
                "kind": "practice_solution", "course": "python", "id": lesson["id"]})
            stats["python_practice_solved"] += 1
        else:
            unsolved.append({"course": "python", "id": lesson["id"], "titleTh": lesson["titleTh"], "practice": p})
            stats["python_practice_unsolved"] += 1
        if lesson.get("conceptTh"):
            sft.append({"messages": [
                {"role": "user", "content": f"อธิบายเรื่อง \"{lesson['titleTh']}\" ใน Python ให้หน่อยครับ"},
                {"role": "assistant", "content": lesson["conceptTh"].strip()}],
                "kind": "explain", "course": "python", "id": lesson["id"]})

    for lesson in c["lessons"]:
        docs.append({"text": lesson_doc(lesson, "c", "ภาษา C"), "kind": "lesson_c", "id": lesson["id"]})
        unsolved.append({"course": "c", "id": lesson["id"], "titleTh": lesson["titleTh"], "practice": lesson["practice"]})
        stats["c_practice_unsolved"] += 1
        if lesson.get("conceptTh"):
            sft.append({"messages": [
                {"role": "user", "content": f"อธิบายเรื่อง \"{lesson['titleTh']}\" ในภาษา C ให้หน่อยครับ"},
                {"role": "assistant", "content": lesson["conceptTh"].strip()}],
                "kind": "explain", "course": "c", "id": lesson["id"]})

    for stage, items in py["mcq"].items():
        docs.append({"text": mcq_doc(stage, items), "kind": "mcq_bank", "id": stage})
        for q in items:
            opts = "\n".join(f"{'ABCD'[j]}. {o}" for j, o in enumerate(q["options"]))
            a = q["answer"]
            why = (q.get("whyTh") or [""] * 4)[a]
            sft.append({"messages": [
                {"role": "user", "content": f"{q['qTh']}\n\n{opts}"},
                {"role": "assistant", "content": f"ตอบ {'ABCD'[a]}. {q['options'][a]}\n\n{why}"}],
                "kind": "mcq", "course": "python", "id": stage})
            stats["mcq"] += 1

    for task in junior_tasks():
        f = task["files"]
        body = [f"# งานจริงระดับ Junior {task['id']}\n"]
        for path, text in f.items():
            body.append(f"## {path}\n\n```{lang_of(path)}\n{text.rstrip()}\n```\n" if not path.endswith(".md")
                        else f"## {path}\n\n{text.strip()}\n")
        docs.append({"text": "\n".join(body), "kind": "junior_task", "id": task["id"]})
        brief = f.get("brief.md")
        refs = {k: v for k, v in f.items() if k.startswith("reference_solution/")}
        starters = {k: v for k, v in f.items() if k.startswith("starter/")}
        if brief and refs:
            user = brief.strip() + "".join(f"\n\n`{k}`:\n```{lang_of(k)}\n{v.rstrip()}\n```" for k, v in starters.items())
            answer = "\n\n".join(f"`{k.split('/', 1)[1]}`:\n```{lang_of(k)}\n{v.rstrip()}\n```" for k, v in refs.items())
            sft.append({"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
                        "kind": "junior_solution", "course": "python", "id": task["id"]})
            stats["junior_solved"] += 1

    for name, rows in (("pretrain_docs", docs), ("sft", sft), ("practice_unsolved", unsolved)):
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    receipt = {"source": str(SITE), "pretrain_docs": len(docs),
               "pretrain_chars": sum(len(d["text"]) for d in docs),
               "sft_pairs": len(sft), "sft_by_kind": dict(Counter(r["kind"] for r in sft)),
               "practice_unsolved": len(unsolved), "stats": dict(stats), "tier": "S (user's own material)"}
    (OUT / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
