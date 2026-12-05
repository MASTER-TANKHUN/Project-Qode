#!/usr/bin/env python3
r"""SFT3 parts from the user's own corpora (user picks 2026-12-02) -> D:/PQode/M2Data/work/sft3_parts/.

    python scripts/corpus_queue/prep_sft3_own.py

* j46_<project>  own projects from J46 (SentinelDesk + the others), "file" and "git_commit" kinds only, as
                 completion rows like kibo7th: prompt "# <project>/<path>[ (part k/n)]", completion = the text.
* own_ui         D:/PQode/my_own_Ui_dataset (the user's site designs): html/css/js/md files, hidden folders
                 (.freebuff = made with an AI tool) skipped; re-indented copies from OWN_SITES_RECOVERED_V1 win
                 over the one-line originals; other files with a mean line > 400 chars are skipped (minified).
* hand_code      claude_code_v1 (6 languages) + claude_code_v2 python (python_fixed copy when one exists).
Kibo7th is already its own source (kibo7th) and is skipped here.
"""

from __future__ import annotations

import io
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prep_sft2_parts import J46, pieces  # noqa: E402

OUT = Path("D:/PQode/M2Data/work/sft3_parts")
UI = Path("D:/PQode/my_own_Ui_dataset")
UI_RECOVERED = Path("D:/PQode/M2Data/work/OWN_SITES_RECOVERED_V1/docs.jsonl")
CC = Path("D:/PQode/M2Data/raw")
UI_EXT = {".html", ".css", ".js", ".md"}
CODE_EXT = {".py", ".c", ".h", ".cpp", ".hpp", ".cs", ".java", ".js", ".ts", ".rs"}
STATS: Counter = Counter()


def completion_rows(rid: str, head: str, body: str) -> list[dict]:
    parts = pieces(body)
    return [{"id": f"{rid}#{k}", "group": rid, "format": "completion",
             "prompt": f"{head}{f' (part {k}/{len(parts)})' if len(parts) > 1 else ''}\n", "completion": part}
            for k, part in enumerate(parts, 1)]


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows):,} rows, {sum(len(r['completion']) for r in rows) / 1e6:.2f}M chars", flush=True)


def j46() -> None:
    import zstandard
    by: dict[str, list[dict]] = {}
    with J46.open("rb") as fh:
        for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
            r = json.loads(line)
            proj = r.get("project")
            if proj == "Kibo7th" or r.get("kind") not in ("file", "git_commit"):
                continue
            head, _, body = r["text"].lstrip("\ufeff").partition("\n")
            if not head.startswith("# ") or not body.strip():
                STATS["j46_skipped"] += 1
                continue
            by.setdefault(proj, []).extend(completion_rows(r["id"], head, body.lstrip("\ufeff")))
    for proj, rows in sorted(by.items()):
        write(f"j46_{proj}", rows)


def own_ui() -> None:
    rec = {}
    for l in UI_RECOVERED.open(encoding="utf-8"):
        head, _, body = json.loads(l)["text"].partition("\n")
        rec[head[2:].strip()] = body.lstrip("\n")
    rows = []
    for p in sorted(UI.rglob("*")):
        rel = p.relative_to(UI.parent).as_posix()
        if not p.is_file() or p.suffix.lower() not in UI_EXT or any(s.startswith(".") for s in p.parts[len(UI.parts):]):
            continue
        body = rec.get(rel)
        if body is None:
            body = p.read_text(encoding="utf-8", errors="replace")
            lines = body.splitlines() or [""]
            if sum(map(len, lines)) / len(lines) > 400:
                STATS["ui_minified_skipped"] += 1
                continue
        if body.strip():
            rows += completion_rows(f"ui:{rel}", f"# {rel}", body)
    write("own_ui", rows)


def hand_code() -> None:
    rows = []
    v1 = CC / "claude_code_v1"
    for p in sorted(v1.rglob("*")):
        if p.is_file() and p.suffix in CODE_EXT:
            rows += completion_rows(f"cc1:{p.relative_to(v1).as_posix()}", f"# {p.relative_to(v1).as_posix()}",
                                    p.read_text(encoding="utf-8"))
    v2 = CC / "claude_code_v2"
    for p in sorted((v2 / "python").glob("*.py")):
        fixed = v2 / "python_fixed" / p.name
        src = fixed if fixed.is_file() else p
        STATS["cc2_fixed_used"] += src is fixed
        rows += completion_rows(f"cc2:{p.name}", f"# python/{p.name}", src.read_text(encoding="utf-8"))
    write("hand_code", rows)


if __name__ == "__main__":
    j46()
    own_ui()
    hand_code()
    print(dict(STATS))
    print("PREP_SFT3_OWN_DONE")
