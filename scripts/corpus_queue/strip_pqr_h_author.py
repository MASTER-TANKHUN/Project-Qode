"""Remove `author_model` and `effort` from every PQR-H json file (user, 2026-10-03: "มันมั่ว").

    python scripts/corpus_queue/strip_pqr_h_author.py

Every *.json under raw/pqr_h_v1 (tier folders, _staging, _legacy). Key order and the 2-space,
non-ASCII-escaped layout are kept. Originals are copied first to work/pqr_h_check/backup_author_fields/.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

RAW = Path("D:/PQode/M2Data/raw/pqr_h_v1")
BACKUP = Path("D:/PQode/M2Data/work/pqr_h_check/backup_author_fields")
FIELDS = ("author_model", "effort")


def main() -> int:
    changed = 0
    for path in sorted(RAW.rglob("*.json")):
        raw = path.read_text(encoding="utf-8")
        d = json.loads(raw)
        if not isinstance(d, dict) or not any(k in d for k in FIELDS):
            continue
        dest = BACKUP / path.relative_to(RAW)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(path, dest)
        for k in FIELDS:
            d.pop(k, None)
        path.write_text(json.dumps(d, ensure_ascii=False, indent=2) + ("\n" if raw.endswith("\n") else ""),
                        encoding="utf-8")
        changed += 1
    left = sum(1 for p in RAW.rglob("*.json") if any(f'"{k}"' in p.read_text(encoding="utf-8") for k in FIELDS))
    print(f"stripped {changed} files; files still carrying the fields: {left}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
