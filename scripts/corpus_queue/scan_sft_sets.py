#!/usr/bin/env python3
r"""Scan the own post-train sets for defects before SFT (user, 2026-10-03). Read-only.

Checks every string in every row:
* CJK characters (the model must never learn to slip into Chinese/Japanese)
* U+FFFD replacement characters (broken decoding)
* placeholder text (TODO/FIXME, lorem ipsum, [INSERT ...], <placeholder>, "..." as a whole line)
* exact duplicate rows (same normalised JSON)
* Thai assistant turns ending in ครับ (voice rule: default ค่ะ/คะ; only flagged, the restyle pass fixes it)

Output: work/sft_scan/report.json (counts + up to 5 examples per check per set).
"""

from __future__ import annotations

import glob
import hashlib
import json
import re
import sys
from pathlib import Path

D = "D:/PQode/M2Data"
SETS = {
    "realworld": [f"{D}/raw/realworld_v1/work.jsonl"],
    "identity": sorted(glob.glob(f"{D}/raw/identity_v1/identity_batch*.jsonl")),
    "pqr_h": sorted(glob.glob(f"{D}/raw/pqr_h_v1/*/*.json")),
    "mutation_handcode": sorted(glob.glob(f"{D}/mutation_handcode_v1/*/items.jsonl")),
    "mutation_pqrh": [f"{D}/mutation_pqrh_v1/items.jsonl"],
    "function_eos": [f"{D}/work/FUNCTION_EOS_V2/functions.jsonl"],
}
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
PLACEHOLDER = re.compile(r"\b(TODO|FIXME|lorem ipsum)\b|\[INSERT[^\]]*\]|<placeholder>|^\s*\.\.\.\s*$", re.I | re.M)
OUT = Path(f"{D}/work/sft_scan")


def strings(v, path=""):
    if isinstance(v, str):
        yield path, v
    elif isinstance(v, dict):
        for k, x in v.items():
            yield from strings(x, f"{path}.{k}")
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from strings(x, f"{path}[{i}]")


def rows(files):
    for f in files:
        p = Path(f)
        if not p.is_file():
            continue
        if p.suffix == ".json":
            yield f"{p.parent.name}/{p.name}", json.loads(p.read_text(encoding="utf-8"))
            continue
        for i, line in enumerate(p.open(encoding="utf-8"), 1):
            if line.strip():
                yield f"{p.name}:{i}", json.loads(line)


def scan(files):
    res = {"rows": 0, "cjk": [], "fffd": [], "placeholder": [], "duplicate": [], "thai_khrap": []}
    seen = {}
    for where, row in rows(files):
        res["rows"] += 1
        key = hashlib.sha1(json.dumps({k: v for k, v in row.items() if k != "id"}, sort_keys=True,
                                      ensure_ascii=False).encode()).hexdigest()
        if key in seen:
            res["duplicate"].append(f"{where} = {seen[key]}")
        seen.setdefault(key, where)
        for path, s in strings(row):
            m = CJK.search(s)
            if m:
                res["cjk"].append(f"{where} {path}: ...{s[max(0, m.start() - 30):m.end() + 30]}...")
            if "\ufffd" in s:
                res["fffd"].append(f"{where} {path}")
            # code fields may legitimately contain "..." or TODO inside strings; only prose fields count
            if not re.search(r"solution|code|tests|reference|completion|prompt\b", path):
                m = PLACEHOLDER.search(s)
                if m:
                    res["placeholder"].append(f"{where} {path}: {m.group(0)!r}")
        for msg in row.get("messages", []) if isinstance(row.get("messages"), list) else []:
            c = msg.get("content") if isinstance(msg, dict) else None
            if msg.get("role") == "assistant" and isinstance(c, str) and re.search(r"[\u0e00-\u0e7f]", c) \
                    and re.search(r"ครับ", c):
                res["thai_khrap"].append(where)
                break
    return res


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, files in SETS.items():
        r = scan(files)
        report[name] = {k: (len(v) if isinstance(v, list) else v) for k, v in r.items()}
        report[name]["examples"] = {k: v[:5] for k, v in r.items() if isinstance(v, list) and v}
        print(name, {k: report[name][k] for k in r}, flush=True)
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SFT SCAN DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
