#!/usr/bin/env python3
r"""Find Thai training documents that contain text from the Thai evaluation sets.

Why: finepdfs-edu (J20) is Thai PDFs crawled up to 2025, and Thai exam papers
(A-level 2568, O-NET, TGAT, TPAT) are published as PDFs. Any of them inside the
training data would make the Thai scores meaningless.

Eval texts (read only to build the deny list; they are never training text):

* ``A-level-68/dataset/all_questions.jsonl``: the user's own A-level 2568 benchmark
* ``eval_reserve/thai_exam``: ThaiExam (A-level, IC, O-NET, TGAT, TPAT1), train + test
* ``eval_reserve/belebele_th``: FLORES passages + questions
* ``eval_reserve/xcopa_th`` and ``eval_reserve/xnli_th``: short sentences; most are
  too short to match, and are included only for completeness

Method: both sides are normalized the same way. NFC, the Thai PDF repair from
``extract_thai_extra.py``, lower case, and all whitespace removed (Thai has no
word spaces, and PDF line breaks land anywhere). Every 40-character window of
every eval text goes into a set. Documents are probed at a stride of 20, so
any shared run of >= 59 characters is always seen. A document is flagged when
it hits **>= 3** windows (about 80+ shared characters), so a single stock
phrase such as an exam instruction line does not flag it. Windows that hit
more than 20 candidate documents are treated as boilerplate (legal formulas
quoted by O-NET social studies, instruction lines) and are not counted.

Output: ``manifests/decontam/thai_exams.deny.h64`` (big-endian uint64 doc hashes,
the same hash as the ``.h64`` sidecars), which ``build_corpus_v2_shards.py``
drops in its dedup pass, plus a report with examples per eval set.
"""

from __future__ import annotations

import gzip
import io
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq
import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_thai_extra import repair_thai  # noqa: E402
from scripts.corpus_queue.extract_to_jsonl import OUT, hash64, now_utc  # noqa: E402

EVAL = Path(r"D:\PQode\M2Data\eval_reserve")
ALEVEL = REPO.parent / "A-level-68" / "dataset" / "all_questions.jsonl"
DENY_DIR = Path(r"D:\PQode\M2Data\manifests\decontam")
SOURCES = ("J02", "J20", "J21", "J22", "J23", "J24")
WIN, STRIDE, MIN_HITS, MAX_DF = 40, 20, 3, 20
_DROP = re.compile(r"[\s\u200b\u200c\u200d\ufeff]+")


def norm(text: str) -> str:
    text = repair_thai(unicodedata.normalize("NFC", text or ""))
    return _DROP.sub("", text).lower()


def eval_texts() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for line in ALEVEL.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        choices = r.get("choices") or []
        if isinstance(choices, dict):
            choices = list(choices.values())
        out.append(("alevel68", r.get("question", "") + "".join(map(str, choices))))
    for path in sorted((EVAL / "thai_exam" / "data").glob("*/*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            out.append((f"thai_exam/{path.parent.name}", r.get("question", "") +
                        "".join(str(r.get(k) or "") for k in "abcde")))
    for line in (EVAL / "belebele_th" / "data" / "tha_Thai.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out.append(("belebele_th", r.get("flores_passage", "")))
        out.append(("belebele_th", r.get("question", "")))
    for path in sorted((EVAL / "xcopa_th").glob("th/*.parquet")) + [p for p in sorted((EVAL / "xnli_th").glob("th/*.parquet")) if "train" not in p.name]:
        name = "xcopa_th" if "xcopa" in str(path) else "xnli_th"
        for r in pq.read_table(path).to_pylist():
            out.append((name, " ".join(str(v) for v in r.values() if isinstance(v, str))))
    return out


# hash(window) -> stable window id. Python's str hash is salted per process, so
# ids (assigned in a fixed enumeration order) are what crosses process lines.
_WINDOWS: dict[int, int] = {}
_NAMES: list[str] = []


def _init() -> None:
    for name, text in eval_texts():
        t = norm(text)
        for i in range(0, len(t) - WIN + 1):
            key = hash(t[i:i + WIN])
            if key not in _WINDOWS:
                _WINDOWS[key] = len(_NAMES)
                _NAMES.append(name)


def scan_file(path_str: str) -> dict:
    path = Path(path_str)
    deny: list[int] = []
    hits_by_set: Counter = Counter()
    examples: list[dict] = []
    n = 0
    with path.open("rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as st:
        for line in io.TextIOWrapper(st, encoding="utf-8"):
            if not line.strip():
                continue
            text = json.loads(line)["text"]
            n += 1
            t = norm(text)
            hit_windows = []
            for i in range(0, len(t) - WIN + 1, STRIDE):
                wid = _WINDOWS.get(hash(t[i:i + WIN]))
                if wid is not None:
                    hit_windows.append(wid)
            if len(hit_windows) >= MIN_HITS:
                deny.append({"h": hash64(text), "w": hit_windows, "head": text[:200], "file": path.name})
    return {"source": path.parent.name, "file": path.name, "docs": n, "candidates": deny}


def main() -> int:
    started = time.time()
    files = [str(p) for s in SOURCES for p in sorted((OUT / s).glob("*.jsonl.zst"))]
    print(f"{len(files)} files from {SOURCES}", flush=True)
    _init()  # same enumeration as the workers, for id -> eval-set names
    with Pool(8, initializer=_init) as pool:
        results = pool.map(scan_file, files, chunksize=1)
    DENY_DIR.mkdir(parents=True, exist_ok=True)
    # Boilerplate filter: an eval window found in more than MAX_DF candidate documents is a
    # stock phrase (legal formula, exam instruction), not leaked exam text. Measured 2026-10-02:
    # without it, O-NET law passages flagged ~30k local-ordinance documents.
    df: Counter = Counter()
    for r in results:
        for c in r["candidates"]:
            df.update(set(c["w"]))
    boiler = {w for w, k in df.items() if k > MAX_DF}
    deny_set: set[int] = set()
    by_source: Counter = Counter()
    by_eval: Counter = Counter()
    examples: list[dict] = []
    for r in results:
        for c in r["candidates"]:
            real = [w for w in c["w"] if w not in boiler]
            if len(real) >= MIN_HITS:
                deny_set.add(c["h"])
                by_source[r["source"]] += 1
                top = Counter(_NAMES[w] for w in real).most_common(1)[0][0]
                by_eval[top] += 1
                if len(examples) < 40:
                    examples.append({"file": c["file"], "eval": top, "hits": len(real), "head": c["head"]})
    deny = sorted(deny_set)
    (DENY_DIR / "thai_exams.deny.h64").write_bytes(b"".join(h.to_bytes(8, "big") for h in deny))
    report = {
        "rule": f"{WIN}-char windows of normalized text, probe stride {STRIDE}, flag at >= {MIN_HITS} hits",
        "sources": list(SOURCES), "docs_scanned": sum(r["docs"] for r in results),
        "flagged": len(deny), "flagged_by_source": dict(by_source), "flagged_by_eval": dict(by_eval),
        "boilerplate_windows_ignored": len(boiler), "max_df": MAX_DF,
        "examples": examples,
        "not_scanned": "English sources and the Gate-D Thai Wikipedia pack (exam text is Thai and PDF-borne)",
        "elapsed_seconds": round(time.time() - started, 1), "finished_utc": now_utc(),
    }
    (DENY_DIR / "thai_exams.report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("docs_scanned", "flagged", "flagged_by_source", "flagged_by_eval")},
                     ensure_ascii=False), flush=True)
    print("THAI DECONTAM DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

