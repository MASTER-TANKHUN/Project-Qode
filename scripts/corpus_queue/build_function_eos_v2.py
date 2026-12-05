#!/usr/bin/env python3
r"""Function completion with EOS, v2: 32,000 HumanEval-shaped Python functions (user 2026-10-02).

GPT's v1 (``PYTHON_FUNCTION_COMPLETION_V1_2048``) drew 8,000 functions at random from 46k files, most
without a docstring, so the prompt rarely looked like HumanEval (signature + docstring -> body). v2
draws from J19G Python (685k files, licence-gated, and already screened against HumanEval+/MBPP+ by
the J19 gate), keeps only functions that HumanEval resembles, and writes two views:

* ``work/FUNCTION_EOS_V2/functions.jsonl``: ``prompt`` (decorators + signature + docstring) and
  ``completion`` (the body) for SFT, where only the completion and the EOS carry loss.
* ``extracted/J32/function_eos.jsonl.zst``: prompt + completion as one document for the anneal. The
  corpus builder frames each document as BOS ... EOS, so every one ends in a real EOS right after the
  function, which is the habit HumanEval needs.

Kept: a top-level function or a method with a docstring of at least 3 words, a body of 2-60 lines
after the docstring, not a test (``test_*``), not a dunder, not just ``pass``/``...``/``raise
NotImplementedError``. Deduplicated on the normalised body, then 32,000 picked by a stable hash with
at most 3 per file. Validation = 5% of files.
"""

from __future__ import annotations

import ast
import glob
import hashlib
import io
import json
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import OUT, RECEIPTS, hash64, now_utc  # noqa: E402

SRC = OUT / "J19G" / "python"
WORK = Path(r"D:\PQode\M2Data\work\FUNCTION_EOS_V2")
JOB = "J32"
TARGET = 32_000
PER_FILE = 3
VAL_PER_MILLE = 50


def is_docstring(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) \
        and isinstance(node.value.value, str)


def trivial(body: list[ast.stmt]) -> bool:
    if len(body) != 1:
        return False
    b = body[0]
    if isinstance(b, ast.Pass):
        return True
    if isinstance(b, ast.Expr) and isinstance(getattr(b, "value", None), ast.Constant) and b.value.value is ...:
        return True
    return isinstance(b, ast.Raise) and "NotImplementedError" in ast.dump(b)


def functions_in(text: str, doc_id: str) -> list[dict]:
    head, _, src = text.partition("\n")
    src = src.lstrip("\n")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(src)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return []
    lines = src.splitlines(keepends=True)
    out = []
    parents = [(n, None) for n in tree.body]
    for node, owner in [(n, None) for n in tree.body] + [
            (m, c) for c in tree.body if isinstance(c, ast.ClassDef) for m in c.body]:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        name = node.name
        if name.startswith("test") or (name.startswith("__") and name.endswith("__")):
            continue
        if not node.body or not is_docstring(node.body[0]) or len(node.body) < 2:
            continue
        doc = node.body[0].value.value.strip()
        if len(doc.split()) < 3 or trivial(node.body[1:]):
            continue
        start = min([node.lineno, *[d.lineno for d in node.decorator_list]]) - 1
        body_start = node.body[1].lineno - 1
        end = node.end_lineno
        if not (2 <= end - body_start <= 60):
            continue
        prompt = "".join(lines[start:body_start])
        completion = "".join(lines[body_start:end])
        if owner is not None:
            # methods: dedent so the prompt starts at column 0, as HumanEval does
            indent = len(prompt) - len(prompt.lstrip(" "))
            prompt = "".join(l[indent:] if l.startswith(" " * indent) else l for l in prompt.splitlines(keepends=True))
            completion = "".join(l[indent:] if l.startswith(" " * indent) else l
                                 for l in completion.splitlines(keepends=True))
        norm = re.sub(r"\s+", " ", completion).strip()
        out.append({"doc": doc_id, "name": name, "method_of": owner.name if owner else None,
                    "prompt": prompt, "completion": completion.rstrip() + "\n",
                    "body_hash": hashlib.sha1(norm.encode()).hexdigest(),
                    "rank": hashlib.sha256(f"{doc_id}:{node.lineno}:{name}".encode()).hexdigest()})
    return out


def scan_file(path: str) -> tuple[list[dict], int]:
    found, files = [], 0
    with open(path, "rb") as fh:
        for line in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
            rec = json.loads(line)
            files += 1
            fns = functions_in(rec["text"], rec.get("id") or hashlib.sha1(rec["text"][:200].encode()).hexdigest())
            for f in fns:
                f["license"] = rec.get("license")
            found.extend(fns)
    return found, files


def main() -> int:
    started = time.time()
    files = sorted(glob.glob(str(SRC / "*.jsonl.zst")))
    cands, n_files = [], 0
    with ProcessPoolExecutor(max_workers=10) as pool:
        for found, n in pool.map(scan_file, files):
            cands.extend(found)
            n_files += n
            print(f"scanned {n_files:,} files, {len(cands):,} candidate functions", flush=True)
    seen, per_file, chosen = set(), {}, []
    for c in sorted(cands, key=lambda c: c["rank"]):
        if c["body_hash"] in seen or per_file.get(c["doc"], 0) >= PER_FILE:
            continue
        seen.add(c["body_hash"])
        per_file[c["doc"]] = per_file.get(c["doc"], 0) + 1
        chosen.append(c)
        if len(chosen) >= TARGET:
            break
    WORK.mkdir(parents=True, exist_ok=True)
    out_dir = OUT / JOB
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes, tiers = bytearray(), bytearray()
    n_val = 0
    with (WORK / "functions.jsonl").open("w", encoding="utf-8") as sft, \
            (out_dir / "function_eos.jsonl.zst").open("wb") as fh, \
            zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
        for c in chosen:
            split = "validation" if int(hashlib.sha256(c["doc"].encode()).hexdigest()[:8], 16) % 1000 < VAL_PER_MILLE \
                else "train"
            n_val += split == "validation"
            row = {"prompt": c["prompt"], "completion": c["completion"], "split": split, "name": c["name"],
                   "method_of": c["method_of"], "doc": c["doc"], "license": c["license"]}
            sft.write(json.dumps(row, ensure_ascii=False) + "\n")
            if split == "train":
                text = c["prompt"] + c["completion"]
                w.write((json.dumps({"text": text, "src": JOB, "domain": "code", "lang": "Python", "q": 5,
                                     "license": c["license"]}, ensure_ascii=False, separators=(",", ":")) + "\n")
                        .encode("utf-8"))
                hashes += hash64(text).to_bytes(8, "big")
                tiers.append(5)
    (out_dir / "function_eos.h64").write_bytes(bytes(hashes))
    (out_dir / "function_eos.q8").write_bytes(bytes(tiers))
    receipt = {"job": JOB, "status": "PASS", "files_scanned": n_files, "candidates": len(cands),
               "unique_bodies": len(seen), "chosen": len(chosen), "validation": n_val,
               "documents_on_disk": len(chosen) - n_val, "files_on_disk": 1,
               "methods": sum(1 for c in chosen if c["method_of"]),
               "rule": "docstring>=3 words, body 2-60 lines, no tests/dunders/trivial, <=3 per file, body dedup",
               "elapsed_seconds": round(time.time() - started, 1), "finished_utc": now_utc()}
    (RECEIPTS / f"{JOB}.extract.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (WORK / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
