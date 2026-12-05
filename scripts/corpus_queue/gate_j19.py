#!/usr/bin/env python3
r"""J19 -> J19G: the admission gate that J19 code must pass before p676m pretraining.

J19 (``extract_stackv2_edu.py``) graded and cleaned Stack-Edu code. This gate adds
the checks the extractor did not do. It covers **all 13 languages**, not only Python:

1. **Licence.** Rows whose upstream ``license`` is missing or blank are dropped.
2. **Protected eval, registry.** Exact and normalized hashes against the
   protected-eval registry blooms (``configs/protected_eval_registry.yaml``),
   the same check ``build_j19_python_posttrain_replay.py`` runs for Python.
3. **Protected eval, HumanEval+ / MBPP+ overlap.** Whole-file hashes miss a
   benchmark solution pasted inside a larger file, so a file is also blocked
   when it names a benchmark ``entry_point`` *and* shares at least two word
   10-grams with that task's prompt or canonical solution. The benchmark
   files are read only to build this deny list. They never become training text.
4. **Near-duplicates.** Files that are equal once whitespace is removed and the
   ``# repo/path`` header is ignored (forks, vendored copies) are kept once,
   first occurrence in shard order. This is a whole-J19 pass, not per shard.

Survivors are written per language to ``extracted/J19G/<lang>/`` with the usual
``.jsonl.zst`` + ``.h64`` + ``.q8`` sidecars. Per-language folders let
``corpus_mix_v2.yaml`` cap each language with its own weight, so no single
language dominates the code mixture. Tiers are unchanged (S = 5, A = 4).

Run: ``python scripts/corpus_queue/gate_j19.py`` (resumable per pass).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data_pipeline.contamination import ProtectedEvalRegistry  # noqa: E402
from data_pipeline.normalization import normalize_code  # noqa: E402
from scripts.corpus_queue.extract_to_jsonl import OUT, RECEIPTS, hash64, now_utc  # noqa: E402

SRC = OUT / "J19"
DST = OUT / "J19G"
WORK = DST / "_gate"
REGISTRY = REPO / "configs" / "protected_eval_registry.yaml"
BENCH = Path(r"D:\PQode\M2Data\eval_reserve\code_benchmarks\evalplus")
BENCH_FILES = ("HumanEvalPlus-v0.1.10.jsonl.gz", "MbppPlus-v0.2.0.jsonl.gz")
NGRAM = 10
MIN_SHARED = 2
EXAMPLES_PER_REASON = 30

LANG_DIR = {
    "Python": "python", "JavaScript": "javascript", "TypeScript": "typescript", "Java": "java",
    "C": "c", "C++": "cpp", "C#": "csharp", "Go": "go", "Rust": "rust", "PHP": "php",
    "Ruby": "ruby", "Shell": "shell", "Swift": "swift",
}
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_WORDS = re.compile(r"\w+")
_SPACE = re.compile(r"\s+")


def payload_of(text: str) -> str:
    """Strip the ``# repo/path`` header the extractor puts on every file."""
    if text.startswith("# ") and "\n\n" in text:
        return text.split("\n\n", 1)[1]
    return text


def grams(text: str) -> set[int]:
    w = _WORDS.findall(text.lower())
    return {hash(tuple(w[i:i + NGRAM])) for i in range(len(w) - NGRAM + 1)}


# ------------------------------------------------------------ worker state

_REG: ProtectedEvalRegistry | None = None
_BENCH: dict[str, list[tuple[str, set[int]]]] = {}


def _init() -> None:
    global _REG, _BENCH
    _REG = ProtectedEvalRegistry.from_yaml(REGISTRY)
    for name in BENCH_FILES:
        with gzip.open(BENCH / name, "rt", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                g = grams(row.get("prompt", "")) | grams(row.get("canonical_solution", ""))
                _BENCH.setdefault(row["entry_point"], []).append((row["task_id"], g))


def registry_hits(payload: str) -> list[str]:
    exact = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    hits = []
    if exact in _REG.exact_hashes:
        hits.append("registry:exact")
    hits += [f"{b}:exact" for b, (bloom, _t) in _REG.exact_blooms.items() if exact in bloom]
    norm = normalize_code(payload)
    if norm.detection.strip():
        for value in (norm.normalized_hash, hashlib.sha256(norm.detection.encode("utf-8")).hexdigest()):
            if value in _REG.normalized_hashes:
                hits.append("registry:normalized")
            hits += [f"{b}:normalized" for b, (bloom, _t) in _REG.normalized_blooms.items() if value in bloom]
    return hits


def benchmark_hits(payload: str) -> list[str]:
    names = set(_IDENT.findall(payload)) & _BENCH.keys()
    if not names:
        return []
    doc = grams(payload)
    return [task for n in names for task, g in _BENCH[n] if len(doc & g) >= MIN_SHARED]


def iter_records(path: Path):
    with path.open("rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as st:
        for line in io.TextIOWrapper(st, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


# ------------------------------------------------------------ pass 1: scan

def scan(src: str) -> dict:
    path = Path(src)
    out = WORK / path.name.replace(".jsonl.zst", ".scan.npz")
    meta_path = out.with_suffix(".json")
    if out.exists() and meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    status, nhash = [], []
    counters: Counter = Counter()
    examples: list[dict] = []
    for rec in iter_records(path):
        payload = payload_of(rec["text"])
        lic = rec.get("license")
        reason = ""
        if not isinstance(lic, str) or not lic.strip():
            reason = "missing_license"
        else:
            hits = registry_hits(payload) or benchmark_hits(payload)
            if hits:
                reason = "protected_eval"
                if sum(1 for e in examples if e["reason"] == reason) < EXAMPLES_PER_REASON:
                    examples.append({"reason": reason, "hits": hits[:5], "lang": rec.get("lang"),
                                     "path": rec["text"].split("\n", 1)[0][2:], "head": payload[:300]})
        counters[reason or "pass"] += 1
        status.append(0 if not reason else 1 if reason == "missing_license" else 2)
        nhash.append(hash64(_SPACE.sub("", payload)))
    np.savez(out, status=np.array(status, np.uint8), nhash=np.array(nhash, np.uint64))
    meta = {"file": path.name, "counters": dict(counters), "examples": examples}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"scanned {path.name}: {dict(counters)}", flush=True)
    return meta


# ------------------------------------------------------------ pass 2: write

def write(task: tuple[str, str]) -> dict:
    src, keep_file = task
    path = Path(src)
    keep = np.load(keep_file)
    done = WORK / path.name.replace(".jsonl.zst", ".write.json")
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    stem = path.name.replace(".jsonl.zst", "")
    sinks: dict[str, dict] = {}
    langs: Counter = Counter()
    tiers: Counter = Counter()
    nbytes = 0
    for i, rec in enumerate(iter_records(path)):
        if not keep[i]:
            continue
        lang_dir = LANG_DIR.get(rec.get("lang"), "other")
        sink = sinks.get(lang_dir)
        if sink is None:
            d = DST / lang_dir
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / f"{stem}.jsonl.zst.incomplete"
            fh = tmp.open("wb")
            sink = sinks[lang_dir] = {"dir": d, "tmp": tmp, "fh": fh,
                                      "w": zstd.ZstdCompressor(level=6).stream_writer(fh),
                                      "h": bytearray(), "q": bytearray()}
        rec["src"] = "J19G"
        text = rec["text"]
        sink["w"].write((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        sink["h"] += hash64(text).to_bytes(8, "big")
        sink["q"].append(int(rec.get("q", 4)))
        langs[lang_dir] += 1
        tiers[str(rec.get("q", 4))] += 1
        nbytes += len(text.encode("utf-8"))
    for lang_dir, s in sinks.items():
        s["w"].close()
        final = s["dir"] / f"{stem}.jsonl.zst"
        os.replace(s["tmp"], final)
        (s["dir"] / f"{stem}.h64").write_bytes(bytes(s["h"]))
        (s["dir"] / f"{stem}.q8").write_bytes(bytes(s["q"]))
    result = {"file": path.name, "languages": dict(langs), "tiers": dict(tiers), "text_bytes": nbytes}
    done.write_text(json.dumps(result), encoding="utf-8")
    print(f"wrote {path.name}: {sum(langs.values()):,} docs", flush=True)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--files", nargs="*", help="only these J19 shard names (smoke test; skips dedup receipt)")
    args = ap.parse_args()
    started = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    srcs = sorted(SRC.glob("*.jsonl.zst"))
    if args.files:
        srcs = [p for p in srcs if p.name in args.files]
    print(f"[1/3] scan {len(srcs)} shards", flush=True)
    with Pool(args.workers, initializer=_init) as pool:
        metas = pool.map(scan, [str(p) for p in srcs], chunksize=1)

    print("[2/3] whole-J19 near-duplicate pass", flush=True)
    # Vectorized: one np.unique over every passing file's hash, first occurrence
    # in shard order wins. (A Python set loop over 5.6M files took ~minutes/shard.)
    scans = [np.load(WORK / p.name.replace(".jsonl.zst", ".scan.npz")) for p in srcs]
    passing = [s["status"] == 0 for s in scans]
    hashes = np.concatenate([s["nhash"][m] for s, m in zip(scans, passing)])
    _, first = np.unique(hashes, return_index=True)
    unique = np.zeros(hashes.size, dtype=bool)
    unique[first] = True
    dup = int(hashes.size - first.size)
    tasks = []
    cursor = 0
    for p, m in zip(srcs, passing):
        keep = m.copy()
        n = int(m.sum())
        keep[np.flatnonzero(m)] = unique[cursor:cursor + n]
        cursor += n
        keep_file = WORK / p.name.replace(".jsonl.zst", ".keep.npy")
        np.save(keep_file, keep)
        tasks.append((str(p), str(keep_file)))
    print(f"  near-duplicates dropped: {dup:,}", flush=True)

    print("[3/3] write per-language J19G", flush=True)
    with Pool(args.workers) as pool:
        results = pool.map(write, tasks, chunksize=1)

    total: Counter = Counter()
    langs: Counter = Counter()
    tiers: Counter = Counter()
    with (DST / "J19G.review.jsonl").open("w", encoding="utf-8") as rv:
        for m in metas:
            total.update(m["counters"])
            for e in m["examples"]:
                rv.write(json.dumps(e, ensure_ascii=False) + "\n")
    for r in results:
        langs.update(r["languages"])
        tiers.update(r["tiers"])
    receipt = {
        "job": "J19G", "status": "PASS" if langs else "EMPTY", "source": "J19 (extract_stackv2_edu.py)",
        "scanned": sum(total.values()), "missing_license": total["missing_license"],
        "protected_eval": total["protected_eval"], "near_duplicates": dup,
        "docs_emitted": sum(langs.values()), "text_bytes": sum(r["text_bytes"] for r in results),
        "languages": dict(langs.most_common()), "quality_tier_histogram": dict(tiers),
        "rules": {
            "license": "missing/blank upstream license dropped",
            "protected_eval_registry": f"exact + normalized hash blooms, {REGISTRY.name}",
            "protected_eval_overlap": f"entry_point named and >= {MIN_SHARED} shared word {NGRAM}-grams with "
                                      f"HumanEval+ / MBPP+ prompt or canonical solution",
            "near_dedup": "whitespace-stripped payload hash, header ignored, first occurrence kept",
        },
        "out_dir": str(DST), "elapsed_seconds": round(time.time() - started, 1), "finished_utc": now_utc(),
    }
    if not args.files:
        (RECEIPTS / "J19G.gate.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("scanned", "missing_license", "protected_eval", "near_duplicates",
                                              "docs_emitted", "languages")}, indent=1), flush=True)
    print("J19G ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
