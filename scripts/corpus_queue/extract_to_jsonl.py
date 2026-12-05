#!/usr/bin/env python3
"""Raw acquisition slices -> one normalized, hashed, license-filtered document stream.

Every source arrives in a different container (parquet, jsonl, zstd-jsonl, a git
work tree) with a different idea of where the text lives.  This stage erases
that difference and nothing else: no dedup, no mixing, no sampling.  Those are
separate passes because they need *global* knowledge, and a stage that both
transforms and decides cannot be re-run for one source without re-running all
of them.

Output per input file:

    <out>/<JOB>/<name>.jsonl.zst   {"text","src","domain","lang","id"} per line
    <out>/<JOB>/<name>.h64         uint64 array, one per emitted doc, in order

The ``.h64`` sidecar is what makes the later global dedup possible without
holding 30M Python strings in RAM: dedup sorts uint64 arrays instead.  It is a
truncated sha256 of the *normalized* text, so it is stable across re-runs and
across machines.

Filters applied here, and only these:

* **license**, where the source carries per-document licenses.  WangchanLION
  ships a ``license`` field and ``dataset_lang.md`` measures ~1.56% NC-family
  documents that must not enter a commercially usable corpus.  Rows whose
  license is missing or unrecognized are **dropped**, not admitted: the corpus
  plan's rule is that unresolved rights are rejected rather than guessed.
* **minimum length**, to drop navigation stubs.
* **quality score**, where the source ships one it was built around.

Anything requiring cross-document knowledge is deliberately absent.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import zstandard as zstd

RAW = Path(r"D:\PQode\M2Data\raw")
OUT = Path(r"D:\PQode\M2Data\extracted")
RECEIPTS = Path(r"D:\PQode\M2Data\manifests\CORPUS_QUEUE_V1")

# License families that may not enter a commercial corpus. Matched case- and
# separator-insensitively against the source's own license string.
LICENSE_DENY = ("nc", "noncommercial", "non-commercial", "nd", "noderiv", "sa-nc")
LICENSE_ALLOW_PREFIX = ("cc0", "cc-by", "ccby", "publicdomain", "public-domain", "pd", "mit",
                        "apache", "bsd", "odc-by", "odcby", "unlicense", "isc")

MIN_CHARS = 200


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:,.1f} {unit}"
        n /= 1024.0
    return f"{n:,.1f} PB"


_TRAILING = re.compile(r"[ \t\u00a0]+$", re.MULTILINE)
_NL = re.compile(r"\n{3,}")


def normalize(text: str) -> str:
    """NFC, newline normalization, trailing-whitespace strip. Nothing else.

    An earlier revision also collapsed every run of spaces and tabs to a single
    space. For prose that is harmless; for code it is destruction. Python's
    indentation *is* its block structure, so a corpus normalized that way
    teaches a model that Python indents by exactly one space and gives it no way
    to learn nesting at all. It also flattens aligned assignments, markdown code
    fences, and every indented example inside a textbook or a Stack Exchange
    answer.

    Horizontal whitespace is therefore left exactly as the source wrote it. What
    remains is what the original comment was actually for: CRLF and lone CR
    become ``\\n`` so the tokenizer never spends vocabulary distinguishing them,
    trailing whitespace goes so two copies of a page differing only in invisible
    characters hash the same, and runs of blank lines collapse to one.
    """
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = _TRAILING.sub("", text)
    text = _NL.sub("\n\n", text)
    return text.strip()


def hash64(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def license_ok(value: Any) -> bool:
    if value is None:
        return False
    token = re.sub(r"[^a-z0-9]", "", str(value).lower())
    spaced = str(value).lower()
    if any(bad in spaced for bad in ("noncommercial", "non-commercial", "noderiv", "-nd", "-nc")):
        return False
    if re.search(r"\bnc\b|\bnd\b", spaced):
        return False
    return any(token.startswith(p.replace("-", "")) for p in LICENSE_ALLOW_PREFIX)


# ---------------------------------------------------------------------------
# Source specs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceSpec:
    job: str
    domain: str          # web / books / encyclopedic / academic / math / synthetic / reasoning / code
    lang: str            # en / th / mul / code
    text_fields: tuple[str, ...] = ("text",)
    join: str = "\n\n"
    license_field: str | None = None
    license_in_metadata: bool = False
    min_chars: int = MIN_CHARS
    score_field: str | None = None
    min_score: float | None = None
    glob: str = "**/*.parquet"
    #: Column holding the source's own per-document quality score, if it ships
    #: one. Recorded to a ``.q8`` sidecar rather than used to drop rows here:
    #: the 40M rung wants only the top band, but 360M/676M need the volume, and
    #: throwing the lower band away at extraction would make that irreversible.
    #: Selection is a read-time decision; acquisition keeps everything.
    quality_field: str | None = None
    #: Uniform tier for sources with no per-document score. Same 0-5 scale.
    quality_tier: int = 3


SPECS: dict[str, SourceSpec] = {
    # FineWeb-Edu and FineMath both ship int_score 1-5 from their own quality
    # classifier. Measured on the downloaded slice, FineWeb-Edu sample-10BT is
    # 86.7% score-3 by token; score-4+ is 13.9%. That spread is the single
    # biggest quality lever available, so the score travels with the document.
    "J01": SourceSpec("J01", "web", "en", glob="**/*.parquet", quality_field="int_score"),
    "J02": SourceSpec("J02", "curated", "th", license_field="license",
                      license_in_metadata=True, glob="**/*.parquet", quality_tier=4),
    "J03": SourceSpec("J03", "math", "en", glob="**/*.parquet", quality_field="int_score"),
    "J04": SourceSpec("J04", "academic", "en", glob="**/*.zst", quality_tier=3),
    "J05": SourceSpec("J05", "synthetic", "en", glob="**/*.parquet", quality_tier=3),
    "J06": SourceSpec("J06", "encyclopedic", "en", text_fields=("title", "text"),
                      glob="**/*.parquet", quality_tier=4),
    # Kept extractable, but excluded from every mix: OpenR1-Math-220k is built
    # from NuminaMath 1.5, and its own `source` column is 72.2% olympiads and
    # 3.9% amc_aime. dataset_knowledge.md §3.3 forbids corpora *derived from*
    # MATH/AIME/Olympiad by name. Deleting it would lose the evidence; the mix
    # is where it is refused.
    "J07": SourceSpec("J07", "reasoning", "en", text_fields=("problem", "solution"),
                      min_chars=80, glob="**/*.parquet", quality_tier=0),
    "J08": SourceSpec("J08", "web", "th", glob="**/*.jsonl", quality_tier=2),
    "J10": SourceSpec("J10", "textbook", "en", glob="**/*.gz", quality_tier=5),
    # open-phi/textbooks puts the body in `markdown`, not `text`. The first
    # extraction of it emitted zero documents and reported EMPTY rather than
    # PASS, which is the only reason this was caught.
    "J11": SourceSpec("J11", "textbook", "en", text_fields=("markdown",),
                      glob="**/*.parquet", quality_tier=4),
    "J12": SourceSpec("J12", "qa", "en", glob="**/*.gz", quality_tier=3),
}

# Source-file extensions worth training on, for the git work trees. Everything
# else (lockfiles, images, minified bundles, snapshots) is excluded by omission
# rather than by a deny list, because a deny list silently admits whatever is
# new next year.
CODE_EXT = {
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".vue": "vue", ".svelte": "svelte", ".css": "css", ".scss": "css",
    ".json": "json", ".md": "markdown", ".yml": "yaml", ".yaml": "yaml",
}
CODE_SKIP_DIRS = {
    "node_modules", "dist", "build", "out", ".git", "coverage", "vendor",
    "third_party", "fixtures", "__snapshots__", ".next", ".nuxt", "lib-esm",
    "generated", "gen", "baselines", "testdata",
}
CODE_SKIP_NAMES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "composer.lock"}
CODE_MAX_BYTES = 512 * 1024

# Prose-first extension map for the engineering-practice repos and the
# hand-made sets. eng-practices and the Rust book are almost entirely markdown,
# and the TypeScript Handbook is markdown with embedded code -- treating them
# with the code map would keep the samples and throw away the explanation,
# which is the only part those repositories exist for.
PROSE_EXT = {
    ".md": "markdown", ".mdx": "markdown", ".rst": "markdown", ".txt": "text",
    ".ts": "typescript", ".tsx": "typescript", ".js": "javascript",
    ".py": "python", ".rs": "rust", ".go": "go", ".java": "java",
    ".cc": "cpp", ".cpp": "cpp", ".h": "c", ".sh": "shell",
    ".html": "html", ".css": "css", ".svg": "svg", ".jsx": "javascript",
}

#: Jobs whose raw form is a directory tree rather than a container file.
#: (raw subdirectory, quality tier, extension map)
TREE_JOBS: dict[str, tuple[str, int, dict[str, str]]] = {
    "J09": ("J09_ts_web", 4, CODE_EXT),
    "J13": ("J13_practice", 5, PROSE_EXT),
    "J14": ("J14_handmade", 5, PROSE_EXT),
}
CODE_MIN_BYTES = 200


def looks_generated(text: str, path: str) -> bool:
    """Path rules plus the two content heuristics the corpus plan names.

    ``@generated`` / ``DO NOT EDIT`` markers, and abnormal mean line length --
    a minified bundle is one 300 KB line, and it teaches a 16k tokenizer
    nothing except that some files are soup.
    """
    head = text[:4096]
    if "DO NOT EDIT" in head or "@generated" in head or "auto-generated" in head.lower():
        return True
    if ".min." in path:
        return True
    lines = text.count("\n") + 1
    if len(text) / lines > 400:
        return True
    return False


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def read_parquet(path: Path) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    handle = pq.ParquetFile(path)
    for batch in handle.iter_batches(batch_size=2048):
        yield from batch.to_pylist()


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("rb") as raw:
        for line in io.TextIOWrapper(raw, encoding="utf-8", errors="replace"):
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def read_gz_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Common Pile ships dolma-format .json.gz: one JSON object per line."""
    import gzip

    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def read_zst_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as raw, dctx.stream_reader(raw) as stream:
        for line in io.TextIOWrapper(stream, encoding="utf-8", errors="replace"):
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def reader_for(path: Path) -> Callable[[Path], Iterator[dict[str, Any]]]:
    if path.suffix == ".parquet":
        return read_parquet
    if path.suffix == ".zst":
        return read_zst_jsonl
    if path.suffix == ".gz":
        return read_gz_jsonl
    return read_jsonl


# ---------------------------------------------------------------------------


@dataclass
class Counters:
    seen: int = 0
    emitted: int = 0
    dropped_short: int = 0
    dropped_license: int = 0
    dropped_empty: int = 0
    dropped_score: int = 0
    dropped_generated: int = 0
    bytes_out: int = 0
    per_license: dict[str, int] = field(default_factory=dict)
    per_tier: dict[int, int] = field(default_factory=dict)


def extract_records(spec: SourceSpec, path: Path, out_base: Path, counters: Counters) -> None:
    reader = reader_for(path)
    cctx = zstd.ZstdCompressor(level=6, threads=-1)
    hashes = bytearray()
    tiers = bytearray()
    out_jsonl = out_base.with_suffix(".jsonl.zst")
    out_h64 = out_base.with_suffix(".h64")
    out_q8 = out_base.with_suffix(".q8")

    tmp_jsonl = out_jsonl.with_name(out_jsonl.name + ".incomplete")
    with tmp_jsonl.open("wb") as fh, cctx.stream_writer(fh) as writer:
        for row in reader(path):
            counters.seen += 1

            if spec.license_field:
                holder = row.get("metadata") or {} if spec.license_in_metadata else row
                value = holder.get(spec.license_field) if isinstance(holder, dict) else None
                key = str(value)
                counters.per_license[key] = counters.per_license.get(key, 0) + 1
                if not license_ok(value):
                    counters.dropped_license += 1
                    continue

            if spec.score_field and spec.min_score is not None:
                score = row.get(spec.score_field)
                if score is None or float(score) < spec.min_score:
                    counters.dropped_score += 1
                    continue

            parts = []
            for fieldname in spec.text_fields:
                value = row.get(fieldname)
                if isinstance(value, str) and value.strip():
                    parts.append(value)
            if not parts:
                counters.dropped_empty += 1
                continue

            text = normalize(spec.join.join(parts))
            if len(text) < spec.min_chars:
                counters.dropped_short += 1
                continue

            tier = spec.quality_tier
            if spec.quality_field:
                raw = row.get(spec.quality_field)
                if raw is not None:
                    tier = max(0, min(255, int(raw)))

            record = {
                "text": text,
                "src": spec.job,
                "domain": spec.domain,
                "lang": spec.lang,
                "q": tier,
                "id": str(row.get("id") or row.get("url") or f"{path.name}:{counters.seen}"),
            }
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            blob = line.encode("utf-8")
            writer.write(blob)
            hashes += hash64(text).to_bytes(8, "big")
            tiers.append(tier)
            counters.per_tier[tier] = counters.per_tier.get(tier, 0) + 1
            counters.emitted += 1
            counters.bytes_out += len(text.encode("utf-8"))

    os.replace(tmp_jsonl, out_jsonl)
    out_h64.write_bytes(bytes(hashes))
    out_q8.write_bytes(bytes(tiers))


def extract_git_tree(root: Path, out_base: Path, counters: Counters, *,
                     src: str = "J09", tier: int = 4,
                     extensions: dict[str, str] | None = None) -> None:
    """One directory tree -> one shard of source documents, path-prefixed.

    Shared by the cloned repositories and by the hand-written local sets:
    both are "a folder of files a person wrote", and the generated/vendored
    filters that matter for one matter for the other.
    """
    extensions = extensions or CODE_EXT
    cctx = zstd.ZstdCompressor(level=6, threads=-1)
    hashes = bytearray()
    tiers = bytearray()
    out_jsonl = out_base.with_suffix(".jsonl.zst")
    tmp_jsonl = out_jsonl.with_name(out_jsonl.name + ".incomplete")
    repo_name = root.name.replace("__", "/")

    with tmp_jsonl.open("wb") as fh, cctx.stream_writer(fh) as writer:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if any(part in CODE_SKIP_DIRS for part in path.parts):
                continue
            if path.name in CODE_SKIP_NAMES:
                continue
            language = extensions.get(path.suffix.lower())
            if language is None:
                continue
            size = path.stat().st_size
            if size < CODE_MIN_BYTES or size > CODE_MAX_BYTES:
                counters.dropped_short += 1
                continue
            counters.seen += 1
            try:
                raw = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                counters.dropped_empty += 1
                continue
            rel = path.relative_to(root).as_posix()
            if looks_generated(raw, rel):
                counters.dropped_generated += 1
                continue
            text = normalize(f"# {repo_name}/{rel}\n\n{raw}")
            if len(text) < MIN_CHARS:
                counters.dropped_short += 1
                continue
            record = {"text": text, "src": src, "domain": "code",
                      "lang": language, "q": tier, "id": f"{repo_name}/{rel}"}
            writer.write((json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
            hashes += hash64(text).to_bytes(8, "big")
            tiers.append(tier)
            counters.per_tier[tier] = counters.per_tier.get(tier, 0) + 1
            counters.emitted += 1
            counters.bytes_out += len(text.encode("utf-8"))

    os.replace(tmp_jsonl, out_jsonl)
    out_base.with_suffix(".h64").write_bytes(bytes(hashes))
    # The .q8 sidecar has to exist for every source, not just the ones with a
    # per-document score: the mixer indexes hashes and tiers positionally, so a
    # tree that wrote hashes but no tiers would desynchronize the two arrays for
    # every component after it.
    out_base.with_suffix(".q8").write_bytes(bytes(tiers))


def run_job(job: str, raw_root: Path, out_root: Path, limit: int | None) -> dict[str, Any]:
    started = time.time()
    counters = Counters()
    out_dir = out_root / job
    out_dir.mkdir(parents=True, exist_ok=True)

    if job in TREE_JOBS:
        raw_name, tier, extensions = TREE_JOBS[job]
        src = raw_root / raw_name
        trees = sorted(p for p in src.iterdir() if p.is_dir()) if src.is_dir() else []
        if not trees:
            return {"job": job, "status": "SKIP", "reason": f"no work trees under {src}"}
        for index, tree in enumerate(trees):
            out_base = out_dir / tree.name
            if out_base.with_suffix(".jsonl.zst").exists():
                continue
            # A staged set can be a folder of files or a single jsonl already in
            # document form (PQR's repair traces). Both are "one directory, one
            # output shard"; only the reader differs.
            loose = sorted(tree.glob("*.jsonl"))
            if loose and not any(p.is_dir() for p in tree.iterdir()):
                spec = SourceSpec(job, "repair", "code", quality_tier=tier, min_chars=80)
                for path in loose:
                    extract_records(spec, path, out_dir / path.stem, counters)
            else:
                extract_git_tree(tree, out_base, counters, src=job, tier=tier,
                                 extensions=extensions)
            print(f"  [{job}] {index + 1}/{len(trees)} {tree.name}: "
                  f"{counters.emitted:,} docs, {human(counters.bytes_out)}", flush=True)
    else:
        spec = SPECS[job]
        src = raw_root / job
        files = sorted(src.glob(spec.glob)) if src.is_dir() else []
        if limit:
            files = files[:limit]
        if not files:
            return {"job": job, "status": "SKIP", "reason": f"no inputs matching {spec.glob} under {src}"}
        for index, path in enumerate(files):
            out_base = out_dir / path.stem
            if out_base.with_suffix(".jsonl.zst").exists():
                continue
            extract_records(spec, path, out_base, counters)
            print(f"  [{job}] {index + 1}/{len(files)} {path.name}: "
                  f"{counters.emitted:,} docs, {human(counters.bytes_out)}", flush=True)

    elapsed = time.time() - started

    # What is on disk, not what this invocation happened to do. Re-running the
    # extractor over a finished source processes nothing and emits nothing --
    # which is success, not failure. Reporting it as EMPTY made the pipeline's
    # extract stage exit non-zero the moment every source was already done, and
    # stopped the whole chain right before packing.
    on_disk_docs = sum(p.stat().st_size for p in out_dir.glob("*.q8"))
    on_disk_files = len(list(out_dir.glob("*.jsonl.zst")))

    # Carry the previous run's byte total forward when this run emitted nothing,
    # so a no-op re-run cannot erase the measurement.
    previous_receipt = RECEIPTS / f"{job}.extract.json"
    previous_text_bytes = 0
    if previous_receipt.is_file():
        try:
            previous_text_bytes = int(
                json.loads(previous_receipt.read_text(encoding="utf-8")).get("text_bytes") or 0
            )
        except (json.JSONDecodeError, ValueError, TypeError):
            previous_text_bytes = 0
    if counters.emitted:
        status = "PASS"
    elif on_disk_files:
        status = "SKIP"          # already extracted; nothing left to do
    else:
        status = "EMPTY"         # inputs were read and produced no documents

    receipt = {
        "job": job,
        "status": status,
        "documents_on_disk": on_disk_docs,
        "files_on_disk": on_disk_files,
        "docs_emitted_this_run": counters.emitted,
        "domain": SPECS[job].domain if job in SPECS else "code",
        "lang": SPECS[job].lang if job in SPECS else "code",
        "quality_tier": TREE_JOBS[job][1] if job in TREE_JOBS else SPECS[job].quality_tier,
        "docs_seen": counters.seen,
        "docs_emitted": counters.emitted,
        # Per-run, and named so. A re-run over a finished source emits nothing,
        # and an earlier revision let that zero overwrite the cumulative
        # `text_bytes` in the receipt -- which then read as "this source is
        # empty" to anything doing corpus arithmetic later. The on-disk totals
        # above are the ones to size a corpus from.
        "text_bytes_this_run": counters.bytes_out,
        "text_bytes": counters.bytes_out if counters.emitted else previous_text_bytes,
        "dropped": {
            "too_short": counters.dropped_short,
            "license": counters.dropped_license,
            "empty": counters.dropped_empty,
            "low_score": counters.dropped_score,
            "generated": counters.dropped_generated,
        },
        "license_histogram": dict(sorted(counters.per_license.items(),
                                         key=lambda kv: -kv[1])[:20]) or None,
        "quality_tier_histogram": {str(k): v for k, v in sorted(counters.per_tier.items())},
        "out_dir": str(out_dir),
        "elapsed_seconds": round(elapsed, 1),
        "finished_utc": now_utc(),
    }
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    (RECEIPTS / f"{job}.extract.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", nargs="*", default=None, help="job ids; default = every job with raw data")
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit-files", type=int, default=None, help="first N input files per job (smoke)")
    args = ap.parse_args()

    jobs = args.jobs or (list(SPECS) + list(TREE_JOBS))
    overall = {}
    failed = 0
    for job in jobs:
        print(f"[extract] {job} ...", flush=True)
        receipt = run_job(job, args.raw, args.out, args.limit_files)
        overall[job] = receipt
        status = receipt["status"]
        if status == "PASS":
            print(f"[extract] {job} PASS  {receipt['docs_emitted']:,} docs  "
                  f"{human(receipt['text_bytes'])}  {receipt['elapsed_seconds']}s", flush=True)
        elif status == "SKIP":
            print(f"[extract] {job} SKIP  already extracted: "
                  f"{receipt.get('files_on_disk', 0)} files, "
                  f"{receipt.get('documents_on_disk', 0):,} docs on disk", flush=True)
        else:
            print(f"[extract] {job} {status}  {receipt.get('reason','')}", flush=True)
            if status == "EMPTY":
                failed = 1

    total_docs = sum(r.get("docs_emitted", 0) for r in overall.values())
    total_bytes = sum(r.get("text_bytes", 0) for r in overall.values())
    print(f"\n[extract] TOTAL {total_docs:,} docs  {human(total_bytes)} of text", flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(main())
