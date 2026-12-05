#!/usr/bin/env python3
r"""Execution-admitted mutations -> training documents, with their provenance attached.

The mutation machine proved something specific about each admitted job: on a
frozen repository snapshot, the original test selection passed twice, one audited
AST change made it fail twice, and both runs produced the same exit code. That is
a *verified* fault-and-symptom pair, which is the thing a code model almost never
sees in a corpus of finished source.

This converts those pairs into documents. Each one carries the failing test
output next to the diff that caused it and the diff that repairs it, so the
association a repair model needs is present in the text rather than implied.

Three things this refuses to blur:

**Phase-order provenance travels with every record.** The V1 runner executed
``original_before -> mutant_first -> mutant_repeat -> original_after``, so its
``original_after`` genuinely observed post-mutation state. The grouped V2 runner
ran both original phases first, so its ``original_after`` proves nothing about
restoration and its baseline is shared across a whole group. Both are usable
training text; only V1 supports the stronger claim. Every record says which it
is, and ``--strict-phase-order`` keeps only V1.

**Quarantine is applied, not described.** A job killed by a signal, or admitted
with no diagnostic output, is dropped: the failure it demonstrates cannot be
read from the record, so the record teaches nothing except that something broke.

**These are not training-admitted by Full-v7's definition.** Full-v7's floor
counts unique jobs that passed lineage, protected-split, minimal-patch, role/loss
mask and tokenizer checks. This script performs the conversion; it does not
confer that status, and the receipt says so.

    python scripts/corpus_queue/build_mutation_training_records.py
    python scripts/corpus_queue/build_mutation_training_records.py --strict-phase-order
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "m2_2arm_40m"
OUT = Path(r"D:\PQode\M2Data\extracted\J17")
RECEIPTS = Path(r"D:\PQode\M2Data\manifests\CORPUS_QUEUE_V1")

# (receipt directory, licence, runner generation). Only repositories that
# actually admitted anything are listed; the rest admitted zero because their
# container image was missing dependencies, not because the candidates were bad.
SOURCES: list[tuple[str, str, str]] = [
    ("mutation_bulk_v7/facebookresearch_hydra", "MIT", "v1_strict"),
    ("mutation_bulk_v7/pydantic_pydantic", "MIT", "v1_strict"),
    ("mutation_bulk_v7_threads1/conan-io_conan", "MIT", "v1_strict"),
    ("mutation_bulk_v7_threads1/dask_dask", "BSD-3-Clause", "v1_strict"),
    ("mutation_bulk_v7_grouped/getmoto_moto", "Apache-2.0", "v2_grouped"),
]

# None of these are SWE-bench source repositories. Asserted here rather than
# assumed, because the acquisition policy resolves this list fail-closed.
SWE_BENCH_REPOS = {
    "django", "requests", "scikit-learn", "matplotlib", "sympy", "flask",
    "pytest", "sphinx", "pylint", "astropy", "xarray", "seaborn",
}

MAX_DIAGNOSTIC_CHARS = 6000
_TRAILING = re.compile(r"[ \t\u00a0]+$", re.MULTILINE)
_NL = re.compile(r"\n{3,}")


def normalize(text: str) -> str:
    """Newlines and trailing whitespace only.

    A diff and a traceback are both whitespace-significant, and the indentation
    is most of what these documents exist to teach. Collapsing runs of spaces
    would leave a repair record whose "fix" does not restore compilable code.
    """
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return _NL.sub("\n\n", _TRAILING.sub("", text)).strip()


def hash64(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def reverse_diff(diff: str) -> str:
    """Turn the fault-injecting diff into the repair.

    A unified diff is reversed by swapping the file headers and flipping every
    +/- body line. Hunk ranges swap with it. This is what ``patch -R`` does, and
    doing it here means the repair is in the document rather than left for the
    reader to derive.
    """
    out = []
    for line in diff.split("\n"):
        if line.startswith("--- "):
            out.append("+++ " + line[4:])
        elif line.startswith("+++ "):
            out.append("--- " + line[4:])
        elif line.startswith("@@"):
            match = re.match(r"@@ -(\S+) \+(\S+) @@(.*)", line)
            out.append(f"@@ -{match.group(2)} +{match.group(1)} @@{match.group(3)}" if match else line)
        elif line.startswith("+"):
            out.append("-" + line[1:])
        elif line.startswith("-"):
            out.append("+" + line[1:])
        else:
            out.append(line)
    return "\n".join(out)


def diagnostic(phase: dict[str, Any]) -> tuple[str, bool]:
    """Concatenated stdout/stderr heads, and whether anything was truncated."""
    text = ""
    truncated = False
    for stream in ("stdout", "stderr"):
        value = phase.get(stream) or {}
        if isinstance(value, dict):
            text += value.get("head") or ""
            truncated |= bool(value.get("truncated"))
        else:
            text += str(value)
    return text.strip(), truncated


def render(record: dict[str, Any], licence: str, runner: str) -> str:
    candidate = record["candidate"]
    mutation = candidate["mutation"]
    diff = record["materialization"]["unified_diff"]
    first = record["phases"]["mutant_first"]
    output, _ = diagnostic(first)
    tests = candidate.get("selected_test_members") or []

    return normalize(
        f"# Verified repair episode: {candidate['repo']}\n"
        f"# module: {candidate['module']}\n"
        f"# file: {candidate['source_member']}\n"
        f"# fault kind: {mutation['kind']} at line {mutation['line']}\n"
        f"# covering tests: {', '.join(tests[:6])}"
        f"{' and %d more' % (len(tests) - 6) if len(tests) > 6 else ''}\n"
        f"# licence: {licence}   runner: {runner}\n"
        f"\n"
        f"A single change was made to working code. The test selection above passed\n"
        f"before it and failed after it, twice each, with exit code "
        f"{first.get('exit_code')}.\n"
        f"\n"
        f"## The change that broke it\n\n"
        f"```diff\n{diff.strip()}\n```\n\n"
        f"## What the tests reported\n\n"
        f"```\n{output[:MAX_DIAGNOSTIC_CHARS]}\n```\n\n"
        f"## The fix\n\n"
        f"```diff\n{reverse_diff(diff).strip()}\n```\n"
    )


def iter_admitted(directory: Path) -> Iterator[dict[str, Any]]:
    path = directory / "executions.jsonl"
    if not path.is_file():
        return
    for line in path.open(encoding="utf-8"):
        record = json.loads(line)
        if record.get("execution_admitted"):
            yield record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--strict-phase-order", action="store_true",
                    help="keep only V1 runner records, whose original_after really ran after the mutant")
    ap.add_argument("--tier", type=int, default=5)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=6, threads=-1)

    kept = 0
    per_runner: dict[str, int] = {}
    quarantined: dict[str, int] = {"signal_killed": 0, "no_diagnostic": 0, "truncated": 0}
    text_bytes = 0
    hashes = bytearray()
    tiers = bytearray()

    out_jsonl = args.out / "mutation_repairs.jsonl.zst"
    temporary = out_jsonl.with_name(out_jsonl.name + ".incomplete")

    with temporary.open("wb") as handle, cctx.stream_writer(handle) as writer:
        for relative, licence, runner in SOURCES:
            directory = RESULTS / relative
            repo_name = relative.split("/")[-1].split("_")[-1]
            if repo_name in SWE_BENCH_REPOS:
                raise SystemExit(f"REFUSED: {repo_name} is a SWE-bench source repository")
            if args.strict_phase_order and runner != "v1_strict":
                print(f"  skip {relative} ({runner}, --strict-phase-order)", flush=True)
                continue

            count = 0
            for record in iter_admitted(directory):
                phases = record["phases"]
                if any(phases[p].get("exit_code", 0) < 0 for p in ("mutant_first", "mutant_repeat")):
                    quarantined["signal_killed"] += 1
                    continue
                output, truncated = diagnostic(phases["mutant_first"])
                if not output:
                    quarantined["no_diagnostic"] += 1
                    continue
                if truncated:
                    quarantined["truncated"] += 1

                text = render(record, licence, runner)
                document = {
                    "text": text,
                    "src": "J17",
                    "domain": "repair",
                    "lang": "code",
                    "q": args.tier,
                    "id": record["candidate"]["job_id"],
                    "runner": runner,
                    "licence": licence,
                }
                writer.write(
                    (json.dumps(document, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                )
                hashes += hash64(text).to_bytes(8, "big")
                tiers.append(args.tier)
                text_bytes += len(text.encode("utf-8"))
                kept += 1
                count += 1
            per_runner[runner] = per_runner.get(runner, 0) + count
            print(f"  {relative:52} {licence:12} {count:>6,} records", flush=True)

    os.replace(temporary, out_jsonl)
    (args.out / "mutation_repairs.h64").write_bytes(bytes(hashes))
    (args.out / "mutation_repairs.q8").write_bytes(bytes(tiers))

    receipt = {
        "job": "J17",
        "status": "PASS" if kept else "EMPTY",
        "domain": "repair",
        "lang": "code",
        "quality_tier": args.tier,
        "documents_on_disk": kept,
        "docs_emitted": kept,
        "text_bytes": text_bytes,
        "records_by_runner": per_runner,
        "quarantined": quarantined,
        "strict_phase_order_only": args.strict_phase_order,
        "sources": [{"path": r, "licence": l, "runner": g} for r, l, g in SOURCES],
        "swe_bench_overlap": "none; asserted at build time",
        "training_admitted_under_full_v7": False,
        "note": (
            "Converted from execution-admitted mutation receipts. Full-v7's "
            "training-admitted floor additionally requires lineage, protected-split, "
            "minimal-patch, role/loss-mask and tokenizer checks; this build does not "
            "perform them and does not claim that status."
        ),
        "finished_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    }
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    (RECEIPTS / "J17.extract.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"\n{kept:,} repair documents, {text_bytes:,} bytes -> {out_jsonl}")
    print(f"by runner: {per_runner}")
    print(f"quarantined: {quarantined}")
    return 0 if kept else 1


if __name__ == "__main__":
    sys.exit(main())
