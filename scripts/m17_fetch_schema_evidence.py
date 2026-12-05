"""Fetch the approved schema-evidence batches, under their declared ceilings.

Each batch is selected by name and charged against its own ``NetworkBudget``,
so an unexpected object aborts the batch instead of quietly costing more than
was approved.  Nothing here freezes a contract: the output is evidence for a
review, and every allocation it touches stays ``NEEDS_REVIEW`` until a human
reads the schema and says which column is the document.

    python scripts/m17_fetch_schema_evidence.py --batch 1 --batch 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.m17_bounded_read import decode_prefix  # noqa: E402
from data_pipeline.m17_evidence_fetch import (  # noqa: E402
    BoundedFetchError, NetworkBudget, abort_probe, parquet_footer, parquet_schema, range_get,
)

MANIFEST_DIR = ROOT / "configs" / "m17_acquisition_manifests"
OUT = ROOT / "results" / "m17_schema_evidence.json"

MB = 1024 * 1024


def hf_url(allocation_id: str, path: str) -> str:
    manifest = json.loads((MANIFEST_DIR / f"{allocation_id}.json").read_text(encoding="utf-8"))
    return (f"https://huggingface.co/datasets/{manifest['repo_id']}/resolve/"
            f"{manifest['revision']}/{path}")


#: (allocation, object path). One object per allocation, the smallest that can
#: answer the schema question.
BATCH_1 = [
    ("math_finemath_4plus", "finemath-4plus/train-00060-of-00064.parquet"),
    ("math_nemotron_probe", "4plus_MIND/part_000089.parquet"),
    ("thai_wangchanlion_curated", "data/validation-00000-of-00001.parquet"),
    ("thai_fineweb2_candidate", "data/tha_Thai/train/000_00000.parquet"),
]

#: (allocation, path, family, declared size). Fetched whole because they are
#: smaller than any prefix worth reasoning about.
BATCH_2 = [
    ("change_commitpack", "data/omgrofl/omgrofl-0001.jsonl", "jsonl", 731),
    ("math_mathpile_commercial",
     "validation/stackexchange/proofassistants.stackexchange.com.jsonl.gz", "jsonl_gz", 4_048),
    ("knowledge_pes2o", "data/v3/valid-0002-of-0060.zst", "zst_text", 5_499_328),
]

#: (allocation, path, family, declared size). Prefix only.
BATCH_3 = [
    ("english_dclm",
     "global-shard_09_of_10/local-shard_9_of_10/shard_00000000_processed.jsonl.zst",
     "jsonl_zst", 86_795_639),
    ("knowledge_longform", "project_gutenberg-dolma-0014.json.gz", "json_gz", 362_929_669),
    ("thai_wangchanlion_web", "chunk_5.jsonl", "jsonl", 26_923_729_643),
]

HPLT_URL = "https://data.hplt-project.org/three/sorted/tha_Thai/10_1.jsonl.zst"
HPLT_TOTAL = 185_128_088


def _sample(rows: list[tuple[Any, Any]], limit: int = 2) -> list[dict[str, Any]]:
    """A couple of rows, with long values clipped.

    Enough to see which field carries the document and which looks like an id;
    not enough to be a corpus sample.
    """

    out = []
    for _, row in rows[:limit]:
        out.append({key: (value[:200] + "…" if isinstance(value, str) and len(value) > 200
                          else value if not isinstance(value, (dict, list))
                          else f"<{type(value).__name__} len={len(value)}>")
                    for key, value in row.items()})
    return out


def batch_1(budget: NetworkBudget, *, cap_bytes: int = 256 * 1024,
            only: set[str] | None = None) -> dict[str, Any]:
    """Parquet metadata, two exact ranges per object, no data page.

    ``cap_bytes`` is per object and deliberately separate from the batch
    ceiling, so one unexpectedly large footer cannot silently consume a whole
    batch's approval.  Raising it is an explicit decision made on the command
    line, after the first run has reported the real metadata size.
    """

    results = {}
    for allocation_id, path in BATCH_1:
        if only and allocation_id not in only:
            continue
        url = hf_url(allocation_id, path)
        try:
            footer = parquet_footer(url, cap_bytes=cap_bytes, budget=budget)
            results[allocation_id] = {
                "object": path, "status": "SCHEMA_EVIDENCE_READY",
                "transferred_bytes": footer.transferred_bytes,
                "object_bytes": footer.total_object_bytes,
                "metadata_length": footer.metadata_length,
                "identity": footer.footer.to_dict(),
                "schema": parquet_schema(footer),
            }
        except BoundedFetchError as exc:
            results[allocation_id] = {"object": path, "status": "REFUSED", "reason": str(exc)}
    return results


def _line_batch(entries, budget: NetworkBudget, *, prefix_bytes: int | None) -> dict[str, Any]:
    results = {}
    for allocation_id, path, family, declared in entries:
        url = hf_url(allocation_id, path)
        want = declared if prefix_bytes is None else min(prefix_bytes, declared)
        try:
            evidence = range_get(url, spec=f"0-{want - 1}", cap_bytes=want, budget=budget,
                                 retain=True)
            rows, stats = decode_prefix(family, evidence.body or b"", container=path)
            results[allocation_id] = {
                "object": path, "family": family, "status": "SCHEMA_EVIDENCE_READY",
                "declared_bytes": declared, "transferred_bytes": evidence.bytes_received,
                "whole_object": prefix_bytes is None,
                "identity": evidence.to_dict(), "decode": stats.to_dict(),
                "fields": sorted({key for _, row in rows for key in row}),
                "sample": _sample(rows),
            }
        except (BoundedFetchError, ValueError) as exc:
            results[allocation_id] = {"object": path, "status": "REFUSED", "reason": str(exc)}
    return results


def batch_2(budget: NetworkBudget) -> dict[str, Any]:
    return _line_batch(BATCH_2, budget, prefix_bytes=None)


def batch_3(budget: NetworkBudget) -> dict[str, Any]:
    """Prefixes of objects far too large to fetch, plus one unranged abort.

    The ranged fetches prove the server can be asked for less.  The abort probe
    proves the other half — that a full-object response can be dropped after N
    bytes — which is the capability no adapter currently claims.
    """

    results = _line_batch(BATCH_3, budget, prefix_bytes=2 * MB)
    allocation_id, path, _, declared = BATCH_3[-1]
    try:
        probe = abort_probe(hf_url(allocation_id, path), max_bytes=1 * MB, budget=budget)
        results["_abort_probe"] = {
            "allocation": allocation_id, "object": path, "declared_bytes": declared,
            "bytes_read_before_abort": probe.bytes_received,
            "object_bytes_offered": probe.total_object_bytes,
            "aborted_early": probe.aborted_early, "identity": probe.to_dict(),
        }
    except BoundedFetchError as exc:
        results["_abort_probe"] = {"status": "REFUSED", "reason": str(exc)}
    return results


def batch_4(budget: NetworkBudget) -> dict[str, Any]:
    """HPLT bin 10: bounded acquisition proven against the real publisher.

    Two prefixes of different lengths are fetched so that prefix equivalence is
    checked against the source itself, not only against a local fixture: the
    shorter decode must be an exact prefix of the longer one.
    """

    small = range_get(HPLT_URL, spec=f"0-{1 * MB - 1}", cap_bytes=1 * MB, budget=budget,
                      expect_total=HPLT_TOTAL, retain=True)
    large = range_get(HPLT_URL, spec=f"0-{2 * MB - 1}", cap_bytes=2 * MB, budget=budget,
                      expect_total=HPLT_TOTAL, retain=True)
    if not small.same_generation_as(large):
        raise BoundedFetchError("HPLT shard changed between the two prefix requests")

    small_rows, small_stats = decode_prefix("jsonl_zst", small.body or b"", container=HPLT_URL)
    large_rows, large_stats = decode_prefix("jsonl_zst", large.body or b"", container=HPLT_URL)
    equivalent = ([json.dumps(row, sort_keys=True, ensure_ascii=False) for _, row in small_rows]
                  == [json.dumps(row, sort_keys=True, ensure_ascii=False)
                      for _, row in large_rows[:len(small_rows)]])

    return {
        "thai_hplt3": {
            "object": HPLT_URL, "family": "jsonl_zst", "status": "SCHEMA_EVIDENCE_READY",
            "declared_bytes": HPLT_TOTAL,
            "transferred_bytes": small.bytes_received + large.bytes_received,
            "prefix_scoped_identity": {
                "kind": "PREFIX_SCOPED_CRYPTOGRAPHIC_IDENTITY",
                "guarantees": "exact bytes consumed by this bounded acquisition",
                "does_not_guarantee": ["identity of the unfetched suffix",
                                       "identity of the entire 88.3 GB shard"],
                "prefix_bytes": large.bytes_received, "prefix_sha256": large.sha256,
                "content_range": large.content_range,
                "total_object_bytes": large.total_object_bytes,
                "last_modified": large.last_modified, "etag": large.etag,
                "etag_form": "size-mtime; not a content hash",
            },
            "decode_1mb": small_stats.to_dict(), "decode_2mb": large_stats.to_dict(),
            "prefix_equivalence_against_source": equivalent,
            "fields": sorted({key for _, row in large_rows for key in row}),
            "sample": _sample(large_rows),
        }
    }


#: peS2o, re-read under the corrected family. Batch 2 decoded this object as
#: ``zst_text`` and recorded a single field called ``line``, because each line
#: is itself a JSON document: the container was read, not the record. The fix is
#: a *short* prefix under the new ceiling rather than a second 5.5 MB whole-object
#: fetch, since a few hundred records answer the schema question completely.
PES2O_PREFIX_BYTES = 256 * 1024
PES2O_CEILING_BYTES = 524_288


def batch_5(budget: NetworkBudget) -> dict[str, Any]:
    allocation_id, path, _, declared = BATCH_2[-1]
    assert allocation_id == "knowledge_pes2o"
    return _line_batch([(allocation_id, path, "jsonl_zst", declared)], budget,
                       prefix_bytes=PES2O_PREFIX_BYTES)


#: FineWeb2's Thai footer, under a ceiling that counts both requests bounded
#: footer discovery actually makes. The first probe reported 7,884,185 bytes of
#: metadata; the trailer read that told us so costs 8 more, and the ceiling is
#: cumulative for the allocation, so 7,884,185 would fail closed on the second
#: request after paying for the first.
FINEWEB2_TRAILER_BYTES = 8
FINEWEB2_FOOTER_BYTES = 7_884_185
FINEWEB2_CEILING_BYTES = FINEWEB2_FOOTER_BYTES + FINEWEB2_TRAILER_BYTES


def batch_6(budget: NetworkBudget) -> dict[str, Any]:
    return batch_1(budget, cap_bytes=FINEWEB2_FOOTER_BYTES, only={"thai_fineweb2_candidate"})


#: knowledge_long form, re-read under the corrected family. Batch 3 recorded it
#: as json_gz, which decode_prefix treated as line-delimited and the production
#: reader treated as one whole JSON document -- so the two halves of the pipeline
#: disagreed about what the family meant, and the first real stage run raised on
#: the second line. The container is JSON Lines inside gzip. Read here under
#: jsonl_gz, within this allocation's own frozen stage ceiling.
LONGFORM_CEILING_BYTES = 1_048_576


def batch_7(budget: NetworkBudget) -> dict[str, Any]:
    allocation_id, path, _, declared = BATCH_3[1]
    assert allocation_id == "knowledge_longform"
    return _line_batch([(allocation_id, path, "jsonl_gz", declared)], budget,
                       prefix_bytes=LONGFORM_CEILING_BYTES)


BATCHES = {"1": (batch_1, 1 * MB), "2": (batch_2, 6 * MB),
           "3": (batch_3, 8 * MB), "4": (batch_4, 4 * MB),
           "5": (batch_5, PES2O_CEILING_BYTES), "6": (batch_6, FINEWEB2_CEILING_BYTES),
           "7": (batch_7, LONGFORM_CEILING_BYTES)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", action="append", choices=sorted(BATCHES), required=True)
    parser.add_argument("--parquet-cap", type=int, default=256 * 1024,
                        help="per-object cap for Parquet metadata, in bytes")
    parser.add_argument("--only", action="append", default=None,
                        help="restrict a batch to named allocations")
    args = parser.parse_args()
    only = set(args.only) if args.only else None

    report: dict[str, Any] = {}
    if OUT.exists():
        report = json.loads(OUT.read_text(encoding="utf-8"))

    for name in args.batch:
        run, ceiling = BATCHES[name]
        budget = NetworkBudget(ceiling_bytes=ceiling)
        kwargs = {"cap_bytes": args.parquet_cap, "only": only} if name == "1" else {}
        try:
            payload = run(budget, **kwargs)
            status = "COMPLETE"
        except BoundedFetchError as exc:
            payload, status = {"error": str(exc)}, "REFUSED"
        # A re-run of part of a batch merges into what is already recorded, and
        # its bytes are added rather than replacing the earlier count: a second
        # attempt costs real transfer and the report must say so.
        previous = report.get(f"batch_{name}", {})
        merged = dict(previous.get("results") or {})
        merged.update(payload)
        report[f"batch_{name}"] = {
            "status": status, "ceiling_bytes": ceiling,
            "transferred_bytes": int(previous.get("transferred_bytes") or 0) + budget.spent_bytes,
            "requests": int(previous.get("requests") or 0) + budget.requests_made,
            "results": merged,
        }
        print(f"batch {name}: {status}, {budget.spent_bytes:,} of {ceiling:,} bytes "
              f"in {budget.requests_made} request(s)")

    total = sum(int(row["transferred_bytes"]) for key, row in report.items()
                if key.startswith("batch_"))
    report["total_transferred_bytes"] = total
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"total across recorded batches: {total:,} bytes -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
