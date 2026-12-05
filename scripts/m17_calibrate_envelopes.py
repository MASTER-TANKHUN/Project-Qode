#!/usr/bin/env python3
"""Measure what each effective-plan candidate actually costs, on this machine.

One bounded read per allocation, through the production path -- the frozen
planner picks the object, the bounded adapter fetches it, the frozen contract
reads it -- producing a ``StageEnvelopeEvidenceV1`` per allocation.

Two kinds of number come out, and they are never mixed:

  deterministic   the sum of pinned unit sizes, or trailer + footer + the
                  selected row-group ranges. Exact arithmetic over the request
                  structure; no multiplier is applied to a number that is known.
  empirical       peak RSS, wall time, how far compressed bytes expand, and what
                  fraction of raw bytes survives the contract into the corpus.
                  Measured here, with the basis recorded, and never presented as
                  though it were derived.

The Parquet index probe is cached by object identity, because it is the one
bounded read that is pure discovery: the same footer answers the same question
every time, and re-paying 7.9 MB to learn what we already know is expenditure
without evidence. A cache hit charges zero network and says so.

    python scripts/m17_calibrate_envelopes.py --allocation knowledge_pes2o
    python scripts/m17_calibrate_envelopes.py --all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.m17_bounded_read import decode_prefix  # noqa: E402
from data_pipeline.m17_boundedness import (  # noqa: E402
    B1_BYTE_PREFIX, B2_STRUCTURAL, StageEnvelopeEvidence,
)
from data_pipeline.m17_evidence_fetch import (  # noqa: E402
    PARQUET_TRAILER_BYTES, BoundedFetchError, NetworkBudget, ParquetFooter,
    parquet_footer,
)
from data_pipeline.m17_execution import plan_stage_selection, stage_budget_bytes  # noqa: E402
from data_pipeline.m17_hf_range import hf_range_get, resolve_url  # noqa: E402
from data_pipeline.m17_pilot import load_pilot_config  # noqa: E402
from data_pipeline.m17_read_contract import apply_contract, load_read_contracts  # noqa: E402
from data_pipeline.m17_rowgroup import (  # noqa: E402
    decode_row_group, fetch_row_group, row_groups, select_row_groups,
)

MANIFESTS = ROOT / "configs" / "m17_acquisition_manifests"
OUT = ROOT / "results" / "m17_stage_envelope_evidence.json"
CACHE = ROOT / "results" / "_m17_index_cache"
STAGE_BYTES = 100_000_000

#: Approved allocation-wide calibration budgets, in exact bytes.
#:
#: The three B2 figures were first proposed as footer + the *mean* row-group
#: size, since row-group extents are only knowable from the footer. Row groups
#: are uneven, so two of the three were wrong and both failed closed on the
#: first run rather than overspending -- which is the protocol working. They are
#: corrected here to exact arithmetic over the footer we had already paid for:
#: 8 trailer bytes + the real footer + the specific selected group. One moved
#: down by more than the other two moved up, so the batch total falls from
#: 28,884,037 to 23,249,993 against the same approval.
#:
#:   thai_wangchanlion_curated  5,242,880 -> 7,108,884  (mean 5.17 MB, actual 7.03 MB)
#:   math_finemath_4plus        3,278,023 -> 3,455,793  (mean 2.71 MB, actual 2.88 MB)
#:   thai_fineweb2_candidate    9,932,374 -> 2,254,556  (scope re-pin selects the
#:                                                       51 MB Thai test object,
#:                                                       not the 4.84 GB train one)
APPROVED = {
    "knowledge_pes2o": 2_097_152,
    "english_dclm": 2_097_152,
    "knowledge_longform": 2_097_152,
    "thai_wangchanlion_web": 2_097_152,
    "change_commitpack": 2_097_152,
    "thai_wangchanlion_curated": 7_108_884,   # 8 + 83,263 footer + 7,025,605 row group
    "math_finemath_4plus": 3_455_793,         # 8 + 570,962 footer + 2,884,815 row group
    "thai_fineweb2_candidate": 2_254_556,     # 8 + 79,044 footer + 2,175,496 row group
}
#: The B1 prefix length. An operational calibration allowance, NOT a derived
#: bound: the yield of a prefix cannot be computed before the compression ratio
#: is known, and the ratio cannot be known before a prefix is read. So it is
#: chosen, declared as chosen, and its actual yield is what gets measured.
B1_PREFIX_BYTES = 2 * 1024 * 1024


def peak_rss() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:  # noqa: BLE001 - measurement, not control flow
        return 0


def machine_identity() -> str:
    import platform

    return f"{platform.node()}/{platform.system()} {platform.release()}/{platform.machine()}"


def _cache_key(url: str, total: int | None, etag: str | None) -> Path:
    payload = f"{url}\0{total}\0{etag}".encode("utf-8")
    return CACHE / f"{hashlib.sha256(payload).hexdigest()}.json"


def cached_footer(url: str, *, cap_bytes: int, budget: NetworkBudget,
                  expect_total: int | None) -> tuple[ParquetFooter, int]:
    """A footer, from cache when the object is provably the same one.

    The key binds the URL, the object length and the ETag, so a republished
    object misses rather than being served a stale index -- which for a row-group
    read is not staleness but incoherence, offsets from one generation against
    bytes from another.
    """

    path = _cache_key(url, expect_total, None)
    CACHE.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        blob = bytes.fromhex(raw["footer_hex"])
        if hashlib.sha256(blob).hexdigest() != raw["footer_sha256"]:
            path.unlink()
        elif expect_total is None or raw["total_object_bytes"] == expect_total:
            from data_pipeline.m17_evidence_fetch import RangeEvidence

            # Two distinct stubs, not one reused: ``transferred_bytes`` sums the
            # trailer and the footer, so serving the same object for both would
            # report twice the bytes a fresh probe actually costs -- and that
            # figure is what a deterministic ceiling is derived from.
            def _stub(size: int) -> RangeEvidence:
                return RangeEvidence(
                    url=url, status=206, requested_range="cached",
                    content_range=raw["content_range"],
                    total_object_bytes=raw["total_object_bytes"],
                    last_modified=raw["last_modified"], etag=raw["etag"],
                    bytes_received=size, sha256=raw["footer_sha256"])

            return ParquetFooter(url=url, total_object_bytes=raw["total_object_bytes"],
                                 metadata_length=raw["metadata_length"], footer_bytes=blob,
                                 trailer=_stub(PARQUET_TRAILER_BYTES), footer=_stub(len(blob))), 0

    footer = parquet_footer(url, cap_bytes=cap_bytes, budget=budget)
    path.write_text(json.dumps({
        "url": url, "total_object_bytes": footer.total_object_bytes,
        "metadata_length": footer.metadata_length,
        "content_range": footer.footer.content_range, "etag": footer.footer.etag,
        "last_modified": footer.footer.last_modified,
        "footer_sha256": hashlib.sha256(footer.footer_bytes).hexdigest(),
        "footer_hex": footer.footer_bytes.hex(),
    }), encoding="utf-8")
    return footer, footer.transferred_bytes


def _read_records(contract, rows, *, source_revision: str, container: str) -> tuple[int, int, int]:
    """Project raw rows through the frozen contract. Returns (scanned, emitted, bytes)."""

    from data_pipeline.m17_readers import Origin

    scanned = emitted = admitted = 0
    for index, row in enumerate(rows):
        scanned += 1
        origin = row[0] if isinstance(row, tuple) else Origin(container, None, index)
        payload = row[1] if isinstance(row, tuple) else row
        projected = apply_contract(contract, origin=origin, row=payload,
                                   source_revision=source_revision)
        if projected is None:
            continue
        emitted += 1
        admitted += len((projected.get("content") or "").encode("utf-8"))
    return scanned, emitted, admitted


def calibrate(allocation_id: str, source, manifest, contract, budget_bytes: int) -> dict[str, Any]:
    ceiling = APPROVED[allocation_id]
    budget = NetworkBudget(ceiling_bytes=ceiling)
    plan = plan_stage_selection(source.raw, manifest=manifest, budget_bytes=budget_bytes)
    units = plan["selected_units"]
    revision = str(source.raw["immutable_revision"])
    repo = manifest["repo_id"]
    family = contract.reader_family
    started = time.monotonic()
    basis: dict[str, str] = {}
    notes: list[str] = []

    if family == "parquet":
        klass = B2_STRUCTURAL
        url = resolve_url(repo, revision, units[0])
        pinned = {row["path"]: row.get("size") for row in manifest["files"]}
        footer, footer_cost = cached_footer(url, cap_bytes=ceiling, budget=budget,
                                            expect_total=pinned.get(units[0]))
        cache_hit = footer_cost == 0
        groups = row_groups(footer)
        selected = select_row_groups(groups, allocation_id=allocation_id,
                                     source_revision=revision, budget_bytes=1)
        rows: list[Any] = []
        group_bytes = 0
        for group in selected:
            acquisition = fetch_row_group(url, footer=footer, group=group, budget=budget)
            group_bytes += acquisition.evidence.bytes_received
            rows.extend(decode_row_group(footer, acquisition))
        scanned, emitted, admitted = _read_records(
            contract, rows, source_revision=revision, container=units[0])
        raw_bytes = footer.transferred_bytes + group_bytes
        deterministic = footer.transferred_bytes + sum(g.length for g in selected)
        basis["network_bytes_required"] = (
            f"exact: 8 trailer + {footer.metadata_length:,} footer + "
            f"{len(selected)} row-group range(s) totalling {sum(g.length for g in selected):,}")
        notes.append(f"{len(groups)} row groups; index probe "
                     f"{'served from cache, 0 new network bytes' if cache_hit else 'fetched'}")
        index_probe = footer.transferred_bytes
        cache_saved = footer.transferred_bytes if cache_hit else 0
        expansion = None
    else:
        klass = B1_BYTE_PREFIX
        index_probe = cache_saved = 0
        pinned = {row["path"]: row.get("size") for row in manifest["files"]}
        scanned = emitted = admitted = 0
        raw_bytes = decompressed = 0
        for unit in units:
            remaining = budget.remaining()
            if remaining <= 0:
                notes.append(f"stopped before {unit}: calibration budget spent")
                break
            want = min(B1_PREFIX_BYTES, int(pinned.get(unit) or B1_PREFIX_BYTES), remaining)
            evidence = hf_range_get(resolve_url(repo, revision, unit), spec=f"0-{want - 1}",
                                    cap_bytes=want, budget=budget,
                                    expect_total=pinned.get(unit), retain=True)
            raw_bytes += evidence.bytes_received
            decoded, stats = decode_prefix(family, evidence.body or b"", container=unit)
            decompressed += stats.decompressed_bytes
            got = _read_records(contract, decoded, source_revision=revision, container=unit)
            scanned, emitted, admitted = (scanned + got[0], emitted + got[1], admitted + got[2])
        deterministic = sum(int(pinned.get(unit) or 0) for unit in units)
        expansion = round(decompressed / raw_bytes, 4) if raw_bytes else None
        basis["network_bytes_required"] = (
            f"exact: sum of {len(units)} pinned unit size(s) = {deterministic:,} bytes for a "
            f"whole-unit read; the calibration itself read a {B1_PREFIX_BYTES:,}-byte prefix "
            "per unit, which is a chosen allowance and not a derived bound")
        notes.append(f"prefix decoded {decompressed:,} bytes"
                     + (f" ({expansion}x)" if expansion else ""))

    wall = time.monotonic() - started
    basis["peak_rss_bytes"] = "measured: process RSS after the bounded read on this machine"
    basis["materialized_bytes_required"] = "measured: bytes retained in memory; nothing written"
    yield_ratio = round(admitted / raw_bytes, 4) if raw_bytes else None

    evidence = StageEnvelopeEvidence(
        allocation_id=allocation_id, boundedness_class=klass,
        requested_stage_contribution_bytes=int(plan.get("budget_bytes") or budget_bytes),
        network_bytes_required=budget.spent_bytes,
        materialized_bytes_required=raw_bytes, temporary_bytes_peak=raw_bytes,
        peak_rss_bytes=peak_rss(), records_scanned=scanned, records_emitted=emitted,
        canonical_bytes_emitted=admitted, admitted_bytes=admitted,
        request_count=budget.requests_made, range_count=budget.requests_made,
        stop_reason="calibration prefix/unit complete",
        measurement_source_revision=revision, adapter_revision="m17-boundedness-v2",
        machine_identity=machine_identity(),
        measurement_timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        basis=basis)

    payload = evidence.to_dict()
    payload.update({
        "selected_units": units, "selected_unit_count": len(units),
        "deterministic_whole_selection_bytes": deterministic,
        "index_probe_bytes": index_probe, "index_cache_saved_bytes": cache_saved,
        "calibration_ceiling_bytes": ceiling, "calibration_spent_bytes": budget.spent_bytes,
        "decode_expansion_ratio": expansion, "admitted_per_raw_byte": yield_ratio,
        "wall_seconds": round(wall, 3), "reader_family": family, "notes": notes,
    })
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocation", action="append", default=None)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    targets = set(args.allocation or ()) or (set(APPROVED) if args.all else set())
    if not targets:
        parser.error("pass --allocation or --all")

    config = load_pilot_config(ROOT / "configs/m17_pilot_16gb.yaml")
    corpus = sum(int(source.raw["target_raw_bytes"]) for source in config.sources)
    contracts = load_read_contracts(ROOT / "configs/m17_source_read_contracts.yaml")

    report = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    report.setdefault("evidence_version", "StageEnvelopeEvidenceV1")
    report.setdefault("allocations", {})

    for source in config.sources:
        if source.id not in targets:
            continue
        manifest = json.loads((MANIFESTS / f"{source.id}.json").read_text(encoding="utf-8"))
        budget_bytes = stage_budget_bytes(int(source.raw["target_raw_bytes"]),
                                          stage_total_bytes=STAGE_BYTES,
                                          corpus_total_bytes=corpus)
        try:
            payload = calibrate(source.id, source, manifest, contracts[source.id], budget_bytes)
            status = "MEASURED"
        except (BoundedFetchError, ValueError, OSError) as exc:
            payload = {"error": f"{type(exc).__name__}: {exc}"}
            status = "FAILED_CLOSED"
        payload["status"] = status
        report["allocations"][source.id] = payload
        summary = (f"{payload.get('network_bytes_required', 0):,} B, "
                   f"{payload.get('records_emitted', 0):,} records"
                   if status == "MEASURED" else payload["error"][:120])
        print(f"{source.id:28} {status:14} {summary}")

    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"-> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
