"""End-to-end for ``thai_hplt3``: frozen plan to canonical record, bounded.

Runs the whole chain against the real publisher:

    manifest plan -> selected unit_key -> http_range_snapshot
    -> 206 / Content-Range validated -> incremental zstd
    -> complete JSONL rows -> contract(text, id) -> M17Record
    -> document_id from the manifest unit key -> admitted-byte stop

The shard is whichever one the *frozen planner* selects, not the one an earlier
probe happened to use. Selection ranks by
``sha256(allocation_id \\0 revision \\0 path)``, and the re-pin changed the
revision, so the ranking changed with it.

DECLARED TRANSFER CEILING: 4,194,304 bytes (4 MiB), for this whole run.
Expressed in exact bytes because the last evidence batch overran a ceiling
written as "16 MB" while the code enforced MiB.

On equivalence, one honest limitation. The selected shard is 16.9 GB, so there
is no full read to compare a bounded read against — obtaining one would defeat
the entire point. So equivalence is proved in two halves:

  * against a *local fixture*, full-read vs bounded-read, in
    ``tests/test_m17_prefix_equivalence.py`` — a real full read, small enough
    to have one;
  * against the *real publisher*, here, a shorter prefix against a longer one
    from the same object generation, which is the strongest statement that can
    be made about an object nobody has read in full.

Neither is claimed to be the other.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.m17_adapters import record_from_mapping  # noqa: E402
from data_pipeline.m17_evidence_fetch import NetworkBudget  # noqa: E402
from data_pipeline.m17_execution import (  # noqa: E402
    plan_stage_selection, stage_budget_bytes,
)
from data_pipeline.m17_pilot import load_pilot_config  # noqa: E402
from data_pipeline.m17_bounded_read import decode_prefix  # noqa: E402
from data_pipeline.m17_range_adapter import (  # noqa: E402
    PrefixIdentity, RangeAcquisition, acquire_http_range_prefix,
)
from data_pipeline.m17_read_contract import (  # noqa: E402
    STATUS_FROZEN, apply_contract, load_read_contracts,
)
from data_pipeline.m17_readers import Origin  # noqa: E402

ALLOCATION = "thai_hplt3"
TRANSFER_CEILING_BYTES = 4_194_304          # 4 MiB
SHORT_PREFIX_BYTES = 1_048_576              # 1 MiB
LONG_PREFIX_BYTES = 2_097_152               # 2 MiB
OUT = ROOT / "results" / "m17_hplt3_e2e.json"

#: Prefix bytes are kept on disk so that re-running the analysis costs no
#: repeat transfer. This is a convenience for iterating on evidence, never an
#: input to admission: eligibility is always decided on the cold-cache
#: envelope, because a stage must not depend on a cache still being there.
CACHE = ROOT / "results" / "_hplt3_prefix_cache"


def _cache_path(unit_key: str, pinned, ceiling: int) -> Path:
    stamp = f"{pinned.get('last_modified')}|{pinned.get('etag')}|{pinned.get('size')}"
    digest = hashlib.sha256(f"{unit_key}|{ceiling}|{stamp}".encode()).hexdigest()[:16]
    return CACHE / f"{Path(unit_key).name}.{ceiling}.{digest}.bin"


def _from_cache(unit_key: str, pinned, ceiling: int, family: str):
    path = _cache_path(unit_key, pinned, ceiling)
    if not path.is_file():
        return None
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    rows, stats = decode_prefix(family, path.read_bytes(), container=unit_key)
    return RangeAcquisition(
        url=meta["url"], container_id=unit_key, family=family,
        transferred_bytes=meta["transferred_bytes"], decompressed_bytes=stats.decompressed_bytes,
        records=[row for _origin, row in rows],
        discarded_partial_bytes=stats.trailing_partial_bytes, reached_ceiling=True,
        identity=PrefixIdentity(**meta["identity_fields"]))


def _to_cache(unit_key: str, pinned, ceiling: int, result) -> None:
    path = _cache_path(unit_key, pinned, ceiling)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(result.raw_prefix or b"")
    identity = result.identity.to_dict()
    identity.pop("guarantees", None)
    identity.pop("does_not_guarantee", None)
    path.with_suffix(".json").write_text(json.dumps({
        "url": result.url, "transferred_bytes": result.transferred_bytes,
        "identity_fields": identity}), encoding="utf-8")


def canonical(record) -> str:
    return json.dumps(dataclasses.asdict(record), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def to_records(rows, source, contract) -> list:
    out = []
    for index, row in enumerate(rows):
        projected = apply_contract(contract, origin=Origin(source["container_id"], None, index),
                                   row=row, source_revision=source["source_revision"])
        if projected is None:
            continue
        out.append(record_from_mapping(
            projected, source_dataset=source["source_dataset"],
            source_family=source["source_family"], source_revision=source["source_revision"]))
    return out


def main() -> int:
    config = load_pilot_config(ROOT / "configs" / "m17_pilot_16gb.yaml")
    source = next(row for row in config.sources if row.id == ALLOCATION)
    manifest = json.loads(
        (ROOT / "configs" / "m17_acquisition_manifests" / f"{ALLOCATION}.json")
        .read_text(encoding="utf-8"))

    corpus = sum(int(row.raw["target_raw_bytes"]) for row in config.sources)
    admitted_budget = stage_budget_bytes(int(source.raw["target_raw_bytes"]),
                                         stage_total_bytes=100 * 1024 * 1024,
                                         corpus_total_bytes=corpus)
    plan = plan_stage_selection(source.raw, manifest=manifest, budget_bytes=admitted_budget)
    unit_key = plan["selected_units"][0]
    pinned = next(row for row in manifest["objects"] if row["key"] == unit_key)
    print(f"frozen plan selects {unit_key} ({int(pinned['size']):,} bytes), "
          f"admitted budget {admitted_budget:,}")

    # The frozen contract, read from the file the gate reads. Running E2E on a
    # copy of the semantics would prove the pipeline works on semantics nobody
    # ships.
    contract = load_read_contracts(ROOT / "configs" / "m17_source_read_contracts.yaml")[ALLOCATION]
    if contract.status != STATUS_FROZEN:
        raise SystemExit(f"{ALLOCATION}: contract is {contract.status}; freeze it first")
    identity = {"container_id": unit_key,
                "source_dataset": str(source.raw["source_dataset"]),
                "source_family": str(source.raw["source_family"]),
                "source_revision": str(source.raw["immutable_revision"])}

    budget = NetworkBudget(ceiling_bytes=TRANSFER_CEILING_BYTES)
    acquisitions = {}
    for label, ceiling in (("short", SHORT_PREFIX_BYTES), ("long", LONG_PREFIX_BYTES)):
        cached = _from_cache(unit_key, pinned, ceiling, str(manifest["reader_family"]))
        if cached is not None:
            acquisitions[label] = cached
            print(f"  {label:<5} {cached.transferred_bytes:>9,} bytes from cache -> "
                  f"{len(cached.records):>4} complete records")
            continue
        acquisitions[label] = acquire_http_range_prefix(
            source.raw, url=str(pinned["url"]), family=str(manifest["reader_family"]),
            container_id=unit_key, transfer_ceiling_bytes=ceiling, budget=budget,
            expect_total=int(pinned["size"]))
        _to_cache(unit_key, pinned, ceiling, acquisitions[label])
        print(f"  {label:<5} {acquisitions[label].transferred_bytes:>9,} bytes -> "
              f"{len(acquisitions[label].records):>4} complete records")

    cold_cache_bytes = sum(row.transferred_bytes for row in acquisitions.values())
    short, long = acquisitions["short"], acquisitions["long"]
    same_generation = (short.identity.total_object_bytes == long.identity.total_object_bytes
                       and short.identity.last_modified == long.identity.last_modified
                       and short.identity.etag == long.identity.etag)

    short_records = to_records(short.records, identity, contract)
    long_records = to_records(long.records, identity, contract)

    # The admitted-byte stop, applied to the longer read.
    admitted, stopped_at = 0, 0
    for record in long_records:
        size = len((record.content or "").encode("utf-8"))
        if admitted + size > admitted_budget:
            break
        admitted += size
        stopped_at += 1

    short_ids = [record.extra.get("id") for record in short_records]
    long_ids = [record.extra.get("id") for record in long_records]
    if not all(short_ids):
        raise SystemExit("the contract kept `id` but it did not reach the record; "
                         "an equivalence check over empty values would prove nothing")

    equivalence = {
        "record_sequence": [row for row in short.records] == long.records[:len(short.records)],
        "text": ([r.content for r in short_records]
                 == [r.content for r in long_records[:len(short_records)]]),
        # Compared through `extra`, where a kept metadata field that is not a
        # schema column actually lands. An earlier version of this check read
        # `identity_metadata`, which is built from a fixed alias table and is
        # empty for this source -- so it compared None against None and passed
        # without testing anything.
        "id": (bool(short_ids) and short_ids == long_ids[:len(short_ids)]),
        "document_id": ([r.document_id for r in short_records]
                        == [r.document_id for r in long_records[:len(short_records)]]),
        "canonical_bytes": ([canonical(r) for r in short_records]
                            == [canonical(r) for r in long_records[:len(short_records)]]),
        "provenance": ([r.provenance_chain for r in short_records]
                       == [r.provenance_chain for r in long_records[:len(short_records)]]),
    }

    # Two different prefixes, deliberately not conflated. The transport SHA
    # covers the compressed bytes HTTP pulled; the corpus admitted only part of
    # what those bytes decoded to. Calling the transport hash the identity of
    # the admitted records would attribute to the corpus bytes it never took.
    admitted_records = long_records[:stopped_at]
    consumed = {
        "records_admitted": len(admitted_records),
        "records_decoded_from_transport_prefix": len(long_records),
        "last_admitted_record_id": admitted_records[-1].extra.get("id") if admitted_records else None,
        "canonical_record_digest": hashlib.sha256(
            "\n".join(canonical(record) for record in admitted_records).encode("utf-8")
        ).hexdigest(),
        "note": "digest over the canonical admitted records, which is what the corpus "
                "receives. It is not the transport hash and must not be substituted for it.",
    }

    report = {
        "allocation_id": ALLOCATION,
        "declared_transfer_ceiling_bytes": TRANSFER_CEILING_BYTES,
        # Two figures, never one. A cached re-run transfers nothing, and
        # reporting that as the cost would understate a fresh run by everything.
        # Admission uses the cold figure, here as everywhere: a stage must not
        # depend on a cache still being there.
        "cold_cache_transfer_bytes": cold_cache_bytes,
        "actual_network_bytes": budget.spent_bytes,
        "served_from_cache": budget.spent_bytes < cold_cache_bytes,
        "within_declared_ceiling": cold_cache_bytes <= TRANSFER_CEILING_BYTES,
        "plan": {"selected_units": plan["selected_units"], "plan_sha256": plan["plan_sha256"],
                 "selection_rule": plan["selection_rule"],
                 "selected_bytes": plan["selected_bytes"],
                 "admitted_budget_bytes": admitted_budget,
                 "source_revision": plan["source_revision"]},
        "selected_unit": {"key": unit_key, "object_bytes": int(pinned["size"]),
                          "quality_bin": pinned.get("quality_bin")},
        "same_object_generation": same_generation,
        "prefixes": {label: {
            "transferred_bytes": row.transferred_bytes,
            "decompressed_bytes": row.decompressed_bytes,
            "complete_records": len(row.records),
            "discarded_partial_bytes": row.discarded_partial_bytes,
            "identity": row.identity.to_dict(),
        } for label, row in acquisitions.items()},
        "fetched_prefix": {
            "scope": "bytes HTTP actually pulled",
            "transport_range": long.identity.content_range,
            "transport_prefix_sha256": long.identity.prefix_sha256,
        },
        "consumed_record_prefix": consumed,
        "prefix_equivalence": equivalence,
        "prefix_equivalence_all_pass": all(equivalence.values()),
        "compression_ratio": round(long.decompressed_bytes / long.transferred_bytes, 2),
        "admitted_byte_stop": {
            "admitted_budget_bytes": admitted_budget, "admitted_bytes": admitted,
            "records_admitted": stopped_at, "records_available": len(long_records),
            "stopped_before_exhausting_prefix": stopped_at < len(long_records),
        },
        "kept_metadata_reaches_the_record": all(short_ids),
        "sample_document_id": long_records[0].document_id if long_records else None,
        "sample_record_id": long_ids[0] if long_ids else None,
        "sample_provenance": long_records[0].provenance_chain if long_records else None,
        "fields_observed": sorted({key for row in long.records for key in row}),
        "note": "Equivalence here is a shorter prefix against a longer one from the same "
                "object generation. The selected shard is 16.9 GB, so no full read exists "
                "to compare against; full-vs-bounded equivalence is proved separately "
                "against a local fixture in tests/test_m17_prefix_equivalence.py.",
    }
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"  cold-cache {cold_cache_bytes:,} / {TRANSFER_CEILING_BYTES:,} declared; "
          f"actual this run {budget.spent_bytes:,}")
    print(f"  same generation: {same_generation}")
    print(f"  prefix equivalence: {equivalence}")
    print(f"  admitted {admitted:,} of {admitted_budget:,} in {stopped_at} record(s) "
          f"of {len(long_records)} available")
    print(f"-> {OUT.relative_to(ROOT)}")
    return 0 if report["prefix_equivalence_all_pass"] and same_generation else 1


if __name__ == "__main__":
    raise SystemExit(main())
