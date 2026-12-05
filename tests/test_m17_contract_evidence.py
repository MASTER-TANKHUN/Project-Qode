"""A frozen contract must rest on evidence read the way production will read it.

peS2o taught this the expensive way: 5,499,328 correct bytes of the correct
object at the correct revision, decoded without error, and the recorded schema
was still wrong -- because `zst_text` reads the container and each line there is
itself a JSON document. The transfer was right and the evidence was not.

So the invariant is not "this allocation has schema evidence". It is that the
reader family the evidence was produced under is the reader family production
will use.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _evidence_by_allocation() -> dict[str, list[dict]]:
    report = json.loads((ROOT / "results/m17_schema_evidence.json").read_text(encoding="utf-8"))
    rows: dict[str, list[dict]] = {}
    for batch, payload in report.items():
        if not batch.startswith("batch_"):
            continue
        for allocation_id, row in (payload.get("results") or {}).items():
            if allocation_id.startswith("_"):
                continue
            rows.setdefault(allocation_id, []).append({"batch": batch, **row})
    return rows


def _contracts() -> dict[str, dict]:
    return yaml.safe_load(
        (ROOT / "configs/m17_source_read_contracts.yaml").read_text(encoding="utf-8"))["contracts"]


def _evidence_family(row: dict) -> str | None:
    """The family the evidence was actually read under, not the one hoped for."""

    if row.get("family"):
        return str(row["family"])
    return "parquet" if "schema" in row else None


def test_every_frozen_contract_cites_evidence_read_under_its_own_family() -> None:
    contracts = _contracts()
    evidence = _evidence_by_allocation()
    frozen = {name: row for name, row in contracts.items() if row.get("status") == "FROZEN"}
    assert frozen, "the guard is vacuous with nothing frozen"

    for allocation_id, contract in sorted(frozen.items()):
        rows = evidence.get(allocation_id) or []
        usable = [row for row in rows
                  if row.get("status") == "SCHEMA_EVIDENCE_READY"
                  and _evidence_family(row) == contract["reader_family"]]
        assert usable, (
            f"{allocation_id} is frozen as {contract['reader_family']} but has no READY "
            f"evidence read under that family; observed: "
            f"{[(row['batch'], _evidence_family(row), row.get('status')) for row in rows]}")


def test_evidence_read_under_the_wrong_family_is_marked_superseded_not_deleted() -> None:
    """The wrong reading is the most instructive artefact in the report."""

    evidence = _evidence_by_allocation()
    contracts = _contracts()
    for allocation_id, rows in evidence.items():
        contract = contracts.get(allocation_id) or {}
        for row in rows:
            family = _evidence_family(row)
            if family is None or family == contract.get("reader_family"):
                continue
            assert row.get("status") in {"SUPERSEDED_SCHEMA_EVIDENCE", "REFUSED"}, (
                f"{allocation_id}/{row['batch']}: evidence was read as {family} but the "
                f"contract reads {contract.get('reader_family')}, and it is still recorded as "
                f"{row.get('status')}")
            if row["status"] == "SUPERSEDED_SCHEMA_EVIDENCE":
                assert row["superseded"]["reason"] == "WRONG_READER_FAMILY"
                assert row["superseded"]["superseded_by"]


def test_a_frozen_contract_declares_every_semantic_field() -> None:
    """Frozen means decided. A null here is a decision nobody made."""

    required = ("content_fields", "record_identity", "document_grouping", "split",
                "parser_version", "ignore", "decoding")
    for allocation_id, contract in sorted(_contracts().items()):
        if contract.get("status") != "FROZEN":
            continue
        for field in required:
            assert contract.get(field) is not None, f"{allocation_id}.{field} is unset"
        assert contract.get("notes"), f"{allocation_id} froze without saying why"


def test_the_frozen_set_can_reach_the_declared_floor() -> None:
    """What the contract freezes actually bought, against 8 / 4 / 3."""

    plan = json.loads((ROOT / "configs/m17_stage_100mb_plan.json").read_text(encoding="utf-8"))
    recipe = yaml.safe_load(
        (ROOT / "configs/m17_pilot_16gb.yaml").read_text(encoding="utf-8"))["sources"]
    category = {source["id"]: source["category"] for source in recipe}
    contracts = _contracts()

    frozen = {name for name, row in contracts.items()
              if row.get("status") == "FROZEN" and name not in plan["accepted_deferrals"]}
    families = {contracts[name]["reader_family"] for name in frozen}
    categories = {category[name] for name in frozen}

    assert len(frozen) >= plan["minimum_executed_allocations"], sorted(frozen)
    assert len(categories) >= plan["minimum_stage_coverage"]["semantic_groups"], sorted(categories)
    assert (len(families)
            >= plan["minimum_stage_coverage"]["distinct_reader_or_acquisition_families"]), (
        sorted(families))
