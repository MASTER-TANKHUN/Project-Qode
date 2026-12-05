"""What a repository holds is not what an allocation is.

Found by running the frozen planner against the real manifests before the first
real stage, not by reasoning about it. Every selection below was deterministic,
reproducible, and wrong:

    thai_fineweb2_candidate  -> data/fil_Latn/test/000_00000.parquet   (Filipino)
    math_finemath_4plus      -> finemath-3plus/train-00023-...parquet  (3+, not 4+)
    change_commitpack        -> .gitattributes, README.md, commitpack.py

An HF manifest enumerates a whole tree, and a tree holds repository furniture,
the publisher's own eval results, and -- the case that actually matters --
sibling directories that are different corpora.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from data_pipeline.m17_execution import (
    in_data_scope, plan_stage_selection, stage_budget_bytes, stage_units,
)
from data_pipeline.m17_pilot import load_pilot_config

ROOT = Path(__file__).resolve().parents[1]
STAGE_BYTES = 100_000_000

#: The *container* each reader family opens, per suffix. Deliberately not the
#: record format: peS2o names its JSON-lines objects ``.zst`` with no ``.jsonl``
#: in sight, which is precisely how that contract was first frozen as zst_text
#: and read the container instead of the record. So a suffix may not be used to
#: infer semantics -- only to rule out units the reader cannot open at all,
#: which is what catches a README ranked into a corpus.
FAMILY_SUFFIXES = {
    "jsonl": (".jsonl",), "jsonl_zst": (".jsonl.zst", ".zst"), "jsonl_gz": (".jsonl.gz", ".gz"),
    "json_gz": (".json.gz", ".gz"), "zst_text": (".zst",), "gz_text": (".gz",),
    "parquet": (".parquet",), "csv_gz": (".csv.gz", ".gz"),
}


def _contracts() -> dict:
    return yaml.safe_load(
        (ROOT / "configs/m17_source_read_contracts.yaml").read_text(encoding="utf-8"))["contracts"]


def _plans():
    config = load_pilot_config(ROOT / "configs/m17_pilot_16gb.yaml")
    corpus = sum(int(source.raw["target_raw_bytes"]) for source in config.sources)
    contracts = _contracts()
    for source in config.sources:
        contract = contracts.get(source.id) or {}
        if contract.get("status") != "FROZEN":
            continue
        manifest = json.loads(
            (ROOT / f"configs/m17_acquisition_manifests/{source.id}.json").read_text("utf-8"))
        budget = stage_budget_bytes(int(source.raw["target_raw_bytes"]),
                                    stage_total_bytes=STAGE_BYTES, corpus_total_bytes=corpus)
        plan = plan_stage_selection(source.raw, manifest=manifest, budget_bytes=budget)
        yield source.id, contract, manifest, plan


def test_every_frozen_allocation_selects_units_its_own_reader_can_read() -> None:
    """The generic guard. A README is not a jsonl shard, whatever its rank."""

    checked = 0
    for allocation_id, contract, _manifest, plan in _plans():
        suffixes = FAMILY_SUFFIXES.get(contract["reader_family"])
        if not suffixes:
            continue
        assert plan["selected_units"], f"{allocation_id} selects nothing"
        for key in plan["selected_units"]:
            assert key.endswith(suffixes), (
                f"{allocation_id}: selected {key!r}, which its {contract['reader_family']} "
                "reader cannot read")
        checked += 1
    assert checked >= 8, "the guard must cover the effective-plan candidates"


def test_the_thai_allocation_selects_thai() -> None:
    """The defect in its most concrete form."""

    selected = {allocation_id: plan["selected_units"]
                for allocation_id, _c, _m, plan in _plans()}
    for key in selected["thai_fineweb2_candidate"]:
        assert key.startswith("data/tha_Thai/"), key
        assert "fil_Latn" not in key


def test_the_four_plus_allocation_does_not_select_the_three_plus_subset() -> None:
    """Sibling subsets under one repository are different corpora."""

    selected = {allocation_id: plan["selected_units"]
                for allocation_id, _c, _m, plan in _plans()}
    for key in selected["math_finemath_4plus"]:
        assert key.startswith("finemath-4plus/"), key
        assert "3plus" not in key


def test_scope_is_pinned_in_the_manifest_with_its_reason() -> None:
    """A scope is a declaration about what the allocation is, so it is reviewable."""

    for allocation_id, _contract, manifest, _plan in _plans():
        if manifest.get("manifest_kind") != "hf_dataset_tree":
            continue
        scope = manifest.get("data_scope")
        assert scope, f"{allocation_id} pins a whole repository tree with no data scope"
        assert scope.get("basis"), f"{allocation_id} declares a scope without saying why"
        assert scope.get("include_prefixes") or scope.get("include_suffixes"), allocation_id


def test_scoping_removes_only_out_of_scope_units() -> None:
    """The filter must not quietly drop data along with the furniture."""

    for allocation_id, _contract, manifest, _plan in _plans():
        if manifest.get("manifest_kind") != "hf_dataset_tree":
            continue
        scope = manifest["data_scope"]
        kept = {unit["key"] for unit in stage_units(manifest)}
        dropped = [row["path"] for row in manifest["files"] if row["path"] not in kept]
        assert kept, allocation_id
        assert all(not in_data_scope(key, scope) for key in dropped), allocation_id


def test_grouping_is_relative_to_the_scope_or_the_allocation_selects_nothing() -> None:
    """The second defect, caused by fixing the first.

    With the corpus under ``data/``, grouping on the first path component made
    every CommitPack language one group, whose size no staged budget can hold --
    so a group-sampled allocation silently selected nothing at all. The group is
    the first component below the scope, which is what event_group means here.
    """

    plans = {allocation_id: plan for allocation_id, _c, _m, plan in _plans()}
    commitpack = plans["change_commitpack"]
    assert commitpack["selected_units"], "group admission must not collapse to one group"
    assert len(commitpack["selected_units"]) > 1
    languages = {key.split("/")[1] for key in commitpack["selected_units"]}
    assert len(languages) == len(commitpack["selected_units"]), (
        "each selected group should be a distinct language directory")
    assert commitpack["selected_bytes"] <= 3_125_000


def test_an_unscoped_manifest_is_unaffected() -> None:
    """HPLT pins only its own six shards; scoping must be a no-op there."""

    manifest = json.loads(
        (ROOT / "configs/m17_acquisition_manifests/thai_hplt3.json").read_text("utf-8"))
    assert "data_scope" not in manifest
    assert len(stage_units(manifest)) == 6
    assert in_data_scope("anything", None)
