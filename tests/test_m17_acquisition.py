from __future__ import annotations

import json
import copy
import tempfile
from pathlib import Path

import pytest
import yaml

from data_pipeline.m17_acquisition import REGISTRY_VERSION, validate_registry
from data_pipeline.m17_pilot import load_pilot_config, load_pilot_storage
from data_pipeline.m17_execution import (
    ACQUISITION_ENTRYPOINTS,
    GROUPED_SAMPLING_UNITS,
    acquire_composite,
    acquire_generated,
    materialize_composite,
    materialize_generated,
    plan_stage_selection,
    resolve_entrypoint,
    stage_budget_bytes,
)


ROOT = Path(__file__).resolve().parents[1]
STAGE_BYTES = 100_000_000


def _fixture():
    config = load_pilot_config(ROOT / "configs/m17_pilot_16gb.yaml")
    registry = yaml.safe_load((ROOT / "configs/m17_pilot_acquisition_registry.yaml").read_text(encoding="utf-8"))
    by_id = {row["allocation_id"]: row for row in registry["allocations"]}
    return config, registry, by_id


def _manifest_for(by_id, allocation_id: str):
    return json.loads((ROOT / by_id[allocation_id]["evidence"]).read_text(encoding="utf-8"))


def test_registry_is_derived_for_all_current_allocations() -> None:
    config = load_pilot_config(ROOT / "configs/m17_pilot_16gb.yaml")
    registry = yaml.safe_load((ROOT / "configs/m17_pilot_acquisition_registry.yaml").read_text(encoding="utf-8"))
    assert registry["registry_version"] == REGISTRY_VERSION
    assert {row["allocation_id"] for row in registry["allocations"]} == {source.id for source in config.sources}
    assert len(registry["allocations"]) == 34


def test_registry_preflight_has_executable_paths_and_immutable_manifests() -> None:
    config = load_pilot_config(ROOT / "configs/m17_pilot_16gb.yaml")
    storage = load_pilot_storage(ROOT / "configs/local/m17_pilot_windows.yaml")
    registry = yaml.safe_load((ROOT / "configs/m17_pilot_acquisition_registry.yaml").read_text(encoding="utf-8"))
    result = validate_registry(config, registry, storage=storage)
    assert result["mapped_count"] == 34
    assert result["status"] == "PASS"
    assert result["blocked_count"] == 0
    assert result["ready_count"] == 34
    assert all(resolve_entrypoint(row["adapter"]) for row in registry["allocations"])
    assert not result.get("payload_downloaded", False)


def test_verified_local_evidence_is_hash_checked() -> None:
    config = load_pilot_config(ROOT / "configs/m17_pilot_16gb.yaml")
    storage = load_pilot_storage(ROOT / "configs/local/m17_pilot_windows.yaml")
    registry = yaml.safe_load((ROOT / "configs/m17_pilot_acquisition_registry.yaml").read_text(encoding="utf-8"))
    result = validate_registry(config, registry, storage=storage)
    by_id = {row["allocation_id"]: row for row in result["allocations"]}
    assert by_id["code_project_codenet_source_manifest"]["status"] == "READY"
    assert by_id["repair_project_codenet"]["status"] == "READY"
    assert by_id["repair_runbugrun"]["status"] == "READY"
    assert by_id["repair_swe_gym"]["status"] == "READY"


def test_materializers_are_deterministic_for_locked_inputs() -> None:
    config = load_pilot_config(ROOT / "configs/m17_pilot_16gb.yaml")
    registry = yaml.safe_load((ROOT / "configs/m17_pilot_acquisition_registry.yaml").read_text(encoding="utf-8"))
    by_id = {row["allocation_id"]: row for row in registry["allocations"]}
    for allocation_id in ("english_common_pile_prose", "repair_synthetic_code_mutation_repair"):
        source = next(s.raw for s in config.sources if s.id == allocation_id)
        manifest = json.loads((ROOT / by_id[allocation_id]["evidence"]).read_text(encoding="utf-8"))
        fn = materialize_composite if manifest["manifest_kind"] == "composite_materialization_plan" else materialize_generated
        first = fn(source, manifest=manifest, write_output=False)
        second = fn(copy.deepcopy(source), manifest=json.loads(json.dumps(manifest)), write_output=False)
        assert first["output_identity"] == second["output_identity"]


def test_payload_adapters_refuse_without_explicit_download() -> None:
    config = load_pilot_config(ROOT / "configs/m17_pilot_16gb.yaml")
    registry = yaml.safe_load((ROOT / "configs/m17_pilot_acquisition_registry.yaml").read_text(encoding="utf-8"))
    source = next(s.raw for s in config.sources if s.id == "thai_wangchanlion_web")
    manifest = json.loads((ROOT / registry["allocations"][0]["evidence"]).read_text(encoding="utf-8"))
    from data_pipeline.m17_execution import acquire_hf_files
    try:
        acquire_hf_files(source, manifest=manifest, cache_dir=ROOT / "tmp", selected_files=[], allow_download=False)
    except PermissionError:
        pass
    else:
        raise AssertionError("payload adapter must remain fail-closed without allow_download")


def test_every_allocation_has_an_executable_acquisition_path() -> None:
    """A validated plan is not an executable path; this asserts the second one."""

    config, registry, _ = _fixture()
    storage = load_pilot_storage(ROOT / "configs/local/m17_pilot_windows.yaml")
    result = validate_registry(config, registry, storage=storage, stage_total_bytes=STAGE_BYTES)
    assert result["status"] == "PASS"
    assert result["executable_count"] == 34
    assert result["stage_planned_count"] == 34
    for row in result["allocations"]:
        assert row["executable"], row["allocation_id"]
        assert row["acquisition_entrypoint"], row["allocation_id"]


def test_stage_selection_is_deterministic_bounded_and_non_empty() -> None:
    config, _registry, by_id = _fixture()
    for source in config.sources:
        manifest = _manifest_for(by_id, source.id)
        budget = stage_budget_bytes(source.target_raw_bytes, stage_total_bytes=STAGE_BYTES,
                                    corpus_total_bytes=config.target_raw_bytes)
        first = plan_stage_selection(source.raw, manifest=manifest, budget_bytes=budget)
        second = plan_stage_selection(json.loads(json.dumps(dict(source.raw))),
                                      manifest=json.loads(json.dumps(manifest)), budget_bytes=budget)
        assert first == second, source.id
        assert first["selected_units"], source.id
        if first["sampling_unit"] in GROUPED_SAMPLING_UNITS and not first["container_manifest"]:
            # Group admission is a hard ceiling; record admission only has to cover.
            assert first["selected_bytes"] <= budget, source.id


def test_stage_selection_is_bound_to_the_allocation_identity() -> None:
    """The rank must be keyed by allocation and revision, not by path order."""

    config, _registry, by_id = _fixture()
    source = next(s for s in config.sources if s.id == "english_gneissweb")
    manifest = _manifest_for(by_id, source.id)
    budget = 2_000_000
    base = plan_stage_selection(source.raw, manifest=manifest, budget_bytes=budget)
    moved = plan_stage_selection({**source.raw, "id": "english_gneissweb_shadow"},
                                 manifest=manifest, budget_bytes=budget)
    rerevisioned = plan_stage_selection({**source.raw, "immutable_revision": "0" * 40},
                                        manifest=manifest, budget_bytes=budget)
    assert base["selected_units"] != moved["selected_units"]
    assert base["selected_units"] != rerevisioned["selected_units"]


def test_composite_and_generated_refuse_without_their_explicit_flag() -> None:
    config, _registry, by_id = _fixture()
    composite = next(s.raw for s in config.sources if s.id == "repo_docs")
    generated = next(s.raw for s in config.sources if s.id == "synthetic_verified_math")
    with pytest.raises(PermissionError):
        acquire_composite(composite, manifest=_manifest_for(by_id, "repo_docs"),
                          output_dir=ROOT / "does-not-exist", budget_bytes=1)
    with pytest.raises(PermissionError):
        acquire_generated(generated, manifest=_manifest_for(by_id, "synthetic_verified_math"),
                          output_dir=ROOT / "does-not-exist", budget_bytes=1)


def test_generated_refuses_to_invent_externally_seeded_content() -> None:
    """Tranches seeded from an approved dataset must not be synthesised blind."""

    config, _registry, by_id = _fixture()
    source = next(s.raw for s in config.sources if s.id == "synthetic_grounded_bilingual")
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(PermissionError):
            acquire_generated(source, manifest=_manifest_for(by_id, "synthetic_grounded_bilingual"),
                              output_dir=tmp, budget_bytes=4096, allow_generate=True)


def test_generated_internal_seed_space_is_deterministic_and_budget_bounded() -> None:
    config, _registry, by_id = _fixture()
    source = next(s.raw for s in config.sources if s.id == "synthetic_verified_math")
    manifest = _manifest_for(by_id, "synthetic_verified_math")
    budget = 8192
    runs = []
    for _attempt in range(2):
        with tempfile.TemporaryDirectory() as tmp:
            runs.append(acquire_generated(source, manifest=manifest, output_dir=tmp,
                                          budget_bytes=budget, allow_generate=True))
    assert runs[0]["payload_sha256"] == runs[1]["payload_sha256"]
    assert runs[0]["records"] == runs[1]["records"] > 0
    assert budget <= runs[0]["bytes"] < budget + 4096  # overshoot is one record at most
    assert runs[0]["output_identity"] == materialize_generated(source, manifest=manifest, write_output=False)["output_identity"]


def test_the_download_gate_probe_covers_every_network_capable_adapter() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("gate", ROOT / "scripts/gate_m17_acquisition_layer.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    config, registry, _ = _fixture()
    probe = gate.probe_download_gate(config, registry)
    assert probe["status"] == "PASS"
    assert probe["failures"] == []
    # Every allocation is accounted for as either gated or local-only, and the
    # local-only set is exactly the already-downloaded verified artifacts.
    assert len(probe["refused"]) + len(probe["local_only"]) == 34
    assert set(probe["local_only"]) == {
        "code_project_codenet_source_manifest", "repair_project_codenet",
        "repair_runbugrun", "repair_swe_gym",
    }
    assert set(ACQUISITION_ENTRYPOINTS) >= set(gate.NETWORK_GATED) | set(gate.LOCAL_ONLY)


def test_read_contracts_are_fail_closed_until_reviewed() -> None:
    """A contract only becomes usable when its semantics are frozen by a human."""

    from data_pipeline.m17_read_contract import (
        STATUS_BLOCKED_PENDING_REPIN, STATUS_FROZEN, load_read_contracts,
    )

    config, _registry, _by_id = _fixture()
    contracts = load_read_contracts(ROOT / "configs/m17_source_read_contracts.yaml")
    assert set(contracts) == {source.id for source in config.sources}
    for contract in contracts.values():
        if contract.status == STATUS_FROZEN:
            continue
        with pytest.raises(PermissionError):
            contract.require_usable()
    # Two pinned manifests carry only documentation and media, so no acquisition
    # of them could ever yield a record. The allocations stay reserved in the
    # recipe: the manifest is what is invalid, not the corpus decision.
    blocked = {c.allocation_id for c in contracts.values() if c.status == STATUS_BLOCKED_PENDING_REPIN}
    # `thai_hplt3` was here too, and was re-pinned to the publisher's own
    # datalake once discovery showed the HuggingFace repository was a pointer.
    # `english_gneissweb` cannot be fixed that way: no revision of that
    # repository holds payload, because GneissWeb is a recipe rather than a
    # released corpus. It stays blocked pending a corpus-policy decision.
    assert blocked == {"english_gneissweb"}


def test_reader_family_derivation_never_infers_semantics() -> None:
    from data_pipeline.m17_read_contract import (
        REQUIRED_SEMANTIC_FIELDS, derive_reader_family, load_read_contracts,
    )

    _config, _registry, by_id = _fixture()
    assert derive_reader_family(_manifest_for(by_id, "math_finemath_4plus")) == "parquet"
    assert derive_reader_family(_manifest_for(by_id, "english_dclm")) == "jsonl_zst"
    assert derive_reader_family(_manifest_for(by_id, "math_mathlib4")) == "git_tree"
    # Re-pinned to six .jsonl.zst shards, so a container format is now derivable
    # where none was before. What must stay absent is any inferred *semantics*,
    # which is what the contract check below asserts.
    assert derive_reader_family(_manifest_for(by_id, "thai_hplt3")) == "jsonl_zst"
    # Deriving a container format must not populate any semantic decision.
    # Picked dynamically rather than by name: this used to name
    # math_finemath_4plus, which has since been reviewed and frozen. What is
    # being asserted is the property, so the example should follow the property.
    contracts = load_read_contracts(ROOT / "configs/m17_source_read_contracts.yaml")
    unreviewed = [contract for contract in contracts.values()
                  if contract.status == "NEEDS_REVIEW" and contract.reader_family]
    assert unreviewed, "every contract is reviewed; this guard needs a different example"
    for contract in unreviewed:
        assert all(contract.semantics[key] is None for key in REQUIRED_SEMANTIC_FIELDS), (
            f"{contract.allocation_id}: a derived container format populated a semantic field")


def test_a_missing_reader_is_reported_on_its_own_axis() -> None:
    """Deferral reasons are independent; one never masks another.

    The rest of the eligibility rule — physical transfer and materialization
    envelopes — is exercised in tests/test_m17_envelope.py, which is where the
    refutations of "streaming reader" and "pinned size" as bounds are pinned.
    """

    from data_pipeline.m17_envelope import StageCeilings, allocation_envelope
    from data_pipeline.m17_read_contract import (
        REASON_NO_READER, ReadContract, STATUS_FROZEN, stage_eligibility,
    )

    envelope = allocation_envelope(
        allocation_id="x", entrypoint="generated_freeze",
        plan={"selected_bytes": 1 << 20, "sizes_pinned": True, "selected_units": ["a"]},
        admitted_limit=1 << 20,
    )
    verdict = stage_eligibility(
        "x",
        ReadContract(allocation_id="x", status=STATUS_FROZEN, reader_family="sql_lrz",
                     semantics={}, capabilities={}),
        envelope=envelope,
        ceilings=StageCeilings(allocation_network_ceiling_bytes=1 << 30,
                               allocation_new_disk_ceiling_bytes=1 << 30, allocation_temp_disk_ceiling_bytes=1 << 30),
        implemented_families=frozenset({"jsonl", "json_bz2"}),
    )
    assert verdict["reasons"] == [REASON_NO_READER]
