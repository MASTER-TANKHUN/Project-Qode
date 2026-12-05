"""Composite resolution: one physical acquisition, two logical allocations.

The locked acceptance shape, tested against the real manifests rather than only
against fixtures:

    Allocation A --.
                   >-- same pinned component artifact
    Allocation B --'

    physical acquisition count = 1
    network bytes              = counted once
    allocation contexts        = 2, distinct
    canonical content bytes    = identical
    physical provenance        = the same artifact identity for both

The last line is the one that is easy to lose. Deduplicating the fetch is
correct; deduplicating the *provenance* would produce records that cannot say
which allocation they were read as.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data_pipeline.m17_composite import (
    COMPONENT_DATASET, COMPONENT_REPOSITORY, ComponentRef, ComponentRegistry,
    CompositeResolutionError, composite_provenance, resolve_components, shared_components,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "configs" / "m17_acquisition_manifests"

RUST = ComponentRef(COMPONENT_REPOSITORY, "rust-lang/rust", "153ecc4f74035b709bb3e1eb9546f1d934865042")


def _manifest(allocation_id: str) -> dict:
    return json.loads((MANIFESTS / f"{allocation_id}.json").read_text(encoding="utf-8"))


def _fetch(payload: bytes = b'{"text": "hello"}\n'):
    """An acquire function that records how many times it was actually called."""

    calls: list[str] = []

    def acquire(ref: ComponentRef) -> dict:
        calls.append(ref.identity)
        return {"path": f"/cache/{ref.identity}", "bytes": payload,
                "network_bytes": len(payload), "new_materialized_bytes": len(payload)}

    return acquire, calls


def test_two_allocations_naming_one_component_acquire_it_once() -> None:
    acquire, calls = _fetch()
    registry = ComponentRegistry()
    first = registry.acquire(RUST, allocation_id="repo_docs", acquire=acquire)
    second = registry.acquire(RUST, allocation_id="repo_tests", acquire=acquire)

    assert registry.physical_acquisitions == 1
    assert calls == [RUST.identity], "the second allocation must not refetch"
    assert first is second, "one artifact, not two copies of one artifact"
    assert second.used_by == ["repo_docs", "repo_tests"]
    assert registry.totals()["network_bytes"] == len(b'{"text": "hello"}\n')
    assert registry.totals()["component_references"] == 2


def test_the_second_allocation_is_free_physically_and_visible_logically() -> None:
    """A cache hit charges nothing and still has to appear in the accounting."""

    acquire, _ = _fetch()
    registry = ComponentRegistry()
    registry.acquire(RUST, allocation_id="repo_docs", acquire=acquire)
    registry.acquire(RUST, allocation_id="repo_tests", acquire=acquire)
    totals = registry.totals()
    component = totals["components"][0]
    assert component["reuse_count"] == 1
    assert component["used_by"] == ["repo_docs", "repo_tests"]
    assert totals["unique_components"] == 1


def test_canonical_content_is_identical_and_provenance_is_not() -> None:
    """One physical object, two allocation interpretations.

    The bytes must compare equal -- reading a component under two allocations
    must not perturb it -- while the provenance must distinguish the two, or the
    corpus cannot say which allocation a record was admitted under.
    """

    acquire, _ = _fetch()
    registry = ComponentRegistry()
    docs = registry.acquire(RUST, allocation_id="repo_docs", acquire=acquire)
    tests = registry.acquire(RUST, allocation_id="repo_tests", acquire=acquire)
    assert docs.artifact["bytes"] == tests.artifact["bytes"]

    docs_provenance = composite_provenance(allocation_id="repo_docs", ref=RUST)
    tests_provenance = composite_provenance(allocation_id="repo_tests", ref=RUST)
    assert docs_provenance != tests_provenance
    assert docs_provenance["component_identity"] == tests_provenance["component_identity"], (
        "physical identity is shared")
    assert docs_provenance["composite_allocation_id"] != tests_provenance["composite_allocation_id"]


def test_component_identity_is_the_pinned_revision_not_a_local_path() -> None:
    """Two machines with different caches must agree on what they hold."""

    assert RUST.identity == "repository:rust-lang/rust@153ecc4f74035b709bb3e1eb9546f1d934865042"
    moved = ComponentRef(COMPONENT_REPOSITORY, "rust-lang/rust", RUST.revision)
    assert moved.identity == RUST.identity
    other_commit = ComponentRef(COMPONENT_REPOSITORY, "rust-lang/rust", "0" * 40)
    assert other_commit.identity != RUST.identity


def test_a_dataset_component_is_pinned_by_its_file_manifest_too() -> None:
    """A revision fixes the repository; it does not fix the selection from it."""

    with pytest.raises(CompositeResolutionError, match="file manifest"):
        resolve_components({"manifest_kind": "composite_materialization_plan",
                            "inputs": [{"dataset": "common-pile/news_filtered",
                                        "revision": "abc123"}]})
    refs = resolve_components({"manifest_kind": "composite_materialization_plan",
                               "inputs": [{"dataset": "common-pile/news_filtered",
                                           "revision": "abc123",
                                           "file_manifest_sha256": "deadbeef"}]})
    assert refs[0].kind == COMPONENT_DATASET
    assert refs[0].identity.endswith("#deadbeef")


def test_an_unpinned_component_is_refused_rather_than_resolved() -> None:
    with pytest.raises(CompositeResolutionError, match="pinned commit"):
        resolve_components({"manifest_kind": "composite_materialization_plan",
                            "inputs": [{"repository": "rust-lang/rust"}]})


def test_a_composite_with_no_components_is_refused() -> None:
    with pytest.raises(CompositeResolutionError, match="no components"):
        resolve_components({"manifest_kind": "composite_materialization_plan", "inputs": []})


def test_a_non_composite_manifest_is_refused() -> None:
    with pytest.raises(CompositeResolutionError, match="not a composite"):
        resolve_components({"manifest_kind": "http_object_manifest"})


def test_the_real_repo_composites_share_every_component() -> None:
    """The recipe's actual arithmetic, not a fixture's.

    Five allocations name the same six repositories. Acquired naively that is
    thirty checkouts; resolved it is six, and the stage that reports thirty is
    charging the corpus five times for bytes it moved once.
    """

    allocations = ["repo_docs", "repo_tests", "repo_config_build_ci",
                   "change_custom_histories", "code_additional_repo_neighborhoods"]
    manifests = [_manifest(allocation_id) for allocation_id in allocations]
    refs = {allocation_id: resolve_components(manifest)
            for allocation_id, manifest in zip(allocations, manifests)}

    identities = {allocation_id: {ref.identity for ref in rows} for allocation_id, rows in refs.items()}
    assert len(set(map(frozenset, identities.values()))) == 1, "all five resolve to one component set"
    assert len(next(iter(identities.values()))) == 6

    shared = shared_components(manifests)
    assert len(shared) == 6
    assert all(users == sorted(allocations) for users in shared.values())

    acquire, calls = _fetch()
    registry = ComponentRegistry()
    for allocation_id in allocations:
        for ref in refs[allocation_id]:
            registry.acquire(ref, allocation_id=allocation_id, acquire=acquire)
    assert registry.physical_acquisitions == 6, "not 30"
    assert len(calls) == 6
    assert registry.totals()["component_references"] == 30


def test_the_dataset_composites_resolve_and_do_not_collide_with_the_repo_ones() -> None:
    """The other two composites are Common Pile datasets, pinned separately."""

    prose = _manifest("english_common_pile_prose")
    legal = _manifest("knowledge_government_legal_economic")
    prose_refs = resolve_components(prose)
    legal_refs = resolve_components(legal)
    assert {ref.kind for ref in prose_refs + legal_refs} == {COMPONENT_DATASET}
    assert len(prose_refs) == 3 and len(legal_refs) == 4
    assert not ({ref.identity for ref in prose_refs} & {ref.identity for ref in legal_refs})
    assert not shared_components([prose, legal]), "these two share nothing; only repos overlap"


def test_the_production_adapter_shares_one_registry_across_allocations(monkeypatch, tmp_path) -> None:
    """The dedup has to be in the path a stage actually runs, not only in a helper.

    Five allocations name six repositories. Without a shared registry the
    adapter performs thirty checkouts and every ledger reports the full cost, so
    this asserts the count against the function the stage runner calls.
    """

    from data_pipeline import m17_execution
    from data_pipeline.m17_composite import ComponentRegistry

    checkouts: list[str] = []

    def fake_git(source, *, manifest, output_dir, allow_download=False, **_):
        key = str(source["id"])
        checkouts.append(f"{key}@{source['immutable_revision']}")
        target = Path(output_dir) / key
        target.mkdir(parents=True, exist_ok=True)
        return {"adapter": "git_commit_snapshot", "checkout": str(target),
                "network_bytes": 1000, "new_materialized_bytes": 1000}

    monkeypatch.setattr(m17_execution, "acquire_git_snapshot", fake_git)
    monkeypatch.setattr(m17_execution, "_verify_git_licenses", lambda *a, **k: True)

    registry = ComponentRegistry()
    allocations = ["repo_docs", "repo_tests", "repo_config_build_ci",
                   "change_custom_histories", "code_additional_repo_neighborhoods"]
    for allocation_id in allocations:
        manifest = _manifest(allocation_id)
        source = {"id": allocation_id, "immutable_revision": manifest["source_revision"],
                  "sampling_unit": "repository_group", "source_dataset": allocation_id,
                  "target_raw_bytes": manifest["selection"]["target_raw_bytes"]}
        result = m17_execution.acquire_composite(
            source, manifest=manifest, output_dir=tmp_path,
            budget_bytes=10 ** 12, allow_download=True, registry=registry)
        assert all(row.get("component_identity") for row in result["components"])

    assert registry.physical_acquisitions == 6, f"expected 6 checkouts, got {len(checkouts)}"
    assert len(checkouts) == 6
    totals = registry.totals()
    assert totals["network_bytes"] == 6000, "six components, charged once each"
    assert totals["component_references"] == 30
    # Physical dedup must not erase which allocations used the artifact.
    assert all(len(row["used_by"]) == 5 for row in totals["components"])


def _record(text: str):
    from data_pipeline.m17_adapters import record_from_mapping
    return record_from_mapping({"document_id": text[:8], "content": text},
                               source_dataset="d", source_family="f", source_revision="r")


def test_shared_bytes_do_not_become_duplicate_training_content() -> None:
    """The closure invariant physical dedup does not imply.

    Paying once for a checkout is about acquisition. If two allocations then
    both extract the same README, the corpus holds that text twice and a model
    sees it twice. Provenance keeps both contexts; the content enters once.
    """

    from data_pipeline.m17_stage_runner import ContentAdmissionLedger

    ledger = ContentAdmissionLedger(allocation_order=("repo_docs", "repo_tests"))
    identity = ledger.content_identity("# Rust\n", source_revision="153ecc4")
    assert ledger.content_identity("# Rust\n", source_revision="153ecc4") == identity, (
        "content identity must not depend on which allocation asked")

    ledger.begin("repo_docs")
    assert ledger.admit(identity, allocation_id="repo_docs") is True
    ledger.begin("repo_tests")
    assert ledger.admit(identity, allocation_id="repo_tests") is False

    report = ledger.to_dict()
    assert report["canonical_contents_admitted"] == 1
    assert report["content_references"] == 2, "both references are kept"
    assert report["shared_content"][identity] == ["repo_docs", "repo_tests"]
    assert report["duplicates_suppressed"] == {"repo_tests": 1}


def test_the_same_text_at_two_revisions_is_two_facts_not_one() -> None:
    """Revision is part of content identity; allocation deliberately is not."""

    from data_pipeline.m17_stage_runner import ContentAdmissionLedger

    ledger = ContentAdmissionLedger(allocation_order=("a",))
    assert (ledger.content_identity("x", source_revision="v1")
            != ledger.content_identity("x", source_revision="v2"))


def test_the_award_is_deterministic_rather_than_first_to_finish() -> None:
    """Otherwise corpus composition depends on execution order.

    "First allocation to reach the content keeps it" is reproducible only if the
    order is fixed, so the ledger is given the order and refuses to run
    backwards through it instead of quietly producing a different corpus.
    """

    from data_pipeline.m17_stage_runner import ContentAdmissionLedger, OutOfDeclaredOrder

    ledger = ContentAdmissionLedger(allocation_order=("repo_docs", "repo_tests"))
    ledger.begin("repo_tests")
    with pytest.raises(OutOfDeclaredOrder, match="declared order"):
        ledger.begin("repo_docs")

    unknown = ContentAdmissionLedger(allocation_order=("repo_docs",))
    with pytest.raises(OutOfDeclaredOrder, match="not in the frozen allocation order"):
        unknown.begin("something_else")


def test_a_suppressed_duplicate_does_not_consume_the_admitted_budget(tmp_path) -> None:
    """Suppression happens before the budget check, or a duplicate displaces a record."""

    import json

    from data_pipeline.m17_read_contract import load_read_contracts
    from data_pipeline.m17_stage_runner import (
        AllocationLedger, ContentAdmissionLedger, read_allocation,
    )

    contract = load_read_contracts(ROOT / "configs/m17_source_read_contracts.yaml")["thai_hplt3"]
    import zstandard

    container = tmp_path / "rows.jsonl.zst"
    rows = [{"id": "a", "text": "shared"}, {"id": "b", "text": "unique"}]
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
    container.write_bytes(zstandard.ZstdCompressor().compress(raw))

    admission = ContentAdmissionLedger(allocation_order=("first", "second"))
    source = {"source_dataset": "d", "source_family": "f", "immutable_revision": "rev1"}
    emitted = {}
    for allocation_id in ("first", "second"):
        admission.begin(allocation_id)
        ledger = AllocationLedger(allocation_id=allocation_id)
        emitted[allocation_id] = list(read_allocation(
            allocation_id=allocation_id, contract=contract, containers=[container],
            source=source, admitted_budget_bytes=10_000, ledger=ledger,
            content_admission=admission))
        if allocation_id == "second":
            assert ledger.duplicate_content_suppressed == 2
            assert ledger.admitted_corpus_bytes == 0

    assert len(emitted["first"]) == 2
    assert emitted["second"] == [], "every record was already in the corpus"
    assert admission.to_dict()["canonical_contents_admitted"] == 2
