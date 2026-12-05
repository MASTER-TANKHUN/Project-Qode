"""The real 100 MB stage, checked against what it claims about itself.

These read the run reports rather than re-running the stage, so they guard the
closure the way a reviewer would: not "does the code work" but "does the record
of the run hold together".
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def test_every_closure_check_passed() -> None:
    closure = _load("m17_closure.json")
    failed = {name: row for name, row in closure["checks"].items() if row["result"] != "PASS"}
    assert not failed, failed
    assert closure["m17_complete"]


def test_the_run_stayed_inside_every_frozen_ceiling() -> None:
    """The ceilings were frozen before the run and are not advisory."""

    run = _load("m17_100mb_stage_run.json")
    ceilings = json.loads(
        (ROOT / "configs/m17_stage_100mb_ceilings.json").read_text("utf-8"))["per_allocation"]
    for row in run["allocations"]:
        ceiling = ceilings[row["allocation_id"]]["allocation_network_ceiling_bytes"]
        assert row["network_transfer_bytes"] <= ceiling, row["allocation_id"]
        assert not row["failures"], row["allocation_id"]


def test_the_corpus_is_a_function_of_the_frozen_inputs() -> None:
    """Two runs, same plan, same order, same corpus -- byte for byte."""

    run, rerun = _load("m17_100mb_stage_run.json"), _load("m17_100mb_stage_rerun.json")
    assert run["corpus_fingerprint"] == rerun["corpus_fingerprint"]
    assert run["allocation_order"] == rerun["allocation_order"]
    assert run["per_allocation_content_hashes"] == rerun["per_allocation_content_hashes"]
    assert run["totals"]["records_emitted"] == rerun["totals"]["records_emitted"]


def test_content_admitted_once_matches_records_emitted() -> None:
    """The ledger and the run must agree about what entered the corpus.

    They did not at first: a record claimed for admission and then stopped by
    the admitted budget left an award standing for content no record carries.
    """

    run = _load("m17_100mb_stage_run.json")
    admission = run["content_admission"]
    totals = run["totals"]
    assert admission["canonical_contents_admitted"] == totals["records_emitted"]
    assert (admission["content_references"]
            == totals["records_emitted"] + totals["duplicate_content_suppressed"])


def test_duplicate_suppression_did_not_consume_budget() -> None:
    """Suppression happens before the charge, so a duplicate displaces nothing."""

    run = _load("m17_100mb_stage_run.json")
    suppressed = {row["allocation_id"]: row["duplicate_content_suppressed"]
                  for row in run["allocations"] if row["duplicate_content_suppressed"]}
    assert suppressed, "the run should have met at least one duplicate to prove this"
    for allocation_id in suppressed:
        row = next(r for r in run["allocations"] if r["allocation_id"] == allocation_id)
        assert row["records_emitted"] + row["duplicate_content_suppressed"] <= row["rows_read"]


def test_every_allocation_recorded_a_byte_range_identity_and_a_stop_reason() -> None:
    run = _load("m17_100mb_stage_run.json")
    for allocation_id, row in run["acquisitions"].items():
        assert row["identities"], f"{allocation_id} read bytes without recording their identity"
        assert row["stop_reason"], f"{allocation_id} stopped without saying why"


def test_the_under_delivering_allocation_is_reported_rather_than_hidden() -> None:
    """CommitPack contributes ~30 KB against a 3.1 MB target, and says so.

    Its content is the commit message, so its yield is 0.011 admitted bytes per
    raw byte. The shortfall is a fact about the source under this contract; the
    envelope was not enlarged and the selection was not widened to hide it.
    """

    closure = _load("m17_closure.json")
    under = closure["under_delivering_allocations"]
    assert "change_commitpack" in under
    assert under["change_commitpack"]["admitted_bytes"] < 100_000
    assert under["change_commitpack"]["contribution_target"] > 3_000_000


def test_the_closure_artifacts_are_hashed() -> None:
    closure = _load("m17_closure.json")
    for relative, digest in closure["closure_artifact_sha256"].items():
        assert digest and len(digest) == 64, relative
        assert (ROOT / relative).is_file(), relative
