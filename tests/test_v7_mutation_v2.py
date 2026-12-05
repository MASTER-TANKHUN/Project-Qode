from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from scripts.audit_coqtok_v7_mutation_supply import mutation_sites
from scripts.run_coqtok_v7_mutation_v2 import (
    atomic_write_bytes,
    docker_phase_command,
    write_final_receipt,
)
from train.coqtok_v7_mutation import CANDIDATE_SCHEMA, CANDIDATE_STATUS
from train.coqtok_v7_mutation_v2 import (
    CANDIDATE_SCHEMA_V2,
    CANDIDATE_STATUS_V2,
    PHASE_SCHEMA_V2,
    STRICT_PHASE_ORDER,
    MutationV2ContractError,
    build_execution_row,
    classify_screen_phase,
    classify_strict_execution,
    decode_phase_stream,
    failure_fingerprint,
    iter_unique_gold,
    materialize_mutation_v2,
    preflight_passes,
    sha256_bytes,
    validate_candidate_v2,
    validate_execution_row,
)


SOURCE = b"""\
def f(a, b, flag=True):  # keep this comment and spacing
    if a >= 3 and not flag:
        return a + b
    b += 1
    return -b
"""


def _job(kind: str = "compare_operator", *, schema_v2: bool = False) -> dict[str, Any]:
    sites, error = mutation_sites(SOURCE)
    assert error is None
    site = next(item for item in sites if item["kind"] == kind)
    job: dict[str, Any] = {
        "schema": CANDIDATE_SCHEMA,
        "status": CANDIDATE_STATUS,
        "job_id": hashlib.sha256(kind.encode()).hexdigest(),
        "repo": "repo",
        "archive": "repo.commit.tar",
        "archive_sha256": "2" * 64,
        "module": "pkg.mod",
        "source_member": "pkg/mod.py",
        "source_sha256": hashlib.sha256(SOURCE).hexdigest(),
        "selected_test_members": ["tests/test_mod.py"],
        "mutation": site,
    }
    if schema_v2:
        job["schema"] = CANDIDATE_SCHEMA_V2
        job["status"] = CANDIDATE_STATUS_V2
        job["coverage_evidence"] = {
            "source_member": job["source_member"],
            "source_sha256": job["source_sha256"],
            "covered_lines": [site["line"]],
            "test_members": ["tests/test_mod.py"],
            "coverage_receipt_sha256": "3" * 64,
        }
    return job


@pytest.mark.parametrize(
    "kind",
    [
        "compare_operator",
        "binary_operator",
        "boolean_operator",
        "augmented_operator",
        "remove_unary_not",
        "unary_sign",
        "flip_boolean",
        "numeric_boundary",
        "negate_condition",
        "replace_return_value",
    ],
)
def test_v2_materializer_preserves_unrelated_source_and_matches_ast(kind: str) -> None:
    result = materialize_mutation_v2(SOURCE, _job(kind))
    assert result.original == SOURCE
    assert b"# keep this comment and spacing" in result.mutant
    assert result.mutant != SOURCE
    assert result.unified_diff
    assert result.edits


def test_v2_binary_materializer_preserves_audited_grouping_when_precedence_changes() -> None:
    source = b"json_schema_extra: JsonDict | JsonSchemaExtraCallable | None\n"
    sites, error = mutation_sites(source)
    assert error is None
    mutation = next(
        item
        for item in sites
        if item["kind"] == "binary_operator"
        and item["original"] == "BitOr"
        and item["replacement"] == "BitAnd"
        and item["end_column"] == 60
    )
    job = _job("binary_operator")
    job["source_member"] = "pydantic/config.py"
    job["source_sha256"] = hashlib.sha256(source).hexdigest()
    job["mutation"] = mutation

    result = materialize_mutation_v2(source, job)

    assert result.edits[0].reason == "binary_operator_precedence_safe"
    assert result.mutant == (
        b"json_schema_extra: ((JsonDict | JsonSchemaExtraCallable) & (None))\n"
    )


def test_v2_boolean_materializer_preserves_nested_boolop_boundaries() -> None:
    source = b"flag = a or b and c\n"
    sites, error = mutation_sites(source)
    assert error is None
    mutation = next(
        item
        for item in sites
        if item["kind"] == "boolean_operator"
        and item["original"] == "Or"
        and item["replacement"] == "And"
    )
    job = _job("boolean_operator")
    job["source_sha256"] = hashlib.sha256(source).hexdigest()
    job["mutation"] = mutation

    result = materialize_mutation_v2(source, job)

    assert result.edits[0].reason == "boolean_operator_precedence_safe"
    assert result.mutant == b"flag = ((a) and (b and c))\n"


def test_v2_operator_materializer_handles_gap_with_unmatched_parenthesis() -> None:
    source = b"def f(x):\n    return x < (\n        3\n    )\n"
    sites, error = mutation_sites(source)
    assert error is None
    mutation = next(
        item
        for item in sites
        if item["kind"] == "compare_operator"
        and item["original"] == "Lt"
        and item["replacement"] == "LtE"
    )
    job = _job("compare_operator")
    job["source_sha256"] = hashlib.sha256(source).hexdigest()
    job["mutation"] = mutation

    result = materialize_mutation_v2(source, job)

    assert b"return x <= (" in result.mutant


def test_v2_return_replacement_keeps_newline_footprint_and_type_ignore_lines() -> None:
    source = b"def f():\n    return (\n        1,\n        2,\n    )\nvalue = unknown  # type: ignore\n"
    sites, error = mutation_sites(source)
    assert error is None
    mutation = next(item for item in sites if item["kind"] == "replace_return_value")
    job = _job("replace_return_value")
    job["source_sha256"] = hashlib.sha256(source).hexdigest()
    job["mutation"] = mutation

    result = materialize_mutation_v2(source, job)

    assert result.mutant.count(b"\n") == source.count(b"\n")
    assert b"return None" in result.mutant


def test_v2_return_replacement_preserves_type_ignore_inside_removed_expression() -> None:
    source = (
        b"def f():\n"
        b"    return helper(  # type: ignore[arg-type]\n"
        b"        1,\n"
        b"        2,\n"
        b"    )\n"
    )
    sites, error = mutation_sites(source)
    assert error is None
    mutation = next(item for item in sites if item["kind"] == "replace_return_value")
    job = _job("replace_return_value")
    job["source_sha256"] = hashlib.sha256(source).hexdigest()
    job["mutation"] = mutation

    result = materialize_mutation_v2(source, job)

    assert b"return None  # type: ignore[arg-type]" in result.mutant
    assert result.mutant.count(b"\n") == source.count(b"\n")


def test_v2_return_replacement_leaves_trailing_type_ignore_outside_target() -> None:
    source = b"def f():\n    return helper()  # type: ignore[no-any-return]\n"
    sites, error = mutation_sites(source)
    assert error is None
    mutation = next(item for item in sites if item["kind"] == "replace_return_value")
    job = _job("replace_return_value")
    job["source_sha256"] = hashlib.sha256(source).hexdigest()
    job["mutation"] = mutation

    result = materialize_mutation_v2(source, job)

    assert b"return None  # type: ignore[no-any-return]" in result.mutant


def test_v2_candidate_requires_bound_coverage_surface() -> None:
    job = _job(schema_v2=True)
    assert validate_candidate_v2(job) is job
    job["coverage_evidence"]["source_sha256"] = "4" * 64
    with pytest.raises(MutationV2ContractError, match="coverage source hash drift"):
        validate_candidate_v2(job)


def test_v2_final_receipt_is_byte_stable_on_idempotent_resume(tmp_path: Path) -> None:
    contract = tmp_path / "run_contract.json"
    contract.write_text('{"schema":"test"}\n', encoding="utf-8", newline="")
    rows = [{"group_id": "g", "status": "BASELINE_HERMETIC_3_OF_3"}]
    extraction = {"files": 1, "directories": 0, "bytes": 3}

    first = write_final_receipt(
        mode="preflight",
        output_dir=tmp_path,
        contract_path=contract,
        rows=rows,
        expected=1,
        extraction=extraction,
    )
    first_bytes = (tmp_path / "receipt.json").read_bytes()
    second = write_final_receipt(
        mode="preflight",
        output_dir=tmp_path,
        contract_path=contract,
        rows=rows,
        expected=1,
        extraction=extraction,
    )

    assert second == first
    assert (tmp_path / "receipt.json").read_bytes() == first_bytes


def test_content_addressed_blob_writer_is_safe_under_same_hash_race(tmp_path: Path) -> None:
    destination = tmp_path / "same.bin"
    payload = b"same content from every worker"

    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(lambda _: atomic_write_bytes(destination, payload), range(40)))

    assert destination.read_bytes() == payload
    assert not list(tmp_path.glob("*.tmp"))


def _stream(text: str) -> dict[str, Any]:
    raw = text.encode()
    return {
        "sha256": sha256_bytes(raw),
        "bytes": len(raw),
        "retained_sha256": sha256_bytes(raw),
        "retained_bytes": len(raw),
        "overflow": False,
        "base64": base64.b64encode(raw).decode(),
    }


def _phase(
    name: str,
    index: int,
    *,
    exit_code: int,
    diagnostic: str = "",
    container: str | None = None,
    timed_out: bool = False,
    overflow: bool = False,
) -> dict[str, Any]:
    phase = {
        "schema": PHASE_SCHEMA_V2,
        "phase": name,
        "sequence_index": index,
        "job_id": _job(schema_v2=True)["job_id"],
        "fresh_container": True,
        "container_id": container or f"container-{index}",
        "exit_code": exit_code,
        "timed_out": timed_out,
        "output_overflow": overflow,
        "stdout": _stream(diagnostic),
        "stderr": _stream(""),
    }
    return phase


def _gold_phases(*, assertion: str = "expected 1") -> list[dict[str, Any]]:
    diagnostic = (
        "pkg/mod.py:2: in f\n"
        f"E   AssertionError: {assertion}\n"
        "FAILED tests/test_mod.py::test_f - AssertionError\n"
        "1 failed in 0.12s\n"
    )
    return [
        _phase("original_before", 1, exit_code=0, diagnostic="1 passed in 0.04s"),
        _phase("mutant_first", 2, exit_code=1, diagnostic=diagnostic),
        _phase("mutant_repeat", 3, exit_code=1, diagnostic=diagnostic.replace("0.12s", "1.72s")),
        _phase("original_after", 4, exit_code=0, diagnostic="1 passed in 0.08s"),
    ]


def test_failure_fingerprint_ignores_runtime_noise_but_not_assertion_drift() -> None:
    phases = _gold_phases()
    first = failure_fingerprint(phases[1])
    repeat = failure_fingerprint(phases[2])
    assert first.normalized_sha256 == repeat.normalized_sha256
    drift = _phase(
        "mutant_repeat",
        3,
        exit_code=1,
        diagnostic=(
            "pkg/mod.py:2: in f\n"
            "E   AssertionError: expected 999\n"
            "FAILED tests/test_mod.py::test_f - AssertionError\n"
        ),
    )
    assert first.normalized_sha256 != failure_fingerprint(drift).normalized_sha256


def test_gold_requires_exact_temporal_order_fresh_containers_and_coverage() -> None:
    job = _job(schema_v2=True)
    result = classify_strict_execution(job, _gold_phases())
    assert result["decision"] == "ADMIT_GOLD_MUTATION_V2"
    assert result["execution_admitted"] is True
    assert result["training_admitted"] is False

    reordered = _gold_phases()
    reordered[1], reordered[2] = reordered[2], reordered[1]
    assert classify_strict_execution(job, reordered)["decision"] == "REJECT_PHASE_CONTRACT"

    shared = _gold_phases()
    shared[3]["container_id"] = shared[2]["container_id"]
    assert classify_strict_execution(job, shared)["decision"] == "REJECT_SHARED_CONTAINER"

    no_coverage = _job()
    assert (
        classify_strict_execution(no_coverage, _gold_phases())["decision"]
        == "REJECT_MISSING_DYNAMIC_COVERAGE_CAUSALITY"
    )


def test_infrastructure_usage_timeout_empty_and_fingerprint_drift_never_admit() -> None:
    job = _job(schema_v2=True)
    cases: list[tuple[list[dict[str, Any]], str]] = []

    infra = _gold_phases()
    message = "E ModuleNotFoundError: No module named 'boto3'\nERROR tests/test_mod.py::test_f"
    infra[1] = _phase("mutant_first", 2, exit_code=1, diagnostic=message)
    infra[2] = _phase("mutant_repeat", 3, exit_code=1, diagnostic=message)
    cases.append((infra, "REJECT_INFRASTRUCTURE_FAILURE"))

    usage = _gold_phases()
    usage[1] = _phase("mutant_first", 2, exit_code=4, diagnostic="ERROR: usage: pytest")
    usage[2] = _phase("mutant_repeat", 3, exit_code=4, diagnostic="ERROR: usage: pytest")
    cases.append((usage, "REJECT_INFRASTRUCTURE_FAILURE"))

    timeout = _gold_phases()
    timeout[1]["timed_out"] = True
    cases.append((timeout, "REJECT_TIMEOUT"))

    empty = _gold_phases()
    empty[1] = _phase("mutant_first", 2, exit_code=1)
    empty[2] = _phase("mutant_repeat", 3, exit_code=1)
    cases.append((empty, "REJECT_EMPTY_FAILURE_DIAGNOSTIC"))

    drift = _gold_phases()
    drift[2] = _phase(
        "mutant_repeat",
        3,
        exit_code=1,
        diagnostic="E AssertionError: different\nFAILED tests/test_mod.py::test_f",
    )
    cases.append((drift, "REJECT_MUTANT_FAILURE_FINGERPRINT_DRIFT"))

    for phases, decision in cases:
        result = classify_strict_execution(job, phases)
        assert result["decision"] == decision
        assert result["execution_admitted"] is False


def test_collection_failure_needs_source_causality() -> None:
    job = _job(schema_v2=True)
    causal = (
        "ERROR collecting tests/test_mod.py\n"
        "pkg/mod.py:2: SyntaxError: invalid syntax\n"
    )
    phases = [
        _phase("original_before", 1, exit_code=0),
        _phase("mutant_first", 2, exit_code=2, diagnostic=causal),
        _phase("mutant_repeat", 3, exit_code=2, diagnostic=causal),
        _phase("original_after", 4, exit_code=0),
    ]
    result = classify_strict_execution(job, phases)
    assert result["decision"] == "ADMIT_GOLD_MUTATION_V2"
    assert result["evidence_tier"] == "GOLD_COLLECTION_CAUSAL"

    noncausal = "ERROR collecting tests/test_mod.py\nSyntaxError: invalid syntax\n"
    phases[1] = _phase("mutant_first", 2, exit_code=2, diagnostic=noncausal)
    phases[2] = _phase("mutant_repeat", 3, exit_code=2, diagnostic=noncausal)
    assert (
        classify_strict_execution(job, phases)["decision"]
        == "REJECT_COLLECTION_FAILURE_NOT_SOURCE_CAUSAL"
    )


def test_preflight_requires_three_distinct_clean_passes() -> None:
    job_id = _job(schema_v2=True)["job_id"]
    phases = [
        _phase("preflight_1", 1, exit_code=0),
        _phase("preflight_2", 2, exit_code=0),
        _phase("preflight_3", 3, exit_code=0),
    ]
    assert preflight_passes(phases, job_id=job_id)
    phases[2]["container_id"] = phases[1]["container_id"]
    assert not preflight_passes(phases, job_id=job_id)


def test_screen_selects_only_causal_non_infrastructure_kills() -> None:
    job = _job(schema_v2=True)
    killed = _phase(
        "mutant_first",
        1,
        exit_code=1,
        diagnostic=(
            "pkg/mod.py:2: in f\n"
            "E   AssertionError: expected 1\n"
            "FAILED tests/test_mod.py::test_f - AssertionError\n"
        ),
    )
    result = classify_screen_phase(job, killed)
    assert result["status"] == "SCREEN_KILLED_CANDIDATE"
    assert result["screen_selected"] is True

    survived = _phase("mutant_first", 1, exit_code=0)
    assert classify_screen_phase(job, survived)["status"] == "SCREEN_MUTANT_SURVIVED"

    infra = _phase(
        "mutant_first",
        1,
        exit_code=1,
        diagnostic="E ModuleNotFoundError: No module named 'optional_dep'\nERROR tests/test_mod.py",
    )
    assert classify_screen_phase(job, infra)["status"] == "SCREEN_QUARANTINE_INFRASTRUCTURE"

    timeout = _phase("mutant_first", 1, exit_code=124, timed_out=True)
    assert classify_screen_phase(job, timeout)["status"] == "SCREEN_QUARANTINE_TIMEOUT"


def test_strict_docker_command_has_fresh_hard_sandbox(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    job = tmp_path / "job"
    repo.mkdir()
    job.mkdir()
    command = docker_phase_command(
        image_id="sha256:" + "a" * 64,
        name="pqode-mutv2-test",
        repository=repo,
        job_dir=job,
        cpus=1.0,
        memory_mb=2048,
        pids_limit=256,
        work_mb=2048,
    )
    pairs = list(zip(command, command[1:]))
    assert ("--network", "none") in pairs
    assert "--read-only" in command
    assert ("--cap-drop", "ALL") in pairs
    assert ("--security-opt", "no-new-privileges:true") in pairs
    assert ("--user", "65534:65534") in pairs
    assert "--privileged" not in command
    assert "--gpus" not in command
    assert all("docker.sock" not in value for value in command)
    assert any(value.startswith("/work:rw,exec,nosuid,nodev") for value in command)
    assert command[-1] == "/job/phase.json"


def test_stream_integrity_supports_rejected_overflow_prefix() -> None:
    raw = b"prefix"
    stream = {
        "sha256": "f" * 64,
        "bytes": 999,
        "retained_sha256": sha256_bytes(raw),
        "retained_bytes": len(raw),
        "overflow": True,
        "base64": base64.b64encode(raw).decode(),
    }
    assert decode_phase_stream(stream) == raw


def test_execution_receipt_is_immutable_and_exact_dedup_is_job_based() -> None:
    job = _job(schema_v2=True)
    materialization = materialize_mutation_v2(SOURCE, job)
    phases = _gold_phases()
    classification = classify_strict_execution(job, phases)
    image = {"id": "sha256:" + "a" * 64}
    row = build_execution_row(
        job,
        materialization,
        phases,
        classification,
        image=image,
        run_contract_sha256="b" * 64,
    )
    validate_execution_row(row)
    assert len(list(iter_unique_gold([row, json.loads(json.dumps(row))]))) == 1
    row["decision"] = "tampered"
    with pytest.raises(MutationV2ContractError, match="receipt hash mismatch"):
        validate_execution_row(row)


def test_normative_phase_order_constant_is_exact() -> None:
    assert STRICT_PHASE_ORDER == (
        "original_before",
        "mutant_first",
        "mutant_repeat",
        "original_after",
    )
