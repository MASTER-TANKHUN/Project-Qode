"""Safety, evidence, and determinism checks for the PQR training builder."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import jsonschema

from data_pipeline.pqr.artifact import (
    parse_artifact_file,
    static_code_policy,
    validate_artifact,
)
from data_pipeline.pqr.builder import BuildPaths, build_training_records
from data_pipeline.pqr.executor import ExecutorConfig, PythonExecutor
from data_pipeline.pqr.oracles import generate_cases
from data_pipeline.pqr.tokenization import IGNORE_INDEX, tokenize_record


ROOT = Path(__file__).resolve().parents[1]
PQR = ROOT / "md for extra m2" / "PQR-Code"
SOURCE = PQR / "PQR-Train.yaml"
CASES = PQR / "pqr_cases_v2.json"


def test_parser_finds_all_artifacts_and_attempt_code() -> None:
    artifacts = parse_artifact_file(SOURCE)
    # The source corpus may contain appended TRACE batches; retain the two
    # historical CRITIQUE records while checking the invariant that every
    # executable source trace starts at attempt 1.
    assert len(artifacts) >= 23
    traces = [artifact for artifact in artifacts if artifact.meta["mode"] == "TRACE"]
    assert len(traces) >= 21
    assert all(artifact.code_by_attempt().keys() == {1} for artifact in traces)


def test_computed_validator_rejects_broken_critiques_not_all_traces() -> None:
    artifacts = parse_artifact_file(SOURCE)
    reports = [validate_artifact(artifact) for artifact in artifacts]
    critique_reports = [
        report for artifact, report in zip(artifacts, reports)
        if artifact.meta["mode"] == "CRITIQUE"
    ]
    assert all(not report.valid for report in critique_reports)
    assert all(
        "DECLARED_SELFCHECK_CONTRADICTION" in report.computed_selfcheck["violations"]
        for report in critique_reports
    )
    assert all(
        report.valid for artifact, report in zip(artifacts, reports)
        if artifact.meta["mode"] != "CRITIQUE"
    )


def test_source_masks_every_unverified_code_attempt() -> None:
    traces = [
        artifact for artifact in parse_artifact_file(SOURCE)
        if artifact.meta["mode"] == "TRACE"
    ]
    assert all("X#1" in artifact.meta["loss_policy"]["masked"] for artifact in traces)
    assert all(
        "UNVERIFIED_CODE_TRAINABLE_SOURCE" not in validate_artifact(artifact).computed_selfcheck["warnings"]
        for artifact in traces
    )


@pytest.mark.parametrize(
    "code, expected",
    [
        ("import socket\n", "IMPORT_POLICY"),
        ("open('answer.txt')\n", "DANGEROUS_CALL"),
        ("try:\n  1/0\nexcept:\n  pass\n", "BARE_EXCEPT"),
        ("import sys\nprint(sys.argv)\n", "GRADER_INSPECTION"),
    ],
)
def test_static_policy_rejects_environment_access(code: str, expected: str) -> None:
    assert expected in {issue.code for issue in static_code_policy(code)}


def test_oracle_generation_is_deterministic_unique_and_split_disjoint() -> None:
    feedback_a = generate_cases("P-9F311F7A", "feedback", count=8, seed=101)
    feedback_b = generate_cases("P-9F311F7A", "feedback", count=8, seed=101)
    assert [case.input_sha256 for case in feedback_a] == [case.input_sha256 for case in feedback_b]
    excluded = {case.input_sha256 for case in feedback_a}
    admission = generate_cases(
        "P-9F311F7A", "admission", count=16, seed=202,
        exclude_input_sha256=excluded,
    )
    assert len({case.input_sha256 for case in feedback_a}) == 8
    assert not excluded.intersection(case.input_sha256 for case in admission)


def test_executor_fails_closed_without_explicit_soft_sandbox() -> None:
    with pytest.raises(RuntimeError, match="hard sandbox unavailable"):
        PythonExecutor(ExecutorConfig(backend="local", allow_soft_sandbox=False))


def test_executor_enforces_timeout() -> None:
    case = generate_cases("P-3918DA65", "feedback", count=1, seed=99)[0]
    executor = PythonExecutor(ExecutorConfig(
        backend="local", allow_soft_sandbox=True, timeout_s=0.05,
        memory_limit_mb=128, output_limit_bytes=4096,
    ))
    result = executor.run_case("while True:\n    pass\n", case)
    assert result.verdict == "TIME_LIMIT_EXCEEDED"
    assert not result.passed


def _small_manifest(tmp_path: Path) -> Path:
    manifest = json.loads(CASES.read_text(encoding="utf-8"))
    manifest["defaults"] = {"feedback_count": 2, "admission_count": 3}
    gcd = manifest["problems"]["P-0D384C20"]
    gcd.pop("feedback_count", None)
    gcd.pop("admission_count", None)
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_end_to_end_builder_admits_only_execution_grounded_records(tmp_path: Path) -> None:
    output = tmp_path / "ready.jsonl"
    receipt_path = tmp_path / "receipt.json"
    result = build_training_records(
        BuildPaths(SOURCE, _small_manifest(tmp_path), output, receipt_path),
        ExecutorConfig(backend="local", allow_soft_sandbox=True, timeout_s=3),
    )
    assert result.receipt["counts"]["admitted"] == 20
    assert result.receipt["counts"]["rejected"] == len(parse_artifact_file(SOURCE)) - 20
    decisions = {row["problem_id"]: row["decision"] for row in result.receipt["rows"]}
    assert decisions["P-553BAD4F"] == "REJECT_NO_INDEPENDENT_ORACLE"

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 20
    schema = json.loads((ROOT / "configs" / "pqr_training_record.schema.json").read_text(encoding="utf-8"))
    for record in records:
        jsonschema.validate(record, schema)
        assert record["artifact_meta"]["execution_grounded"] is True
        assert record["selfcheck_computed"]["execution_verified"] is True
        assert record["execution"]["feedback"]["verdict"] == "ACCEPTED"
        assert record["execution"]["admission"]["verdict"] == "ACCEPTED"
        assert all(
            not segment["trainable"]
            for segment in record["segments"]
            if segment["speaker"] == "environment"
        )
        assert all(
            record["text"][segment["char_start"]:segment["char_end"]] == segment["text"]
            for segment in record["segments"]
        )
        assert "actual_summary" not in json.dumps(record["execution"]["admission"])
        assert all(
            "runtime_ms" not in case and "peak_memory_bytes" not in case
            for split in ("feedback", "admission")
            for case in record["execution"][split]["cases"]
        )


def test_contract_hash_drift_is_rejected_before_execution(tmp_path: Path) -> None:
    manifest = json.loads(CASES.read_text(encoding="utf-8"))
    manifest["problems"]["P-AD00AD02"]["contract_sha256"] = "0" * 64
    manifest["defaults"] = {"feedback_count": 1, "admission_count": 1}
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps(manifest), encoding="utf-8")
    result = build_training_records(
        BuildPaths(SOURCE, cases, tmp_path / "out.jsonl", tmp_path / "receipt.json"),
        ExecutorConfig(backend="local", allow_soft_sandbox=True, timeout_s=3),
    )
    row = next(row for row in result.receipt["rows"] if row["problem_id"] == "P-AD00AD02")
    assert row["decision"] == "REJECT_CONTRACT_DRIFT"


class _CharacterTokenizer:
    def __call__(self, text: str, **_kwargs):
        return {
            "input_ids": [ord(char) for char in text],
            "offset_mapping": [(index, index + 1) for index in range(len(text))],
            "attention_mask": [1] * len(text),
        }


def test_tokenizer_adapter_masks_environment_and_separators(tmp_path: Path) -> None:
    result = build_training_records(
        BuildPaths(SOURCE, _small_manifest(tmp_path), tmp_path / "out.jsonl", tmp_path / "receipt.json"),
        ExecutorConfig(backend="local", allow_soft_sandbox=True, timeout_s=3),
    )
    record = result.records[0]
    encoded = tokenize_record(record, _CharacterTokenizer())
    assert len(encoded["input_ids"]) == len(record["text"])
    for segment in record["segments"]:
        labels = encoded["labels"][segment["char_start"]:segment["char_end"]]
        if segment["trainable"]:
            assert all(label != IGNORE_INDEX for label in labels)
        else:
            assert all(label == IGNORE_INDEX for label in labels)
    covered = {
        index
        for segment in record["segments"]
        for index in range(segment["char_start"], segment["char_end"])
    }
    assert all(
        encoded["labels"][index] == IGNORE_INDEX
        for index in range(len(record["text"])) if index not in covered
    )
