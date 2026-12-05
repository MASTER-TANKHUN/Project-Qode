"""Admission builder for execution-grounded PQR training records."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifact import (
    Artifact,
    assert_unique_artifact_ids,
    canonical_json,
    parse_artifact_file,
    sha256_bytes,
    validate_artifact,
)
from .executor import EXECUTOR_VERSION, ExecutorConfig, PythonExecutor, runtime_identity
from .oracles import ORACLE_VERSION, generate_cases, supported_problem_ids


BUILDER_VERSION = "pqr-training-builder/1"
RECORD_SCHEMA = "pqode.egcp.training_record/1.0"
RECEIPT_SCHEMA = "pqode.egcp.admission_receipt/2.0"


@dataclass(frozen=True)
class BuildPaths:
    source: Path
    cases: Path
    output: Path
    receipt: Path


@dataclass(frozen=True)
class BuildResult:
    records: tuple[dict[str, Any], ...]
    receipt: dict[str, Any]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_case_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "pqr.case_manifest/2.0":
        raise ValueError("unsupported PQR case manifest schema")
    if manifest.get("oracle_version") != ORACLE_VERSION:
        raise ValueError("case manifest oracle_version does not match implementation")
    if not isinstance(manifest.get("problems"), dict):
        raise ValueError("case manifest problems must be an object")
    return manifest


def _entity_from_contract(artifact: Artifact) -> str | None:
    match = re.search(r"(?m)^\s*IN:\s*FUNCTION:\s*([A-Za-z_]\w*)\s*\(", artifact.body)
    return match.group(1) if match else None


def _source_prediction(artifact: Artifact) -> tuple[str | None, float | None]:
    check = artifact.declared_selfcheck
    verdict = check.get("predicted_verdict")
    confidence = check.get("predicted_confidence")
    return verdict, confidence if isinstance(confidence, (int, float)) else None


def _judge_segment(attempt: int, admission: dict[str, Any], case_manifest_sha: str) -> str:
    return (
        f"[J#{attempt}]\n"
        f"status={admission['verdict']} tests_passed={admission['cases_passed']} "
        f"tests_total={admission['cases_total']} admission_manifest_sha256={case_manifest_sha}"
    )


def _stable_split_evidence(split: dict[str, Any]) -> dict[str, Any]:
    """Remove machine/timing noise before evidence enters the training record.

    Full resource observations remain in the admission receipt.  Keeping them
    out of JSONL makes the record and its ID reproducible across equivalent
    runs on different machines.
    """

    stable = {
        key: value for key, value in split.items()
        if key not in {"runtime_ms_p50", "peak_memory_bytes_max"}
    }
    stable["cases"] = [
        {
            key: value for key, value in case.items()
            if key not in {"runtime_ms", "peak_memory_bytes"}
        }
        for case in split.get("cases", [])
    ]
    return stable


def _training_segments(
    artifact: Artifact, *, final_attempt: int, judge_text: str,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    source_policy = artifact.meta.get("loss_policy") or {}
    declared_trainable = set(source_policy.get("trainable") or [])
    segments: list[dict[str, Any]] = []
    trainable: list[str] = []
    masked: list[str] = []

    for block in artifact.blocks:
        tag = block.tag_id
        environment = block.tag in {"J", "H"}
        if artifact.meta.get("mode") == "TRACE":
            use_loss = not environment
        else:
            use_loss = tag in declared_trainable and not environment
            if block.index == final_attempt and block.tag in {"X", "D", "V", "S"}:
                use_loss = True
            if block.tag == "X" and block.index != final_attempt:
                use_loss = False
        segments.append({
            "tag": tag,
            "speaker": "environment" if environment else "model",
            "trainable": use_loss,
            "text": block.text,
        })
        (trainable if use_loss else masked).append(tag)

    judge_tag = f"J#{final_attempt}"
    segments.append({
        "tag": judge_tag,
        "speaker": "environment",
        "trainable": False,
        "text": judge_text,
    })
    masked.append(judge_tag)
    return segments, trainable, masked


def _text_with_offsets(segments: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    cursor = 0
    for index, segment in enumerate(segments):
        if index:
            parts.append("\n\n")
            cursor += 2
        segment["char_start"] = cursor
        parts.append(segment["text"])
        cursor += len(segment["text"])
        segment["char_end"] = cursor
    return "".join(parts)


def _build_record(
    artifact: Artifact,
    validation: dict[str, Any],
    feedback: dict[str, Any],
    admission: dict[str, Any],
    *,
    case_manifest_sha: str,
    source_file_sha: str,
    sandbox_strength: str,
) -> dict[str, Any]:
    final_attempt = max(artifact.code_by_attempt())
    judge_text = _judge_segment(final_attempt, admission, case_manifest_sha)
    segments, trainable, masked = _training_segments(
        artifact, final_attempt=final_attempt, judge_text=judge_text,
    )
    text = _text_with_offsets(segments)
    prediction, confidence = _source_prediction(artifact)
    agreement = prediction == "PASS" and admission["verdict"] == "ACCEPTED"
    derived_meta = copy.deepcopy(artifact.meta)
    derived_meta["execution_grounded"] = True
    derived_meta["loss_policy"] = {
        "trainable": trainable,
        "masked": masked,
        "reason": (
            "only model-authored, execution-verified target segments receive loss; "
            "environment observations and failed-attempt code are masked"
        ),
    }
    derived_meta["requires_harness_verification"] = False
    execution_evidence = {
        "executor_version": EXECUTOR_VERSION,
        "oracle_version": ORACLE_VERSION,
        "sandbox_strength": sandbox_strength,
        "case_manifest_sha256": case_manifest_sha,
        "feedback": feedback,
        "admission": admission,
    }
    record_id = sha256_bytes(canonical_json({
        "artifact": artifact.source_sha256,
        "execution": execution_evidence,
        "text": text,
    }))
    computed = copy.deepcopy(validation["computed_selfcheck"])
    computed.update({
        "execution_verified": True,
        "feedback_accepted": feedback["verdict"] == "ACCEPTED",
        "admission_accepted": admission["verdict"] == "ACCEPTED",
        "computed_by": "pqr-validator/2",
    })
    return {
        "schema_version": RECORD_SCHEMA,
        "record_id": record_id,
        "artifact_id": artifact.artifact_id,
        "problem_id": artifact.meta["problem_id"],
        "problem_family_id": artifact.meta.get("problem_family_id"),
        "source": {
            "file_sha256": source_file_sha,
            "artifact_sha256": artifact.source_sha256,
            "source_ordinal": artifact.source_ordinal,
            "contract_sha256": artifact.contract_sha256,
        },
        "artifact_meta": derived_meta,
        "selfcheck_declared": artifact.declared_selfcheck,
        "selfcheck_computed": computed,
        "calibration": {
            "declared_verdict": prediction,
            "declared_confidence": confidence,
            "harness_verdict": admission["verdict"],
            "agreement": agreement,
        },
        "execution": execution_evidence,
        "segments": segments,
        "loss_mask_semantics": (
            "token loss is enabled only when its complete tokenizer offset lies "
            "inside a trainable segment; separators and boundary-crossing tokens are masked"
        ),
        "text": text,
    }


def _write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for record in records
    )
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent,
        prefix=path.name + ".", suffix=".tmp", delete=False,
    ) as handle:
        temp = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent,
        prefix=path.name + ".", suffix=".tmp", delete=False,
    ) as handle:
        temp = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def build_training_records(paths: BuildPaths, executor_config: ExecutorConfig) -> BuildResult:
    artifacts = parse_artifact_file(paths.source)
    assert_unique_artifact_ids(artifacts)
    case_manifest = _load_case_manifest(paths.cases)
    case_manifest_sha = _sha256_file(paths.cases)
    source_file_sha = _sha256_file(paths.source)
    defaults = case_manifest.get("defaults") or {}
    executor = PythonExecutor(executor_config)
    records: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for artifact in artifacts:
        report = validate_artifact(artifact)
        validation = report.to_dict()
        row: dict[str, Any] = {
            "artifact_id": artifact.artifact_id,
            "problem_id": artifact.meta.get("problem_id"),
            "source_artifact_sha256": artifact.source_sha256,
            "contract_sha256": artifact.contract_sha256,
            "source_validation": validation,
            "decision": None,
            "reasons": [],
        }
        if not report.valid:
            row["decision"] = "REJECT_SOURCE_VALIDATION"
            row["reasons"] = [issue.code for issue in report.errors]
            rows.append(row)
            continue
        if artifact.meta.get("mode") not in {"TRACE", "REPAIR", "TEACHER"}:
            row["decision"] = "REJECT_MODE_NOT_EXECUTABLE"
            row["reasons"] = ["MODE_NOT_EXECUTABLE"]
            rows.append(row)
            continue

        problem_id = str(artifact.meta.get("problem_id"))
        problem = case_manifest["problems"].get(problem_id)
        if not problem or problem.get("status") != "ACTIVE":
            row["decision"] = "REJECT_NO_INDEPENDENT_ORACLE"
            row["reasons"] = [problem.get("reason", "problem absent from case manifest") if problem else "problem absent from case manifest"]
            rows.append(row)
            continue
        if problem_id not in supported_problem_ids():
            row["decision"] = "REJECT_ORACLE_IMPLEMENTATION_MISSING"
            row["reasons"] = ["manifest is ACTIVE but implementation is absent"]
            rows.append(row)
            continue
        if problem.get("contract_sha256") != artifact.contract_sha256:
            row["decision"] = "REJECT_CONTRACT_DRIFT"
            row["reasons"] = ["artifact U/C changed without re-pinning the independent oracle"]
            rows.append(row)
            continue

        code_by_attempt = artifact.code_by_attempt()
        if not code_by_attempt:
            row["decision"] = "REJECT_NO_CODE"
            row["reasons"] = ["no executable code block"]
            rows.append(row)
            continue
        final_attempt = max(code_by_attempt)
        code = code_by_attempt[final_attempt]
        feedback_cases = generate_cases(
            problem_id, "feedback",
            count=int(problem.get("feedback_count", defaults.get("feedback_count", 8))),
            seed=int(problem["feedback_seed"]),
        )
        admission_cases = generate_cases(
            problem_id, "admission",
            count=int(problem.get("admission_count", defaults.get("admission_count", 24))),
            seed=int(problem["admission_seed"]),
            exclude_input_sha256={case.input_sha256 for case in feedback_cases},
        )
        overlap = {case.input_sha256 for case in feedback_cases} & {
            case.input_sha256 for case in admission_cases
        }
        if overlap:
            row["decision"] = "REJECT_SPLIT_COLLISION"
            row["reasons"] = [f"{len(overlap)} feedback/admission inputs overlap"]
            rows.append(row)
            continue
        entity = problem.get("entity") or _entity_from_contract(artifact)
        feedback_result = executor.run_split(code, feedback_cases, entity=entity)
        feedback_public = feedback_result.to_dict(expose_actual=True)
        row["feedback"] = feedback_public
        if not feedback_result.passed:
            row["decision"] = "REJECT_FEEDBACK_EXECUTION"
            row["reasons"] = [feedback_result.verdict]
            rows.append(row)
            continue
        admission_result = executor.run_split(code, admission_cases, entity=entity)
        # Shadow inputs and actual outputs remain hidden; only identities and hashes leave the gate.
        admission_public = admission_result.to_dict(expose_actual=False)
        row["admission"] = admission_public
        if not admission_result.passed:
            row["decision"] = "REJECT_ADMISSION_EXECUTION"
            row["reasons"] = [admission_result.verdict]
            rows.append(row)
            continue

        record = _build_record(
            artifact,
            validation,
            _stable_split_evidence(feedback_public),
            _stable_split_evidence(admission_public),
            case_manifest_sha=case_manifest_sha,
            source_file_sha=source_file_sha,
            sandbox_strength=executor.sandbox_strength,
        )
        records.append(record)
        row["decision"] = "TRAIN_ADMITTED"
        row["record_id"] = record["record_id"]
        rows.append(row)

    _write_jsonl_atomic(paths.output, records)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA,
        "builder_version": BUILDER_VERSION,
        "executor_version": EXECUTOR_VERSION,
        "oracle_version": ORACLE_VERSION,
        "source": {
            "path": str(paths.source.resolve()),
            "sha256": source_file_sha,
            "artifacts": len(artifacts),
        },
        "case_manifest": {
            "path": str(paths.cases.resolve()),
            "sha256": case_manifest_sha,
        },
        "runtime": runtime_identity(),
        "sandbox": {
            "backend": executor.backend,
            "strength": executor.sandbox_strength,
            "soft_sandbox_explicitly_allowed": executor_config.allow_soft_sandbox,
            "timeout_s": executor_config.timeout_s,
            "memory_limit_mb": executor_config.memory_limit_mb,
            "output_limit_bytes": executor_config.output_limit_bytes,
        },
        "counts": {
            "artifacts": len(artifacts),
            "admitted": len(records),
            "rejected": len(artifacts) - len(records),
            "feedback_cases_passed": sum(
                row.get("feedback", {}).get("cases_passed", 0) for row in rows
            ),
            "admission_cases_passed": sum(
                row.get("admission", {}).get("cases_passed", 0) for row in rows
            ),
        },
        "output": {
            "path": str(paths.output.resolve()),
            "records": len(records),
            "sha256": _sha256_file(paths.output),
        },
        "rows": rows,
    }
    receipt["receipt_content_sha256"] = sha256_bytes(canonical_json(receipt))
    _write_json_atomic(paths.receipt, receipt)
    return BuildResult(tuple(records), receipt)
