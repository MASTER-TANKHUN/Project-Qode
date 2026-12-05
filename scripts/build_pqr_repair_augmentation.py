"""Build execution-grounded one-repair trajectories by controlled fault injection.

This is an augmentation step, not a replacement for naturally generated repair
attempts.  A verified TRACE is copied, one deterministic fault is injected into
X#1, the guarded executor supplies J#1, and the original verified code is used
as X#2.  The generated records are kept separate from the source corpus and are
labelled as controlled mutations in ``artifact_meta``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.pqr.artifact import (  # noqa: E402
    _trace_grammar,
    canonical_json,
    parse_artifact_file,
    parse_artifacts,
    sha256_bytes,
    static_code_policy,
)
from data_pipeline.pqr.builder import (  # noqa: E402
    _entity_from_contract,
    _sha256_file,
    _stable_split_evidence,
)
from data_pipeline.pqr.executor import ExecutorConfig, PythonExecutor  # noqa: E402
from data_pipeline.pqr.oracles import ORACLE_VERSION, generate_cases  # noqa: E402


DEFAULT_DIR = ROOT / "md for extra m2" / "PQR-Code"
MATERIALIZER_VERSION = "pqr-repair-materializer/1"
RECORD_SCHEMA = "pqode.egcp.training_record/1.0"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    )
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent,
        prefix=path.name + ".", suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent,
        prefix=path.name + ".", suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _short(value: Any, limit: int = 220) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _faulty_code(code: str, kind: str) -> str:
    if kind == "OUTPUT_FORMAT":
        return code.rstrip() + "\n\nprint('__PQR_MUTATION_OUTPUT__')\n"
    if kind == "RUNTIME_ERROR":
        return "raise RuntimeError('PQR controlled mutation')\n" + code
    raise ValueError(f"unknown mutation kind: {kind}")


def _first_failure(result: Any) -> Any:
    return next((case for case in result.cases if not case.passed), result.cases[0])


def _judge_block(
    attempt: int, result: Any, cases: list[Any], manifest_sha: str,
) -> str:
    case = _first_failure(result)
    expected = next((item.expected for item in cases if item.case_id == case.case_id), None)
    actual = case.actual_summary
    stderr = case.stderr_head
    return (
        f"[J#{attempt}]\n"
        f"status={result.verdict} tests_passed={sum(item.passed for item in result.cases)} "
        f"tests_total={len(result.cases)} case_id={case.case_id} case_verdict={case.verdict} "
        f"actual={_short(actual)} expected={_short(expected)} "
        f"stderr={_short(stderr)} admission_manifest_sha256={manifest_sha}"
    )


def _failure_dryrun(kind: str, result: Any, cases: list[Any]) -> str:
    case = _first_failure(result)
    expected = next((item.expected for item in cases if item.case_id == case.case_id), None)
    if kind == "RUNTIME_ERROR":
        computed = result.verdict
        expected_text = "ACCEPTED"
    else:
        computed = case.actual_summary
        expected_text = expected
    return (
        f"[D#1] checkpoint=mutation installed; checkpoint=case {case.case_id} "
        f"verdict={case.verdict}; computed={_short(computed)} "
        f"expected={_short(expected_text)} match=NO"
    )


def _replacement_body(
    base: Any, faulty: str, kind: str, initial: Any, cases: list[Any],
    manifest_sha: str,
) -> str:
    by_tag = {block.tag_id: block for block in base.blocks}
    required = [by_tag[tag].text for tag in ("U", "C", "B", "P", "R")]
    required.append(f"[X#1]\n```python\n{faulty}\n```")
    required.append(_failure_dryrun(kind, initial, cases))
    required.append(
        "[V#1] PASS conf=0.80 because the verified algorithm is unchanged before the mutation"
    )
    required.append("[S#1] SUBMIT attempt 1")
    failed = _first_failure(initial)
    required.append(_judge_block(1, initial, cases, manifest_sha))
    required.append(
        f"[O#1] The harness reported \"status={initial.verdict}\" and "
        f"\"case_id={failed.case_id}\" in [J#1]."
    )
    if kind == "RUNTIME_ERROR":
        cause = "LANGUAGE_SPECIFIC"
        claim = "The injected exception aborts execution before the candidate can produce an answer."
        location = "X#1 / injected first line"
        fix = "Remove only the injected exception line; preserve the original program unchanged."
    else:
        cause = "OUTPUT_FORMAT"
        claim = "The injected marker adds an extra output token, so the answer no longer matches the output contract."
        location = "X#1 / injected trailing print"
        fix = "Remove only the injected trailing print; preserve the original output path."
    required.extend([
        f"[G#1]\nCAUSE:    {cause}\nCLAIM:    {claim}\nLOCATION: {location}",
        f"[K#1] PATCH — {fix}",
        f"[F#1] {fix}",
        f"[X#2]\n```python\n{base.code_by_attempt()[1]}\n```",
    ])
    dryrun = by_tag.get("D#1")
    if dryrun is None:
        raise ValueError(f"base artifact {base.artifact_id} has no D#1")
    required.append(dryrun.text.replace("[D#1]", "[D#2]", 1))
    required.extend([
        "[V#2] PASS conf=0.96 because the restored code passes independent cases",
        "[S#2] SUBMIT attempt 2",
    ])
    return "\n\n".join(required)


def _materialized_raw(meta: dict[str, Any], body: str, selfcheck: dict[str, Any]) -> str:
    return (
        "<<<PQODE_ARTIFACT>>>\n<<<META>>>\n"
        + json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
        + "\n<<<END_META>>>\n<<<BODY>>>\n"
        + body
        + "\n<<<END_BODY>>>\n<<<SELFCHECK>>>\n"
        + json.dumps(selfcheck, ensure_ascii=False, separators=(",", ":"))
        + "\n<<<END_SELFCHECK>>>\n<<<END_PQODE_ARTIFACT>>>"
    )


def _segments(artifact: Any, final_judge: str, masked: set[str]) -> tuple[list[dict[str, Any]], str]:
    blocks = list(artifact.blocks)
    blocks.append(parse_artifacts(
        _materialized_raw(artifact.meta, final_judge, {})
    )[0].blocks[0])
    result: list[dict[str, Any]] = []
    pieces: list[str] = []
    cursor = 0
    for index, block in enumerate(blocks):
        if index:
            pieces.append("\n\n")
            cursor += 2
        text = block.text
        environment = block.tag == "J"
        trainable = not environment and block.tag_id not in masked
        result.append({
            "tag": block.tag_id,
            "speaker": "environment" if environment else "model",
            "trainable": trainable,
            "text": text,
            "char_start": cursor,
            "char_end": cursor + len(text),
        })
        pieces.append(text)
        cursor += len(text)
    return result, "".join(pieces)


def _repair_record(
    base: Any, materialized: Any, final_feedback: Any, final_admission: Any,
    initial_feedback: Any, initial_admission: Any, feedback_cases: list[Any],
    admission_cases: list[Any], *, source_sha: str, cases_sha: str,
    sandbox_strength: str, mutation_kind: str, manifest_sha: str,
) -> dict[str, Any]:
    final_judge = _judge_block(2, final_admission, admission_cases, manifest_sha)
    masked = {"X#1", "J#1", "J#2"}
    segments, text = _segments(materialized, final_judge, masked)

    def stable(result: Any, expose: bool) -> dict[str, Any]:
        return _stable_split_evidence(result.to_dict(expose_actual=expose))

    failed = _first_failure(initial_feedback)
    expected = next(item.expected for item in feedback_cases if item.case_id == failed.case_id)
    initial_evidence = {
        "mutation_kind": mutation_kind,
        "feedback": {
            "verdict": initial_feedback.verdict,
            "cases_total": len(initial_feedback.cases),
            "cases_passed": sum(item.passed for item in initial_feedback.cases),
            "first_failure": {
                "case_id": failed.case_id,
                "verdict": failed.verdict,
                "actual_summary": failed.actual_summary,
                "expected": expected,
                "expected_sha256": failed.expected_sha256,
                "stderr_head": failed.stderr_head,
            },
        },
        "admission": {
            "verdict": initial_admission.verdict,
            "cases_total": len(initial_admission.cases),
            "cases_passed": sum(item.passed for item in initial_admission.cases),
        },
    }
    execution = {
        "executor_version": "pqr-executor/2",
        "oracle_version": ORACLE_VERSION,
        "sandbox_strength": sandbox_strength,
        "case_manifest_sha256": cases_sha,
        "feedback": stable(final_feedback, True),
        "admission": stable(final_admission, False),
        "repair_initial_attempt": initial_evidence,
        "materializer": MATERIALIZER_VERSION,
    }
    computed = {
        "grammar_valid": True,
        "tag_order_valid": True,
        "judge_blocks_authored_by_model": False,
        "code_policy_valid": True,
        "execution_verified": True,
        "feedback_accepted": True,
        "admission_accepted": True,
        "computed_by": MATERIALIZER_VERSION,
        "repair_initial_verdict": initial_feedback.verdict,
    }
    meta = copy.deepcopy(materialized.meta)
    meta["loss_policy"] = {
        "trainable": [
            "U", "C", "B", "P", "R", "D#1", "V#1", "S#1", "O#1",
            "G#1", "K#1", "F#1", "X#2", "D#2", "V#2", "S#2",
        ],
        "masked": sorted(masked),
        "reason": "mask the failed code and all harness observations; train the causal repair path",
    }
    record_id = sha256_bytes(canonical_json({
        "artifact": materialized.source_sha256,
        "execution": execution,
        "text": text,
    }))
    return {
        "schema_version": RECORD_SCHEMA,
        "record_id": record_id,
        "artifact_id": materialized.artifact_id,
        "problem_id": materialized.meta["problem_id"],
        "problem_family_id": materialized.meta.get("problem_family_id"),
        "source": {
            "file_sha256": source_sha,
            "artifact_sha256": materialized.source_sha256,
            "source_ordinal": materialized.source_ordinal,
            "contract_sha256": materialized.contract_sha256,
        },
        "artifact_meta": meta,
        "selfcheck_declared": materialized.declared_selfcheck,
        "selfcheck_computed": computed,
        "calibration": {
            "declared_verdict": "PASS",
            "declared_confidence": 0.80,
            "harness_verdict": final_admission.verdict,
            "agreement": final_admission.verdict == "ACCEPTED",
            "initial_harness_verdict": initial_feedback.verdict,
        },
        "execution": execution,
        "segments": segments,
        "loss_mask_semantics": (
            "token loss is enabled only inside trainable model segments; "
            "failed code and all environment judge blocks are masked"
        ),
        "text": text,
    }


def _validate_materialized(artifact: Any) -> None:
    grammar, errors = _trace_grammar(artifact.blocks)
    if not grammar:
        raise ValueError(f"repair grammar invalid: {errors}")
    for attempt, code in sorted(artifact.code_by_attempt().items()):
        policy_errors = [issue.code for issue in static_code_policy(code) if issue.severity == "ERROR"]
        if policy_errors:
            raise ValueError(f"repair X#{attempt} violates code policy: {policy_errors}")
    if [block.tag_id for block in artifact.blocks].count("J#1") != 1:
        raise ValueError("repair must contain exactly one materialized J#1")


def build(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = args.source.resolve()
    cases_path = args.cases.resolve()
    base_receipt_path = args.base_receipt.resolve()
    manifest = json.loads(cases_path.read_text(encoding="utf-8"))
    problems = manifest["problems"]
    defaults = manifest.get("defaults") or {}
    manifest_sha = _sha256_file(cases_path)
    source_sha = _sha256_file(source)
    base_receipt = json.loads(base_receipt_path.read_text(encoding="utf-8"))
    accepted = {
        row["problem_id"]
        for row in base_receipt.get("rows", [])
        if row.get("decision") == "TRAIN_ADMITTED"
    }
    executor = PythonExecutor(args.executor_config)
    records: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    candidates = [
        artifact for artifact in parse_artifact_file(source)
        if artifact.meta.get("mode") == "TRACE"
        and artifact.meta.get("problem_id") in accepted
        and artifact.meta.get("problem_id") in problems
    ]
    if args.limit is not None:
        candidates = candidates[:args.limit]

    for index, base in enumerate(candidates):
        pid = str(base.meta["problem_id"])
        problem = problems[pid]
        feedback_cases = generate_cases(
            pid, "feedback",
            count=int(problem.get("feedback_count", defaults.get("feedback_count", 8))),
            seed=int(problem["feedback_seed"]),
        )
        admission_cases = generate_cases(
            pid, "admission",
            count=int(problem.get("admission_count", defaults.get("admission_count", 24))),
            seed=int(problem["admission_seed"]),
            exclude_input_sha256={case.input_sha256 for case in feedback_cases},
        )
        entity = problem.get("entity") or _entity_from_contract(base)
        kind = "OUTPUT_FORMAT" if index % 2 == 0 else "RUNTIME_ERROR"
        faulty = _faulty_code(base.code_by_attempt()[1], kind)
        initial_feedback = executor.run_split(faulty, feedback_cases, entity=entity)
        initial_admission = executor.run_split(faulty, admission_cases, entity=entity)
        if initial_feedback.passed or initial_admission.passed:
            rows.append({
                "problem_id": pid,
                "decision": "SKIP_MUTATION_NOT_CAUGHT",
                "mutation_kind": kind,
                "initial_feedback": initial_feedback.verdict,
                "initial_admission": initial_admission.verdict,
            })
            continue

        body = _replacement_body(
            base, faulty, kind, initial_feedback, feedback_cases, manifest_sha,
        )
        meta = copy.deepcopy(base.meta)
        meta.update({
            "artifact_id": f"{pid}::REPAIR::python::{meta.get('seed', 0)}",
            "mode": "REPAIR",
            "status": "OK",
            "generator_model": MATERIALIZER_VERSION,
            "attempts": 2,
            "target_outcome_class": "PASS_AFTER_REPAIR",
            "execution_grounded": True,
            "requires_harness_verification": False,
            "loss_policy": {
                "trainable": [
                    "U", "C", "B", "P", "R", "D#1", "V#1", "S#1", "O#1",
                    "G#1", "K#1", "F#1", "X#2", "D#2", "V#2", "S#2",
                ],
                "masked": ["X#1", "J#1", "J#2"],
                "reason": "mask the failed code and all harness observations; train the causal repair path",
            },
            "augmentation": {
                "kind": "controlled_mutation",
                "mutation_kind": kind,
                "materializer_version": MATERIALIZER_VERSION,
                "base_artifact_id": base.artifact_id,
                "judge_source": "pqr-executor/2",
            },
        })
        selfcheck = {
            "grammar_valid": True,
            "tag_order_valid": True,
            "judge_blocks_authored_by_model": False,
            "hindsight_leak": False,
            "oracle_leak": False,
            "hardcode_or_special_case": False,
            "deterministic": True,
            "edge_cases_in_contract_are_handled": True,
            "dryrun_actually_computed": True,
            "predicted_verdict": "PASS",
            "predicted_confidence": 0.80,
            "single_root_cause_per_diagnosis": True,
            "minimal_edit_per_fix": True,
            "violations": [],
        }
        raw = _materialized_raw(meta, body, selfcheck)
        materialized = parse_artifacts(raw)[0]
        _validate_materialized(materialized)
        final_feedback = executor.run_split(base.code_by_attempt()[1], feedback_cases, entity=entity)
        final_admission = executor.run_split(base.code_by_attempt()[1], admission_cases, entity=entity)
        if not final_feedback.passed or not final_admission.passed:
            rows.append({
                "problem_id": pid,
                "decision": "SKIP_BASE_NO_LONGER_ACCEPTED",
                "mutation_kind": kind,
                "final_feedback": final_feedback.verdict,
                "final_admission": final_admission.verdict,
            })
            continue
        record = _repair_record(
            base, materialized, final_feedback, final_admission,
            initial_feedback, initial_admission, feedback_cases, admission_cases,
            source_sha=source_sha, cases_sha=manifest_sha,
            sandbox_strength=executor.sandbox_strength,
            mutation_kind=kind, manifest_sha=manifest_sha,
        )
        records.append(record)
        rows.append({
            "problem_id": pid,
            "artifact_id": materialized.artifact_id,
            "decision": "TRAIN_ADMITTED_REPAIR",
            "mutation_kind": kind,
            "initial_feedback": initial_feedback.verdict,
            "initial_admission": initial_admission.verdict,
            "final_feedback": final_feedback.verdict,
            "final_admission": final_admission.verdict,
            "record_id": record["record_id"],
        })

    receipt = {
        "schema_version": "pqode.egcp.repair_augmentation_receipt/1.0",
        "materializer_version": MATERIALIZER_VERSION,
        "source": {"path": str(source), "sha256": source_sha},
        "base_receipt": {"path": str(base_receipt_path), "sha256": _sha256_file(base_receipt_path)},
        "case_manifest": {"path": str(cases_path), "sha256": manifest_sha},
        "mutation_policy": {
            "kinds": ["OUTPUT_FORMAT", "RUNTIME_ERROR"],
            "note": "controlled failures are augmentation data, not natural model errors",
        },
        "counts": {
            "candidates": len(candidates),
            "repairs_admitted": len(records),
            "skipped": len(candidates) - len(records),
        },
        "rows": rows,
    }
    receipt["receipt_content_sha256"] = sha256_bytes(canonical_json(receipt))
    return records, receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_DIR / "PQR-Train.yaml")
    parser.add_argument("--cases", type=Path, default=DEFAULT_DIR / "pqr_cases_v2.json")
    parser.add_argument("--base-receipt", type=Path, default=DEFAULT_DIR / "PQR_ADMISSION_RECEIPT_V2.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR / "PQR-Train.repairs.ready.jsonl")
    parser.add_argument("--receipt", type=Path, default=DEFAULT_DIR / "PQR_REPAIR_AUGMENTATION_RECEIPT.json")
    parser.add_argument("--combined-output", type=Path, default=DEFAULT_DIR / "PQR-Train.ready.with-repairs.jsonl")
    parser.add_argument("--backend", choices=("local", "docker"), default="local")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--memory-mb", type=int, default=512)
    parser.add_argument("--output-limit-bytes", type=int, default=1 << 20)
    parser.add_argument("--docker-image", default="python:3.12.3-slim@sha256:unconfigured")
    parser.add_argument("--allow-soft-sandbox", action="store_true")
    parser.add_argument("--base-ready", type=Path, default=DEFAULT_DIR / "PQR-Train.ready.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.cases = args.cases.resolve()
    args.base_receipt = args.base_receipt.resolve()
    args.output = args.output.resolve()
    args.receipt = args.receipt.resolve()
    args.combined_output = args.combined_output.resolve()
    args.base_ready = args.base_ready.resolve()
    args.executor_config = ExecutorConfig(
        backend=args.backend,
        timeout_s=args.timeout,
        memory_limit_mb=args.memory_mb,
        output_limit_bytes=args.output_limit_bytes,
        allow_soft_sandbox=args.allow_soft_sandbox,
        docker_image=args.docker_image,
    )
    records, receipt = build(args)
    _write_jsonl(args.output, records)
    _write_json(receipt_path := args.receipt, receipt)
    combined: list[dict[str, Any]] = []
    if args.base_ready.exists():
        combined.extend(
            json.loads(line) for line in args.base_ready.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    combined.extend(records)
    seen: set[str] = set()
    combined = [row for row in combined if not (row["record_id"] in seen or seen.add(row["record_id"]))]
    _write_jsonl(args.combined_output, combined)
    print(f"PQR repair augmentation admitted {len(records)} trajectories")
    print(f"repair JSONL: {args.output}")
    print(f"combined JSONL: {args.combined_output} ({len(combined)} records)")
    print(f"receipt: {receipt_path}")
    return 0 if records else 2


if __name__ == "__main__":
    raise SystemExit(main())
