#!/usr/bin/env python3
"""Convert strictly certified Mutation V2 executions into protected repair records."""

from __future__ import annotations

import argparse
import difflib
import json
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.contamination import CHECK_ORDER, ProtectedEvalRegistry, RegistryGate
from data_pipeline.normalization import normalize_record
from data_pipeline.schema_v2 import M17Record
from train.coqtok_v7_mutation import atomic_write_text, canonical_json, sha256_bytes, sha256_file
from train.coqtok_v7_mutation_v2 import (
    MutationV2ContractError,
    iter_unique_gold,
    materialize_mutation_v2,
    validate_execution_row,
)


DEFAULT_CERT = Path(r"D:\PQode\M2Data\mutation_gold_v2\05_certification")
DEFAULT_ARCHIVES = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\pinned_archives")
DEFAULT_OUTPUT = Path(r"D:\PQode\M2Data\mutation_gold_v2\06_training_records\records.jsonl")
DEFAULT_REGISTRY = ROOT / "configs" / "protected_eval_registry.yaml"

REPO_IDS = {
    "bokeh_bokeh": "bokeh/bokeh",
    "conan-io_conan": "conan-io/conan",
    "dask_dask": "dask/dask",
    "facebookresearch_hydra": "facebookresearch/hydra",
    "getmoto_moto": "getmoto/moto",
    "iterative_dvc": "iterative/dvc",
    "modin-project_modin": "modin-project/modin",
    "pandas-dev_pandas": "pandas-dev/pandas",
    "Project-MONAI_MONAI": "Project-MONAI/MONAI",
    "pydantic_pydantic": "pydantic/pydantic",
    "synthetic_repo": "synthetic/repo",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def validate_receipt(value: dict[str, Any], field: str) -> None:
    saved = value.get(field)
    payload = dict(value)
    payload.pop(field, None)
    if saved != sha256_bytes(canonical_json(payload).encode("utf-8")):
        raise MutationV2ContractError(f"{field} mismatch")


def archive_for(candidate: dict[str, Any], archives: Path) -> Path:
    path = archives / str(candidate["archive"])
    if not path.is_file() or sha256_file(path) != candidate["archive_sha256"]:
        raise MutationV2ContractError(f"frozen archive drift: {path}")
    return path


def archive_member(path: Path, member_name: str) -> bytes:
    with tarfile.open(path, "r") as bundle:
        member = bundle.getmember(member_name)
        if not member.isfile():
            raise MutationV2ContractError(f"source member is not a file: {member_name}")
        handle = bundle.extractfile(member)
        if handle is None:
            raise MutationV2ContractError(f"cannot extract source member: {member_name}")
        try:
            return handle.read()
        finally:
            handle.close()


def reverse_edits(mutant: str, original: str) -> list[dict[str, Any]]:
    edits: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, mutant, original, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        edits.append({
            "mutant_start": i1,
            "mutant_end": i2,
            "expected_mutant_text": mutant[i1:i2],
            "replacement_original_text": original[j1:j2],
        })
    repaired = mutant
    for edit in reversed(edits):
        start = int(edit["mutant_start"])
        end = int(edit["mutant_end"])
        if repaired[start:end] != edit["expected_mutant_text"]:
            raise MutationV2ContractError("reverse repair edit precondition mismatch")
        repaired = repaired[:start] + str(edit["replacement_original_text"]) + repaired[end:]
    if repaired != original or not edits:
        raise MutationV2ContractError("reverse repair edits do not restore the original")
    return edits


def segment(tag: str, text: str, start: int, *, trainable: bool) -> dict[str, Any]:
    return {
        "tag": tag,
        "text": text,
        "char_start": start,
        "char_end": start + len(text),
        "trainable": trainable,
    }


def build_record(
    row: dict[str, Any],
    *,
    archives: Path,
    registry: ProtectedEvalRegistry,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    validate_execution_row(row)
    if row.get("decision") != "ADMIT_GOLD_MUTATION_V2" or row.get("execution_admitted") is not True:
        raise MutationV2ContractError("non-Gold row reached training conversion")
    candidate = row["candidate"]
    raw = archive_member(archive_for(candidate, archives), candidate["source_member"])
    materialized = materialize_mutation_v2(raw, candidate)
    evidence = row["materialization"]
    if materialized.original_sha256 != evidence["original_sha256"] or materialized.mutant_sha256 != evidence["mutant_sha256"]:
        raise MutationV2ContractError("conversion materialization differs from certification")
    encoding = materialized.encoding
    original = materialized.original.decode(encoding)
    mutant = materialized.mutant.decode(encoding)
    compile(original, candidate["source_member"], "exec")
    edits = reverse_edits(mutant, original)
    reverse_diff = "".join(difflib.unified_diff(
        mutant.splitlines(keepends=True),
        original.splitlines(keepends=True),
        fromfile=f"a/{candidate['source_member']} (mutant)",
        tofile=f"b/{candidate['source_member']} (verified repair)",
        n=3,
    ))
    phases = row.get("phases") or []
    original_passes = [
        phase for phase in phases
        if phase.get("phase") in {"original_before", "original_after"}
        and int(phase.get("exit_code", -1)) == 0
        and not phase.get("timed_out")
    ]
    if len(original_passes) != 2:
        raise MutationV2ContractError("repair target lacks two certified passing phases")

    fingerprints = (row.get("classification") or {}).get("failure_fingerprints") or {}
    first = fingerprints.get("mutant_first") or {}
    signatures = first.get("signatures") or []
    user = (
        "[U]\nRepair the verified failing mutation without changing unrelated behavior.\n"
        f"Repository: {REPO_IDS.get(candidate['repo'], candidate['repo'])}\n"
        f"Source: {candidate['source_member']}\n"
        f"Verified test selectors: {len(candidate['selected_test_members'])}\n"
    )
    context = (
        "[C]\nMutant-to-original certification evidence:\n"
        f"Selected tests: {json.dumps(candidate['selected_test_members'], ensure_ascii=False)}\n"
        f"Mutation: {json.dumps(candidate['mutation'], ensure_ascii=False, sort_keys=True)}\n"
        f"Failure outcome: {first.get('outcome')}\n"
        f"Failure signatures: {json.dumps(signatures, ensure_ascii=False)}\n"
        "Failing mutant diff (original -> mutant):\n"
        f"```diff\n{materialized.unified_diff}\n```\n"
    )
    answer_payload = {
        "diagnosis": f"The mutation at line {candidate['mutation']['line']} changes one verified semantic site.",
        "repair_type": "exact_reverse_text_edits",
        "source_member": candidate["source_member"],
        "expected_mutant_sha256": materialized.mutant_sha256,
        "repaired_source_sha256": materialized.original_sha256,
        "reverse_edits": edits,
        "verified_reverse_diff": reverse_diff,
    }
    answer = "[A]\n" + json.dumps(answer_payload, ensure_ascii=False, sort_keys=True) + "\n"
    text = user + context + answer
    segments = [
        segment("U", user, 0, trainable=False),
        segment("C", context, len(user), trainable=False),
        segment("A", answer, len(user) + len(context), trainable=True),
    ]
    job_id = str(candidate["job_id"])
    repository_id = REPO_IDS.get(candidate["repo"], candidate["repo"])
    detection = mutant + "\n" + original + "\n" + reverse_diff
    protected_record = M17Record(
        document_id=job_id,
        record_type="repair",
        source_dataset="CoQTokV7MutationGoldV2",
        source_family="verified_repository_mutation_repair",
        source_revision=str(candidate["archive_sha256"]),
        provenance_chain=[str(candidate["archive_sha256"]), str(row["execution_receipt_sha256"])],
        synthetic=True,
        domain="code",
        subdomain="python_repair",
        split="unassigned",
        content=text,
        programming_language="python",
        repository_id=repository_id,
        file_path=candidate["source_member"],
        content_hash=sha256_bytes(text.encode("utf-8")),
        commit_metadata={"commit_sha": str(candidate["archive"]).split(".", 2)[1]},
        execution_metadata={"strict_gold_v2": True, "original_passes": 2},
        identity_metadata={
            "repository_id": repository_id,
            "commit_id": str(candidate["archive"]).split(".", 2)[1],
        },
        pipeline_revision="coqtok-full-v7-mutation-gold-v2",
        extra={"detection_representation": detection},
    )
    normalize_record(protected_record)
    gate = RegistryGate(registry)
    for stage in CHECK_ORDER:
        gate.check(protected_record, stage)
    gate.assert_complete()
    findings = [item.as_flag() for item in gate.unique_matches()]
    if protected_record.rejected:
        raise MutationV2ContractError(
            f"protected-eval match blocks Gold job {job_id}: {protected_record.rejection_reason}"
        )

    record: dict[str, Any] = {
        "schema": "CoQTokV7MutationTrainingRecordV2",
        "record_id": sha256_bytes((job_id + "\0REPAIR").encode("utf-8")),
        "job_id": job_id,
        "repo": candidate["repo"],
        "repository_id": repository_id,
        "module": candidate["module"],
        "source_member": candidate["source_member"],
        "ancestry_cluster": f"{repository_id}\0{candidate['module']}",
        "text": text,
        "segments": segments,
        "target_eos_required": True,
        "repair_verification": {
            "reverse_edits_apply_exactly": True,
            "original_compiles": True,
            "target_passed_fresh_phases": 2,
            "phase_names": ["original_before", "original_after"],
        },
        "execution_receipt_sha256": row["execution_receipt_sha256"],
        "protected_eval": {
            "registry": str(DEFAULT_REGISTRY.resolve()),
            "registry_sha256": sha256_file(DEFAULT_REGISTRY),
            "ordered_stages": list(CHECK_ORDER),
            "findings": findings,
            "blocked": False,
        },
        "execution_admitted": True,
        "training_admitted": True,
    }
    record["record_receipt_sha256"] = sha256_bytes(canonical_json(record).encode("utf-8"))
    return record, findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certification-root", type=Path, default=DEFAULT_CERT)
    parser.add_argument("--archives", type=Path, default=DEFAULT_ARCHIVES)
    parser.add_argument("--protected-registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--minimum-gold", type=int, default=15_000)
    args = parser.parse_args()
    if args.minimum_gold <= 0:
        parser.error("minimum-gold must be positive")
    registry = ProtectedEvalRegistry.from_yaml(args.protected_registry)
    execution_rows: list[dict[str, Any]] = []
    repo_receipts: list[dict[str, Any]] = []
    for receipt_path in sorted(args.certification_root.glob("*/receipt.json")):
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        validate_receipt(receipt, "receipt_sha256")
        if receipt.get("mode") != "certify" or receipt.get("status") != "COMPLETE_NOT_TRAINING_ADMITTED":
            raise MutationV2ContractError(f"certification receipt not closed: {receipt_path}")
        output = Path(str(receipt["output"]))
        if not output.is_file() or sha256_file(output) != receipt["output_sha256"]:
            raise MutationV2ContractError(f"certification output hash mismatch: {output}")
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line]
        if len(rows) != receipt["completed_rows"] or len(rows) != receipt["expected_rows"]:
            raise MutationV2ContractError(f"certification row closure mismatch: {receipt_path}")
        execution_rows.extend(rows)
        repo_receipts.append({
            "repo": receipt_path.parent.name,
            "receipt": str(receipt_path.resolve()),
            "receipt_sha256": sha256_file(receipt_path),
            "rows": len(rows),
            "execution_admitted": int(receipt["execution_admitted"]),
        })
    if not repo_receipts:
        raise MutationV2ContractError("no completed certification receipts")
    gold = list(iter_unique_gold(execution_rows))
    if len(gold) < args.minimum_gold:
        raise MutationV2ContractError(f"Gold floor not met before conversion: {len(gold)} < {args.minimum_gold}")

    records: list[dict[str, Any]] = []
    protected_findings = 0
    for row in sorted(gold, key=lambda item: str((item.get("candidate") or {}).get("job_id"))):
        record, findings = build_record(row, archives=args.archives, registry=registry)
        records.append(record)
        protected_findings += len(findings)
    text = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)
    atomic_write_text(args.output, text)
    receipt: dict[str, Any] = {
        "schema": "CoQTokV7MutationTrainingAdmissionReceiptV2",
        "created_utc": now_utc(),
        "status": "TRAINING_RECORDS_ADMITTED_AWAITING_ANCESTRY_SPLIT",
        "certification_root": str(args.certification_root.resolve()),
        "certification_receipts": repo_receipts,
        "protected_registry": str(args.protected_registry.resolve()),
        "protected_registry_sha256": sha256_file(args.protected_registry),
        "strict_unique_gold": len(gold),
        "training_records": len(records),
        "unique_training_jobs": len({record["job_id"] for record in records}),
        "protected_findings_nonblocking": protected_findings,
        "blocked_records": 0,
        "output": str(args.output.resolve()),
        "output_sha256": sha256_bytes(text.encode("utf-8")),
    }
    receipt["receipt_sha256"] = sha256_bytes(canonical_json(receipt).encode("utf-8"))
    receipt_path = args.output.parent / "admission_receipt.json"
    atomic_write_text(receipt_path, json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
