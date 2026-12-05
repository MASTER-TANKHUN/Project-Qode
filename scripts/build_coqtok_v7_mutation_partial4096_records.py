#!/usr/bin/env python3
"""Build the exact PARTIAL_4096 mixed V1/V2 mutation repair corpus.

This is deliberately separate from the Full-v7 V2-only builder.  The partial
contract freezes all 2,094 canonical V1 execution-admitted rows and exactly
2,002 fresh-container V2 Gold rows.  Candidate, preflight, and cheap-screen
rows can never enter this surface.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.contamination import CHECK_ORDER, ProtectedEvalRegistry, RegistryGate
from data_pipeline.normalization import normalize_record
from data_pipeline.schema_v2 import M17Record
from scripts.build_coqtok_v7_mutation_gold_records_v2 import REPO_IDS, segment
from scripts.run_coqtok_v7_mutation_v2 import hydrate_phase
from train.coqtok_v7_mutation import (
    atomic_write_text,
    canonical_json,
    classify_execution,
    materialize_mutation,
    sha256_bytes,
    sha256_file,
    validate_candidate,
)
from train.coqtok_v7_mutation_v2 import (
    MutationV2ContractError,
    classify_strict_execution,
    materialize_mutation_v2,
    validate_execution_row,
)


DEFAULT_ROOT = Path(r"D:\PQode\M2Data\mutation_gold_v2\target4096")
DEFAULT_LEDGER = Path(r"D:\PQode\M2Data\mutation_gold_v2\00_frozen_inputs\v1_ledger.json")
DEFAULT_ARCHIVES = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\pinned_archives")
DEFAULT_REGISTRY = ROOT / "configs" / "protected_eval_registry.yaml"
PARTIAL_LABEL = "PARTIAL_4096"
V1_TARGET = 2_094
V2_TARGET = 2_002
TOTAL_TARGET = V1_TARGET + V2_TARGET


class Partial4096Error(RuntimeError):
    """The mixed evidence or output broke the PARTIAL_4096 contract."""


@dataclass(frozen=True)
class Evidence:
    generation: str
    row: dict[str, Any]
    batch: str | None
    source_output: Path
    source_output_sha256: str
    source_receipt: Path
    source_receipt_sha256: str


class ArchiveCache:
    """Verify/open each frozen tar once and cache only requested source files."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._handles: dict[Path, tarfile.TarFile] = {}
        self._verified: set[Path] = set()
        self._members: dict[tuple[Path, str], bytes] = {}

    def read(self, candidate: dict[str, Any]) -> bytes:
        archive = (self.root / str(candidate["archive"])).resolve()
        if archive not in self._verified:
            if not archive.is_file() or sha256_file(archive) != candidate["archive_sha256"]:
                raise Partial4096Error(f"frozen archive drift: {archive}")
            self._verified.add(archive)
        key = (archive, str(candidate["source_member"]))
        if key in self._members:
            return self._members[key]
        bundle = self._handles.get(archive)
        if bundle is None:
            bundle = tarfile.open(archive, "r")
            self._handles[archive] = bundle
        member = bundle.getmember(key[1])
        if not member.isfile():
            raise Partial4096Error(f"source member is not a file: {key[1]}")
        handle = bundle.extractfile(member)
        if handle is None:
            raise Partial4096Error(f"cannot extract source member: {key[1]}")
        try:
            raw = handle.read()
        finally:
            handle.close()
        if sha256_bytes(raw) != candidate["source_sha256"]:
            raise Partial4096Error(f"source member hash drift: {key[1]}")
        self._members[key] = raw
        return raw

    def close(self) -> None:
        for bundle in self._handles.values():
            bundle.close()
        self._handles.clear()


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise Partial4096Error(f"invalid JSON at {path}:{line_number}: {exc}") from exc


def validate_payload_hash(value: dict[str, Any], field: str) -> None:
    saved = value.get(field)
    payload = dict(value)
    payload.pop(field, None)
    if saved != sha256_bytes(canonical_json(payload).encode("utf-8")):
        raise Partial4096Error(f"{field} mismatch")


def validate_v1_row(row: dict[str, Any]) -> None:
    if row.get("schema") != "CoQTokV7MutationExecutionV1":
        raise Partial4096Error("wrong V1 execution schema")
    candidate = validate_candidate(row.get("candidate") or {})
    if row.get("training_admitted") is not False:
        raise Partial4096Error("V1 evidence row illegally self-admits for training")
    validate_payload_hash(row, "execution_receipt_sha256")
    admitted = bool(row.get("execution_admitted"))
    if admitted:
        phases = row.get("phases")
        if not isinstance(phases, dict):
            raise Partial4096Error("admitted V1 phases are missing")
        decision = classify_execution(phases)
        if decision != "ADMIT_ORIGINAL_PASS_MUTANT_FAIL" or decision != row.get("decision"):
            raise Partial4096Error(f"V1 admitted decision drift for {candidate['job_id']}")
    elif row.get("decision") == "ADMIT_ORIGINAL_PASS_MUTANT_FAIL":
        raise Partial4096Error(f"V1 Gold decision lacks admitted flag for {candidate['job_id']}")


def hydrated_v2_classification(row: dict[str, Any]) -> dict[str, Any]:
    phases = [hydrate_phase({"result": phase}) for phase in row.get("phases") or []]
    return classify_strict_execution(row.get("candidate") or {}, phases)


def validate_v2_row(row: dict[str, Any]) -> None:
    validate_execution_row(row)
    observed = hydrated_v2_classification(row)
    if observed != row.get("classification"):
        job_id = str((row.get("candidate") or {}).get("job_id", ""))
        raise Partial4096Error(f"V2 strict classification drift for {job_id}")
    if row.get("decision") != observed.get("decision"):
        raise Partial4096Error("V2 top-level decision differs from strict classification")
    if bool(row.get("execution_admitted")) != bool(observed.get("execution_admitted")):
        raise Partial4096Error("V2 top-level admitted flag differs from strict classification")


def semantic_key(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    candidate = row.get("candidate") or {}
    return (
        str(candidate.get("repo", "")),
        str(candidate.get("archive_sha256", "")),
        str(candidate.get("source_member", "")),
        str(candidate.get("source_sha256", "")),
        canonical_json(candidate.get("mutation") or {}),
    )


def linear_reverse_edits(mutant: str, original: str) -> list[dict[str, Any]]:
    """Return one exact reverse replacement in O(n), not SequenceMatcher O(n²).

    Both mutation engines guarantee one semantic site.  Prefix/suffix trimming
    may conservatively include unchanged text inside that site (for example an
    expression wrapped in ``not (...)``), but applying the returned edit still
    restores the certified original byte-for-byte.
    """
    if mutant == original:
        raise Partial4096Error("mutant and original are identical")
    prefix = 0
    prefix_limit = min(len(mutant), len(original))
    while prefix < prefix_limit and mutant[prefix] == original[prefix]:
        prefix += 1
    suffix = 0
    suffix_limit = min(len(mutant) - prefix, len(original) - prefix)
    while (
        suffix < suffix_limit
        and mutant[len(mutant) - 1 - suffix] == original[len(original) - 1 - suffix]
    ):
        suffix += 1
    mutant_end = len(mutant) - suffix
    original_end = len(original) - suffix
    edit = {
        "mutant_start": prefix,
        "mutant_end": mutant_end,
        "expected_mutant_text": mutant[prefix:mutant_end],
        "replacement_original_text": original[prefix:original_end],
    }
    repaired = mutant[:prefix] + edit["replacement_original_text"] + mutant[mutant_end:]
    if repaired != original:
        raise Partial4096Error("linear reverse edit does not restore the certified original")
    return [edit]


def evidence_job_id(item: Evidence) -> str:
    return str((item.row.get("candidate") or {}).get("job_id", ""))


def load_v1_gold(ledger_path: Path, *, expected: int = V1_TARGET) -> list[Evidence]:
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    validate_payload_hash(ledger, "ledger_payload_sha256")
    if ledger.get("status") != "V1_LOGICALLY_FROZEN_V2_SEPARATE_ROOT":
        raise Partial4096Error("V1 ledger is not frozen")
    totals = (ledger.get("v1") or {}).get("totals") or {}
    if int(totals.get("execution_admitted", -1)) != expected:
        raise Partial4096Error("V1 ledger admitted total drift")
    result: list[Evidence] = []
    seen_jobs: set[str] = set()
    seen_sites: set[tuple[str, str, str, str, str]] = set()
    for repo_info in (ledger.get("v1") or {}).get("repositories") or []:
        receipt_info = repo_info.get("receipt") or {}
        output_info = repo_info.get("execution") or {}
        receipt_path = Path(str(receipt_info.get("path", "")))
        output_path = Path(str(output_info.get("path", "")))
        if not receipt_path.is_file() or sha256_file(receipt_path) != receipt_info.get("sha256"):
            raise Partial4096Error(f"V1 receipt hash mismatch: {receipt_path}")
        if not output_path.is_file() or sha256_file(output_path) != output_info.get("sha256"):
            raise Partial4096Error(f"V1 execution hash mismatch: {output_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            receipt.get("schema") != "CoQTokV7MutationBulkReceiptV1"
            or receipt.get("status") != "EXECUTION_COMPLETE_NOT_TRAINING_ADMITTED"
        ):
            raise Partial4096Error(f"V1 receipt is not closed: {receipt_path}")
        rows = list(read_jsonl(output_path))
        if len(rows) != int(receipt.get("jobs", -1)):
            raise Partial4096Error(f"V1 execution row closure mismatch: {output_path}")
        admitted = 0
        observed_decisions: Counter[str] = Counter()
        for row in rows:
            validate_v1_row(row)
            observed_decisions[str(row.get("decision"))] += 1
            if not row.get("execution_admitted"):
                continue
            job_id = str((row.get("candidate") or {}).get("job_id", ""))
            key = semantic_key(row)
            if not job_id or job_id in seen_jobs:
                raise Partial4096Error(f"duplicate V1 Gold job: {job_id}")
            if key in seen_sites:
                raise Partial4096Error(f"duplicate V1 Gold semantic site: {job_id}")
            seen_jobs.add(job_id)
            seen_sites.add(key)
            admitted += 1
            result.append(Evidence(
                generation="V1",
                row=row,
                batch=None,
                source_output=output_path.resolve(),
                source_output_sha256=output_info["sha256"],
                source_receipt=receipt_path.resolve(),
                source_receipt_sha256=receipt_info["sha256"],
            ))
        if admitted != int(receipt.get("execution_admitted", -1)):
            raise Partial4096Error(f"V1 admitted closure mismatch: {receipt_path}")
        if dict(observed_decisions) != dict(receipt.get("decisions") or {}):
            raise Partial4096Error(f"V1 decision-count closure mismatch: {receipt_path}")
    if len(result) != expected:
        raise Partial4096Error(f"expected {expected} V1 Gold rows, found {len(result)}")
    return sorted(result, key=evidence_job_id)


def load_v2_gold(batches_root: Path) -> tuple[list[Evidence], list[dict[str, Any]]]:
    result: list[Evidence] = []
    receipts: list[dict[str, Any]] = []
    seen_jobs: set[str] = set()
    seen_sites: set[tuple[str, str, str, str, str]] = set()
    for batch_dir in sorted(batches_root.glob("batch_*"), key=lambda path: path.name):
        cert_root = batch_dir / "artifacts" / "05_certification"
        for receipt_path in sorted(cert_root.glob("*/receipt.json")):
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            validate_payload_hash(receipt, "receipt_sha256")
            if receipt.get("mode") != "certify" or receipt.get("status") != "COMPLETE_NOT_TRAINING_ADMITTED":
                raise Partial4096Error(f"V2 certification receipt is not closed: {receipt_path}")
            output_path = Path(str(receipt.get("output", "")))
            if not output_path.is_file() or sha256_file(output_path) != receipt.get("output_sha256"):
                raise Partial4096Error(f"V2 execution output hash mismatch: {output_path}")
            rows = list(read_jsonl(output_path))
            if len(rows) != int(receipt.get("expected_rows", -1)) or len(rows) != int(receipt.get("completed_rows", -2)):
                raise Partial4096Error(f"V2 execution row closure mismatch: {output_path}")
            admitted = 0
            for row in rows:
                validate_v2_row(row)
                if not row.get("execution_admitted"):
                    continue
                job_id = str((row.get("candidate") or {}).get("job_id", ""))
                key = semantic_key(row)
                if not job_id or job_id in seen_jobs:
                    raise Partial4096Error(f"duplicate V2 Gold job: {job_id}")
                if key in seen_sites:
                    raise Partial4096Error(f"duplicate V2 Gold semantic site: {job_id}")
                seen_jobs.add(job_id)
                seen_sites.add(key)
                admitted += 1
                result.append(Evidence(
                    generation="V2",
                    row=row,
                    batch=batch_dir.name,
                    source_output=output_path.resolve(),
                    source_output_sha256=receipt["output_sha256"],
                    source_receipt=receipt_path.resolve(),
                    source_receipt_sha256=sha256_file(receipt_path),
                ))
            if admitted != int(receipt.get("execution_admitted", -1)):
                raise Partial4096Error(f"V2 admitted closure mismatch: {receipt_path}")
            receipts.append({
                "batch": batch_dir.name,
                "repo": receipt_path.parent.name,
                "receipt": str(receipt_path.resolve()),
                "receipt_sha256": sha256_file(receipt_path),
                "output": str(output_path.resolve()),
                "output_sha256": receipt["output_sha256"],
                "rows": len(rows),
                "execution_admitted": admitted,
            })
    result.sort(key=lambda item: (str(item.batch), evidence_job_id(item)))
    return result, receipts


def select_evidence(v1: list[Evidence], v2: list[Evidence]) -> list[Evidence]:
    if len(v1) != V1_TARGET:
        raise Partial4096Error(f"V1 target mismatch: {len(v1)} != {V1_TARGET}")
    if len(v2) < V2_TARGET:
        raise Partial4096Error(f"V2 Gold floor not met: {len(v2)} < {V2_TARGET}")
    selected_v2 = v2[:V2_TARGET]
    all_items = [*v1, *selected_v2]
    jobs = [evidence_job_id(item) for item in all_items]
    sites = [semantic_key(item.row) for item in all_items]
    if len(set(jobs)) != TOTAL_TARGET:
        raise Partial4096Error("cross-generation job-id overlap is nonzero")
    if len(set(sites)) != TOTAL_TARGET:
        raise Partial4096Error("cross-generation semantic-site overlap is nonzero")
    return sorted(all_items, key=lambda item: (item.generation, evidence_job_id(item)))


def materialized_texts(
    item: Evidence,
    raw: bytes,
) -> tuple[str, str, str, str, str, list[str], dict[str, Any]]:
    row = item.row
    candidate = row["candidate"]
    if item.generation == "V2":
        materialized = materialize_mutation_v2(raw, candidate)
        evidence = row.get("materialization") or {}
        if (
            materialized.original_sha256 != evidence.get("original_sha256")
            or materialized.mutant_sha256 != evidence.get("mutant_sha256")
            or materialized.semantic_site_sha256 != evidence.get("semantic_site_sha256")
        ):
            raise Partial4096Error(f"V2 materialization drift: {candidate['job_id']}")
        original = materialized.original.decode(materialized.encoding)
        mutant = materialized.mutant.decode(materialized.encoding)
        fingerprint = ((row.get("classification") or {}).get("failure_fingerprints") or {}).get("mutant_first") or {}
        signatures = [str(value) for value in fingerprint.get("signatures") or []]
        verification = {
            "canonical_execution_generation": "V2_FRESH_CONTAINER_ABCD",
            "target_passed_certified_phases": 2,
            "mutant_failed_certified_phases": 2,
            "target_passed_fresh_phases": 2,
            "fresh_container_phases": 4,
        }
        return (
            original,
            mutant,
            materialized.original_sha256,
            materialized.mutant_sha256,
            materialized.unified_diff,
            signatures,
            verification,
        )

    materialized_v1 = materialize_mutation(raw, candidate)
    evidence_v1 = row.get("materialization") or {}
    if (
        materialized_v1.original_roundtrip_sha256 != evidence_v1.get("original_roundtrip_sha256")
        or materialized_v1.mutant_sha256 != evidence_v1.get("mutant_sha256")
    ):
        raise Partial4096Error(f"V1 materialization drift: {candidate['job_id']}")
    phase = (row.get("phases") or {}).get("mutant_first") or {}
    diagnostic = "\n".join(
        str((phase.get(name) or {}).get("head", ""))
        for name in ("stdout", "stderr")
    )
    signatures = [line.strip() for line in diagnostic.splitlines() if line.strip().startswith(("E ", "FAILED "))][:32]
    verification = {
        "canonical_execution_generation": "V1_HARD_SANDBOX_ABCD",
        "target_passed_certified_phases": 2,
        "mutant_failed_certified_phases": 2,
        "target_passed_fresh_phases": 0,
        "fresh_container_phases": 0,
    }
    return (
        materialized_v1.original_roundtrip,
        materialized_v1.mutant,
        materialized_v1.original_roundtrip_sha256,
        materialized_v1.mutant_sha256,
        materialized_v1.unified_diff,
        signatures,
        verification,
    )


def build_training_record(
    item: Evidence,
    *,
    registry: ProtectedEvalRegistry,
    source_cache: ArchiveCache,
    registry_path: Path,
) -> tuple[dict[str, Any], int]:
    row = item.row
    candidate = row["candidate"]
    raw = source_cache.read(candidate)
    (
        original,
        mutant,
        original_sha256,
        mutant_sha256,
        forward_diff,
        signatures,
        verification,
    ) = materialized_texts(item, raw)
    compile(original, str(candidate["source_member"]), "exec")
    edits = linear_reverse_edits(mutant, original)
    import difflib

    reverse_diff = "".join(difflib.unified_diff(
        mutant.splitlines(keepends=True),
        original.splitlines(keepends=True),
        fromfile=f"a/{candidate['source_member']} (mutant)",
        tofile=f"b/{candidate['source_member']} (verified repair)",
        n=3,
    ))
    user = (
        "[U]\nRepair the execution-verified failing mutation without changing unrelated behavior.\n"
        f"Evidence generation: {item.generation}\n"
        f"Repository: {REPO_IDS.get(candidate['repo'], candidate['repo'])}\n"
        f"Source: {candidate['source_member']}\n"
        f"Verified test selectors: {len(candidate['selected_test_members'])}\n"
    )
    context = (
        "[C]\nMutant-to-original certification evidence:\n"
        f"Selected tests: {json.dumps(candidate['selected_test_members'], ensure_ascii=False)}\n"
        f"Mutation: {json.dumps(candidate['mutation'], ensure_ascii=False, sort_keys=True)}\n"
        f"Failure signatures: {json.dumps(signatures, ensure_ascii=False)}\n"
        "Failing mutant diff (original -> mutant):\n"
        f"```diff\n{forward_diff}\n```\n"
    )
    answer_payload = {
        "diagnosis": f"The mutation at line {candidate['mutation']['line']} changes one execution-verified semantic site.",
        "repair_type": "exact_reverse_text_edits",
        "source_member": candidate["source_member"],
        "expected_mutant_sha256": mutant_sha256,
        "repaired_source_sha256": original_sha256,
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
    job_id = evidence_job_id(item)
    repository_id = REPO_IDS.get(candidate["repo"], candidate["repo"])
    detection = mutant + "\n" + original + "\n" + reverse_diff
    protected_record = M17Record(
        document_id=job_id,
        record_type="repair",
        source_dataset=f"CoQTokV7MutationGold{item.generation}",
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
        file_path=str(candidate["source_member"]),
        content_hash=sha256_bytes(text.encode("utf-8")),
        commit_metadata={"commit_sha": str(candidate["archive"]).split(".", 2)[1]},
        execution_metadata={"strict_gold": True, "evidence_generation": item.generation},
        identity_metadata={
            "repository_id": repository_id,
            "commit_id": str(candidate["archive"]).split(".", 2)[1],
        },
        pipeline_revision="coqtok-partial4096-mixed-v1-v2",
        extra={"detection_representation": detection},
    )
    normalize_record(protected_record)
    gate = RegistryGate(registry)
    for stage in CHECK_ORDER:
        gate.check(protected_record, stage)
    gate.assert_complete()
    findings = [finding.as_flag() for finding in gate.unique_matches()]
    if protected_record.rejected:
        raise Partial4096Error(
            f"protected-eval match blocks selected job {job_id}: {protected_record.rejection_reason}"
        )
    record: dict[str, Any] = {
        "schema": "CoQTokV7MutationTrainingRecordV2",
        "partial_corpus_label": PARTIAL_LABEL,
        "record_id": sha256_bytes((job_id + "\0REPAIR").encode("utf-8")),
        "job_id": job_id,
        "evidence_generation": item.generation,
        "repo": candidate["repo"],
        "repository_id": repository_id,
        "module": candidate["module"],
        "source_member": candidate["source_member"],
        "semantic_site_key_sha256": sha256_bytes(canonical_json(semantic_key(row)).encode("utf-8")),
        "ancestry_cluster": f"{repository_id}\0{candidate['module']}",
        "text": text,
        "segments": segments,
        "target_eos_required": True,
        "repair_verification": {
            "reverse_edits_apply_exactly": True,
            "original_compiles": True,
            **verification,
        },
        "execution_receipt_sha256": row["execution_receipt_sha256"],
        "source_execution_output": str(item.source_output),
        "source_execution_output_sha256": item.source_output_sha256,
        "source_execution_receipt": str(item.source_receipt),
        "source_execution_receipt_sha256": item.source_receipt_sha256,
        "protected_eval": {
            "registry": str(registry_path.resolve()),
            "registry_sha256": sha256_file(registry_path),
            "ordered_stages": list(CHECK_ORDER),
            "findings": findings,
            "blocked": False,
        },
        "execution_admitted": True,
        "training_admitted": True,
    }
    record["record_receipt_sha256"] = sha256_bytes(canonical_json(record).encode("utf-8"))
    return record, len(findings)


def selection_row(item: Evidence) -> dict[str, Any]:
    row = item.row
    candidate = row["candidate"]
    value: dict[str, Any] = {
        "schema": "CoQTokV7MutationPartial4096SelectionRowV1",
        "partial_corpus_label": PARTIAL_LABEL,
        "evidence_generation": item.generation,
        "batch": item.batch,
        "job_id": candidate["job_id"],
        "repo": candidate["repo"],
        "semantic_site_key_sha256": sha256_bytes(canonical_json(semantic_key(row)).encode("utf-8")),
        "execution_receipt_sha256": row["execution_receipt_sha256"],
        "source_output": str(item.source_output),
        "source_output_sha256": item.source_output_sha256,
        "source_receipt": str(item.source_receipt),
        "source_receipt_sha256": item.source_receipt_sha256,
    }
    value["selection_row_sha256"] = sha256_bytes(canonical_json(value).encode("utf-8"))
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--v1-ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--archives", type=Path, default=DEFAULT_ARCHIVES)
    parser.add_argument("--protected-registry", type=Path, default=DEFAULT_REGISTRY)
    args = parser.parse_args()

    v1 = load_v1_gold(args.v1_ledger)
    v2, v2_receipts = load_v2_gold(args.root / "batches")
    selected = select_evidence(v1, v2)
    selected_rows = [selection_row(item) for item in selected]
    selection_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected_rows)
    selection_path = args.root / "05_certification" / "partial4096_selected_jobs.jsonl"
    atomic_write_text(selection_path, selection_text)
    counts = Counter(item.generation for item in selected)
    selected_v2_batches = Counter(str(item.batch) for item in selected if item.generation == "V2")
    selection_receipt: dict[str, Any] = {
        "schema": "CoQTokV7MutationPartial4096SelectionReceiptV1",
        "created_utc": now_utc(),
        "status": "PARTIAL_4096_EXECUTION_EVIDENCE_SELECTED",
        "partial_corpus_label": PARTIAL_LABEL,
        "definition": {
            "total": TOTAL_TARGET,
            "v1_canonical": V1_TARGET,
            "v2_fresh_container": V2_TARGET,
            "v2_selection_order": "batch name ascending, then job_id ascending; first exact 2,002",
        },
        "v1_ledger": str(args.v1_ledger.resolve()),
        "v1_ledger_sha256": sha256_file(args.v1_ledger),
        "v2_certification_receipts": v2_receipts,
        "available_v2_gold": len(v2),
        "selected_by_generation": dict(sorted(counts.items())),
        "selected_v2_by_batch": dict(sorted(selected_v2_batches.items())),
        "cross_generation_job_overlap": 0,
        "cross_generation_semantic_site_overlap": 0,
        "selected_jobs": len(selected_rows),
        "output": str(selection_path.resolve()),
        "output_sha256": sha256_bytes(selection_text.encode("utf-8")),
    }
    selection_receipt["receipt_sha256"] = sha256_bytes(canonical_json(selection_receipt).encode("utf-8"))
    selection_receipt_path = selection_path.parent / "selection_receipt.json"
    atomic_write_text(
        selection_receipt_path,
        json.dumps(selection_receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )

    registry = ProtectedEvalRegistry.from_yaml(args.protected_registry)
    cache = ArchiveCache(args.archives)
    records: list[dict[str, Any]] = []
    protected_findings = 0
    try:
        for index, item in enumerate(selected, 1):
            record, finding_count = build_training_record(
                item,
                registry=registry,
                source_cache=cache,
                registry_path=args.protected_registry,
            )
            records.append(record)
            protected_findings += finding_count
            if index == 1 or index % 250 == 0 or index == len(selected):
                print(f"records {index}/{len(selected)}", flush=True)
    finally:
        cache.close()
    records.sort(key=lambda record: (str(record["evidence_generation"]), str(record["job_id"])))
    records_text = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)
    records_path = args.root / "06_training_records" / "records.jsonl"
    atomic_write_text(records_path, records_text)
    admission: dict[str, Any] = {
        "schema": "CoQTokV7MutationPartial4096TrainingAdmissionReceiptV1",
        "created_utc": now_utc(),
        "status": "PARTIAL_4096_TRAINING_RECORDS_ADMITTED_AWAITING_ANCESTRY_SPLIT",
        "partial_corpus_label": PARTIAL_LABEL,
        "selection_receipt": str(selection_receipt_path.resolve()),
        "selection_receipt_sha256": sha256_file(selection_receipt_path),
        "protected_registry": str(args.protected_registry.resolve()),
        "protected_registry_sha256": sha256_file(args.protected_registry),
        "training_records": len(records),
        "unique_training_jobs": len({record["job_id"] for record in records}),
        "unique_semantic_sites": len({record["semantic_site_key_sha256"] for record in records}),
        "records_by_generation": dict(sorted(Counter(record["evidence_generation"] for record in records).items())),
        "protected_findings_nonblocking": protected_findings,
        "blocked_records": 0,
        "output": str(records_path.resolve()),
        "output_sha256": sha256_bytes(records_text.encode("utf-8")),
    }
    admission["receipt_sha256"] = sha256_bytes(canonical_json(admission).encode("utf-8"))
    admission_path = records_path.parent / "admission_receipt.json"
    atomic_write_text(admission_path, json.dumps(admission, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(admission, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
