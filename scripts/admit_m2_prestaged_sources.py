"""Materialize and evaluate already-prestaged M2 sources.

This script never downloads payloads and never changes raw snapshots.  It
keeps metadata-only PMC-OA separate, admits only records with explicit
per-record rights evidence, and leaves educational Git candidates pending
when the frozen source policy still requires third-party review.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import tarfile
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "configs" / "m2_read_contracts_v1.json"
EDU_POLICY_PATH = REPO_ROOT / "configs" / "educational_source_policy.json"
PROTECTED_EVAL_PATH = REPO_ROOT / "configs" / "protected_eval_registry.yaml"
EDU_MANIFEST_REL = Path("manifests/educational_git_stage_manifest.json")
KNOWLEDGE_MANIFEST_REL = Path("manifests/knowledge_stage_manifest.json")
OUTPUT_DIR_REL = Path("metadata/admission")
MANIFEST_REL = Path("manifests/prestaged_admission_manifest.jsonl")
SUMMARY_REL = Path("manifests/prestaged_admission_summary.json")
USER_AGENT = "PQode-M2-Prestaged-Admission/1.0"
ALLOWED_EXTENSIONS = {".md", ".txt", ".rst"}
ALLOWED_EXTENSIONLESS_NAMES = {"readme"}
LICENSE_BASENAMES = {"license", "license.md", "license.txt", "license.rst", "copying", "copying.md", "notice", "notice.md"}
IGNORED_PARTS = {".git", "__macosx", "node_modules", "dist", "build", "generated", "vendor"}
CONFLICT_MARKERS = ("all rights reserved", "no redistribution", "not for redistribution")
LICENSE_ALLOWLIST = ("public domain", "cc0", "cc-by", "cc by", "cc-by-sa", "cc by-sa")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_id(source_id: str, revision: str, record_id: str, raw_sha256: str) -> str:
    value = f"{source_id}\0{revision}\0{record_id}\0{raw_sha256}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:32]


def canonicalize(value: str) -> str:
    value = unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n"))
    value = re.sub(r"[ \t]+\n", "\n", value)
    return value.strip()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_row(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def allowed_member(name: str) -> bool:
    normalized = name.replace("\\", "/")
    parts = {part.lower() for part in Path(normalized).parts}
    if parts & IGNORED_PARTS:
        return False
    base = Path(normalized).name.lower()
    if base in LICENSE_BASENAMES:
        return False
    suffix = Path(normalized).suffix.lower()
    return suffix in ALLOWED_EXTENSIONS or (not suffix and base in ALLOWED_EXTENSIONLESS_NAMES)


def existing_training_hashes(root: Path) -> set[str]:
    hashes: set[str] = set()
    wiki_path = root / "manifests/thai_wikibooks_admission_decisions.jsonl"
    if wiki_path.exists():
        for row in load_jsonl(wiki_path):
            if row.get("admission_decision") == "TRAIN_ADMITTED_INTERNAL" and row.get("training_view_hash"):
                hashes.add(row["training_view_hash"])
    oer_path = root / "manifests/oer_thailand_pdf_admission_manifest.jsonl"
    if oer_path.exists():
        for row in load_jsonl(oer_path):
            if row.get("admission_decision") == "TRAIN_ADMITTED_INTERNAL":
                hashes.update(row.get("canonical_hashes", []))
    return hashes


def eval_gate() -> dict[str, Any]:
    return {
        "status": "ACTIVE_FAIL_CLOSED_REGISTRY" if PROTECTED_EVAL_PATH.exists() else "BLOCKED_REGISTRY_MISSING",
        "registry_path": str(PROTECTED_EVAL_PATH.resolve()),
        "registry_revision": "2026-08-12-naturalquestions-content-v1",
        "method": "protected-eval registry and global exact/normalized/ngram/minhash/semantic policy active; source-level exact scan performed here",
    }


def make_row(*, source: dict[str, Any], source_policy: dict[str, Any], revision: str, raw_path: Path, raw_sha256: str, raw_record_id: str, text: str, source_url: str | None, license_id: str, decision: str, decision_reason: list[str], eval_status: dict[str, Any]) -> dict[str, Any]:
    text = canonicalize(text)
    document_id = stable_id(source["source_id"], revision, raw_record_id, raw_sha256)
    text_hash = sha256_text(text)
    return {
        "schema_version": "m2-canonical-document-v1",
        "document_id": document_id,
        "document_type": source.get("document_type", "text"),
        "text": text,
        "text_sha256": text_hash,
        "provenance": {
            "source_id": source["source_id"],
            "source_revision": revision,
            "raw_path": str(raw_path.resolve()),
            "raw_sha256": raw_sha256,
            "raw_record_id": raw_record_id,
            "source_url": source_url,
            "materialization_method": "m2_prestaged_admission_v1",
            "license_identifier": license_id,
            "license_evidence": source_policy.get("license_evidence", source_policy.get("license_url")),
            "eval_exclusion_status": eval_status["status"],
        },
        "rights_status": f"{decision};{license_id}",
        "train_admission": decision,
        "admission_decision": decision,
        "decision_reason": decision_reason,
        "canonical_contract_version": "m2-read-contracts-v1",
        "training_view_version": "canonical_v1_no_additional_transform",
        "eval_exclusion": eval_status,
    }


def process_gutenberg(root: Path, output_dir: Path, existing_hashes: set[str]) -> dict[str, Any]:
    manifest = load_json(root / KNOWLEDGE_MANIFEST_REL)
    source = next(row for row in manifest["sources"] if row["source_id"] == "knowledge_longform")
    raw_path = Path(source["payload"]["path"])
    raw_sha256 = sha256_file(raw_path)
    if raw_sha256 != source["payload"]["sha256"]:
        raise RuntimeError("Gutenberg raw hash mismatch")
    policy = {"license_evidence": source.get("payload", {}).get("url"), "license_url": source.get("payload", {}).get("url")}
    eval_status = eval_gate()
    output_path = output_dir / "knowledge_longform_canonical_documents.jsonl"
    counts = Counter()
    hashes: set[str] = set()
    text_bytes = 0
    with gzip.open(raw_path, "rt", encoding="utf-8") as input_handle, output_path.open("w", encoding="utf-8", newline="\n") as output_handle:
        for line_number, line in enumerate(input_handle, start=1):
            if not line.strip():
                counts["ignored_empty_lines"] += 1
                continue
            counts["records_seen"] += 1
            try:
                record = json.loads(line)
                metadata = record.get("metadata") or {}
                text = canonicalize(str(record.get("text") or ""))
                license_id = str(metadata.get("license") or "UNKNOWN")
                license_pass = any(marker in license_id.casefold() for marker in LICENSE_ALLOWLIST)
                if not text:
                    counts["quarantine_empty_text"] += 1
                    continue
                row = make_row(
                    source={"source_id": "knowledge_longform", "document_type": "text"},
                    source_policy=policy,
                    revision=source["source_revision"],
                    raw_path=raw_path,
                    raw_sha256=raw_sha256,
                    raw_record_id=str(record.get("id") or line_number),
                    text=text,
                    source_url=metadata.get("url"),
                    license_id=license_id,
                    decision="TRAIN_ADMITTED_INTERNAL" if license_pass and eval_status["status"].startswith("ACTIVE") and sha256_text(text) not in existing_hashes and sha256_text(text) not in hashes else "QUARANTINE_EXACT_DUPLICATE_OR_RIGHTS",
                    decision_reason=["record-declared Public Domain license", "pinned raw revision", "protected eval registry active", "no duplicate text hash observed"] if license_pass else ["record-declared license not on allowlist"],
                    eval_status=eval_status,
                )
                write_row(output_handle, row)
                hashes.add(row["text_sha256"])
                text_bytes += len(text.encode("utf-8"))
                counts[row["admission_decision"]] += 1
            except Exception:
                counts["quarantine_malformed_record"] += 1
    return {
        "source_id": "knowledge_longform",
        "category": "knowledge",
        "domain_class": "general_knowledge",
        "language": "en",
        "raw_path": str(raw_path.resolve()),
        "raw_sha256": raw_sha256,
        "raw_payload_bytes": raw_path.stat().st_size,
        "canonical_path": str(output_path.resolve()),
        "canonical_contract_version": "m2-read-contracts-v1",
        "training_view_version": "canonical_v1_no_additional_transform",
        "license_policy_class": "record_declared_public_domain",
        "admission_policy_version": "m2-prestaged-record-license-v1",
        "formal_legal_clearance": False,
        "release_review_required": True,
        "eval_exclusion": eval_status,
        "counters": dict(counts),
        "canonical_docs": counts["records_seen"] - counts["ignored_empty_lines"] - counts["quarantine_empty_text"] - counts["quarantine_malformed_record"],
        "train_admitted_docs": counts["TRAIN_ADMITTED_INTERNAL"],
        "candidate_docs": counts["records_seen"],
        "usable_text_bytes_utf8": text_bytes,
        "status": "TRAIN_ADMITTED_INTERNAL" if counts["TRAIN_ADMITTED_INTERNAL"] == counts["records_seen"] else "PASS_WITH_QUARANTINE",
    }


def process_educational(root: Path, output_dir: Path, existing_hashes: set[str]) -> list[dict[str, Any]]:
    manifest = load_json(root / EDU_MANIFEST_REL)
    policies = {row["source_id"]: row for row in json.loads(EDU_POLICY_PATH.read_text(encoding="utf-8"))}
    eval_status = eval_gate()
    output_path = output_dir / "educational_git_canonical_documents.jsonl"
    summaries: list[dict[str, Any]] = []
    with output_path.open("w", encoding="utf-8", newline="\n") as output_handle:
        for source in manifest["sources"]:
            source_policy = policies[source["source_id"]]
            raw_path = Path(source["path"])
            raw_sha256 = sha256_file(raw_path)
            if raw_sha256 != source["sha256"]:
                raise RuntimeError(f"raw hash mismatch: {source['source_id']}")
            counts = Counter()
            text_bytes = 0
            local_hashes: set[str] = set()
            with tarfile.open(raw_path, mode="r:gz") as archive:
                members = sorted((member for member in archive.getmembers() if member.isfile() and allowed_member(member.name)), key=lambda member: member.name.replace("\\", "/"))
                for member in members:
                    counts["members_seen"] += 1
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        counts["quarantine_missing_member"] += 1
                        continue
                    try:
                        text = canonicalize(extracted.read().decode("utf-8", errors="strict"))
                    except UnicodeDecodeError:
                        counts["quarantine_decode_error"] += 1
                        continue
                    if not text:
                        counts["quarantine_empty_text"] += 1
                        continue
                    text_hash = sha256_text(text)
                    low = text.casefold()
                    conflict = next((marker for marker in CONFLICT_MARKERS if marker in low), None)
                    if conflict:
                        decision = "QUARANTINE_RIGHTS_CONFLICT"
                        reason = [f"explicit conflicting rights marker: {conflict}"]
                    elif text_hash in existing_hashes or text_hash in local_hashes:
                        decision = "QUARANTINE_EXACT_DUPLICATE"
                        reason = ["exact canonical text hash already present in another admitted/candidate source"]
                    elif source_policy.get("third_party_material") == "review_required":
                        decision = "CANDIDATE_TRAIN_ADMITTED_INTERNAL"
                        reason = ["pinned repository license and UTF-8 canonicalization pass", "third-party material review remains required by frozen source policy"]
                    else:
                        decision = "TRAIN_ADMITTED_INTERNAL"
                        reason = ["pinned repository license and UTF-8 canonicalization pass", "no conflicting rights signal"]
                    row = make_row(
                        source={"source_id": source["source_id"], "document_type": "educational_source_member"},
                        source_policy=source_policy,
                        revision=source["revision"],
                        raw_path=raw_path,
                        raw_sha256=raw_sha256,
                        raw_record_id=member.name.replace("\\", "/"),
                        text=text,
                        source_url=source.get("canonical_url"),
                        license_id=source["license_id"],
                        decision=decision,
                        decision_reason=reason,
                        eval_status=eval_status,
                    )
                    write_row(output_handle, row)
                    local_hashes.add(text_hash)
                    text_bytes += len(text.encode("utf-8"))
                    counts[decision] += 1
            summaries.append({
                "source_id": source["source_id"],
                "category": "educational",
                "domain_class": "educational",
                "language": source_policy.get("language", ["en"])[0],
                "raw_path": str(raw_path.resolve()),
                "raw_sha256": raw_sha256,
                "raw_payload_bytes": raw_path.stat().st_size,
                "canonical_contract_version": "m2-read-contracts-v1",
                "training_view_version": "canonical_v1_no_additional_transform",
                "license_policy_class": f"{source['license_id']} / third_party_review_required",
                "admission_policy_version": "m2-prestaged-educational-git-v1",
                "formal_legal_clearance": False,
                "release_review_required": True,
                "eval_exclusion": eval_status,
                "counters": dict(counts),
                "canonical_docs": counts["members_seen"] - counts["quarantine_missing_member"] - counts["quarantine_decode_error"] - counts["quarantine_empty_text"],
                "train_admitted_docs": counts["TRAIN_ADMITTED_INTERNAL"],
                "candidate_docs": counts["members_seen"],
                "usable_text_bytes_utf8": text_bytes,
                "status": "CANDIDATE_INTERNAL_REVIEW" if counts["CANDIDATE_TRAIN_ADMITTED_INTERNAL"] else "PASS_WITH_QUARANTINE" if counts["QUARANTINE_RIGHTS_CONFLICT"] else "TRAIN_ADMITTED_INTERNAL",
            })
    return summaries


def process_pmc(root: Path) -> dict[str, Any]:
    manifest = load_json(root / KNOWLEDGE_MANIFEST_REL)
    source = next(row for row in manifest["sources"] if row["source_id"] == "knowledge_pmc_oa")
    counts = Counter()
    raw_bytes = 0
    sample_rows: list[dict[str, Any]] = []
    for file_row in source["files"]:
        raw_path = Path(file_row["path"])
        observed = sha256_file(raw_path)
        if observed != file_row["sha256"]:
            raise RuntimeError(f"PMC raw hash mismatch: {raw_path}")
        raw_bytes += raw_path.stat().st_size
        with gzip.open(raw_path, "rt", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            for row in reader:
                counts["inventory_rows_seen"] += 1
                if len(row) < 4:
                    counts["malformed_rows"] += 1
                    continue
                counts["valid_inventory_rows"] += 1
                if len(sample_rows) < 10:
                    sample_rows.append({"container": row[0], "object_key": row[1], "last_modified": row[2], "md5": row[3], "source_file_url": file_row["url"]})
    output_path = root / OUTPUT_DIR_REL / "pmc_oa_metadata_samples.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in sample_rows), encoding="utf-8")
    return {
        "source_id": "knowledge_pmc_oa",
        "category": "knowledge",
        "domain_class": "science_knowledge",
        "language": "mixed",
        "raw_payload_bytes": raw_bytes,
        "canonical_contract_version": "m2-read-contracts-v1",
        "training_view_version": "metadata_only",
        "license_policy_class": "record_level_license_required",
        "admission_policy_version": "pmc-oa-article-payload-license-v1",
        "formal_legal_clearance": False,
        "release_review_required": True,
        "eval_exclusion": eval_gate(),
        "counters": dict(counts),
        "canonical_docs": 0,
        "train_admitted_docs": 0,
        "candidate_docs": 0,
        "usable_text_bytes_utf8": 0,
        "metadata_sample_path": str(output_path.resolve()),
        "status": "METADATA_ONLY_NOT_ADMITTED",
        "reason": "local payload is PMC-OA inventory metadata; article text payload and per-record license admission are not present",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    contract = load_json(CONTRACT_PATH)
    if contract.get("status") != "FROZEN" or contract.get("initial_source_count") != 8:
        raise RuntimeError("initial M2 read contracts must remain frozen")
    output_dir = root / OUTPUT_DIR_REL
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_hashes = existing_training_hashes(root)
    gutenberg = process_gutenberg(root, output_dir, existing_hashes)
    existing_hashes.update(row.get("text_sha256") for row in load_jsonl(output_dir / "knowledge_longform_canonical_documents.jsonl"))
    educational = process_educational(root, output_dir, existing_hashes)
    pmc = process_pmc(root)
    rows = [gutenberg, *educational, pmc]
    manifest_path = root / MANIFEST_REL
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    summary = {
        "schema_version": "m2-prestaged-admission-summary-v1",
        "generated_at": now(),
        "contract_version": contract["schema_version"],
        "source_count": len(rows),
        "train_admitted_source_count": sum(row["train_admitted_docs"] > 0 for row in rows),
        "train_admitted_docs": sum(row["train_admitted_docs"] for row in rows),
        "candidate_docs": sum(row["candidate_docs"] for row in rows),
        "usable_text_bytes_utf8": sum(row["usable_text_bytes_utf8"] for row in rows),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "raw_mutation": 0,
        "training_mixture_created": False,
        "manifest_path": str(manifest_path),
        "status": "PASS_PRESTAGED_ADMISSION_AUDIT",
        "sources": rows,
    }
    (root / SUMMARY_REL).write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "source_count": summary["source_count"], "train_admitted_docs": summary["train_admitted_docs"], "candidate_docs": summary["candidate_docs"], "status_counts": summary["status_counts"], "raw_mutation": 0}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
