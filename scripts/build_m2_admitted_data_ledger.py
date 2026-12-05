"""Build the source-level admitted/candidate data ledger, separate from mixture design."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
REPO_ROOT = Path(__file__).resolve().parents[1]
WIKI_ADMISSION_REL = Path("manifests/thai_wikibooks_internal_admission_manifest.jsonl")
WIKI_DECISIONS_REL = Path("manifests/thai_wikibooks_admission_decisions.jsonl")
WIKI_VIEW_REL = Path("metadata/thai_educational_probe/thai_wikibooks_training_view_candidates.jsonl")
WIKI_RAW = Path(r"D:\PQode\M2Data\raw\thai\thai-wikibooks\snapshot-20260801\thwikibooks-20260801-pages-articles.xml.bz2")
OER_ADMISSION_REL = Path("manifests/oer_thailand_pdf_admission_manifest.jsonl")
OER_DOCUMENT_REL = Path("metadata/thai_educational_probe/oer_thailand_pdf_native_documents.jsonl")
OER_ACQUISITION_REL = Path("manifests/oer_thailand_pdf_acquisition_manifest.jsonl")
PRESTAGED_REL = Path("manifests/prestaged_admission_manifest.jsonl")
CODE_REL = Path("manifests/m2_code_codenet_admission_report.json")
OUTPUT_REL = Path("manifests/m2_admitted_data_ledger.jsonl")
SUMMARY_REL = Path("manifests/m2_admitted_data_ledger_summary.json")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()

    wiki_admission = load_jsonl(root / WIKI_ADMISSION_REL)
    wiki_decisions = [row for row in load_jsonl(root / WIKI_DECISIONS_REL) if row.get("admission_decision") == "TRAIN_ADMITTED_INTERNAL"]
    wiki_admitted_ids = {row["document_id"] for row in wiki_decisions}
    wiki_view = [row for row in load_jsonl(root / WIKI_VIEW_REL) if row.get("document_id") in wiki_admitted_ids]
    wiki_usable_bytes = sum(len(row.get("text", "").encode("utf-8")) for row in wiki_view)
    wiki_raw_sha256 = sha256_file(WIKI_RAW)

    rows: list[dict[str, Any]] = [{
        "schema_version": "m2-admitted-data-ledger-row-v1",
        "source_id": "thai-wikibooks",
        "source_scope": "source_level",
        "admission_status": "TRAIN_ADMITTED_INTERNAL",
        "train_admitted_docs": len(wiki_admission),
        "candidate_docs": len(wiki_admission),
        "usable_text_bytes_utf8": wiki_usable_bytes,
        "raw_payload_bytes": WIKI_RAW.stat().st_size,
        "raw_sha256": wiki_raw_sha256,
        "language": "th",
        "domain": "educational/open-textbook",
        "domain_class": "educational",
        "quality_tier": "bounded_native_text_v1",
        "license_policy_class": "CC-BY-SA-4.0 / EVIDENCE_LIMITED_INTERNAL_TRAINING",
        "canonical_contract_version": "m2-thai-wikibooks-read-contract-v1",
        "training_view_version": "thai-wikibooks-text-view-media-safe-v1",
        "admission_policy_version": "m2-thai-wikibooks-rights-policy-v1",
        "formal_legal_clearance": False,
        "release_review_required": True,
        "training_mixture_created": False,
    }]

    oer_admission = load_jsonl(root / OER_ADMISSION_REL)
    oer_documents = load_jsonl(root / OER_DOCUMENT_REL)
    oer_acquisition = {row["item_id"]: row for row in load_jsonl(root / OER_ACQUISITION_REL)}
    for admission in oer_admission:
        item_id = admission["source_item_id"]
        documents = [row for row in oer_documents if row.get("source_item_id") == item_id]
        raw = oer_acquisition[item_id]
        rows.append({
            "schema_version": "m2-admitted-data-ledger-row-v1",
            "source_id": f"thai-oer-learn-in:item-{item_id}",
            "source_scope": "item_level_license",
            "admission_status": admission["admission_decision"],
            "train_admitted_docs": len(documents) if admission["admission_decision"] == "TRAIN_ADMITTED_INTERNAL" else 0,
            "candidate_docs": len(documents),
            "usable_text_bytes_utf8": sum(len(row.get("text", "").encode("utf-8")) for row in documents),
            "raw_payload_bytes": raw["payload_bytes"],
            "raw_sha256": raw["raw_sha256"],
            "language": "th",
            "domain": "educational/open-resource",
            "domain_class": "educational",
            "quality_tier": "bounded_native_pdf_text_v1",
            "license_policy_class": f"{admission['license_identifier']} / item_level_internal_policy",
            "canonical_contract_version": admission["contract_version"],
            "training_view_version": "oer-thailand-pdf-native-text-v1",
            "admission_policy_version": admission.get("policy_version", "m2-oer-thailand-item-license-policy-v1"),
            "formal_legal_clearance": admission["formal_legal_clearance"],
            "release_review_required": admission["release_license_impact_unresolved"],
            "training_mixture_created": admission["training_mixture_created"],
        })

    prestaged_path = root / PRESTAGED_REL
    if prestaged_path.exists():
        for source in load_jsonl(prestaged_path):
            rows.append({
                "schema_version": "m2-admitted-data-ledger-row-v1",
                "source_id": source["source_id"],
                "source_scope": "source_level" if source["source_id"] != "knowledge_pmc_oa" else "metadata_only",
                "admission_status": source["status"],
                "train_admitted_docs": source.get("train_admitted_docs", 0),
                "candidate_docs": source.get("candidate_docs", 0),
                "usable_text_bytes_utf8": source.get("usable_text_bytes_utf8", 0),
                "raw_payload_bytes": source.get("raw_payload_bytes", 0),
                "raw_sha256": source.get("raw_sha256"),
                "language": source.get("language"),
                "domain": source.get("domain_class", source.get("category", "unknown")),
                "domain_class": source.get("domain_class", "unknown"),
                "quality_tier": "prestaged_canonical_v1",
                "license_policy_class": source.get("license_policy_class"),
                "canonical_contract_version": source.get("canonical_contract_version"),
                "training_view_version": source.get("training_view_version"),
                "admission_policy_version": source.get("admission_policy_version"),
                "formal_legal_clearance": source.get("formal_legal_clearance", False),
                "release_review_required": source.get("release_review_required", True),
                "training_mixture_created": False,
                "eval_exclusion_status": (source.get("eval_exclusion") or {}).get("status"),
            })

    code_path = root / CODE_REL
    if code_path.exists():
        code = json.loads(code_path.read_text(encoding="utf-8"))
        rows.append({
            "schema_version": "m2-admitted-data-ledger-row-v1",
            "source_id": code["source_id"],
            "source_scope": "source_level",
            "admission_status": code["status"],
            "train_admitted_docs": code.get("train_admitted_docs", 0),
            "candidate_docs": 0,
            "usable_text_bytes_utf8": code.get("usable_text_bytes_utf8", 0),
            "raw_payload_bytes": code.get("archive_bytes", 0),
            "raw_sha256": code.get("archive_sha256"),
            "language": "mixed",
            "domain": "code",
            "domain_class": "code",
            "quality_tier": "verified_archive_manifest_only",
            "license_policy_class": f"{code.get('dataset_license')} / dataset_exception",
            "canonical_contract_version": "m17-code-codenet-manifest-v1",
            "training_view_version": "not_materialized_holdout_blocked",
            "admission_policy_version": "m2-code-codenet-problem-holdout-gate-v1",
            "formal_legal_clearance": False,
            "release_review_required": True,
            "training_mixture_created": False,
            "eval_exclusion_status": "BLOCKED_PROTECTED_EVAL_HOLDOUT_UNRESOLVED",
        })

    output_path = root / OUTPUT_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    summary = {
        "schema_version": "m2-admitted-data-ledger-summary-v1",
        "generated_at": now(),
        "rows": len(rows),
        "admitted_source_count": sum(row["train_admitted_docs"] > 0 for row in rows),
        "total_train_admitted_docs": sum(row["train_admitted_docs"] for row in rows),
        "total_candidate_docs": sum(row["candidate_docs"] for row in rows),
        "total_usable_text_bytes_utf8": sum(row["usable_text_bytes_utf8"] for row in rows),
        "admitted_usable_text_bytes_utf8": sum(row["usable_text_bytes_utf8"] for row in rows if row["train_admitted_docs"] > 0),
        "training_mixture_created": False,
        "release_review_required": True,
        "status": "PASS_SOURCE_LEVEL_LEDGER",
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
    }
    (root / SUMMARY_REL).write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
