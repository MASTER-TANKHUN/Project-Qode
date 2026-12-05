"""Create a conservative OER PDF admission layer above the frozen PDF contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "configs" / "m2_oer_thailand_pdf_read_contract_v1.json"
POLICY_PATH = REPO_ROOT / "configs" / "m2_oer_thailand_item_policy_v1.json"
ACQUISITION_REL = Path("manifests/oer_thailand_pdf_acquisition_manifest.jsonl")
DOCUMENT_REL = Path("metadata/thai_educational_probe/oer_thailand_pdf_native_documents.jsonl")
REPORT_REL = Path("metadata/thai_educational_probe/oer_thailand_pdf_native_materialization_report.json")
OUTPUT_REL = Path("manifests/oer_thailand_pdf_admission_manifest.jsonl")
SUMMARY_REL = Path("manifests/oer_thailand_pdf_admission_summary.json")
DISCOVERY_REL = Path("manifests/oer_thailand_text_bearing_metadata_candidates.jsonl")
STATUS_LEDGER_REL = Path("manifests/oer_thailand_item_status_ledger.jsonl")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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
    contract = load_json(CONTRACT_PATH)
    policy = load_json(POLICY_PATH)
    if policy.get("status") != "FROZEN" or policy.get("scope") != "item_level_only":
        raise RuntimeError("OER item-level policy must be frozen and item-scoped")
    acquisition = {row["item_id"]: row for row in load_jsonl(root / ACQUISITION_REL)}
    materialization = load_json(root / REPORT_REL)
    documents = load_jsonl(root / DOCUMENT_REL)
    docs_by_item: dict[str, list[dict[str, Any]]] = {}
    for document in documents:
        docs_by_item.setdefault(document["source_item_id"], []).append(document)
    if materialization.get("status") != "PASS" or materialization.get("golden_status") != "PASS" or materialization.get("raw_mutation") != 0:
        raise RuntimeError("OER PDF materialization must be PASS with golden and zero raw mutation before admission evaluation")

    rows: list[dict[str, Any]] = []
    counts = {
        "ITEMS_TOTAL": 0,
        "TRAIN_ADMITTED_INTERNAL": 0,
        "QUARANTINE_RIGHTS_UNKNOWN": 0,
        "OCR_TRACK_CANDIDATE": 0,
        "BLOCKED": 0,
        "ADMITTED_NATIVE_TEXT_DOCS": 0,
    }
    for item_id in contract["scope"]["item_ids"]:
        item = acquisition.get(item_id)
        item_docs = docs_by_item.get(item_id, [])
        counts["ITEMS_TOTAL"] += 1
        license_identifier = (item or {}).get("license_identifier", "UNKNOWN")
        license_pass = (
            item is not None
            and item.get("license_scope") == "item_level_explicit"
            and license_identifier in set(policy["approved_license_identifiers"])
        )
        owner_provenance_pass = bool(item and item.get("detail_url") and item.get("owner_urls") and item.get("license_urls"))
        payload_identity_pass = bool(item and item.get("raw_sha256") and item.get("raw_path") and item.get("final_payload_url") and item.get("payload_bytes", 0) > 0)
        materialization_pass = bool(item_docs) and materialization.get("status") == "PASS" and materialization.get("golden_status") == "PASS" and materialization.get("raw_mutation") == 0
        conflicting_rights_signal = bool((item or {}).get("conflicting_rights_signal", False))
        if not item or not license_pass:
            decision = "QUARANTINE_RIGHTS_UNKNOWN"
            reason = ["item-level explicit allowlisted license evidence is missing or not recognized"]
            counts["QUARANTINE_RIGHTS_UNKNOWN"] += 1
        elif not owner_provenance_pass:
            decision = "BLOCKED_PROVENANCE_INCOMPLETE"
            reason = ["owner or item provenance evidence is incomplete"]
            counts["BLOCKED"] += 1
        elif not payload_identity_pass:
            decision = "BLOCKED_PAYLOAD_IDENTITY_INCOMPLETE"
            reason = ["payload URL, raw hash, or bounded payload size is missing"]
            counts["BLOCKED"] += 1
        elif conflicting_rights_signal:
            decision = "QUARANTINE_RIGHTS_CONFLICT"
            reason = ["conflicting rights signal is present"]
            counts["QUARANTINE_RIGHTS_UNKNOWN"] += 1
        elif not materialization_pass:
            decision = "OCR_TRACK_CANDIDATE"
            reason = ["no usable native text pages; OCR is disabled by frozen contract"]
            counts["OCR_TRACK_CANDIDATE"] += 1
        else:
            decision = "TRAIN_ADMITTED_INTERNAL"
            reason = [
                "item-level explicit CC license evidence present",
                "bounded PDF payload identity verified",
                "owner and item provenance retained",
                "native text materialization golden PASS",
                "no conflicting rights signal",
                "item-level policy pass; portal-wide admission is not implied",
            ]
            counts["TRAIN_ADMITTED_INTERNAL"] += 1
            counts["ADMITTED_NATIVE_TEXT_DOCS"] += len(item_docs)
        rows.append({
            "schema_version": "m2-oer-thailand-pdf-admission-v1",
            "source_id": "thai-oer-learn-in",
            "source_item_id": item_id,
            "document_ids": [document["document_id"] for document in item_docs],
            "canonical_hashes": [document["text_sha256"] for document in item_docs],
            "raw_sha256": (item or {}).get("raw_sha256"),
            "license_identifier": license_identifier,
            "license_evidence_urls": (item or {}).get("license_urls", []),
            "owner_urls": (item or {}).get("owner_urls", []),
            "contract_version": contract["contract_version"],
            "policy_version": policy["policy_version"],
            "materialization_report": str((root / REPORT_REL).resolve()),
            "admission_decision": decision,
            "decision_reason": reason,
            "policy_mode": "EVIDENCE_LIMITED_INTERNAL_TRAINING_ITEM_LEVEL",
            "formal_legal_clearance": False,
            "release_license_impact_unresolved": True,
            "training_mixture_created": False,
        })

    output_path = root / OUTPUT_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    admitted_by_item = {row["source_item_id"]: row for row in rows}
    status_rows: list[dict[str, Any]] = [{
        "schema_version": "m2-oer-thailand-item-status-ledger-v1",
        "source_id": "thai-oer-learn-in",
        "scope": "portal",
        "status": "DISCOVERY_ACTIVE",
        "admission_decision": "NOT_ADMITTED_PORTAL_SCOPE",
        "policy_version": policy["policy_version"],
        "reason": "portal-wide approval is forbidden; every item must pass item-level policy independently",
    }]
    discovery_path = root / DISCOVERY_REL
    if discovery_path.exists():
        for candidate in load_jsonl(discovery_path):
            item_id = candidate.get("item_id")
            admitted_row = admitted_by_item.get(item_id)
            if admitted_row:
                status = admitted_row["admission_decision"]
                reason = admitted_row["decision_reason"]
            else:
                status = "NOT_ADMITTED"
                reason = [f"bounded discovery status: {candidate.get('admission_status', 'unknown')}", "no item-level admission generated"]
            status_rows.append({
                "schema_version": "m2-oer-thailand-item-status-ledger-v1",
                "source_id": "thai-oer-learn-in",
                "scope": "item",
                "item_id": item_id,
                "detail_url": candidate.get("detail_url"),
                "status": status,
                "admission_decision": status,
                "policy_version": policy["policy_version"],
                "reason": reason,
            })
    status_ledger_path = root / STATUS_LEDGER_REL
    status_ledger_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in status_rows), encoding="utf-8")
    summary = {
        "schema_version": "m2-oer-thailand-pdf-admission-summary-v1",
        "generated_at": now(),
        "source_id": "thai-oer-learn-in",
        "contract_version": contract["contract_version"],
        "policy_version": policy["policy_version"],
        "portal_status": policy["portal_status"],
        "status_ledger_path": str(status_ledger_path),
        "counters": counts,
        "formal_legal_clearance": False,
        "training_mixture_created": False,
        "status": "PASS_ITEM_LEVEL_INTERNAL_ADMISSION" if counts["TRAIN_ADMITTED_INTERNAL"] == counts["ITEMS_TOTAL"] else "PASS_WITH_QUARANTINE",
        "status_note": "only the two pinned items are admitted; OER Thailand portal remains discovery-only and no item-level decision is inherited by other items",
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
    }
    (root / SUMMARY_REL).write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
