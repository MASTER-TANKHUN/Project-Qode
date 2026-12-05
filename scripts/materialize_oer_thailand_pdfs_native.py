"""Materialize pinned OER PDFs using native text extraction only."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pdfplumber


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "configs" / "m2_oer_thailand_pdf_read_contract_v1.json"
ACQUISITION_REL = Path("manifests/oer_thailand_pdf_acquisition_manifest.jsonl")
OUTPUT_REL = Path("metadata/thai_educational_probe/oer_thailand_pdf_native_documents.jsonl")
REPORT_REL = Path("metadata/thai_educational_probe/oer_thailand_pdf_native_materialization_report.json")
GOLDEN_PATH = REPO_ROOT / "configs" / "m2_oer_thailand_pdf_goldens_v1.json"
PARSER_VERSION = f"pdfplumber-{importlib.metadata.version('pdfplumber')}"


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def canonicalize(text: str | None) -> str:
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return "\n".join(line.rstrip() for line in normalized.split("\n")).strip()


def provenance_hash(row: dict[str, Any]) -> str:
    value = {
        "source_id": row["source_id"],
        "item_id": row["source_item_id"],
        "raw_sha256": row["provenance"]["raw_sha256"],
        "page_number": row["page_number"],
        "license_identifier": row["provenance"]["license_identifier"],
        "payload_url": row["provenance"]["payload_url"],
    }
    return sha256_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    if contract.get("status") != "FROZEN" or contract.get("scope", {}).get("ocr_enabled") is not False:
        raise RuntimeError("OER PDF contract must be frozen with OCR disabled")
    acquisition = load_jsonl(root / ACQUISITION_REL)
    if len(acquisition) != len(contract["scope"]["item_ids"]):
        raise RuntimeError("bounded acquisition does not contain both pinned PDF items")

    output_path = root / OUTPUT_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)
    documents: list[dict[str, Any]] = []
    per_item: dict[str, dict[str, Any]] = {}
    raw_mutation = 0
    for item in acquisition:
        item_id = item["item_id"]
        raw_path = Path(item["raw_path"])
        observed_raw_sha256 = sha256_file(raw_path)
        if observed_raw_sha256 != item["raw_sha256"]:
            raw_mutation += 1
            raise RuntimeError(f"raw mutation detected: {raw_path}")
        item_doc_hashes: list[str] = []
        item_provenance_hashes: list[str] = []
        nonempty_pages = 0
        empty_pages = 0
        with pdfplumber.open(raw_path) as pdf:
            page_count = len(pdf.pages)
            for page_number, page in enumerate(pdf.pages, start=1):
                text = canonicalize(page.extract_text(x_tolerance=1, y_tolerance=3))
                if not text:
                    empty_pages += 1
                    continue
                nonempty_pages += 1
                document_id = sha256_bytes(f"thai-oer-learn-in|{item_id}|page|{page_number}".encode("utf-8"))
                row = {
                    "schema_version": "m2-oer-thailand-pdf-native-document-v1",
                    "document_id": document_id,
                    "source_id": "thai-oer-learn-in",
                    "source_item_id": item_id,
                    "page_number": page_number,
                    "page_count": page_count,
                    "text": text,
                    "text_sha256": sha256_bytes(text.encode("utf-8")),
                    "metadata": {
                        "title": item.get("title"),
                        "detail_url": item.get("detail_url"),
                        "owner_urls": item.get("owner_urls", []),
                        "native_text_chars": len(text),
                        "native_text_bytes_utf8": len(text.encode("utf-8")),
                        "parser_version": PARSER_VERSION,
                        "contract_version": contract["contract_version"],
                    },
                    "provenance": {
                        "source_id": "thai-oer-learn-in",
                        "source_item_id": item_id,
                        "source_url": item.get("detail_url"),
                        "payload_url": item.get("final_payload_url") or item.get("payload_url"),
                        "owner_urls": item.get("owner_urls", []),
                        "license_identifier": item.get("license_identifier", "UNKNOWN"),
                        "license_evidence_urls": item.get("license_urls", []),
                        "license_evidence_sha256": item.get("license_evidence_sha256"),
                        "raw_path": str(raw_path.resolve()),
                        "raw_sha256": item["raw_sha256"],
                        "page_number": page_number,
                        "page_count": page_count,
                        "contract_version": contract["contract_version"],
                        "parser_version": PARSER_VERSION,
                        "ocr_performed": False,
                    },
                }
                row["provenance_sha256"] = provenance_hash(row)
                documents.append(row)
                item_doc_hashes.append(row["text_sha256"])
                item_provenance_hashes.append(row["provenance_sha256"])
        per_item[item_id] = {
            "raw_sha256": item["raw_sha256"],
            "page_count": page_count,
            "nonempty_native_text_page_count": nonempty_pages,
            "empty_page_count": empty_pages,
            "document_text_sha256": item_doc_hashes,
            "provenance_sha256": item_provenance_hashes,
            "usable_text_bytes_utf8": sum(len(row["text"].encode("utf-8")) for row in documents if row["source_item_id"] == item_id),
        }

    output_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in documents), encoding="utf-8")
    output_sha256 = sha256_file(output_path)
    golden_status = "PENDING_BASELINE"
    golden_mismatches: list[str] = []
    if GOLDEN_PATH.exists():
        golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
        if golden.get("contract_version") != contract["contract_version"]:
            golden_mismatches.append("contract_version")
        for item_id, expected in golden.get("items", {}).items():
            observed = per_item.get(item_id)
            if observed is None:
                golden_mismatches.append(f"missing_item:{item_id}")
                continue
            for field in ("raw_sha256", "page_count", "nonempty_native_text_page_count", "document_text_sha256", "provenance_sha256"):
                if observed.get(field) != expected.get(field):
                    golden_mismatches.append(f"{item_id}:{field}")
        golden_status = "PASS" if not golden_mismatches else "FAIL"

    report = {
        "schema_version": "m2-oer-thailand-pdf-native-materialization-report-v1",
        "generated_at": now(),
        "status": "PASS" if golden_status == "PASS" and raw_mutation == 0 else "PASS_NATIVE_TEXT_GOLDEN_PENDING" if golden_status == "PENDING_BASELINE" and raw_mutation == 0 else "FAIL",
        "contract_path": str(CONTRACT_PATH.resolve()),
        "contract_version": contract["contract_version"],
        "parser_version": PARSER_VERSION,
        "ocr_enabled": False,
        "ocr_performed": False,
        "document_unit": contract["identity"]["canonical_document_unit"],
        "documents": len(documents),
        "per_item": per_item,
        "raw_mutation": raw_mutation,
        "output_path": str(output_path),
        "output_sha256": output_sha256,
        "golden_status": golden_status,
        "golden_mismatches": golden_mismatches,
        "training_mixture_created": False,
        "training_admission": "not_granted_by_materialization_alone",
    }
    (root / REPORT_REL).write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
