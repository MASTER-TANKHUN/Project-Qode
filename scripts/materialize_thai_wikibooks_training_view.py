"""Materialize a deterministic, media-safe candidate view from frozen pages.

The canonical JSONL is never edited.  This artifact is a derived candidate
view for contract/golden testing only; it is not a training mixture and does
not grant formal training admission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
REPO_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_REL = Path("metadata/thai_educational_probe/thai_wikibooks_canonical_documents.jsonl")
AUDIT_REL = Path("metadata/thai_educational_probe/thai_wikibooks_rights_audit.jsonl")
CONTRACT_REL = Path("configs/m2_thai_wikibooks_training_view_contract_v1.json")
OUTPUT_REL = Path("metadata/thai_educational_probe/thai_wikibooks_training_view_candidates.jsonl")
REPORT_REL = Path("metadata/thai_educational_probe/thai_wikibooks_training_view_report.json")
GOLDEN_REL = Path("contracts/thai_wikibooks_training_view_goldens_v1.json")

TRANSFORM_ID = "thai-wikibooks-text-view-media-safe-v1"
THAI_RE = re.compile(r"[\u0e00-\u0e7f]")
GALLERY_RE = re.compile(r"<gallery\b[^>]*>.*?</gallery\s*>", re.I | re.S)
FILE_LINK_RE = re.compile(r"\[\[\s*(?:ไฟล์|file|image)\s*:[^\]]+\]\]", re.I)


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def transform_text(text: str) -> tuple[str, int, int]:
    gallery_count = len(GALLERY_RE.findall(text))
    text = GALLERY_RE.sub("<MEDIA_GALLERY_OMITTED>", text)
    file_count = len(FILE_LINK_RE.findall(text))
    text = FILE_LINK_RE.sub("<MEDIA_OMITTED>", text)
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = "\n".join(line.rstrip() for line in text.split("\n")).strip()
    return text, file_count, gallery_count


def derived_id(canonical_id: str, transformed_sha256: str) -> str:
    material = "\x00".join((TRANSFORM_ID, canonical_id, transformed_sha256)).encode("utf-8")
    return hashlib.sha256(material).hexdigest()[:32]


def read_contract() -> tuple[dict, str]:
    path = REPO_ROOT / CONTRACT_REL
    contract_bytes = path.read_bytes()
    contract = json.loads(contract_bytes.decode("utf-8"))
    if contract.get("status") != "FROZEN":
        raise RuntimeError("training-view contract is not FROZEN")
    return contract, sha256_bytes(contract_bytes)


def build(root: Path, write_goldens: bool = False) -> dict:
    canonical_path = root / CANONICAL_REL
    audit_path = root / AUDIT_REL
    output_path = root / OUTPUT_REL
    report_path = root / REPORT_REL
    golden_path = root / GOLDEN_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)
    golden_path.parent.mkdir(parents=True, exist_ok=True)

    contract, contract_sha256 = read_contract()
    canonical = load_jsonl(canonical_path)
    audits = {row["canonical_document_id"]: row for row in load_jsonl(audit_path)}
    if len(canonical) != len(audits):
        raise RuntimeError(f"canonical/audit row mismatch: {len(canonical)} != {len(audits)}")

    rows: list[dict] = []
    excluded = {"rights": 0, "non_thai": 0}
    media_pages = 0
    file_links_replaced = 0
    gallery_blocks_replaced = 0
    for doc in sorted(canonical, key=lambda row: row["metadata"]["title"]):
        audit = audits[doc["document_id"]]
        if audit["admission_status"] != "AUTO_RIGHTS_PASS":
            excluded["rights"] += 1
            continue
        if audit["language_view"] != "THAI_TEXT_VIEW":
            excluded["non_thai"] += 1
            continue
        text, file_count, gallery_count = transform_text(doc["text"])
        if file_count or gallery_count:
            media_pages += 1
        file_links_replaced += file_count
        gallery_blocks_replaced += gallery_count
        text_sha256 = sha256_text(text)
        row = {
            "schema_version": "m2-thai-wikibooks-training-view-candidate-v1",
            "document_id": derived_id(doc["document_id"], text_sha256),
            "canonical_document_id": doc["document_id"],
            "document_type": "thai_educational_wikibook_training_view_candidate",
            "metadata": doc["metadata"],
            "rights_status": "AUTO_RIGHTS_PASS",
            "training_admitted": False,
            "text": text,
            "text_sha256": text_sha256,
            "provenance": {
                "source_id": doc["provenance"]["source_id"],
                "source_revision": doc["provenance"]["source_revision"],
                "page_id": doc["provenance"]["page_id"],
                "revision_id": doc["provenance"]["revision_id"],
                "timestamp": doc["provenance"]["timestamp"],
                "source_url": doc["provenance"]["source_url"],
                "raw_path": doc["provenance"]["raw_path"],
                "raw_sha256": doc["provenance"]["raw_sha256"],
                "license_identifier": audit["attribution"]["license_identifier"],
                "license_url": audit["attribution"]["license_url"],
                "license_evidence_url": audit["attribution"]["license_evidence_url"],
                "required_notice": audit["attribution"]["required_notice"],
                "canonical_document_id": doc["document_id"],
                "canonical_text_sha256": doc["text_sha256"],
                "transform_id": TRANSFORM_ID,
                "transform_contract_sha256": contract_sha256,
                "media_reference_observed": audit["media_reference_observed"],
                "file_links_replaced": file_count,
                "gallery_blocks_replaced": gallery_count,
            },
        }
        rows.append(row)

    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    golden_status = "NOT_RUN"
    if write_goldens:
        goldens = {
            "schema_version": "m2-thai-wikibooks-training-view-goldens-v1",
            "transform_id": TRANSFORM_ID,
            "transform_contract_sha256": contract_sha256,
            "samples": [
                {
                    "canonical_document_id": row["canonical_document_id"],
                    "title": row["metadata"]["title"],
                    "derived_document_id": row["document_id"],
                    "transformed_text_sha256": row["text_sha256"],
                    "file_links_replaced": row["provenance"]["file_links_replaced"],
                    "gallery_blocks_replaced": row["provenance"]["gallery_blocks_replaced"],
                }
                for row in rows[:3]
            ],
        }
        golden_path.write_text(json.dumps(goldens, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        golden_status = "WRITTEN"
    elif golden_path.exists():
        goldens = json.loads(golden_path.read_text(encoding="utf-8"))
        by_id = {row["canonical_document_id"]: row for row in rows}
        errors: list[str] = []
        if goldens.get("transform_id") != TRANSFORM_ID:
            errors.append("transform_id mismatch")
        if goldens.get("transform_contract_sha256") != contract_sha256:
            errors.append("transform contract hash mismatch")
        for sample in goldens.get("samples", []):
            row = by_id.get(sample["canonical_document_id"])
            if row is None:
                errors.append(f"golden sample excluded: {sample['canonical_document_id']}")
                continue
            for key, row_key in (("derived_document_id", "document_id"), ("transformed_text_sha256", "text_sha256")):
                if row[row_key] != sample[key]:
                    errors.append(f"{sample['canonical_document_id']}: {key} mismatch")
        golden_status = "PASS" if not errors else "FAIL"
        if errors:
            raise RuntimeError("training-view golden verification failed: " + "; ".join(errors))

    report = {
        "schema_version": "m2-thai-wikibooks-training-view-report-v1",
        "generated_at": now(),
        "status": "PASS" if golden_status in {"PASS", "WRITTEN"} else "IN_PROGRESS",
        "source_id": "thai-wikibooks",
        "transform_id": TRANSFORM_ID,
        "transform_contract": str(REPO_ROOT / CONTRACT_REL),
        "transform_contract_sha256": contract_sha256,
        "input_canonical_documents": len(canonical),
        "input_canonical_sha256": sha256_bytes(canonical_path.read_bytes()),
        "output_candidate_documents": len(rows),
        "excluded": excluded,
        "media": {
            "pages_with_media_replacements": media_pages,
            "file_links_replaced": file_links_replaced,
            "gallery_blocks_replaced": gallery_blocks_replaced,
            "media_payloads_fetched": 0,
        },
        "output_path": str(output_path),
        "output_sha256": sha256_bytes(output_path.read_bytes()),
        "golden_path": str(golden_path),
        "golden_status": golden_status,
        "formal_training_admission": {"TRAIN_ADMITTED": 0, "status": "NOT_YET"},
        "training_mixture_created": False,
        "raw_mutation": 0,
        "status_note": "derived candidate view only; canonical documents remain unchanged",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--write-goldens", action="store_true")
    args = parser.parse_args()
    report = build(args.output_root.resolve(), write_goldens=args.write_goldens)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
