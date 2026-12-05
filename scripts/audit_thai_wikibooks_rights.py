"""Audit Thai Wikibooks candidate pages for conservative training admission.

This is a downstream audit of the immutable bounded snapshot.  It does not
modify the raw dump or canonical documents and it does not create a training
corpus.  ``AUTO_RIGHTS_PASS`` means that the automatic policy found no
blocking or quarantine signal; it is not formal training admission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
CANONICAL_REL = Path("metadata/thai_educational_probe/thai_wikibooks_canonical_documents.jsonl")
AUDIT_REL = Path("metadata/thai_educational_probe/thai_wikibooks_rights_audit.jsonl")
SUMMARY_REL = Path("metadata/thai_educational_probe/thai_wikibooks_rights_summary.json")
POLICY_REL = Path("configs/m2_thai_wikibooks_rights_policy_v1.json")

SOURCE_ID = "thai-wikibooks"
SOURCE_NAME = "Thai Wikibooks"
SOURCE_REVISION = "thwikibooks-20260801"
DUMP_IDENTITY = "thwikibooks-20260801-pages-articles.xml.bz2"
RAW_SHA256 = "223d8f89ebffb8ff7e09222ee9f286eca382879a025faab7593066f278fd56a2"
BASELINE_LICENSE_ID = "CC-BY-SA-4.0"
BASELINE_LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
WIKIBOOKS_LICENSE_EVIDENCE_URL = "https://meta.wikimedia.org/wiki/Wikibooks"

THAI_RE = re.compile(r"[\u0e00-\u0e7f]")

# These are intentionally narrow.  Words such as "license", "copyright", or
# "ที่มา" can occur in ordinary instructional content and are not rights
# evidence by themselves.
BLOCKED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("explicit_noncommercial", re.compile(r"(?:cc[- _]?by[- _]?nc|non[- ]?commercial|ไม่ใช้เชิงพาณิชย์|ห้ามใช้เชิงพาณิชย์)", re.I)),
    ("explicit_no_derivatives", re.compile(r"(?:cc[- _]?by[- _]?nd|no[- ]?derivatives|ห้ามดัดแปลง|ห้ามแก้ไขดัดแปลง)", re.I)),
    ("all_rights_reserved", re.compile(r"(?:all rights reserved|สงวนลิขสิทธิ์ทั้งหมด|ห้ามทำซ้ำ|ห้ามเผยแพร่)", re.I)),
)

QUARANTINE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rights_review_template", re.compile(r"\{\{\s*(?:ตรวจลิขสิทธิ์|ลิขสิทธิ์|copyvio|copyright review|permission needed)(?=\s*(?:\||\}\}))", re.I)),
    ("media_reference", re.compile(r"\[\[\s*(?:ไฟล์|file|image)\s*:", re.I)),
    ("gallery_block", re.compile(r"<gallery\b", re.I)),
)


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def evidence_excerpt(text: str, pattern: re.Pattern[str], limit: int = 180) -> str | None:
    match = pattern.search(text)
    if not match:
        return None
    start = max(0, match.start() - 70)
    end = min(len(text), match.end() + 110)
    return re.sub(r"\s+", " ", text[start:end]).strip()[:limit]


def classify(text: str) -> tuple[str, list[dict[str, str]], list[dict[str, str]]]:
    blocked: list[dict[str, str]] = []
    quarantine: list[dict[str, str]] = []
    observations: list[dict[str, str]] = []
    for name, pattern in BLOCKED_PATTERNS:
        excerpt = evidence_excerpt(text, pattern)
        if excerpt:
            blocked.append({"rule": name, "evidence_excerpt": excerpt})
    for name, pattern in QUARANTINE_PATTERNS:
        excerpt = evidence_excerpt(text, pattern)
        if excerpt:
            # Media references are recorded for the later text-only projection,
            # but they are not themselves a page-level license exception: the
            # media object is not materialized and file namespaces are already
            # excluded by the read contract.
            if name in {"media_reference", "gallery_block"}:
                observations.append({"rule": name, "evidence_excerpt": excerpt})
            else:
                quarantine.append({"rule": name, "evidence_excerpt": excerpt})
    if blocked:
        return "AUTO_RIGHTS_BLOCKED", blocked, observations
    if quarantine:
        return "QUARANTINE_RIGHTS_UNKNOWN", quarantine, observations
    return "AUTO_RIGHTS_PASS", [], observations


def attribution(doc: dict) -> dict[str, str]:
    metadata = doc["metadata"]
    provenance = doc["provenance"]
    title = metadata["title"]
    page_url = provenance["source_url"]
    return {
        "source_name": SOURCE_NAME,
        "source_id": SOURCE_ID,
        "page_title": title,
        "page_id": str(metadata["page_id"]),
        "revision_id": str(metadata["revision_id"]),
        "revision_timestamp": str(metadata["timestamp"]),
        "page_url": page_url,
        "dump_identity": DUMP_IDENTITY,
        "raw_sha256": RAW_SHA256,
        "license_identifier": BASELINE_LICENSE_ID,
        "license_url": BASELINE_LICENSE_URL,
        "license_evidence_url": WIKIBOOKS_LICENSE_EVIDENCE_URL,
        "required_notice": f"{SOURCE_NAME} — {title} — {page_url} — {BASELINE_LICENSE_ID}; indicate material changes",
    }


def audit(root: Path) -> dict:
    canonical_path = root / CANONICAL_REL
    audit_path = root / AUDIT_REL
    summary_path = root / SUMMARY_REL
    policy_path = Path(__file__).resolve().parents[1] / POLICY_REL
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    counters = {"TOTAL_CANONICAL_DOCS": 0, "AUTO_RIGHTS_PASS": 0, "QUARANTINE_RIGHTS_UNKNOWN": 0, "AUTO_RIGHTS_BLOCKED": 0}
    thai_counters = {"TOTAL_THAI_TEXT_DOCS": 0, "AUTO_RIGHTS_PASS": 0, "QUARANTINE_RIGHTS_UNKNOWN": 0, "AUTO_RIGHTS_BLOCKED": 0}
    document_hashes: list[str] = []

    with canonical_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            doc = json.loads(line)
            status, evidence, observations = classify(doc.get("text", ""))
            is_thai_text = bool(THAI_RE.search(doc.get("text", "")))
            counters["TOTAL_CANONICAL_DOCS"] += 1
            counters[status] += 1
            if is_thai_text:
                thai_counters["TOTAL_THAI_TEXT_DOCS"] += 1
                thai_counters[status] += 1
            row = {
                "schema_version": "m2-thai-wikibooks-rights-audit-v1",
                "canonical_document_id": doc["document_id"],
                "line_number": line_number,
                "page_title": doc["metadata"]["title"],
                "language_view": "THAI_TEXT_VIEW" if is_thai_text else "NON_THAI_TEXT_VIEW",
                "admission_status": status,
                "automatic_rights_pass": status == "AUTO_RIGHTS_PASS",
                "training_admitted": False,
                "reasons": evidence,
                "materialization_observations": observations,
                "media_reference_observed": bool(observations),
                "media_policy": "media objects are not dereferenced; later text-only view must strip or separately account for media markup",
                "attribution": attribution(doc),
                "canonical_text_sha256": doc["text_sha256"],
            }
            rows.append(row)
            document_hashes.append(doc["document_id"])

    with audit_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    audit_digest = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    summary = {
        "schema_version": "m2-thai-wikibooks-rights-summary-v1",
        "generated_at": now(),
        "source_id": SOURCE_ID,
        "source_revision": SOURCE_REVISION,
        "canonical_documents_path": str(canonical_path),
        "rights_audit_path": str(audit_path),
        "rights_audit_sha256": audit_digest,
        "formal_policy_artifact": str(policy_path),
        "formal_policy_artifact_sha256": sha256_bytes(policy_path.read_bytes()) if policy_path.exists() else None,
        "policy": {
            "mode": "automatic_candidate_audit_fail_closed",
            "training_admission_enabled": False,
            "auto_rights_pass_semantics": "automatic policy found no explicit block/quarantine marker; not a legal approval and not training admission",
            "baseline_license": BASELINE_LICENSE_ID,
            "baseline_license_url": BASELINE_LICENSE_URL,
            "blocked_rule_scope": [name for name, _ in BLOCKED_PATTERNS],
            "quarantine_rule_scope": ["rights_review_template"],
            "observation_rule_scope": ["media_reference", "gallery_block"],
            "ordinary_license_discussion_is_not_a_block": True,
            "generic_source_or_attribution_words_are_not_an_exception_signal": True,
            "media_is_not_dereferenced": True,
            "media_reference_is_not_a_page_level_license_exception": True,
            "media_namespace_pages_are_already_excluded": True,
        },
        "counters": counters,
        "thai_text_view_counters": thai_counters,
        "observations": {
            "documents_with_media_reference": sum(1 for row in rows if row["media_reference_observed"]),
            "documents_with_media_reference_in_thai_text_view": sum(1 for row in rows if row["language_view"] == "THAI_TEXT_VIEW" and row["media_reference_observed"]),
        },
        "integrity": {
            "audit_rows": len(rows),
            "canonical_document_ids_sha256": hashlib.sha256("\n".join(document_hashes).encode("utf-8")).hexdigest(),
            "raw_mutation": 0,
            "training_mixture_created": False,
        },
        "formal_training_admission": {
            "TRAIN_ADMITTED": 0,
            "status": "NOT_YET",
            "reason": "automatic audit is evidence only; project policy and training-view gates are not closed",
            "policy_artifact_status": "REVIEW_REQUIRED",
        },
        "status": "PASS_AUTOMATIC_AUDIT_PENDING_POLICY_CLOSURE",
        "next_gate": "review the formal project rights policy, then explicitly admit the frozen derived training view; do not create mixture from this audit yet",
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    summary = audit(args.output_root.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
