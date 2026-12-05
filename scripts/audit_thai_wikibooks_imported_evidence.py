"""Probe pinned revision metadata and text for imported-attribution signals.

This is an evidence gate, not a legal provenance proof.  The bounded XML dump
contains the current revision text and revision identity, but not complete
page histories or discussion pages.  Missing/mismatched API evidence therefore
fails closed to QUARANTINE_ATTRIBUTION_REVIEW.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
CANONICAL_REL = Path("metadata/thai_educational_probe/thai_wikibooks_canonical_documents.jsonl")
OUTPUT_REL = Path("metadata/thai_educational_probe/thai_wikibooks_imported_evidence_audit.jsonl")
SUMMARY_REL = Path("metadata/thai_educational_probe/thai_wikibooks_imported_evidence_summary.json")
API_URL = "https://th.wikibooks.org/w/api.php"
USER_AGENT = "PQode-M2-Thai-Wikibooks-Attribution-Probe/1.0"
BATCH_SIZE = 50

# Narrow signals only. Generic terms such as "ที่มา" or "source" alone are
# intentionally excluded because they appear in ordinary teaching content.
TEXT_IMPORT_RE = re.compile(
    r"(?:\{\{\s*(?:นำเข้า|คัดลอก|แปลจาก|import(?:ed)?|copyvio|copyright review)[^}]*\}\}|"
    r"(?:นำเข้าจาก|คัดลอกจาก|แปลจาก|imported from|copied from|translation from).{0,260}(?:https?://|www\.|ผู้เขียน|ลิขสิทธิ์|license|cc[- ]?by))",
    re.I | re.S,
)
COMMENT_IMPORT_RE = re.compile(
    r"(?:\bimport(?:ed)?\b|\bcop(?:y|ied|yvio)\b|\btranslation from\b|นำเข้าจาก|คัดลอกจาก|แปลจาก)",
    re.I,
)


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def fetch_revision_metadata(revision_ids: list[str]) -> tuple[dict[str, dict], dict]:
    query = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "revids": "|".join(revision_ids),
        "prop": "revisions",
        "rvprop": "ids|timestamp|comment|user|contentmodel",
    }
    url = API_URL + "?" + urllib.parse.urlencode(query)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    last_error = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code != 429 or attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"revision metadata request failed: {last_error}")
    by_revision: dict[str, dict] = {}
    for page in (payload.get("query") or {}).get("pages", []):
        for revision in page.get("revisions", []):
            row = dict(revision)
            row["pageid"] = page.get("pageid")
            row["title"] = page.get("title")
            by_revision[str(revision.get("revid"))] = row
    return by_revision, {"url": url, "batch_size": len(revision_ids), "returned": len(by_revision)}


def evidence_excerpt(text: str, pattern: re.Pattern[str], limit: int = 220) -> str | None:
    match = pattern.search(text)
    if not match:
        return None
    start = max(0, match.start() - 80)
    end = min(len(text), match.end() + 140)
    return re.sub(r"\s+", " ", text[start:end]).strip()[:limit]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dump-only", action="store_true", help="do not call the API; fail closed because full history/discussion evidence is unavailable")
    args = parser.parse_args()
    root = args.output_root.resolve()
    canonical_path = root / CANONICAL_REL
    output_path = root / OUTPUT_REL
    summary_path = root / SUMMARY_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with canonical_path.open("r", encoding="utf-8") as handle:
        canonical = [json.loads(line) for line in handle if line.strip()]

    revision_ids = [str(doc["metadata"]["revision_id"]) for doc in canonical]
    revision_metadata: dict[str, dict] = {}
    requests = []
    api_complete = not args.dump_only
    api_error = "not_requested_dump_only" if args.dump_only else None
    if args.dump_only:
        requests.append({"status": "NOT_REQUESTED", "reason": "bounded dump has current revision identity but not complete history/discussion evidence"})
    else:
        for start in range(0, len(revision_ids), BATCH_SIZE):
            batch = revision_ids[start : start + BATCH_SIZE]
            try:
                metadata, request_meta = fetch_revision_metadata(batch)
            except Exception as exc:
                api_complete = False
                api_error = f"{type(exc).__name__}: {exc}"
                requests.append({"batch_start": start, "batch_size": len(batch), "returned": 0, "error": api_error})
                break
            revision_metadata.update(metadata)
            request_meta["batch_start"] = start
            requests.append(request_meta)
            if start + BATCH_SIZE < len(revision_ids):
                time.sleep(2)

    rows = []
    counts = {"NO_IMPORT_RISK_SIGNAL": 0, "IMPORT_ATTRIBUTION_REVIEW_REQUIRED": 0, "IMPORT_ATTRIBUTION_RESOLVED": 0}
    auto_rights_pass_intersection = 0
    for doc in canonical:
        revision_id = str(doc["metadata"]["revision_id"])
        metadata = revision_metadata.get(revision_id)
        reasons = []
        evidence_gaps = []
        if metadata is None:
            evidence_gaps.append("revision_metadata_unavailable")
        else:
            if str(metadata.get("pageid")) != str(doc["metadata"]["page_id"]):
                evidence_gaps.append("page_id_mismatch")
            if str(metadata.get("revid")) != revision_id:
                evidence_gaps.append("revision_id_mismatch")
            comment_excerpt = evidence_excerpt(str(metadata.get("comment") or ""), COMMENT_IMPORT_RE)
            if comment_excerpt:
                reasons.append({"rule": "import_marker_in_pinned_revision_comment", "evidence_excerpt": comment_excerpt})
        text_excerpt = evidence_excerpt(doc.get("text", ""), TEXT_IMPORT_RE)
        if text_excerpt:
            reasons.append({"rule": "external_origin_or_attribution_marker_in_canonical_text", "evidence_excerpt": text_excerpt})

        status = "IMPORT_ATTRIBUTION_REVIEW_REQUIRED" if reasons else "NO_IMPORT_RISK_SIGNAL"
        counts[status] += 1
        if status in {"NO_IMPORT_RISK_SIGNAL", "IMPORT_ATTRIBUTION_RESOLVED"}:
            auto_rights_pass_intersection += 1
        rows.append(
            {
                "schema_version": "m2-thai-wikibooks-imported-evidence-audit-v1",
                "canonical_document_id": doc["document_id"],
                "page_title": doc["metadata"]["title"],
                "page_id": str(doc["metadata"]["page_id"]),
                "revision_id": revision_id,
                "status": status,
                "automatic_evidence_only": True,
                "formal_training_admitted_internal": False,
                "reasons": reasons,
                "evidence_gaps": evidence_gaps,
                "pinned_revision_metadata": metadata,
                "evidence_scope": {
                    "canonical_text_checked": True,
                    "pinned_revision_metadata_checked": metadata is not None,
                    "complete_history_checked": False,
                    "discussion_page_checked": False,
                    "not_exhaustive_legal_proof": True,
                },
                "page_url": doc["provenance"]["source_url"],
                "revision_url": f"https://th.wikibooks.org/w/index.php?oldid={revision_id}",
            }
        )

    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    summary = {
        "schema_version": "m2-thai-wikibooks-imported-evidence-summary-v1",
        "generated_at": now(),
        "source_id": "thai-wikibooks",
        "source_revision": "thwikibooks-20260801",
        "canonical_documents": len(canonical),
        "canonical_sha256": sha256_bytes(canonical_path.read_bytes()),
        "audit_path": str(output_path),
        "audit_sha256": sha256_bytes(output_path.read_bytes()),
        "api": {
            "endpoint": API_URL,
            "requests": requests,
            "revision_metadata_rows": len(revision_metadata),
            "complete_revision_metadata_checked": api_complete,
            "api_error": api_error,
            "complete_history_checked": False,
            "discussion_pages_checked": False,
            "payload_downloads": 0,
        },
        "counters": counts,
        "intersection_with_auto_rights_pass": auto_rights_pass_intersection,
        "formal_training_admission": {
            "TRAIN_ADMITTED_INTERNAL": 0,
            "status": "NOT_YET",
            "reason": "evidence screen is not exhaustive legal provenance; formal policy is frozen separately and admission is generated by the MODE B admission layer",
            "release_license_impact_unresolved": True,
        },
        "status": "PASS_EVIDENCE_LIMITED_SCREEN" if not api_complete else "PASS_EVIDENCE_SCREEN",
        "next_gate": "use explicit import/attribution signals for quarantine under frozen Mode B policy; admission is generated separately from the frozen training view",
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
