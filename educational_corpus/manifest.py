"""Source discovery and the fail-closed master manifest.

The report is a discovery input.  A URL appearing in the report never grants
download or training permission by itself; only an explicit title-level policy
row with license evidence can produce ``APPROVED``.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

APPROVED = "APPROVED"
LICENSE_REVIEW = "NEEDS_LICENSE_REVIEW"
DENY = "DENY"
EVAL_RESERVE = "EVAL_RESERVE"
STATUSES = frozenset({APPROVED, LICENSE_REVIEW, DENY, EVAL_RESERVE})
MANIFEST_SCHEMA = "educational-source-manifest-v1"


class ManifestError(ValueError):
    """Raised when a manifest would violate a fail-closed policy."""


def _slug(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return value or "unknown-source"


def _source_id(title: str, url: str | None) -> str:
    basis = (url or title).strip().lower()
    digest = hashlib.sha256(basis.encode("utf-8")).hexdigest()[:10]
    return f"edu-{_slug(title)[:48]}-{digest}"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"invalid JSONL at {path}:{line_number}") from exc
        if not isinstance(row, dict):
            raise ManifestError(f"JSONL row at {path}:{line_number} is not an object")
        rows.append(row)
    return rows


def write_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def parse_report_candidates(report_path: str | Path) -> list[dict[str, Any]]:
    """Extract URL/title candidates and their report line as provenance.

    It intentionally understands only discovery syntax (markdown tables and
    bare URLs).  Rights decisions are made later by ``build_master_manifest``.
    """

    lines = Path(report_path).read_text(encoding="utf-8", errors="replace").splitlines()
    found: dict[str, dict[str, Any]] = {}
    url_pattern = re.compile(r"https?://[^\s`|)>]+")
    for line_number, line in enumerate(lines, 1):
        urls = url_pattern.findall(line)
        for url in urls:
            url = url.rstrip(".,;:")
            parts = [part.strip() for part in line.strip().strip("|").split("|")]
            title = parts[1] if len(parts) >= 3 and parts[0] in {"A", "B", "C"} else "discovered source"
            # The reference table is the highest-information title/url shape.
            if title == "discovered source":
                title_match = re.search(r"\*\*([^*]+)\*\*", line)
                title = title_match.group(1).strip() if title_match else url.split("//", 1)[-1].split("/", 1)[0]
            key = url.lower().rstrip("/")
            found.setdefault(key, {
                "title": title,
                "canonical_url": url,
                "discovery_report": str(Path(report_path).resolve()),
                "discovery_line": line_number,
                "discovery_excerpt": line.strip()[:500],
            })
    return sorted(found.values(), key=lambda row: (row["title"].lower(), row["canonical_url"]))


def parse_domain_coverage(report_path: str | Path) -> list[dict[str, str]]:
    """Read the report's 48-domain routing table without treating it as rights."""

    lines = Path(report_path).read_text(encoding="utf-8", errors="replace").splitlines()
    in_table = False
    rows: list[dict[str, str]] = []
    for line in lines:
        if line.startswith("## Coverage across the forty-eight domains"):
            in_table = True
            continue
        if in_table and line.startswith("## "):
            break
        if not in_table or not line.strip().startswith("|"):
            continue
        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(parts) != 4 or parts[0].lower() == "domain" or set(parts[0]) <= {"-", ":"}:
            continue
        rows.append({"domain": parts[0].strip("*"), "english_anchors": parts[1], "thai_strategy": parts[2], "priority_gap": parts[3]})
    return rows


def _write_reports(root: Path, rows: list[dict[str, Any]], report_path: Path) -> None:
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    license_lines = [
        "# License report", "", "Generated from the master manifest. APPROVED is an engineering gate, not legal advice.", "",
        "| Source | Status | License | AI-training term | Action |", "|---|---|---|---|---|",
    ]
    for row in rows:
        if row["status"] != APPROVED:
            action = "do not download into training"
        elif row.get("acquisition_ready"):
            action = "download permitted"
        else:
            action = "rights approved; pin immutable version first"
        license_lines.append(f"| {row['title']} | {row['status']} | {row.get('license_id') or 'UNKNOWN'} | {row['ai_training_term']} | {action} |")
    (reports / "license_report.md").write_text("\n".join(license_lines) + "\n", encoding="utf-8")
    domains = parse_domain_coverage(report_path)
    domain_lines = [
        "# 48-domain coverage table", "", "Counts are measured after acquisition/extraction; this manifest-stage table starts at zero.", "",
        "| Domain | Candidate sources | Documents | Clean tokens | Routing note |", "|---|---:|---:|---:|---|",
    ]
    for item in domains:
        domain = item["domain"]
        count = sum(domain.casefold() in {str(value).casefold() for value in row.get("domain", [])} for row in rows)
        domain_lines.append(f"| {domain} | {count} | 0 | 0 | {item['priority_gap']} |")
    (reports / "domain_coverage.md").write_text("\n".join(domain_lines) + "\n", encoding="utf-8")
    evidence_rows = [
        {
            "source_id": row["source_id"],
            "license_url": row.get("license_url"),
            "evidence_urls": row.get("provenance", {}).get("license_evidence", []),
            "capture_status": "PENDING_CAPTURE",
            "captured_snapshot": None,
        }
        for row in rows
    ]
    write_jsonl(evidence_rows, reports / "license_evidence" / "index.jsonl")
    placeholders = {
        reports / "extraction_qa.md": "# Extraction QA\n\nPENDING_ACQUISITION: no immutable snapshots have been processed.\n",
        reports / "dedup_report.md": "# Deduplication report\n\nPENDING_ACQUISITION: no extracted documents have been deduplicated.\n",
        reports / "corpus_card.md": "# Corpus card\n\nPENDING_ACQUISITION: the pilot dataset is not built until version locks and snapshots exist.\n",
    }
    for path, content in placeholders.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    pending = {"status": "PENDING_ACQUISITION", "reason": "immutable version/file locks are required before extraction"}
    for path in (root / "manifests" / "extraction_manifest.json", root / "manifests" / "corpus_manifest.json"):
        if not path.exists():
            path.write_text(json.dumps(pending, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _matches_policy(candidate: dict[str, Any], policy: dict[str, Any]) -> bool:
    url = str(candidate.get("canonical_url") or "").lower().rstrip("/")
    policy_url = str(policy.get("canonical_url") or "").lower().rstrip("/")
    if policy_url and (url == policy_url or url.startswith(policy_url + "/") or policy_url.startswith(url + "/")):
        return True
    haystack = f"{candidate.get('title', '')} {candidate.get('discovery_excerpt', '')}".lower()
    return any(str(alias).lower() in haystack for alias in policy.get("report_aliases", []))


def _record(candidate: dict[str, Any], policy: dict[str, Any], *, report_path: Path) -> dict[str, Any]:
    title = str(policy.get("title") or candidate.get("title") or "untitled source").strip()
    url = policy.get("canonical_url") or candidate.get("canonical_url")
    status = str(policy.get("status", LICENSE_REVIEW))
    if status not in STATUSES:
        raise ManifestError(f"{title}: unsupported status {status!r}")
    license_id = policy.get("license_id")
    license_url = policy.get("license_url")
    ai_term = str(policy.get("ai_training_term", "unknown"))
    approved = status == APPROVED
    version = str(policy.get("version", "UNPINNED_REVIEW_REQUIRED"))
    version_locked = not any(marker in version.upper() for marker in ("UNPINNED", "REQUIRED", "PIN ", "UNKNOWN", "TBD", "CURRENT"))
    if approved and (not license_id or not license_url or ai_term not in {"permitted_with_attribution", "public_domain"}):
        raise ManifestError(f"{title}: APPROVED requires license evidence and explicit AI-training permission")
    if status in {DENY, EVAL_RESERVE}:
        training_allowed = False
    else:
        training_allowed = approved and version_locked
    source_id = str(policy.get("source_id") or _source_id(title, str(url) if url else None))
    return {
        "schema_version": MANIFEST_SCHEMA,
        "source_id": source_id,
        "manifest_level": "title_version_file",
        "status": status,
        "download_allowed": bool(approved and version_locked),
        "rights_approved": bool(approved),
        "acquisition_ready": bool(approved and version_locked),
        "training_allowed": training_allowed,
        "title": title,
        "organization": policy.get("organization"),
        "canonical_url": url,
        "source_url": url,
        "domain": policy.get("domain", ["unknown"]),
        "language": policy.get("language", ["en"]),
        "educational_level": policy.get("educational_level", "mixed"),
        "content_type": policy.get("content_type", "textbook"),
        "version": version,
        "version_lock_status": "LOCKED" if version_locked else "UNRESOLVED",
        "publication_date": policy.get("publication_date"),
        "format": policy.get("format", ["html"]),
        "source_format": policy.get("source_format", "unknown"),
        "file_count": None,
        "page_count": None,
        "raw_bytes": None,
        "extracted_tokens": None,
        "license_id": license_id,
        "license_url": license_url,
        "commercial_use": policy.get("commercial_use", "review"),
        "attribution": policy.get("attribution", "required"),
        "share_alike": policy.get("share_alike", False),
        "redistribution": policy.get("redistribution", "review"),
        "ai_training_term": ai_term,
        "third_party_material": policy.get("third_party_material", "unknown"),
        "provenance": {
            "discovery_type": "research_report",
            "discovery_report": str(report_path.resolve()),
            "report_line": candidate.get("discovery_line"),
            "report_excerpt": candidate.get("discovery_excerpt"),
            "license_evidence": policy.get("license_evidence", []),
        },
        "extraction_quality": policy.get("extraction_quality", "unmeasured"),
        "equation_quality": policy.get("equation_quality", "unmeasured"),
        "table_quality": policy.get("table_quality", "unmeasured"),
        "ocr_status": policy.get("ocr_status", "not_started"),
        "dedup_cluster": None,
        "benchmark_risk": policy.get("benchmark_risk", "clear" if approved else "review"),
        "corpus_role": policy.get("corpus_role", "candidate"),
        "created_at": _now(),
    }


def validate_manifest(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    result = list(rows)
    ids: set[str] = set()
    for row in result:
        for key in ("source_id", "title", "status", "canonical_url", "license_id", "ai_training_term", "provenance"):
            if key not in row:
                raise ManifestError(f"manifest row {row.get('source_id', '?')} missing {key}")
        if row["source_id"] in ids:
            raise ManifestError(f"duplicate source_id: {row['source_id']}")
        ids.add(row["source_id"])
        if row["status"] not in STATUSES:
            raise ManifestError(f"{row['source_id']}: invalid status")
        if row["status"] == APPROVED:
            if row.get("rights_approved") is not True:
                raise ManifestError(f"{row['source_id']}: APPROVED row lacks rights approval")
            if not row["license_id"] or row["ai_training_term"] not in {"permitted_with_attribution", "public_domain"}:
                raise ManifestError(f"{row['source_id']}: APPROVED row has insufficient rights evidence")
        if row["status"] in {DENY, EVAL_RESERVE} and (row.get("download_allowed") or row.get("training_allowed")):
            raise ManifestError(f"{row['source_id']}: denied/reserve source cannot be acquired")
    return result


def build_master_manifest(report_path: str | Path, policy_path: str | Path, output_root: str | Path) -> dict[str, Any]:
    report = Path(report_path)
    policies = load_json(policy_path)
    if not isinstance(policies, list):
        raise ManifestError("source policy must be a JSON list")
    candidates = parse_report_candidates(report)
    rows: list[dict[str, Any]] = []
    matched_policy_ids: set[str] = set()
    for candidate in candidates:
        matches = [policy for policy in policies if _matches_policy(candidate, policy)]
        if matches:
            policy = matches[0]
            matched_policy_ids.add(str(policy.get("source_id") or _source_id(str(policy.get("title", candidate["title"])), policy.get("canonical_url"))))
        else:
            policy = {
                "title": candidate["title"],
                "canonical_url": candidate["canonical_url"],
                "status": LICENSE_REVIEW,
                "corpus_role": "unclassified_report_candidate",
            }
        rows.append(_record(candidate, policy, report_path=report))
    # Policy aliases without an explicit URL in the report (for example IPST
    # and exam reserves) are still emitted only when the report mentions them.
    report_text = report.read_text(encoding="utf-8", errors="replace").lower()
    for policy in policies:
        policy_id = str(policy.get("source_id") or _source_id(str(policy.get("title", "")), policy.get("canonical_url")))
        if policy_id in matched_policy_ids:
            continue
        aliases = [str(policy.get("title", ""))] + [str(value) for value in policy.get("report_aliases", [])]
        if policy.get("always_emit") or any(alias and alias.lower() in report_text for alias in aliases):
            candidate = {
                "title": policy.get("title", "discovered source"),
                "canonical_url": policy.get("canonical_url"),
                "discovery_line": None,
                "discovery_excerpt": "matched report text / policy reserve",
            }
            rows.append(_record(candidate, policy, report_path=report))
            matched_policy_ids.add(policy_id)
    rows = validate_manifest(rows)
    rows.sort(key=lambda row: (row["status"], row["title"].lower(), row["source_id"]))
    root = Path(output_root)
    source_dir = root / "sources"
    manifest_dir = root / "manifests"
    source_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    for dirname in ("raw", "extracted", "clean", "reserve", "reports"):
        (root / dirname).mkdir(parents=True, exist_ok=True)
    write_jsonl(rows, source_dir / "source_manifest.jsonl")
    write_jsonl((row for row in rows if row["status"] == APPROVED), source_dir / "approved_sources.jsonl")
    write_jsonl((row for row in rows if row["status"] == LICENSE_REVIEW), source_dir / "license_review.jsonl")
    write_jsonl((row for row in rows if row["status"] in {DENY, EVAL_RESERVE}), source_dir / "excluded_sources.jsonl")
    _write_reports(root, rows, report)
    summary = {
        "schema_version": MANIFEST_SCHEMA,
        "manifest_revision": _now(),
        "discovery_input": str(report.resolve()),
        "policy_input": str(Path(policy_path).resolve()),
        "candidate_count_from_report": len(candidates),
        "source_count": len(rows),
        "status_counts": {status: sum(row["status"] == status for row in rows) for status in sorted(STATUSES)},
        "training_source_ids": [row["source_id"] for row in rows if row["training_allowed"]],
        "fail_closed_rule": "No downloader may acquire a row unless status=APPROVED and training_allowed=true.",
    }
    (manifest_dir / "source_manifest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary
