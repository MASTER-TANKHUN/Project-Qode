"""Probe OER Thailand payload headers without downloading payload bytes."""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
MANIFEST_REL = Path("manifests/oer_thailand_item_candidates.jsonl")
OUTPUT_REL = Path("metadata/thai_educational_probe/oer_payload_header_probe.jsonl")
SUMMARY_REL = Path("metadata/thai_educational_probe/oer_payload_header_probe_summary.json")
USER_AGENT = "PQode-M2-OER-Payload-Header-Probe/1.0"


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def probe(url: str) -> dict:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            headers = response.headers
            return {
                "request_url": url,
                "status": response.status,
                "final_url": response.geturl(),
                "content_type": headers.get("Content-Type"),
                "content_length_bytes": int(headers["Content-Length"]) if headers.get("Content-Length", "").isdigit() else None,
                "content_disposition": headers.get("Content-Disposition"),
                "etag": headers.get("ETag"),
                "last_modified": headers.get("Last-Modified"),
                "accept_ranges": headers.get("Accept-Ranges"),
                "payload_bytes_fetched": 0,
                "status_class": "PASS_HEADERS",
            }
    except urllib.error.HTTPError as exc:
        return {
            "request_url": url,
            "status": exc.code,
            "final_url": exc.geturl(),
            "content_type": exc.headers.get("Content-Type") if exc.headers else None,
            "content_length_bytes": int(exc.headers["Content-Length"]) if exc.headers and exc.headers.get("Content-Length", "").isdigit() else None,
            "content_disposition": exc.headers.get("Content-Disposition") if exc.headers else None,
            "etag": exc.headers.get("ETag") if exc.headers else None,
            "last_modified": exc.headers.get("Last-Modified") if exc.headers else None,
            "accept_ranges": exc.headers.get("Accept-Ranges") if exc.headers else None,
            "payload_bytes_fetched": 0,
            "status_class": "HEAD_HTTP_ERROR",
            "error": str(exc),
        }
    except Exception as exc:  # network failures are recorded, not hidden
        return {
            "request_url": url,
            "status": None,
            "final_url": None,
            "content_type": None,
            "content_length_bytes": None,
            "content_disposition": None,
            "etag": None,
            "last_modified": None,
            "accept_ranges": None,
            "payload_bytes_fetched": 0,
            "status_class": "HEAD_PROBE_ERROR",
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    manifest_path = root / MANIFEST_REL
    output_path = root / OUTPUT_REL
    summary_path = root / SUMMARY_REL
    output_path.parent.mkdir(parents=True, exist_ok=True)

    items = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                items.append(json.loads(line))

    rows = []
    seen = set()
    for item in items:
        for url in item.get("payload_url", []):
            if url in seen:
                continue
            seen.add(url)
            row = probe(url)
            row["source_id"] = item["source_id"]
            row["item_id"] = item["item_id"]
            rows.append(row)

    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    summary = {
        "schema_version": "m2-oer-thailand-payload-header-probe-summary-v1",
        "generated_at": now(),
        "source_id": "thai-oer-learn-in",
        "input_items": len(items),
        "unique_payload_urls": len(rows),
        "status_counts": {},
        "content_type_observed": sorted({row["content_type"] for row in rows if row.get("content_type")} ),
        "content_length_observed_count": sum(row.get("content_length_bytes") is not None for row in rows),
        "payload_bytes_fetched": sum(row.get("payload_bytes_fetched", 0) for row in rows),
        "output_path": str(output_path),
        "status": "PASS_HEADERS_OR_RECORDED_ERRORS",
    }
    for row in rows:
        key = row["status_class"]
        summary["status_counts"][key] = summary["status_counts"].get(key, 0) + 1
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
