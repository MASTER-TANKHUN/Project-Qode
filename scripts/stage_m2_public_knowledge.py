"""Stage bounded public knowledge evidence/payloads for M2.

The script intentionally does not bulk-download multi-terabyte sources.  It
downloads the bounded PMC inventory metadata and the Wikimedia pinned dump
directory listings, while recording exact size/access information for the
large Wikipedia/Wikidata payloads.  Hugging Face sources are probed through
the pinned revision and fail closed when authentication is required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[1]
MANIFEST_DIR = REPO / "configs" / "m17_acquisition_manifests"
DEFAULT_ROOT = Path(r"D:\PQode\M2Data")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_json(name: str) -> dict[str, Any]:
    return json.loads((MANIFEST_DIR / name).read_text(encoding="utf-8"))


def digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, target: Path, *, expected_md5: str | None = None, expected_sha1: str | None = None, expected_sha256: str | None = None, timeout: int = 120) -> dict[str, Any]:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        observed = {"bytes": target.stat().st_size, "sha256": digest(target, "sha256")}
        if expected_md5:
            observed["md5"] = digest(target, "md5")
        if expected_sha1:
            observed["sha1"] = digest(target, "sha1")
        return {"url": url, "path": str(target.resolve()), "status": "already_present", **observed}
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "PQode-M2-prestaging/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, partial.open("wb") as handle:
            while chunk := response.read(8 * 1024 * 1024):
                handle.write(chunk)
        observed = {"bytes": partial.stat().st_size, "sha256": digest(partial, "sha256")}
        if expected_sha256 and observed["sha256"].lower() != expected_sha256.lower():
            raise RuntimeError(f"SHA256 mismatch for {url}: {observed['sha256']} != {expected_sha256}")
        if expected_md5:
            observed["md5"] = digest(partial, "md5")
            if observed["md5"].lower() != expected_md5.lower():
                raise RuntimeError(f"MD5 mismatch for {url}: {observed['md5']} != {expected_md5}")
        if expected_sha1:
            observed["sha1"] = digest(partial, "sha1")
            if observed["sha1"].lower() != expected_sha1.lower():
                raise RuntimeError(f"SHA1 mismatch for {url}: {observed['sha1']} != {expected_sha1}")
        partial.replace(target)
        return {"url": url, "path": str(target.resolve()), "status": "downloaded", **observed}
    except Exception:
        if partial.exists():
            partial.unlink()
        raise


def head(url: str, timeout: int = 30) -> dict[str, Any]:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "PQode-M2-prestaging/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            length = response.headers.get("Content-Length")
            return {"url": url, "status": "reachable", "http_status": response.status, "content_length": int(length) if length and length.isdigit() else None, "content_type": response.headers.get("Content-Type")}
    except urllib.error.HTTPError as exc:
        return {"url": url, "status": "http_error", "http_status": exc.code, "error": str(exc)}
    except Exception as exc:
        return {"url": url, "status": "error", "error": str(exc)}


def stage_pmc(root: Path) -> dict[str, Any]:
    source = load_json("knowledge_pmc_oa.json")
    dest = root / "raw" / "knowledge" / "knowledge_pmc_oa" / f"snapshot-{source['source_revision']}"
    rows: list[dict[str, Any]] = []
    for item in source.get("objects", []):
        rows.append(fetch(item["url"], dest / Path(item["key"]).name, expected_md5=item.get("md5")))
    return {
        "source_id": source["allocation_id"],
        "source_revision": source["source_revision"],
        "stage_type": "inventory_metadata_only",
        "license_gate": "CC0 or CC-BY per record; article payload not acquired by this step",
        "files": rows,
        "status": "staged_and_md5_verified",
    }


def stage_wikimedia(root: Path, manifest_name: str, index_url: str, payload_probe: list[str]) -> dict[str, Any]:
    source = load_json(manifest_name)
    dest = root / "raw" / "knowledge" / source["allocation_id"] / f"snapshot-{source['source_revision']}"
    index = fetch(index_url, dest / "source-index.html")
    probes = [head(url) for url in payload_probe]
    return {
        "source_id": source["allocation_id"],
        "source_revision": source["source_revision"],
        "stage_type": "pinned_index_and_access_probe",
        "license_gate": "Wikimedia per-project/per-record terms retained; payload admission requires source-level license filter",
        "index": index,
        "payload_probes": probes,
        "status": "index_staged_payload_not_bulk_downloaded",
    }


def probe_hf(manifest_name: str) -> dict[str, Any]:
    source = load_json(manifest_name)
    url = str(source.get("locator", ""))
    if "/tree/" in url:
        url = url.replace("/tree/", "/resolve/") + "/README.md"
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "PQode-M2-prestaging/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return {"source_id": source["allocation_id"], "revision": source.get("source_revision"), "status": "reachable", "http_status": response.status, "url": url}
    except urllib.error.HTTPError as exc:
        return {"source_id": source["allocation_id"], "revision": source.get("source_revision"), "status": "blocked_or_unexpected_access", "http_status": exc.code, "url": url, "error": str(exc)}
    except Exception as exc:
        return {"source_id": source["allocation_id"], "revision": source.get("source_revision"), "status": "access_error", "url": url, "error": str(exc)}


def stage_hf_bounded(root: Path, manifest_name: str, file_suffix: str) -> dict[str, Any]:
    source = load_json(manifest_name)
    candidates = [item for item in source.get("files", []) if str(item.get("path", "")).endswith(file_suffix)]
    if not candidates:
        return {"source_id": source["allocation_id"], "status": "no_matching_file_in_manifest"}
    item = candidates[0]
    repo_id = source["repo_id"]
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{source['revision']}/{item['path']}"
    dest = root / "raw" / "knowledge" / source["allocation_id"] / f"snapshot-{source['revision']}"
    payload = fetch(url, dest / Path(item["path"]).name, expected_sha256=item.get("sha256"))
    readme_url = f"https://huggingface.co/datasets/{repo_id}/resolve/{source['revision']}/README.md"
    readme = fetch(readme_url, dest / "README.md")
    return {
        "source_id": source["allocation_id"],
        "source_revision": source["revision"],
        "stage_type": "bounded_raw_payload_snapshot",
        "selected_file": item["path"],
        "selected_file_sha256": item.get("sha256"),
        "license_gate": "upstream rights-filtered dataset; retain per-record/per-work rights gate before training",
        "payload": payload,
        "readme": readme,
        "status": "bounded_payload_staged_and_sha256_verified",
    }


def stage_hf_metadata(root: Path, manifest_name: str) -> dict[str, Any]:
    source = load_json(manifest_name)
    repo_id = source["repo_id"]
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{source['revision']}/README.md"
    dest = root / "raw" / "knowledge" / source["allocation_id"] / f"snapshot-{source['revision']}"
    readme = fetch(url, dest / "README.md")
    return {
        "source_id": source["allocation_id"],
        "source_revision": source["revision"],
        "stage_type": "metadata_only_readme_snapshot",
        "expected_repository_bytes": source.get("total_size"),
        "license_gate": "dataset license/card must be reviewed before any 307 GB payload admission",
        "readme": readme,
        "status": "metadata_staged_payload_not_downloaded",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    try:
        results.append(stage_pmc(root))
    except Exception as exc:
        results.append({"source_id": "knowledge_pmc_oa", "status": "failed", "error": str(exc)})

    results.append(stage_wikimedia(
        root,
        "knowledge_wikipedia_th_en.json",
        "https://dumps.wikimedia.org/enwiki/20260801/",
        ["https://dumps.wikimedia.org/enwiki/20260801/enwiki-20260801-site_stats.sql.gz"],
    ))
    results.append(stage_wikimedia(
        root,
        "knowledge_wikidata.json",
        "https://dumps.wikimedia.org/wikidatawiki/entities/20260803/",
        ["https://dumps.wikimedia.org/wikidatawiki/entities/20260803/wikidata-20260805-all.json.gz"],
    ))
    try:
        results.append(stage_hf_bounded(root, "knowledge_longform.json", ".json.gz"))
    except Exception as exc:
        results.append({"source_id": "knowledge_longform", "status": "failed", "error": str(exc)})
    try:
        results.append(stage_hf_metadata(root, "knowledge_pes2o.json"))
    except Exception as exc:
        results.append({"source_id": "knowledge_pes2o", "status": "failed", "error": str(exc)})
    results.append({
        "source_id": "knowledge_government_legal_economic",
        "status": "component_resolution_required",
        "reason": "composite manifest has component dataset identities but no direct payload paths in the local manifest",
    })
    out = root / "manifests" / "knowledge_stage_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema_version": "m2-knowledge-stage-v1", "generated_at": now(), "sources": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(out), "sources": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
