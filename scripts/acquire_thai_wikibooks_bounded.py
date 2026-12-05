"""Acquire and materialize one bounded Thai Wikibooks text snapshot."""

from __future__ import annotations

import argparse
import bz2
import copy
import hashlib
import json
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import m2_materialization_smoke as smoke  # noqa: E402


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
REPO = SCRIPT_DIR.parents[0]
CONTRACT_PATH = REPO / "configs" / "m2_thai_wikibooks_contract_v1.json"
USER_AGENT = "PQode-M2-Thai-Wikibooks-Bounded/1.0"


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def stable_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def hash_file(path: Path) -> dict[str, Any]:
    md5 = hashlib.md5()
    sha1 = hashlib.sha1()
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            size += len(chunk)
            md5.update(chunk)
            sha1.update(chunk)
            sha256.update(chunk)
    return {"bytes": size, "md5": md5.hexdigest(), "sha1": sha1.hexdigest(), "sha256": sha256.hexdigest()}


def load_probe(root: Path) -> dict[str, Any]:
    path = root / "metadata" / "thai_educational_probe" / "thai_wikibooks_probe.json"
    if not path.exists():
        raise RuntimeError(f"run probe first: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def acquire(root: Path, probe: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    payload = probe["payload_identity"]["selected_text_payload"]
    dest = root / "raw" / "thai" / "thai-wikibooks" / f"snapshot-{probe['snapshot_date']}" / payload["file_name"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = {"bytes": payload["size_bytes"], "md5": payload["md5"], "sha1": payload["sha1"]}
    if dest.exists():
        observed = hash_file(dest)
        if any(observed[key] != value for key, value in expected.items()):
            raise RuntimeError(f"immutable payload mismatch; refusing overwrite: {dest}")
        return dest, {"status": "already_present_verified", "expected": expected, "observed": observed, "url": payload["download_url"]}
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(payload["download_url"], headers={"User-Agent": USER_AGENT, "Accept": "application/octet-stream"})
    with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as handle:
        while chunk := response.read(8 * 1024 * 1024):
            handle.write(chunk)
    observed = hash_file(part)
    if any(observed[key] != value for key, value in expected.items()):
        part.unlink(missing_ok=True)
        raise RuntimeError(f"download checksum mismatch: expected={expected}, observed={observed}")
    part.replace(dest)
    return dest, {"status": "downloaded_and_verified", "expected": expected, "observed": observed, "url": payload["download_url"]}


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def child(element: ET.Element, name: str) -> ET.Element | None:
    return next((item for item in element.iter() if local_name(item.tag) == name), None)


def parse_documents(root: Path, raw_path: Path, probe: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    ignored = {"non_main_namespace": 0, "redirect": 0, "empty_text": 0, "malformed_page": 0, "duplicate_record": 0}
    documents: list[dict[str, Any]] = []
    seen: set[str] = set()
    raw_sha256 = hash_file(raw_path)["sha256"]
    try:
        with bz2.open(raw_path, mode="rb") as handle:
            for event, page in ET.iterparse(handle, events=("end",)):
                if local_name(page.tag) != "page":
                    continue
                try:
                    title_node = child(page, "title")
                    ns_node = child(page, "ns")
                    page_id_node = child(page, "id")
                    title = (title_node.text or "").strip() if title_node is not None else ""
                    namespace = int((ns_node.text or "-1").strip()) if ns_node is not None else -1
                    page_id = (page_id_node.text or "").strip() if page_id_node is not None else ""
                    if namespace != 0:
                        ignored["non_main_namespace"] += 1
                        continue
                    if any(local_name(item.tag) == "redirect" for item in page):
                        ignored["redirect"] += 1
                        continue
                    revision = next((item for item in page if local_name(item.tag) == "revision"), None)
                    if revision is None:
                        ignored["empty_text"] += 1
                        continue
                    revision_id_node = child(revision, "id")
                    timestamp_node = child(revision, "timestamp")
                    text_node = child(revision, "text")
                    text = text_node.text or "" if text_node is not None else ""
                    if not text.strip():
                        ignored["empty_text"] += 1
                        continue
                    record_id = f"{page_id}:{title}"
                    if record_id in seen:
                        ignored["duplicate_record"] += 1
                        continue
                    seen.add(record_id)
                    source_url = f"https://th.wikibooks.org/wiki/{quote(title, safe='')}"
                    document = smoke.make_document(
                        source_id="thai-wikibooks",
                        source_revision=probe["revision_identity"],
                        raw_path=raw_path,
                        raw_record_id=record_id,
                        text=text,
                        document_type="thai_educational_wikibook_page",
                        source_url=source_url,
                        license_status="CC-BY-SA-4.0;page-level-filter-pending",
                    )
                    document["metadata"] = {
                        "page_id": page_id,
                        "title": title,
                        "namespace": namespace,
                        "revision_id": (revision_id_node.text or "").strip() if revision_id_node is not None else None,
                        "timestamp": (timestamp_node.text or "").strip() if timestamp_node is not None else None,
                    }
                    document["provenance"]["page_id"] = page_id
                    document["provenance"]["revision_id"] = document["metadata"]["revision_id"]
                    document["provenance"]["timestamp"] = document["metadata"]["timestamp"]
                    documents.append(document)
                except (ValueError, TypeError, UnicodeError):
                    ignored["malformed_page"] += 1
                finally:
                    page.clear()
    except ET.ParseError as exc:
        raise RuntimeError(f"dump XML is not well formed: {exc}") from exc
    documents.sort(key=lambda document: document["metadata"]["title"])
    return documents, ignored


def stable_document(root: Path, document: dict[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(document)
    raw_path = Path(value["provenance"]["raw_path"])
    value["provenance"]["raw_path"] = "<M2_ROOT>/" + raw_path.resolve().relative_to(root.resolve()).as_posix()
    return value


def golden_rows(root: Path, documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not documents:
        return []
    indexes = list(dict.fromkeys([0, 1, 2, len(documents) - 1]))
    rows = []
    for index in indexes:
        document = stable_document(root, documents[index])
        rows.append({
            "index": index,
            "record_id": document["provenance"]["raw_record_id"],
            "title": document["metadata"]["title"],
            "canonical_document_hash": sha256_bytes(stable_json(document)),
            "provenance_hash": sha256_bytes(stable_json(document["provenance"])),
        })
    return rows


def build_golden(root: Path, raw_path: Path, probe: dict[str, Any], documents: list[dict[str, Any]]) -> dict[str, Any]:
    hashes = hash_file(raw_path)
    return {
        "schema_version": "m2-thai-wikibooks-bounded-golden-v1",
        "contract_schema_version": json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))["schema_version"],
        "parser_version": "m2_thai_wikibooks_xml_v1",
        "source_id": "thai-wikibooks",
        "revision_identity": probe["revision_identity"],
        "raw_artifact": "<M2_ROOT>/" + raw_path.resolve().relative_to(root.resolve()).as_posix(),
        "raw_sha256": hashes["sha256"],
        "raw_md5": hashes["md5"],
        "raw_sha1": hashes["sha1"],
        "expected_document_count": len(documents),
        "ignored_counts": {},
        "selected_documents": golden_rows(root, documents),
        "language_composition": {
            "thai_script_range": "U+0E00-U+0E7F",
            "documents_with_thai_script": sum(1 for document in documents if any("\u0e00" <= char <= "\u0e7f" for char in document["text"])),
            "documents_without_thai_script": sum(1 for document in documents if not any("\u0e00" <= char <= "\u0e7f" for char in document["text"])),
            "thai_only_admission_view": "separate downstream view; not created by this bounded raw acquisition",
        },
        "training_mixture_created": False,
    }


def verify_golden(root: Path, golden: dict[str, Any], raw_path: Path, probe: dict[str, Any], documents: list[dict[str, Any]]) -> list[str]:
    current = build_golden(root, raw_path, probe, documents)
    errors = []
    for key in ("revision_identity", "raw_sha256", "raw_md5", "raw_sha1", "expected_document_count", "selected_documents"):
        if current.get(key) != golden.get(key):
            errors.append(f"golden mismatch: {key}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--write-golden", action="store_true")
    args = parser.parse_args()
    root = args.output_root.resolve()
    probe = load_probe(root)
    raw_path, acquisition = acquire(root, probe)
    before_hash = hash_file(raw_path)["sha256"]
    documents, ignored = parse_documents(root, raw_path, probe)
    after_hash = hash_file(raw_path)["sha256"]
    raw_mutation = 0 if before_hash == after_hash else 1
    golden_path = root / "contracts" / "thai_wikibooks_bounded_golden_v1.json"
    golden = build_golden(root, raw_path, probe, documents)
    golden["ignored_counts"] = ignored
    if args.write_golden:
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        golden_path.write_text(json.dumps(golden, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        errors: list[str] = []
        golden_status = "WRITTEN"
    elif golden_path.exists():
        expected = json.loads(golden_path.read_text(encoding="utf-8"))
        errors = verify_golden(root, expected, raw_path, probe, documents)
        golden_status = "PASS" if not errors else "FAIL"
    else:
        errors = [f"missing golden: {golden_path}"]
        golden_status = "FAIL"
    documents_path = root / "metadata" / "thai_educational_probe" / "thai_wikibooks_canonical_documents.jsonl"
    documents_path.parent.mkdir(parents=True, exist_ok=True)
    documents_path.write_text("".join(json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n" for document in documents), encoding="utf-8")
    report = {
        "schema_version": "m2-thai-wikibooks-bounded-acquisition-v1",
        "status": "PASS" if not errors and raw_mutation == 0 else "FAIL",
        "acquisition": acquisition,
        "raw_path": str(raw_path.resolve()),
        "raw_mutation": raw_mutation,
        "document_count": len(documents),
        "language_composition": golden["language_composition"],
        "ignored_counts": ignored,
        "golden_status": golden_status,
        "golden_path": str(golden_path),
        "canonical_documents_path": str(documents_path),
        "license_gate": "BASELINE_CC_BY_SA_ONLY; page-level exception/contamination filter still pending",
        "promotion_gates": {
            "LICENSE_VERIFIED": "BASELINE_ONLY_PAGE_FILTER_PENDING",
            "PAYLOAD_IDENTIFIED": True,
            "READ_CONTRACT_FROZEN": True,
            "BOUNDED_ACQUISITION_READY": True,
            "TRAINING_ADMISSION": False,
        },
        "errors": errors,
        "training_mixture_created": False,
    }
    report_path = root / "metadata" / "thai_educational_probe" / "thai_wikibooks_bounded_acquisition_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "raw": str(raw_path), "document_count": len(documents), "raw_mutation": raw_mutation, "golden_status": golden_status, "errors": errors}, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
