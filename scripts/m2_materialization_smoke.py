"""Run a bounded M2 raw -> canonical document -> provenance smoke test.

This is a contract test only.  It writes canonical examples under metadata/
smoke_test and never writes a training mixture or changes any raw snapshot.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import tarfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_text(value: str) -> str:
    value = unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n"))
    value = re.sub(r"[ \t]+\n", "\n", value)
    return value.strip()


def make_document(
    *,
    source_id: str,
    source_revision: str,
    raw_path: Path,
    raw_record_id: str,
    text: str,
    document_type: str,
    source_url: str | None,
    license_status: str,
) -> dict[str, Any]:
    text = canonical_text(text)
    raw_sha256 = sha256_file(raw_path)
    identity = f"{source_id}\0{source_revision}\0{raw_record_id}\0{raw_sha256}"
    document_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
    return {
        "schema_version": "m2-canonical-document-v1",
        "document_id": document_id,
        "document_type": document_type,
        "text": text,
        "text_sha256": sha256_text(text),
        "provenance": {
            "source_id": source_id,
            "source_revision": source_revision,
            "raw_path": str(raw_path.resolve()),
            "raw_sha256": raw_sha256,
            "raw_record_id": raw_record_id,
            "source_url": source_url,
            "materialization_method": "m2_materialization_smoke_v1",
        },
        "rights_status": license_status,
        "train_admission": "not_admitted_smoke_test_only",
    }


def materialize_gutenberg(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / "manifests" / "knowledge_stage_manifest.json").read_text(encoding="utf-8"))
    source = next(row for row in manifest["sources"] if row["source_id"] == "knowledge_longform")
    raw_path = Path(source["payload"]["path"])
    with gzip.open(raw_path, "rt", encoding="utf-8") as handle:
        record = json.loads(next(handle))
    metadata = record.get("metadata") or {}
    return make_document(
        source_id="knowledge_longform",
        source_revision=source["source_revision"],
        raw_path=raw_path,
        raw_record_id=str(record.get("id", "first-record")),
        text=record.get("text", ""),
        document_type="text",
        source_url=metadata.get("url"),
        license_status=f"record_declared:{metadata.get('license', 'unknown')}",
    )


def materialize_pmc(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / "manifests" / "knowledge_stage_manifest.json").read_text(encoding="utf-8"))
    source = next(row for row in manifest["sources"] if row["source_id"] == "knowledge_pmc_oa")
    file_row = source["files"][0]
    raw_path = Path(file_row["path"])
    with gzip.open(raw_path, "rt", encoding="utf-8", newline="") as handle:
        record = next(csv.reader(handle))
    metadata = {
        "container": record[0],
        "object_key": record[1],
        "last_modified": record[2],
        "md5": record[3],
    }
    return make_document(
        source_id="knowledge_pmc_oa",
        source_revision=source["source_revision"],
        raw_path=raw_path,
        raw_record_id=metadata["object_key"],
        text=json.dumps(metadata, ensure_ascii=False, sort_keys=True),
        document_type="metadata_record",
        source_url=file_row["url"],
        license_status="record_license_required_before_article_payload_admission",
    )


def iter_educational_rows(root: Path) -> Iterable[dict[str, Any]]:
    manifest = json.loads((root / "manifests" / "educational_git_stage_manifest.json").read_text(encoding="utf-8"))
    yield from manifest["sources"]


def materialize_educational(source: dict[str, Any]) -> dict[str, Any]:
    raw_path = Path(source["path"])
    selected: tuple[str, str] | None = None
    preferred = {"readme.md", "readme", "license.md", "license", "copying"}
    with tarfile.open(raw_path, mode="r:gz") as archive:
        candidates = [
            member
            for member in archive.getmembers()
            if member.isfile()
            and (
                Path(member.name).name.lower() in preferred
                or Path(member.name).suffix.lower() in {".md", ".txt", ".rst"}
            )
        ]
        candidates.sort(key=lambda member: (len(Path(member.name).parts), member.name.replace("\\", "/")))
        for member in candidates:
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            data = extracted.read(1024 * 1024)
            text = data.decode("utf-8", errors="strict")
            selected = (member.name, text)
            break
    if selected is None:
        raise RuntimeError(f"no bounded text member found in {raw_path}")
    member_name, text = selected
    return make_document(
        source_id=source["source_id"],
        source_revision=source["revision"],
        raw_path=raw_path,
        raw_record_id=member_name,
        text=text,
        document_type="educational_source_member",
        source_url=source.get("canonical_url"),
        license_status=f"source_declared:{source.get('license_id', 'unknown')};review_required",
    )


def validate(documents: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    required = {"schema_version", "document_id", "document_type", "text", "text_sha256", "provenance"}
    provenance_required = {"source_id", "source_revision", "raw_path", "raw_sha256", "raw_record_id", "materialization_method"}
    for doc in documents:
        missing = sorted(required - set(doc))
        if missing:
            errors.append(f"{doc.get('document_id')}: missing document fields {missing}")
        provenance = doc.get("provenance", {})
        missing_provenance = sorted(provenance_required - set(provenance))
        if missing_provenance:
            errors.append(f"{doc.get('document_id')}: missing provenance fields {missing_provenance}")
            continue
        raw_path = Path(provenance["raw_path"])
        if not raw_path.exists():
            errors.append(f"{doc['document_id']}: raw path missing: {raw_path}")
            continue
        if sha256_file(raw_path) != provenance["raw_sha256"]:
            errors.append(f"{doc['document_id']}: raw sha256 mismatch")
        if sha256_text(doc["text"]) != doc["text_sha256"]:
            errors.append(f"{doc['document_id']}: canonical text sha256 mismatch")
        if not provenance["source_revision"]:
            errors.append(f"{doc['document_id']}: source revision missing")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    documents = [materialize_gutenberg(root), materialize_pmc(root)]
    documents.extend(materialize_educational(source) for source in iter_educational_rows(root))
    errors = validate(documents)
    out_dir = root / "metadata" / "smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "m2-materialization-smoke-v1",
        "generated_at": now(),
        "status": "PASS" if not errors else "FAIL",
        "document_count": len(documents),
        "source_ids": sorted({doc["provenance"]["source_id"] for doc in documents}),
        "document_types": {key: sum(doc["document_type"] == key for doc in documents) for key in sorted({doc["document_type"] for doc in documents})},
        "errors": errors,
        "policy": "smoke-test canonical examples are metadata only; no training mixture is created",
    }
    (out_dir / "canonical_documents.jsonl").write_text("".join(json.dumps(doc, ensure_ascii=False, sort_keys=True) + "\n" for doc in documents), encoding="utf-8")
    (out_dir / "smoke_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
