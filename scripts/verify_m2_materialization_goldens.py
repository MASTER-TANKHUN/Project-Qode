"""Freeze and verify M2 materialization goldens against real raw payloads."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import m2_materialization_smoke as smoke  # noqa: E402


REPO = SCRIPT_DIR.parents[0]
CONTRACT_PATH = REPO / "configs" / "m2_read_contracts_v1.json"
DEFAULT_ROOT = Path(r"D:\PQode\M2Data")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def stable_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def normalized_path(root: Path, path: Path) -> str:
    return "<M2_ROOT>/" + path.resolve().relative_to(root.resolve()).as_posix()


def stable_document(root: Path, document: dict[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(document)
    value["provenance"]["raw_path"] = normalized_path(root, Path(value["provenance"]["raw_path"]))
    return value


def fixture_documents(root: Path) -> list[dict[str, Any]]:
    documents = [smoke.materialize_gutenberg(root), smoke.materialize_pmc(root)]
    documents.extend(smoke.materialize_educational(source) for source in smoke.iter_educational_rows(root))
    return documents


def raw_hash_snapshot(root: Path) -> dict[str, str]:
    paths = {Path(document["provenance"]["raw_path"]) for document in fixture_documents(root)}
    return {str(path.resolve()): smoke.sha256_file(path) for path in sorted(paths)}


def build_goldens(root: Path) -> dict[str, Any]:
    contracts = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    documents = fixture_documents(root)
    by_source: dict[str, list[dict[str, Any]]] = {}
    for document in documents:
        by_source.setdefault(document["provenance"]["source_id"], []).append(document)
    fixtures = []
    for source_id in sorted(by_source):
        selected = by_source[source_id]
        stable_docs = [stable_document(root, document) for document in selected]
        for document in stable_docs:
            document["provenance"]["raw_path"] = document["provenance"]["raw_path"]
        first = stable_docs[0]
        raw_path = Path(document["provenance"]["raw_path"].replace("<M2_ROOT>/", str(root) + "\\", 1))
        raw_path = raw_path.resolve()
        fixtures.append({
            "source_id": source_id,
            "raw_artifact": normalized_path(root, raw_path),
            "raw_sha256": first["provenance"]["raw_sha256"],
            "expected_document_count": len(selected),
            "selected_raw_record_ids": [document["provenance"]["raw_record_id"] for document in stable_docs],
            "selected_document_hashes": [sha256_bytes(stable_json(document)) for document in stable_docs],
            "selected_provenance_hashes": [sha256_bytes(stable_json(document["provenance"])) for document in stable_docs],
            "document_types": sorted({document["document_type"] for document in stable_docs}),
        })
    return {
        "schema_version": "m2-materialization-goldens-v1",
        "contract_schema_version": contracts["schema_version"],
        "parser_version": contracts["parser_version"],
        "fixture_scope": contracts["golden_policy"]["scope"],
        "generated_from_raw": True,
        "fixtures": fixtures,
    }


def verify(root: Path, golden: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    current = {row["source_id"]: row for row in build_goldens(root)["fixtures"]}
    expected = {row["source_id"]: row for row in golden.get("fixtures", [])}
    if set(current) != set(expected):
        errors.append(f"fixture source set mismatch: current={sorted(current)} expected={sorted(expected)}")
    for source_id in sorted(set(current) & set(expected)):
        if current[source_id] != expected[source_id]:
            errors.append(f"golden mismatch for {source_id}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--write", action="store_true", help="write the initial golden manifest")
    args = parser.parse_args()
    root = args.output_root.resolve()
    out_repo = REPO / "configs" / "m2_materialization_goldens_v1.json"
    out_external = root / "contracts" / "m2_materialization_goldens_v1.json"
    if args.write:
        golden = build_goldens(root)
        out_repo.write_text(json.dumps(golden, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        out_external.parent.mkdir(parents=True, exist_ok=True)
        out_external.write_text(json.dumps(golden, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": "WRITTEN", "source_count": len(golden["fixtures"]), "repo_path": str(out_repo), "external_path": str(out_external)}, ensure_ascii=False, indent=2))
        return 0
    if not out_repo.exists():
        print(json.dumps({"status": "FAIL", "error": f"missing golden manifest: {out_repo}"}, ensure_ascii=False, indent=2))
        return 1
    golden = json.loads(out_repo.read_text(encoding="utf-8"))
    before_raw = raw_hash_snapshot(root)
    errors = verify(root, golden)
    after_raw = raw_hash_snapshot(root)
    mutated_paths = sorted(path for path in before_raw if before_raw.get(path) != after_raw.get(path))
    if mutated_paths:
        errors.append(f"raw mutation detected: {mutated_paths}")
    report = {
        "schema_version": "m2-materialization-golden-verification-v1",
        "status": "PASS" if not errors else "FAIL",
        "source_count": len(golden.get("fixtures", [])),
        "errors": errors,
        "raw_mutation": len(mutated_paths),
        "raw_mutated_paths": mutated_paths,
        "training_mixture_created": False,
    }
    report_path = root / "metadata" / "smoke_test" / "golden_verification_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
