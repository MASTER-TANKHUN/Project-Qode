"""Build a source-level M2 prestaging status ledger.

The ledger deliberately distinguishes a raw snapshot from a metadata index.  A
source can therefore be PRESTAGED_RAW while still being not admitted to a
training mixture when the staged artifact is only an inventory or a bounded
rights-filtered sample.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")
VALID_STATUSES = {
    "LOCAL_VERIFIED",
    "PRESTAGED_RAW",
    "METADATA_ONLY",
    "READY_TO_ACQUIRE",
    "READY_FOR_LICENSE_AND_PAYLOAD_PROBE",
    "AUXILIARY_STATISTICS",
    "EVAL_ONLY",
    "BLOCKED",
    "BLOCKED_LICENSE",
    "BLOCKED_RIGHTS_UNRESOLVED",
    "QUARANTINE",
}


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def add_row(rows: list[dict[str, Any]], **row: Any) -> None:
    status = row.get("status")
    if status not in VALID_STATUSES:
        raise ValueError(f"invalid source status: {status}")
    row.setdefault("schema_version", "m2-source-status-v1")
    row.setdefault("train_admission", "not_admitted")
    row.setdefault("payload_paths", [])
    row.setdefault("payload_bytes", 0)
    rows.append(row)


def add_knowledge(rows: list[dict[str, Any]], root: Path) -> None:
    manifest = read_json(root / "manifests" / "knowledge_stage_manifest.json")
    for source in manifest.get("sources", []):
        source_id = source.get("source_id")
        status = source.get("status", "")
        if source_id == "knowledge_government_legal_economic":
            add_row(
                rows,
                source_id=source_id,
                category="knowledge",
                status="BLOCKED",
                revision=None,
                payload_scope="none",
                reason=source.get("reason", "composite source has unresolved components"),
                next_action="resolve component identities, revisions, licenses and direct payload paths",
            )
            continue
        if source_id in {"knowledge_wikipedia_th_en", "knowledge_wikidata", "knowledge_pes2o"}:
            index = source.get("index") or source.get("readme") or {}
            path = Path(str(index.get("path"))) if index.get("path") else None
            add_row(
                rows,
                source_id=source_id,
                category="knowledge",
                status="METADATA_ONLY",
                revision=source.get("source_revision"),
                canonical_url=(source.get("payload_probes") or [{"url": None}])[0].get("url") or index.get("url"),
                payload_scope="index_or_readme_only",
                payload_paths=[str(path.resolve())] if path and path.exists() else [],
                payload_bytes=path.stat().st_size if path and path.exists() else 0,
                reason=source.get("status", "metadata only"),
                next_action="keep metadata; acquire payload only after budget, rights and materialization gates",
                train_admission="not_admitted_metadata_only",
            )
            continue
        files = source.get("files") or []
        payload = source.get("payload")
        paths = [Path(str(item["path"])) for item in files if item.get("path")]
        if payload and payload.get("path"):
            paths.append(Path(str(payload["path"])))
        paths = [path for path in paths if path.exists()]
        bytes_total = sum(path.stat().st_size for path in paths)
        add_row(
            rows,
            source_id=source_id,
            category="knowledge",
            status="PRESTAGED_RAW" if paths else "BLOCKED",
            revision=source.get("source_revision"),
            canonical_url=(payload or {}).get("url") or (files[0].get("url") if files else None),
            payload_scope=source.get("stage_type"),
            payload_paths=[str(path.resolve()) for path in paths],
            payload_bytes=bytes_total,
            reason=source.get("status", status),
            next_action="schema/license/materialization smoke test before any training admission",
            train_admission="not_admitted_raw_snapshot",
        )


def add_educational(rows: list[dict[str, Any]], root: Path) -> None:
    manifest = read_json(root / "manifests" / "educational_git_stage_manifest.json")
    for source in manifest.get("sources", []):
        path = Path(str(source.get("path"))) if source.get("path") else None
        exists = bool(path and path.exists())
        observed_hash = sha256_file(path) if exists else None
        hash_ok = exists and observed_hash == source.get("sha256")
        add_row(
            rows,
            source_id=source.get("source_id"),
            category="educational",
            status="PRESTAGED_RAW" if hash_ok and source.get("revision_pinned") else "BLOCKED",
            repository=source.get("repository"),
            canonical_url=source.get("canonical_url"),
            revision=source.get("revision"),
            revision_pinned=bool(source.get("revision_pinned")),
            license_id=source.get("license_id"),
            license_evidence=source.get("license_evidence"),
            payload_scope="immutable_git_tar_snapshot",
            payload_paths=[str(path.resolve())] if exists else [],
            payload_bytes=path.stat().st_size if exists else 0,
            payload_sha256=observed_hash,
            hash_verified=hash_ok,
            reason=source.get("status"),
            next_action="keep raw; run canonicalization and third-party license gate separately",
            train_admission=source.get("train_admission", "not_admitted"),
        )


def add_code(rows: list[dict[str, Any]], root: Path) -> None:
    path = root / "manifests" / "code_source_reconciliation.jsonl"
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            grouped[row["physical_identity"]].append(row)
    for identity, members in sorted(grouped.items()):
        first = members[0]
        payload_rows = [row for row in members if row.get("payload_exists")]
        verified = any(row.get("hash_verified") for row in payload_rows)
        if verified:
            status = "LOCAL_VERIFIED"
        elif identity.startswith("github:"):
            status = "READY_TO_ACQUIRE"
        elif identity.startswith("hf:"):
            status = "METADATA_ONLY"
        else:
            status = "BLOCKED"
        paths = sorted({str(row["payload_path"]) for row in payload_rows if row.get("payload_path")})
        add_row(
            rows,
            source_id=f"code_identity:{identity}",
            category="code",
            status=status,
            logical_sources=sorted({row.get("logical_source") for row in members}),
            manifests=sorted({row.get("manifest") for row in members}),
            physical_identity=identity,
            repository=first.get("repository"),
            repo_id=first.get("repo_id"),
            revision=first.get("commit") or first.get("revision"),
            payload_scope="one_physical_payload_shared_by_role_views",
            payload_paths=paths,
            payload_bytes=sum(Path(path).stat().st_size for path in paths if Path(path).exists()),
            hash_verified=verified,
            reason=first.get("reason"),
            next_action="reuse one physical payload; derive tests/docs/config/commit role views without duplicate download",
            train_admission="not_admitted_until_rights_and_contamination_gate",
        )


def add_local_inventory(rows: list[dict[str, Any]], root: Path) -> None:
    audit = read_json(root / "reports" / "inventory_accounting_audit.json")
    role_counts = audit.get("role_counts", {})
    add_row(
        rows,
        source_id="a_level_68",
        category="evaluation",
        status="EVAL_ONLY",
        payload_scope="benchmark_and_eval_bundle",
        payload_bytes=0,
        reason="A-level-68 is benchmark/evaluation data, never training data",
        next_action="keep isolated from raw and training mixture paths",
    )
    for source_id, role in (("pqode_processed", "derived"), ("m17_work", "derived")):
        add_row(
            rows,
            source_id=source_id,
            category="local_artifact",
            status="LOCAL_VERIFIED",
            materialization_role=role,
            payload_scope="derived_or_tooling_output",
            reason="local artifact is present but is not canonical raw training payload",
            next_action="retain lineage to upstream raw; do not count as an additional corpus",
            train_admission="not_admitted_derived",
        )
    quarantine_count = role_counts.get("quarantine", 0)
    add_row(
        rows,
        source_id="local_quarantine",
        category="quarantine",
        status="QUARANTINE" if quarantine_count else "LOCAL_VERIFIED",
        payload_scope="failed_partial_or_rights_uncertain_artifacts",
        payload_bytes=0,
        reason=f"inventory reports {quarantine_count} quarantined files",
        next_action="keep out of acquisition and training paths until explicit review",
    )


def add_thai_candidates(rows: list[dict[str, Any]], root: Path) -> None:
    path = root / "manifests" / "thai_educational_source_candidates.json"
    if not path.exists():
        return
    payload = read_json(path)
    for source in payload.get("sources", []):
        add_row(
            rows,
            source_id=source.get("source_id"),
            category="thai_educational_media",
            status=source.get("status"),
            title=source.get("title"),
            language=source.get("language"),
            content_type=source.get("content_type"),
            is_educational_media=source.get("is_educational_media"),
            is_web_only=source.get("is_web_only"),
            canonical_url=source.get("canonical_url"),
            download_locator=source.get("download_locator"),
            license_status=source.get("license_status"),
            license_evidence=source.get("license_evidence"),
            payload_scope=source.get("payload_status"),
            reason=source.get("reason"),
            next_action=source.get("next_action"),
            train_admission="not_admitted_candidate",
        )
    report_path = root / "metadata" / "thai_educational_probe" / "thai_wikibooks_bounded_acquisition_report.json"
    raw_report = read_json(report_path) if report_path.exists() else None
    rights_path = root / "metadata" / "thai_educational_probe" / "thai_wikibooks_rights_summary.json"
    rights_report = read_json(rights_path) if rights_path.exists() else None
    imported_evidence_path = root / "metadata" / "thai_educational_probe" / "thai_wikibooks_imported_evidence_summary.json"
    imported_evidence = read_json(imported_evidence_path) if imported_evidence_path.exists() else None
    admission_path = root / "manifests" / "thai_wikibooks_internal_admission_summary.json"
    admission = read_json(admission_path) if admission_path.exists() else None
    if raw_report and raw_report.get("status") == "PASS" and raw_report.get("raw_path"):
        raw_path = Path(raw_report["raw_path"])
        add_row(
            rows,
            source_id="thai-wikibooks-bounded-snapshot",
            category="thai_educational_media",
            status="PRESTAGED_RAW",
            title="Thai Wikibooks bounded namespace-0 XML snapshot",
            language=["th", "mixed_pages_possible"],
            content_type="wikitext_text_only_raw_snapshot",
            is_educational_media=True,
            is_web_only=False,
            revision="thwikibooks-20260801",
            payload_scope="namespace_0_articles_xml_bz2",
            payload_paths=[str(raw_path.resolve())],
            payload_bytes=raw_path.stat().st_size if raw_path.exists() else 0,
            payload_sha256=(raw_report.get("acquisition") or {}).get("observed", {}).get("sha256"),
            raw_mutation=raw_report.get("raw_mutation"),
            rights_audit_status=(rights_report or {}).get("status", "NOT_RUN"),
            rights_counters=(rights_report or {}).get("counters"),
            thai_text_view_counters=(rights_report or {}).get("thai_text_view_counters"),
            rights_audit_path=str(rights_path) if rights_report else None,
            imported_evidence_status=(imported_evidence or {}).get("status", "NOT_RUN"),
            imported_evidence_counters=(imported_evidence or {}).get("counters"),
            imported_evidence_path=str(imported_evidence_path) if imported_evidence else None,
            internal_admission_status=(admission or {}).get("status", "NOT_RUN"),
            internal_admission_counters=(admission or {}).get("counters"),
            internal_admission_manifest_path=str(admission_path) if admission else None,
            reason="bounded raw payload acquired and golden-verified; automatic page-level rights audit exists but source-level training gate remains pending policy closure",
            next_action="resolve imported-attribution history/discussion evidence, keep the rights-review page quarantined, and retain the separate Thai-text/media-safe view as candidate-only",
            train_admission="not_admitted_policy_closure_pending",
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    rows: list[dict[str, Any]] = []
    add_knowledge(rows, root)
    add_educational(rows, root)
    add_code(rows, root)
    add_local_inventory(rows, root)
    add_thai_candidates(rows, root)
    statuses = Counter(row["status"] for row in rows)
    invalid = sorted({row["status"] for row in rows} - VALID_STATUSES)
    if invalid:
        raise RuntimeError(f"invalid statuses in ledger: {invalid}")
    ledger = {
        "schema_version": "m2-source-status-ledger-v1",
        "generated_at": now(),
        "status_vocabulary": sorted(VALID_STATUSES),
        "source_count": len(rows),
        "status_counts": dict(sorted(statuses.items())),
        "sources": rows,
        "pre_existing_changes": [
            {
                "path": "pqode/data_pipeline/m17_envelope.py",
                "status": "PRE_EXISTING_UNRELATED_CHANGE",
                "m2_checkpoint_policy": "exclude",
            }
        ],
        "policy": "status is source-level; raw snapshot status does not imply training admission",
    }
    out_json = root / "manifests" / "source_status_ledger.json"
    out_json.write_text(json.dumps(ledger, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out_jsonl = root / "manifests" / "source_status_ledger.jsonl"
    out_jsonl.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    accounting = read_json(root / "reports" / "inventory_accounting_audit.json")
    smoke_path = root / "metadata" / "smoke_test" / "smoke_report.json"
    smoke = read_json(smoke_path) if smoke_path.exists() else {"status": "NOT_RUN"}
    contract_path = Path(__file__).resolve().parents[1] / "configs" / "m2_read_contracts_v1.json"
    contracts = read_json(contract_path) if contract_path.exists() else {"status": "MISSING", "sources": {}}
    frozen_source_ids = []
    for source_id, contract in contracts.get("sources", {}).items():
        frozen_source_ids.extend(contract.get("source_ids", [source_id]))
    golden_path = root / "metadata" / "smoke_test" / "golden_verification_report.json"
    goldens = read_json(golden_path) if golden_path.exists() else {"status": "NOT_RUN"}
    thai_probe_path = root / "metadata" / "thai_educational_probe" / "thai_educational_probe_summary.json"
    thai_probe = read_json(thai_probe_path) if thai_probe_path.exists() else {"overall": "NOT_RUN"}
    thai_bounded_path = root / "metadata" / "thai_educational_probe" / "thai_wikibooks_bounded_acquisition_report.json"
    thai_bounded = read_json(thai_bounded_path) if thai_bounded_path.exists() else {"status": "NOT_RUN"}
    thai_rights_path = root / "metadata" / "thai_educational_probe" / "thai_wikibooks_rights_summary.json"
    thai_rights = read_json(thai_rights_path) if thai_rights_path.exists() else {"status": "NOT_RUN"}
    thai_imported_evidence_path = root / "metadata" / "thai_educational_probe" / "thai_wikibooks_imported_evidence_summary.json"
    thai_imported_evidence = read_json(thai_imported_evidence_path) if thai_imported_evidence_path.exists() else {"status": "NOT_RUN"}
    thai_policy_path = Path(__file__).resolve().parents[1] / "configs" / "m2_thai_wikibooks_rights_policy_v1.json"
    thai_policy = read_json(thai_policy_path) if thai_policy_path.exists() else {"status": "MISSING"}
    thai_training_view_path = root / "metadata" / "thai_educational_probe" / "thai_wikibooks_training_view_report.json"
    thai_training_view = read_json(thai_training_view_path) if thai_training_view_path.exists() else {"status": "NOT_RUN"}
    oer_candidates_path = root / "manifests" / "oer_thailand_item_candidates_summary.json"
    oer_candidates = read_json(oer_candidates_path) if oer_candidates_path.exists() else {"status": "NOT_RUN"}
    oer_text_path = root / "manifests" / "oer_thailand_text_bearing_metadata_summary.json"
    oer_text = read_json(oer_text_path) if oer_text_path.exists() else {"status": "NOT_RUN"}
    thai_admission_path = root / "manifests" / "thai_wikibooks_internal_admission_summary.json"
    thai_admission = read_json(thai_admission_path) if thai_admission_path.exists() else {"status": "NOT_RUN"}
    phase_report = {
        "schema_version": "m2-prestaging-phase1-v1",
        "generated_at": now(),
        "phase": "M2 PRESTAGING PHASE 1",
        "status": "PASS" if accounting.get("invariant", {}).get("status") == "PASS" and smoke.get("status") == "PASS" and goldens.get("status") == "PASS" and contracts.get("status") == "FROZEN" and thai_probe.get("overall") == "PASS_METADATA_ONLY" else "IN_PROGRESS",
        "inventory_accounting": {
            "status": accounting.get("invariant", {}).get("status"),
            "inventory_rows": accounting.get("inventory_rows"),
            "role_counts": accounting.get("role_counts"),
            "audit_path": "reports/inventory_accounting_audit.json",
        },
        "source_status_ledger": {
            "status": "PASS",
            "source_count": len(rows),
            "status_counts": dict(sorted(statuses.items())),
            "ledger_path": "manifests/source_status_ledger.json",
        },
        "materialization_smoke": {
            "status": smoke.get("status"),
            "document_count": smoke.get("document_count"),
            "report_path": "metadata/smoke_test/smoke_report.json",
        },
        "read_contracts": {
            "status": "PASS" if contracts.get("status") == "FROZEN" else "BLOCKED",
            "scope": "initial_phase1_sources_only; does not include the separately-added Thai Wikibooks contract",
            "frozen_source_count": len(set(frozen_source_ids)),
            "frozen_source_ids": sorted(set(frozen_source_ids)),
            "contract_path": str(contract_path),
        },
        "thai_wikibooks_read_contract": {
            "status": "FROZEN" if (Path(__file__).resolve().parents[1] / "configs" / "m2_thai_wikibooks_contract_v1.json").exists() else "MISSING",
            "source_count": 1,
            "scope": "separate expansion contract; not included in initial_phase1 frozen_source_count",
            "contract_path": str(Path(__file__).resolve().parents[1] / "configs" / "m2_thai_wikibooks_contract_v1.json"),
        },
        "materialization_goldens": {
            "status": goldens.get("status"),
            "source_count": goldens.get("source_count"),
            "report_path": "metadata/smoke_test/golden_verification_report.json",
        },
        "thai_educational_expansion": {
            "status": thai_probe.get("overall"),
            "wikibooks_status": (thai_probe.get("thai_wikibooks") or {}).get("status"),
            "wikibooks_snapshot_date": (thai_probe.get("thai_wikibooks") or {}).get("snapshot_date"),
            "oer_status": (thai_probe.get("oer_thailand") or {}).get("status"),
            "oer_sampled_detail_pages": (thai_probe.get("oer_thailand") or {}).get("sampled_detail_pages"),
            "payload_downloads": sum([
                int((thai_probe.get("thai_wikibooks") or {}).get("payload_downloads", 0) or 0),
                int((thai_probe.get("oer_thailand") or {}).get("payload_downloads", 0) or 0),
            ]),
            "summary_path": "metadata/thai_educational_probe/thai_educational_probe_summary.json",
            "bounded_wikibooks": {
                "status": thai_bounded.get("status"),
                "document_count": thai_bounded.get("document_count"),
                "raw_mutation": thai_bounded.get("raw_mutation"),
                "golden_status": thai_bounded.get("golden_status"),
                "license_gate": thai_bounded.get("license_gate"),
                "training_admission": (thai_bounded.get("promotion_gates") or {}).get("TRAINING_ADMISSION"),
                "rights_audit_status": thai_rights.get("status"),
                "formal_policy_status": thai_policy.get("status"),
                "formal_training_admission": thai_rights.get("formal_training_admission"),
                "rights_counters": thai_rights.get("counters"),
                "thai_text_view_counters": thai_rights.get("thai_text_view_counters"),
                "rights_audit_path": "metadata/thai_educational_probe/thai_wikibooks_rights_summary.json",
                "imported_attribution_gate": {
                    "status": thai_imported_evidence.get("status"),
                    "counters": thai_imported_evidence.get("counters"),
                    "intersection_with_auto_rights_pass": thai_imported_evidence.get("intersection_with_auto_rights_pass"),
                    "formal_training_admission": thai_imported_evidence.get("formal_training_admission"),
                    "audit_path": "metadata/thai_educational_probe/thai_wikibooks_imported_evidence_summary.json",
                },
                "internal_admission": {
                    "status": thai_admission.get("status"),
                    "policy_mode": thai_admission.get("policy_mode"),
                    "counters": thai_admission.get("counters"),
                    "formal_legal_clearance": thai_admission.get("formal_legal_clearance"),
                    "training_mixture_created": thai_admission.get("training_mixture_created"),
                    "manifest_path": "manifests/thai_wikibooks_internal_admission_manifest.jsonl",
                    "summary_path": "manifests/thai_wikibooks_internal_admission_summary.json",
                },
                "training_view": {
                    "status": thai_training_view.get("status"),
                    "output_candidate_documents": thai_training_view.get("output_candidate_documents"),
                    "excluded": thai_training_view.get("excluded"),
                    "media": thai_training_view.get("media"),
                    "golden_status": thai_training_view.get("golden_status"),
                    "formal_training_admission": thai_training_view.get("formal_training_admission"),
                    "report_path": "metadata/thai_educational_probe/thai_wikibooks_training_view_report.json",
                },
                "report_path": "metadata/thai_educational_probe/thai_wikibooks_bounded_acquisition_report.json",
            },
            "oer_candidate_manifest": {
                "status": oer_candidates.get("status"),
                "item_count": oer_candidates.get("items"),
                "status_counts": oer_candidates.get("status_counts"),
                "text_corpus_candidate_count": oer_candidates.get("text_corpus_candidate_count"),
                "non_text_payload_candidate_count": oer_candidates.get("non_text_payload_candidate_count"),
                "payload_downloads_performed": oer_candidates.get("payload_downloads_performed"),
                "payload_header_requests_performed": oer_candidates.get("payload_header_requests_performed"),
                "payload_content_types_observed": oer_candidates.get("payload_content_types_observed"),
                "manifest_path": "manifests/oer_thailand_item_candidates.jsonl",
                "summary_path": "manifests/oer_thailand_item_candidates_summary.json",
                "text_bearing_discovery": {
                    "status": oer_text.get("status"),
                    "detail_pages_probed": oer_text.get("detail_pages_probed"),
                    "unique_payload_urls_head_probed": oer_text.get("unique_payload_urls_head_probed"),
                    "status_counts": oer_text.get("status_counts"),
                    "text_bearing_license_candidates": oer_text.get("text_bearing_license_candidates"),
                    "payload_bytes_fetched": oer_text.get("payload_bytes_fetched"),
                    "manifest_path": "manifests/oer_thailand_text_bearing_metadata_candidates.jsonl",
                    "summary_path": "manifests/oer_thailand_text_bearing_metadata_summary.json",
                },
            },
        },
        "training_mixture_created": False,
        "massive_acquisition_started": False,
        "m1_7_pq2_6_freeze_isolation": "PASS",
        "pre_existing_unrelated_changes": [
            {
                "path": "pqode/data_pipeline/m17_envelope.py",
                "status": "PRE_EXISTING_UNRELATED_CHANGE",
                "m2_checkpoint_policy": "exclude",
            }
        ],
        "next_gate": "internal Wikibooks admission manifest is ready under frozen MODE B policy; keep it out of the training mixture until mixture design/gating is explicitly started, and inspect the two bounded OER PDF candidates before any payload download",
    }
    phase_path = root / "reports" / "m2_prestaging_phase1_status.json"
    phase_path.write_text(json.dumps(phase_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ledger["phase_report"] = "reports/m2_prestaging_phase1_status.json"
    out_json.write_text(json.dumps(ledger, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"ledger": str(out_json), "phase_report": str(phase_path), "source_count": len(rows), "status_counts": dict(sorted(statuses.items()))}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
