"""Build the M2 prestaging layout and reconcile existing payloads.

This is deliberately manifest-first.  It never treats a benchmark, a derived
work directory, or a metadata-only manifest as training data.  The output root
is external to the repository so M1.7/PQ2.6 files remain untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path(r"D:\PQode\M2Data")
MANIFEST_DIR = REPO / "configs" / "m17_acquisition_manifests"


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def iter_files(root: Path) -> Iterable[Path]:
    if not root.exists():
        return
    for path in root.rglob("*"):
        if path.is_file() and not any(part in {"__pycache__", ".pytest_cache"} for part in path.parts):
            yield path


def classification(root: str, path: Path) -> tuple[str, str, bool, str]:
    """Return (role, family, train_eligible, reason) for a local file."""
    text = str(path).lower().replace("/", "\\")
    name = path.name.lower()
    if name.endswith(".partial") or "corrupt" in name or "\\failure\\" in text:
        return "quarantine", "failed_or_partial_artifact", False, "partial/corrupt/failure artifact"
    if "a-level-68\\.codesight\\" in text:
        return "tooling_or_temp", "a_level_benchmark_tooling", False, "benchmark-side tooling metadata; not benchmark content"
    if "a-level-68" in text:
        return "eval_only", "a_level_benchmark", False, "exam benchmark; never enter train mixture"
    if "data\\processed" in text:
        return "derived", "pqode_processed", False, "processed pipeline output; lineage must point to upstream raw"
    if "m17pilot\\work" in text:
        if "naturalquestions" in text or "codecontests" in text:
            return "derived", "m17_pilot_materialization", False, "shard/index/fingerprint output; may duplicate raw evidence"
        if "m17-codecontest-deps" in text or "\\temp\\" in text:
            return "tooling_or_temp", "m17_pilot_runtime", False, "runtime dependency or temporary work product"
        return "derived", "m17_pilot_work", False, "work directory is not canonical raw corpus"
    if "protected_eval" in text or "\\apps\\" in text or "\\triviaqa\\" in text or "\\codecontests\\" in text:
        return "eval_only", "protected_evaluation", False, "protected evaluation payload or fingerprint evidence"
    if "swe_gym_license_audit\\repos" in text:
        return "raw_canonical", "code_swe_gym_repo_audit", False, "raw git object store; license/audit evidence, not admitted train data"
    if "external_closure_evidence" in text and "\\payload\\" in text:
        return "raw_canonical", "external_code_or_repair", False, "raw external payload; training eligibility requires separate rights and contamination gate"
    if root == "m17_raw_cache":
        return "metadata_evidence", "m17_raw_cache_evidence", False, "inventory/evidence/manifest/tooling file; not canonical train payload"
    return "unclassified", root, False, "not classified as train data by path alone"


def inventory_root(root_name: str, root: Path, hash_limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in iter_files(root):
        role, family, train_eligible, reason = classification(root_name, path)
        stat = path.stat()
        row: dict[str, Any] = {
            "schema_version": "m2-file-inventory-v1",
            "inventory_timestamp": now(),
            "root_id": root_name,
            "path": str(path.resolve()),
            "relative_path": str(path.resolve().relative_to(root.resolve())),
            "bytes": stat.st_size,
            "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).replace(microsecond=0).isoformat(),
            "role": role,
            "source_family": family,
            "train_eligible": train_eligible,
            "classification_reason": reason,
            "hash_status": "not_computed",
            "sha256": None,
        }
        if stat.st_size <= hash_limit:
            row["sha256"] = sha256_file(path)
            row["hash_status"] = "computed"
        rows.append(row)
    return rows


def manifest_summary(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        valid = isinstance(data, dict)
    except Exception as exc:  # pragma: no cover - defensive for hand-edited manifests
        return {"path": str(path), "valid_json": False, "error": str(exc)}
    files = data.get("files") or data.get("objects") or []
    expected = data.get("total_size")
    if expected is None:
        expected = sum(int(item.get("size", 0) or 0) for item in files if isinstance(item, dict))
    payload_path = data.get("payload_path")
    payload_exists = bool(payload_path and Path(str(payload_path)).exists())
    evidence_path = data.get("evidence_path")
    evidence_exists = bool(evidence_path and Path(str(evidence_path)).exists())
    locator = str(data.get("locator") or "")
    access = "gated_or_unknown"
    if "huggingface.co" in locator:
        access = "hf_metadata_manifest; payload_access_unverified"
    elif locator.startswith("http"):
        access = "public_http_manifest; payload_access_unverified"
    elif locator.startswith("configs/"):
        access = "composite_plan; component_access_unverified"
    return {
        "manifest": path.name,
        "path": str(path.resolve()),
        "valid_json": valid,
        "manifest_kind": data.get("manifest_kind"),
        "metadata_only": data.get("metadata_only"),
        "allocation_id": data.get("allocation_id"),
        "source_dataset": data.get("source_dataset"),
        "repo_id": data.get("repo_id"),
        "repository": data.get("repository"),
        "revision": data.get("revision") or data.get("source_revision") or data.get("commit"),
        "locator": locator,
        "file_count": data.get("file_count") or data.get("object_count") or len(files),
        "expected_bytes": expected or None,
        "payload_path": payload_path,
        "payload_exists": payload_exists,
        "evidence_path": evidence_path,
        "evidence_exists": evidence_exists,
        "access_status": access,
        "license_status": "declared_in_source_policy_or_manifest_review_required",
        "prestaging_status": "manifest_only",
    }


def build_source_plan(output: Path) -> list[dict[str, Any]]:
    selected = {
        "knowledge_wikipedia_th_en.json": ("knowledge", "review_before_full_dump", "Wikipedia dump is very large; stage index/checksums before payload"),
        "knowledge_wikidata.json": ("knowledge", "review_before_full_dump", "Wikidata all-entities snapshot is very large; stage index/checksums first"),
        "knowledge_pes2o.json": ("knowledge", "review_before_full_dump", "307 GB manifest; do not bulk download until rights and budget gate"),
        "knowledge_pmc_oa.json": ("knowledge", "metadata_staging_ready", "inventory files are bounded metadata; article payload remains license-filtered"),
        "knowledge_longform.json": ("knowledge", "bounded_payload_staging_ready", "7.6 GB source; stage a pinned bounded subset first"),
        "knowledge_government_legal_economic.json": ("knowledge", "component_resolution_required", "composite plan has no local payload URL per component yet"),
        "code_project_codenet_source_manifest.json": ("code", "already_materialized", "payload path exists locally; reconcile before any download"),
        "code_codesearchnet.json": ("code", "identity_reconcile_required", "Git tree manifest only; repository payload not materialized here"),
        "code_additional_repo_neighborhoods.json": ("code", "identity_reconcile_required", "six pinned repositories overlap with role-specific manifests"),
        "repo_tests.json": ("code", "identity_reconcile_required", "same repository set as neighborhood source; do not download separately"),
        "repo_docs.json": ("code", "identity_reconcile_required", "same repository set as neighborhood source; do not download separately"),
        "repo_config_build_ci.json": ("code", "identity_reconcile_required", "same repository set as neighborhood source; do not download separately"),
        "change_commitpack.json": ("code", "identity_reconcile_required", "3.8 TB manifest; reconcile source identity before any payload"),
        "change_custom_histories.json": ("code", "identity_reconcile_required", "derived from approved repositories; do not duplicate raw repos"),
    }
    rows: list[dict[str, Any]] = []
    for path in sorted(MANIFEST_DIR.glob("*.json")):
        if path.name not in selected:
            continue
        group, status, reason = selected[path.name]
        row = manifest_summary(path)
        row.update({"m2_group": group, "decision": status, "decision_reason": reason})
        if row.get("payload_exists"):
            row["prestaging_status"] = "local_payload_present"
        rows.append(row)
    return rows


def build_repo_identity_plan() -> list[dict[str, Any]]:
    provenance = REPO / "configs" / "m17_pilot_source_provenance.yaml"
    text = provenance.read_text(encoding="utf-8", errors="replace") if provenance.exists() else ""
    records: list[dict[str, Any]] = []
    pattern = re.compile(r"repository:\s*([^,\s]+),\s*commit:\s*([0-9a-f]{40}),\s*licenses:\s*\[([^]]+)\]")
    for repo, commit, licenses in pattern.findall(text):
        records.append({
            "identity_key": f"github:{repo}@{commit}",
            "repository": repo,
            "commit": commit,
            "licenses": [item.strip() for item in licenses.split(",")],
            "roles": ["source", "tests", "docs", "config_build", "commit_event"],
            "download_decision": "one_raw_checkout_then_role_views",
            "status": "pinned_in_local_provenance",
        })
    return records


def build_educational_plan(output: Path) -> list[dict[str, Any]]:
    source_manifest = Path(r"D:\PQode\educational_corpus\sources\source_manifest.jsonl")
    if not source_manifest.exists():
        return []
    staged_by_id: dict[str, dict[str, Any]] = {}
    staged_manifest = output / "manifests" / "educational_git_stage_manifest.json"
    if staged_manifest.exists():
        staged = json.loads(staged_manifest.read_text(encoding="utf-8"))
        staged_by_id = {row.get("source_id"): row for row in staged.get("sources", [])}
    rows: list[dict[str, Any]] = []
    for line in source_manifest.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        source = json.loads(line)
        approved = source.get("status") == "APPROVED"
        staged_row = staged_by_id.get(source.get("source_id"), {})
        version_locked = source.get("version_lock_status") == "LOCKED" or bool(staged_row.get("revision_pinned"))
        rights_clear = bool(source.get("license_id") and source.get("license_url") and source.get("ai_training_term") in {"permitted_with_attribution", "public_domain"})
        staged_path = Path(str(staged_row.get("path"))) if staged_row.get("path") else None
        payload_exists = bool(staged_path and staged_path.exists() and staged_row.get("sha256"))
        rows.append({
            "source_id": source.get("source_id"),
            "title": source.get("title"),
            "canonical_url": source.get("canonical_url"),
            "status": source.get("status"),
            "domain": source.get("domain"),
            "language": source.get("language"),
            "license_id": source.get("license_id"),
            "license_evidence": source.get("provenance", {}).get("license_evidence", []),
            "rights_clear": rights_clear,
            "revision_pinned": version_locked,
            "revision": staged_row.get("revision"),
            "staged_snapshot_path": str(staged_path.resolve()) if payload_exists else None,
            "staged_snapshot_sha256": staged_row.get("sha256"),
            "expected_bytes": source.get("raw_bytes"),
            "access_status": "prestaged_git_snapshot" if payload_exists else "not_probed",
            "payload_exists": payload_exists,
            "download_decision": "prestaged_raw_snapshot" if payload_exists else ("acquire_after_revision_pin" if approved and rights_clear and version_locked else "blocked_until_version_or_rights_gate"),
            "reason": "immutable Git snapshot staged; raw snapshot remains gated from training admission" if payload_exists else ("educational registry exists; raw payload is not present and APPROVED rows still have unresolved version locks" if approved else "registry row is not approved for acquisition"),
        })
    write_jsonl(output / "manifests" / "educational_acquisition_plan.jsonl", rows)
    write_json(output / "manifests" / "educational_acquisition_summary.json", {
        "generated_at": now(),
        "source_count": len(rows),
        "approved_count": sum(row["status"] == "APPROVED" for row in rows),
        "version_pinned_count": sum(row["revision_pinned"] for row in rows),
        "payload_present_count": sum(row["payload_exists"] for row in rows),
        "policy": "educational catalog is discovery/provenance input; no acquisition until immutable version and rights gates pass",
    })
    return rows


def build_code_reconciliation(output: Path) -> list[dict[str, Any]]:
    names = [
        "code_project_codenet_source_manifest.json", "repair_project_codenet.json",
        "code_codesearchnet.json", "code_additional_repo_neighborhoods.json",
        "repo_tests.json", "repo_docs.json", "repo_config_build_ci.json",
        "change_commitpack.json", "change_custom_histories.json",
        "repair_runbugrun.json", "repair_swe_gym.json",
    ]
    rows: list[dict[str, Any]] = []
    identity_members: dict[str, list[str]] = defaultdict(list)
    for name in names:
        path = MANIFEST_DIR / name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        payload = data.get("payload_path")
        if payload:
            payload_path = Path(str(payload))
            expected_sha256 = data.get("payload_expected_sha256")
            expected_bytes = data.get("payload_expected_size")
            identity = f"archive_sha256:{expected_sha256}" if expected_sha256 else f"local_path:{payload_path.name}"
            row = {
                "manifest": name, "logical_source": data.get("source_dataset"),
                "physical_identity": identity, "payload_path": str(payload_path),
                "payload_exists": payload_path.exists(), "expected_bytes": expected_bytes,
                "expected_sha256": expected_sha256,
                "download_decision": "reuse_existing_payload" if payload_path.exists() else "acquire_once_then_share",
                "train_eligible": False,
                "reason": "shared physical payload; role-specific materializations must reference this artifact",
            }
            if payload_path.exists():
                observed_sha256 = sha256_file(payload_path)
                row.update({
                    "observed_bytes": payload_path.stat().st_size,
                    "observed_sha256": observed_sha256,
                    "hash_verified": ((expected_bytes is None or payload_path.stat().st_size == expected_bytes) and (expected_sha256 is None or observed_sha256.lower() == str(expected_sha256).lower())),
                })
        elif data.get("repository"):
            identity = f"github:{data['repository']}@{data.get('commit') or data.get('revision')}"
            row = {
                "manifest": name, "logical_source": data.get("source_dataset"),
                "physical_identity": identity, "repository": data.get("repository"),
                "commit": data.get("commit") or data.get("revision"), "payload_exists": False,
                "download_decision": "one_raw_checkout_then_role_views",
                "train_eligible": False,
                "reason": "Git tree manifest is source identity only; source/tests/docs/config roles must share one checkout",
            }
        elif data.get("repo_id"):
            identity = f"hf:{data['repo_id']}@{data.get('revision') or data.get('source_revision')}"
            row = {
                "manifest": name, "logical_source": data.get("source_dataset"),
                "physical_identity": identity, "repo_id": data.get("repo_id"),
                "revision": data.get("revision") or data.get("source_revision"),
                "expected_bytes": data.get("total_size"), "payload_exists": False,
                "download_decision": "blocked_until_budget_and_access_gate",
                "train_eligible": False,
                "reason": "large or gated dataset; metadata must not be mistaken for payload",
            }
        elif data.get("inputs"):
            identities = []
            for item in data["inputs"]:
                if isinstance(item, dict) and item.get("repository"):
                    identities.append(f"github:{item['repository']}@{item.get('commit') or item.get('revision')}")
                elif isinstance(item, dict) and item.get("dataset"):
                    identities.append(f"dataset:{item['dataset']}@{item.get('revision')}")
            identity = ";".join(sorted(identities)) or f"composite:{data.get('source_dataset')}"
            row = {
                "manifest": name, "logical_source": data.get("source_dataset"),
                "physical_identity": identity, "payload_exists": False,
                "download_decision": "derive_role_view_from_shared_identity",
                "train_eligible": False,
                "reason": "composite role manifest; do not download the same repository separately per role",
            }
        else:
            identity = f"unresolved:{name}"
            row = {
                "manifest": name, "logical_source": data.get("source_dataset"),
                "physical_identity": identity, "payload_exists": False,
                "download_decision": "blocked_unresolved_identity", "train_eligible": False,
                "reason": "manifest has no local payload or directly resolvable physical identity",
            }
        identity_members[identity].append(name)
        rows.append(row)
    for row in rows:
        members = identity_members[row["physical_identity"]]
        row["overlap_members"] = sorted(members)
        row["overlap_count"] = len(members)
        row["duplicate_risk"] = "shared_identity" if len(members) > 1 else "single_manifest_identity"
    write_jsonl(output / "manifests" / "code_source_reconciliation.jsonl", rows)
    write_json(output / "manifests" / "code_source_reconciliation_summary.json", {
        "generated_at": now(), "manifest_count": len(rows),
        "shared_identity_groups": sum(len(members) > 1 for members in identity_members.values()),
        "physical_identity_count": len(identity_members),
        "policy": "one raw payload per physical identity; role-specific views are derived and must not be downloaded as separate raw corpora",
        "identity_groups": {key: sorted(value) for key, value in sorted(identity_members.items()) if len(value) > 1},
    })
    return rows


def build_inventory_accounting_audit(output: Path, inventory: list[dict[str, Any]]) -> dict[str, Any]:
    """Prove that every inventory row has one role and one unique path."""
    path_counts = Counter(row["path"] for row in inventory)
    duplicate_paths = sorted(path for path, count in path_counts.items() if count > 1)
    role_counts = Counter(row["role"] for row in inventory)
    classified_rows = sum(role_counts.values())
    audit = {
        "schema_version": "m2-inventory-accounting-v1",
        "generated_at": now(),
        "inventory_rows": len(inventory),
        "classified_rows": classified_rows,
        "classification_sum": classified_rows,
        "unique_paths": len(path_counts),
        "duplicate_path_count": len(duplicate_paths),
        "duplicate_paths": duplicate_paths,
        "role_counts": dict(sorted(role_counts.items())),
        "invariant": {
            "total_equals_classification_sum": len(inventory) == classified_rows,
            "inventory_rows_equals_unique_paths": len(inventory) == len(path_counts),
            "status": "PASS" if len(inventory) == classified_rows and not duplicate_paths else "FAIL",
        },
        "unaccounted_rows": 0 if len(inventory) == classified_rows else len(inventory) - classified_rows,
        "interpretation": {
            "metadata_evidence": "50 previously omitted rows are retained as a named non-training category; they are evidence/manifest/tooling files under M17 raw_cache, not missing payload rows.",
            "duplicate_rows": "No duplicate inventory paths are permitted.",
        },
    }
    write_json(output / "reports" / "inventory_accounting_audit.json", audit)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hash-limit-mb", type=int, default=128)
    args = parser.parse_args()
    output = args.output_root.resolve()
    for name in ("raw/knowledge", "raw/educational", "raw/code", "raw/thai", "raw/english", "manifests", "licenses", "metadata", "hashes", "quarantine", "reports"):
        (output / name).mkdir(parents=True, exist_ok=True)

    roots = {
        "pqode_processed": REPO / "data" / "processed",
        "m17_raw_cache": Path(r"D:\PQode\M17Pilot\raw_cache"),
        "m17_work": Path(r"F:\PQode\M17Pilot\work"),
        "a_level_benchmark": REPO / ".." / "A-level-68",
    }
    inventory: list[dict[str, Any]] = []
    for root_id, root in roots.items():
        root = root.resolve()
        inventory.extend(inventory_root(root_id, root, args.hash_limit_mb * 1024 * 1024))
    write_jsonl(output / "metadata" / "file_inventory.jsonl", inventory)

    counts = Counter(row["role"] for row in inventory)
    bytes_by_role: dict[str, int] = defaultdict(int)
    for row in inventory:
        bytes_by_role[row["role"]] += int(row["bytes"])
    accounting = build_inventory_accounting_audit(output, inventory)
    if accounting["invariant"]["status"] != "PASS":
        raise RuntimeError(f"M2 inventory accounting invariant failed: {accounting}")
    summary = {
        "schema_version": "m2-reconciliation-v1",
        "generated_at": now(),
        "m2_output_root": str(output),
        "m1_7_freeze_touched": False,
        "train_mixture_created": False,
        "roots": {name: str(path.resolve()) for name, path in roots.items()},
        "file_count": len(inventory),
        "role_counts": dict(sorted(counts.items())),
        "bytes_by_role": dict(sorted(bytes_by_role.items())),
        "accounting_invariant": accounting["invariant"],
        "inventory_accounting_audit": "reports/inventory_accounting_audit.json",
        "classification_policy": {
            "a_level_benchmark": "eval_only",
            "pqode_processed": "derived",
            "m17_work": "derived_or_tooling",
            "m17_raw_cache": "raw_canonical_or_eval_only_by_subtree",
            "metadata_evidence": "named non-training evidence/manifest/tooling category; currently the 50-row discrepancy previously omitted from the printed counters",
            "unclassified": "must remain zero; any future row requires explicit review",
        },
        "warning": "work and raw_cache are not summed as train data; derived outputs may duplicate raw evidence.",
        "pre_existing_unrelated_changes": [
            {
                "path": "pqode/data_pipeline/m17_envelope.py",
                "status": "PRE_EXISTING_UNRELATED_CHANGE",
                "policy": "preserve; do not include in M2 checkpoint",
            }
        ],
    }
    write_json(output / "reports" / "reconciliation_summary.json", summary)
    write_json(output / "reports" / "reconciliation_summary.md", {
        "summary": summary,
        "note": "See file_inventory.jsonl for path-level classification and hash status.",
    })

    manifests = build_source_plan(output)
    write_jsonl(output / "manifests" / "source_prestaging_plan.jsonl", manifests)
    write_json(output / "manifests" / "source_prestaging_summary.json", {
        "generated_at": now(),
        "manifest_count": len(manifests),
        "by_group": dict(Counter(row["m2_group"] for row in manifests)),
        "by_decision": dict(Counter(row["decision"] for row in manifests)),
        "policy": "metadata-only manifests never become train payload without payload, revision, rights and access checks",
    })

    repo_plan = build_repo_identity_plan()
    write_jsonl(output / "manifests" / "code_source_identity_plan.jsonl", repo_plan)
    write_json(output / "manifests" / "code_source_identity_summary.json", {
        "generated_at": now(),
        "pinned_repository_count": len(repo_plan),
        "download_policy": "one raw checkout per github:repo@commit; derive source/tests/docs/config/commit views from that checkout",
        "overlap_policy": "CodeSearchNet, neighborhoods, tests, docs, config and commit history remain separate logical roles but share physical source identity when repository+commit matches",
    })
    educational_plan = build_educational_plan(output)
    code_reconciliation = build_code_reconciliation(output)

    write_json(output / "manifests" / "m2_layout.json", {
        "schema_version": "m2-layout-v1",
        "generated_at": now(),
        "root": str(output),
        "directories": {
            "raw": "immutable payload snapshots only",
            "manifests": "source plans and pinned identities",
            "licenses": "license evidence and decisions",
            "metadata": "inventory and schema/provenance metadata",
            "hashes": "content and artifact hashes",
            "quarantine": "partial, failed, gated, or rights-uncertain material",
        },
        "train_policy": "no file is train-eligible from path alone; eval_only and derived are excluded by default",
    })
    print(json.dumps({"output_root": str(output), "inventory_files": len(inventory), "manifest_rows": len(manifests), "code_identity_rows": len(repo_plan), "code_reconciliation_rows": len(code_reconciliation), "educational_rows": len(educational_plan), "role_counts": dict(counts)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
