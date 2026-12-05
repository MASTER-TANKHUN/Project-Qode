"""Fail-closed acquisition control plane for the frozen M1.7 recipe.

This module binds each allocation to an explicit adapter family, immutable
identity, cache key, and evidence expectations. It validates the execution
plan without downloading; payload adapters remain bounded and require an
explicit allow_download flag plus a caller-supplied selection.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .m17_pilot import PilotConfig, PilotStorage, _disk_usage_for_path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_VERSION = "m17-acquisition-registry-v1"


@dataclass(frozen=True)
class AdapterSpec:
    kind: str
    execution: str
    auth: str
    evidence: str
    payload_capable: bool
    materializer: str | None = None


#: Adapters a registry entry may name outright. The rules below infer an adapter
#: from the locator, which is fine while the URL scheme really does determine
#: how bytes are fetched. It stops being fine once two adapters can serve the
#: same scheme: `http_snapshot` downloads whole objects and `http_range_snapshot`
#: fetches bounded prefixes, and which one a source gets is a decision about
#: evidence — does this publisher honour Range, does this format decode from a
#: prefix — not something a hostname can answer.
DECLARABLE_ADAPTERS = {
    "http_range_snapshot": AdapterSpec(
        "http_range_snapshot", "data_pipeline.m17_execution.http_range_snapshot", "none",
        "immutable_object_manifest_required", True, None),
}


def _adapter_for(source: Mapping[str, Any]) -> AdapterSpec:
    dataset = str(source["source_dataset"])
    locator = str(source["acquisition_locator"])
    declared = source.get("acquisition_adapter")
    if declared:
        try:
            return DECLARABLE_ADAPTERS[str(declared)]
        except KeyError as exc:
            raise ValueError(
                f"{source['id']} declares acquisition_adapter={declared!r}, which is not a "
                "declarable adapter; an adapter that overrides the locator rules must be "
                "listed with its entrypoint before a registry entry can name it") from exc
    if dataset == "project_codenet":
        return AdapterSpec(
            "verified_archive_manifest", "data_pipeline.m17_execution.verified_archive_manifest", "none",
            "D:/PQode/M17Pilot/raw_cache/external_closure_evidence/heavy_acquisition/manifests/project_codenet_manifest_summary.json",
            True, None,
        )
    if dataset == "runbugrun":
        return AdapterSpec(
            "verified_release_manifest", "data_pipeline.m17_execution.verified_release_manifest", "none",
            "D:/PQode/M17Pilot/raw_cache/external_closure_evidence/runbugrun/v2/acquisition-manifest.json",
            True, None,
        )
    if dataset == "swe_gym_training_partition":
        return AdapterSpec(
            "verified_hf_artifact", "data_pipeline.m17_execution.verified_hf_artifact", "optional_hf_token",
            "D:/PQode/M17Pilot/raw_cache/external_closure_evidence/swe_gym_safe_yield/acquisition-manifest.json",
            True, None,
        )
    if dataset == "internally_generated_verified_derivatives":
        return AdapterSpec(
            "generated_freeze", "data_pipeline.m17_execution.generated_derivative", "none",
            locator,
            False, "data_pipeline.m17_execution.materialize_generated",
        )
    if locator.startswith("configs/"):
        return AdapterSpec(
            "composite_local_manifest", "data_pipeline.m17_execution.composite_local_manifest", "none",
            locator,
            False, "data_pipeline.m17_execution.materialize_composite",
        )
    if "huggingface.co" in locator:
        auth = "optional_hf_token" if dataset == "mathpile_commercial_unique_residual" else "none"
        return AdapterSpec("hf_dataset_revision", "data_pipeline.m17_execution.hf_dataset_revision", auth, "source_file_manifest_required", True, None)
    if locator.startswith("https://github.com/"):
        return AdapterSpec("git_commit_snapshot", "data_pipeline.m17_execution.git_commit_snapshot", "optional_github_token", "source_tree_manifest_required", True, None)
    if locator.startswith("https://"):
        return AdapterSpec("http_snapshot", "data_pipeline.m17_execution.http_snapshot", "none", "immutable_object_manifest_required", True, None)
    raise ValueError(f"no acquisition adapter rule for {source['id']}: {locator}")


def _cache_key(source: Mapping[str, Any], spec: AdapterSpec) -> str:
    payload = {
        "registry_version": REGISTRY_VERSION,
        "allocation_id": source["id"],
        "source_dataset": source["source_dataset"],
        "source_revision": source["immutable_revision"],
        "locator": source["acquisition_locator"],
        "adapter": spec.kind,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_registry(config: PilotConfig) -> dict[str, Any]:
    rows = []
    for source in config.sources:
        spec = _adapter_for(source.raw)
        manifest_path = ROOT / "configs" / "m17_acquisition_manifests" / f"{source.id}.json"
        if manifest_path.is_file():
            evidence = str(manifest_path.relative_to(ROOT)).replace("\\", "/")
        else:
            evidence = spec.evidence
        evidence_sha256 = _hash_file(manifest_path) if manifest_path.is_file() else None
        rows.append({
            "allocation_id": source.id,
            "source_dataset": source.raw["source_dataset"],
            "source_revision": source.raw["immutable_revision"],
            "locator": source.raw["acquisition_locator"],
            "adapter": spec.kind,
            "execution_entrypoint": spec.execution,
            "auth": spec.auth,
            "evidence": evidence,
            "payload_capable": spec.payload_capable,
            "materializer_entrypoint": spec.materializer,
            "cache_key": _cache_key(source.raw, spec),
            "expected_checksum": source.raw.get("checksum"),
            "expected_artifact_manifest_sha256": source.raw.get("artifact_manifest_sha256"),
            "evidence_sha256": evidence_sha256,
            "sampling_unit": source.raw.get("sampling_unit"),
            "selection_unit": source.raw.get("selection_unit"),
        })
    try:
        authoritative_config = str(config.path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        authoritative_config = str(config.path)
    return {"schema_version": "1.0", "registry_version": REGISTRY_VERSION,
            "authoritative_config": authoritative_config, "allocations": rows}


def _resolve_ref(ref: str) -> Path | None:
    path = ref.split("#", 1)[0]
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    return candidate


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _entrypoint_exists(value: str) -> bool:
    """Check the registered callable without executing it or importing payloads."""

    try:
        module_name, attribute = value.rsplit(".", 1)
        return hasattr(importlib.import_module(module_name), attribute)
    except (ImportError, ValueError):
        return False


def _acquisition_entrypoint(adapter: str) -> str | None:
    """Name the callable that turns a validated plan into local bytes."""

    from .m17_execution import ACQUISITION_ENTRYPOINTS

    function = ACQUISITION_ENTRYPOINTS.get(adapter)
    if function is None:
        return None
    return f"{function.__module__}.{function.__qualname__}"


def validate_registry(
    config: PilotConfig,
    registry: Mapping[str, Any],
    *, storage: PilotStorage,
    require_payload_evidence: bool = True,
    stage_total_bytes: int | None = None,
) -> dict[str, Any]:
    rows = registry.get("allocations")
    blockers: list[str] = []
    if registry.get("registry_version") != REGISTRY_VERSION:
        blockers.append("registry_version mismatch")
    if not isinstance(rows, list):
        blockers.append("allocations is not a list")
        rows = []
    by_id = {str(row.get("allocation_id")): row for row in rows if isinstance(row, Mapping)}
    expected_ids = {source.id for source in config.sources}
    missing = sorted(expected_ids - set(by_id))
    extra = sorted(set(by_id) - expected_ids)
    blockers.extend(f"missing allocation mapping: {value}" for value in missing)
    blockers.extend(f"non-authoritative allocation mapping: {value}" for value in extra)
    results = []
    auth_required = []
    for source in config.sources:
        row = by_id.get(source.id)
        if row is None:
            continue
        problems: list[str] = []
        spec = _adapter_for(source.raw)
        for field, expected in (("source_dataset", source.raw["source_dataset"]),
                                ("source_revision", source.raw["immutable_revision"]),
                                ("locator", source.raw["acquisition_locator"])):
            if row.get(field) != expected:
                problems.append(f"{field} mismatch")
        if row.get("auth") not in {"none", "optional_hf_token", "optional_github_token"}:
            problems.append("unknown auth policy")
        if row.get("cache_key") != _cache_key(source.raw, spec):
            problems.append("cache key mismatch")
        if not _entrypoint_exists(str(row.get("execution_entrypoint", ""))):
            problems.append("registered execution entrypoint is not implemented")
        if row.get("materializer_entrypoint") and not _entrypoint_exists(str(row["materializer_entrypoint"])):
            problems.append("registered materializer entrypoint is not implemented")
        if row.get("auth") != "none":
            auth_required.append({"allocation_id": source.id, "mechanism": row.get("auth"),
                                  "required": False,
                                  "present": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("GITHUB_TOKEN"))})
        evidence = str(row.get("evidence", ""))
        evidence_path = _resolve_ref(evidence) if evidence and not evidence.endswith("_required") else None
        if evidence_path is not None and not evidence_path.is_file():
            problems.append(f"evidence artifact missing: {evidence_path}")
        if evidence_path is not None and evidence_path.is_file() and row.get("evidence_sha256"):
            observed = _hash_file(evidence_path)
            if observed != row["evidence_sha256"]:
                problems.append("evidence artifact SHA256 mismatch")
        manifest = None
        if evidence_path is not None and evidence_path.is_file() and evidence_path.suffix.lower() == ".json":
            try:
                manifest = json.loads(evidence_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                problems.append(f"evidence manifest unreadable: {exc}")
        if manifest is not None:
            for key, expected in (("allocation_id", source.id),
                                  ("source_dataset", source.raw["source_dataset"]),
                                  ("source_revision", source.raw["immutable_revision"])):
                if manifest.get(key) != expected:
                    problems.append(f"manifest {key} mismatch")
            if manifest.get("metadata_only") is not True:
                problems.append("manifest is not metadata-only")
            if manifest.get("manifest_kind") == "verified_local_artifact":
                payload = manifest.get("payload_path")
                if not payload or not Path(str(payload)).is_file():
                    problems.append(f"verified payload artifact missing: {payload}")
                elif manifest.get("payload_expected_size") is not None and Path(str(payload)).stat().st_size != int(manifest["payload_expected_size"]):
                    problems.append("verified payload artifact size mismatch")
            if manifest.get("manifest_kind") not in {
                "hf_dataset_tree", "git_tree", "http_object_manifest",
                "verified_local_artifact", "composite_materialization_plan",
                "generated_materialization_plan",
            }:
                problems.append("unknown manifest kind")
            try:
                from .m17_execution import resolve_entrypoint
                plan = resolve_entrypoint(str(row.get("adapter")))(source.raw, manifest=manifest)
                if not isinstance(plan, Mapping):
                    problems.append("adapter did not return an execution plan")
            except Exception as exc:
                problems.append(f"adapter execution-plan validation failed: {exc}")
        if require_payload_evidence and evidence.endswith("_required"):
            problems.append(f"{evidence} not materialized for this allocation")
        if row.get("payload_capable") is not True and source.raw.get("acquisition_ready") and not row.get("materializer_entrypoint"):
            problems.append("non-payload adapter has no registered materializer")
        adapter = str(row.get("adapter"))
        acquisition_entrypoint = _acquisition_entrypoint(adapter)
        if acquisition_entrypoint is None:
            problems.append(f"adapter family has no executable acquisition path: {adapter}")
        elif not _entrypoint_exists(acquisition_entrypoint):
            problems.append("registered acquisition entrypoint is not implemented")
        stage_selection = None
        if manifest is not None and stage_total_bytes is not None:
            try:
                from .m17_execution import plan_stage_selection, stage_budget_bytes
                budget = stage_budget_bytes(
                    source.target_raw_bytes,
                    stage_total_bytes=stage_total_bytes,
                    corpus_total_bytes=config.target_raw_bytes,
                )
                plan = plan_stage_selection(source.raw, manifest=manifest, budget_bytes=budget)
                stage_selection = {key: plan[key] for key in (
                    "sampling_unit", "selection_rule", "budget_bytes", "candidate_groups",
                    "candidate_bytes", "selected_bytes", "covers_budget", "sizes_pinned",
                    "container_manifest", "plan_sha256",
                )}
                stage_selection["selected_unit_count"] = len(plan["selected_units"])
                if not plan["selected_units"]:
                    problems.append("staged selection admits no unit at the stage budget")
            except Exception as exc:
                problems.append(f"staged selection planning failed: {exc}")
        if problems:
            blockers.extend(f"{source.id}: {problem}" for problem in problems)
        plan_digest = None
        if manifest is not None and not problems:
            try:
                from .m17_execution import resolve_entrypoint, canonical_json, sha256_bytes
                plan_digest = sha256_bytes(canonical_json(resolve_entrypoint(adapter)(source.raw, manifest=manifest)))
            except Exception:
                plan_digest = None
        results.append({"allocation_id": source.id, "adapter": row.get("adapter"),
                        "status": "BLOCKED" if problems else "READY",
                        "blockers": problems, "cache_key": row.get("cache_key"),
                        "acquisition_entrypoint": acquisition_entrypoint,
                        "executable": acquisition_entrypoint is not None
                        and _entrypoint_exists(acquisition_entrypoint),
                        "stage_selection": stage_selection,
                        "execution_plan_sha256": plan_digest})
    storage_checks = {}
    for role, path in (("hot_work", storage.hot_work_dir), ("reports", storage.report_dir),
                       ("bulk_cache", storage.cache_dir), ("downloads", storage.download_dir)):
        usage = _disk_usage_for_path(path)
        storage_checks[role] = {"path": str(path), "drive": path.drive.upper(),
                                "free_bytes": usage.free, "pass": usage.free > 0}
    return {"status": "PASS" if not blockers else "BLOCKED", "registry_version": REGISTRY_VERSION,
            "allocation_count": len(config.sources), "mapped_count": len(results),
            "ready_count": sum(row["status"] == "READY" for row in results),
            "blocked_count": sum(row["status"] == "BLOCKED" for row in results),
            "executable_count": sum(bool(row["executable"]) for row in results),
            "stage_total_bytes": stage_total_bytes,
            "stage_planned_count": sum(row["stage_selection"] is not None for row in results),
            "stage_selection_sha256": _stage_digest(results),
            "allocations": results, "blockers": sorted(set(blockers)),
            "auth_required": auth_required, "storage": storage_checks}


def _stage_digest(results: list[Mapping[str, Any]]) -> str | None:
    """One digest over every staged plan, so two runs can be compared in a line."""

    plans = {str(row["allocation_id"]): row["stage_selection"]["plan_sha256"]
             for row in results if row.get("stage_selection")}
    if not plans:
        return None
    return hashlib.sha256(json.dumps(plans, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


__all__ = ["REGISTRY_VERSION", "build_registry", "validate_registry"]
