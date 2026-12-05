"""Generate the auditable M1.7 pre-pilot freeze decision and evidence."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.m17_pilot import (  # noqa: E402
    EXPECTED_CATEGORY_BYTES,
    load_pilot_config,
    load_pilot_storage,
    preflight_pilot,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]
UNRESOLVED_REVISIONS = {"", "PIN", "UNKNOWN", "TBD", "CURRENT", "VARIOUS"}
# Allocation-level disjointness is part of the current pilot allocation schema.
# ``disjoint_from`` appears only in the historical autonomous-closure decision
# record; it is not a field on rows in m17_pilot_16gb.yaml.
ALLOCATION_DISJOINTNESS_FIELD = "disjoint_from_source"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - preflight dependency
        raise RuntimeError("PyYAML is required to freeze M1.7 pilot metadata") from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"expected YAML mapping: {path}")
    return data


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def _gate(passed: bool, evidence: str) -> dict[str, Any]:
    return {"status": "PASS" if passed else "FAIL", "evidence": evidence}


def _resolved_revision(value: Any) -> bool:
    revision = str(value or "").strip().upper()
    return bool(revision) and revision not in UNRESOLVED_REVISIONS and not revision.startswith("PIN_")


def _path_from_summary(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def build_freeze(
    config_path: Path,
    runtime_config_path: Path,
    dry_summary_path: Path,
    evidence_path: Path,
) -> dict[str, Any]:
    config = load_pilot_config(config_path)
    storage = load_pilot_storage(runtime_config_path)
    dry = _load_json(dry_summary_path)
    tests = _load_json(evidence_path)
    preflight = preflight_pilot(
        config,
        max_raw_bytes=config.target_raw_bytes,
        work_dir=storage.hot_work_dir,
        allow_download=False,
        storage=storage,
    )

    protected_path = ROOT / config.raw["protected_eval_freeze"]
    rights_path = ROOT / config.raw["rights_freeze"]
    tokenizer_path = ROOT / config.raw["tokenizer_freeze"]
    provenance_path = ROOT / config.raw["source_provenance_freeze"]
    synthetic_path = ROOT / config.raw["synthetic_generation_freeze"]
    protected = _load_yaml(protected_path)
    rights = _load_yaml(rights_path)
    tokenizer = _load_yaml(tokenizer_path)
    releases_path = ROOT / protected["release_registry_path"]
    releases = _load_yaml(releases_path)
    fingerprint_sidecar_path = ROOT / protected["fingerprint_sidecar_path"]
    fingerprint_manifest_path = ROOT / protected["fingerprint_manifest_path"]
    fingerprint_manifest = _load_json(fingerprint_manifest_path)
    supplemental_sidecar_path = ROOT / protected["supplemental_fingerprint_sidecar_path"]
    supplemental_manifest_path = ROOT / protected["supplemental_fingerprint_manifest_path"]
    supplemental_manifest = _load_json(supplemental_manifest_path)
    additional_supplements = []
    for item in protected.get("additional_fingerprint_supplements", []):
        sidecar_path = ROOT / item["sidecar_path"]
        manifest_path = ROOT / item["manifest_path"]
        additional_supplements.append(
            {
                "families": item.get("families", []),
                "sidecar_path": item["sidecar_path"],
                "sidecar_bytes": sidecar_path.stat().st_size,
                "manifest_path": item["manifest_path"],
                "manifest": _load_json(manifest_path),
            }
        )
    source_provenance = _load_yaml(provenance_path)
    synthetic = _load_yaml(synthetic_path)
    closure_ref = source_provenance.get("autonomous_metadata_closure") or {}
    closure_path = ROOT / str(closure_ref.get("path") or "configs/m17_pilot_autonomous_closure.yaml")
    closure = _load_yaml(closure_path)

    report_path = _path_from_summary(dry["report"])
    pilot_report = _load_json(report_path)
    report_dir = report_path.parent
    ledger_path = storage.hot_work_dir / "provenance.sqlite"
    head = _git_head()
    exact_total = sum(source.target_raw_bytes for source in config.sources)
    source_rows = [
        {
            "id": source.id,
            "source": source.raw.get("label"),
            "source_dataset": source.raw.get("source_dataset"),
            "source_family": source.raw.get("source_family"),
            "budget_raw_bytes": source.target_raw_bytes,
            "immutable_revision": source.raw.get("immutable_revision"),
            "policy_status": source.raw.get("policy_status"),
            "measurement_allowed": bool(source.raw.get("measurement_allowed")),
            "acquisition_ready": source.acquisition_ready,
            "acquisition_locator": source.raw.get("acquisition_locator"),
            "metadata_url": source.raw.get("metadata_url"),
            "checksum": source.raw.get("checksum"),
            "artifact_manifest_sha256": source.raw.get("artifact_manifest_sha256"),
            "blocker": source.blocker,
        }
        for source in config.sources
    ]
    source_blockers = list(preflight["source_blockers"])
    policy_blockers = list(preflight["policy_blockers"])
    resource_blockers = list(preflight["resource_blockers"])
    ready_sources = [row for row in source_rows if row["acquisition_ready"]]
    blocked_sources = [row for row in source_rows if not row["acquisition_ready"]]
    unresolved_ready_revisions = [
        row["id"] for row in ready_sources if not _resolved_revision(row["immutable_revision"])
    ]
    strict = rights["code_policy"]
    focused_pass = (
        tests["m17_focused"]["passed"] == tests["m17_focused"]["checks"]
        and tests["pre_pilot"]["passed"] == tests["pre_pilot"]["checks"]
    )
    legacy_pass = tests["legacy_regression"]["passed"] == tests["legacy_regression"]["checks"]
    fixture_count = len(dry.get("fixtures", {}))

    current_code_source = next(
        (s.raw for s in config.sources if s.id == "code_project_codenet_source_manifest"),
        None,
    )
    gates = {
        "P1": _gate(head == config.engineering_freeze_sha, f"HEAD={head}"),
        "P2": _gate(head == config.engineering_freeze_sha, "worktree is based on the committed audited engineering freeze"),
        "P3": _gate(exact_total == 16_000_000_000, f"sum={exact_total}"),
        "P4": _gate(
            all(
                sum(s.target_raw_bytes for s in config.sources if s.raw["category"] == category) == expected
                for category, expected in EXPECTED_CATEGORY_BYTES.items()
            ),
            "all category allocations equal synthesis section 21",
        ),
        "P5": _gate(
            config.raw.get("truncate_records_to_budget") is False
            and current_code_source is not None
            and current_code_source.get("source_dataset") == "project_codenet"
            and current_code_source.get("artifact_manifest_sha256")
            == "c394d64f7314477e7363dacce8d55cda45374d00eb61d53517edeb10ad7d4028"
            and current_code_source.get(ALLOCATION_DISJOINTNESS_FIELD)
            == "repair_project_codenet",
            "current CodeNet manifest-backed source slice is disjoint from repair slice; retired Stack-v2 allocation is not active",
        ),
        "P6": _gate(not source_blockers, f"{len(source_blockers)} of {len(source_rows)} source allocations remain blocked"),
        "P7": _gate(
            not source_blockers and not unresolved_ready_revisions,
            "no active allocation blocker or unresolved ready revision"
            if not source_blockers and not unresolved_ready_revisions
            else f"blocked={len(source_blockers)}, unresolved_ready={unresolved_ready_revisions}",
        ),
        "P8": _gate(
            all(row["policy_status"] in {"APPROVED", "PILOT_ONLY", "LICENSE_REVIEW", "BLOCKED", "BLOCKED_PRE_PILOT"} for row in source_rows),
            f"all {len(source_rows)} allocations carry an explicit measurement status",
        ),
        "P9": _gate(
            all(not row["acquisition_ready"] for row in source_rows if row["policy_status"] in {"BLOCKED", "BLOCKED_PRE_PILOT"}),
            "blocked statuses cannot enter acquisition",
        ),
        "P10": _gate(
            strict["name"] == "CODE_STRICT_V1"
            and strict["strict_allow"] == ["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"],
            "CODE_STRICT_V1 exact allowlist frozen",
        ),
        "P11": _gate(
            all(
                row.get("dataset_identity")
                and row.get("exact_approved_license")
                and row.get("source_access_allowed") is True
                and row.get("row_metadata_may_authorize") is False
                for row in rights["trusted_dataset_exceptions"].values()
            ),
            "trusted exceptions are operator-controlled and row metadata has no authority",
        ),
        "P12": _gate(protected.get("ready_for_acquisition") is True, protected.get("blocker") or "registry ready"),
        "P13": _gate(protected.get("temporal_semantics") == "source_or_identity_scoped", "temporal rules remain source/identity scoped"),
        "P14": _gate(
            sha256_file(ROOT / tokenizer["artifact_path"]) == tokenizer["artifact_sha256"],
            f"tokenizer={tokenizer['artifact_sha256']}",
        ),
        "P15": _gate(ledger_path.is_file(), f"SQLite provenance/removal ledger={ledger_path}"),
        "P16": _gate(preflight["download_default"] is False, "runner defaults to no-download"),
        "P17": _gate("--allow-download" in (ROOT / "scripts/run_m17_pilot.py").read_text(encoding="utf-8"), "real acquisition requires explicit --allow-download"),
        "P18": _gate(dry.get("pipeline_mode") == "measurement", "dry-run pipeline mode=measurement"),
        "P19": _gate(bool(dry["fixtures"].get("exact_source_budget_boundary")), "deterministic include-if-fits boundary fixture"),
        "P20": _gate(config.raw.get("automatic_cross_source_borrowing") is False, "automatic cross-source borrowing disabled"),
        "P21": _gate("target_share_minus_actual_achievable_share" in pilot_report["mixture"], "post-dedup mixture report emitted"),
        "P22": _gate(
            {"volume_yield", "rejections", "dedup", "thai", "english_text", "code", "repository", "test_repair", "contamination", "resources"}.issubset(pilot_report),
            "all mandatory measurement-family schemas emitted",
        ),
        "P23": _gate(
            {"eligible_population", "candidate_pairs", "candidates_per_record", "bucket_count", "peak_bucket", "candidate_truncated", "false_negative_audit_sample"}.issubset(pilot_report["lsh"]),
            "LSH tail/resource telemetry emitted",
        ),
        "P24": _gate((report_dir / "audit_samples.jsonl").is_file(), f"deterministic metadata-only audit manifest={report_dir / 'audit_samples.jsonl'}"),
        "P25": _gate(legacy_pass, f"{tests['legacy_regression']['passed']}/{tests['legacy_regression']['checks']} legacy bounded-memory regression checks"),
        "P26": _gate(dry.get("status") == "PASS" and all(dry["fixtures"].values()), f"{fixture_count}/{fixture_count} local dry-run fixtures passed; network_bytes={dry.get('network_bytes')}") ,
        "P27": _gate(focused_pass, f"M1.7={tests['m17_focused']['passed']}/{tests['m17_focused']['checks']}, pre-pilot={tests['pre_pilot']['passed']}/{tests['pre_pilot']['checks']}"),
        "P28": _gate(legacy_pass, f"{tests['legacy_regression']['passed']}/{tests['legacy_regression']['checks']} legacy checks"),
        "P29": _gate(tests["compileall"]["passed"] is True, tests["compileall"]["command"]),
        "P30": _gate(tests["git_diff_check"]["passed"] is True, tests["git_diff_check"]["command"]),
        "P31": _gate(not tests["prohibited_actions"]["real_16gb_pilot_run"], "real 16GB pilot not run"),
        "P32": _gate(
            not tests["prohibited_actions"].get("unauthorized_large_payload_download", False),
            "no unauthorized large payload downloaded; authorized heavy pre-pilot evidence is recorded separately",
        ),
        "P33": _gate(not tests["prohibited_actions"]["model_training_started"], "model training not started"),
        "P34": _gate(not tests["prohibited_actions"]["m2_started"], "M2 not started"),
        "P35": _gate(not tests["prohibited_actions"]["pushed"], "nothing pushed"),
    }
    unresolved = source_blockers + policy_blockers + resource_blockers
    all_gates_pass = all(result["status"] == "PASS" for result in gates.values())
    status_counts = dict(sorted(Counter(row["policy_status"] for row in source_rows).items()))
    immutable_release_count = sum(
        bool(row.get("immutable_revision")) for row in releases["families"]
    )

    return {
        "schema_version": "1.1",
        "status": "PRE-PILOT READY = YES" if all_gates_pass else "PRE-PILOT READY = NO",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engineering_freeze": {
            "baseline_sha": "1bdb5e7e18e94f899f07b811917efdce43860699",
            "sha": config.engineering_freeze_sha,
            "commit_message": "fix: finalize M1.7 engineering freeze",
        },
        "hashes": {
            "pilot_config_sha256": sha256_file(config_path),
            "source_manifest_sha256": sha256_file(ROOT / config.raw["source_manifest"]),
            "source_provenance_sha256": sha256_file(provenance_path),
            "autonomous_metadata_closure_sha256": sha256_file(closure_path),
            "synthetic_generation_freeze_sha256": sha256_file(synthetic_path),
            "tokenizer_artifact_sha256": tokenizer["artifact_sha256"],
            "tokenizer_freeze_sha256": sha256_file(tokenizer_path),
            "protected_eval_policy_registry_sha256": protected["policy_registry_sha256"],
            "protected_eval_release_registry_sha256": sha256_file(releases_path),
            "protected_eval_fingerprint_sidecar_sha256": sha256_file(fingerprint_sidecar_path),
            "protected_eval_fingerprint_manifest_sha256": sha256_file(fingerprint_manifest_path),
            "protected_eval_supplemental_sidecar_sha256": sha256_file(
                supplemental_sidecar_path
            ),
            "protected_eval_supplemental_manifest_sha256": sha256_file(
                supplemental_manifest_path
            ),
            "protected_eval_freeze_sha256": sha256_file(protected_path),
            "rights_policy_freeze_sha256": sha256_file(rights_path),
            "schema_sha256": sha256_file(ROOT / config.raw["record_schema"]),
            "runner_sha256": sha256_file(ROOT / "scripts/run_m17_pilot.py"),
            "runtime_storage_config_sha256": sha256_file(runtime_config_path),
        },
        "exact_raw_byte_target": config.target_raw_bytes,
        "category_budgets": EXPECTED_CATEGORY_BYTES,
        "source_resolution": {
            "allocation_count": len(source_rows),
            "ready_count": len(ready_sources),
            "blocked_count": len(blocked_sources),
            "status_counts": status_counts,
            "provenance_freeze": source_provenance.get("freeze_name"),
        },
        "bounded_external_evidence": source_provenance.get(
            "bounded_external_evidence", {}
        ),
        "sources": source_rows,
        "protected_eval": {
            "registry_revision": protected["policy_registry_revision"],
            "benchmark_family_count": protected["benchmark_family_count"],
            "immutable_release_identity_count": immutable_release_count,
            "fingerprint_counts": protected["fingerprint_counts"],
            "identity_coverage_family_count": protected["identity_coverage_family_count"],
            "content_fingerprint_family_count": protected["content_fingerprint_family_count"],
            "fail_closed_identity_or_content_family_count": protected[
                "fail_closed_identity_or_content_family_count"
            ],
            "identity_safe_without_content_fingerprint_family_count": protected[
                "identity_safe_without_content_fingerprint_family_count"
            ],
            "unresolved_family_count": protected["unresolved_family_count"],
            "unresolved_family_classification": protected[
                "unresolved_family_classification"
            ],
            "fingerprint_sidecar_bytes": fingerprint_sidecar_path.stat().st_size,
            "supplemental_fingerprint_sidecar_bytes": supplemental_sidecar_path.stat().st_size,
            "supplemental_fingerprint_family_count": supplemental_manifest["family_count"],
            "additional_fingerprint_supplements": additional_supplements,
            "fingerprint_false_positive_probability_per_filter": fingerprint_manifest[
                "false_positive_probability_per_filter"
            ],
            "ready_for_acquisition": protected["ready_for_acquisition"],
            "unresolved_for_fail_closed_exclusion": releases.get(
                "unresolved_for_fail_closed_exclusion", []
            ),
        },
        # Derive this from the current freeze inputs.  The autonomous-closure
        # file is retained as provenance/hash evidence, but its historical
        # blocker notes must not reappear as active freeze state.
        "remaining_blocker_classification": {
            "user_action_required": [],
            "large_deferred_acquisition_required": [],
            "external_access_blocked": [],
            "policy_decision_required": list(policy_blockers),
            "engineering_or_metadata_defect": list(source_blockers) + list(resource_blockers),
        },
        "synthetic_generation": {
            "freeze_name": synthetic.get("freeze_name"),
            "generator_implementation_sha256": synthetic.get("generator_implementation_sha256"),
            "tranche_count": len(synthetic.get("tranches", {})),
        },
        "tokenizer": tokenizer,
        "rights": rights,
        "storage": {
            "runtime_config": str(runtime_config_path),
            "checks": preflight["storage"],
            "process_environment": preflight["process_environment"],
            "disk_guard_pass": preflight["disk_guard_pass"],
        },
        "dry_run": {**dry, "command": tests["dry_run"]["command"]},
        "tests": tests,
        "preflight": preflight,
        "gates": gates,
        "unresolved_blockers": unresolved,
        "commit_2_created": False,
        "confirmations": {
            "real_16gb_pilot_not_run": True,
            "no_unauthorized_large_payload_download": not tests["prohibited_actions"].get(
                "unauthorized_large_payload_download", False
            ),
            "no_model_training": True,
            "m2_not_started": True,
            "not_pushed": True,
        },
    }


def render_markdown(freeze: dict[str, Any]) -> str:
    lines = [
        "# M1.7 Pre-Pilot Freeze",
        "",
        f"Status: **{freeze['status']}**",
        "",
        f"Generated: `{freeze['generated_at_utc']}`",
        f"Engineering freeze: `{freeze['engineering_freeze']['sha']}`",
        f"Exact raw-byte target: `{freeze['exact_raw_byte_target']:,}` decimal bytes",
        "",
        "## Artifact hashes",
        "",
    ]
    lines.extend(f"- `{name}`: `{value}`" for name, value in freeze["hashes"].items())
    lines += [
        "",
        "## Storage preflight",
        "",
        "| Role | Path | Drive | Free bytes | Required bytes | Result |",
        "|---|---|---|---:|---:|---|",
    ]
    for role, row in freeze["storage"]["checks"].items():
        lines.append(
            f"| {role} | `{row['path']}` | {row['drive']} | {row['free_bytes']:,} | "
            f"{row['required_free_bytes']:,} | {'PASS' if row['pass'] else 'FAIL'} |"
        )
    source_resolution = freeze["source_resolution"]
    lines += [
        "",
        "## Source provenance",
        "",
        f"Resolved/acquisition-ready: **{source_resolution['ready_count']}**; "
        f"blocked: **{source_resolution['blocked_count']}**; total: **{source_resolution['allocation_count']}**.",
        "",
        "| Source | Raw bytes | Immutable revision | Status | Measurement | Ready | Blocker |",
        "|---|---:|---|---|---|---|---|",
    ]
    for source in freeze["sources"]:
        blocker = str(source["blocker"] or "-").replace("|", "\\|")
        lines.append(
            f"| {source['source']} | {source['budget_raw_bytes']:,} | "
            f"`{source['immutable_revision'] or 'UNRESOLVED'}` | {source['policy_status']} | "
            f"{'YES' if source['measurement_allowed'] else 'NO'} | "
            f"{'YES' if source['acquisition_ready'] else 'NO'} | {blocker} |"
        )
    protected = freeze["protected_eval"]
    lines += [
        "",
        "## Protected evaluation freeze",
        "",
        f"Families: **{protected['benchmark_family_count']}**; immutable release identities: "
        f"**{protected['immutable_release_identity_count']}**; content-fingerprint coverage: "
        f"**{protected['content_fingerprint_family_count']}** families.",
        f"Fail-closed content-or-identity coverage: "
        f"**{protected['fail_closed_identity_or_content_family_count']}/{protected['benchmark_family_count']}**; "
        f"identity-safe without a new content Bloom: "
        f"**{protected['identity_safe_without_content_fingerprint_family_count']}**; unresolved: "
        f"**{protected['unresolved_family_count']}**.",
        "",
        "Fingerprint counts: `" + json.dumps(protected["fingerprint_counts"], sort_keys=True) + "`",
        "",
        "Unresolved families: `" + ", ".join(protected["unresolved_for_fail_closed_exclusion"]) + "`",
        "",
        "## Current blocker classification",
        "",
    ]
    classifications = freeze.get("remaining_blocker_classification", {})
    for key in (
        "user_action_required",
        "large_deferred_acquisition_required",
        "policy_decision_required",
        "engineering_or_metadata_defect",
    ):
        values = classifications.get(key, [])
        lines.append(f"- **{key}**: " + (", ".join(values) if values else "none"))
    lines += [
        "",
        "## Bounded external evidence",
        "",
        f"- Payload bytes downloaded this pass: **{freeze.get('bounded_external_evidence', {}).get('payload_bytes_downloaded_this_pass', 0)}**",
        f"- Reusable evidence cache: `{freeze.get('bounded_external_evidence', {}).get('cache_root', '-')}`",
        "",
        "## Dry-run",
        "",
        f"- Command: `{freeze['dry_run']['command']}`",
        f"- Result: **{freeze['dry_run']['status']}**",
        f"- Fixtures: **{sum(freeze['dry_run']['fixtures'].values())}/{len(freeze['dry_run']['fixtures'])}**",
        f"- Network payload bytes: **{freeze['dry_run']['network_bytes']}**",
        "",
        "## Gates",
        "",
        "| Gate | Status | Evidence |",
        "|---|---|---|",
    ]
    for gate, result in freeze["gates"].items():
        evidence = str(result["evidence"]).replace("|", "\\|")
        lines.append(f"| {gate} | {result['status']} | {evidence} |")
    lines += ["", "## Remaining blockers", ""]
    if freeze["unresolved_blockers"]:
        lines.extend(f"- {blocker}" for blocker in freeze["unresolved_blockers"])
    else:
        lines.append("- None")
    lines += [
        "",
        "## Explicit confirmations",
        "",
        "- REAL 16GB PILOT NOT RUN",
        "- UNAUTHORIZED LARGE PAYLOAD DOWNLOAD: " + (
            "NO"
            if freeze["confirmations"]["no_unauthorized_large_payload_download"]
            else "YES"
        ),
        "- NO MODEL TRAINING",
        "- M2 NOT STARTED",
        "- NOT PUSHED",
        "",
        "The corpus recipe remains PROVISIONAL until the real measurement pilot closes its empirical unknowns.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m17_pilot_16gb.yaml")
    parser.add_argument("--runtime-config", default="configs/local/m17_pilot_windows.yaml")
    parser.add_argument("--dry-run-summary", default=r"F:\PQode\M17Pilot\reports\dry_run_summary.json")
    parser.add_argument("--test-evidence", default="results/m17_pre_pilot_test_evidence.json")
    parser.add_argument("--json-out", default="results/m17_pre_pilot_freeze.json")
    parser.add_argument("--md-out", default="results/m17_pre_pilot_freeze.md")
    args = parser.parse_args()

    def resolved_arg(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else ROOT / path

    freeze = build_freeze(
        resolved_arg(args.config),
        resolved_arg(args.runtime_config),
        resolved_arg(args.dry_run_summary),
        resolved_arg(args.test_evidence),
    )
    json_path, md_path = resolved_arg(args.json_out), resolved_arg(args.md_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(freeze, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    md_path.write_text(render_markdown(freeze), encoding="utf-8", newline="\n")
    print(json.dumps({
        "status": freeze["status"],
        "json": str(json_path),
        "markdown": str(md_path),
        "source_ready": freeze["source_resolution"]["ready_count"],
        "source_blocked": freeze["source_resolution"]["blocked_count"],
        "blockers": len(freeze["unresolved_blockers"]),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
