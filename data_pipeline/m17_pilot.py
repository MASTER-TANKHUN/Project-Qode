"""Safe, disk-backed orchestration primitives for the M1.7 measurement pilot.

The public entry point defaults to metadata preflight and never downloads.
The only executable data path in this module is a tiny local synthetic dry-run;
real acquisition adapters must be registered separately after every pre-pilot
blocker has been resolved.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import shutil
import sqlite3
import struct
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from .contamination import ProtectedEvalRegistry
from .license_policy import LicenseResolver
from .m17_adapters import IterableM17Source, M17SourceAdapter
from .m17_filters import M17FilterConfig
from .m17_pipeline import M17PipelineConfig, run_m17_pipeline
from .routing import assign_primary_route, classify_effective_class
from .schema_v2 import M17Record
from .source_manifest import validate_manifest_data
from .tokenizer import load_tokenizer, special_token_ids, validate_tokenizer_artifact


EXACT_PILOT_RAW_BYTES = 16_000_000_000
EXPECTED_CATEGORY_BYTES = {
    "thai": 3_200_000_000,
    "english": 3_200_000_000,
    "knowledge": 2_200_000_000,
    "math_stem": 1_400_000_000,
    "code_source_repo": 3_000_000_000,
    "tests_docs_config": 1_000_000_000,
    "change_discussion": 800_000_000,
    "repair_execution": 800_000_000,
    "synthetic_derived": 400_000_000,
}
UNRESOLVED_MARKERS = ("PIN_", "UNKNOWN", "TBD", "CURRENT", "VARIOUS", "UNRESOLVED")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _load_yaml(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required for the M1.7 pilot") from exc
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def _revision_is_resolved(value: Any) -> bool:
    if value in (None, ""):
        return False
    upper = str(value).strip().upper()
    return not any(marker in upper for marker in UNRESOLVED_MARKERS)


@dataclass(frozen=True)
class PilotSource:
    raw: Mapping[str, Any]

    @property
    def id(self) -> str:
        return str(self.raw["id"])

    @property
    def target_raw_bytes(self) -> int:
        return int(self.raw["target_raw_bytes"])

    @property
    def acquisition_ready(self) -> bool:
        return bool(self.raw.get("acquisition_ready"))

    @property
    def blocker(self) -> str | None:
        value = self.raw.get("blocker")
        return str(value) if value else None


@dataclass(frozen=True)
class PilotConfig:
    path: Path
    raw: Mapping[str, Any]
    sources: tuple[PilotSource, ...]

    @property
    def target_raw_bytes(self) -> int:
        return int(self.raw["target_raw_bytes"])

    @property
    def engineering_freeze_sha(self) -> str:
        return str(self.raw["engineering_freeze_sha"])

    @property
    def blockers(self) -> tuple[str, ...]:
        return tuple(
            f"{source.id}: {source.blocker or 'acquisition_ready=false'}"
            for source in self.sources if not source.acquisition_ready
        )

    def validate(self) -> None:
        if self.raw.get("mode") != "measurement":
            raise ValueError("M1.7 pilot mode must be measurement")
        if self.target_raw_bytes != EXACT_PILOT_RAW_BYTES:
            raise ValueError(
                f"pilot target must be {EXACT_PILOT_RAW_BYTES}, got {self.target_raw_bytes}"
            )
        ids: set[str] = set()
        totals: Counter[str] = Counter()
        total = 0
        for source in self.sources:
            if source.id in ids:
                raise ValueError(f"duplicate pilot source id: {source.id}")
            ids.add(source.id)
            if source.target_raw_bytes <= 0:
                raise ValueError(f"{source.id}: target_raw_bytes must be positive")
            total += source.target_raw_bytes
            totals[str(source.raw["category"])] += source.target_raw_bytes
            if source.acquisition_ready:
                if not bool(source.raw.get("measurement_allowed")):
                    raise ValueError(f"{source.id}: ready source is not measurement_allowed")
                if str(source.raw.get("policy_status")) in {"BLOCKED", "BLOCKED_PRE_PILOT"}:
                    raise ValueError(f"{source.id}: blocked policy cannot be acquisition_ready")
                if not _revision_is_resolved(source.raw.get("immutable_revision")):
                    raise ValueError(f"{source.id}: ready source lacks immutable revision")
                if not source.raw.get("acquisition_locator"):
                    raise ValueError(f"{source.id}: ready source lacks acquisition locator")
            elif not source.blocker:
                raise ValueError(f"{source.id}: blocked source must state its blocker")
        if total != self.target_raw_bytes:
            raise ValueError(f"source budgets total {total}, expected {self.target_raw_bytes}")
        if dict(totals) != EXPECTED_CATEGORY_BYTES:
            raise ValueError(
                f"category budgets differ from synthesis: {dict(totals)!r}"
            )
        if self.raw.get("automatic_cross_source_borrowing") is not False:
            raise ValueError("automatic cross-source borrowing must be false")
        if self.raw.get("truncate_records_to_budget") is not False:
            raise ValueError("record truncation must be false")


@dataclass(frozen=True)
class PilotStorage:
    """Machine-local storage roles, kept separate from scientific policy."""

    path: Path
    hot_work_dir: Path
    report_dir: Path
    cache_dir: Path
    download_dir: Path
    source_archive_dir: Path
    expected_hot_drive: str | None
    expected_bulk_drive: str | None
    environment: Mapping[str, str]


def load_pilot_storage(path: str | Path) -> PilotStorage:
    config_path = Path(path)
    raw = _load_yaml(config_path)
    paths = raw.get("paths") or {}
    required = (
        "hot_work_dir", "report_dir", "cache_dir", "download_dir",
        "source_archive_dir",
    )
    missing = [name for name in required if not paths.get(name)]
    if missing:
        raise ValueError(f"runtime storage config missing paths: {missing}")
    resolved = {name: Path(str(paths[name])) for name in required}
    if any(not value.is_absolute() for value in resolved.values()):
        raise ValueError("runtime storage paths must be absolute")
    environment = {
        str(key): str(value) for key, value in (raw.get("process_environment") or {}).items()
    }
    return PilotStorage(
        path=config_path,
        hot_work_dir=resolved["hot_work_dir"],
        report_dir=resolved["report_dir"],
        cache_dir=resolved["cache_dir"],
        download_dir=resolved["download_dir"],
        source_archive_dir=resolved["source_archive_dir"],
        expected_hot_drive=(str(raw.get("expected_hot_drive")) or None),
        expected_bulk_drive=(str(raw.get("expected_bulk_drive")) or None),
        environment=environment,
    )


def configure_process_caches(storage: PilotStorage) -> dict[str, str]:
    """Apply frozen cache paths to this process only; never mutate Windows globally."""

    allowed = {"HF_HOME", "HF_DATASETS_CACHE", "HUGGINGFACE_HUB_CACHE", "TEMP", "TMP"}
    configured: dict[str, str] = {}
    for key, value in storage.environment.items():
        if key not in allowed:
            raise ValueError(f"unsupported process-local cache variable: {key}")
        os.environ[key] = value
        configured[key] = value
    return configured


def load_pilot_config(path: str | Path) -> PilotConfig:
    config_path = Path(path)
    raw = _load_yaml(config_path)
    sources_raw = raw.get("sources")
    if not isinstance(sources_raw, list) or not sources_raw:
        raise ValueError("pilot sources must be a non-empty list")
    config = PilotConfig(config_path, raw, tuple(PilotSource(row) for row in sources_raw))
    config.validate()
    return config


def _disk_usage_for_path(path: Path):
    candidate = path
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    if not candidate.exists():
        anchor = Path(path.anchor)
        if not anchor.exists():
            raise FileNotFoundError(f"storage filesystem is unavailable: {path}")
        candidate = anchor
    return shutil.disk_usage(candidate)


def _drive(path: Path) -> str:
    return path.resolve().drive.upper()


def validate_freeze_inputs(config: PilotConfig) -> dict[str, Any]:
    blockers: list[str] = []
    rights = _load_yaml(config.raw["rights_freeze"])
    tokenizer = _load_yaml(config.raw["tokenizer_freeze"])
    protected = _load_yaml(config.raw["protected_eval_freeze"])
    source_provenance = _load_yaml(config.raw["source_provenance_freeze"])
    synthetic = _load_yaml(config.raw["synthetic_generation_freeze"])
    for name, artifact in (
        ("rights", rights), ("tokenizer", tokenizer), ("protected_eval", protected),
        ("source_provenance", source_provenance), ("synthetic", synthetic),
    ):
        if str(artifact.get("engineering_freeze_sha")) != config.engineering_freeze_sha:
            blockers.append(f"{name}: engineering freeze SHA mismatch")

    tokenizer_path = Path(tokenizer["artifact_path"])
    if not tokenizer_path.is_file():
        blockers.append(f"tokenizer: artifact missing at {tokenizer_path}")
    elif sha256_file(tokenizer_path) != tokenizer.get("artifact_sha256"):
        blockers.append("tokenizer: artifact SHA256 mismatch")

    policy_registry = Path(protected["policy_registry_path"])
    if not policy_registry.is_file():
        blockers.append(f"protected_eval: policy registry missing at {policy_registry}")
    elif sha256_file(policy_registry) != protected.get("policy_registry_sha256"):
        blockers.append("protected_eval: policy registry SHA256 mismatch")
    release_registry = Path(protected.get("release_registry_path", ""))
    if not release_registry.is_file():
        blockers.append(f"protected_eval: release registry missing at {release_registry}")
    elif sha256_file(release_registry) != protected.get("release_registry_sha256"):
        blockers.append("protected_eval: release registry SHA256 mismatch")
    nq_audit_value = protected.get("naturalquestions_access_audit_path")
    if nq_audit_value:
        nq_audit = Path(str(nq_audit_value))
        if not nq_audit.is_file():
            blockers.append(
                f"protected_eval: NaturalQuestions access audit missing at {nq_audit}"
            )
        elif sha256_file(nq_audit) != protected.get(
            "naturalquestions_access_audit_sha256"
        ):
            blockers.append(
                "protected_eval: NaturalQuestions access audit SHA256 mismatch"
            )
    fingerprint_sidecar_value = protected.get("fingerprint_sidecar_path")
    if fingerprint_sidecar_value:
        fingerprint_sidecar = Path(str(fingerprint_sidecar_value))
        if not fingerprint_sidecar.is_file():
            blockers.append(f"protected_eval: fingerprint sidecar missing at {fingerprint_sidecar}")
        elif sha256_file(fingerprint_sidecar) != protected.get("fingerprint_sidecar_sha256"):
            blockers.append("protected_eval: fingerprint sidecar SHA256 mismatch")
    fingerprint_manifest_value = protected.get("fingerprint_manifest_path")
    if fingerprint_manifest_value:
        fingerprint_manifest = Path(str(fingerprint_manifest_value))
        if not fingerprint_manifest.is_file():
            blockers.append(f"protected_eval: fingerprint manifest missing at {fingerprint_manifest}")
        elif sha256_file(fingerprint_manifest) != protected.get("fingerprint_manifest_sha256"):
            blockers.append("protected_eval: fingerprint manifest SHA256 mismatch")
    for label in ("sidecar", "manifest"):
        value = protected.get(f"supplemental_fingerprint_{label}_path")
        if not value:
            continue
        supplemental = Path(str(value))
        if not supplemental.is_file():
            blockers.append(
                f"protected_eval: supplemental fingerprint {label} missing at {supplemental}"
            )
        elif sha256_file(supplemental) != protected.get(
            f"supplemental_fingerprint_{label}_sha256"
        ):
            blockers.append(
                f"protected_eval: supplemental fingerprint {label} SHA256 mismatch"
            )
    for supplement in protected.get("additional_fingerprint_supplements", []):
        for label in ("sidecar", "manifest"):
            value = supplement.get(f"{label}_path")
            artifact = Path(str(value or ""))
            if not artifact.is_file():
                blockers.append(
                    f"protected_eval: additional fingerprint {label} missing at {artifact}"
                )
            elif sha256_file(artifact) != supplement.get(f"{label}_sha256"):
                blockers.append(
                    f"protected_eval: additional fingerprint {label} SHA256 mismatch"
                )
    if sha256_file(config.raw["source_provenance_freeze"]) != rights.get(
        "source_provenance_sha256"
    ):
        blockers.append("rights: source provenance SHA256 mismatch")
    generator_path = Path(str(synthetic.get("generator_implementation", "")))
    if not generator_path.is_file():
        blockers.append(f"synthetic: generator implementation missing at {generator_path}")
    elif sha256_file(generator_path) != synthetic.get("generator_implementation_sha256"):
        blockers.append("synthetic: generator implementation SHA256 mismatch")
    signature = str((protected.get("signing") or {}).get("signature") or "")
    payload = json.loads(json.dumps(protected))
    payload.setdefault("signing", {})["signature"] = None
    expected_signature = hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()
    if signature != f"sha256:{expected_signature}":
        blockers.append("protected_eval: deterministic freeze signature mismatch")
    if protected.get("temporal_semantics") != "source_or_identity_scoped":
        blockers.append("protected_eval: temporal semantics are not source/identity scoped")
    if protected.get("ready_for_acquisition") is not True:
        blockers.append(f"protected_eval: {protected.get('blocker') or 'fingerprints not ready'}")
    return {
        "rights_freeze_sha256": sha256_file(config.raw["rights_freeze"]),
        "tokenizer_sha256": tokenizer.get("artifact_sha256"),
        "protected_eval_freeze_sha256": sha256_file(config.raw["protected_eval_freeze"]),
        "source_provenance_sha256": sha256_file(config.raw["source_provenance_freeze"]),
        "synthetic_generation_sha256": sha256_file(config.raw["synthetic_generation_freeze"]),
        "blockers": blockers,
    }


def preflight_pilot(
    config: PilotConfig,
    *,
    max_raw_bytes: int,
    work_dir: str | Path,
    allow_download: bool,
    storage: PilotStorage | None = None,
    report_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    download_dir: str | Path | None = None,
) -> dict[str, Any]:
    if max_raw_bytes != config.target_raw_bytes:
        raise ValueError(
            f"--max-raw-bytes must equal frozen target {config.target_raw_bytes}"
        )
    guards = config.raw.get("resource_guards") or {}
    hot_required = int(guards.get("minimum_free_disk_bytes", 0))
    hot_estimated = int(
        config.target_raw_bytes
        * float(guards.get("preflight_disk_estimate_multiplier", 1.0))
    )
    bulk_estimated = int(
        config.target_raw_bytes
        * float(guards.get("bulk_cache_estimate_multiplier", 2.0))
    )
    bulk_required = max(
        bulk_estimated, int(guards.get("minimum_bulk_free_disk_bytes", 0))
    )
    if storage is not None:
        work_path = storage.hot_work_dir
        report_path = storage.report_dir
        cache_path = storage.cache_dir
        download_path = storage.download_dir
    else:
        work_path = Path(work_dir)
        report_path = Path(report_dir) if report_dir is not None else work_path
        cache_path = Path(cache_dir) if cache_dir is not None else work_path
        download_path = Path(download_dir) if download_dir is not None else cache_path

    role_specs = {
        "hot_work": (work_path, hot_required),
        "reports": (report_path, 0),
        "bulk_cache": (cache_path, bulk_required),
        "downloads": (download_path, bulk_required),
    }
    storage_checks: dict[str, dict[str, Any]] = {}
    for role, (path, required) in role_specs.items():
        usage = _disk_usage_for_path(path)
        storage_checks[role] = {
            "path": str(path),
            "drive": _drive(path),
            "free_bytes": usage.free,
            "total_bytes": usage.total,
            "required_free_bytes": required,
            "pass": usage.free >= required,
        }
    freeze_inputs = validate_freeze_inputs(config)
    policy_blockers = list(freeze_inputs["blockers"])
    resource_blockers: list[str] = []
    if not storage_checks["hot_work"]["pass"]:
        resource_blockers.append(
            "hot_work: free "
            f"{storage_checks['hot_work']['free_bytes']} bytes is below minimum "
            f"{hot_required} bytes"
        )
    if not storage_checks["bulk_cache"]["pass"]:
        resource_blockers.append(
            "bulk_cache: free "
            f"{storage_checks['bulk_cache']['free_bytes']} bytes is below requirement "
            f"{bulk_required} bytes"
        )
    if storage is not None:
        hot_drive = storage_checks["hot_work"]["drive"]
        report_drive = storage_checks["reports"]["drive"]
        cache_drive = storage_checks["bulk_cache"]["drive"]
        download_drive = storage_checks["downloads"]["drive"]
        if storage.expected_hot_drive and (
            hot_drive != storage.expected_hot_drive.upper()
            or report_drive != storage.expected_hot_drive.upper()
        ):
            resource_blockers.append(
                f"hot storage must use {storage.expected_hot_drive}: "
                f"work={hot_drive}, reports={report_drive}"
            )
        if storage.expected_bulk_drive and (
            cache_drive != storage.expected_bulk_drive.upper()
            or download_drive != storage.expected_bulk_drive.upper()
        ):
            resource_blockers.append(
                f"bulk storage must use {storage.expected_bulk_drive}: "
                f"cache={cache_drive}, downloads={download_drive}"
            )
        forbidden = {
            str(value).upper() for value in guards.get("forbidden_large_storage_drives", [])
        }
        selected_large = {hot_drive, report_drive, cache_drive, download_drive}
        disallowed = sorted(forbidden & selected_large)
        if disallowed:
            resource_blockers.append(
                "large pilot storage uses forbidden drive(s): " + ", ".join(disallowed)
            )
    all_blockers = list(config.blockers) + policy_blockers + resource_blockers
    ready = not all_blockers
    if allow_download and all_blockers:
        raise RuntimeError(
            "real acquisition blocked by unresolved pre-pilot inputs: "
            + "; ".join(all_blockers)
        )
    return {
        "mode": "measurement",
        "download_requested": bool(allow_download),
        "download_default": False,
        "target_raw_bytes": config.target_raw_bytes,
        "estimated_peak_disk_bytes": hot_estimated,
        "estimated_bulk_cache_bytes": bulk_estimated,
        "free_disk_bytes": storage_checks["hot_work"]["free_bytes"],
        "minimum_free_disk_bytes": hot_required,
        "disk_guard_pass": (
            storage_checks["hot_work"]["pass"]
            and storage_checks["bulk_cache"]["pass"]
            and not resource_blockers
        ),
        "storage": storage_checks,
        "process_environment": dict(storage.environment) if storage is not None else {},
        "source_blockers": list(config.blockers),
        "policy_blockers": policy_blockers,
        "resource_blockers": resource_blockers,
        "freeze_hashes": {
            key: value for key, value in freeze_inputs.items() if key != "blockers"
        },
        "ready_for_real_acquisition": ready,
    }


class ProvenanceLedger:
    """Persistent lineage/removal ledger; corpus bodies are never stored here."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self._run_context: dict[str, dict[str, Any]] = {}
        self._source_context: dict[tuple[str, str], dict[str, Any]] = {}
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    engineering_freeze_sha TEXT NOT NULL,
                    tokenizer_sha TEXT NOT NULL,
                    protected_registry_sha TEXT NOT NULL,
                    rights_snapshot_sha TEXT NOT NULL,
                    mode TEXT NOT NULL CHECK(mode='measurement'),
                    started_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS source_tranches (
                    run_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    source_dataset TEXT,
                    source_family TEXT,
                    immutable_revision TEXT,
                    acquisition_locator TEXT,
                    metadata_locator TEXT,
                    checksum TEXT,
                    artifact_manifest_sha256 TEXT,
                    policy_status TEXT NOT NULL,
                    measurement_allowed INTEGER NOT NULL,
                    acquired_at_utc TEXT NOT NULL,
                    rights_snapshot_sha TEXT NOT NULL,
                    protected_registry_sha TEXT NOT NULL,
                    engineering_freeze_sha TEXT NOT NULL,
                    tokenizer_sha TEXT NOT NULL,
                    target_raw_bytes INTEGER NOT NULL,
                    candidate_raw_bytes INTEGER NOT NULL DEFAULT 0,
                    sampled_raw_bytes INTEGER NOT NULL DEFAULT 0,
                    accepted_bytes INTEGER NOT NULL DEFAULT 0,
                    downloaded_bytes INTEGER NOT NULL DEFAULT 0,
                    compressed_bytes INTEGER NOT NULL DEFAULT 0,
                    decompressed_bytes INTEGER NOT NULL DEFAULT 0,
                    undersupply_bytes INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY(run_id, source_id)
                );
                CREATE TABLE IF NOT EXISTS records (
                    run_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    source_family TEXT,
                    immutable_revision TEXT NOT NULL,
                    upstream_identifier TEXT,
                    acquisition_url TEXT,
                    artifact_checksum TEXT,
                    acquired_at_utc TEXT NOT NULL,
                    content_hash TEXT,
                    raw_bytes INTEGER NOT NULL,
                    accepted_bytes INTEGER NOT NULL,
                    token_count INTEGER NOT NULL,
                    rejected INTEGER NOT NULL,
                    rejection_reason TEXT,
                    license_policy TEXT,
                    policy_status TEXT NOT NULL,
                    rights_snapshot_sha TEXT NOT NULL,
                    protected_registry_sha TEXT NOT NULL,
                    engineering_freeze_sha TEXT NOT NULL,
                    tokenizer_sha TEXT NOT NULL,
                    split TEXT NOT NULL,
                    PRIMARY KEY(run_id, source_id, document_id)
                );
                CREATE INDEX IF NOT EXISTS idx_records_acquisition_url
                    ON records(acquisition_url);
                CREATE INDEX IF NOT EXISTS idx_records_content_hash
                    ON records(content_hash);
                CREATE INDEX IF NOT EXISTS idx_records_revision
                    ON records(source_id, immutable_revision);
                CREATE INDEX IF NOT EXISTS idx_records_license
                    ON records(license_policy, policy_status);
                CREATE TABLE IF NOT EXISTS removal_requests (
                    request_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    requested_at_utc TEXT NOT NULL,
                    selector_type TEXT NOT NULL,
                    selector_value TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    invalidated_revision TEXT,
                    reprocessing_reason TEXT
                );
                """
            )

    def start_run(
        self, run_id: str, engineering_sha: str, tokenizer_sha: str,
        registry_sha: str, started_at: str, rights_snapshot_sha: str = "UNSPECIFIED",
    ) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO runs VALUES(?,?,?,?,?,?,?)",
                (
                    run_id, engineering_sha, tokenizer_sha, registry_sha,
                    rights_snapshot_sha, "measurement", started_at,
                ),
            )
        self._run_context[run_id] = {
            "engineering_freeze_sha": engineering_sha,
            "tokenizer_sha": tokenizer_sha,
            "protected_registry_sha": registry_sha,
            "rights_snapshot_sha": rights_snapshot_sha,
            "started_at_utc": started_at,
        }

    def add_source(self, run_id: str, source: Mapping[str, Any]) -> None:
        run = self._run_context[run_id]
        acquired_at = str(source.get("acquisition_time") or run["started_at_utc"])
        context = {
            "source_family": source.get("source_family"),
            "immutable_revision": source.get("immutable_revision"),
            "acquisition_locator": source.get("acquisition_locator"),
            "checksum": source.get("checksum"),
            "policy_status": source.get("policy_status", "APPROVED"),
            "acquired_at_utc": acquired_at,
            **run,
        }
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO source_tranches"
                "(run_id,source_id,source_dataset,source_family,immutable_revision,"
                "acquisition_locator,metadata_locator,checksum,artifact_manifest_sha256,"
                "policy_status,measurement_allowed,acquired_at_utc,rights_snapshot_sha,"
                "protected_registry_sha,engineering_freeze_sha,tokenizer_sha,target_raw_bytes) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id, source["id"], source.get("source_dataset"),
                    source.get("source_family"), source.get("immutable_revision"),
                    source.get("acquisition_locator"), source.get("metadata_url"),
                    source.get("checksum"), source.get("artifact_manifest_sha256"),
                    source.get("policy_status", "APPROVED"),
                    int(bool(source.get("measurement_allowed", True))), acquired_at,
                    run["rights_snapshot_sha"], run["protected_registry_sha"],
                    run["engineering_freeze_sha"], run["tokenizer_sha"],
                    int(source["target_raw_bytes"]),
                ),
            )
        self._source_context[(run_id, str(source["id"]))] = context

    def update_source_budget(self, run_id: str, source_id: str, budget: "BudgetResult") -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE source_tranches SET candidate_raw_bytes=?, sampled_raw_bytes=?, "
                "undersupply_bytes=? WHERE run_id=? AND source_id=?",
                (
                    budget.candidate_raw_bytes, budget.sampled_raw_bytes,
                    budget.undersupply_bytes, run_id, source_id,
                ),
            )

    def add_record(
        self, run_id: str, source_id: str, record: M17Record,
        *, raw_bytes: int, token_count: int,
    ) -> None:
        accepted_bytes = 0 if record.rejected else raw_bytes
        identity = record.identity_metadata
        upstream = (
            identity.get("upstream_document_id") or identity.get("doi")
            or identity.get("programming_problem_id") or record.repository_id
        )
        source = self._source_context[(run_id, source_id)]
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO records VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id, source_id, record.document_id, record.source_family,
                    record.source_revision, upstream,
                    record.source_url or source["acquisition_locator"], source["checksum"],
                    source["acquired_at_utc"], record.content_hash, raw_bytes,
                    accepted_bytes, token_count, int(record.rejected),
                    record.rejection_reason, record.license_policy,
                    source["policy_status"], source["rights_snapshot_sha"],
                    source["protected_registry_sha"], source["engineering_freeze_sha"],
                    source["tokenizer_sha"], record.split,
                ),
            )

    def records_for_invalidation(self, selector_type: str, value: str) -> list[tuple[str, str, str]]:
        """Return metadata keys only; callers reprocess bodies from source storage."""

        predicates = {
            "source": ("source_id=?", (value,)),
            "revision": ("immutable_revision=?", (value,)),
            "record": ("document_id=?", (value,)),
            "license_status": ("policy_status=? OR license_policy=?", (value, value)),
        }
        if selector_type not in predicates:
            raise ValueError(f"unsupported invalidation selector: {selector_type}")
        where, params = predicates[selector_type]
        return [
            (str(run_id), str(source_id), str(document_id))
            for run_id, source_id, document_id in self.conn.execute(
                f"SELECT run_id,source_id,document_id FROM records WHERE {where} "
                "ORDER BY run_id,source_id,document_id",
                params,
            )
        ]

    def add_removal_request(
        self, requested_at: str, selector_type: str, selector_value: str, reason: str,
        *, invalidated_revision: str | None = None,
        reprocessing_reason: str | None = None,
    ) -> int:
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO removal_requests"
                "(requested_at_utc,selector_type,selector_value,reason,invalidated_revision,reprocessing_reason) "
                "VALUES(?,?,?,?,?,?)",
                (
                    requested_at, selector_type, selector_value, reason,
                    invalidated_revision, reprocessing_reason,
                ),
            )
        return int(cursor.lastrowid)

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()


@dataclass(frozen=True)
class BudgetResult:
    source_id: str
    target_raw_bytes: int
    candidate_raw_bytes: int
    sampled_raw_bytes: int
    candidate_records: int
    sampled_records: int

    @property
    def undersupply_bytes(self) -> int:
        return max(0, self.target_raw_bytes - self.sampled_raw_bytes)


class DiskBackedBudgetSelector:
    """Content-addressed deterministic selection without a corpus-sized list."""

    def __init__(self, path: str | Path, *, seed: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.seed = int(seed)
        self.conn = sqlite3.connect(str(self.path))
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS candidates (
                    source_id TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    raw_bytes INTEGER NOT NULL,
                    record_json TEXT NOT NULL,
                    PRIMARY KEY(source_id, group_id, ordinal)
                );
                CREATE TABLE IF NOT EXISTS candidate_groups (
                    source_id TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    stratum TEXT NOT NULL,
                    stable_rank TEXT NOT NULL,
                    raw_bytes INTEGER NOT NULL,
                    PRIMARY KEY(source_id, group_id)
                );
                CREATE TABLE IF NOT EXISTS selected_groups (
                    source_id TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    PRIMARY KEY(source_id, group_id)
                );
                """
            )

    @staticmethod
    def _stratum(record: M17Record) -> str:
        quality = record.quality_scores.get("quality_band", "UNKNOWN")
        date = record.source_timestamp or record.publication_timestamp or "UNKNOWN"
        return "|".join(
            map(str, (record.extra.get("source_configuration", "default"), quality,
                      date[:10] if isinstance(date, str) else date,
                      record.language or "UNKNOWN", record.content_license or record.dataset_license or "UNKNOWN"))
        )

    @staticmethod
    def _group_id(record: M17Record, sampling_unit: str) -> str:
        identity = record.identity_metadata
        if sampling_unit == "record":
            return record.document_id
        if sampling_unit == "repository_group":
            value = record.repository_id or identity.get("repository_id")
        elif sampling_unit == "problem_group":
            value = identity.get("programming_problem_id")
        elif sampling_unit == "seed_group":
            value = record.seed_document_ids[0] if record.seed_document_ids else None
        else:
            value = (
                (record.commit_metadata or {}).get("commit_sha")
                or (record.issue_pr_metadata or {}).get("issue_id")
                or identity.get("programming_problem_id")
                or record.repository_id
            )
        if not value:
            raise ValueError(
                f"{record.document_id}: {sampling_unit} requires an explicit group identity"
            )
        return str(value)

    def stage(
        self, source_id: str, records: Iterable[M17Record], *, sampling_unit: str,
    ) -> tuple[int, int]:
        candidate_bytes = 0
        candidate_records = 0
        group_ordinals: Counter[str] = Counter()
        with self.conn:
            for record in records:
                raw_bytes = len(record.payload.encode("utf-8"))
                group_id = self._group_id(record, sampling_unit)
                stratum = self._stratum(record)
                stable_rank = hashlib.sha256(
                    f"{self.seed}\0{source_id}\0{stratum}\0{group_id}".encode("utf-8")
                ).hexdigest()
                ordinal = group_ordinals[group_id]
                group_ordinals[group_id] += 1
                self.conn.execute(
                    "INSERT INTO candidates VALUES(?,?,?,?,?)",
                    (source_id, group_id, ordinal, raw_bytes, record.to_json()),
                )
                self.conn.execute(
                    "INSERT INTO candidate_groups VALUES(?,?,?,?,?) "
                    "ON CONFLICT(source_id,group_id) DO UPDATE SET "
                    "raw_bytes=raw_bytes+excluded.raw_bytes",
                    (source_id, group_id, stratum, stable_rank, raw_bytes),
                )
                candidate_bytes += raw_bytes
                candidate_records += 1
        return candidate_bytes, candidate_records

    def select(
        self, source_id: str, *, target_raw_bytes: int,
        candidate_raw_bytes: int, candidate_records: int,
    ) -> BudgetResult:
        sampled_bytes = 0
        sampled_records = 0
        with self.conn:
            self.conn.execute("DELETE FROM selected_groups WHERE source_id=?", (source_id,))
            for group_id, group_bytes in self.conn.execute(
                "SELECT group_id, raw_bytes FROM candidate_groups WHERE source_id=? "
                "ORDER BY stable_rank, group_id",
                (source_id,),
            ):
                group_bytes = int(group_bytes)
                if sampled_bytes + group_bytes > target_raw_bytes:
                    continue
                self.conn.execute(
                    "INSERT INTO selected_groups VALUES(?,?)", (source_id, group_id)
                )
                sampled_bytes += group_bytes
                sampled_records += int(self.conn.execute(
                    "SELECT COUNT(*) FROM candidates WHERE source_id=? AND group_id=?",
                    (source_id, group_id),
                ).fetchone()[0])
        return BudgetResult(
            source_id, target_raw_bytes, candidate_raw_bytes, sampled_bytes,
            candidate_records, sampled_records,
        )

    def iter_selected(self, source_id: str) -> Iterator[M17Record]:
        cursor = self.conn.execute(
            "SELECT c.record_json FROM candidates c JOIN selected_groups s "
            "ON s.source_id=c.source_id AND s.group_id=c.group_id "
            "WHERE c.source_id=? ORDER BY s.group_id, c.ordinal",
            (source_id,),
        )
        for (payload,) in cursor:
            yield M17Record.from_json(payload)

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()


class AuditSampler:
    """Bounded deterministic metadata-only audit sample selector."""

    def __init__(self, *, accepted_limit: int, rejected_limit: int, code_limit: int):
        self.accepted_limit = accepted_limit
        self.rejected_limit = rejected_limit
        self.code_limit = code_limit
        self.heaps: dict[tuple[str, ...], list[tuple[int, str, str]]] = defaultdict(list)

    @staticmethod
    def _metadata(record: M17Record) -> dict[str, Any]:
        return {
            "document_id": record.document_id,
            "source_dataset": record.source_dataset,
            "content_hash": record.content_hash,
            "record_type": record.record_type,
            "language": record.language,
            "programming_language": record.programming_language,
            "raw_bytes": len(record.payload.encode("utf-8")),
            "quality_band": record.quality_scores.get("quality_band"),
            "source_timestamp": record.source_timestamp,
            "rejected": record.rejected,
            "rejection_reason": record.rejection_reason,
            "primary_route": record.quality_scores.get("primary_route"),
            "thai_annotation": {
                "reviewer_1": None,
                "reviewer_2": None,
                "adjudication": None,
            } if record.language in {"th", "mul", "th-en"} else None,
        }

    def _offer(self, key: tuple[str, ...], limit: int, record: M17Record) -> None:
        rank = int.from_bytes(
            hashlib.sha256(("audit\0" + "\0".join(key) + "\0" + record.document_id).encode()).digest()[:8],
            "big",
        )
        metadata_json = json.dumps(
            self._metadata(record), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        tie_breaker = "\0".join(
            (
                record.document_id,
                record.content_hash or "",
                record.source_dataset,
                record.record_type,
                record.rejection_reason or "",
            )
        )
        item = (-rank, tie_breaker, metadata_json)
        heap = self.heaps[key]
        if len(heap) < limit:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)

    def observe(self, record: M17Record) -> None:
        state = "rejected" if record.rejected else "accepted"
        limit = self.rejected_limit if record.rejected else self.accepted_limit
        if record.domain in {"language", "knowledge"} and not record.is_code_like:
            self._offer(("text", record.source_dataset, state), limit, record)
        if record.is_code_like:
            self._offer(
                ("code", record.programming_language or "UNKNOWN", record.record_type),
                self.code_limit, record,
            )

    def write(self, path: str | Path) -> int:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        for key, heap in sorted(self.heaps.items()):
            for neg_rank, _tie_breaker, metadata_json in sorted(
                heap, key=lambda item: (-item[0], item[1], item[2])
            ):
                metadata = json.loads(metadata_json)
                rows.append({"sample_bucket": list(key), "rank": -neg_rank, **metadata})
        with output.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        return len(rows)


def _strict_code_metadata() -> dict[str, Any]:
    return {
        "repo_license_spdx": "MIT",
        "nearest_path_license_spdx": "MIT",
        "file_header_license_spdx": "MIT",
        "source_access_allowed": True,
    }


def _fixture_record(
    source: str, revision: str, document_id: str, content: str, **kwargs: Any,
) -> M17Record:
    return M17Record(
        document_id=document_id,
        record_type=kwargs.pop("record_type", "natural_text"),
        source_dataset=source,
        source_family=kwargs.pop("source_family", f"{source}-family"),
        source_revision=revision,
        domain=kwargs.pop("domain", "language"),
        subdomain=kwargs.pop("subdomain", "english_web"),
        split="unassigned",
        content=content,
        language=kwargs.pop("language", "en"),
        provenance_chain=[source, revision],
        **kwargs,
    )


def _fixture_sources() -> tuple[dict[str, Any], dict[str, list[M17Record]]]:
    a, b = "fixture_primary", "fixture_secondary"
    ra, rb = "sha256:fixture-primary-r1", "sha256:fixture-secondary-r1"
    thai = "นี่คือข้อความภาษาไทยที่เป็นธรรมชาติสำหรับทดสอบระบบข้อมูลหลายภาษา"
    code_switch = thai + " API documentation and Python package " + thai
    exact = "cross source exact duplicate fixture with stable identical content"
    near_a = " ".join(f"stable_token_{i}" for i in range(90))
    near_b = near_a.replace("stable_token_44", "changed_token_44")
    protected = "synthetic protected benchmark payload used only by the local dry run"
    strict = _strict_code_metadata()
    rows_a = [
        _fixture_record(a, ra, "thai", thai * 2, language=None),
        _fixture_record(a, ra, "codeswitch", code_switch * 2, language=None),
        _fixture_record(a, ra, "knowledge", "A concise science article about orbital mechanics and evidence.", record_type="knowledge_text", domain="knowledge", subdomain="science_explanatory"),
        _fixture_record(a, ra, "math", r"For $x^2+2x+1=0$, the factorization is $(x+1)^2$.", record_type="math", domain="knowledge", subdomain="natural_mathematics"),
        _fixture_record(a, ra, "code", "def add(a: int, b: int) -> int:\n    return a + b\n", record_type="source_code", domain="code", subdomain="source", programming_language="python", repository_id="repo-a", file_path="src/add.py", repository_metadata=dict(strict)),
        _fixture_record(a, ra, "test", "def test_add():\n    assert add(1, 2) == 3\n", record_type="test", domain="code", subdomain="tests", programming_language="python", repository_id="repo-a", file_path="tests/test_add.py", repository_metadata=dict(strict)),
        _fixture_record(a, ra, "docs", "# Add API\nReturns the sum of two integer values with deterministic behavior.", record_type="documentation", domain="code", subdomain="docs", repository_id="repo-a", file_path="README.md", repository_metadata=dict(strict)),
        _fixture_record(a, ra, "config", "name: fixture-ci\nsteps:\n  - run: python -m unittest\n", record_type="config_build", domain="code", subdomain="config_build", repository_id="repo-a", file_path=".github/workflows/ci.yml", repository_metadata=dict(strict)),
        _fixture_record(a, ra, "commit", "- return a - b\n+ return a + b\n", record_type="commit_diff", domain="code", subdomain="commits_diffs", repository_id="repo-a", repository_metadata=dict(strict), commit_metadata={"commit_sha": "a" * 40}),
        _fixture_record(a, ra, "repair", "def add(a, b):\n    return a + b\n# verified repair fixture", record_type="repair", domain="code", subdomain="repair", repository_id="repo-a", repository_metadata=dict(strict), identity_metadata={"programming_problem_id": "repair-1"}),
        _fixture_record(a, ra, "protected", protected),
        _fixture_record(a, ra, "license-reject", "def proprietary():\n    return 'blocked by missing license evidence'\n", record_type="source_code", domain="code", subdomain="source", programming_language="python", repository_id="repo-block", file_path="main.py"),
        _fixture_record(a, ra, "exact-a", exact),
        _fixture_record(a, ra, "identity-a", "Academic identity record alpha with unique body.", record_type="academic", domain="knowledge", subdomain="academic_papers", identity_metadata={"doi": "10.0000/fixture"}),
        _fixture_record(a, ra, "near-a", near_a),
        _fixture_record(a, ra, "synthetic", "Grounded synthetic educational fixture with verifier evidence.", record_type="synthetic_text", domain="specialized_synthetic", subdomain="grounded_educational", synthetic=True, generator_model="fixture-generator", generator_revision="sha256:generator-r1", generator_prompt_hash="f" * 64, seed_document_ids=["knowledge"], verification={"method": "fixture", "verifier": "fixture", "verifier_revision": "r1", "passed": True}),
    ]
    rows_b = [
        _fixture_record(b, rb, "exact-b", exact),
        _fixture_record(b, rb, "identity-b", "Academic identity record beta with a different body.", record_type="academic", domain="knowledge", subdomain="academic_papers", identity_metadata={"doi": "10.0000/fixture"}),
        _fixture_record(b, rb, "near-b", near_b),
    ]
    target_a = sum(len(row.payload.encode("utf-8")) for row in rows_a)
    rows_a.append(_fixture_record(a, ra, "over-budget", "X" * (target_a + 1)))
    target_b = sum(len(row.payload.encode("utf-8")) for row in rows_b) + 97
    sources = {
        a: {
            "id": a, "source_dataset": a, "source_family": f"{a}-family",
            "immutable_revision": ra, "target_raw_bytes": target_a,
            "policy_status": "APPROVED", "sampling_unit": "record",
        },
        b: {
            "id": b, "source_dataset": b, "source_family": f"{b}-family",
            "immutable_revision": rb, "target_raw_bytes": target_b,
            "policy_status": "APPROVED", "sampling_unit": "record",
        },
    }
    return sources, {a: rows_a, b: rows_b}


def _fixture_manifest(sources: Mapping[str, Mapping[str, Any]]):
    rows = []
    for source in sources.values():
        rows.append({
            "name": source["source_dataset"],
            "family": source["source_family"],
            "version_revision": source["immutable_revision"],
            "url": "https://example.test/" + source["id"],
            "role": "dry_run_fixture",
            "priority": "P0",
            "license_policy": "FIXTURE",
            "download_mode": "local_fixture",
            "language_domain": ["th", "en", "code", "knowledge"],
            "sampling_target": {"routes": ["fixture"]},
            "cross_dedup_family": "fixture_cross_source",
            "benchmark_exclusions": {"required": True},
            "required_filters": ["quality", "license", "benchmark"],
            "metadata_required": [],
            "status": "APPROVED",
        })
    return validate_manifest_data({"schema_version": "1.0", "sources": rows})


def _peak_rss_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:  # pragma: no cover - optional telemetry backend
        return None


def _histogram_bin(value: float | None, *, width: float = 0.1) -> str:
    if value is None:
        return "unknown"
    lower = min(0.9, max(0.0, int(float(value) / width) * width))
    return f"{lower:.1f}-{lower + width:.1f}"


def _dedup_sql_metrics(store) -> dict[str, Any]:
    locality: Counter[str] = Counter()
    relation_locality: Counter[str] = Counter()
    for relation, child_source, parent_source, count in store.conn.execute(
        "SELECT child.relation, child.source_dataset, parent.source_dataset, COUNT(*) "
        "FROM records child JOIN records parent ON parent.id=child.canonical_id "
        "WHERE child.id<>child.canonical_id GROUP BY 1,2,3 ORDER BY 1,2,3"
    ):
        side = "intra_source" if child_source == parent_source else "cross_source"
        locality[side] += int(count)
        relation_locality[f"{side}:{relation}"] += int(count)
    cluster_histogram: Counter[str] = Counter()
    for _cluster, size in store.conn.execute(
        "SELECT cluster, COUNT(*) FROM records WHERE cluster IS NOT NULL "
        "GROUP BY cluster ORDER BY cluster"
    ):
        cluster_histogram[str(int(size))] += 1
    return {
        "locality": dict(locality),
        "relation_locality": dict(relation_locality),
        "cluster_size_histogram": dict(sorted(cluster_histogram.items(), key=lambda item: int(item[0]))),
    }


def _false_negative_audit(store, *, sample_size: int = 32) -> dict[str, Any]:
    """Bounded deterministic audit over at most ``sample_size`` canonical signatures."""

    heap: list[tuple[int, int, bytes]] = []
    for record_id, signature in store.conn.execute(
        "SELECT s.record_id, s.signature FROM minhash_sigs s JOIN records r "
        "ON r.id=s.record_id WHERE r.rejected=0 AND r.canonical_id=r.id ORDER BY s.record_id"
    ):
        rank = int.from_bytes(
            hashlib.sha256(f"lsh-fn-audit\0{record_id}".encode()).digest()[:8], "big"
        )
        item = (-rank, int(record_id), bytes(signature))
        if len(heap) < sample_size:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    rows = sorted(heap, key=lambda item: -item[0])
    pairs = 0
    high_similarity_pairs = 0
    for index, (_, _left_id, left_blob) in enumerate(rows):
        left = struct.unpack(f">{store.cfg.num_perm}Q", left_blob)
        for _, _right_id, right_blob in rows[index + 1:]:
            right = struct.unpack(f">{store.cfg.num_perm}Q", right_blob)
            pairs += 1
            score = sum(a == b for a, b in zip(left, right)) / store.cfg.num_perm
            if score >= store.cfg.jaccard_threshold:
                high_similarity_pairs += 1
    return {
        "sample_records": len(rows),
        "pairs_checked": pairs,
        "high_similarity_pairs": high_similarity_pairs,
        "bounded_sample_size": sample_size,
    }


def _count_histogram_bin(value: int) -> str:
    if value <= 1:
        return "1"
    if value <= 4:
        return "2_4"
    if value <= 16:
        return "5_16"
    if value <= 64:
        return "17_64"
    return "gt_64"


def _repository_metrics(store) -> dict[str, Any]:
    unique = 0
    total_files = 0
    sum_squares = 0
    files_histogram: Counter[str] = Counter()
    tests_histogram: Counter[str] = Counter()
    docs_histogram: Counter[str] = Counter()
    cursor = store.conn.execute(
        "SELECT json_extract(document_json, '$.repository_id') AS repo, COUNT(*), "
        "SUM(CASE WHEN json_extract(document_json, '$.record_type')='test' THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN json_extract(document_json, '$.record_type')='documentation' THEN 1 ELSE 0 END) "
        "FROM records WHERE rejected=0 AND canonical_id=id "
        "AND json_extract(document_json, '$.repository_id') IS NOT NULL "
        "GROUP BY repo ORDER BY repo"
    )
    for _repo, files, tests, docs in cursor:
        files, tests, docs = int(files), int(tests), int(docs)
        unique += 1
        total_files += files
        sum_squares += files * files
        files_histogram[_count_histogram_bin(files)] += 1
        tests_histogram[_count_histogram_bin(tests) if tests else "0"] += 1
        docs_histogram[_count_histogram_bin(docs) if docs else "0"] += 1
    effective = (total_files * total_files / sum_squares) if sum_squares else 0.0
    return {
        "unique_repositories": unique,
        "effective_repository_diversity": round(effective, 6),
        "fork_clusters": 0,
        "files_per_repository": dict(files_histogram),
        "tests_per_repository": dict(tests_histogram),
        "docs_per_repository": dict(docs_histogram),
        "dependency_neighborhood_size": {},
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _reset_sqlite_artifacts(path: Path) -> None:
    """Remove only the named dry-run SQLite database and its known sidecars."""

    for artifact in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        if artifact.is_file():
            artifact.unlink()


def run_local_dry_run(
    config: PilotConfig,
    *,
    work_dir: str | Path,
    report_dir: str | Path,
    run_id: str = "m17-pre-pilot-dry-run",
    keep_workdir: bool = False,
    workers: int = 1,
    max_in_flight: int = 64,
    batch_size: int = 128,
    resume: bool = False,
    progress_interval: float = 1.0,
    profile_normalization: bool = False,
) -> dict[str, Any]:
    """Run the complete pilot control plane over tiny local synthetic records."""

    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    work = Path(work_dir)
    reports = Path(report_dir)
    work.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    # A dry-run may be repeated in the same directory after interruption. Start
    # its three fixed local databases from a clean state so evidence is not
    # multiplied by an earlier attempt.
    _reset_sqlite_artifacts(work / "provenance.sqlite")
    _reset_sqlite_artifacts(work / "budget_selector.sqlite")
    if not resume:
        _reset_sqlite_artifacts(
            work / "pipeline" / run_id / "global_dedup.sqlite"
        )

    tokenizer_freeze = _load_yaml(config.raw["tokenizer_freeze"])
    tokenizer_path = Path(tokenizer_freeze["artifact_path"])
    validate_tokenizer_artifact(tokenizer_path)
    tokenizer_sha = sha256_file(tokenizer_path)
    if tokenizer_sha != tokenizer_freeze["artifact_sha256"]:
        raise ValueError("frozen tokenizer SHA256 mismatch")
    tokenizer = load_tokenizer(tokenizer_path)
    if special_token_ids(tokenizer) != tokenizer_freeze["special_token_ids"]:
        raise ValueError("frozen tokenizer special-token IDs mismatch")

    registry_sha = sha256_file(config.raw["protected_eval_freeze"])
    rights_sha = sha256_file(config.raw["rights_freeze"])
    ledger = ProvenanceLedger(work / "provenance.sqlite")
    selector = DiskBackedBudgetSelector(
        work / "budget_selector.sqlite", seed=int(config.raw["sampling"]["seed"])
    )
    sources, fixture_rows = _fixture_sources()
    timestamp = "2026-08-09T00:00:00Z"
    ledger.start_run(
        run_id, config.engineering_freeze_sha, tokenizer_sha, registry_sha, timestamp,
        rights_snapshot_sha=rights_sha,
    )
    budget_results: dict[str, BudgetResult] = {}
    adapters: list[IterableM17Source] = []
    for source_id, source in sources.items():
        ledger.add_source(run_id, {
            **source,
            "acquisition_locator": "local:synthetic_fixture",
            "checksum": "synthetic-fixture",
        })
        candidate_bytes, candidate_records = selector.stage(
            source_id, fixture_rows[source_id], sampling_unit=source["sampling_unit"]
        )
        result = selector.select(
            source_id, target_raw_bytes=int(source["target_raw_bytes"]),
            candidate_raw_bytes=candidate_bytes, candidate_records=candidate_records,
        )
        budget_results[source_id] = result
        ledger.update_source_budget(run_id, source_id, result)
        adapters.append(IterableM17Source(
            selector.iter_selected(source_id),
            source_dataset=source["source_dataset"],
            source_family=source["source_family"],
            source_revision=source["immutable_revision"],
        ))

    protected_text = "synthetic protected benchmark payload used only by the local dry run"
    registry = ProtectedEvalRegistry()
    registry.add_fixture(
        benchmark="FAKE_PROTECTED_EVAL",
        exact_hashes=[hashlib.sha256(protected_text.encode("utf-8")).hexdigest()],
        action="block",
        task_id="fixture-1",
    )
    pipeline = run_m17_pipeline(
        adapters,
        M17PipelineConfig(
            work_dir=work / "pipeline",
            source_manifest=_fixture_manifest(sources),
            protected_registry=registry,
            mode="measurement",
            license_resolver=LicenseResolver(),
            filter_config=M17FilterConfig(),
            pipeline_revision=config.engineering_freeze_sha,
            workers=workers,
            max_in_flight=max_in_flight,
            batch_size=batch_size,
            resume=resume,
            progress_interval=progress_interval,
            profile_normalization=profile_normalization,
            tokenizer_artifact_sha=tokenizer_sha,
        ),
        run_id=run_id,
    )

    audit_cfg = config.raw["audit_sampling"]
    audit = AuditSampler(
        accepted_limit=int(audit_cfg["accepted_per_major_text_source"]),
        rejected_limit=int(audit_cfg["rejected_per_major_text_source"]),
        code_limit=int(audit_cfg["code_per_core_language_modality"]),
    )
    rejection_counts: Counter[str] = Counter()
    rejection_bytes: Counter[str] = Counter()
    rejection_tokens: Counter[str] = Counter()
    route_pre: Counter[str] = Counter()
    route_post_intra: Counter[str] = Counter()
    route_post: Counter[str] = Counter()
    effective_post: Counter[str] = Counter()
    source_volume: dict[str, Counter[str]] = defaultdict(Counter)
    contamination: Counter[str] = Counter()
    thai_metrics: dict[str, Any] = {
        "records": 0,
        "language_probability_histogram": Counter(),
        "thai_script_ratio_histogram": Counter(),
        "code_switch_score_histogram": Counter(),
        "other_script_confusion_histogram": Counter(),
        "unicode_quality_histogram": Counter(),
        "mojibake_histogram": Counter(),
        "mt_suspicion_histogram": Counter(),
        "ocr_suspicion_histogram": Counter(),
    }
    observed_fixture_ids: set[str] = set()
    english_length_histogram: Counter[str] = Counter()
    english_domains: Counter[str] = Counter()
    english_quality_histogram: Counter[str] = Counter()
    code_metrics: Counter[str] = Counter()
    parser_by_language: dict[str, Counter[str]] = defaultdict(Counter)
    framework_distribution: Counter[str] = Counter()
    event_family_counts: Counter[str] = Counter()
    accepted_records = 0
    all_records = 0

    for record_id, record in pipeline.store.iter_record_rows(include_rejected=True):
        all_records += 1
        raw_bytes = len(record.payload.encode("utf-8"))
        token_count = len(tokenizer.encode(record.payload, add_special_tokens=False).ids)
        source_id = record.source_dataset
        source_volume[source_id]["raw_bytes"] += raw_bytes
        source_volume[source_id]["records"] += 1
        ledger.add_record(
            run_id, source_id, record, raw_bytes=raw_bytes, token_count=token_count
        )
        audit.observe(record)
        route = assign_primary_route(record).name
        duplicate_relations = {
            "exact_duplicate", "normalized_duplicate", "identity_duplicate", "near_duplicate"
        }
        dedup_only_rejection = (
            record.dedup_relation in duplicate_relations
            and record.rejection_reason == record.dedup_relation
        )
        admitted_pre_dedup = not record.rejected or dedup_only_rejection
        if admitted_pre_dedup:
            route_pre[route] += token_count
            post_intra = not record.rejected
            if dedup_only_rejection:
                row = pipeline.store.conn.execute(
                    "SELECT parent.source_dataset FROM records child JOIN records parent "
                    "ON parent.id=child.canonical_id WHERE child.id=?", (record_id,)
                ).fetchone()
                post_intra = bool(row and row[0] != record.source_dataset)
            if post_intra:
                route_post_intra[route] += token_count
        if record.rejected:
            reason = record.rejection_reason or "unknown"
            rejection_counts[reason] += 1
            rejection_bytes[reason] += raw_bytes
            rejection_tokens[reason] += token_count
        else:
            accepted_records += 1
            source_volume[source_id]["accepted_bytes"] += raw_bytes
            source_volume[source_id]["accepted_tokens"] += token_count
            route_post[route] += token_count
            effective_post[classify_effective_class(record)] += token_count
        for flag in record.benchmark_overlap_flags:
            contamination[f"{flag.get('benchmark')}:{flag.get('match_type')}"] += 1
        if record.language in {"th", "mul", "th-en"} or (record.thai_script_ratio or 0) > 0:
            observed_fixture_ids.add(record.document_id)
            thai_metrics["records"] += 1
            thai_probability = record.language_probabilities.get("th")
            values = {
                "language_probability_histogram": thai_probability,
                "thai_script_ratio_histogram": record.thai_script_ratio,
                "code_switch_score_histogram": record.code_switch_score,
                "other_script_confusion_histogram": record.quality_scores.get("other_script_ratio"),
                "unicode_quality_histogram": record.quality_scores.get("unicode_normalization_quality"),
                "mojibake_histogram": record.quality_scores.get("mojibake_score"),
                "mt_suspicion_histogram": record.machine_translation_score,
                "ocr_suspicion_histogram": record.quality_scores.get("ocr_suspicion"),
            }
            for key, value in values.items():
                thai_metrics[key][_histogram_bin(value)] += 1
        if record.domain in {"language", "knowledge"} and not record.is_code_like:
            length = raw_bytes
            if length < 256:
                length_bin = "lt_256"
            elif length < 1024:
                length_bin = "256_1023"
            elif length < 4096:
                length_bin = "1024_4095"
            else:
                length_bin = "gte_4096"
            english_length_histogram[length_bin] += 1
            english_domains[record.subdomain] += 1
            english_quality_histogram[str(record.quality_scores.get("quality_band", "UNKNOWN"))] += 1
        if record.is_code_like:
            code_metrics["records"] += 1
            code_metrics[f"record_type:{record.record_type}"] += 1
            code_metrics[f"language:{record.programming_language or 'UNKNOWN'}"] += 1
            if (record.repository_metadata or {}).get("is_generated"):
                code_metrics["generated"] += 1
            parser = record.quality_scores.get("parser_success")
            parser_by_language[record.programming_language or "UNKNOWN"][str(parser)] += 1
            framework = (record.test_metadata or {}).get("framework")
            if framework:
                framework_distribution[str(framework)] += 1
            if record.record_type in {"commit_diff", "repair", "execution_trace", "issue_pr_review"}:
                event_family_counts[record.record_type] += 1

    audit_count = audit.write(reports / "audit_samples.jsonl")
    anomalies_path = reports / "audit_anomalies.jsonl"
    with anomalies_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in pipeline.iter_records(include_rejected=True):
            reason = record.rejection_reason or ""
            if record.benchmark_overlap_flags or any(
                marker in reason for marker in ("secret", "pii", "license")
            ):
                handle.write(json.dumps(AuditSampler._metadata(record), sort_keys=True) + "\n")

    # Prove the interrupted-source wrapper releases SQLite on Windows.
    class FailingSource(M17SourceAdapter):
        source_dataset = "failing-fixture"
        source_family = "failing-family"
        source_revision = "sha256:failing-r1"

        def records(self) -> Iterator[M17Record]:
            raise RuntimeError("simulated interrupted source")
            yield  # pragma: no cover

    failure_cleanup_pass = False
    failure_dir = work / "failure-cleanup"
    try:
        run_m17_pipeline(
            FailingSource(), M17PipelineConfig(work_dir=failure_dir, mode="measurement"),
            run_id="failure",
        )
    except RuntimeError:
        failure_db = failure_dir / "failure" / "global_dedup.sqlite"
        renamed = failure_db.with_suffix(".closed.sqlite")
        os.replace(failure_db, renamed)
        os.replace(renamed, failure_db)
        failure_cleanup_pass = True

    dedup = pipeline.dedup_stats.to_dict()
    dedup_sql = _dedup_sql_metrics(pipeline.store)
    false_negative_audit = _false_negative_audit(pipeline.store)
    repository_metrics = _repository_metrics(pipeline.store)
    total_post_tokens = sum(route_post.values())
    level_targets = {"language": 42, "knowledge": 26, "code": 29, "specialized_synthetic": 3}
    actual_level: Counter[str] = Counter()
    for route, tokens in route_post.items():
        actual_level[route.split(".", 1)[0]] += tokens
    mixture = {
        "raw_intended_bytes_by_source": {
            key: value.target_raw_bytes for key, value in budget_results.items()
        },
        "accepted_pre_dedup_tokens_by_route": dict(sorted(route_pre.items())),
        "accepted_post_intra_source_dedup_tokens": dict(sorted(route_post_intra.items())),
        "accepted_post_global_cross_source_unique_tokens": dict(sorted(route_post.items())),
        "sampled_token_exposures_after_target_route_normalization": dict(sorted(route_post.items())),
        "target_share_minus_actual_achievable_share": {
            key: round(
                float(target) - (100.0 * actual_level.get(key, 0) / max(1, total_post_tokens)), 6
            )
            for key, target in level_targets.items()
        },
        "forced_to_target": False,
        "automatic_shortfall_fill": False,
    }
    resources = {
        "wall_time_seconds": round(time.perf_counter() - started_wall, 6),
        "cpu_time_seconds": round(time.process_time() - started_cpu, 6),
        "gpu_time_seconds": 0.0,
        "peak_rss_bytes": _peak_rss_bytes(),
        "dedup_db_bytes": pipeline.store.db_path.stat().st_size,
        "provenance_db_bytes": ledger.path.stat().st_size,
        "budget_db_bytes": selector.path.stat().st_size,
        "temporary_disk_bytes": sum(
            path.stat().st_size for path in work.rglob("*") if path.is_file()
        ),
        "network_bytes": 0,
        "failures": 1,
        "retries": 0,
        "failure_cleanup_pass": failure_cleanup_pass,
    }
    report = {
        "run_id": run_id,
        "mode": "measurement",
        "synthetic_local_only": True,
        "real_pilot_run": False,
        "volume_yield": {
            "by_source": {key: dict(value) for key, value in source_volume.items()},
            "records": all_records,
            "unique_records": accepted_records,
            "downloaded_bytes": 0,
            "compressed_bytes": 0,
            "decompressed_bytes": 0,
        },
        "source_budgets": {
            key: {
                "target_raw_bytes": value.target_raw_bytes,
                "candidate_raw_bytes": value.candidate_raw_bytes,
                "sampled_raw_bytes": value.sampled_raw_bytes,
                "undersupply_bytes": value.undersupply_bytes,
                "candidate_records": value.candidate_records,
                "sampled_records": value.sampled_records,
            }
            for key, value in budget_results.items()
        },
        "rejections": {
            "counts": dict(rejection_counts.most_common()),
            "bytes": dict(rejection_bytes.most_common()),
            "tokens": dict(rejection_tokens.most_common()),
            "ordered_first_reason": True,
            "families": ["license", "language", "quality", "safety", "secret_pii", "parser", "benchmark", "duplicate"],
        },
        "dedup": {
            **dedup,
            "intra_source": dedup_sql["locality"].get("intra_source", 0),
            "cross_source": dedup_sql["locality"].get("cross_source", 0),
            "relation_locality": dedup_sql["relation_locality"],
            "cluster_histogram": dedup_sql["cluster_size_histogram"],
            "source_pair_overlap_matrix": dedup["source_pair_overlaps"],
        },
        "thai": {
            key: (dict(value) if isinstance(value, Counter) else value)
            for key, value in thai_metrics.items()
        },
        "english_text": {
            "quality_histogram": dict(english_quality_histogram),
            "length_histogram": dict(english_length_histogram), "style": {},
            "domain": dict(english_domains), "boilerplate": {},
            "generated_web_suspicion": {},
        },
        "code": {
            **dict(code_metrics),
            "parser_success_by_language": {
                language: dict(counts) for language, counts in parser_by_language.items()
            }, "fragment_rate": 0.0,
            "vendor_rate": 0.0, "minified_rate": 0.0, "lockfile_rate": 0.0,
            "secret_findings": 0,
        },
        "repository": repository_metrics,
        "test_repair": {
            "test_file_rate": (
                code_metrics.get("record_type:test", 0) / max(1, code_metrics.get("records", 0))
            ), "framework_distribution": dict(framework_distribution),
            "build_test_replay_pass": {}, "failing_before_passing_after": {},
            "event_family_counts": dict(event_family_counts),
        },
        "contamination": {
            "findings_by_benchmark_and_type": dict(contamination),
            "types": ["exact", "normalized", "ngram", "minhash", "ast", "identity", "temporal_scoped"],
        },
        "resources": resources,
        "lsh": {
            **dedup["near"],
            "false_negative_audit_sample": false_negative_audit,
        },
        "mixture": mixture,
        "audit": {
            "sample_manifest": str(reports / "audit_samples.jsonl"),
            "sample_count": audit_count,
            "anomaly_manifest": str(anomalies_path),
            "payload_text_in_manifest": False,
        },
    }
    fixture_checks = {
        "exact_source_budget_boundary": budget_results["fixture_primary"].undersupply_bytes == 0,
        "source_undersupply": budget_results["fixture_secondary"].undersupply_bytes == 97,
        "rejected_audit_record": any(rejection_counts.values()),
        "thai": "thai" in observed_fixture_ids,
        "thai_english_codeswitch": "codeswitch" in observed_fixture_ids,
        "knowledge_article": "knowledge.science_explanatory" in route_pre,
        "math": "knowledge.natural_mathematics" in route_pre,
        "source_code": "code.source" in route_pre,
        "test_docs_config": all(key in route_pre for key in ("code.tests", "code.docs", "code.config_build")),
        "commit_repair": all(key in route_pre for key in ("code.commits_diffs", "code.repair")),
        "protected_eval_rejection": any(key.startswith("benchmark:") for key in rejection_counts),
        "license_rejection": any(key.startswith("license:") for key in rejection_counts),
        "cross_source_duplicate": pipeline.dedup_stats.cross_source_duplicates > 0,
        "identity_duplicate": pipeline.dedup_stats.identity_duplicates > 0,
        "near_duplicate": pipeline.dedup_stats.near_duplicates > 0,
        "interrupted_source_cleanup": failure_cleanup_pass,
    }
    summary = {
        "status": "PASS" if all(fixture_checks.values()) else "FAIL",
        "fixtures": fixture_checks,
        "pipeline_mode": pipeline.mode,
        "network_bytes": 0,
        "real_pilot_run": False,
        "report": str(reports / "pilot_report.json"),
    }
    _write_json(reports / "pilot_report.json", report)
    _write_json(reports / "post_dedup_mixture.json", mixture)
    _write_json(reports / "dry_run_summary.json", summary)

    pipeline.close()
    selector.close()
    ledger.close()
    if not keep_workdir:
        staging = work / "budget_selector.sqlite"
        if staging.exists():
            staging.unlink()
    return summary


__all__ = [
    "AuditSampler",
    "BudgetResult",
    "DiskBackedBudgetSelector",
    "EXACT_PILOT_RAW_BYTES",
    "EXPECTED_CATEGORY_BYTES",
    "PilotConfig",
    "PilotSource",
    "ProvenanceLedger",
    "load_pilot_config",
    "preflight_pilot",
    "run_local_dry_run",
    "sha256_file",
    "validate_freeze_inputs",
]
