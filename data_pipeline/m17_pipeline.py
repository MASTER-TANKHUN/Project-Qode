"""M1.7 bounded-memory orchestration over canonical source adapters."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Literal, Sequence

from .contamination import ProtectedEvalRegistry, RegistryGate, required_registry_check_order
from .license_policy import LicenseResolver
from .m17_adapters import IterableM17Source, M17SourceAdapter
from .m17_dedup import GlobalDedupConfig, GlobalDedupStats, GlobalDedupStore
from .m17_engine import (
    CheckpointCursor,
    FeatureMapTelemetry,
    NormalizationTelemetry,
    ProgressReporter,
    RunIdentity,
    apply_features,
    bounded_feature_map,
    log_minhash_backend,
)
from .m17_filters import M17FilterConfig, M17FilterStats, apply_m17_filters
from .routing import RouteCounter, assign_primary_route
from .schema_v2 import M17Record, SCHEMA_VERSION_V2
from .source_manifest import SourceManifest, SourceManifestEntry, load_source_manifest


@dataclass
class M17PipelineConfig:
    work_dir: str | Path = "data/processed/m17_work"
    filter_config: M17FilterConfig = field(default_factory=M17FilterConfig)
    dedup_config: GlobalDedupConfig = field(default_factory=GlobalDedupConfig)
    source_manifest: SourceManifest | str | Path | None = None
    protected_registry: ProtectedEvalRegistry | str | Path | None = None
    mode: Literal["measurement", "training"] = "training"
    allow_unapproved_for_training: bool = False
    license_resolver: LicenseResolver = field(default_factory=LicenseResolver)
    pipeline_revision: str = "m1.7-canonical-engine-v2"
    workers: int = 1
    max_in_flight: int = 64
    batch_size: int = 128
    resume: bool = False
    progress_interval: float = 1.0
    tokenizer_artifact_sha: str = "none"
    normalization_version: str = "m17-normalization-v1"
    sqlite_cache_mib: int = 2
    sqlite_mmap_mib: int = 0
    # Operational profiling switch. Deliberately absent from ``semantic_config``
    # in ``_run_identity``: it changes what is measured, not what is computed,
    # so it must never invalidate a checkpoint or alter corpus identity.
    profile_normalization: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"measurement", "training"}:
            raise ValueError("mode must be 'measurement' or 'training'")
        if self.workers <= 0:
            raise ValueError("workers must be positive")
        if self.max_in_flight < self.workers:
            raise ValueError("max_in_flight must be at least workers")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.sqlite_cache_mib <= 0 or self.sqlite_mmap_mib < 0:
            raise ValueError("invalid SQLite cache/mmap budget")

    def load_policy_files(self) -> None:
        if isinstance(self.source_manifest, (str, Path)):
            self.source_manifest = load_source_manifest(self.source_manifest)
        if isinstance(self.protected_registry, (str, Path)):
            self.protected_registry = ProtectedEvalRegistry.from_yaml(self.protected_registry)

    def to_dict(self) -> dict:
        manifest = self.source_manifest
        registry = self.protected_registry
        return {
            "work_dir": str(self.work_dir),
            "filters": self.filter_config.to_dict(),
            "dedup": asdict(self.dedup_config),
            "source_manifest": bool(manifest),
            "protected_registry": bool(registry),
            "mode": self.mode,
            "allow_unapproved_for_training": self.allow_unapproved_for_training,
            "pipeline_revision": self.pipeline_revision,
            "workers": self.workers,
            "max_in_flight": self.max_in_flight,
            "batch_size": self.batch_size,
            "resume": self.resume,
            "sqlite_cache_mib": self.sqlite_cache_mib,
            "sqlite_mmap_mib": self.sqlite_mmap_mib,
            "profile_normalization": self.profile_normalization,
        }


@dataclass
class M17PipelineResult:
    store: GlobalDedupStore
    filter_stats: M17FilterStats
    dedup_stats: GlobalDedupStats
    routes: RouteCounter
    registry_matches: int
    registry_raw_stage_matches: int
    registry_events: list[str]
    source_counts: dict[str, int]
    elapsed_seconds: float
    mode: str
    run_identity: dict[str, str] = field(default_factory=dict)
    checkpoint: dict[str, Any] = field(default_factory=dict)
    minhash_backend: str = "unknown"
    progress: dict[str, Any] = field(default_factory=dict)
    execution: dict[str, Any] = field(default_factory=dict)

    def iter_records(self, *, include_rejected: bool = False) -> Iterator[M17Record]:
        return self.store.iter_records(include_rejected=include_rejected)

    def iter_training_records(self) -> Iterator[M17Record]:
        """Yield only admitted train/validation rows; measurement rows never qualify."""

        return self.store.iter_records(training_only=True)

    def close(self) -> None:
        self.store.close()

    def to_dict(self) -> dict:
        return {
            "filter_stats": self.filter_stats.to_dict(),
            "dedup_stats": self.dedup_stats.to_dict(),
            "routes": self.routes.to_dict(),
            "registry_matches": self.registry_matches,
            "registry_raw_stage_matches": self.registry_raw_stage_matches,
            "registry_events": list(self.registry_events),
            "source_counts": dict(self.source_counts),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "mode": self.mode,
            "run_identity": dict(self.run_identity),
            "checkpoint": dict(self.checkpoint),
            "minhash_backend": self.minhash_backend,
            "progress": dict(self.progress),
            "execution": dict(self.execution),
        }


def _as_adapters(sources: M17SourceAdapter | Iterable[M17Record] | Sequence[M17SourceAdapter]) -> Iterator[M17SourceAdapter]:
    if isinstance(sources, M17SourceAdapter):
        yield sources
        return
    if isinstance(sources, Sequence) and sources and all(isinstance(item, M17SourceAdapter) for item in sources):
        yield from sources
        return
    # A raw iterable is already canonical; wrap it without adding provider
    # metadata that was not present on the records.
    yield IterableM17Source(
        sources, source_dataset="iterable", source_family="UNKNOWN", source_revision="UNKNOWN"
    )


def _manifest_entry(config: M17PipelineConfig, adapter: M17SourceAdapter) -> SourceManifestEntry | None:
    if not isinstance(config.source_manifest, SourceManifest):
        return None
    try:
        return config.source_manifest.get(adapter.source_dataset)
    except KeyError:
        raise ValueError(f"adapter source_dataset {adapter.source_dataset!r} is absent from manifest")


def _provenance_mismatch_reason(
    adapter: M17SourceAdapter, entry: SourceManifestEntry | None, record: M17Record
) -> str | None:
    if entry is None:
        return None
    expected = {
        "source_dataset": entry.name,
        "source_family": entry.family,
        "source_revision": entry.version_revision,
    }
    adapter_values = {
        "source_dataset": adapter.source_dataset,
        "source_family": adapter.source_family,
        "source_revision": adapter.source_revision,
    }
    for field, value in adapter_values.items():
        if value != expected[field]:
            return f"adapter_{field}_mismatch:{value!r}!={expected[field]!r}"
    for field, expected_value in expected.items():
        value = getattr(record, field)
        if value != expected_value:
            return f"record_{field}_mismatch:{value!r}!={expected_value!r}"
    return None


def _force_block(record: M17Record, reason: str) -> None:
    """Fail closed while retaining any upstream diagnostic as audit metadata."""

    if record.rejection_reason and record.rejection_reason != reason:
        record.quality_scores.setdefault(
            "upstream_rejection_reason", record.rejection_reason
        )
    record.split = "blocked"
    record.rejected = True
    record.rejection_reason = reason


def _registry_identity(registry: ProtectedEvalRegistry) -> dict[str, Any]:
    """Compact deterministic protected-eval freeze identity."""

    def bloom_rows(values: dict[str, tuple[Any, str]]) -> list[tuple[Any, ...]]:
        return sorted(
            (
                name,
                bloom.bit_count,
                bloom.hash_count,
                hashlib.sha256(bloom.bits).hexdigest(),
                tag,
            )
            for name, (bloom, tag) in values.items()
        )

    return {
        "families": registry.family_names,
        "exact_hashes": sorted(registry.exact_hashes.items()),
        "normalized_hashes": sorted(registry.normalized_hashes.items()),
        "identities": sorted(registry.identity_fields.items()),
        "minhash_signatures": sorted(
            (
                key,
                hashlib.sha256(repr(signature).encode("ascii")).hexdigest(),
                tag,
            )
            for key, (signature, tag) in registry.minhash_signatures.items()
        ),
        "ast_signatures": sorted(registry.ast_signatures.items()),
        "temporal_cutoffs": sorted(
            (key, cutoff.isoformat(), tag, sorted(scopes))
            for key, (cutoff, tag, scopes) in registry.temporal_cutoffs.items()
        ),
        "exact_blooms": bloom_rows(registry.exact_blooms),
        "normalized_blooms": bloom_rows(registry.normalized_blooms),
    }


def _run_identity(
    config: M17PipelineConfig,
    adapters: Sequence[M17SourceAdapter],
    registry: ProtectedEvalRegistry,
) -> RunIdentity:
    source_revisions = {
        f"{index}:{adapter.source_dataset}": adapter.source_revision
        for index, adapter in enumerate(adapters)
    }
    semantic_config = {
        "filters": config.filter_config.to_dict(),
        "mode": config.mode,
        "allow_unapproved_for_training": config.allow_unapproved_for_training,
        "pipeline_revision": config.pipeline_revision,
        "source_manifest": (
            config.source_manifest.to_dict()
            if isinstance(config.source_manifest, SourceManifest)
            else None
        ),
    }
    rights_policy = {
        "trusted_dataset_exceptions": {
            key: asdict(value)
            for key, value in sorted(
                getattr(
                    config.license_resolver, "trusted_dataset_exceptions", {}
                ).items()
            )
        }
    }
    return RunIdentity.from_inputs(
        semantic_config=semantic_config,
        source_revisions=source_revisions,
        normalization_version=config.normalization_version,
        dedup_config=config.dedup_config,
        rights_policy=rights_policy,
        protected_eval_freeze=_registry_identity(registry),
        tokenizer_artifact_sha=config.tokenizer_artifact_sha,
        schema_version=SCHEMA_VERSION_V2,
    )


def _write_checkpoint_sidecar(
    path: Path, identity: RunIdentity, cursor: CheckpointCursor
) -> None:
    """Write a derived convenience view; SQLite remains authoritative."""

    payload = {
        "authoritative_source": "global_dedup.sqlite:pipeline_checkpoint",
        "run_identity": identity.to_dict(),
        "cursor": cursor.to_dict(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _prepare_records(
    adapters: Sequence[M17SourceAdapter],
    config: M17PipelineConfig,
    source_counts: dict[str, int],
    *,
    skip_through: int,
) -> Iterator[tuple[int, M17Record]]:
    ordinal = -1
    for adapter in adapters:
        entry = _manifest_entry(config, adapter)
        source_allowed = (
            entry.acquisition_ready(
                purpose=config.mode,
                explicit_promotion=(
                    config.allow_unapproved_for_training
                    if config.mode == "training"
                    else False
                ),
            )
            if entry is not None
            else True
        )
        priority = entry.priority if entry is not None else None
        for record in adapter.records():
            ordinal += 1
            source_counts[record.source_dataset] = (
                source_counts.get(record.source_dataset, 0) + 1
            )
            if ordinal <= skip_through:
                continue
            record.pipeline_revision = config.pipeline_revision
            provenance_reason = _provenance_mismatch_reason(adapter, entry, record)
            inconsistent_state: str | None = None
            if record.rejection_reason is not None and not record.rejected:
                inconsistent_state = "rejection_reason_without_rejected"
            elif record.split in {"blocked", "quarantine"} and not record.rejected:
                inconsistent_state = f"{record.split}_split_without_rejected"

            if not source_allowed or provenance_reason is not None:
                if provenance_reason is not None:
                    reason = f"source_provenance_mismatch:{provenance_reason}"
                elif entry is not None and entry.unresolved_revision:
                    reason = (
                        "source_acquisition_revision_unresolved:"
                        f"{entry.version_revision}"
                    )
                else:
                    reason = (
                        "source_status_not_trainable:"
                        f"{entry.status if entry else 'UNKNOWN'}"
                    )
                _force_block(record, reason)
            elif inconsistent_state is not None:
                _force_block(record, f"inconsistent_input_state:{inconsistent_state}")
            elif record.rejected:
                if record.split not in {"blocked", "quarantine"}:
                    record.split = "blocked"
                if record.rejection_reason is None:
                    record.rejection_reason = "pre_rejected"
            elif config.mode == "measurement":
                record.split = "measurement"
            elif record.split in {"unassigned", "measurement"}:
                record.split = "train"
            record.extra["_m17_source_priority"] = priority
            yield ordinal, record


def run_m17_pipeline(
    sources: M17SourceAdapter | Iterable[M17Record] | Sequence[M17SourceAdapter],
    cfg: M17PipelineConfig | None = None,
    *,
    run_id: str = "fixture",
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> M17PipelineResult:
    """Run the canonical ``compute -> serial reduce`` M1.7 architecture."""

    config = cfg or M17PipelineConfig()
    config.load_policy_files()
    started = time.perf_counter()
    work_dir = Path(config.work_dir) / run_id
    work_dir.mkdir(parents=True, exist_ok=True)
    store = GlobalDedupStore(
        work_dir / "global_dedup.sqlite",
        config.dedup_config,
        cache_mib=config.sqlite_cache_mib,
        mmap_mib=config.sqlite_mmap_mib,
    )
    try:
        return _run_m17_pipeline_with_store(
            sources,
            config,
            started,
            store,
            progress_callback=progress_callback,
        )
    except BaseException:
        store.close()
        raise


def _run_m17_pipeline_with_store(
    sources: M17SourceAdapter | Iterable[M17Record] | Sequence[M17SourceAdapter],
    config: M17PipelineConfig,
    started: float,
    store: GlobalDedupStore,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> M17PipelineResult:
    adapters = list(_as_adapters(sources))
    filters = M17FilterStats()
    routes = RouteCounter()
    registry = config.protected_registry if isinstance(config.protected_registry, ProtectedEvalRegistry) else ProtectedEvalRegistry()
    identity = _run_identity(config, adapters, registry)
    backend = log_minhash_backend(config.dedup_config)
    registry_matches = 0
    registry_raw_stage_matches = 0
    registry_events: list[str] = []
    source_counts: dict[str, int] = {}

    checkpoint_row = store.load_checkpoint()
    skip_through = -1
    batch_id = 0
    if config.resume:
        if checkpoint_row is None:
            existing = int(store.conn.execute("SELECT COUNT(*) FROM records").fetchone()[0])
            if existing:
                raise RuntimeError("cannot resume: semantic state has no checkpoint cursor")
        else:
            saved_identity, saved_cursor = checkpoint_row
            if saved_identity.get("fingerprint") != identity.fingerprint:
                raise RuntimeError(
                    "stale M1.7 checkpoint: RunIdentity mismatch "
                    f"({saved_identity.get('fingerprint')} != {identity.fingerprint})"
                )
            skip_through = int(saved_cursor["last_committed_ordinal"])
            batch_id = int(saved_cursor["batch_id"])

    reporter = ProgressReporter(
        progress_callback, interval_seconds=config.progress_interval
    )
    reporter.begin("feature_reduce", total=None, workers=config.workers)
    feature_telemetry = FeatureMapTelemetry()
    normalization_telemetry = NormalizationTelemetry()
    stage_seconds: dict[str, float] = {
        "feature_map_next": 0.0,
        "route_raw": 0.0,
        "registry_pre": 0.0,
        "filter_policy": 0.0,
        "store_add": 0.0,
        "store_get": 0.0,
        "registry_post": 0.0,
        "store_update": 0.0,
        "checkpoint_commit": 0.0,
    }
    store_add_by_size: dict[str, dict[str, float | int]] = {
        "lt_1k": {"records": 0, "bytes": 0, "seconds": 0.0},
        "1k_to_100k": {"records": 0, "bytes": 0, "seconds": 0.0},
        "gte_100k": {"records": 0, "bytes": 0, "seconds": 0.0},
    }
    store_add_windows: list[dict[str, float | int]] = []
    window_records = 0
    window_seconds = 0.0
    sqlite_before = store.conn.total_changes
    last_committed = skip_through
    last_processed = skip_through
    batch_records = 0
    store.begin_batch()
    try:
        prepared = _prepare_records(
            adapters, config, source_counts, skip_through=skip_through
        )
        feature_iterator = iter(bounded_feature_map(
            prepared, config.dedup_config, workers=config.workers,
            max_in_flight=config.max_in_flight, telemetry=feature_telemetry,
            normalization=normalization_telemetry,
            profile_normalization=config.profile_normalization,
        ))
        while True:
            stage_started = time.perf_counter()
            try:
                ordinal, record, features, in_flight = next(feature_iterator)
            except StopIteration:
                stage_seconds["feature_map_next"] += (
                    time.perf_counter() - stage_started
                )
                break
            stage_seconds["feature_map_next"] += time.perf_counter() - stage_started

            stage_started = time.perf_counter()
            routes.observe_raw(record)
            stage_seconds["route_raw"] += time.perf_counter() - stage_started

            stage_started = time.perf_counter()
            gate = RegistryGate(registry)
            found = gate.check(record, "pre_transform")
            stage_seconds["registry_pre"] += time.perf_counter() - stage_started
            registry_raw_stage_matches += len(found)
            registry_events.append("pre_transform")
            if not found and not record.rejected and record.split not in {"blocked", "quarantine"}:
                stage_started = time.perf_counter()
                apply_features(record, features)
                reason = apply_m17_filters(
                    record,
                    config.filter_config,
                    stats=filters,
                    license_resolver=config.license_resolver,
                    filter_facts=features.filter_facts,
                )
                stage_seconds["filter_policy"] += (
                    time.perf_counter() - stage_started
                )
                if reason is None and not record.rejected:
                    routes.observe_accepted_pre_dedup(record)
            else:
                filters.seen += 1
                filters.rejected += 1
                filters.reasons[record.rejection_reason or "benchmark"] += 1

            priority = record.extra.pop("_m17_source_priority", None)
            stage_started = time.perf_counter()
            record_id = store.add(
                record, features, source_priority=priority
            )
            store_add_elapsed = time.perf_counter() - stage_started
            stage_seconds["store_add"] += store_add_elapsed
            byte_count = features.filter_facts.utf8_bytes
            size_key = (
                "lt_1k" if byte_count < 1_000
                else "1k_to_100k" if byte_count < 100_000
                else "gte_100k"
            )
            size_row = store_add_by_size[size_key]
            size_row["records"] = int(size_row["records"]) + 1
            size_row["bytes"] = int(size_row["bytes"]) + byte_count
            size_row["seconds"] = float(size_row["seconds"]) + store_add_elapsed
            window_records += 1
            window_seconds += store_add_elapsed
            if window_records == 1_000:
                store_add_windows.append({
                    "through_ordinal": ordinal,
                    "records": window_records,
                    "seconds": round(window_seconds, 6),
                })
                window_records = 0
                window_seconds = 0.0

            stage_started = time.perf_counter()
            persisted = store.get_record(record_id)
            stage_seconds["store_get"] += time.perf_counter() - stage_started
            for key in (
                "detection_representation",
                "minhash_signature",
                "ast_signature",
            ):
                if key in record.extra:
                    persisted.extra[key] = record.extra[key]
            stage_started = time.perf_counter()
            for stage in required_registry_check_order()[1:]:
                found = gate.check(persisted, stage)
                registry_raw_stage_matches += len(found)
                registry_events.append(stage)
            gate.assert_complete()
            registry_matches += len(gate.unique_matches())
            stage_seconds["registry_post"] += time.perf_counter() - stage_started

            stage_started = time.perf_counter()
            store.update_record(record_id, persisted)
            stage_seconds["store_update"] += time.perf_counter() - stage_started

            last_processed = ordinal
            batch_records += 1
            reporter.advance(
                minhash=features.near_dup.eligible,
                sqlite_changes=store.conn.total_changes - sqlite_before,
                in_flight=in_flight,
            )
            sqlite_before = store.conn.total_changes
            if batch_records >= config.batch_size:
                stage_started = time.perf_counter()
                batch_id += 1
                cursor = CheckpointCursor(ordinal, "feature_reduce", batch_id)
                store.save_checkpoint(cursor, identity)
                store.commit_batch()
                last_committed = ordinal
                _write_checkpoint_sidecar(
                    Path(store.db_path).with_name("progress.json"), identity, cursor
                )
                store.begin_batch()
                batch_records = 0
                stage_seconds["checkpoint_commit"] += (
                    time.perf_counter() - stage_started
                )
        if last_processed > last_committed or checkpoint_row is None:
            stage_started = time.perf_counter()
            batch_id += 1
            cursor = CheckpointCursor(last_processed, "feature_reduce", batch_id)
            store.save_checkpoint(cursor, identity)
            store.commit_batch()
            last_committed = last_processed
            _write_checkpoint_sidecar(
                Path(store.db_path).with_name("progress.json"), identity, cursor
            )
            stage_seconds["checkpoint_commit"] += (
                time.perf_counter() - stage_started
            )
        else:
            store.rollback_batch()
    except BaseException:
        store.rollback_batch()
        if last_committed >= 0:
            _write_checkpoint_sidecar(
                Path(store.db_path).with_name("progress.json"),
                identity,
                CheckpointCursor(last_committed, "feature_reduce", batch_id),
            )
        raise
    reporter.finish()

    store.finalize()
    # Route/accounting reads only canonical rows from the disk store.
    route_total = int(
        store.conn.execute(
            "SELECT COUNT(*) FROM records WHERE rejected=0 AND canonical_id=id"
        ).fetchone()[0]
    )
    reporter.begin("route_finalize", total=route_total, workers=1)
    sqlite_before = store.conn.total_changes
    route_batch = 0
    store.begin_batch()
    try:
        for record_id, record in store.iter_record_rows():
            assign_primary_route(record)
            routes.observe_post_global(record)
            store.update_record(record_id, record)
            route_batch += 1
            reporter.advance(
                sqlite_changes=store.conn.total_changes - sqlite_before
            )
            sqlite_before = store.conn.total_changes
            if route_batch >= config.batch_size:
                store.commit_batch()
                store.begin_batch()
                route_batch = 0
        store.commit_batch()
    except BaseException:
        store.rollback_batch()
        raise
    store.finalize()
    reporter.finish()
    final_cursor = CheckpointCursor(last_committed, "complete", batch_id + 1)
    with store.batch():
        store.save_checkpoint(final_cursor, identity)
    _write_checkpoint_sidecar(
        Path(store.db_path).with_name("progress.json"), identity, final_cursor
    )
    db_page_size = int(store.conn.execute("PRAGMA page_size").fetchone()[0])
    db_page_count = int(store.conn.execute("PRAGMA page_count").fetchone()[0])
    db_freelist_count = int(store.conn.execute("PRAGMA freelist_count").fetchone()[0])
    wal_path = Path(f"{store.db_path}-wal")
    if window_records:
        store_add_windows.append({
            "through_ordinal": last_processed,
            "records": window_records,
            "seconds": round(window_seconds, 6),
        })
    return M17PipelineResult(
        store=store,
        filter_stats=filters,
        dedup_stats=store.stats,
        routes=routes,
        registry_matches=registry_matches,
        registry_raw_stage_matches=registry_raw_stage_matches,
        registry_events=registry_events,
        source_counts=source_counts,
        elapsed_seconds=time.perf_counter() - started,
        mode=config.mode,
        run_identity=identity.to_dict(),
        checkpoint=final_cursor.to_dict(),
        minhash_backend=backend,
        progress=reporter.current.snapshot() if reporter.current else {},
        execution={
            "feature_map": feature_telemetry.to_dict(),
            "normalization": normalization_telemetry.to_dict(),
            "stage_seconds": {
                key: round(value, 6) for key, value in stage_seconds.items()
            },
            "store_add_by_size": {
                key: {
                    **value,
                    "seconds": round(float(value["seconds"]), 6),
                }
                for key, value in store_add_by_size.items()
            },
            "store_add_windows": store_add_windows,
            "sqlite": {
                "page_size": db_page_size,
                "page_count": db_page_count,
                "freelist_count": db_freelist_count,
                "database_bytes": db_page_size * db_page_count,
                "wal_bytes": wal_path.stat().st_size if wal_path.exists() else 0,
                "total_changes": store.conn.total_changes,
            },
        },
    )


__all__ = ["M17PipelineConfig", "M17PipelineResult", "run_m17_pipeline"]
