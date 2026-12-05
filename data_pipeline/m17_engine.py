"""Canonical, deterministic execution primitives for the M1.7 corpus engine."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Iterator, Mapping

from .dedup import _MinHasher, _pack_signature, _permutations
from .m17_dedup import GlobalDedupConfig, _shingles, _tokens, identity_pairs
from .m17_filters import ScriptMetrics, measure_script_metrics
from .normalization import (
    NormalizationProfile,
    normalize_code,
    normalize_math,
    normalize_text,
    profile_for_record,
)
from .schema import content_hash
from .schema_v2 import M17Record

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NearDupFeatures:
    """Record-local facts used for LSH lookup and MinHash verification."""

    token_count: int
    shingle_count: int
    signature: tuple[int, ...]
    packed_signature: bytes
    eligible: bool


@dataclass(frozen=True)
class FilterFacts:
    """Pure payload facts used by policy filters in the serial reducer."""

    script_metrics: ScriptMetrics
    utf8_bytes: int
    stripped_empty: bool
    has_null: bool
    alnum_fraction: float
    entropy: float


@dataclass(frozen=True)
class FeatureBundle:
    """Immutable output of the one canonical feature-extraction function."""

    raw_hash: str
    normalized_hash: str
    normalization_profile: str
    detection_text: str
    near_dup: NearDupFeatures
    identities: tuple[tuple[str, str], ...]
    filter_facts: FilterFacts


def make_hasher(config: GlobalDedupConfig) -> _MinHasher:
    return _MinHasher(_permutations(config.num_perm, config.seed))


@dataclass(frozen=True)
class NormalizationSample:
    """One record's normalization cost. Operational profiling only.

    This never reaches a record, a manifest, RunIdentity or corpus identity:
    it carries wall-clock time, which is not reproducible by construction.
    """

    profile: str
    input_bytes: int
    seconds: float
    ascii_detection: bool


@dataclass
class NormalizationTelemetry:
    """Per-profile normalization accounting for the corpus feature stage.

    Answers the two questions a normalization optimization has to be decided
    from: how much of the feature stage each profile actually costs on a real
    corpus, and — for CODE — what fraction of inputs an ASCII-only fast path
    would even cover. `ascii_detection` is exact for that purpose: the numeric
    substitution and the layout collapse neither add nor remove non-ASCII
    characters, so the detection text is ASCII precisely when the numeric
    substitution's input was.
    """

    enabled: bool = False
    records: int = 0
    seconds: float = 0.0
    profiles: dict[str, dict[str, Any]] = field(default_factory=dict)

    def _bucket(self, profile: str) -> dict[str, Any]:
        bucket = self.profiles.get(profile)
        if bucket is None:
            bucket = {"records": 0, "input_bytes": 0, "seconds": 0.0}
            if profile == NormalizationProfile.CODE.value:
                bucket.update(
                    normalize_calls=0, ascii_inputs=0, non_ascii_inputs=0
                )
            self.profiles[profile] = bucket
        return bucket

    def observe(self, sample: NormalizationSample | None) -> None:
        if sample is None:
            return
        self.enabled = True
        self.records += 1
        self.seconds += sample.seconds
        bucket = self._bucket(sample.profile)
        bucket["records"] += 1
        bucket["input_bytes"] += sample.input_bytes
        bucket["seconds"] += sample.seconds
        if sample.profile == NormalizationProfile.CODE.value:
            bucket["normalize_calls"] += 1
            key = "ascii_inputs" if sample.ascii_detection else "non_ascii_inputs"
            bucket[key] += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "records": self.records,
            "seconds": self.seconds,
            "profiles": {name: dict(bucket) for name, bucket in sorted(self.profiles.items())},
        }


# Off by default: when disabled the feature path pays one global lookup and one
# branch per record and takes no clock readings at all.
_PROFILE_NORMALIZATION = False
_NORMALIZATION_SAMPLE: NormalizationSample | None = None


def set_normalization_profiling(enabled: bool) -> None:
    """Enable or disable per-record normalization accounting in this process."""

    global _PROFILE_NORMALIZATION
    _PROFILE_NORMALIZATION = bool(enabled)


def take_normalization_sample() -> NormalizationSample | None:
    """Consume the sample produced by the most recent ``compute_features``."""

    global _NORMALIZATION_SAMPLE
    sample, _NORMALIZATION_SAMPLE = _NORMALIZATION_SAMPLE, None
    return sample


def _normalize(profile: NormalizationProfile, payload: str):
    if profile is NormalizationProfile.TEXT:
        return normalize_text(payload)
    if profile is NormalizationProfile.MATH:
        return normalize_math(payload)
    return normalize_code(payload)


def compute_features(
    record: M17Record,
    config: GlobalDedupConfig,
    hasher: _MinHasher | None = None,
) -> FeatureBundle:
    """Compute every expensive, deterministic record-local fact exactly once."""

    global _NORMALIZATION_SAMPLE
    selected = profile_for_record(record)
    if _PROFILE_NORMALIZATION:
        started = time.perf_counter()
        representations = _normalize(selected, record.payload)
        normalization_seconds = time.perf_counter() - started
    else:
        representations = _normalize(selected, record.payload)
        normalization_seconds = 0.0

    tokens = _tokens(representations.detection)
    eligible = len(tokens) >= config.min_tokens_for_near_dup
    if eligible:
        grams = _shingles(tokens, config.shingle_size)
        signature = (hasher or make_hasher(config)).signature(grams)
        packed = _pack_signature(signature)
    else:
        grams = set()
        signature = ()
        packed = b""

    payload = record.payload
    counts = Counter(payload)
    payload_length = len(payload)
    entropy = -sum(
        (count / payload_length) * math.log2(count / payload_length)
        for count in counts.values()
    ) if payload_length else 0.0
    alnum_fraction = (
        sum(character.isalnum() for character in payload) / payload_length
        if payload_length
        else 0.0
    )

    utf8_bytes = len(payload.encode("utf-8"))
    if _PROFILE_NORMALIZATION:
        # Reuses utf8_bytes rather than re-encoding, and str.isascii() is O(1)
        # on CPython, so the only added cost is the two clock reads above.
        _NORMALIZATION_SAMPLE = NormalizationSample(
            profile=selected.value,
            input_bytes=utf8_bytes,
            seconds=normalization_seconds,
            ascii_detection=representations.detection.isascii(),
        )

    return FeatureBundle(
        raw_hash=record.content_hash
        or content_hash(record.payload, normalized=False),
        normalized_hash=representations.normalized_hash,
        normalization_profile=selected.value,
        detection_text=representations.detection,
        near_dup=NearDupFeatures(
            token_count=len(tokens),
            shingle_count=len(grams),
            signature=signature,
            packed_signature=packed,
            eligible=eligible,
        ),
        identities=identity_pairs(record),
        filter_facts=FilterFacts(
            script_metrics=measure_script_metrics(record),
            utf8_bytes=utf8_bytes,
            stripped_empty=not payload.strip(),
            has_null="\x00" in payload,
            alnum_fraction=alnum_fraction,
            entropy=entropy,
        ),
    )


def apply_features(record: M17Record, features: FeatureBundle) -> None:
    """Attach facts needed by policy and persistence without replacing payload."""

    record.content_hash = features.raw_hash
    record.normalized_hash = features.normalized_hash
    record.extra["normalization_profile"] = features.normalization_profile
    record.extra["detection_representation"] = features.detection_text


@dataclass(frozen=True)
class RunIdentity:
    """Semantic inputs whose change makes an existing checkpoint stale.

    Worker count, queue depth, progress interval and batch size are deliberately
    absent because they change scheduling, not corpus semantics.
    """

    config_hash: str
    source_revisions_hash: str
    normalization_version: str
    dedup_params_hash: str
    rights_policy_hash: str
    protected_eval_freeze_hash: str
    tokenizer_artifact_sha: str
    schema_version: str

    @staticmethod
    def hash_value(value: Any) -> str:
        encoded = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def from_inputs(
        cls,
        *,
        semantic_config: Mapping[str, Any],
        source_revisions: Mapping[str, str],
        normalization_version: str,
        dedup_config: GlobalDedupConfig,
        rights_policy: Any,
        protected_eval_freeze: Any,
        tokenizer_artifact_sha: str,
        schema_version: str,
    ) -> "RunIdentity":
        return cls(
            config_hash=cls.hash_value(semantic_config),
            source_revisions_hash=cls.hash_value(source_revisions),
            normalization_version=normalization_version,
            dedup_params_hash=cls.hash_value(asdict(dedup_config)),
            rights_policy_hash=cls.hash_value(rights_policy),
            protected_eval_freeze_hash=cls.hash_value(protected_eval_freeze),
            tokenizer_artifact_sha=tokenizer_artifact_sha,
            schema_version=schema_version,
        )

    @property
    def fingerprint(self) -> str:
        return self.hash_value(asdict(self))

    def to_dict(self) -> dict[str, str]:
        return {**asdict(self), "fingerprint": self.fingerprint}


@dataclass(frozen=True)
class CheckpointCursor:
    last_committed_ordinal: int = -1
    phase: str = "feature_reduce"
    batch_id: int = 0

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


@dataclass
class PhaseProgress:
    phase: str
    completed: int = 0
    total: int | None = None
    started_at: float = 0.0
    minhash_signatures: int = 0
    sqlite_changes: int = 0
    workers: int = 1
    in_flight: int = 0

    def snapshot(self) -> dict[str, Any]:
        elapsed = max(0.0, time.perf_counter() - self.started_at)
        rate = self.completed / elapsed if elapsed else 0.0
        remaining = None if self.total is None else max(0, self.total - self.completed)
        eta = (remaining / rate) if remaining is not None and rate > 0 else None
        return {
            "phase": self.phase,
            "completed": self.completed,
            "total": self.total,
            "elapsed_seconds": elapsed,
            "records_per_second": rate,
            "remaining": remaining,
            "eta_seconds": eta,
            "minhash_signatures": self.minhash_signatures,
            "minhash_signatures_per_second": (
                self.minhash_signatures / elapsed if elapsed else 0.0
            ),
            "sqlite_changes": self.sqlite_changes,
            "workers": self.workers,
            "in_flight": self.in_flight,
        }


@dataclass
class FeatureMapTelemetry:
    """Parent-side queue and reorder measurements for feature scheduling."""

    submitted: int = 0
    completed: int = 0
    yielded: int = 0
    input_payload_bytes: int = 0
    max_pending: int = 0
    max_ready: int = 0
    max_buffered: int = 0

    def observe(self, pending: int, ready: int) -> None:
        self.max_pending = max(self.max_pending, pending)
        self.max_ready = max(self.max_ready, ready)
        self.max_buffered = max(self.max_buffered, pending + ready)

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class ProgressReporter:
    """Phase-aware, data-based progress callbacks with no invented totals."""

    def __init__(
        self,
        callback: Callable[[dict[str, Any]], None] | None = None,
        *,
        interval_seconds: float = 1.0,
    ) -> None:
        self.callback = callback
        self.interval_seconds = max(0.0, interval_seconds)
        self.current: PhaseProgress | None = None
        self._last_emit = 0.0

    def begin(self, phase: str, *, total: int | None, workers: int) -> None:
        self.current = PhaseProgress(
            phase=phase, total=total, workers=workers, started_at=time.perf_counter()
        )
        self.emit(force=True)

    def advance(
        self,
        *,
        minhash: bool = False,
        sqlite_changes: int = 0,
        in_flight: int = 0,
    ) -> None:
        if self.current is None:
            return
        self.current.completed += 1
        self.current.minhash_signatures += int(minhash)
        self.current.sqlite_changes += sqlite_changes
        self.current.in_flight = in_flight
        self.emit()

    def emit(self, *, force: bool = False) -> None:
        if self.current is None or self.callback is None:
            return
        now = time.perf_counter()
        if force or now - self._last_emit >= self.interval_seconds:
            self.callback(self.current.snapshot())
            self._last_emit = now

    def finish(self) -> None:
        self.emit(force=True)


_WORKER_CONFIG: GlobalDedupConfig | None = None
_WORKER_HASHER: _MinHasher | None = None


def _init_worker(
    config: GlobalDedupConfig, profile_normalization: bool = False
) -> None:
    global _WORKER_CONFIG, _WORKER_HASHER
    _WORKER_CONFIG = config
    _WORKER_HASHER = make_hasher(config)
    set_normalization_profiling(profile_normalization)


def _worker_compute(
    item: tuple[int, M17Record]
) -> tuple[int, M17Record, FeatureBundle, NormalizationSample | None]:
    ordinal, record = item
    if _WORKER_CONFIG is None or _WORKER_HASHER is None:
        raise RuntimeError("M1.7 feature worker was not initialized")
    features = compute_features(record, _WORKER_CONFIG, _WORKER_HASHER)
    # ``None`` unless profiling is on, so the normal path ships nothing extra.
    return ordinal, record, features, take_normalization_sample()


def bounded_feature_map(
    records: Iterable[tuple[int, M17Record]],
    config: GlobalDedupConfig,
    *,
    workers: int = 1,
    max_in_flight: int = 64,
    telemetry: FeatureMapTelemetry | None = None,
    normalization: NormalizationTelemetry | None = None,
    profile_normalization: bool = False,
) -> Iterator[tuple[int, M17Record, FeatureBundle, int]]:
    """Yield features in stable ordinal order with a bounded submission window.

    ``profile_normalization`` is operational: it changes what is measured, never
    what is computed.
    """

    if workers <= 1:
        set_normalization_profiling(profile_normalization)
        hasher = make_hasher(config)
        try:
            for ordinal, record in records:
                if telemetry is not None:
                    telemetry.submitted += 1
                    telemetry.input_payload_bytes += len(record.payload.encode("utf-8"))
                    telemetry.observe(1, 0)
                features = compute_features(record, config, hasher)
                if normalization is not None:
                    normalization.observe(take_normalization_sample())
                yield ordinal, record, features, 0
                if telemetry is not None:
                    telemetry.completed += 1
                    telemetry.yielded += 1
        finally:
            set_normalization_profiling(False)
        return
    if max_in_flight < workers:
        raise ValueError("max_in_flight must be at least workers")

    source = iter(records)
    pending: dict[Future[tuple[int, M17Record, FeatureBundle, Any]], int] = {}
    ready: dict[int, tuple[M17Record, FeatureBundle]] = {}
    next_ordinal: int | None = None
    exhausted = False
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(config, profile_normalization),
    ) as pool:
        try:
            while pending or not exhausted:
                # The bound covers unfinished futures *and* completed results
                # waiting behind an earlier ordinal. Capping only ``pending``
                # lets stragglers grow ``ready`` without limit while the pool
                # keeps accepting replacement work.
                while (
                    not exhausted
                    and len(pending) + len(ready) < max_in_flight
                ):
                    try:
                        item = next(source)
                    except StopIteration:
                        exhausted = True
                        break
                    if next_ordinal is None:
                        next_ordinal = item[0]
                    future = pool.submit(_worker_compute, item)
                    pending[future] = item[0]
                    if telemetry is not None:
                        telemetry.submitted += 1
                        telemetry.input_payload_bytes += len(
                            item[1].payload.encode("utf-8")
                        )
                        telemetry.observe(len(pending), len(ready))
                if not pending:
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    expected = pending.pop(future)
                    ordinal, record, features, sample = future.result()
                    if ordinal != expected:
                        raise RuntimeError("feature worker returned the wrong ordinal")
                    if normalization is not None:
                        normalization.observe(sample)
                    ready[ordinal] = (record, features)
                    if telemetry is not None:
                        telemetry.completed += 1
                        telemetry.observe(len(pending), len(ready))
                while next_ordinal is not None and next_ordinal in ready:
                    record, features = ready.pop(next_ordinal)
                    yield next_ordinal, record, features, len(pending) + len(ready)
                    if telemetry is not None:
                        telemetry.yielded += 1
                        telemetry.observe(len(pending), len(ready))
                    next_ordinal += 1
        except BaseException:
            for future in pending:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise


def log_minhash_backend(config: GlobalDedupConfig) -> str:
    backend = make_hasher(config).backend
    logger.info("M1.7 MinHash backend: %s (pid=%s)", backend, os.getpid())
    return backend


__all__ = [
    "CheckpointCursor",
    "FeatureBundle",
    "FeatureMapTelemetry",
    "FilterFacts",
    "NearDupFeatures",
    "NormalizationSample",
    "NormalizationTelemetry",
    "PhaseProgress",
    "ProgressReporter",
    "RunIdentity",
    "apply_features",
    "bounded_feature_map",
    "compute_features",
    "log_minhash_backend",
    "make_hasher",
    "set_normalization_profiling",
    "take_normalization_sample",
]
