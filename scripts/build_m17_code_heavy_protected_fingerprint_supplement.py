#!/usr/bin/env python3
"""Field-aware APPS/CodeContests supplements for very large code payloads.

Feature extraction is a pure per-source-unit function and may run in a bounded
pool of worker processes. The coordinator is the sole owner of work admission,
artifact validation, atomic publication, authoritative SQLite state, failure
propagation, and the deterministic ascending-ordinal reduction. Worker count and
every other operational knob are excluded from RunIdentity, so changing them can
never alter or invalidate a committed feature artifact.
"""

from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import multiprocessing as mp
import os
import queue
import sqlite3
import struct
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterator

from google.protobuf.json_format import MessageToDict

from build_m17_protected_fingerprints import BloomBuilder, FALSE_POSITIVE_PROBABILITY, ROOT, sha256_file
from read_codecontests_riegeli import records as riegeli_records
from data_pipeline.normalization import normalize_code, normalize_math, normalize_text

REVISIONS = {
    "APPS": "21e74ddf8de1a21436da12e3e653065c5213e9d1",
    "CodeContests": "fa7a4f8139aab08362503f3344778eb86901709a",
}
CODE_KEYS = {"solution", "solutions", "incorrect_solutions", "starter_code"}
MATH_TEXT_KEYS = {"question", "description", "untranslated_description"}
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

# Feature-artifact schema. v2 appends a sentinel-delimited trailer so the
# coordinator can validate worker-reported counts in constant time instead of
# trusting them until the reduction pass.
FEATURE_SCHEMA = "m17-heavy-features-v2"
FEATURE_MAGIC = b"M17HF2\n"
TRAILER_SENTINEL = 0xFFFFFFFF
U32 = struct.Struct(">I")
U8 = struct.Struct("B")
TRAILER = struct.Struct(">IQQQ")

DEFAULT_WORKERS = 1
DEFAULT_MAX_IN_FLIGHT_PER_WORKER = 2
# A worker that dies without returning leaves an ignorable .tmp; its unit is
# recomputed. The bound stops a deterministically fatal unit from looping.
MAX_UNIT_ATTEMPTS = 2
POLL_SECONDS = 0.25


def apps_records(root: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    for path in (root / "train.jsonl", root / "test.jsonl"):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                for key in ("solutions", "input_output"):
                    try: row[key] = json.loads(row[key]) if row.get(key) else None
                    except json.JSONDecodeError: pass
                yield f"{path.stem}:{row['id']}", {
                    key: row.get(key) for key in
                    ("id", "question", "solutions", "input_output", "starter_code", "url")
                }


def codecontest_records(root: Path, proto_dir: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    sys.path.insert(0, str(proto_dir))
    import contest_problem_pb2  # type: ignore
    try:
        for path in sorted(root.glob("code_contests_*.riegeli*")):
            for index, payload in enumerate(riegeli_records(path)):
                message = contest_problem_pb2.ContestProblem.FromString(payload)
                row = MessageToDict(message, preserving_proto_field_name=True)
                yield f"{path.name}:{index}:{row.get('source')}:{row.get('name')}", row
    finally:
        sys.path.pop(0)


def records(family: str, root: Path, proto_dir: Path | None):
    if family == "APPS": return apps_records(root)
    if proto_dir is None: raise ValueError("--proto-dir is required")
    return codecontest_records(root, proto_dir)


def source_units(family: str, root: Path) -> list[Path]:
    if family == "APPS":
        return [root / "train.jsonl", root / "test.jsonl"]
    return sorted(root.glob("code_contests_*.riegeli*"))


def unit_records(
    family: str, path: Path, proto_dir: Path | None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    if family == "APPS":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                for key in ("solutions", "input_output"):
                    try: row[key] = json.loads(row[key]) if row.get(key) else None
                    except json.JSONDecodeError: pass
                yield f"{path.stem}:{row['id']}", {
                    key: row.get(key) for key in
                    ("id", "question", "solutions", "input_output", "starter_code", "url")
                }
        return
    if proto_dir is None:
        raise ValueError("--proto-dir is required")
    sys.path.insert(0, str(proto_dir))
    import contest_problem_pb2  # type: ignore
    try:
        for index, payload in enumerate(riegeli_records(path)):
            message = contest_problem_pb2.ContestProblem.FromString(payload)
            row = MessageToDict(message, preserving_proto_field_name=True)
            yield f"{path.name}:{index}:{row.get('source')}:{row.get('name')}", row
    finally:
        sys.path.pop(0)


def tagged_strings(value: Any, key: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        if len(value.strip()) >= 8: yield key.lower(), value
    elif isinstance(value, dict):
        for child_key, child in value.items(): yield from tagged_strings(child, str(child_key))
    elif isinstance(value, (list, tuple)):
        for child in value: yield from tagged_strings(child, key)


def hashes(row: dict[str, Any]) -> tuple[list[str], list[str]]:
    exact = set(); normalized = set()
    for key, text in tagged_strings(row):
        exact.add(hashlib.sha256(text.encode()).hexdigest())
        normalizers = (normalize_code,) if key in CODE_KEYS else (
            (normalize_text, normalize_math) if key in MATH_TEXT_KEYS else (normalize_text,)
        )
        for normalizer in normalizers:
            result = normalizer(text)
            normalized.add(result.normalized_hash)
            normalized.add(hashlib.sha256(result.detection.encode()).hexdigest())
    return sorted(exact), sorted(normalized)


def contains(bloom: BloomBuilder, value: str) -> bool:
    return all(bloom.bits[p // 8] & (1 << (p % 8)) for p in BloomBuilder._positions(value, bloom.bit_count, bloom.hash_count))


# --------------------------------------------------------------------------
# Feature artifact encoding
# --------------------------------------------------------------------------

def _encode_feature_record(
    identity: str, exact: list[str], normalized: list[str],
) -> bytes:
    encoded_identity = identity.encode("utf-8")
    parts = [U32.pack(len(encoded_identity)), encoded_identity]
    for group in (exact, normalized):
        parts.append(U32.pack(len(group)))
        for value in group:
            digest = bytes.fromhex(value)
            parts.append(U8.pack(len(digest)))
            parts.append(digest)
    return b"".join(parts)


def _write_feature_record(
    handle, identity: str, exact: list[str], normalized: list[str],
) -> None:
    handle.write(_encode_feature_record(identity, exact, normalized))


def _encode_feature_trailer(records: int, exact: int, normalized: int) -> bytes:
    # The sentinel cannot collide with an identity length, which is bounded by
    # the UTF-8 size of a source identity.
    return TRAILER.pack(TRAILER_SENTINEL, records, exact, normalized)


def _read_feature_trailer(path: Path) -> tuple[int, int, int]:
    with path.open("rb") as handle:
        if handle.read(len(FEATURE_MAGIC)) != FEATURE_MAGIC:
            raise ValueError(f"invalid heavy-feature artifact: {path}")
        handle.seek(-TRAILER.size, os.SEEK_END)
        sentinel, records, exact, normalized = TRAILER.unpack(handle.read(TRAILER.size))
    if sentinel != TRAILER_SENTINEL:
        raise ValueError(f"heavy-feature artifact is missing its trailer: {path}")
    return records, exact, normalized


def feature_records(path: Path) -> Iterator[tuple[str, list[str], list[str]]]:
    """Yield ``(identity, exact_hex, normalized_hex)`` in written order."""

    for identity, exact, normalized in feature_hash_blocks(path):
        yield (
            identity,
            [value.decode("ascii") for value in exact],
            [value.decode("ascii") for value in normalized],
        )


def feature_hash_blocks(path: Path) -> Iterator[tuple[str, list[bytes], list[bytes]]]:
    """Yield hashes as ASCII-hex bytes, which is what SHAKE-256 consumes.

    The whole artifact is read once and walked with slices; per-shard artifacts
    are ~9 MiB, and avoiding the bytes->str->bytes round trip removes two
    conversions per digest across 43.5M digests per reduction pass.
    """

    blob = path.read_bytes()
    if not blob.startswith(FEATURE_MAGIC):
        raise ValueError(f"invalid heavy-feature artifact: {path}")
    cursor = len(FEATURE_MAGIC)
    end = len(blob)
    unpack_u32 = U32.unpack_from
    hexlify = binascii.hexlify
    while cursor < end:
        (identity_length,) = unpack_u32(blob, cursor)
        cursor += U32.size
        if identity_length == TRAILER_SENTINEL:
            if cursor + TRAILER.size - U32.size != end:
                raise ValueError(f"trailing bytes after heavy-feature trailer: {path}")
            return
        identity = blob[cursor : cursor + identity_length].decode("utf-8")
        cursor += identity_length
        groups: list[list[bytes]] = []
        for _ in range(2):
            (count,) = unpack_u32(blob, cursor)
            cursor += U32.size
            values: list[bytes] = []
            for _index in range(count):
                size = blob[cursor]
                cursor += 1
                values.append(hexlify(blob[cursor : cursor + size]))
                cursor += size
            groups.append(values)
        yield identity, groups[0], groups[1]
    raise EOFError(f"heavy-feature artifact ended without a trailer: {path}")


# --------------------------------------------------------------------------
# Deterministic fault injection (tests only)
# --------------------------------------------------------------------------

class FaultPlan:
    """One-shot fault points keyed by ``(kind, ordinal)``.

    Markers live inside the builder's own checkpoint directory so a fault fires
    at most once per checkpoint even across process restarts, which is what the
    crash/resume regressions need.
    """

    KINDS = (
        "worker_crash_before_started", "worker_crash_before_close",
        "worker_crash_after_fsync", "fail_after_publication", "fail_after_commit",
    )

    def __init__(self, marker_dir: Path, spec: dict[str, Any] | None) -> None:
        self.marker_dir = marker_dir
        self.spec = spec or {}

    def delay(self, ordinal: int) -> float:
        return float(self.spec.get("delay", {}).get(str(ordinal), 0.0))

    def fires(self, kind: str, ordinal: int) -> bool:
        if ordinal not in self.spec.get(kind, []):
            return False
        marker = self.marker_dir / f"fault-{kind}-{ordinal}"
        try:
            marker.touch(exist_ok=False)
        except FileExistsError:
            return False
        return True


# --------------------------------------------------------------------------
# Pure worker-side feature extraction
# --------------------------------------------------------------------------

def extract_unit_features(task: dict[str, Any]) -> dict[str, Any]:
    """Pure per-unit feature extraction. Touches no shared or global state.

    Writes a unique temporary artifact, flushes, fsyncs and closes it, and
    returns only small metadata. The caller is responsible for validating the
    result, publishing it atomically, and committing it.
    """

    ordinal = task["ordinal"]
    temp = Path(task["temp_path"])
    faults = FaultPlan(Path(task["marker_dir"]), task.get("faults"))
    started = time.perf_counter()
    delay = faults.delay(ordinal)
    if delay:
        time.sleep(delay)
    records_count = exact_count = normalized_count = 0
    digest = hashlib.sha256()
    with temp.open("wb") as handle:
        handle.write(FEATURE_MAGIC)
        digest.update(FEATURE_MAGIC)
        for identity, record in unit_records(
            task["family"], Path(task["unit_path"]),
            Path(task["proto_dir"]) if task["proto_dir"] else None,
        ):
            exact, normalized = hashes(record)
            payload = _encode_feature_record(identity, exact, normalized)
            handle.write(payload)
            digest.update(payload)
            records_count += 1
            exact_count += len(exact)
            normalized_count += len(normalized)
        if faults.fires("worker_crash_before_close", ordinal):
            os._exit(70)
        payload = _encode_feature_trailer(records_count, exact_count, normalized_count)
        handle.write(payload)
        digest.update(payload)
        handle.flush()
        os.fsync(handle.fileno())
    if faults.fires("worker_crash_after_fsync", ordinal):
        os._exit(71)
    return {
        "ordinal": ordinal,
        "name": task["name"],
        "temp_path": str(temp),
        "sha256": digest.hexdigest(),
        "records": records_count,
        "exact_hashes": exact_count,
        "normalized_hashes": normalized_count,
        "seconds": time.perf_counter() - started,
    }


def _feature_worker(task_queue, result_queue) -> None:
    while True:
        task = task_queue.get()
        if task is None:
            return
        ordinal = task["ordinal"]
        # Dying here consumes an admitted task without ever attributing it to a
        # pid, which is the hardest crash window for the coordinator to recover.
        if FaultPlan(Path(task["marker_dir"]), task.get("faults")).fires(
            "worker_crash_before_started", ordinal
        ):
            os._exit(72)
        result_queue.put(("started", ordinal, os.getpid()))
        try:
            result_queue.put(("done", extract_unit_features(task)))
        except BaseException:  # noqa: BLE001 - forwarded verbatim to the coordinator
            # Report and keep serving. Exiting here would make a reported
            # failure indistinguishable from a crash, and the coordinator
            # propagates the error as soon as it reads the message.
            result_queue.put(("error", ordinal, traceback.format_exc()))


# --------------------------------------------------------------------------
# Transports. Both present the same interface to the coordinator.
# --------------------------------------------------------------------------

class _InlineTransport:
    """Single-process execution. The coordinator logic is unchanged."""

    workers = 1

    def __init__(self) -> None:
        self._pending: list[dict[str, Any]] = []

    def submit(self, task: dict[str, Any]) -> None:
        self._pending.append(task)

    def poll(self) -> list[tuple]:
        if not self._pending:
            return []
        task = self._pending.pop(0)
        messages: list[tuple] = [("started", task["ordinal"], os.getpid())]
        try:
            messages.append(("done", extract_unit_features(task)))
        except BaseException:  # noqa: BLE001
            messages.append(("error", task["ordinal"], traceback.format_exc()))
        return messages

    def dead_workers(self) -> list[int]:
        return []

    def shutdown(self) -> None:
        self._pending.clear()


class _ProcessTransport:
    """Bounded worker pool over spawned processes."""

    def __init__(self, workers: int) -> None:
        self.workers = workers
        context = mp.get_context("spawn")
        self._task_queue = context.Queue()
        self._result_queue = context.Queue()
        self._processes = [
            context.Process(
                target=_feature_worker,
                args=(self._task_queue, self._result_queue),
                daemon=True,
            )
            for _ in range(workers)
        ]
        for process in self._processes:
            process.start()
        self._alive = {process.pid for process in self._processes}

    def submit(self, task: dict[str, Any]) -> None:
        self._task_queue.put(task)

    def poll(self) -> list[tuple]:
        try:
            messages = [self._result_queue.get(timeout=POLL_SECONDS)]
        except queue.Empty:
            return []
        # Drain whatever else already arrived so the completed-result buffer is
        # observable. It cannot exceed max_in_flight: a worker only produces a
        # result for a task the coordinator admitted.
        while True:
            try:
                messages.append(self._result_queue.get_nowait())
            except queue.Empty:
                return messages

    def dead_workers(self) -> list[int]:
        dead = []
        for process in self._processes:
            if process.pid in self._alive and not process.is_alive():
                self._alive.discard(process.pid)
                dead.append(process.pid)
        return dead

    def replace_worker(self) -> None:
        context = mp.get_context("spawn")
        process = context.Process(
            target=_feature_worker,
            args=(self._task_queue, self._result_queue),
            daemon=True,
        )
        process.start()
        self._processes.append(process)
        self._alive.add(process.pid)

    def shutdown(self) -> None:
        for _ in self._processes:
            try:
                self._task_queue.put(None)
            except (ValueError, OSError):
                break
        for process in self._processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        # Unconsumed sentinels or results must never make shutdown block, so the
        # feeder threads are cancelled rather than drained.
        for handle in (self._task_queue, self._result_queue):
            handle.cancel_join_thread()
            handle.close()


# --------------------------------------------------------------------------
# Checkpoint state
# --------------------------------------------------------------------------

def _write_progress(
    conn: sqlite3.Connection,
    path: Path,
    *,
    phase: str,
    completed: int,
    total: int,
    started: float,
    records: int,
    last_unit: str | None,
    resume_scope: str,
    contiguous_ordinal: int | None = None,
    observability: dict[str, Any] | None = None,
) -> None:
    # Commit the cursor before deriving the human-readable sidecar. The SQLite
    # row is authoritative; a crash can only leave progress.json behind it.
    #
    # ``completed`` counts committed units, which under out-of-order completion
    # is NOT a contiguous cursor. ``contiguous_ordinal`` is reported separately
    # and never implies that a lower ordinal is committed.
    if contiguous_ordinal is None:
        contiguous_ordinal = completed - 1 if completed else -1
    values = {
        "phase": phase,
        "completed_units": str(completed),
        "total_units": str(total),
        "records": str(records),
        "last_committed_ordinal": str(contiguous_ordinal),
        "last_committed_unit": last_unit or "",
        "resume_scope": resume_scope,
    }
    with conn:
        conn.executemany(
            "INSERT OR REPLACE INTO metadata(key,value) VALUES(?,?)",
            values.items(),
        )
    authoritative = dict(
        conn.execute(
            "SELECT key,value FROM metadata WHERE key IN "
            "('phase','completed_units','total_units','records',"
            "'last_committed_ordinal','last_committed_unit','resume_scope')"
        )
    )
    elapsed = time.perf_counter() - started
    payload = {
        "authoritative_source": "checkpoint.sqlite",
        "phase": authoritative["phase"],
        "completed_units": int(authoritative["completed_units"]),
        "total_units": int(authoritative["total_units"]),
        "phase_percent": (100.0 * completed / total) if total else 100.0,
        "records": int(authoritative["records"]),
        "records_per_second": records / elapsed if elapsed else 0.0,
        "last_committed_ordinal": int(authoritative["last_committed_ordinal"]),
        "last_committed_unit": authoritative["last_committed_unit"] or None,
        "resume_scope": authoritative["resume_scope"],
    }
    if observability:
        payload["observability"] = observability
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _checkpoint_connection(path: Path, run_identity: str) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    mismatch = False
    with conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS feature_units(
                ordinal INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                input_sha256 TEXT NOT NULL,
                status TEXT NOT NULL,
                feature_path TEXT NOT NULL,
                feature_sha256 TEXT NOT NULL,
                records INTEGER NOT NULL,
                exact_hashes INTEGER NOT NULL,
                normalized_hashes INTEGER NOT NULL,
                seconds REAL NOT NULL,
                -- Commit order, which under parallel extraction is generally
                -- NOT ordinal order. Auditing only; reduction ignores it.
                commit_sequence INTEGER NOT NULL
            );
            """
        )
        row = conn.execute("SELECT value FROM metadata WHERE key='run_identity'").fetchone()
        if row and row[0] != run_identity:
            mismatch = True
        else:
            conn.execute(
                "INSERT OR REPLACE INTO metadata(key,value) VALUES('run_identity',?)",
                (run_identity,),
            )
    if mismatch:
        conn.close()
        raise RuntimeError("stale heavy-builder checkpoint: RunIdentity mismatch")
    return conn


def _contiguous_ordinal(committed: set[int]) -> int:
    ordinal = -1
    while ordinal + 1 in committed:
        ordinal += 1
    return ordinal


def _sweep_temporary_artifacts(feature_dir: Path) -> int:
    """Delete stale temporaries inside the builder's own feature directory.

    The sweep is confined to a directory this process created under the
    validated checkpoint directory and matches only the builder's own suffix.
    """

    removed = 0
    for path in feature_dir.glob("*.tmp"):
        if path.is_file():
            path.unlink()
            removed += 1
    return removed


# --------------------------------------------------------------------------
# Coordinator
# --------------------------------------------------------------------------

def _feature_extraction(
    *,
    conn: sqlite3.Connection,
    units: list[Path],
    artifacts: list[dict[str, Any]],
    family: str,
    proto_dir: Path | None,
    feature_dir: Path,
    checkpoint_dir: Path,
    progress_path: Path,
    phase_started: float,
    workers: int,
    max_in_flight: int,
    faults: FaultPlan,
    fail_after_feature_units: int | None,
) -> tuple[dict[int, Path], dict[str, Any]]:
    """Run every uncommitted unit and return committed artifacts by ordinal."""

    committed: dict[int, Path] = {}
    pending: list[int] = []
    for ordinal, (unit, artifact) in enumerate(zip(units, artifacts, strict=True)):
        row = conn.execute(
            "SELECT feature_path,feature_sha256 FROM feature_units "
            "WHERE ordinal=? AND name=? AND input_sha256=? AND status='COMMITTED'",
            (ordinal, unit.name, artifact["sha256"]),
        ).fetchone()
        if row:
            candidate = Path(row[0])
            if candidate.is_file() and sha256_file(candidate) == row[1]:
                committed[ordinal] = candidate
                continue
            raise RuntimeError(f"corrupt heavy-builder feature checkpoint: {unit.name}")
        pending.append(ordinal)

    _sweep_temporary_artifacts(feature_dir)
    observability = {
        "workers": workers,
        "max_in_flight": max_in_flight,
        "resumed_units": len(committed),
        "computed_units": 0,
        "recomputed_after_worker_death": 0,
        "discarded_duplicate_results": 0,
        # Total worker-death recoveries this run must stay bounded even if the
        # pool is failing repeatedly for an environmental reason.
        "recovery_budget": 2 * len(pending) + 8,
        "peak_in_flight": 0,
        "peak_completed_buffer": 0,
        "worker_seconds": 0.0,
    }
    if not pending:
        return committed, observability

    transport: _InlineTransport | _ProcessTransport = (
        _InlineTransport() if workers <= 1 else _ProcessTransport(workers)
    )
    attempts: dict[int, int] = {ordinal: 0 for ordinal in pending}
    deaths: dict[int, int] = {}
    queued = list(pending)
    in_flight: dict[int, int | None] = {}
    committed_this_run = 0
    try:
        while queued or in_flight:
            while queued and len(in_flight) < max_in_flight:
                ordinal = queued.pop(0)
                attempts[ordinal] += 1
                unit = units[ordinal]
                digest = hashlib.sha256(unit.name.encode()).hexdigest()[:16]
                transport.submit({
                    "ordinal": ordinal,
                    "name": unit.name,
                    "family": family,
                    "unit_path": str(unit),
                    "proto_dir": str(proto_dir) if proto_dir else None,
                    "temp_path": str(
                        feature_dir
                        / f"{ordinal:04d}-{digest}.{os.getpid()}.{attempts[ordinal]}.tmp"
                    ),
                    "marker_dir": str(checkpoint_dir),
                    "faults": faults.spec,
                })
                in_flight[ordinal] = None
                observability["peak_in_flight"] = max(
                    observability["peak_in_flight"], len(in_flight)
                )

            messages = transport.poll()
            observability["peak_completed_buffer"] = max(
                observability["peak_completed_buffer"],
                sum(1 for message in messages if message[0] == "done"),
            )
            for message in messages:
                kind = message[0]
                if kind == "started":
                    _, ordinal, pid = message
                    if ordinal in in_flight:
                        in_flight[ordinal] = pid
                    continue
                if kind == "error":
                    _, ordinal, detail = message
                    raise RuntimeError(
                        f"heavy-builder worker failed on ordinal {ordinal}:\n{detail}"
                    )
                _, result = message
                ordinal = result["ordinal"]
                in_flight.pop(ordinal, None)
                if not _publish_and_commit(
                    conn=conn, result=result, units=units, artifacts=artifacts,
                    feature_dir=feature_dir, committed=committed, faults=faults,
                ):
                    observability["discarded_duplicate_results"] += 1
                    continue
                observability["computed_units"] += 1
                observability["worker_seconds"] += float(result["seconds"])
                committed_this_run += 1
                totals = conn.execute(
                    "SELECT COALESCE(SUM(records),0) FROM feature_units WHERE status='COMMITTED'"
                ).fetchone()
                _write_progress(
                    conn, progress_path, phase="feature_extraction",
                    completed=len(committed), total=len(units), started=phase_started,
                    records=int(totals[0]), last_unit=units[ordinal].name,
                    resume_scope="shard_feature_artifact",
                    contiguous_ordinal=_contiguous_ordinal(set(committed)),
                    observability=dict(observability),
                )
                if (
                    fail_after_feature_units is not None
                    and committed_this_run >= fail_after_feature_units
                ):
                    raise RuntimeError("injected failure after committed feature unit")

            if not messages and in_flight:
                _requeue_dead(
                    transport, in_flight, attempts, deaths, queued, observability
                )
    finally:
        transport.shutdown()
        _sweep_temporary_artifacts(feature_dir)
    return committed, observability


def _requeue_dead(
    transport,
    in_flight: dict[int, int | None],
    attempts: dict[int, int],
    deaths: dict[int, int],
    queued: list[int],
    observability: dict[str, Any],
) -> None:
    """Recompute units whose worker died before returning a result."""

    dead = transport.dead_workers()
    if not dead:
        return
    lost = sorted(
        ordinal for ordinal, pid in in_flight.items() if pid is not None and pid in dead
    )
    for ordinal in lost:
        deaths[ordinal] = deaths.get(ordinal, 0) + 1
        if deaths[ordinal] >= MAX_UNIT_ATTEMPTS:
            raise RuntimeError(
                f"heavy-builder worker died repeatedly on ordinal {ordinal}"
            )
    recover = list(lost)
    if len(dead) > len(lost):
        # A worker can also die between taking a task off the queue and
        # announcing it, silently consuming an admitted task. The coordinator
        # cannot tell which one, so every still-unannounced unit is recovered.
        # Re-running a unit that was in fact still healthy is safe: artifacts are
        # addressed by ordinal and a duplicate result is discarded unpublished.
        recover.extend(
            ordinal for ordinal, pid in sorted(in_flight.items()) if pid is None
        )
    if not recover:
        raise RuntimeError("heavy-builder worker pool died with no unit in flight")
    for ordinal in recover:
        in_flight.pop(ordinal, None)
        if ordinal not in queued:
            queued.insert(0, ordinal)
            observability["recomputed_after_worker_death"] += 1
    if observability["recomputed_after_worker_death"] > observability["recovery_budget"]:
        raise RuntimeError("heavy-builder exceeded its worker-recovery budget")
    for _ in dead:
        transport.replace_worker()


def _publish_and_commit(
    *,
    conn: sqlite3.Connection,
    result: dict[str, Any],
    units: list[Path],
    artifacts: list[dict[str, Any]],
    feature_dir: Path,
    committed: dict[int, Path],
    faults: FaultPlan,
) -> bool:
    """Validate, publish atomically, then commit. Coordinator-only.

    Returns ``False`` when the result was a duplicate and was discarded.
    """

    ordinal = result["ordinal"]
    unit = units[ordinal]
    if result["name"] != unit.name:
        raise RuntimeError(f"heavy-builder result identity mismatch at ordinal {ordinal}")
    temp = Path(result["temp_path"])
    if ordinal in committed:
        # A recovered unit can be recomputed while its original attempt was in
        # fact still running. The first committed artifact stays authoritative.
        temp.unlink(missing_ok=True)
        return False
    if not temp.is_file():
        raise RuntimeError(f"heavy-builder worker produced no artifact: {unit.name}")
    # Never trust the worker's own accounting: re-hash the bytes and re-read the
    # trailer the worker wrote.
    observed_sha = sha256_file(temp)
    if observed_sha != result["sha256"]:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"heavy-builder artifact SHA mismatch: {unit.name}")
    trailer = _read_feature_trailer(temp)
    expected = (result["records"], result["exact_hashes"], result["normalized_hashes"])
    if trailer != expected:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"heavy-builder artifact count mismatch: {unit.name}")

    digest = hashlib.sha256(unit.name.encode()).hexdigest()[:16]
    feature_path = feature_dir / f"{ordinal:04d}-{digest}.bin"
    os.replace(temp, feature_path)
    if faults.fires("fail_after_publication", ordinal):
        raise RuntimeError("injected failure after artifact publication")
    with conn:
        sequence = conn.execute(
            "SELECT COALESCE(MAX(commit_sequence),-1)+1 FROM feature_units"
        ).fetchone()[0]
        conn.execute(
            "INSERT OR REPLACE INTO feature_units VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                ordinal, unit.name, artifacts[ordinal]["sha256"], "COMMITTED",
                str(feature_path), observed_sha, result["records"],
                result["exact_hashes"], result["normalized_hashes"],
                float(result["seconds"]), int(sequence),
            ),
        )
    committed[ordinal] = feature_path
    if faults.fires("fail_after_commit", ordinal):
        raise RuntimeError("injected failure after SQLite commit")
    return True


def build(
    family: str,
    root: Path,
    proto_dir: Path | None,
    output: Path,
    manifest_path: Path,
    *,
    negative_queries: int = 250_000,
    checkpoint_dir: Path,
    profile_output: Path | None = None,
    fail_after_feature_units: int | None = None,
    workers: int = DEFAULT_WORKERS,
    max_in_flight: int | None = None,
    faults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    total_started = time.perf_counter()
    phase_seconds: dict[str, float] = {}
    units = source_units(family, root)
    if not units or any(not path.is_file() for path in units):
        raise FileNotFoundError("heavy protected-eval source units are incomplete")
    workers = max(1, int(workers))
    if max_in_flight is None:
        max_in_flight = workers * DEFAULT_MAX_IN_FLIGHT_PER_WORKER
    max_in_flight = max(1, int(max_in_flight))

    phase_started = time.perf_counter()
    artifacts = [
        {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in units
    ]
    normalization_sha = sha256_file(ROOT / "data_pipeline/normalization.py")
    # RunIdentity covers semantic inputs only. Worker count, max_in_flight,
    # queue capacity, progress interval and process start method are excluded,
    # so re-running with a different schedule reuses committed artifacts.
    run_identity = hashlib.sha256(json.dumps({
        "schema": FEATURE_SCHEMA,
        "family": family,
        "revision": REVISIONS[family],
        "generator_sha256": sha256_file(Path(__file__)),
        "normalization_sha256": normalization_sha,
        "artifacts": artifacts,
    }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    phase_seconds["inventory"] = time.perf_counter() - phase_started

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    feature_dir = checkpoint_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    progress_path = checkpoint_dir / "progress.json"
    conn = _checkpoint_connection(checkpoint_dir / "checkpoint.sqlite", run_identity)
    phase_started = time.perf_counter()
    try:
        committed, observability = _feature_extraction(
            conn=conn, units=units, artifacts=artifacts, family=family,
            proto_dir=proto_dir, feature_dir=feature_dir, checkpoint_dir=checkpoint_dir,
            progress_path=progress_path, phase_started=phase_started, workers=workers,
            max_in_flight=max_in_flight,
            faults=FaultPlan(checkpoint_dir, faults),
            fail_after_feature_units=fail_after_feature_units,
        )
        phase_seconds["feature_extraction"] = time.perf_counter() - phase_started
        missing = sorted(set(range(len(units))) - set(committed))
        if missing:
            raise RuntimeError(f"heavy-builder units never committed: {missing}")
        # Reduction reads only committed, validated artifacts, always in
        # ascending source ordinal. Worker completion order has no effect here.
        feature_paths = [committed[ordinal] for ordinal in range(len(units))]

        totals = conn.execute(
            "SELECT COALESCE(SUM(records),0),COALESCE(SUM(exact_hashes),0),"
            "COALESCE(SUM(normalized_hashes),0) FROM feature_units WHERE status='COMMITTED'"
        ).fetchone()
        counts = {
            "records": int(totals[0]), "exact_hashes": int(totals[1]),
            "normalized_hashes": int(totals[2]),
        }
        exact_bloom = BloomBuilder(counts["exact_hashes"], FALSE_POSITIVE_PROBABILITY)
        normalized_bloom = BloomBuilder(counts["normalized_hashes"], FALSE_POSITIVE_PROBABILITY)

        phase_started = time.perf_counter()
        identities: list[str] = []
        for index, feature_path in enumerate(feature_paths):
            exact_values: list[bytes] = []
            normalized_values: list[bytes] = []
            for identity, exact, normalized in feature_hash_blocks(feature_path):
                identities.append(identity)
                exact_values.extend(exact)
                normalized_values.extend(normalized)
            exact_bloom.add_many(exact_values)
            normalized_bloom.add_many(normalized_values)
            _write_progress(
                conn, progress_path, phase="bloom_population", completed=index + 1,
                total=len(feature_paths), started=phase_started, records=len(identities),
                last_unit=units[index].name, resume_scope="restart_reducer_phase",
            )
        phase_seconds["bloom_population"] = time.perf_counter() - phase_started

        phase_started = time.perf_counter()
        checks = misses = verified_records = 0
        for index, feature_path in enumerate(feature_paths):
            exact_values = []
            normalized_values = []
            for _identity, exact, normalized in feature_hash_blocks(feature_path):
                verified_records += 1
                exact_values.extend(exact)
                normalized_values.extend(normalized)
            checks += len(exact_values) + len(normalized_values)
            misses += exact_bloom.missing_count(exact_values)
            misses += normalized_bloom.missing_count(normalized_values)
            _write_progress(
                conn, progress_path, phase="known_positive_verification", completed=index + 1,
                total=len(feature_paths), started=phase_started, records=verified_records,
                last_unit=units[index].name, resume_scope="restart_reducer_phase",
            )
        phase_seconds["known_positive_verification"] = time.perf_counter() - phase_started

        phase_started = time.perf_counter()
        negatives = [
            hashlib.sha256(f"m17-code-heavy-{family}-{index}".encode()).hexdigest().encode("ascii")
            for index in range(negative_queries)
        ]
        false_positives = (
            (negative_queries - exact_bloom.missing_count(negatives))
            + (negative_queries - normalized_bloom.missing_count(negatives))
        )
        phase_seconds["negative_verification"] = time.perf_counter() - phase_started

        phase_started = time.perf_counter()
        sidecar = {
            "schema_version": "1.0", "format": "protected-eval-bloom-v1",
            "payload_text_committed": False,
            "false_positive_probability_per_filter": FALSE_POSITIVE_PROBABILITY,
            "families": {family: {"action": "block", "exact": exact_bloom.to_dict(), "normalized": normalized_bloom.to_dict()}},
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        try:
            sidecar_path = str(output.relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            sidecar_path = str(output)
        manifest = {
            "schema_version": "1.0", "freeze_name": f"M17_{family.upper()}_PROTECTED_FINGERPRINT_SUPPLEMENT",
            "family": family, "revision": REVISIONS[family], "payload_text_committed": False,
            "generation_policy": "frozen_code_definition_field_aware_hash_only",
            "field_policy": {"code": sorted(CODE_KEYS), "math_text": sorted(MATH_TEXT_KEYS), "other": "text"},
            "generator": "scripts/build_m17_code_heavy_protected_fingerprint_supplement.py",
            "generator_sha256": sha256_file(Path(__file__)),
            "sidecar_path": sidecar_path,
            "sidecar_sha256": sha256_file(output),
            "counts": counts, "identity_count": len(set(identities)),
            "identity_sha256": hashlib.sha256(json.dumps(sorted(set(identities)), separators=(",", ":")).encode()).hexdigest(),
            "artifacts": artifacts, "artifact_bytes": sum(row["bytes"] for row in artifacts),
            "verification": {
                "known_positive_queries": checks, "known_positive_false_negatives": misses,
                "independent_negative_queries": negative_queries * 2,
                "observed_false_positives": false_positives,
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        phase_seconds["serialization"] = time.perf_counter() - phase_started
        phase_seconds["total"] = time.perf_counter() - total_started
        if profile_output:
            profile_output.parent.mkdir(parents=True, exist_ok=True)
            profile_output.write_text(json.dumps({
                "family": family, "fresh_feature_units": len(units),
                "phase_seconds": phase_seconds,
                "counts": counts, "known_positive_queries": checks,
                "feature_checkpoint_bytes": sum(path.stat().st_size for path in feature_paths),
                "sidecar_bytes": output.stat().st_size,
                "observability": observability,
            }, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        _write_progress(
            conn, progress_path, phase="complete", completed=len(feature_paths),
            total=len(feature_paths), started=total_started, records=counts["records"],
            last_unit=units[-1].name, resume_scope="complete",
            observability=observability,
        )
        return manifest
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=sorted(REVISIONS), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--proto-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--negative-queries", type=int, default=250000)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--profile-output", type=Path)
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help="feature-extraction worker processes; operational only, excluded from RunIdentity",
    )
    parser.add_argument(
        "--max-in-flight", type=int,
        help=f"admission bound; defaults to workers * {DEFAULT_MAX_IN_FLIGHT_PER_WORKER}",
    )
    args = parser.parse_args()
    if not args.output.is_absolute(): args.output = ROOT / args.output
    if not args.manifest.is_absolute(): args.manifest = ROOT / args.manifest
    checkpoint_dir = args.checkpoint_dir or args.manifest.parent / f".{args.family.lower()}-checkpoint"
    if not checkpoint_dir.is_absolute(): checkpoint_dir = ROOT / checkpoint_dir
    if args.profile_output and not args.profile_output.is_absolute():
        args.profile_output = ROOT / args.profile_output
    manifest = build(
        args.family, args.input, args.proto_dir, args.output, args.manifest,
        negative_queries=args.negative_queries, checkpoint_dir=checkpoint_dir,
        profile_output=args.profile_output, workers=args.workers,
        max_in_flight=args.max_in_flight,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__": raise SystemExit(main())
