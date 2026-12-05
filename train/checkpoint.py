"""Production checkpoint/resume for multi-day M2 runs.

Master plan §16 Stage A gates architecture research on "checkpoint/resume
exactness". A run that takes days on a single consumer card will be interrupted
-- by a driver update, a power cut, a Ctrl+C, a full disk -- so the standard is
not "weights are saved" but:

    A run resumed from its step-N checkpoint continues as the same run:
    identical subsequent steps where deterministic execution permits, with the
    same data position, the same optimizer moments, the same RNG streams, and
    an ETA that still means something.

Three failure modes drive the design, and all three are silent:

1. **A half-written checkpoint that looks valid.** Killing a process mid-write
   over the only good checkpoint destroys the run. So a checkpoint is a
   *directory*, built under an `.incomplete_` prefix the scanner ignores,
   fsynced, hashed, read back, and only then renamed into place. The `latest`
   pointer flips atomically afterwards. Nothing ever overwrites a valid
   checkpoint, and retention runs only after a newer one is promoted.

2. **Resuming into the wrong inputs.** A checkpoint carries an identity record
   -- tokenizer artifact hash, dataset manifest hash, architecture hash,
   training-config hash. Mismatches fail closed. Resuming a model onto a
   different tokenizer's ids produces a normal-looking loss curve on nonsense,
   which is why this cannot be a warning.

3. **Silent bit-rot or truncation.** Every component is SHA-256'd with its byte
   length into an integrity manifest, verified on write and again on resume.

Environment drift -- a driver update, a torch patch release, a different host --
is reported as a context difference rather than invalidating the run, because it
does not change what the run *is*. Code changes are surfaced loudly but do not
block, since resuming after a bugfix is a legitimate operation.

Layout::

    checkpoints/
      latest.json                     atomic pointer
      step_000001000/
        model.pt  optimizer.pt  rng.pt  scaler.pt?  grads.pt?
        state.json  identity.json  manifest.json
        integrity.json              sha256 + bytes for every component
      .incomplete_step_000002000/   in-flight; never selected
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .history import TrainingHistory

CHECKPOINT_FORMAT = "PQodeCheckpointV2"
LATEST_POINTER = "latest.json"
INCOMPLETE_PREFIX = ".incomplete_"
STEP_DIR_RE = re.compile(r"^step_(\d+)$")

#: Identity fields whose mismatch invalidates a resume. Named explicitly rather
#: than "everything in identity" so that adding a descriptive field later cannot
#: accidentally start blocking resumes.
BLOCKING_IDENTITY_FIELDS = (
    "tokenizer_id",
    "tokenizer_revision",
    "tokenizer_artifact_sha256",
    "vocab_size",
    "dataset_manifest_sha256",
    "shard_hashes",
    "architecture_sha256",
    "optimizer_identity_sha256",
    "loader_identity_sha256",
    "precision_sha256",
    "global_batch_tokens",
)
#: Reported, never blocking. A driver update does not change what the run is.
CONTEXT_IDENTITY_FIELDS = ("git_commit", "code_dirty")


class CheckpointError(RuntimeError):
    pass


class IntegrityError(CheckpointError):
    pass


class IdentityMismatch(CheckpointError):
    pass


class ResumeMismatch(CheckpointError):
    """Kept as a distinct name: the older API raised this and callers catch it."""


# ---------------------------------------------------------------------------
# durability primitives
# ---------------------------------------------------------------------------


def sha256_file(path: Path, block: int = 8 << 20) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def fsync_file(path: Path) -> bool:
    """Force a file's bytes to the device.

    Returns whether it succeeded. torch.save closes its handle, so the file is
    reopened to get a descriptor to sync. O_RDWR rather than O_RDONLY because
    fsync on a read-only handle is not reliable on Windows.
    """
    try:
        fd = os.open(path, os.O_RDWR)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return True
    except OSError:
        return False


def fsync_dir(path: Path) -> bool:
    """Force a directory entry to the device.

    POSIX only. Windows has no equivalent -- opening a directory as a file
    fails -- so this is a no-op there, which is why promotion also relies on
    os.replace for the pointer rather than on directory durability alone.
    """
    if os.name == "nt":
        return False
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return True
    except OSError:
        return False


def stable_sha256(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# state records
# ---------------------------------------------------------------------------


@dataclass
class TrainState:
    """Scalar run position. Small enough to read without loading weights."""

    step: int = 0
    #: Position within the current gradient-accumulation cycle. 0 at an
    #: optimizer-step boundary, which is where checkpoints normally land.
    micro_step_in_cycle: int = 0
    micro_steps: int = 0
    tokens_seen: int = 0
    supervised_tokens: int = 0
    sequences_seen: int = 0
    wall_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "micro_step_in_cycle": self.micro_step_in_cycle,
            "micro_steps": self.micro_steps,
            "tokens_seen": self.tokens_seen,
            "supervised_tokens": self.supervised_tokens,
            "sequences_seen": self.sequences_seen,
            "wall_seconds": self.wall_seconds,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "TrainState":
        return TrainState(**{k: v for k, v in d.items() if k in TrainState.__annotations__})


def capture_rng_state() -> dict[str, Any]:
    """All four streams. Omitting any one breaks bitwise resume for any
    stochastic op that draws from it -- dropout, sampling, augmentation."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        # Every GPU, not just the current one.
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> list[str]:
    """Returns warnings for anything that could not be restored exactly."""
    warnings: list[str] = []
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    cpu = state["torch_cpu"]
    torch.set_rng_state(cpu.cpu() if torch.is_tensor(cpu) else cpu)

    saved = state.get("torch_cuda")
    if saved is not None:
        if not torch.cuda.is_available():
            warnings.append(
                "checkpoint carries CUDA RNG state but no CUDA device is present; "
                "CUDA-side sampling will not reproduce"
            )
        elif len(saved) != torch.cuda.device_count():
            warnings.append(
                f"checkpoint has CUDA RNG state for {len(saved)} device(s) but this "
                f"host has {torch.cuda.device_count()}; CUDA RNG not restored, so "
                f"bitwise equality no longer holds for CUDA-side randomness"
            )
        else:
            torch.cuda.set_rng_state_all([s.cpu() for s in saved])
    return warnings


def build_identity(
    *,
    model_config: Any,
    shard_set: Any,
    optim_config: Any,
    loader_config: Any,
    precision: dict[str, Any],
    git_commit: str = "UNKNOWN",
    global_batch_tokens: int | None = None,
) -> dict[str, Any]:
    """The immutable input identity of a run.

    Architecture is hashed with the tokenizer binding *excluded*: the binding is
    checked separately and with better error messages, and folding it in would
    make a tokenizer change report as an architecture change.
    """
    arch = dict(model_config.to_dict())
    for k in ("tokenizer_id", "tokenizer_revision", "name"):
        arch.pop(k, None)

    optimizer_identity = {
        "name": "adamw",
        "peak_lr": optim_config.peak_lr,
        "betas": list(optim_config.betas),
        "eps": optim_config.eps,
        "weight_decay": optim_config.weight_decay,
        "grad_clip": optim_config.grad_clip,
        "total_steps": optim_config.total_steps,
        "warmup_steps": optim_config.warmup_steps,
        "final_lr_fraction": optim_config.final_lr_fraction,
    }
    loader_identity = {
        "micro_batch_size": loader_config.micro_batch_size,
        "seed": loader_config.seed,
        "shuffle": loader_config.shuffle,
        "drop_last": loader_config.drop_last,
    }
    return {
        "tokenizer_id": shard_set.tokenizer_id,
        "tokenizer_revision": shard_set.tokenizer_revision,
        "tokenizer_artifact_sha256": shard_set.tokenizer_artifact_sha256,
        "vocab_size": shard_set.vocab_size,
        "dataset_manifest_sha256": shard_set.manifest_hash(),
        "dataset_revision": shard_set.split,
        "shard_hashes": [s.header.content_sha256 for s in shard_set.shards],
        "shard_ids": [s.header.name for s in shard_set.shards],
        "sequence_length": shard_set.sequence_length,
        "architecture_sha256": stable_sha256(arch),
        "architecture": arch,
        "optimizer_identity_sha256": stable_sha256(optimizer_identity),
        "optimizer_identity": optimizer_identity,
        "loader_identity_sha256": stable_sha256(loader_identity),
        "loader_identity": loader_identity,
        "precision_sha256": stable_sha256(precision),
        "precision": precision,
        # Blocking: the effective batch sets how much data each optimizer step
        # consumes, so changing it mid-run changes the training trajectory as
        # surely as changing the learning rate. It lives outside optimizer and
        # loader identity because it is derived from both plus the sequence
        # length, and a run that resumed with a different grad-accum would
        # otherwise pass every existing check.
        "global_batch_tokens": global_batch_tokens,
        "git_commit": git_commit,
        "code_dirty": git_commit.endswith("-dirty"),
    }


@dataclass
class IdentityReport:
    blocking: list[str] = field(default_factory=list)
    context: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.blocking

    def raise_if_blocking(self, where: str) -> None:
        if self.blocking:
            raise IdentityMismatch(
                f"refusing to resume {where}: the checkpoint's inputs are not this "
                f"run's inputs.\n  " + "\n  ".join(self.blocking)
            )


def _describe(field_name: str, saved: Any, current: Any) -> str:
    def short(v: Any) -> str:
        if isinstance(v, list):
            return f"[{len(v)} entries] {stable_sha256(v)[:12]}"
        s = str(v)
        return s if len(s) <= 60 else s[:57] + "..."

    return f"{field_name}: checkpoint {short(saved)} != current {short(current)}"


def compare_identity(saved: dict[str, Any], current: dict[str, Any]) -> IdentityReport:
    report = IdentityReport()
    for name in BLOCKING_IDENTITY_FIELDS:
        if saved.get(name) != current.get(name):
            report.blocking.append(_describe(name, saved.get(name), current.get(name)))
    for name in CONTEXT_IDENTITY_FIELDS:
        if saved.get(name) != current.get(name):
            report.context.append(_describe(name, saved.get(name), current.get(name)))
    return report


# ---------------------------------------------------------------------------
# the checkpoint directory
# ---------------------------------------------------------------------------


@dataclass
class SaveResult:
    path: Path
    step: int
    seconds: float
    write_seconds: float
    verify_seconds: float
    bytes_written: int
    components: dict[str, dict[str, Any]]

    @property
    def disk_throughput_mb_s(self) -> float | None:
        if self.write_seconds <= 0:
            return None
        return (self.bytes_written / 1024**2) / self.write_seconds


class Checkpoint:
    """A promoted checkpoint directory, read lazily."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        integrity_path = self.path / "integrity.json"
        if not integrity_path.exists():
            raise IntegrityError(f"{self.path}: no integrity.json -- not a valid checkpoint")
        self.integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
        if self.integrity.get("format") != CHECKPOINT_FORMAT:
            raise IntegrityError(
                f"{self.path}: format {self.integrity.get('format')!r}, "
                f"this build reads {CHECKPOINT_FORMAT!r}"
            )

    @property
    def step(self) -> int:
        return int(self.integrity["step"])

    def _read_json(self, name: str) -> dict[str, Any]:
        return json.loads((self.path / name).read_text(encoding="utf-8"))

    @property
    def state(self) -> dict[str, Any]:
        return self._read_json("state.json")

    @property
    def identity(self) -> dict[str, Any]:
        return self._read_json("identity.json")

    @property
    def manifest(self) -> dict[str, Any]:
        return self._read_json("manifest.json")

    def verify(self) -> list[str]:
        """Completeness and hashes. Returns problems; empty means intact."""
        problems: list[str] = []
        for name, meta in self.integrity["components"].items():
            path = self.path / name
            if not path.exists():
                problems.append(f"missing component: {name}")
                continue
            digest, size = sha256_file(path)
            if size != meta["bytes"]:
                problems.append(
                    f"{name}: {size} bytes on disk, integrity manifest says {meta['bytes']}"
                )
            if digest != meta["sha256"]:
                problems.append(f"{name}: sha256 mismatch (corrupted or rewritten)")
        return problems

    def load_tensor_component(self, name: str, map_location: Any = "cpu") -> Any:
        return torch.load(self.path / name, map_location=map_location, weights_only=False)


def write_checkpoint(
    directory: str | Path,
    step: int,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    state: TrainState,
    loader_state: dict[str, Any],
    history: TrainingHistory,
    identity: dict[str, Any],
    run_manifest: dict[str, Any],
    scaler: Any | None = None,
    accumulated_grads: dict[str, torch.Tensor] | None = None,
    verify: bool = True,
    extra: dict[str, Any] | None = None,
) -> SaveResult:
    """Write, fsync, hash, verify, then atomically promote.

    The order is the whole point. A crash at any moment before the final rename
    leaves an `.incomplete_` directory the scanner ignores and the previous
    checkpoint untouched; a crash after it leaves a fully verified checkpoint.
    There is no window in which a partial checkpoint is selectable.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / f"step_{step:09d}"
    staging = directory / f"{INCOMPLETE_PREFIX}step_{step:09d}"

    if final.exists():
        raise CheckpointError(
            f"{final} already exists. Checkpoints are never overwritten; a step "
            f"cannot be saved twice."
        )
    if staging.exists():
        # Debris from an earlier crash. Safe to remove: it was never promoted,
        # so nothing has ever read it.
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)

    started = time.perf_counter()
    components: dict[str, dict[str, Any]] = {}

    def _save_tensor(name: str, payload: Any) -> None:
        path = staging / name
        torch.save(payload, path)
        fsync_file(path)

    def _save_json(name: str, payload: Any) -> None:
        path = staging / name
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
        fsync_file(path)

    _save_tensor("model.pt", model.state_dict())
    _save_tensor("optimizer.pt", optimizer.state_dict())
    _save_tensor("rng.pt", capture_rng_state())
    if scaler is not None:
        # bf16 (§9A.3) needs no loss scaling, so this is normally absent. The
        # slot exists so switching to fp16 does not silently drop scaler state.
        _save_tensor("scaler.pt", scaler.state_dict())
    if accumulated_grads:
        # Only when a save lands mid-accumulation. At a cycle boundary the
        # gradients have already been consumed and would be noise.
        _save_tensor("grads.pt", accumulated_grads)

    _save_json(
        "state.json",
        {
            "train_state": state.to_dict(),
            "loader_state": loader_state,
            "history": history.state_dict(),
            "has_scaler": scaler is not None,
            "has_accumulated_grads": bool(accumulated_grads),
            "extra": extra or {},
        },
    )
    _save_json("identity.json", identity)
    _save_json("manifest.json", run_manifest)

    total_bytes = 0
    for path in sorted(staging.iterdir()):
        digest, size = sha256_file(path)
        components[path.name] = {"sha256": digest, "bytes": size}
        total_bytes += size

    integrity = {
        "format": CHECKPOINT_FORMAT,
        "step": step,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "total_bytes": total_bytes,
        "components": components,
    }
    integrity_path = staging / "integrity.json"
    integrity_path.write_text(
        json.dumps(integrity, indent=2, sort_keys=True), encoding="utf-8"
    )
    fsync_file(integrity_path)
    fsync_dir(staging)
    write_seconds = time.perf_counter() - started

    verify_started = time.perf_counter()
    if verify:
        problems = Checkpoint(staging).verify()
        if problems:
            raise IntegrityError(
                f"checkpoint at step {step} failed verification before promotion "
                f"and was NOT promoted; the previous checkpoint is untouched:\n  "
                + "\n  ".join(problems)
            )
        # Hashes prove the bytes; this proves they deserialize. A torch.save
        # that succeeded onto a full disk can still produce an unloadable file.
        for name in ("model.pt", "optimizer.pt", "rng.pt"):
            torch.load(staging / name, map_location="cpu", weights_only=False)
    verify_seconds = time.perf_counter() - verify_started

    os.rename(staging, final)  # atomic; `final` cannot exist (checked above)
    fsync_dir(directory)

    return SaveResult(
        path=final,
        step=step,
        seconds=time.perf_counter() - started,
        write_seconds=write_seconds,
        verify_seconds=verify_seconds,
        bytes_written=total_bytes,
        components=components,
    )


# ---------------------------------------------------------------------------
# the store: pointer, discovery, retention
# ---------------------------------------------------------------------------


class CheckpointStore:
    """Owns the checkpoint directory: the `latest` pointer and retention.

    Retention never runs before a newer checkpoint has been promoted, and never
    deletes the newest. The rule it enforces is that at every instant there is
    at least one fully verified checkpoint on disk.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        interval_steps: int = 1000,
        interval_seconds: float | None = None,
        keep_last: int = 3,
        keep_every_n_steps: int | None = None,
    ) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.interval_steps = interval_steps
        self.interval_seconds = interval_seconds
        self.keep_last = max(1, keep_last)
        self.keep_every_n_steps = keep_every_n_steps
        self._last_save_monotonic: float | None = None

    # -- discovery ---------------------------------------------------------

    def _candidate_dirs(self) -> list[Path]:
        out = []
        for child in self.dir.iterdir():
            if child.is_dir() and STEP_DIR_RE.match(child.name):
                out.append(child)
        return sorted(out, key=lambda p: int(STEP_DIR_RE.match(p.name).group(1)))

    def list_checkpoints(self, *, verify: bool = False) -> list[Checkpoint]:
        """Promoted checkpoints, oldest first.

        Anything under `.incomplete_` is invisible here by construction -- the
        name does not match, so an interrupted save can never be selected.
        """
        found = []
        for path in self._candidate_dirs():
            try:
                ckpt = Checkpoint(path)
            except (IntegrityError, json.JSONDecodeError, OSError):
                continue
            if verify and ckpt.verify():
                continue
            found.append(ckpt)
        return found

    def should_save(self, step: int, now: float | None = None) -> tuple[bool, str]:
        """Step count OR wall-clock ceiling, whichever comes first.

        A step-only cadence makes the crash-loss window a function of step
        duration, which varies by more than an order of magnitude across the
        ladder: 1000 steps is ~9 minutes at 40M and considerably longer at 676M
        with an 8K context. The wall-clock ceiling bounds what a crash can cost
        in the units that actually matter -- time -- independently of rung.

        Returns (should_save, reason) so the checkpoint's own record says which
        rule fired.
        """
        if step <= 0:
            return False, ""
        if self.interval_steps > 0 and step % self.interval_steps == 0:
            return True, "interval_steps"
        if self.interval_seconds:
            clock = now if now is not None else time.monotonic()
            if self._last_save_monotonic is None:
                # First call establishes the epoch; without this every run would
                # checkpoint on its first step.
                self._last_save_monotonic = clock
            elif clock - self._last_save_monotonic >= self.interval_seconds:
                return True, "interval_seconds"
        return False, ""

    def mark_saved(self, now: float | None = None) -> None:
        self._last_save_monotonic = now if now is not None else time.monotonic()

    # -- the pointer -------------------------------------------------------

    @property
    def pointer_path(self) -> Path:
        return self.dir / LATEST_POINTER

    def _write_pointer(self, ckpt: Checkpoint) -> None:
        tmp = self.pointer_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "format": CHECKPOINT_FORMAT,
                    "checkpoint": ckpt.path.name,
                    "step": ckpt.step,
                    "promoted_utc": datetime.now(timezone.utc).isoformat(),
                    "integrity_sha256": stable_sha256(ckpt.integrity["components"]),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        fsync_file(tmp)
        os.replace(tmp, self.pointer_path)  # atomic on NTFS and POSIX
        fsync_file(self.pointer_path)
        fsync_dir(self.dir)

    def latest(self, *, verify: bool = False) -> Checkpoint | None:
        """Resolve the pointer, falling back to a directory scan.

        The fallback matters: if a crash lands between promotion and the pointer
        write, the pointer names an older checkpoint while a newer valid one
        exists. Scanning finds it, and a stale pointer never causes data loss --
        only a few repeated steps.
        """
        pointed: Checkpoint | None = None
        if self.pointer_path.exists():
            try:
                info = json.loads(self.pointer_path.read_text(encoding="utf-8"))
                candidate = self.dir / info["checkpoint"]
                if candidate.is_dir():
                    pointed = Checkpoint(candidate)
            except (json.JSONDecodeError, KeyError, OSError, IntegrityError):
                pointed = None

        scanned = self.list_checkpoints(verify=verify)
        newest = scanned[-1] if scanned else None

        if pointed is None:
            return newest
        if newest is not None and newest.step > pointed.step:
            return newest
        return pointed

    # -- save + promote ----------------------------------------------------

    def save(self, step: int, **kwargs: Any) -> SaveResult:
        result = write_checkpoint(self.dir, step, **kwargs)
        self._write_pointer(Checkpoint(result.path))
        self.mark_saved()
        self.prune()
        return result

    # -- retention ---------------------------------------------------------

    def prune(self) -> list[Path]:
        """Delete old checkpoints, never the newest, never an unverified one.

        Runs only after a successful promotion, so the invariant "a known-good
        checkpoint exists" holds across the whole operation.
        """
        checkpoints = self.list_checkpoints()
        if len(checkpoints) <= self.keep_last:
            return []

        keep = {c.path for c in checkpoints[-self.keep_last :]}
        if self.keep_every_n_steps:
            for c in checkpoints:
                if c.step % self.keep_every_n_steps == 0:
                    keep.add(c.path)

        removed = []
        for c in checkpoints:
            if c.path not in keep:
                shutil.rmtree(c.path, ignore_errors=True)
                removed.append(c.path)
        return removed

    def clean_incomplete(self) -> list[Path]:
        """Remove staging debris left by a crash. Safe by construction: an
        `.incomplete_` directory was never promoted, so nothing ever read it."""
        removed = []
        for child in self.dir.iterdir():
            if child.is_dir() and child.name.startswith(INCOMPLETE_PREFIX):
                shutil.rmtree(child, ignore_errors=True)
                removed.append(child)
        return removed


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------


@dataclass
class ResumeResult:
    checkpoint: Checkpoint
    state: TrainState
    history: TrainingHistory
    identity_report: IdentityReport
    integrity_ok: bool
    warnings: list[str] = field(default_factory=list)


def resolve_resume_target(store: CheckpointStore, spec: str | Path) -> Checkpoint:
    """`--resume latest` or `--resume <path>`."""
    if str(spec).lower() == "latest":
        ckpt = store.latest()
        if ckpt is None:
            raise CheckpointError(f"no checkpoint to resume from in {store.dir}")
        # A VM that dies right after a save on a synced mount (Colab Drive) can leave the
        # promoted directory without its big files. Step back to the newest complete one;
        # load_checkpoint still hashes whatever is chosen.
        for candidate in reversed(store.list_checkpoints()):
            if candidate.step > ckpt.step:
                continue
            missing = [n for n in candidate.integrity["components"] if not (candidate.path / n).exists()]
            if not missing:
                return candidate
            # Move it aside (never delete): the rerun must be free to save this step again.
            aside = candidate.path.with_name(f"broken_{candidate.path.name}")
            candidate.path.rename(aside)
            print(f"resume: {candidate.path.name} is missing {missing}; moved to {aside.name}", flush=True)
        raise CheckpointError(f"no complete checkpoint to resume from in {store.dir}")
    path = Path(spec)
    if not path.is_dir():
        raise CheckpointError(f"{path} is not a checkpoint directory")
    return Checkpoint(path)


def load_checkpoint(
    target: Checkpoint | str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    loader: Any | None = None,
    scaler: Any | None = None,
    current_identity: dict[str, Any] | None = None,
    map_location: Any = "cpu",
    verify_integrity: bool = True,
    restore_rng: bool = True,
    strict_loader: bool = True,
    allow_identity_mismatch: bool = False,
) -> ResumeResult:
    """Verify, then restore. Nothing is loaded into the model before the
    identity check passes -- a refused resume must leave the process able to
    report why rather than half-mutated."""
    ckpt = target if isinstance(target, Checkpoint) else Checkpoint(target)
    warnings: list[str] = []

    integrity_ok = True
    if verify_integrity:
        problems = ckpt.verify()
        if problems:
            raise IntegrityError(
                f"{ckpt.path} failed integrity verification:\n  " + "\n  ".join(problems)
            )
    else:
        integrity_ok = False
        warnings.append("integrity verification skipped by request")

    report = IdentityReport()
    if current_identity is not None:
        report = compare_identity(ckpt.identity, current_identity)
        if not allow_identity_mismatch:
            report.raise_if_blocking(str(ckpt.path))
        elif report.blocking:
            warnings.append(
                f"resuming across {len(report.blocking)} blocking identity "
                f"mismatch(es) because allow_identity_mismatch was set"
            )

    state_blob = ckpt.state
    model.load_state_dict(ckpt.load_tensor_component("model.pt", map_location), strict=True)

    if optimizer is not None:
        optimizer.load_state_dict(ckpt.load_tensor_component("optimizer.pt", map_location))
    else:
        warnings.append("optimizer state not restored (no optimizer supplied)")

    if scaler is not None:
        if state_blob.get("has_scaler"):
            scaler.load_state_dict(ckpt.load_tensor_component("scaler.pt", map_location))
        else:
            warnings.append("a GradScaler was supplied but the checkpoint has none")
    elif state_blob.get("has_scaler"):
        warnings.append("checkpoint carries GradScaler state but no scaler was supplied")

    if loader is not None:
        loader.load_state_dict(state_blob["loader_state"], strict=strict_loader)

    if restore_rng:
        warnings.extend(restore_rng_state(ckpt.load_tensor_component("rng.pt", map_location)))

    history = TrainingHistory.from_state_dict(state_blob["history"])
    history.resume_count += 1

    return ResumeResult(
        checkpoint=ckpt,
        state=TrainState.from_dict(state_blob["train_state"]),
        history=history,
        identity_report=report,
        integrity_ok=integrity_ok,
        warnings=warnings,
    )


def load_accumulated_grads(
    ckpt: Checkpoint, model: torch.nn.Module, map_location: Any = "cpu"
) -> int:
    """Restore partial gradients from a mid-cycle save. Returns tensors restored."""
    if not ckpt.state.get("has_accumulated_grads"):
        return 0
    grads = ckpt.load_tensor_component("grads.pt", map_location)
    restored = 0
    for name, param in model.named_parameters():
        if name in grads:
            param.grad = grads[name].to(param.device, dtype=param.dtype)
            restored += 1
    return restored


def capture_accumulated_grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.grad.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }


# ---------------------------------------------------------------------------
# the resume report
# ---------------------------------------------------------------------------


def format_resume_report(
    result: ResumeResult,
    *,
    run_id: str,
    target_tokens: int | None = None,
) -> str:
    h = result.history
    eta = h.eta(target_tokens)
    cursor = result.checkpoint.state["loader_state"].get("cursor", {})
    rolling = h.rolling_throughput()

    def fmt_tokens(n: int | None) -> str:
        if n is None:
            return "n/a"
        for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
            if n >= div:
                return f"{n/div:.2f}{unit}"
        return str(n)

    lines = [
        f"RUN:                  {run_id}",
        f"RESUMED FROM STEP:    {result.state.step:,}",
        f"CHECKPOINT:           {result.checkpoint.path.name}",
        f"TOKENS SEEN:          {fmt_tokens(h.total_tokens)}"
        + (f" / {fmt_tokens(target_tokens)}" if target_tokens else ""),
    ]
    if eta.get("progress_fraction") is not None:
        lines.append(f"PROGRESS:             {eta['progress_fraction']*100:.2f}%")
    loss, lr = h.latest_loss(), h.latest_lr()
    lines += [
        f"LOSS:                 {loss:.4f}" if loss is not None else "LOSS:                 n/a",
        f"LR:                   {lr:.3e}" if lr is not None else "LR:                   n/a",
        f"ROLLING THROUGHPUT:   "
        + (f"{rolling.tokens_per_second:,.0f} tok/s ({rolling.steps} steps)"
           if rolling.tokens_per_second else "n/a (fresh window)"),
        f"BEST / WORST:         "
        + (f"{h.best_tokens_per_second:,.0f} / {h.worst_tokens_per_second:,.0f} tok/s"
           if h.best_tokens_per_second else "n/a"),
        f"ELAPSED:              {h.elapsed_seconds()/3600:.2f} h",
        f"ETA:                  "
        + (f"{eta['eta_hours']:.2f} h (basis: {eta['basis']})"
           if eta.get("eta_hours") is not None else "n/a"),
        f"ESTIMATED FINISH:     {eta.get('estimated_finish_utc') or 'n/a'}",
        f"DATA POSITION:        shard {cursor.get('shard_id', '?')} / "
        f"row {cursor.get('index_within_shard', '?')} / epoch {cursor.get('epoch', '?')} / "
        f"offset {cursor.get('offset_in_epoch', '?')}",
        f"RESUME COUNT:         {h.resume_count}",
        f"CHECKPOINT INTEGRITY: {'PASS' if result.integrity_ok else 'SKIPPED'}",
        f"IDENTITY:             {'PASS' if result.identity_report.ok else 'MISMATCH'}",
    ]
    for note in result.identity_report.context:
        lines.append(f"  context difference: {note}")
    for note in result.warnings:
        lines.append(f"  warning: {note}")
    return "\n".join(lines)
