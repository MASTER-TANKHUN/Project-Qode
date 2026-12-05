"""Run manifest: the hash that says two runs are the same run.

Master plan §16 Stage A requires reproducibility; §40's reporting standard
requires that every hyperparameter be stated. A manifest satisfies both only if
it distinguishes the things that change a result from the things that do not:

    IDENTITY   model config, tokenizer binding, data fingerprint, optimizer
               config, precision, seeds. Changing any of these makes a
               different run, and the config hash covers exactly this set.

    CONTEXT    host, GPU, driver, torch version, git commit, start time.
               Recorded in full, hashed separately. A run that resumes on the
               same machine after a driver update is still the same run, but
               the difference must be visible when its numbers look odd.

Keeping them apart is what lets `--resume` refuse a config change while still
tolerating an environment change, instead of having to choose one behaviour for
both.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

MANIFEST_VERSION = "PQodeRunManifestV1"


def stable_hash(payload: Any) -> str:
    """SHA-256 over canonical JSON.

    sort_keys plus separators without whitespace: the hash must not change
    because a dict was built in a different order or a formatter touched the
    file.
    """
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def git_commit(repo_root: Path | None = None) -> str:
    root = repo_root or Path(__file__).resolve().parents[1]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode != 0:
            return "UNKNOWN"
        commit = out.stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
        # A dirty tree is recorded, not tolerated silently: a result produced
        # from uncommitted code cannot be reproduced from the commit alone.
        return commit + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "UNKNOWN"


def environment_context() -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "git_commit": git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        ctx.update(
            {
                "gpu_name": props.name,
                "gpu_capability": f"{props.major}.{props.minor}",
                "gpu_total_memory_bytes": int(props.total_memory),
                "cuda_version": torch.version.cuda,
                "device_count": torch.cuda.device_count(),
            }
        )
    return ctx


@dataclass
class RunManifest:
    run_id: str
    identity: dict[str, Any]
    context: dict[str, Any]

    @property
    def config_hash(self) -> str:
        return stable_hash(self.identity)

    @property
    def context_hash(self) -> str:
        return stable_hash(self.context)

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": MANIFEST_VERSION,
            "run_id": self.run_id,
            "config_hash": self.config_hash,
            "context_hash": self.context_hash,
            "identity": self.identity,
            "context": self.context,
        }

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        return path

    def diff_identity(self, other: "RunManifest | dict[str, Any]") -> list[str]:
        """Which identity fields differ. Used to explain a refused resume.

        A hash mismatch alone tells a user their run is incompatible but not
        why, which in practice leads to deleting the checkpoint.
        """
        other_identity = other.identity if isinstance(other, RunManifest) else other.get("identity", {})
        keys = set(self.identity) | set(other_identity)
        return [
            f"{k}: {other_identity.get(k, '<absent>')!r} -> {self.identity.get(k, '<absent>')!r}"
            for k in sorted(keys)
            if self.identity.get(k) != other_identity.get(k)
        ]


def build_manifest(
    *,
    run_id: str,
    model_config: Any,
    optim_config: Any,
    loader_config: Any,
    data_manifest: dict[str, Any],
    precision: dict[str, Any],
    training: dict[str, Any],
    notes: dict[str, Any] | None = None,
) -> RunManifest:
    identity = {
        "model": model_config.to_dict() if hasattr(model_config, "to_dict") else dict(model_config),
        "optimizer": {
            "name": "adamw",
            "peak_lr": optim_config.peak_lr,
            "betas": list(optim_config.betas),
            "eps": optim_config.eps,
            "weight_decay": optim_config.weight_decay,
            "grad_clip": optim_config.grad_clip,
            "warmup_steps": optim_config.warmup_steps,
            "total_steps": optim_config.total_steps,
            "final_lr_fraction": optim_config.final_lr_fraction,
            "lr_provenance": optim_config.lr_provenance,
            # Recorded only when not cosine, so runs from before WSD existed
            # keep their identity hash.
            **({"schedule": optim_config.schedule, "decay_fraction": optim_config.decay_fraction}
               if getattr(optim_config, "schedule", "cosine") != "cosine" else {}),
        },
        "loader": {
            "micro_batch_size": loader_config.micro_batch_size,
            "seed": loader_config.seed,
            "shuffle": loader_config.shuffle,
            "drop_last": loader_config.drop_last,
        },
        "data": data_manifest,
        "precision": precision,
        "training": training,
    }
    manifest = RunManifest(run_id=run_id, identity=identity, context=environment_context())
    if notes:
        # Notes sit outside identity: a comment must never change a run's hash,
        # or nobody will write comments.
        manifest.context["notes"] = notes
    return manifest
