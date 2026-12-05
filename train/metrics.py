"""Training telemetry: loss, throughput, VRAM, MFU, and the WDDM safeguard.

Master plan §16 Stage A requires metric logging and a throughput profiler.
configs/hardware.yaml adds a constraint that shapes this module: this is a
single 12 GB consumer card on Windows/WDDM, whose dense bf16 peak is 29.1 TF/s
-- below the most pessimistic column of the §2.1 compute table. The hardware
file states plainly that no row of that table applies here and that budgets must
come from measurement. So throughput is not a nice-to-have readout; it is the
only source of a compute budget this project is allowed to use.

WDDM is called out separately because of how it fails. Under WDDM the driver
will oversubscribe VRAM into system RAM rather than raise an out-of-memory
error. A run that spills does not crash -- it silently runs several times
slower, and a throughput number measured during a spill is not a measurement of
the model. profiling/memory_guard.py already encodes the OK/TIGHT/SPILL
classification, with SPILL kept to positive evidence; this module feeds it.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from profiling.memory_guard import classify_memory


def cuda_memory_snapshot(device: torch.device | int = 0) -> dict[str, int]:
    if not torch.cuda.is_available():
        return {
            "allocated_bytes": 0,
            "reserved_bytes": 0,
            "peak_allocated_bytes": 0,
            "peak_reserved_bytes": 0,
            "device_used_bytes": 0,
            "physical_vram_bytes": 0,
        }
    free_b, total_b = torch.cuda.mem_get_info(device)
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "device_used_bytes": int(total_b - free_b),
        "physical_vram_bytes": int(total_b),
    }


def memory_status(snapshot: dict[str, int]) -> str:
    if snapshot["physical_vram_bytes"] <= 0:
        return "OK"
    return classify_memory(
        snapshot["peak_allocated_bytes"],
        snapshot["peak_reserved_bytes"],
        snapshot["device_used_bytes"],
        snapshot["physical_vram_bytes"],
    )


@dataclass
class ThroughputMeter:
    """Windowed tokens/second.

    Windowed rather than cumulative: a cumulative average is dominated by the
    first steps, which include CUDA context creation, allocator warm-up and
    kernel autotuning, and it keeps reporting those long after they stopped
    being true. The first `skip_steps` are excluded outright for the same reason.
    """

    window: int = 50
    skip_steps: int = 5
    _times: deque = field(default_factory=lambda: deque(maxlen=200))
    _tokens: deque = field(default_factory=lambda: deque(maxlen=200))
    _steps_seen: int = 0
    _last: float | None = None

    def __post_init__(self) -> None:
        self._times = deque(maxlen=self.window)
        self._tokens = deque(maxlen=self.window)

    def start_step(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._last = time.perf_counter()

    def end_step(self, tokens: int) -> float | None:
        """Returns tokens/s over the window, or None while still warming up."""
        if self._last is None:
            return None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - self._last
        self._last = None
        self._steps_seen += 1
        if self._steps_seen <= self.skip_steps:
            return None
        self._times.append(elapsed)
        self._tokens.append(tokens)
        total_time = sum(self._times)
        return (sum(self._tokens) / total_time) if total_time > 0 else None


def model_flops_utilization(
    tokens_per_second: float,
    flops_per_token: float,
    peak_flops: float,
) -> float:
    """MFU against the vendor dense bf16 peak recorded in configs/hardware.yaml.

    Reported as a fraction of a number this card cannot actually reach in
    practice, which is the standard convention and also the reason MFU is a
    comparison tool between configurations rather than an efficiency grade.
    """
    if peak_flops <= 0:
        return 0.0
    return (tokens_per_second * flops_per_token) / peak_flops


@dataclass
class StepMetrics:
    step: int
    loss: float
    lr: float
    grad_norm: float
    tokens_seen: int
    supervised_tokens: int
    tokens_per_second: float | None
    mfu: float | None
    memory_status: str
    peak_reserved_gb: float
    epoch: int
    wall_seconds: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "step": self.step,
            "loss": self.loss,
            "lr": self.lr,
            "grad_norm": self.grad_norm,
            "tokens_seen": self.tokens_seen,
            "supervised_tokens": self.supervised_tokens,
            "tokens_per_second": self.tokens_per_second,
            "mfu": self.mfu,
            "memory_status": self.memory_status,
            "peak_reserved_gb": self.peak_reserved_gb,
            "epoch": self.epoch,
            "wall_seconds": self.wall_seconds,
        }
        d.update(self.extra)
        return d


class MetricLogger:
    """Appends one JSON object per line. No dependency on an external tracker.

    JSONL because it survives a killed process: the file is valid up to the last
    complete line, so a run that crashed still has every metric it emitted.
    """

    def __init__(self, path: str | Path, flush_every: int = 1) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8", newline="\n")
        self.flush_every = flush_every
        self._n = 0

    def log(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, sort_keys=True))
        self._fh.write("\n")
        self._n += 1
        if self.flush_every and self._n % self.flush_every == 0:
            self._fh.flush()

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()

    def __enter__(self) -> "MetricLogger":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def format_step_line(m: StepMetrics) -> str:
    """One terminal line per step. Fixed-width so a scrolling log stays readable."""
    tps = f"{m.tokens_per_second:>10,.0f}" if m.tokens_per_second else "         -"
    mfu = f"{m.mfu * 100:5.1f}%" if m.mfu else "    -"
    return (
        f"step {m.step:>7}  loss {m.loss:7.4f}  lr {m.lr:.3e}  "
        f"gnorm {m.grad_norm:6.3f}  tok/s {tps}  mfu {mfu}  "
        f"vram {m.peak_reserved_gb:5.2f}G {m.memory_status:<5}  ep {m.epoch}"
    )
