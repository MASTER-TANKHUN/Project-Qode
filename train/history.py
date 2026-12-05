"""Training history, throughput statistics and ETA — preserved across resumes.

A multi-day run that resumes with an empty history reports an ETA computed from
the first few steps after restart, which is both wrong and confidently wrong.
So history is checkpointed state, not process state.

Three throughput figures are kept apart because they answer different questions
and conflating them is how checkpoint overhead disappears from a budget:

    compute      tokens / (time inside optimizer steps)
                 what the model+hardware can do. The number to compare
                 configurations with, and the one profiling/ reports.

    end_to_end   tokens / (wall-clock, including checkpoint and eval overhead)
                 what the run actually achieves. The honest basis for ETA.

    rolling      end_to_end over the last N steps
                 what the run is achieving *now*. ETA uses this, because a run
                 that slowed down four hours ago should not still be quoting the
                 average that includes the fast part.

`recent` is a fourth view: the window since this process started. It exists so a
resume can be seen — if post-resume throughput diverges from the preserved
rolling figure, something about the restart changed, and an ETA blended across
the two would hide it.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

#: Steps retained for the rolling window. At the default 1000-step checkpoint
#: interval this is a fraction of an interval, so the window reflects current
#: conditions rather than the last checkpoint's.
DEFAULT_WINDOW = 100
#: Cap on retained per-step history. 50k steps of (step, loss) is a few MB in
#: the checkpoint; unbounded growth would eventually dominate a 40M checkpoint.
DEFAULT_HISTORY_MAX = 50_000


@dataclass
class ThroughputView:
    tokens_per_second: float | None
    seconds: float
    tokens: int
    steps: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens_per_second": self.tokens_per_second,
            "seconds": self.seconds,
            "tokens": self.tokens,
            "steps": self.steps,
        }


@dataclass
class TrainingHistory:
    """Observability state that survives a restart."""

    window: int = DEFAULT_WINDOW
    history_max: int = DEFAULT_HISTORY_MAX
    target_tokens: int | None = None

    # -- cumulative, all sessions -----------------------------------------
    total_tokens: int = 0
    total_compute_seconds: float = 0.0
    total_wall_seconds: float = 0.0
    #: Sum of per-step wall times. Distinct from total_wall_seconds, which is
    #: session clock time: this one accrues only while steps are running, so it
    #: is meaningful when a checkpoint is inspected outside a live run.
    total_step_wall_seconds: float = 0.0
    total_steps: int = 0
    checkpoint_seconds: float = 0.0
    checkpoint_count: int = 0
    checkpoint_bytes: int = 0
    eval_seconds: float = 0.0
    resume_count: int = 0

    best_tokens_per_second: float | None = None
    worst_tokens_per_second: float | None = None

    # -- series ------------------------------------------------------------
    loss_history: deque = field(default_factory=deque)
    lr_history: deque = field(default_factory=deque)
    step_series: deque = field(default_factory=deque)

    # -- rolling window (survives resume) ----------------------------------
    _window_seconds: deque = field(default_factory=deque)
    _window_tokens: deque = field(default_factory=deque)

    # -- this session only (does not survive resume) -----------------------
    _session_seconds: deque = field(default_factory=deque, repr=False)
    _session_tokens: deque = field(default_factory=deque, repr=False)
    session_start_utc: str | None = None
    _session_wall_start: float | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.loss_history = deque(self.loss_history, maxlen=self.history_max)
        self.lr_history = deque(self.lr_history, maxlen=self.history_max)
        self.step_series = deque(self.step_series, maxlen=self.history_max)
        self._window_seconds = deque(self._window_seconds, maxlen=self.window)
        self._window_tokens = deque(self._window_tokens, maxlen=self.window)
        self._session_seconds = deque(maxlen=self.window)
        self._session_tokens = deque(maxlen=self.window)

    # -- session lifecycle -------------------------------------------------

    def start_session(self) -> None:
        """Called once per process. Wall-clock accrues per session and is added
        to the preserved total, so elapsed time spans restarts but does not
        count the hours a run spent stopped."""
        self._session_wall_start = time.perf_counter()
        self.session_start_utc = datetime.now(timezone.utc).isoformat()
        self._session_seconds.clear()
        self._session_tokens.clear()

    def session_seconds(self) -> float:
        if self._session_wall_start is None:
            return 0.0
        return time.perf_counter() - self._session_wall_start

    def elapsed_seconds(self) -> float:
        return self.total_wall_seconds + self.session_seconds()

    # -- recording ---------------------------------------------------------

    def record_step(
        self,
        *,
        step: int,
        loss: float,
        lr: float,
        tokens: int,
        compute_seconds: float,
        wall_seconds: float,
        mfu: float | None = None,
        vram_allocated_bytes: int = 0,
        vram_reserved_bytes: int = 0,
    ) -> None:
        """`compute_seconds` times the optimizer step alone; `wall_seconds` is
        the same step including whatever overhead followed it. Both are needed:
        the first is the hardware measurement, the second is what the clock did.
        """
        self.total_tokens += tokens
        self.total_compute_seconds += compute_seconds
        self.total_step_wall_seconds += wall_seconds
        self.total_steps += 1

        self.loss_history.append((step, loss))
        self.lr_history.append((step, lr))
        self.step_series.append(
            {
                "step": step,
                "compute_seconds": compute_seconds,
                "wall_seconds": wall_seconds,
                "tokens": tokens,
                "mfu": mfu,
                "vram_allocated_bytes": vram_allocated_bytes,
                "vram_reserved_bytes": vram_reserved_bytes,
            }
        )

        self._window_seconds.append(wall_seconds)
        self._window_tokens.append(tokens)
        self._session_seconds.append(wall_seconds)
        self._session_tokens.append(tokens)

        if compute_seconds > 0:
            tps = tokens / compute_seconds
            if self.best_tokens_per_second is None or tps > self.best_tokens_per_second:
                self.best_tokens_per_second = tps
            if self.worst_tokens_per_second is None or tps < self.worst_tokens_per_second:
                self.worst_tokens_per_second = tps

    def record_checkpoint(self, seconds: float, size_bytes: int) -> None:
        self.checkpoint_seconds += seconds
        self.checkpoint_count += 1
        self.checkpoint_bytes += size_bytes

    def record_eval(self, seconds: float) -> None:
        self.eval_seconds += seconds

    # -- views -------------------------------------------------------------

    def compute_throughput(self) -> ThroughputView:
        secs = self.total_compute_seconds
        return ThroughputView(
            tokens_per_second=(self.total_tokens / secs) if secs > 0 else None,
            seconds=secs,
            tokens=self.total_tokens,
            steps=self.total_steps,
        )

    def end_to_end_throughput(self) -> ThroughputView:
        # Falls back to accumulated per-step wall time when no session clock is
        # running. Without the fallback this returns None outside a live run,
        # which would make the ETA of a checkpoint inspected offline unavailable
        # for no good reason.
        secs = self.elapsed_seconds() or self.total_step_wall_seconds
        return ThroughputView(
            tokens_per_second=(self.total_tokens / secs) if secs > 0 else None,
            seconds=secs,
            tokens=self.total_tokens,
            steps=self.total_steps,
        )

    def rolling_throughput(self) -> ThroughputView:
        secs = sum(self._window_seconds)
        tokens = sum(self._window_tokens)
        return ThroughputView(
            tokens_per_second=(tokens / secs) if secs > 0 else None,
            seconds=secs,
            tokens=tokens,
            steps=len(self._window_seconds),
        )

    def recent_throughput(self) -> ThroughputView:
        """Post-resume window only. Empty immediately after a restart, which is
        the point: it must not silently inherit the preserved window."""
        secs = sum(self._session_seconds)
        tokens = sum(self._session_tokens)
        return ThroughputView(
            tokens_per_second=(tokens / secs) if secs > 0 else None,
            seconds=secs,
            tokens=tokens,
            steps=len(self._session_seconds),
        )

    def latest_loss(self) -> float | None:
        return self.loss_history[-1][1] if self.loss_history else None

    def latest_lr(self) -> float | None:
        return self.lr_history[-1][1] if self.lr_history else None

    def checkpoint_overhead_fraction(self) -> float | None:
        elapsed = self.elapsed_seconds()
        return (self.checkpoint_seconds / elapsed) if elapsed > 0 else None

    def mean_checkpoint_seconds(self) -> float | None:
        return (self.checkpoint_seconds / self.checkpoint_count) if self.checkpoint_count else None

    def checkpoint_disk_throughput_mb_s(self) -> float | None:
        if not self.checkpoint_seconds or not self.checkpoint_bytes:
            return None
        return (self.checkpoint_bytes / 1024**2) / self.checkpoint_seconds

    # -- ETA ---------------------------------------------------------------

    def eta(self, target_tokens: int | None = None) -> dict[str, Any]:
        """Remaining time from the rolling end-to-end rate.

        Rolling rather than lifetime-average: a run that slowed down -- thermal
        throttling, a noisy neighbour, a larger context in the curriculum --
        should say so within a window, not amortise it against hours of faster
        history. Falls back through recent -> end-to-end when the window is
        empty, which happens on the first steps after a restart.
        """
        target = target_tokens if target_tokens is not None else self.target_tokens
        rolling = self.rolling_throughput()
        basis = "rolling"
        rate = rolling.tokens_per_second

        if rate is None:
            recent = self.recent_throughput()
            rate, basis = recent.tokens_per_second, "recent"
        if rate is None:
            e2e = self.end_to_end_throughput()
            rate, basis = e2e.tokens_per_second, "end_to_end"

        out: dict[str, Any] = {
            "basis": basis,
            "rate_tokens_per_second": rate,
            "total_tokens": self.total_tokens,
            "target_tokens": target,
            "elapsed_seconds": self.elapsed_seconds(),
            "elapsed_hours": self.elapsed_seconds() / 3600,
        }
        if not target or rate is None or rate <= 0:
            out.update(
                {
                    "remaining_tokens": max(0, target - self.total_tokens) if target else None,
                    "eta_seconds": None,
                    "eta_hours": None,
                    "estimated_finish_utc": None,
                }
            )
            return out

        remaining = max(0, target - self.total_tokens)
        eta_seconds = remaining / rate
        out.update(
            {
                "remaining_tokens": remaining,
                "progress_fraction": min(1.0, self.total_tokens / target),
                "eta_seconds": eta_seconds,
                "eta_hours": eta_seconds / 3600,
                "estimated_finish_utc": (
                    datetime.now(timezone.utc) + timedelta(seconds=eta_seconds)
                ).isoformat(),
            }
        )
        return out

    def summary(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "total_tokens": self.total_tokens,
            "latest_loss": self.latest_loss(),
            "latest_lr": self.latest_lr(),
            "compute_throughput": self.compute_throughput().to_dict(),
            "end_to_end_throughput": self.end_to_end_throughput().to_dict(),
            "rolling_throughput": self.rolling_throughput().to_dict(),
            "recent_throughput": self.recent_throughput().to_dict(),
            "best_tokens_per_second": self.best_tokens_per_second,
            "worst_tokens_per_second": self.worst_tokens_per_second,
            "elapsed_seconds": self.elapsed_seconds(),
            "elapsed_hours": self.elapsed_seconds() / 3600,
            "resume_count": self.resume_count,
            "checkpoint": {
                "count": self.checkpoint_count,
                "total_seconds": self.checkpoint_seconds,
                "mean_seconds": self.mean_checkpoint_seconds(),
                "total_bytes": self.checkpoint_bytes,
                "disk_throughput_mb_s": self.checkpoint_disk_throughput_mb_s(),
                "overhead_fraction": self.checkpoint_overhead_fraction(),
            },
            "eval_seconds": self.eval_seconds,
            "eta": self.eta(),
        }

    # -- persistence -------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        """Wall-clock is folded into the persisted total, but not into `self`.

        `total_wall_seconds` on the live object means "wall time from previous
        sessions"; `elapsed_seconds()` adds the current one. The checkpoint wants
        the sum, so the sum is written -- but writing it back onto the object
        would rebase the session clock at every save, which silently turns
        `session_seconds()` into "time since the last checkpoint". That is not a
        cosmetic difference: `max_wall_seconds` is enforced against it, so a
        session limit would never fire on a run that checkpoints regularly.
        """
        return {
            "window": self.window,
            "history_max": self.history_max,
            "target_tokens": self.target_tokens,
            "total_tokens": self.total_tokens,
            "total_compute_seconds": self.total_compute_seconds,
            "total_wall_seconds": self.elapsed_seconds(),
            "total_step_wall_seconds": self.total_step_wall_seconds,
            "total_steps": self.total_steps,
            "checkpoint_seconds": self.checkpoint_seconds,
            "checkpoint_count": self.checkpoint_count,
            "checkpoint_bytes": self.checkpoint_bytes,
            "eval_seconds": self.eval_seconds,
            "resume_count": self.resume_count,
            "best_tokens_per_second": self.best_tokens_per_second,
            "worst_tokens_per_second": self.worst_tokens_per_second,
            "loss_history": list(self.loss_history),
            "lr_history": list(self.lr_history),
            "step_series": list(self.step_series),
            "window_seconds": list(self._window_seconds),
            "window_tokens": list(self._window_tokens),
            "session_start_utc": self.session_start_utc,
        }

    @staticmethod
    def from_state_dict(state: dict[str, Any]) -> "TrainingHistory":
        h = TrainingHistory(
            window=state.get("window", DEFAULT_WINDOW),
            history_max=state.get("history_max", DEFAULT_HISTORY_MAX),
            target_tokens=state.get("target_tokens"),
        )
        h.total_tokens = state.get("total_tokens", 0)
        h.total_compute_seconds = state.get("total_compute_seconds", 0.0)
        h.total_wall_seconds = state.get("total_wall_seconds", 0.0)
        h.total_step_wall_seconds = state.get("total_step_wall_seconds", 0.0)
        h.total_steps = state.get("total_steps", 0)
        h.checkpoint_seconds = state.get("checkpoint_seconds", 0.0)
        h.checkpoint_count = state.get("checkpoint_count", 0)
        h.checkpoint_bytes = state.get("checkpoint_bytes", 0)
        h.eval_seconds = state.get("eval_seconds", 0.0)
        h.resume_count = state.get("resume_count", 0)
        h.best_tokens_per_second = state.get("best_tokens_per_second")
        h.worst_tokens_per_second = state.get("worst_tokens_per_second")
        h.loss_history = deque(
            [tuple(x) for x in state.get("loss_history", [])], maxlen=h.history_max
        )
        h.lr_history = deque(
            [tuple(x) for x in state.get("lr_history", [])], maxlen=h.history_max
        )
        h.step_series = deque(state.get("step_series", []), maxlen=h.history_max)
        h._window_seconds = deque(state.get("window_seconds", []), maxlen=h.window)
        h._window_tokens = deque(state.get("window_tokens", []), maxlen=h.window)
        return h


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds/60:.1f}m"
    return f"{seconds/3600:.1f}h"
