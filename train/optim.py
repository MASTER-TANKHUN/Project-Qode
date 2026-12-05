"""Optimizer and LR schedule. Master plan §9A.1.

    optimizer        AdamW, beta = (0.9, 0.95), eps 1e-8
    weight decay     0.1 on 2D weights only; 0 on norms, biases, embeddings
    grad clip        1.0 global norm
    schedule         linear warmup -> cosine decay to 10% of peak
    warmup           ~1% of total tokens, minimum 200 steps
    peak LR          set by the §8.1.1 sweep, not assumed

The last line is enforced rather than documented. §9A.1 also says not to carry a
40M learning rate to 120M unscaled, and configs/m2_train/model_ladder_v1.yaml
therefore ships `peak_lr: null`. `build_optimizer` refuses a run that has not
supplied one, because the failure mode it prevents -- a plausible default nobody
remembers choosing, quietly becoming the number every later result is compared
against -- is invisible once it happens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch


class LearningRateNotSet(RuntimeError):
    pass


@dataclass(frozen=True)
class OptimConfig:
    peak_lr: float
    total_steps: int
    warmup_steps: int
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    final_lr_fraction: float = 0.10
    #: Free text recording where peak_lr came from. Written into the run
    #: manifest. "assumed" is a legal value; it is just no longer deniable.
    lr_provenance: str = "UNRECORDED"
    #: "cosine", or "wsd": warmup, constant at peak, then a linear decay over
    #: the last ``decay_fraction`` of steps (Hägele et al. 2024). A stable-phase
    #: checkpoint can be trained further when more compute arrives; a cosine
    #: run is already committed to its length.
    schedule: str = "cosine"
    decay_fraction: float = 0.2

    def __post_init__(self) -> None:
        if self.peak_lr is None or self.peak_lr <= 0:
            raise LearningRateNotSet(
                "peak_lr must be a positive float chosen by the §8.1.1 sweep. "
                "The ladder ships peak_lr: null on purpose."
            )
        if self.warmup_steps > self.total_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) exceeds total_steps "
                f"({self.total_steps})"
            )
        if self.schedule not in ("cosine", "wsd"):
            raise ValueError(f"unknown schedule {self.schedule!r}")
        # 0 = no decay: the run stays at peak to total_steps and a later stage (the anneal) decays
        if not 0.0 <= self.decay_fraction <= 1.0:
            raise ValueError("decay_fraction must be in [0, 1]")


def warmup_steps_for(
    total_tokens: int,
    tokens_per_step: int,
    warmup_fraction: float = 0.01,
    minimum: int = 200,
) -> int:
    """§9A.1: ~1% of total tokens, minimum 200 steps."""
    total_steps = max(1, total_tokens // tokens_per_step)
    return max(minimum, int(round(total_steps * warmup_fraction)))


def lr_at_step(step: int, cfg: OptimConfig) -> float:
    """Linear warmup then cosine decay to final_lr_fraction of peak.

    `step` is 0-based. Step 0 gets a non-zero LR (1/warmup of peak) rather than
    exactly zero: a first step with lr=0 is a wasted step whose only effect is
    to make the step/token accounting off by one against the schedule.
    """
    if step < cfg.warmup_steps:
        return cfg.peak_lr * (step + 1) / cfg.warmup_steps

    floor = cfg.peak_lr * cfg.final_lr_fraction
    if cfg.schedule == "wsd":
        decay_start = max(cfg.warmup_steps, cfg.total_steps - int(round(cfg.total_steps * cfg.decay_fraction)))
        if step < decay_start:
            return cfg.peak_lr
        progress = min(1.0, (step - decay_start) / max(1, cfg.total_steps - decay_start))
        return cfg.peak_lr + (floor - cfg.peak_lr) * progress

    decay_steps = max(1, cfg.total_steps - cfg.warmup_steps)
    progress = min(1.0, (step - cfg.warmup_steps) / decay_steps)
    return floor + (cfg.peak_lr - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


class CosineWithWarmup:
    """Schedule as a plain object rather than a torch LRScheduler.

    torch's schedulers carry mutable internal counters whose interaction with
    checkpoint/resume is a recurring source of off-by-one drift. Here the LR is
    a pure function of the step, the step is already checkpointed by the
    trainer, and there is no second copy of the position to fall out of sync.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, cfg: OptimConfig) -> None:
        self.optimizer = optimizer
        self.cfg = cfg
        self.last_lr = lr_at_step(0, cfg)

    def set_step(self, step: int) -> float:
        lr = lr_at_step(step, self.cfg)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.last_lr = lr
        return lr


def build_optimizer(model: torch.nn.Module, cfg: OptimConfig) -> tuple[torch.optim.Optimizer, CosineWithWarmup]:
    groups = model.optimizer_param_groups(cfg.weight_decay)
    # fused AdamW keeps the optimizer step off the Python path per-parameter,
    # which matters at 32 layers on a single card. Fall back silently only if
    # the build does not have it; that is a capability difference, not a
    # numerical one.
    kwargs: dict[str, Any] = {
        "lr": cfg.peak_lr,
        "betas": cfg.betas,
        "eps": cfg.eps,
    }
    try:
        optimizer = torch.optim.AdamW(groups, fused=True, **kwargs)
    except (RuntimeError, ValueError):
        optimizer = torch.optim.AdamW(groups, **kwargs)

    scheduler = CosineWithWarmup(optimizer, cfg)
    scheduler.set_step(0)
    return optimizer, scheduler


def clip_grad_norm(model: torch.nn.Module, max_norm: float) -> float:
    """§9A.1 grad clip 1.0 global norm. Returns the pre-clip norm.

    The pre-clip norm is the logged quantity: the post-clip norm is min(norm,
    max_norm) and so goes flat at the clip threshold exactly when the training
    instability it would have warned about starts.
    """
    return float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm))
