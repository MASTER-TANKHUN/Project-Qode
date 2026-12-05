"""The training loop. Master plan §16 Stage A.

Everything the loop needs is decided elsewhere -- shapes in model/config.py,
mixer in model/registry.py, schedule in train/optim.py, data order in
train/data_loader.py, run identity in train/manifest.py, durability in
train/checkpoint.py. This file sequences them and is honest about what it did.

Three properties it is built to hold, all tested:

  1. **Resume exactness.** Stopping at step N and resuming reproduces the
     uninterrupted run's subsequent steps bitwise. Hence: LR derived from the
     step, loader position as a single integer, RNG streams checkpointed.

  2. **Budget honesty.** §9A.2 specifies batch size in tokens, never sequences,
     "because sequence-count batch sizes are not comparable across the 2K/4K/8K
     context curriculum". Grad accumulation is derived from a token target and
     the *achieved* count is logged.

  3. **Checkpointing does not distort throughput.** Compute time is measured
     around the optimizer step alone; checkpoint and eval time are measured
     separately and reported separately. A checkpoint every 1000 steps that
     quietly folded into step time would understate the hardware and overstate
     the overhead, and both numbers are used for budgeting.
"""

from __future__ import annotations

import math
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

from model.config import ModelConfig
from .checkpoint import (
    Checkpoint, CheckpointStore, IdentityReport, ResumeResult, TrainState,
    build_identity, capture_accumulated_grads, format_resume_report,
    load_accumulated_grads, load_checkpoint, resolve_resume_target,
)
from .data_loader import ShardDataLoader
from .history import TrainingHistory
from .manifest import RunManifest
from .metrics import (
    MetricLogger, StepMetrics, cuda_memory_snapshot, format_step_line,
    memory_status, model_flops_utilization,
)
from .optim import CosineWithWarmup, OptimConfig, clip_grad_norm
from .trace import DataConsumptionTrace, trace_record

#: Master plan default. A multi-day run on one card loses at most a few minutes
#: of work to a crash at this interval, and checkpoint overhead stays well under
#: 1% of wall-clock at every rung on the ladder.
DEFAULT_CHECKPOINT_INTERVAL = 1000
#: Wall-clock ceiling on the crash-loss window. 1000 steps is ~9 minutes at 40M
#: but grows with step duration across the ladder, so the time-based rule is
#: what actually bounds what a crash costs at 360M/676M. Whichever fires first.
DEFAULT_CHECKPOINT_SECONDS = 900.0


@dataclass
class TrainerConfig:
    total_steps: int
    global_batch_tokens: int
    ce_chunk_size: int = 1024
    log_every: int = 1
    eval_every: int = 0

    # -- checkpoint policy -------------------------------------------------
    checkpoint_interval_steps: int = DEFAULT_CHECKPOINT_INTERVAL
    #: Wall-clock ceiling on the crash-loss window, independent of rung. None
    #: means step count alone governs. See CheckpointStore.should_save.
    checkpoint_interval_seconds: float | None = DEFAULT_CHECKPOINT_SECONDS
    keep_last_checkpoints: int = 3
    keep_every_n_steps: int | None = None
    checkpoint_on_interrupt: bool = True
    verify_on_write: bool = True

    #: Target for ETA. Defaults to total_steps * effective batch when unset.
    target_tokens: int | None = None

    #: §9A.6 -- a declared per-rung decision. Off by default: at 40M it costs
    #: ~30% throughput to save memory this card has.
    activation_checkpointing: bool = False
    #: Vendor dense bf16 peak from configs/hardware.yaml, for MFU only.
    peak_flops: float = 29.1e12
    #: Abort rather than keep producing meaningless throughput if the allocator
    #: spills into host RAM under WDDM.
    abort_on_spill: bool = False
    max_wall_seconds: float | None = None

    #: Record a logical data-consumption trace (see train/trace.py). On by
    #: default: it costs one small dict and one hash per optimizer step, and it
    #: is the only exact comparison available between a control run and a
    #: resumed one on CUDA, where weights are not bitwise reproducible.
    trace_data_consumption: bool = True
    trace_lookahead: int = 8


def derive_grad_accum(
    global_batch_tokens: int, micro_batch_size: int, sequence_length: int
) -> tuple[int, int]:
    """Accumulation steps to reach the token target, and the count achieved.

    Returns the achieved count because it is usually not the target: the target
    is divided by a micro-batch token count that rarely divides it evenly.
    §9A.2 cares about the effective batch, so that is what gets reported.
    """
    per_micro = micro_batch_size * sequence_length
    if per_micro <= 0:
        raise ValueError("micro batch token count must be positive")
    accum = max(1, round(global_batch_tokens / per_micro))
    return accum, accum * per_micro


class _InterruptHandler:
    """Ctrl-C into a graceful stop.

    First signal requests a stop at the next optimizer-step boundary, which is
    the clean place to checkpoint: gradients have been consumed and the data
    cursor sits between cycles. A second signal asks for an immediate save
    including partial gradients, for someone who cannot wait for the cycle. A
    third restores the default handler, so the process is always killable.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.count = 0
        self._previous: Any = None
        self._installed = False

    @property
    def requested(self) -> bool:
        return self.count > 0

    @property
    def immediate(self) -> bool:
        return self.count >= 2

    def __enter__(self) -> "_InterruptHandler":
        if not self.enabled:
            return self
        try:
            self._previous = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle)
            self._installed = True
        except (ValueError, OSError):
            # Not the main thread, or no signal support. Not fatal: interval
            # checkpointing still protects the run.
            self.enabled = False
        return self

    def _handle(self, signum: int, frame: Any) -> None:
        self.count += 1
        if self.count == 1:
            print(
                "\n[interrupt] finishing the current step, then checkpointing. "
                "Press Ctrl-C again to save mid-cycle immediately.",
                flush=True,
            )
        elif self.count == 2:
            print("\n[interrupt] saving mid-cycle now.", flush=True)
        else:
            print("\n[interrupt] restoring default handler; next Ctrl-C aborts.", flush=True)
            if self._installed and self._previous is not None:
                signal.signal(signal.SIGINT, self._previous)

    def __exit__(self, *exc: Any) -> None:
        if self._installed and self._previous is not None:
            try:
                signal.signal(signal.SIGINT, self._previous)
            except (ValueError, OSError):
                pass


class Trainer:
    def __init__(
        self,
        *,
        model: torch.nn.Module,
        model_config: ModelConfig,
        optimizer: torch.optim.Optimizer,
        scheduler: CosineWithWarmup,
        optim_config: OptimConfig,
        loader: ShardDataLoader,
        cfg: TrainerConfig,
        manifest: RunManifest,
        run_dir: str | Path,
        device: torch.device | str = "cuda",
        store: CheckpointStore | None = None,
        scaler: Any | None = None,
        eval_fn: Callable[[torch.nn.Module, int], dict[str, Any]] | None = None,
        distiller: Any | None = None,
    ) -> None:
        self.model = model
        self.model_config = model_config
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.optim_config = optim_config
        self.loader = loader
        self.cfg = cfg
        self.manifest = manifest
        self.device = torch.device(device)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.scaler = scaler
        self.eval_fn = eval_fn
        self.distiller = distiller

        self.store = store or CheckpointStore(
            self.run_dir / "checkpoints",
            interval_steps=cfg.checkpoint_interval_steps,
            interval_seconds=cfg.checkpoint_interval_seconds,
            keep_last=cfg.keep_last_checkpoints,
            keep_every_n_steps=cfg.keep_every_n_steps,
        )

        self.state = TrainState()
        self.metrics = MetricLogger(self.run_dir / "metrics.jsonl")
        self._last_step_start: float | None = None
        self._resume_result: ResumeResult | None = None
        self._last_micro_loss_components: dict[str, float] = {}

        self.grad_accum, self.effective_batch_tokens = derive_grad_accum(
            cfg.global_batch_tokens, loader.cfg.micro_batch_size, loader.shards.sequence_length
        )
        self.flops_per_token = model_config.flops_per_token(
            loader.shards.sequence_length
        )["total_flops_per_token"]

        self.target_tokens = cfg.target_tokens or (cfg.total_steps * self.effective_batch_tokens)
        self.history = TrainingHistory(target_tokens=self.target_tokens)
        self.trace = (
            DataConsumptionTrace(lookahead=cfg.trace_lookahead)
            if cfg.trace_data_consumption else None
        )

    # -- identity ----------------------------------------------------------

    def identity(self) -> dict[str, Any]:
        return build_identity(
            model_config=self.model_config,
            shard_set=self.loader.shards,
            optim_config=self.optim_config,
            loader_config=self.loader.cfg,
            precision=self.manifest.identity.get("precision", {}),
            git_commit=self.manifest.context.get("git_commit", "UNKNOWN"),
            global_batch_tokens=self.effective_batch_tokens,
        )

    # -- setup -------------------------------------------------------------

    def preflight(self) -> dict[str, Any]:
        """Checks that must pass before a step runs. Each catches a failure that
        is silent -- the run completes and the loss curve looks normal."""
        report: dict[str, Any] = {}

        self.loader.shards.assert_compatible_with(
            self.model_config.tokenizer_id,
            self.model_config.tokenizer_revision,
            self.model_config.vocab_size,
        )
        report["tokenizer_lock"] = "OK"

        if self.effective_batch_tokens != self.cfg.global_batch_tokens:
            report["effective_batch_tokens_differs"] = {
                "requested": self.cfg.global_batch_tokens,
                "achieved": self.effective_batch_tokens,
                "grad_accum": self.grad_accum,
            }
        report["grad_accum"] = self.grad_accum
        report["effective_batch_tokens"] = self.effective_batch_tokens

        seq_len = self.loader.shards.sequence_length
        if seq_len > self.model_config.native_context:
            report["context_above_native"] = {
                "sequence_length": seq_len,
                "native_context": self.model_config.native_context,
                "note": (
                    "§9A.5 -- running past native context exercises the RoPE "
                    "extension decision. Valid for the §7.1 profile point, not "
                    "for a production run."
                ),
            }

        report["parameters"] = self.model.parameter_report()
        report["flops_per_token"] = self.flops_per_token
        report["planned_tokens"] = self.cfg.total_steps * self.effective_batch_tokens
        report["target_tokens"] = self.target_tokens
        report["planned_flops"] = report["planned_tokens"] * self.flops_per_token
        report["config_hash"] = self.manifest.config_hash
        report["identity"] = self.identity()
        report["checkpoint_interval_steps"] = self.store.interval_steps
        report["data_cursor"] = self.loader.cursor()
        if self.distiller is not None:
            report["byte_marginal_distillation"] = self.distiller.preflight()
        return report

    # -- resume ------------------------------------------------------------

    def resume(
        self,
        spec: str | Path = "latest",
        *,
        allow_identity_mismatch: bool = False,
        verify_integrity: bool = True,
    ) -> ResumeResult | None:
        """`--resume latest` or `--resume <path>`. Returns None if nothing found."""
        self.store.clean_incomplete()
        try:
            ckpt = resolve_resume_target(self.store, spec)
        except Exception:
            if str(spec).lower() == "latest":
                return None
            raise

        result = load_checkpoint(
            ckpt,
            model=self.model,
            optimizer=self.optimizer,
            loader=self.loader,
            scaler=self.scaler,
            current_identity=self.identity(),
            map_location=self.device,
            verify_integrity=verify_integrity,
            allow_identity_mismatch=allow_identity_mismatch,
            # The loader runs its own strict check against the dataset it was
            # built on. When an identity mismatch has been deliberately allowed,
            # that check would fire on the same difference the caller just
            # accepted, so it defers to the decision already made rather than
            # re-litigating it one layer down.
            strict_loader=not allow_identity_mismatch,
        )

        self.state = result.state
        self.history = result.history
        self.history.target_tokens = self.target_tokens

        saved_trace = (ckpt.state.get("extra") or {}).get("data_trace")
        if saved_trace and self.trace is not None:
            # Continue the chained hash rather than starting a fresh one, so the
            # resumed run's hash at step N is comparable with the control's.
            self.trace = DataConsumptionTrace.from_state_dict(saved_trace)
        self.scheduler.set_step(self.state.step)

        if self.state.micro_step_in_cycle:
            restored = load_accumulated_grads(ckpt, self.model, self.device)
            result.warnings.append(
                f"resumed mid-cycle at micro-step {self.state.micro_step_in_cycle}"
                f"/{self.grad_accum}; restored {restored} partial gradient tensors"
            )

        self._resume_result = result
        return result

    def resume_report(self) -> str:
        if self._resume_result is None:
            return "no resume performed"
        return format_resume_report(
            self._resume_result, run_id=self.manifest.run_id, target_tokens=self.target_tokens
        )

    # -- the loop ----------------------------------------------------------

    def _micro_step(self, scale: float) -> float:
        input_ids, labels = self.loader.next_batch()
        input_ids = input_ids.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True)

        # §9A.3: bf16 compute, fp32 master weights, fp32 loss. autocast gives
        # the first two; chunked_cross_entropy accumulates in fp32 internally.
        # No GradScaler: bf16 has fp32's exponent range, which is exactly why
        # §9A.3 chose it over fp16.
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            output = self.model(
                input_ids,
                labels=labels,
                ce_chunk_size=self.cfg.ce_chunk_size,
                return_hidden_states=self.distiller is not None,
            )
            loss = output["loss"]

            distillation_stats: dict[str, float] = {}
            if self.distiller is not None:
                kd_loss, distillation_stats = self.distiller.compute_loss(
                    input_ids=input_ids,
                    labels=labels,
                    student_hidden=output["hidden_states"],
                    student_head_weight=self.model.head_weight,
                    optimizer_step=self.state.step,
                    micro_step=self.state.micro_step_in_cycle,
                )
                weighted_kd = self.distiller.loss_weight * kd_loss
                loss = loss + weighted_kd
                output["byte_kd_loss"] = kd_loss
                output["byte_kd_weighted_loss"] = weighted_kd

        # Kept on the device: a float() here would stall the host on every
        # micro-step. train() converts once per optimizer step.
        self._last_micro_loss_components = {
            name: output[name].detach()
            for name in (
                "ntp_loss",
                "mtp_loss",
                "mtp_weighted_loss",
                "byte_kd_loss",
                "byte_kd_weighted_loss",
            )
            if name in output
        }
        self._last_micro_loss_components.update(distillation_stats)

        scaled = self.scaler.scale(loss * scale) if self.scaler is not None else loss * scale
        scaled.backward()

        self.state.micro_steps += 1
        self.state.micro_step_in_cycle += 1
        # input_ids is (B, T-1); the packed sequence was T long.
        self.state.tokens_seen += input_ids.numel() + input_ids.shape[0]
        # The loader counts supervised targets on the CPU before the transfer;
        # counting them here would be another device sync.
        supervised = getattr(self.loader, "last_supervised_tokens", None)
        self.state.supervised_tokens += (
            supervised if supervised is not None else int((labels != -100).sum().item())
        )
        self.state.sequences_seen += input_ids.shape[0]
        return loss.detach()

    def train(self) -> TrainState:
        self.model.train()
        self.history.start_session()
        scale = 1.0 / self.grad_accum
        interrupted = False

        with _InterruptHandler(self.cfg.checkpoint_on_interrupt) as interrupt:
            # Exposed so the interrupt path is observable and testable without
            # depending on signal delivery semantics that differ across OSes.
            self._interrupt = interrupt
            while self.state.step < self.cfg.total_steps:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                step_start = time.perf_counter()
                wall_for_previous = (
                    step_start - self._last_step_start
                    if self._last_step_start is not None
                    else None
                )
                self._last_step_start = step_start

                self.optimizer.zero_grad(set_to_none=True)
                self.state.micro_step_in_cycle = 0

                if self.trace is not None:
                    # Recorded before the step consumes anything, so the record
                    # describes the inputs to step N rather than the state after
                    # it -- which is what a control and a resumed run must agree
                    # on at the same step number.
                    self.trace.record(
                        trace_record(
                            step=self.state.step,
                            loader=self.loader,
                            tokens_seen=self.state.tokens_seen,
                            supervised_tokens=self.state.supervised_tokens,
                            lr=self.scheduler.set_step(self.state.step),
                            optimizer_step=self.state.step,
                            micro_step_in_cycle=self.state.micro_step_in_cycle,
                            lookahead=self.cfg.trace_lookahead,
                        )
                    )

                loss_sum: torch.Tensor | float = 0.0
                component_sums: dict[str, Any] = {}
                for _ in range(self.grad_accum):
                    loss_sum += self._micro_step(scale)
                    for name, value in self._last_micro_loss_components.items():
                        component_sums[name] = component_sums.get(name, 0.0) + value
                    if interrupt.immediate:
                        break

                if interrupt.immediate and self.state.micro_step_in_cycle < self.grad_accum:
                    # Mid-cycle stop: persist the partial gradients rather than
                    # applying a short step, which would be an untracked change
                    # to the effective batch size (§9A.2).
                    self._save(self.state.step, mid_cycle=True)
                    interrupted = True
                    break

                grad_norm = clip_grad_norm(self.model, self.optim_config.grad_clip)
                lr = self.scheduler.set_step(self.state.step)
                finite_grad = math.isfinite(grad_norm)
                if finite_grad:
                    if self.scaler is not None:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        self.optimizer.step()
                else:
                    # A finite forward loss can still yield a non-finite
                    # backward result (for example in a custom fused/chunked
                    # loss kernel).  Never let that single batch poison the
                    # weights and every later checkpoint.  This mirrors AMP's
                    # skipped-step policy; data/LR accounting still advances
                    # and the event is written explicitly to metrics.jsonl.
                    self.optimizer.zero_grad(set_to_none=True)

                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                compute_seconds = time.perf_counter() - step_start
                loss = float(loss_sum) / self.grad_accum
                loss_components = {
                    name: float(value) / self.grad_accum for name, value in component_sums.items()
                }

                self.state.step += 1
                self.state.micro_step_in_cycle = 0
                self.state.wall_seconds = self.history.elapsed_seconds()

                if not math.isfinite(loss):
                    self._emit(
                        loss, lr, grad_norm, None,
                        note="NON_FINITE_LOSS", loss_components=loss_components,
                    )
                    raise RuntimeError(
                        f"loss is {loss} at step {self.state.step}. Stopping rather "
                        f"than continuing: every subsequent checkpoint would be "
                        f"poisoned, and the run would still produce a curve."
                    )

                snap = cuda_memory_snapshot()
                tps = self.effective_batch_tokens / compute_seconds if compute_seconds > 0 else None
                self.history.record_step(
                    step=self.state.step,
                    loss=loss,
                    lr=lr,
                    tokens=self.effective_batch_tokens,
                    compute_seconds=compute_seconds,
                    wall_seconds=wall_for_previous if wall_for_previous is not None else compute_seconds,
                    mfu=model_flops_utilization(tps, self.flops_per_token, self.cfg.peak_flops) if tps else None,
                    vram_allocated_bytes=snap["peak_allocated_bytes"],
                    vram_reserved_bytes=snap["peak_reserved_bytes"],
                )

                if self.cfg.log_every and self.state.step % self.cfg.log_every == 0:
                    self._emit(
                        loss, lr, grad_norm, tps,
                        snapshot=snap,
                        note=None if finite_grad else "NON_FINITE_GRAD_SKIPPED",
                        loss_components=loss_components,
                    )

                if self.eval_fn and self.cfg.eval_every and self.state.step % self.cfg.eval_every == 0:
                    eval_start = time.perf_counter()
                    result = self.eval_fn(self.model, self.state.step)
                    self.history.record_eval(time.perf_counter() - eval_start)
                    self.metrics.log({"step": self.state.step, "kind": "eval", **result})
                    self.model.train()

                due, why = self.store.should_save(self.state.step)
                if due:
                    self._save(self.state.step, reason=why)

                if interrupt.requested:
                    if self.cfg.checkpoint_on_interrupt and not due:
                        self._save(self.state.step, reason="interrupt")
                    interrupted = True
                    break

                if self.cfg.max_wall_seconds and self.history.session_seconds() >= self.cfg.max_wall_seconds:
                    break

        # Final checkpoint, unless the interrupt path already wrote this step or
        # this session resumed a run that had already finished.
        latest = self.store.latest()
        already_saved = latest is not None and latest.step == self.state.step
        if not interrupted and not already_saved and not self.store.should_save(self.state.step)[0]:
            self._save(self.state.step, reason="final")

        if self.trace is not None:
            self.trace.write(self.run_dir / "data_trace.json")
        self.metrics.log({"kind": "summary", **self.history.summary()})
        self.metrics.close()
        return self.state

    # -- reporting ---------------------------------------------------------

    def _emit(
        self,
        loss: float,
        lr: float,
        grad_norm: float,
        tps: float | None,
        note: str | None = None,
        snapshot: dict[str, int] | None = None,
        loss_components: dict[str, float] | None = None,
    ) -> None:
        snap = snapshot or cuda_memory_snapshot()
        status = memory_status(snap)
        eta = self.history.eta()
        metrics = StepMetrics(
            step=self.state.step,
            loss=loss,
            lr=lr,
            grad_norm=grad_norm,
            tokens_seen=self.state.tokens_seen,
            supervised_tokens=self.state.supervised_tokens,
            tokens_per_second=tps,
            mfu=model_flops_utilization(tps, self.flops_per_token, self.cfg.peak_flops) if tps else None,
            memory_status=status,
            peak_reserved_gb=snap["peak_reserved_bytes"] / 1024**3,
            epoch=self.loader.epoch,
            wall_seconds=self.history.elapsed_seconds(),
            extra={
                "eta_hours": eta.get("eta_hours"),
                "eta_basis": eta.get("basis"),
                "rolling_tokens_per_second": self.history.rolling_throughput().tokens_per_second,
                "total_tokens": self.history.total_tokens,
                **(loss_components or {}),
                **({"note": note} if note else {}),
            },
        )
        self.metrics.log(metrics.to_dict())
        line = format_step_line(metrics)
        if eta.get("eta_hours") is not None:
            line += f"  eta {eta['eta_hours']:6.2f}h"
        print(line, flush=True)

        if status == "SPILL" and self.cfg.abort_on_spill:
            raise RuntimeError(
                "CUDA allocator spilled past physical VRAM. Under WDDM this does "
                "not raise OOM, it silently pages to host RAM -- any throughput "
                "measured from here is not a measurement of this model."
            )

    # -- saving ------------------------------------------------------------

    def _save(self, step: int, *, mid_cycle: bool = False, reason: str = "interval") -> Any:
        """Save and record its cost separately from compute time."""
        started = time.perf_counter()
        grads = capture_accumulated_grads(self.model) if mid_cycle else None
        result = self.store.save(
            step,
            model=self.model,
            optimizer=self.optimizer,
            state=self.state,
            loader_state=self.loader.state_dict(),
            history=self.history,
            identity=self.identity(),
            run_manifest=self.manifest.to_dict(),
            scaler=self.scaler,
            accumulated_grads=grads,
            verify=self.cfg.verify_on_write,
            extra={
                "reason": reason,
                "data_trace": self.trace.state_dict() if self.trace is not None else None,
                "grad_accum": self.grad_accum,
                "effective_batch_tokens": self.effective_batch_tokens,
                "mid_cycle": mid_cycle,
            },
        )
        elapsed = time.perf_counter() - started
        self.history.record_checkpoint(elapsed, result.bytes_written)
        self.metrics.log(
            {
                "kind": "checkpoint",
                "step": step,
                "reason": reason,
                "mid_cycle": mid_cycle,
                "path": str(result.path),
                "seconds": elapsed,
                "write_seconds": result.write_seconds,
                "verify_seconds": result.verify_seconds,
                "bytes": result.bytes_written,
                "disk_throughput_mb_s": result.disk_throughput_mb_s,
            }
        )
        print(
            f"[checkpoint] step {step} -> {result.path.name}  "
            f"{result.bytes_written/1024**2:,.1f} MB in {elapsed:.2f}s "
            f"(write {result.write_seconds:.2f}s, verify {result.verify_seconds:.2f}s"
            + (f", {result.disk_throughput_mb_s:,.0f} MB/s" if result.disk_throughput_mb_s else "")
            + f") [{reason}]",
            flush=True,
        )
        return result
