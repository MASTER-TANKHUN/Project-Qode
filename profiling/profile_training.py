"""Measured throughput, VRAM and MFU across the ladder.

configs/hardware.yaml is blunt about why this exists:

    §2.1 prices wall-clock in three columns: 35 / 60 / 200 TF/s effective.
    This card's DENSE THEORETICAL PEAK is 29.1 TF/s. All three columns are
    unreachable... Do not budget anything from §2.1 until measured numbers
    replace it.

So the compute budget for every M2 run has to come from here. The output is a
table of (rung, context, micro-batch) -> tok/s, peak VRAM, MFU, memory status,
plus the derived wall-clock cost of a token budget at that configuration.

Two measurement rules, both from existing practice in this repo:

  * Warm-up steps are discarded. The first steps include CUDA context creation,
    allocator growth and kernel autotuning, and reporting them as throughput
    understates a long run by a large factor.
  * A configuration whose memory classifies as SPILL is reported but its
    throughput is marked unusable. Under WDDM the allocator pages to host RAM
    instead of raising OOM, so the run completes and the number is meaningless.
    profiling/memory_guard.py keeps SPILL to positive evidence.

    python profiling/profile_training.py --rungs 40M 100M --contexts 2048 4096
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from model.config import rung
from model.transformer import build_model
from train.metrics import cuda_memory_snapshot, memory_status, model_flops_utilization
from train.optim import OptimConfig, build_optimizer, clip_grad_norm

PEAK_BF16_TFLOPS = 29.1e12  # configs/hardware.yaml, vendor dense figure


@dataclass
class ProfileResult:
    rung: str
    mixer: str
    context: int
    micro_batch: int
    tokens_per_step: int
    ok: bool
    error: str | None
    tokens_per_second: float | None
    step_seconds: float | None
    mfu: float | None
    peak_allocated_gb: float | None
    peak_reserved_gb: float | None
    memory_status: str | None
    flops_per_token: float | None
    params_total: int | None
    throughput_usable: bool


def profile_one(
    rung_name: str,
    context: int,
    micro_batch: int,
    *,
    mixer: str | None = None,
    warmup: int = 3,
    measured: int = 8,
    ce_chunk: int = 1024,
    device: str = "cuda",
) -> ProfileResult:
    dev = torch.device(device)
    ladder = rung(rung_name)
    cfg = ladder.model
    if mixer:
        cfg = cfg.with_overrides(mixer=mixer)

    tokens_per_step = micro_batch * context
    base = ProfileResult(
        rung=rung_name, mixer=cfg.mixer, context=context, micro_batch=micro_batch,
        tokens_per_step=tokens_per_step, ok=False, error=None, tokens_per_second=None,
        step_seconds=None, mfu=None, peak_allocated_gb=None, peak_reserved_gb=None,
        memory_status=None, flops_per_token=None, params_total=None,
        throughput_usable=False,
    )

    try:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        model = build_model(cfg, max_context=context).to(dev)
        optimizer, scheduler = build_optimizer(
            model, OptimConfig(peak_lr=1e-4, total_steps=100, warmup_steps=10, lr_provenance="profiling")
        )
        base.params_total = sum(p.numel() for p in model.parameters())
        base.flops_per_token = cfg.flops_per_token(context)["total_flops_per_token"]

        torch.manual_seed(0)
        batch = torch.randint(0, cfg.vocab_size, (micro_batch, context + 1), device=dev)
        inputs, labels = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()

        def step() -> None:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = model(inputs, labels=labels, ce_chunk_size=ce_chunk)["loss"]
            loss.backward()
            clip_grad_norm(model, 1.0)
            optimizer.step()

        for _ in range(warmup):
            step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
            # Peak stats reset AFTER warm-up: allocator growth during warm-up is
            # real memory but not steady-state memory, and reporting it makes
            # every configuration look tighter than it runs.
            torch.cuda.reset_peak_memory_stats()

        start = torch.cuda.Event(enable_timing=True) if dev.type == "cuda" else None
        end = torch.cuda.Event(enable_timing=True) if dev.type == "cuda" else None
        if start:
            start.record()
        else:
            import time

            t0 = time.perf_counter()

        for _ in range(measured):
            step()

        if start and end:
            end.record()
            torch.cuda.synchronize()
            elapsed = start.elapsed_time(end) / 1000.0
        else:
            import time

            elapsed = time.perf_counter() - t0

        snap = cuda_memory_snapshot()
        status = memory_status(snap)
        step_seconds = elapsed / measured
        tps = tokens_per_step / step_seconds

        base.ok = True
        base.step_seconds = step_seconds
        base.tokens_per_second = tps
        base.mfu = model_flops_utilization(tps, base.flops_per_token, PEAK_BF16_TFLOPS)
        base.peak_allocated_gb = snap["peak_allocated_bytes"] / 1024**3
        base.peak_reserved_gb = snap["peak_reserved_bytes"] / 1024**3
        base.memory_status = status
        base.throughput_usable = status != "SPILL"

        del model, optimizer, inputs, labels, batch
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    except torch.cuda.OutOfMemoryError as exc:
        base.error = f"OOM: {str(exc).splitlines()[0]}"
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 -- a failing config is a datum
        base.error = f"{type(exc).__name__}: {exc}"
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return base


def wall_clock_for(tokens: int, tokens_per_second: float) -> dict[str, float]:
    seconds = tokens / tokens_per_second
    return {"seconds": seconds, "hours": seconds / 3600, "days": seconds / 86400}


def format_table(results: list[ProfileResult]) -> str:
    head = (
        f"{'rung':>6} {'mixer':>6} {'ctx':>6} {'mb':>4} {'tok/s':>10} "
        f"{'s/step':>8} {'MFU':>7} {'allocGB':>8} {'resvGB':>8} {'mem':>6}  note"
    )
    lines = [head, "-" * len(head)]
    for r in results:
        if not r.ok:
            lines.append(
                f"{r.rung:>6} {r.mixer:>6} {r.context:>6} {r.micro_batch:>4} "
                f"{'-':>10} {'-':>8} {'-':>7} {'-':>8} {'-':>8} {'-':>6}  {r.error}"
            )
            continue
        note = "" if r.throughput_usable else "SPILL -- throughput not usable"
        lines.append(
            f"{r.rung:>6} {r.mixer:>6} {r.context:>6} {r.micro_batch:>4} "
            f"{r.tokens_per_second:>10,.0f} {r.step_seconds:>8.3f} "
            f"{r.mfu * 100:>6.1f}% {r.peak_allocated_gb:>8.2f} "
            f"{r.peak_reserved_gb:>8.2f} {r.memory_status:>6}  {note}"
        )
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description="PQode M2 training profiler")
    p.add_argument("--rungs", nargs="+", default=["40M", "100M"])
    p.add_argument("--contexts", nargs="+", type=int, default=None,
                   help="default: each rung's native context")
    p.add_argument("--micro-batches", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--mixer", default=None)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--measured", type=int, default=8)
    p.add_argument("--ce-chunk", type=int, default=1024)
    p.add_argument("--budget-tokens", type=float, default=1e10,
                   help="token budget to price in wall-clock at each configuration")
    p.add_argument("--out", type=Path, default=REPO / "results" / "m2_training_profile.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    results: list[ProfileResult] = []
    for rung_name in args.rungs:
        contexts = args.contexts or [rung(rung_name).model.native_context]
        for context in contexts:
            for micro in args.micro_batches:
                r = profile_one(
                    rung_name, context, micro, mixer=args.mixer, warmup=args.warmup,
                    measured=args.measured, ce_chunk=args.ce_chunk, device=args.device,
                )
                results.append(r)
                print(format_table([r]).splitlines()[-1], flush=True)

    print()
    print(format_table(results))

    # Best usable configuration per (rung, context), and what it costs.
    print()
    print(f"wall-clock for {args.budget_tokens:.3g} tokens at the best usable configuration:")
    best: dict[tuple[str, int], ProfileResult] = {}
    for r in results:
        if r.ok and r.throughput_usable:
            key = (r.rung, r.context)
            if key not in best or r.tokens_per_second > best[key].tokens_per_second:
                best[key] = r
    budget = []
    for (rung_name, context), r in sorted(best.items()):
        cost = wall_clock_for(int(args.budget_tokens), r.tokens_per_second)
        budget.append({"rung": rung_name, "context": context, "micro_batch": r.micro_batch,
                       "tokens_per_second": r.tokens_per_second, **cost})
        print(f"  {rung_name:>6} ctx={context:<6} mb={r.micro_batch:<3} "
              f"{r.tokens_per_second:>10,.0f} tok/s  ->  {cost['hours']:8.1f} h "
              f"({cost['days']:.2f} d)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "peak_bf16_tflops_vendor_dense": PEAK_BF16_TFLOPS,
                "note": (
                    "MFU is against the vendor dense bf16 peak in configs/hardware.yaml, "
                    "which that file records as unreachable in practice. Use these tok/s "
                    "figures for budgeting, not the §2.1 table."
                ),
                "budget_tokens": args.budget_tokens,
                "results": [asdict(r) for r in results],
                "best_usable": budget,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
