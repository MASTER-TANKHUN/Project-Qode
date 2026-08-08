"""Memory-recipe ablation: what does each optimization buy, and at what cost?

Week-0 F7 found that the 500M-shaped config does not fit in 12 GB even with
chunked cross-entropy, because optimizer state + fp32 weights + fp32 grads are
~7.4 GB before any activation. Two candidate fixes remain:

  * 8-bit optimizer      -- attacks optimizer state  (3.68 GB -> ~0.92 GB)
  * activation ckpt      -- attacks activation memory (recompute in backward)

Rather than switching both on and declaring victory, this runs the 2x2 so each
one's VRAM saving and throughput cost is known separately. Chunked CE is on in
every cell -- it is already established (F6) and is not the variable here.

    A: chunked CE only            (F7 baseline: spills)
    B: + 8-bit optimizer
    C: + activation checkpointing
    D: + both

Usage:
    python profiling/bench_memory_recipe.py --correctness
    python profiling/bench_memory_recipe.py --d-model 1024 --layers 28 --seq 4096
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.utils.checkpoint  # noqa: F401  (used via Stack.use_checkpoint)

from model.chunked_ce import chunked_cross_entropy
from profiling.bench_mixers import Stack, build_rope_cache, cuda_time
from profiling.memory_guard import GIB, classify_memory, status_note

try:
    import bitsandbytes as bnb

    HAVE_BNB = True
    BNB_VERSION = bnb.__version__
except Exception as exc:  # noqa: BLE001
    HAVE_BNB = False
    BNB_VERSION = f"unavailable ({type(exc).__name__})"


def build(d_model, layers, vocab, seq, device, checkpoint: bool):
    n_heads = max(d_model // 64, 1)
    n_kv_heads = max(n_heads // 4, 1)
    ffn_hidden = int(d_model * 8 / 3 / 64) * 64
    model = Stack("gqa", d_model, layers, n_heads, n_kv_heads, ffn_hidden, vocab, seq).to(device)
    model.use_checkpoint = checkpoint
    model.train()
    return model


def make_optimizer(model, eight_bit: bool):
    if eight_bit:
        if not HAVE_BNB:
            raise RuntimeError("bitsandbytes not importable in this interpreter")
        return bnb.optim.AdamW8bit(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1)
    return torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1)


@dataclass
class Cell:
    variant: str
    eight_bit: bool
    checkpoint: bool
    run_status: str = "ok"
    memory_status: str | None = None
    tok_per_sec: float | None = None
    step_ms: float | None = None
    peak_alloc_gb: float | None = None      # torch caching allocator, in use
    peak_reserved_gb: float | None = None   # torch caching allocator, held pool
    device_used_gb: float | None = None     # NVML/driver view: EVERYTHING
    torch_headroom_gb: float | None = None
    device_headroom_gb: float | None = None
    note: str = ""


def run_cell(
    variant, eight_bit, checkpoint, d_model, layers, seq, tokens_per_step, vocab,
    device, warmup, iters, ce_chunk,
) -> Cell:
    cell = Cell(variant=variant, eight_bit=eight_bit, checkpoint=checkpoint)
    vram_total_bytes = torch.cuda.get_device_properties(0).total_memory
    batch = max(1, tokens_per_step // seq)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        model = build(d_model, layers, vocab, seq, device, checkpoint)
        opt = make_optimizer(model, eight_bit)
        head_dim = model.blocks[0].mixer.head_dim
        rope = build_rope_cache(seq, head_dim, device)
        idx = torch.randint(0, vocab, (batch, seq), device=device)
        tgt = torch.randint(0, vocab, (batch, seq), device=device)

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.hidden(idx, rope=rope)
            loss = chunked_cross_entropy(
                h, model.head.weight, tgt, chunk_size=ce_chunk, z_loss_coeff=1e-4
            )
            loss.backward()
            opt.step()

        ms = cuda_time(step, warmup, iters)
        cell.step_ms = ms
        cell.tok_per_sec = batch * seq / (ms / 1000.0)
        allocated_bytes = torch.cuda.max_memory_allocated()
        reserved_bytes = torch.cuda.max_memory_reserved()
        free_bytes, driver_total_bytes = torch.cuda.mem_get_info()
        device_used_bytes = driver_total_bytes - free_bytes
        cell.peak_alloc_gb = allocated_bytes / GIB
        cell.peak_reserved_gb = reserved_bytes / GIB
        cell.device_used_gb = device_used_bytes / GIB

        # Spill detection, corrected 2026-08-09.
        #
        # An earlier version guarded on device_used > 90% of VRAM and produced a
        # FALSE POSITIVE: torch's caching allocator does not return memory to the
        # driver, so device_used reaching 100% can simply mean "the cache grew",
        # not "we are thrashing over PCIe". B@4096 was flagged SPILL while
        # delivering 7,630 tok/s -- the fastest run in the whole matrix.
        #
        # The unambiguous signature is torch ALLOCATING/RESERVING more than
        # physically exists. Verified against every run collected so far:
        #   A@8192       alloc 17.41 reserved 18.10 ->  294 tok/s   truly spilled
        #   B@8192       alloc 15.52 reserved 15.83 ->  410 tok/s   truly spilled
        #   B@4096       alloc  9.45 reserved 10.19 -> 7,630 tok/s  TIGHT, valid
        #   D@32768      alloc  8.63 reserved  9.96 -> 7,011 tok/s  TIGHT, valid
        worst_torch_bytes = max(allocated_bytes, reserved_bytes)
        cell.torch_headroom_gb = (vram_total_bytes - worst_torch_bytes) / GIB
        cell.device_headroom_gb = (driver_total_bytes - device_used_bytes) / GIB
        cell.memory_status = classify_memory(
            allocated_bytes, reserved_bytes, device_used_bytes, vram_total_bytes
        )
        cell.note = status_note(
            cell.memory_status,
            allocated_bytes,
            reserved_bytes,
            device_used_bytes,
            vram_total_bytes,
        )
        del model, opt, idx, tgt, rope
    except torch.cuda.OutOfMemoryError:
        cell.run_status = "OOM"
    except Exception as exc:  # noqa: BLE001
        cell.run_status = "error"
        cell.note = f"{type(exc).__name__}: {exc}"[:160]
    finally:
        torch.cuda.empty_cache()
    return cell


def correctness(device, vocab=4096, d_model=256, layers=4, seq=256, steps=60) -> int:
    """Do 8-bit optimizer states actually train the same way?

    Quantized Adam state is lossy by construction, so the test is not bitwise
    equality -- it is whether the loss trajectory tracks fp32 AdamW closely
    enough that the optimizer is not the thing determining the outcome.

    Uses a COPY task (target == input) rather than random targets. Random
    targets have irreducible CE = ln(vocab), so neither optimizer can reduce
    the loss and "does it descend" becomes untestable -- an earlier version of
    this test failed for exactly that reason.
    """
    print("=" * 70)
    print(f"8-bit AdamW correctness   (bitsandbytes {BNB_VERSION})")
    print("=" * 70)
    if not HAVE_BNB:
        print("  bitsandbytes unavailable -- run this with the .venv-bnb interpreter")
        return 1

    losses = {}
    for name, eight in (("AdamW fp32", False), ("AdamW8bit", True)):
        torch.manual_seed(1234)
        model = build(d_model, layers, vocab, seq, device, checkpoint=False)
        opt = make_optimizer(model, eight)
        for group in opt.param_groups:
            group["lr"] = 1e-3  # clearer signal over a short run
        head_dim = model.blocks[0].mixer.head_dim
        rope = build_rope_cache(seq, head_dim, device)
        g = torch.Generator(device="cpu").manual_seed(99)
        traj = []
        for _ in range(steps):
            idx = torch.randint(0, vocab, (4, seq), generator=g).to(device)
            tgt = idx  # copy task -- learnable, unlike random targets
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.hidden(idx, rope=rope)
            loss = chunked_cross_entropy(h, model.head.weight, tgt, chunk_size=512)
            loss.backward()
            opt.step()
            traj.append(loss.item())
        losses[name] = traj
        del model, opt
        torch.cuda.empty_cache()

    a, b = losses["AdamW fp32"], losses["AdamW8bit"]
    print(f"\n  {'step':>6}{'AdamW fp32':>14}{'AdamW8bit':>14}{'delta':>10}")
    for i in (0, steps // 4, steps // 2, 3 * steps // 4, steps - 1):
        print(f"  {i:>6}{a[i]:>14.4f}{b[i]:>14.4f}{b[i] - a[i]:>+10.4f}")

    final_gap = abs(b[-1] - a[-1])
    tail_gap = abs(sum(b[-10:]) / 10 - sum(a[-10:]) / 10)
    both_descend = b[-1] < b[0] - 0.1 and a[-1] < a[0] - 0.1
    nan_free = all(x == x for x in b)

    print()
    ok = []
    for label, cond, detail in (
        ("both optimizers reduce loss", both_descend, f"fp32 {a[0]:.3f}->{a[-1]:.3f}, 8bit {b[0]:.3f}->{b[-1]:.3f}"),
        ("8-bit trajectory has no NaN", nan_free, ""),
        ("final-10-step mean gap < 0.05", tail_gap < 0.05, f"gap={tail_gap:.4f}"),
        ("final-step gap < 0.10", final_gap < 0.10, f"gap={final_gap:.4f}"),
    ):
        print(f"  {'PASS' if cond else 'FAIL':<5} {label:<34} {detail}")
        ok.append(cond)
    print("=" * 70)
    return 0 if all(ok) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--correctness", action="store_true")
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=28)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--tokens-per-step", type=int, default=4096)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--ce-chunk", type=int, default=1024)
    ap.add_argument("--variants", default="D",
                    help="exactly one cell to run (A, B, C, or D); fresh process per cell")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA device")
        return 1
    device = torch.device("cuda")

    if args.correctness:
        return correctness(device)

    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print("=" * 88)
    print(
        f"memory recipe 2x2   d{args.d_model} L{args.layers} @ {args.seq} ctx, "
        f"{args.tokens_per_step} tok/step, CE chunk {args.ce_chunk}"
    )
    print(f"VRAM {vram:.2f} GB, SPILL only above physical VRAM   "
          f"(bitsandbytes {BNB_VERSION})")
    print("=" * 88)
    print(f"{'':<3}{'8bit':>6}{'ckpt':>6}{'run':>7}{'memory':>8}{'tok/s':>10}{'step ms':>9}"
          f"{'alloc':>8}{'reserv':>8}{'device':>8}{'devfree':>8}")
    print("-" * 88)

    grid = [
        ("A", False, False),
        ("B", True, False),
        ("C", False, True),
        ("D", True, True),
    ]
    wanted = set(args.variants.upper())
    if len(wanted) != 1 or not wanted <= {"A", "B", "C", "D"}:
        ap.error("--variants must select exactly one of A, B, C, or D; use a fresh process per cell")
    grid = [g for g in grid if g[0] in wanted]

    cells = []
    for variant, eight, ckpt in grid:
        c = run_cell(
            variant, eight, ckpt, args.d_model, args.layers, args.seq,
            args.tokens_per_step, args.vocab, device, args.warmup, args.iters, args.ce_chunk,
        )
        cells.append(c)
        if c.run_status in ("OOM", "error"):
            print(f"{variant:<3}{str(eight):>6}{str(ckpt):>6}{c.run_status:>7}   {c.note[:50]}")
        else:
            print(
                f"{variant:<3}{str(eight):>6}{str(ckpt):>6}{c.run_status:>7}{c.memory_status:>8}"
                f"{c.tok_per_sec:>10,.0f}{c.step_ms:>9.1f}"
                f"{c.peak_alloc_gb:>8.2f}{c.peak_reserved_gb:>8.2f}"
                f"{c.device_used_gb:>8.2f}{c.device_headroom_gb:>8.2f}"
            )

    if len(cells) > 1:
        base = next((c for c in cells if c.variant == "A"), None)
        if base and base.peak_reserved_gb:
            print("\ndeltas vs A (chunked CE only) -- VRAM only; A's timing is invalid if it spilled:")
            for c in cells[1:]:
                if c.peak_reserved_gb:
                    print(f"  {c.variant}: reserved {base.peak_reserved_gb - c.peak_reserved_gb:+.2f} GB")
        print(
            "\nNOTE: variants share one process and one allocator. A spilling variant\n"
            "      fragments the pool for every variant after it. For a clean number,\n"
            "      run one variant per process:  --variants D"
        )

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(asdict(cells[0]).keys()))
            w.writeheader()
            for c in cells:
                w.writerow(asdict(c))
        print(f"\nwrote {len(cells)} rows -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
