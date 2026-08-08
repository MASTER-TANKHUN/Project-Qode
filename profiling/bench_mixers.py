"""Week-0 sequence-mixer benchmark.

The first real measurement of the project. Produces systems measurements that
decide eligibility for a quality-controlled Gate A comparison; they do not
pass or fail Gate A.

Design rule: everything except the sequence-mixing sublayer is held constant.
Same RMSNorm, same SwiGLU FFN, same depth, same dtype, same batch. Only the
mixer swaps. Anything else and the comparison is not about the mixer.

This is the Gate A SYSTEMS PRE-SCREEN, not Gate A. Gate A decides on trained
(plan §8). A mixer that loses badly here can be dropped cheaply; a mixer that
wins here has earned entry into the quality-controlled comparison, nothing more.

Usage:
    python profiling/bench_mixers.py --mixers gqa --d-model 384 --seq 2048
    python profiling/bench_mixers.py --all --out results/kernel_bench.csv
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
import os
import sys
from typing import Callable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from profiling.memory_guard import GIB, classify_memory, status_note

# --------------------------------------------------------------------------
# building blocks (shared by every variant -- do not specialize these)
# --------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dtype)) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def build_rope_cache(seq: int, head_dim: int, device, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq, device=device).float()
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    x1, x2 = x.float().chunk(2, dim=-1)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


# --------------------------------------------------------------------------
# mixers -- common interface so gdn2/kda drop in without touching the driver
#
#   forward(x, cache=None) -> (y, cache)
#   x: (B, T, C).  cache carries whatever the mixer needs for incremental decode.
# --------------------------------------------------------------------------


class GQAMixer(nn.Module):
    """Grouped-query attention. Plan default per Gate A (v0.5.1)."""

    name = "gqa"

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, max_seq: int):
        super().__init__()
        assert dim % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.max_seq = max_seq

        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)

    def forward(self, x, cache=None, rope=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if rope is not None:
            cos, sin = rope
            pos = 0 if cache is None else cache[0].shape[2]
            q = apply_rope(q, cos[pos : pos + T], sin[pos : pos + T])
            k = apply_rope(k, cos[pos : pos + T], sin[pos : pos + T])

        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # is_causal only valid when q and k have equal length (prefill/training)
        causal = q.shape[2] == k.shape[2]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(y), new_cache


class MissingMixer(nn.Module):
    """Placeholder for mixers whose dependency is not installed."""

    def __init__(self, name: str, reason: str):
        super().__init__()
        self.name = name
        self.reason = reason
        raise RuntimeError(f"mixer '{name}' unavailable: {reason}")


def make_mixer(kind: str, dim: int, n_heads: int, n_kv_heads: int, max_seq: int):
    if kind == "gqa":
        return GQAMixer(dim, n_heads, n_kv_heads, max_seq)
    if kind == "gdn2":
        try:
            from fla.layers import GatedDeltaNet2  # type: ignore  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            return MissingMixer("gdn2", f"flash-linear-attention import failed ({exc})")
        raise NotImplementedError(
            "gdn2 adapter not written yet -- wrap fla's layer in the "
            "(x, cache) -> (y, cache) interface above, then benchmark"
        )
    if kind == "kda":
        try:
            import fla  # type: ignore  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            return MissingMixer("kda", f"flash-linear-attention import failed ({exc})")
        raise NotImplementedError("kda adapter not written yet")
    raise ValueError(f"unknown mixer: {kind}")


# --------------------------------------------------------------------------
# model-shaped stack -- benchmark the thing we will actually train
# --------------------------------------------------------------------------


class Block(nn.Module):
    def __init__(self, kind, dim, n_heads, n_kv_heads, ffn_hidden, max_seq):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.mixer = make_mixer(kind, dim, n_heads, n_kv_heads, max_seq)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden)

    def forward(self, x, cache=None, rope=None):
        h, new_cache = self.mixer(self.norm1(x), cache=cache, rope=rope)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class Stack(nn.Module):
    def __init__(self, kind, dim, layers, n_heads, n_kv_heads, ffn_hidden, vocab, max_seq):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            [Block(kind, dim, n_heads, n_kv_heads, ffn_hidden, max_seq) for _ in range(layers)]
        )
        self.norm_f = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.embed.weight  # tied (plan §7)
        self.use_checkpoint = False  # activation checkpointing, set externally
        self.apply(self._init)
        # plan §9A.4: scale output projections by 1/sqrt(2 * n_layers)
        scale = (2 * layers) ** -0.5
        for blk in self.blocks:
            with torch.no_grad():
                blk.mixer.wo.weight.mul_(scale)
                blk.ffn.w_down.weight.mul_(scale)

    @staticmethod
    def _init(module):
        """Plan §9A.4. Torch defaults (N(0,1) embeddings) give absurd initial
        logits at these vocab sizes and make loss curves uninterpretable."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def hidden(self, idx, caches=None, rope=None):
        """Final hidden states, before the LM head.

        Chunked CE consumes these directly -- projecting to logits here would
        defeat the entire point (Week-0 F4).
        """
        x = self.embed(idx)
        new_caches = []
        for i, blk in enumerate(self.blocks):
            c = None if caches is None else caches[i]
            if self.use_checkpoint and self.training and c is None:
                # recompute this block's activations in backward instead of storing
                x, nc = torch.utils.checkpoint.checkpoint(
                    blk, x, None, rope, use_reentrant=False
                )
            else:
                x, nc = blk(x, cache=c, rope=rope)
            new_caches.append(nc)
        return self.norm_f(x), new_caches

    def forward(self, idx, caches=None, rope=None):
        h, new_caches = self.hidden(idx, caches=caches, rope=rope)
        return self.head(h), new_caches

    def param_counts(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        return total, total - emb


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------


@dataclass
class Result:
    mixer: str
    d_model: int
    layers: int
    seq_len: int
    batch: int
    mode: str
    status: str = "ok"
    memory_status: str | None = None
    tokens_per_sec: float | None = None
    step_ms: float | None = None
    decode_ms_per_token: float | None = None
    peak_alloc_gb: float | None = None
    peak_reserved_gb: float | None = None
    device_used_gb: float | None = None
    params_total: int | None = None
    params_non_emb: int | None = None
    achieved_tflops: float | None = None
    note: str = ""


def cuda_time(fn: Callable[[], None], warmup: int, iters: int) -> float:
    """Median-of-iters wall time in ms. Warmup excluded (compile/cache/clocks)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def bench_training(
    model, batch, seq, vocab, device, warmup, iters, ce_chunk: int = 0
) -> tuple[float, float]:
    idx = torch.randint(0, vocab, (batch, seq), device=device)
    tgt = torch.randint(0, vocab, (batch, seq), device=device)
    rope = None
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    head_dim = model.blocks[0].mixer.head_dim if hasattr(model.blocks[0].mixer, "head_dim") else None
    if head_dim:
        rope = build_rope_cache(seq, head_dim, device)

    if ce_chunk:
        from model.chunked_ce import chunked_cross_entropy

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, _ = model.hidden(idx, rope=rope)
            loss = chunked_cross_entropy(
                h, model.head.weight, tgt, chunk_size=ce_chunk, z_loss_coeff=1e-4
            )
            loss.backward()
            opt.step()
    else:

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(idx, rope=rope)
                loss = F.cross_entropy(logits.float().view(-1, vocab), tgt.view(-1))
            loss.backward()
            opt.step()

    ms = cuda_time(step, warmup, iters)
    return ms, batch * seq / (ms / 1000.0)


@torch.no_grad()
def bench_decode(model, seq, vocab, device, warmup, iters, steps: int = 32) -> float:
    """Batch-1 incremental decode: ms per generated token.

    Prefill once, then time a run of successive single-token steps and divide.
    (An earlier version timed prefill+1 minus prefill; that difference is
    dominated by prefill variance and is not a usable measurement.)
    """
    head_dim = model.blocks[0].mixer.head_dim
    rope = build_rope_cache(seq + steps + 8, head_dim, device)
    prefill = torch.randint(0, vocab, (1, seq), device=device)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, base_caches = model(prefill, rope=rope)

    def decode_run():
        caches = [(k.clone(), v.clone()) for k, v in base_caches]
        nxt = torch.randint(0, vocab, (1, 1), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(steps):
                _, caches = model(nxt, caches=caches, rope=rope)

    ms = cuda_time(decode_run, warmup, iters)
    return ms / steps


def run_one(kind, d_model, layers, seq, batch, vocab, device, warmup, iters, mode, ce_chunk=0) -> Result:
    n_heads = max(d_model // 64, 1)
    n_kv_heads = max(n_heads // 4, 1)
    ffn_hidden = int(d_model * 8 / 3 / 64) * 64

    res = Result(mixer=kind, d_model=d_model, layers=layers, seq_len=seq, batch=batch, mode=mode)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
        model = Stack(kind, d_model, layers, n_heads, n_kv_heads, ffn_hidden, vocab, seq).to(
            device
        )
    except (RuntimeError, NotImplementedError) as exc:
        res.status = "unavailable"
        res.note = str(exc)[:200]
        return res

    total, non_emb = model.param_counts()
    res.params_total, res.params_non_emb = total, non_emb
    vram_total_bytes = torch.cuda.get_device_properties(0).total_memory

    try:
        if mode == "train":
            ms, tps = bench_training(model, batch, seq, vocab, device, warmup, iters, ce_chunk)
            res.step_ms, res.tokens_per_sec = ms, tps
            # 6ND on NON-EMBEDDING params (plan §6.1 reporting rule)
            res.achieved_tflops = 6 * non_emb * tps / 1e12
        else:
            res.decode_ms_per_token = bench_decode(model, seq, vocab, device, warmup, iters)
            if res.decode_ms_per_token > 0:
                res.tokens_per_sec = 1000.0 / res.decode_ms_per_token
        allocated_bytes = torch.cuda.max_memory_allocated()
        reserved_bytes = torch.cuda.max_memory_reserved()
        free_bytes, driver_total_bytes = torch.cuda.mem_get_info()
        device_used_bytes = driver_total_bytes - free_bytes
        res.peak_alloc_gb = allocated_bytes / GIB
        res.peak_reserved_gb = reserved_bytes / GIB
        res.device_used_gb = device_used_bytes / GIB
        res.memory_status = classify_memory(
            allocated_bytes, reserved_bytes, device_used_bytes, vram_total_bytes
        )
        res.note = status_note(
            res.memory_status,
            allocated_bytes,
            reserved_bytes,
            device_used_bytes,
            vram_total_bytes,
        )
    except torch.cuda.OutOfMemoryError:
        res.status = "OOM"
    except Exception as exc:  # noqa: BLE001
        res.status = "error"
        res.note = f"{type(exc).__name__}: {exc}"[:200]
    finally:
        del model
        torch.cuda.empty_cache()

    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixers", nargs="+", default=["gqa"], choices=["gqa", "gdn2", "kda"])
    ap.add_argument("--all", action="store_true", help="full Week-0 matrix")
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--layers", type=int, default=None, help="default: 12 @384, 16 @640")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=None, help="default: tokens-per-step / seq")
    ap.add_argument(
        "--tokens-per-step",
        type=int,
        default=4096,
        help="micro-batch size in TOKENS. Keep small enough to avoid WDDM spill; "
        "real training reaches its target batch via gradient accumulation.",
    )
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--ce-chunk", type=int, default=0,
                    help="chunked cross-entropy chunk size in tokens; 0 = full logits")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA device", file=sys.stderr)
        return 1

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Week-0 matrix from the plan: 2K training regime, 8K target, 32K stress.
    if args.all:
        configs = [
            (d, s) for d in (384, 640) for s in (2048, 8192)
        ]
    else:
        configs = [(args.d_model, args.seq)]

    results: list[Result] = []
    for d_model, seq in configs:
        layers = args.layers or (12 if d_model <= 384 else 16)
        # keep tokens-per-step constant across seq lengths so throughput is comparable
        batch = args.batch or max(1, args.tokens_per_step // seq)
        for kind in args.mixers:
            for mode in ("train", "decode"):
                r = run_one(
                    kind, d_model, layers, seq, batch if mode == "train" else 1,
                    args.vocab, device, args.warmup, args.iters, mode, args.ce_chunk,
                )
                results.append(r)
                tag = f"{kind:6s} d{d_model:<5d} L{layers:<3d} seq{seq:<6d} {mode:7s}"
                if r.memory_status == "SPILL":
                    print(
                        f"{tag} SPILL   alloc {r.peak_alloc_gb:.2f} / "
                        f"reserved {r.peak_reserved_gb:.2f} GB -- "
                        f"timing INVALID ({r.tokens_per_sec:,.0f} tok/s apparent)"
                    )
                elif r.status != "ok":
                    print(f"{tag} {r.status}  {r.note[:60]}")
                elif mode == "train":
                    print(
                        f"{tag} {r.tokens_per_sec:>10,.0f} tok/s  "
                        f"{r.achieved_tflops:>6.2f} TF/s  "
                        f"{r.peak_alloc_gb:>5.2f} GB alloc  {r.memory_status}  step {r.step_ms:.1f} ms"
                    )
                else:
                    print(
                        f"{tag} {r.decode_ms_per_token:>7.3f} ms/tok  "
                        f"{r.tokens_per_sec:>8,.0f} tok/s  {r.peak_alloc_gb:>5.2f} GB alloc  "
                        f"{r.memory_status}"
                    )

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(asdict(results[0]).keys()))
            w.writeheader()
            for r in results:
                w.writerow(asdict(r))
        print(f"\nwrote {len(results)} rows -> {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
