"""Batch-1 decode: eager vs CUDA graph.

Tests the F3 diagnosis from results/week0_findings.md -- that eager decode on
this machine is ~100% kernel-launch overhead, not compute or bandwidth.

CUDA graphs record a kernel sequence once and replay it with a single launch,
so they attack launch overhead directly. Unlike torch.compile they do NOT need
Triton, which matters because Triton has no Windows build here.

Method: steady-state decode at a FIXED context length. The KV cache is
pre-filled to `ctx` entries and each step writes slot `ctx` and attends over
`ctx+1` keys. Every step does identical work, so the sequence is fully static
and capturable. Eager is measured with the same step function, so the only
difference between the two rows is the launch mechanism.

This measures per-token cost at a given context. It does not simulate a real
generation run (position does not advance) -- that is deliberate.

Usage:
    python profiling/bench_decode_graph.py --d-model 640 --layers 16 --ctx 4096
    python profiling/bench_decode_graph.py --sweep --out results/decode_graph.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from bench_mixers import RMSNorm, SwiGLU, apply_rope, build_rope_cache  # noqa: E402


class StaticGQABlock(nn.Module):
    """GQA block with a pre-allocated KV cache written in place.

    torch.cat on the cache (as in the eager harness) allocates every step,
    which cannot be captured. Here the cache lives at a fixed address and the
    step writes into a fixed slot.
    """

    def __init__(self, dim, n_heads, n_kv_heads, ffn_hidden):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.norm1 = RMSNorm(dim)
        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_hidden)

    def forward(self, x, cache_k, cache_v, slot: int, cos, sin):
        B, T, _ = x.shape  # T == 1 in decode
        h = self.norm1(x)
        q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos[slot : slot + 1], sin[slot : slot + 1])
        k = apply_rope(k, cos[slot : slot + 1], sin[slot : slot + 1])

        # in-place cache write -- no allocation, static address
        cache_k[:, :, slot : slot + 1, :].copy_(k)
        cache_v[:, :, slot : slot + 1, :].copy_(v)

        ks = cache_k[:, :, : slot + 1, :]
        vs = cache_v[:, :, : slot + 1, :]
        if self.n_rep > 1:
            ks = ks.repeat_interleave(self.n_rep, dim=1)
            vs = vs.repeat_interleave(self.n_rep, dim=1)

        y = F.scaled_dot_product_attention(q, ks, vs, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        x = x + self.wo(y)
        return x + self.ffn(self.norm2(x))


class StaticStack(nn.Module):
    def __init__(self, dim, layers, n_heads, n_kv_heads, ffn_hidden, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            [StaticGQABlock(dim, n_heads, n_kv_heads, ffn_hidden) for _ in range(layers)]
        )
        self.norm_f = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.embed.weight

    def decode_step(self, tok, caches, slot, cos, sin):
        x = self.embed(tok)
        for blk, (ck, cv) in zip(self.blocks, caches):
            x = blk(x, ck, cv, slot, cos, sin)
        return self.head(self.norm_f(x))


@dataclass
class Row:
    d_model: int
    layers: int
    ctx: int
    mode: str
    ms_per_token: float
    tok_per_sec: float
    ms_per_layer: float
    peak_vram_gb: float
    note: str = ""


def time_fn(fn, warmup: int, iters: int, inner: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    times.sort()
    return times[len(times) // 2] / inner


def run(d_model, layers, ctx, vocab, device, warmup, iters, inner) -> list[Row]:
    n_heads = max(d_model // 64, 1)
    n_kv_heads = max(n_heads // 4, 1)
    ffn_hidden = int(d_model * 8 / 3 / 64) * 64
    head_dim = d_model // n_heads

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = StaticStack(d_model, layers, n_heads, n_kv_heads, ffn_hidden, vocab)
    model = model.to(device=device, dtype=torch.bfloat16).eval()

    max_len = ctx + 1
    caches = [
        (
            torch.zeros(1, n_kv_heads, max_len, head_dim, device=device, dtype=torch.bfloat16),
            torch.zeros(1, n_kv_heads, max_len, head_dim, device=device, dtype=torch.bfloat16),
        )
        for _ in range(layers)
    ]
    for ck, cv in caches:
        ck.normal_()
        cv.normal_()

    cos, sin = build_rope_cache(max_len + 8, head_dim, device)
    cos, sin = cos.to(torch.float32), sin.to(torch.float32)
    tok = torch.randint(0, vocab, (1, 1), device=device)
    slot = ctx  # fixed steady-state position

    rows: list[Row] = []

    with torch.no_grad():
        # ---------- eager ----------
        def eager():
            for _ in range(inner):
                model.decode_step(tok, caches, slot, cos, sin)

        ms = time_fn(eager, warmup, iters, inner)
        rows.append(
            Row(d_model, layers, ctx, "eager", ms, 1000.0 / ms, ms / layers,
                torch.cuda.max_memory_allocated() / 1024**3)
        )

        # ---------- cuda graph ----------
        note = ""
        try:
            # required: warm up on a side stream before capture
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    model.decode_step(tok, caches, slot, cos, sin)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                model.decode_step(tok, caches, slot, cos, sin)

            def graphed():
                for _ in range(inner):
                    graph.replay()

            ms_g = time_fn(graphed, warmup, iters, inner)
            rows.append(
                Row(d_model, layers, ctx, "cuda_graph", ms_g, 1000.0 / ms_g, ms_g / layers,
                    torch.cuda.max_memory_allocated() / 1024**3)
            )
        except Exception as exc:  # noqa: BLE001
            note = f"{type(exc).__name__}: {exc}"[:160]
            rows.append(Row(d_model, layers, ctx, "cuda_graph", float("nan"), 0.0,
                            float("nan"), 0.0, note))

    del model, caches
    torch.cuda.empty_cache()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d-model", type=int, default=640)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--sweep", action="store_true", help="d384/L12 and d640/L16 at 2K/4K/8K")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--inner", type=int, default=32, help="decode steps per timed run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--append", action="store_true",
                    help="append rows to --out after verifying the existing CSV schema")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA device")
        return 1
    device = torch.device("cuda")

    configs = (
        [(384, 12, c) for c in (2048, 4096, 8192)]
        + [(640, 16, c) for c in (2048, 4096, 8192)]
        if args.sweep
        else [(args.d_model, args.layers, args.ctx)]
    )

    all_rows: list[Row] = []
    print(f"{'shape':<18}{'ctx':>6}{'mode':>12}{'ms/tok':>10}{'tok/s':>9}{'ms/layer':>10}{'speedup':>9}")
    print("-" * 74)
    for d_model, layers, ctx in configs:
        rows = run(d_model, layers, ctx, args.vocab, device, args.warmup, args.iters, args.inner)
        base = rows[0].ms_per_token
        for r in rows:
            speed = "" if r.mode == "eager" else (
                f"{base / r.ms_per_token:.2f}x" if r.ms_per_token == r.ms_per_token else "FAILED"
            )
            if r.ms_per_token != r.ms_per_token:  # NaN
                print(f"{'d'+str(d_model)+' L'+str(layers):<18}{ctx:>6}{r.mode:>12}{'--':>10}{'--':>9}{'--':>10}{speed:>9}")
                print(f"    {r.note}")
            else:
                print(
                    f"{'d'+str(d_model)+' L'+str(layers):<18}{ctx:>6}{r.mode:>12}"
                    f"{r.ms_per_token:>10.3f}{r.tok_per_sec:>9.0f}{r.ms_per_layer:>10.3f}{speed:>9}"
                )
        all_rows.extend(rows)

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(asdict(all_rows[0]).keys())
        append = args.append and path.exists()
        if append:
            with path.open("r", newline="", encoding="utf-8") as fh:
                existing = csv.reader(fh)
                header = next(existing, None)
            if header != fieldnames:
                raise RuntimeError(f"cannot append: schema mismatch in {path}")
        with path.open("a" if append else "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            if not append:
                w.writeheader()
            for r in all_rows:
                w.writerow(asdict(r))
        action = "appended" if append else "wrote"
        print(f"\n{action} {len(all_rows)} rows -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
