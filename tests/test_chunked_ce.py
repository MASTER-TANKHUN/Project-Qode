"""Correctness + memory tests for chunked cross-entropy.

Plan §34 requires unit tests before expensive training. A loss function with a
hand-written backward is exactly the kind of code that silently produces
plausible-but-wrong gradients, so it is checked against the naive full-logit
implementation for loss value AND for both gradients.

Run:  python tests/test_chunked_ce.py
"""

from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.chunked_ce import chunked_cross_entropy, reference_cross_entropy  # noqa: E402


def _make(n, d, v, device, dtype, ignore_frac=0.0, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    hidden = (torch.randn(n, d, generator=g) * 0.02).to(device=device, dtype=dtype)
    weight = (torch.randn(v, d, generator=g) * 0.02).to(device=device, dtype=dtype)
    targets = torch.randint(0, v, (n,), generator=g).to(device)
    if ignore_frac:
        mask = torch.rand(n, generator=g).to(device) < ignore_frac
        targets = targets.masked_fill(mask, -100)
    return hidden, weight, targets


def _grads(fn, hidden, weight, *args, **kwargs):
    h = hidden.clone().requires_grad_(True)
    w = weight.clone().requires_grad_(True)
    loss = fn(h, w, *args, **kwargs)
    loss.backward()
    return loss.detach(), h.grad, w.grad


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"  {'PASS' if ok else 'FAIL':<5} {name:<52} {detail}")
    return ok


def main() -> int:
    if not torch.cuda.is_available():
        print("no CUDA device")
        return 1
    device = torch.device("cuda")
    results = []

    print("=" * 78)
    print("chunked cross-entropy")
    print("=" * 78)

    # ---- 1. fp32 exactness ------------------------------------------------
    print("\n[1] fp32, no ignore_index, no z-loss")
    for chunk in (128, 1024, 4096):
        hidden, weight, targets = _make(2048, 256, 4096, device, torch.float32)
        l_ref, gh_ref, gw_ref = _grads(reference_cross_entropy, hidden, weight, targets)
        l_chk, gh_chk, gw_chk = _grads(
            chunked_cross_entropy, hidden, weight, targets, chunk_size=chunk
        )
        dl = (l_ref - l_chk).abs().item()
        dh = (gh_ref - gh_chk).abs().max().item()
        dw = (gw_ref - gw_chk).abs().max().item()
        results.append(
            check(
                f"chunk={chunk:<5d} loss/dhidden/dweight match",
                dl < 1e-5 and dh < 1e-6 and dw < 1e-6,
                f"dloss={dl:.2e} dh={dh:.2e} dw={dw:.2e}",
            )
        )

    # ---- 2. chunk size must not change the answer -------------------------
    print("\n[2] chunk size invariance")
    hidden, weight, targets = _make(3000, 256, 4096, device, torch.float32, seed=7)
    losses = []
    for chunk in (17, 256, 1024, 3000, 8192):  # incl. non-divisor and oversized
        l, _, _ = _grads(chunked_cross_entropy, hidden, weight, targets, chunk_size=chunk)
        losses.append(l.item())
    spread = max(losses) - min(losses)
    results.append(
        check("loss identical across 5 chunk sizes", spread < 1e-5, f"spread={spread:.2e}")
    )

    # ---- 3. ignore_index --------------------------------------------------
    print("\n[3] ignore_index = -100 (30% masked)")
    hidden, weight, targets = _make(2048, 256, 4096, device, torch.float32, ignore_frac=0.3, seed=3)
    l_ref, gh_ref, gw_ref = _grads(reference_cross_entropy, hidden, weight, targets)
    l_chk, gh_chk, gw_chk = _grads(chunked_cross_entropy, hidden, weight, targets, chunk_size=512)
    dl = (l_ref - l_chk).abs().item()
    dh = (gh_ref - gh_chk).abs().max().item()
    dw = (gw_ref - gw_chk).abs().max().item()
    results.append(
        check("masked tokens excluded from loss and grad", dl < 1e-5 and dh < 1e-6 and dw < 1e-6,
              f"dloss={dl:.2e} dh={dh:.2e} dw={dw:.2e}")
    )
    ignored = (targets == -100)
    results.append(
        check("dhidden is exactly zero on ignored rows",
              gh_chk[ignored].abs().max().item() == 0.0)
    )

    # ---- 4. z-loss --------------------------------------------------------
    print("\n[4] z-loss (plan §9A.3 uses 1e-4)")
    hidden, weight, targets = _make(2048, 256, 4096, device, torch.float32, seed=11)
    for z in (1e-4, 1e-2):
        l_ref, gh_ref, gw_ref = _grads(
            reference_cross_entropy, hidden, weight, targets, z_loss_coeff=z
        )
        l_chk, gh_chk, gw_chk = _grads(
            chunked_cross_entropy, hidden, weight, targets, chunk_size=512, z_loss_coeff=z
        )
        dl = (l_ref - l_chk).abs().item()
        dh = (gh_ref - gh_chk).abs().max().item()
        dw = (gw_ref - gw_chk).abs().max().item()
        results.append(
            check(f"z={z:g} loss/dhidden/dweight match", dl < 1e-5 and dh < 1e-6 and dw < 1e-6,
                  f"dloss={dl:.2e} dh={dh:.2e} dw={dw:.2e}")
        )

    # ---- 5. bf16 (the dtype actually used in training) --------------------
    print("\n[5] bf16 hidden/weight")
    hidden, weight, targets = _make(2048, 640, 32768, device, torch.bfloat16, seed=5)
    l_ref, gh_ref, gw_ref = _grads(reference_cross_entropy, hidden, weight, targets)
    l_chk, gh_chk, gw_chk = _grads(chunked_cross_entropy, hidden, weight, targets, chunk_size=512)
    dl = (l_ref - l_chk).abs().item()
    rel_h = ((gh_ref - gh_chk).abs().max() / gh_ref.abs().max().clamp(min=1e-9)).item()
    rel_w = ((gw_ref - gw_chk).abs().max() / gw_ref.abs().max().clamp(min=1e-9)).item()
    results.append(
        check("bf16 loss matches", dl < 2e-3, f"dloss={dl:.2e}")
    )
    results.append(
        check("bf16 grads match within bf16 resolution", rel_h < 0.02 and rel_w < 0.02,
              f"rel_dh={rel_h:.2e} rel_dw={rel_w:.2e}")
    )

    # ---- 6. the actual point: peak memory ---------------------------------
    print("\n[6] peak memory, realistic training shape")
    n, d, v = 16384, 640, 32768   # the shape that spilled in the first benchmark
    print(f"      {n:,} tokens x {v:,} vocab, d_model={d}")

    def peak_of(fn, **kw):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        hidden, weight, targets = _make(n, d, v, device, torch.bfloat16, seed=1)
        base = torch.cuda.memory_allocated()
        h = hidden.clone().requires_grad_(True)
        w = weight.clone().requires_grad_(True)
        loss = fn(h, w, targets, **kw)
        loss.backward()
        peak = torch.cuda.max_memory_allocated() - base
        del hidden, weight, targets, h, w, loss
        torch.cuda.empty_cache()
        return peak / 1024**3

    p_ref = peak_of(reference_cross_entropy)
    print(f"      reference (full logits)      {p_ref:6.2f} GB")
    for chunk in (512, 1024, 2048, 4096):
        p = peak_of(chunked_cross_entropy, chunk_size=chunk)
        print(f"      chunked, chunk={chunk:<5d}       {p:6.2f} GB   ({p_ref / p:.1f}x less)")
        if chunk == 1024:
            results.append(check("chunk=1024 uses <1/3 the memory", p < p_ref / 3,
                                 f"{p:.2f} GB vs {p_ref:.2f} GB"))

    passed = sum(results)
    print("\n" + "=" * 78)
    print(f"  {passed}/{len(results)} checks passed")
    print("=" * 78)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
