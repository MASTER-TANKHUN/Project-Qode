#!/usr/bin/env python3
"""Validate cached-vs-reference decoding and measure both PQode arms.

This is a serving microbenchmark, not a quality benchmark.  It uses the same
greedy tokens for both paths, times decode separately from prefill, and writes
an auditable JSON receipt.  The uncached path remains the correctness oracle.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_benchmarks import load_pqode, resolve_checkpoint  # noqa: E402


DEFAULT_MODELS = {
    "l_mod": REPO / "results/m2_2arm_40m/runs/l_mod/checkpoints/step_000004226",
    "c_qtok": REPO / "results/m2_2arm_40m/runs/c_qtok_nokd_mb4_6000_retry1/checkpoints/step_000006000",
}


def sync(device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def elapsed(device: str, fn: Any) -> tuple[Any, float]:
    sync(device)
    started = time.perf_counter()
    result = fn()
    sync(device)
    return result, time.perf_counter() - started


def prompt_ids(adapter: Any, length: int) -> torch.Tensor:
    seed = adapter.encode(
        "# Implement a Python function carefully.\n"
        "def solve(values):\n    # preserve indentation and return the result\n"
    )
    if not seed:
        raise ValueError("benchmark prompt encoded to no tokens")
    ids = (seed * ((length + len(seed) - 1) // len(seed)))[:length]
    return torch.tensor([ids], dtype=torch.long, device=adapter.device)


@torch.inference_mode()
def validate_and_measure(adapter: Any, prompt_len: int, new_tokens: int) -> dict[str, Any]:
    model = adapter.model
    device = adapter.device
    prompt = prompt_ids(adapter, prompt_len)

    reference = model(prompt)["logits"][:, -1].float()
    cache = model.new_kv_cache()
    cached = model.forward_cached(prompt, cache)["logits"][:, -1].float()
    prefill_max_abs = float((reference - cached).abs().max().item())
    prefill_argmax_equal = bool(torch.equal(reference.argmax(-1), cached.argmax(-1)))

    # Warm both paths before timing.  A fresh cache is mandatory: caches are
    # mutable and reusing a warmup state would benchmark the wrong position.
    _ = model(prompt)["logits"][:, -1]
    warm_cache = model.new_kv_cache()
    _ = model.forward_cached(prompt, warm_cache)["logits"][:, -1]
    sync(device)

    def uncached_decode() -> tuple[list[int], torch.Tensor]:
        sequence = prompt.clone()
        tokens: list[int] = []
        last = torch.empty(0, device=prompt.device)
        for _ in range(new_tokens):
            last = model(sequence)["logits"][:, -1].float()
            token = last.argmax(-1, keepdim=True)
            tokens.append(int(token.item()))
            sequence = torch.cat((sequence, token), dim=1)
        return tokens, last

    def cached_decode() -> tuple[list[int], torch.Tensor, Any, float]:
        state = model.new_kv_cache()
        first, prefill_seconds = elapsed(
            device, lambda: model.forward_cached(prompt, state)["logits"][:, -1].float()
        )
        tokens: list[int] = []
        last = first
        for _ in range(new_tokens):
            token = last.argmax(-1, keepdim=True)
            tokens.append(int(token.item()))
            last = model.forward_cached(token, state)["logits"][:, -1].float()
        return tokens, last, state, prefill_seconds

    (reference_tokens, _), uncached_seconds = elapsed(device, uncached_decode)
    (cached_tokens, _, final_cache, prefill_seconds), cached_total_seconds = elapsed(
        device, cached_decode
    )
    cached_decode_seconds = max(0.0, cached_total_seconds - prefill_seconds)
    layer_details = []
    for index, state in enumerate(final_cache.layers):
        if state is None:
            continue
        layer_details.append(
            {
                "layer": index,
                "kind": state.kind,
                "stored_tokens": state.tokens,
                "bytes": state.bytes,
            }
        )
    return {
        "mixer": model.cfg.mixer,
        "prompt_tokens": prompt_len,
        "generated_tokens": new_tokens,
        "prefill_parity": {
            "argmax_equal": prefill_argmax_equal,
            "max_abs_logit_difference": prefill_max_abs,
        },
        "decode_parity": {
            "tokens_equal": reference_tokens == cached_tokens,
            "reference_tokens": reference_tokens,
            "cached_tokens": cached_tokens,
        },
        "timing": {
            "uncached_decode_seconds": uncached_seconds,
            "cached_prefill_seconds": prefill_seconds,
            "cached_decode_seconds": cached_decode_seconds,
            "uncached_tokens_per_second": new_tokens / uncached_seconds,
            "cached_tokens_per_second": (
                new_tokens / cached_decode_seconds if cached_decode_seconds else None
            ),
            "decode_speedup": (
                uncached_seconds / cached_decode_seconds if cached_decode_seconds else None
            ),
        },
        "cache": {
            "total_bytes": final_cache.bytes,
            "layers": layer_details,
        },
    }


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt-tokens", type=int, default=256)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--models", nargs="+", choices=tuple(DEFAULT_MODELS), default=list(DEFAULT_MODELS))
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "results/m2_benchmarks/kv_cache_validation.json",
    )
    args = parser.parse_args()
    if args.prompt_tokens <= 0 or args.new_tokens <= 0:
        raise ValueError("prompt-tokens and new-tokens must be positive")

    receipt: dict[str, Any] = {
        "schema": "PQodeKVCacheValidationV1",
        "device": args.device,
        "torch": torch.__version__,
        "models": {},
    }
    for name in args.models:
        checkpoint = resolve_checkpoint(DEFAULT_MODELS[name])
        print(f"loading {name}: {checkpoint}", flush=True)
        adapter = load_pqode(checkpoint, args.device)
        result = validate_and_measure(adapter, args.prompt_tokens, args.new_tokens)
        result["checkpoint"] = str(checkpoint)
        receipt["models"][name] = result
        print(
            f"{name}: parity={result['decode_parity']['tokens_equal']} "
            f"cached={result['timing']['cached_tokens_per_second']:.2f} tok/s "
            f"speedup={result['timing']['decode_speedup']:.2f}x",
            flush=True,
        )
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    receipt["all_decode_tokens_equal"] = all(
        row["decode_parity"]["tokens_equal"] for row in receipt["models"].values()
    )
    atomic_json(args.output, receipt)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

