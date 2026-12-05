#!/usr/bin/env python3
"""Generate pass@1 answers for all six local models under one protocol.

This command is resumable at individual-task granularity.  It never executes
model output; use the official EvalPlus, LiveCodeBench, and SWE-bench sandbox
stages after generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.code_benchmarks import postprocess, tasks  # noqa: E402
from scripts.run_benchmarks import load_hf, load_pqode, resolve_checkpoint  # noqa: E402

DEFAULT_OUTPUT = Path(r"D:\PQode\M2Data\code_benchmark_results")
BASELINE_ROOT = Path(r"D:\PQode\M2Data\baseline_models")
MODEL_PATHS = {
    "EleutherAI__pythia-160m": BASELINE_ROOT / "EleutherAI__pythia-160m",
    "EleutherAI__pythia-70m": BASELINE_ROOT / "EleutherAI__pythia-70m",
    "HuggingFaceTB__SmolLM2-135M": BASELINE_ROOT / "HuggingFaceTB__SmolLM2-135M",
    "roneneldan__TinyStories-33M": BASELINE_ROOT / "roneneldan__TinyStories-33M",
    "l_mod": REPO / "results/m2_2arm_40m/runs/l_mod/checkpoints/step_000004226",
    "c_qtok": REPO / "results/m2_2arm_40m/runs/c_qtok_nokd_mb4_6000_retry1/checkpoints/step_000006000",
}
BENCHMARKS = ("humaneval_plus", "mbpp_plus", "livecodebench_v6", "swebench_verified")
MAX_NEW = {
    "humaneval_plus": 512,
    "mbpp_plus": 512,
    "livecodebench_v6": 768,
    # Matches the official SWE-bench local run_llama.py generation budget.
    "swebench_verified": 200,
}


def utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode(adapter: Any, ids: list[int]) -> str:
    try:
        return adapter.tokenizer.decode(ids, skip_special_tokens=True)
    except TypeError:
        return adapter.tokenizer.decode(ids)


def eos_ids(adapter: Any) -> set[int]:
    """EOS ids from the tokenizer and model config; QTok spells it eos_id, HF eos_token_id."""
    values: list[Any] = []
    for owner in (adapter.tokenizer, getattr(adapter.model, "config", None)):
        for name in ("eos_id", "eos_token_id"):
            value = getattr(owner, name, None)
            values.extend(value if isinstance(value, (list, tuple)) else [value])
    return {x for x in values if isinstance(x, int) and not isinstance(x, bool)}


def strip_terminal_stop(ids: list[int], stops: set[int]) -> list[int]:
    """Drop the final EOS so it is never decoded into the answer text."""
    return ids[:-1] if ids and ids[-1] in stops else ids


@torch.inference_mode()
def greedy(adapter: Any, prompt: str, max_new_tokens: int, device: str) -> tuple[str, dict[str, Any]]:
    all_prompt_ids = adapter.encode(prompt)
    # Always preserve room to generate.  Left truncation is explicit in the
    # receipt because some LCB/SWE statements exceed these 2K base models.
    room = max(1, min(max_new_tokens, adapter.max_context - 1))
    prompt_budget = adapter.max_context - room
    if len(all_prompt_ids) <= prompt_budget:
        kept = all_prompt_ids
    else:
        # Long LCB statements and especially BM25 repository contexts need
        # both the issue at the beginning and output contract/relevant code at
        # the end.  A deterministic head+tail pack is tokenizer-local but uses
        # the same 50:50 policy for every model.
        head = prompt_budget // 2
        kept = all_prompt_ids[:head] + all_prompt_ids[-(prompt_budget - head):]
    tensor = torch.tensor([kept], dtype=torch.long, device=device)
    generated: list[int] = []
    stops = eos_ids(adapter)
    is_hf = adapter.__class__.__name__ == "HFAdapter"
    if is_hf:
        pad = getattr(adapter.tokenizer, "pad_token_id", None)
        if pad is None:
            pad = next(iter(stops), 0)
        output = adapter.model.generate(
            tensor,
            attention_mask=torch.ones_like(tensor),
            do_sample=False,
            max_new_tokens=room,
            eos_token_id=list(stops) or None,
            pad_token_id=pad,
            use_cache=True,
        )
        generated = output[0, tensor.shape[1]:].tolist()
    else:
        cache = adapter.new_kv_cache()
        next_logits = adapter.cached_logits(tensor, cache)[0, -1]
        for _ in range(room):
            nxt = int(next_logits.argmax().item())
            generated.append(nxt)
            if nxt in stops:
                break
            next_logits = adapter.cached_logits(
                torch.tensor([[nxt]], dtype=torch.long, device=device), cache
            )
            next_logits = next_logits[0, -1]
    return decode(adapter, strip_terminal_stop(generated, stops)), {
        "prompt_tokens_original": len(all_prompt_ids),
        "prompt_tokens_used": len(kept),
        "prompt_left_truncated": len(kept) != len(all_prompt_ids),
        "generated_tokens": len(generated),
        "max_new_tokens": room,
    }


def load_model(name: str, device: str) -> Any:
    path = MODEL_PATHS[name]
    if name in {"l_mod", "c_qtok"}:
        return load_pqode(resolve_checkpoint(path), device)
    return load_hf(path, device)


def completed_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    done = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                done.add(str(json.loads(line)["task_id"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_PATHS), default=list(MODEL_PATHS))
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--receipt-name", default="generation_receipt.json")
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    run_receipt: dict[str, Any] = {
        "started_at": utcnow(),
        "status": "RUNNING",
        "protocol": "zero-shot/direct-completion; greedy; temperature=0; pass@1; model-native tokenizer",
        "device": args.device,
        "models": {},
    }
    receipt_path = args.output_root / args.receipt_name
    atomic_json(receipt_path, run_receipt)

    for model_name in args.models:
        print(f"[{utcnow()}] loading {model_name}", flush=True)
        adapter = load_model(model_name, args.device)
        model_record: dict[str, Any] = {
            "path": str(MODEL_PATHS[model_name].resolve()),
            "max_context": adapter.max_context,
            "benchmarks": {},
        }
        run_receipt["models"][model_name] = model_record
        for benchmark in args.benchmarks:
            output = args.output_root / model_name / f"{benchmark}.jsonl"
            output.parent.mkdir(parents=True, exist_ok=True)
            done = completed_ids(output)
            started = time.monotonic()
            produced = 0
            with output.open("a", encoding="utf-8", buffering=1) as handle:
                for index, task in enumerate(tasks(benchmark, args.limit), start=1):
                    if task.task_id in done:
                        continue
                    raw, stats = greedy(
                        adapter,
                        task.prompt,
                        args.max_new_tokens or MAX_NEW[benchmark],
                        args.device,
                    )
                    answer = postprocess(benchmark, task.prompt, raw)
                    record = {
                        "task_id": task.task_id,
                        "benchmark": benchmark,
                        "model": model_name,
                        "solution": answer,
                        "raw_generation": raw,
                        "generation": stats,
                        "metadata": task.metadata,
                    }
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    produced += 1
                    if produced == 1 or produced % 10 == 0:
                        elapsed = time.monotonic() - started
                        print(
                            f"  {benchmark} {index} generated ({produced / max(elapsed, 1e-9):.3f} task/s)",
                            flush=True,
                        )
            model_record["benchmarks"][benchmark] = {
                "path": str(output),
                "sha256": sha256(output),
                "rows": len(completed_ids(output)),
                "new_rows": produced,
                "elapsed_seconds": time.monotonic() - started,
            }
            atomic_json(receipt_path, run_receipt)
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    run_receipt["status"] = "COMPLETE"
    run_receipt["finished_at"] = utcnow()
    atomic_json(receipt_path, run_receipt)
    print(f"[{utcnow()}] complete: {receipt_path}", flush=True)


if __name__ == "__main__":
    main()
