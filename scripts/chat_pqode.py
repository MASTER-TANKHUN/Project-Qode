#!/usr/bin/env python3
"""Interactive terminal for the promoted L-Mod and C-QTok checkpoints.

The terminal uses the model's exact KV-cache path.  C-QTok prompts are framed
like its grounded-v7 rows (``IM_START + [U] + IM_END``), so the anchored local
layers retain the current instruction during decoding.  L-Mod uses a plain
``User:/Assistant:`` continuation prompt because it was not trained on the
grounded-v7 overlay.

Examples (from the repository root)::

    python scripts/chat_pqode.py --model c_qtok
    python scripts/chat_pqode.py --model l_mod
    python scripts/chat_pqode.py --model c_qtok --temperature 0.8 --top-p 0.9
    python scripts/chat_pqode.py --model c_qtok --once "Write a Python function"

These are base-pretrained 40M/50M research checkpoints, not instruction-tuned
chat models.  This program makes their continuation interface usable; it does
not add capabilities or silently run an external teacher/model.
"""

from __future__ import annotations

import argparse
import codecs
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_benchmarks import load_pqode, resolve_checkpoint  # noqa: E402


DEFAULT_CHECKPOINTS = {
    "l_mod": REPO
    / "results/m2_2arm_40m/runs/l_mod/checkpoints/step_000004226",
    "c_qtok": REPO
    / (
        "results/m2_2arm_40m/runs/c_qtok_nokd_mb4_6000_retry1/"
        "checkpoints/step_000006000"
    ),
    # p138m after ChatML SFT (scripts/build_sft_shards.py). Non-commercial:
    # its SFT mix includes cc-by-nc-4.0 WangchanThaiInstruct rows.
    "p138m_sft": Path("D:/PQode/M2Data/work/p138m_sft/checkpoints/step_000000919"),
}

MODEL_ALIASES = {
    "c_qtok": "c_qtok",
    "c-qtok": "c_qtok",
    "coqtok": "c_qtok",
    "qode": "c_qtok",
    "pqode": "c_qtok",
    "l_mod": "l_mod",
    "l-mod": "l_mod",
    "legacy": "l_mod",
    "p138m_sft": "p138m_sft",
    "p138m": "p138m_sft",
    "sft": "p138m_sft",
}


@dataclass(frozen=True)
class Turn:
    user: str
    assistant: str


@dataclass(frozen=True)
class Completion:
    text: str
    generated_ids: tuple[int, ...]
    prompt_tokens: int
    elapsed_seconds: float
    stop_reason: str
    cache_bytes: int

    @property
    def tokens_per_second(self) -> float:
        if self.elapsed_seconds <= 0:
            return 0.0
        return len(self.generated_ids) / self.elapsed_seconds


def _special_id(tokenizer: Any, spelling: str) -> int | None:
    mapping = getattr(tokenizer, "special_tokens", None)
    if isinstance(mapping, dict) and spelling in mapping:
        return int(mapping[spelling])
    attribute = {
        "<|bos|>": "bos_id",
        "<|eos|>": "eos_id",
        "<|pad|>": "pad_id",
    }.get(spelling)
    value = getattr(tokenizer, attribute, None) if attribute else None
    return int(value) if value is not None else None


def _encode(adapter: Any, text: str) -> list[int]:
    return [int(token) for token in adapter.encode(text)]


def _decode(adapter: Any, ids: Sequence[int]) -> str:
    try:
        return str(adapter.tokenizer.decode(list(ids)))
    except TypeError:
        return str(adapter.tokenizer.decode(tuple(ids)))


def _bounded_current_block(
    adapter: Any,
    *,
    model_key: str,
    template: str,
    user: str,
    system: str | None,
    budget: int,
) -> list[int]:
    """Build the current turn without ever truncating away C-QTok's anchors."""
    if budget <= 0:
        raise ValueError("prompt budget must be positive")

    if template == "completion":
        payload = _encode(adapter, user)
        return payload[-budget:]

    if template == "pqr":
        start = getattr(adapter.model.cfg, "anchor_start_token_id", None)
        end = getattr(adapter.model.cfg, "anchor_end_token_id", None)
        if start is None:
            start = _special_id(adapter.tokenizer, "<|im_start|>")
        if end is None:
            end = _special_id(adapter.tokenizer, "<|im_end|>")
        if start is None or end is None:
            raise RuntimeError("PQR prompt framing needs im_start/im_end token ids")
        instruction = user if not system else f"{system}\n\n{user}"
        prefix = [int(start), *_encode(adapter, "[U] ")]
        suffix = [int(end), *_encode(adapter, "\n\n")]
        payload = _encode(adapter, instruction)
    elif template == "chatml":
        im_start = _special_id(adapter.tokenizer, "<|im_start|>")
        im_end = _special_id(adapter.tokenizer, "<|im_end|>")
        prefix = []
        if system:
            prefix = [im_start, *_encode(adapter, f"system\n{system}"), im_end, *_encode(adapter, "\n")]
        prefix += [im_start, *_encode(adapter, "user\n")]
        suffix = [im_end, *_encode(adapter, "\n"), im_start, *_encode(adapter, "assistant\n")]
        payload = _encode(adapter, user)
    elif template == "chat":
        system_prefix = f"System: {system}\n" if system else ""
        prefix = _encode(adapter, f"{system_prefix}User: ")
        suffix = _encode(adapter, "\nAssistant:")
        payload = _encode(adapter, user)
    else:  # pragma: no cover - argparse prevents this
        raise ValueError(f"unknown template {template!r}")

    fixed = len(prefix) + len(suffix)
    if fixed >= budget:
        raise ValueError(
            f"context is too small for the {template} prompt framing "
            f"({fixed} fixed tokens, budget {budget})"
        )
    # Keep the most recent part of an overlong request.  Crucially, prefix and
    # suffix stay intact, so C-QTok never sees a stranded im_end token after
    # left truncation.
    payload = payload[-(budget - fixed) :]
    return [*prefix, *payload, *suffix]


def _history_block(adapter: Any, turn: Turn, template: str) -> list[int]:
    if template == "pqr":
        start = getattr(adapter.model.cfg, "anchor_start_token_id", None)
        end = getattr(adapter.model.cfg, "anchor_end_token_id", None)
        if start is None:
            start = _special_id(adapter.tokenizer, "<|im_start|>")
        if end is None:
            end = _special_id(adapter.tokenizer, "<|im_end|>")
        assert start is not None and end is not None
        return [
            int(start),
            *_encode(adapter, f"[U] {turn.user}"),
            int(end),
            *_encode(adapter, f"\n\n{turn.assistant}\n\n"),
        ]
    if template == "chatml":
        im_start = _special_id(adapter.tokenizer, "<|im_start|>")
        im_end = _special_id(adapter.tokenizer, "<|im_end|>")
        return [
            im_start, *_encode(adapter, f"user\n{turn.user}"), im_end, *_encode(adapter, "\n"),
            im_start, *_encode(adapter, f"assistant\n{turn.assistant}"), im_end, *_encode(adapter, "\n"),
        ]
    if template == "chat":
        return _encode(
            adapter,
            f"User: {turn.user}\nAssistant: {turn.assistant}\n\n",
        )
    return []


def build_prompt_ids(
    adapter: Any,
    *,
    model_key: str,
    template: str,
    history: Sequence[Turn],
    user: str,
    system: str | None,
    max_prompt_tokens: int,
) -> list[int]:
    """Keep complete recent turns and reserve an intact current instruction."""
    bos = _special_id(adapter.tokenizer, "<|bos|>")
    bos_ids = [bos] if bos is not None else []
    available = max_prompt_tokens - len(bos_ids)
    if available <= 0:
        raise ValueError("no room remains after BOS")

    current = _bounded_current_block(
        adapter,
        model_key=model_key,
        template=template,
        user=user,
        system=system,
        budget=available,
    )
    remaining = available - len(current)

    selected: list[list[int]] = []
    if template != "completion":
        for turn in reversed(history):
            block = _history_block(adapter, turn, template)
            if len(block) > remaining:
                break
            selected.append(block)
            remaining -= len(block)
    selected.reverse()
    return [*bos_ids, *(token for block in selected for token in block), *current]


def _apply_repetition_penalty(
    scores: torch.Tensor, token_ids: Sequence[int], penalty: float
) -> torch.Tensor:
    if penalty == 1.0 or not token_ids:
        return scores
    unique = torch.tensor(
        sorted(set(int(token) for token in token_ids)),
        dtype=torch.long,
        device=scores.device,
    )
    values = scores.index_select(0, unique)
    values = torch.where(values < 0, values * penalty, values / penalty)
    scores = scores.clone()
    scores.index_copy_(0, unique, values)
    return scores


def _pick_token(
    logits: torch.Tensor,
    *,
    generated: Sequence[int],
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
) -> int:
    scores = _apply_repetition_penalty(logits.float(), generated, repetition_penalty)
    if temperature <= 0:
        return int(scores.argmax().item())

    scores = scores / temperature
    if top_k > 0:
        k = min(top_k, scores.numel())
        cutoff = torch.topk(scores, k).values[-1]
        scores = scores.masked_fill(scores < cutoff, float("-inf"))
    if top_p < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True)
        sorted_probs = torch.softmax(sorted_scores, dim=-1)
        remove = torch.cumsum(sorted_probs, dim=-1) - sorted_probs > top_p
        sorted_scores = sorted_scores.masked_fill(remove, float("-inf"))
        filtered = torch.full_like(scores, float("-inf"))
        filtered.scatter_(0, sorted_indices, sorted_scores)
        scores = filtered
    return int(torch.multinomial(torch.softmax(scores, dim=-1), 1).item())


class _TokenStream:
    """UTF-8-safe streaming for the tiktoken-backed project tokenizers."""

    def __init__(self, adapter: Any, enabled: bool) -> None:
        self.adapter = adapter
        self.enabled = enabled
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def write(self, token: int) -> None:
        if not self.enabled:
            return
        encoding = getattr(self.adapter.tokenizer, "encoding", None)
        if encoding is None:
            return
        piece = encoding.decode_single_token_bytes(int(token))
        print(self.decoder.decode(piece, final=False), end="", flush=True)

    def finish(self) -> None:
        if self.enabled:
            tail = self.decoder.decode(b"", final=True)
            if tail:
                print(tail, end="", flush=True)


def _cache_bytes(cache: Any) -> int:
    value = getattr(cache, "bytes", None)
    if callable(value):
        return int(value())
    if value is not None:
        return int(value)
    value = getattr(cache, "nbytes", None)
    if callable(value):
        return int(value())
    if value is not None:
        return int(value)
    return 0


@torch.inference_mode()
def complete(
    adapter: Any,
    prompt_ids: Sequence[int],
    *,
    template: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    stream: bool,
) -> Completion:
    cache = adapter.new_kv_cache()
    tensor = torch.tensor([list(prompt_ids)], dtype=torch.long, device=adapter.device)
    if tensor.shape[1] > adapter.max_context:
        raise ValueError("prompt exceeds the model's native context")

    if str(adapter.device).startswith("cuda"):
        torch.cuda.synchronize()
    started = time.perf_counter()
    logits = adapter.cached_logits(tensor, cache)[0, -1]

    eos = _special_id(adapter.tokenizer, "<|eos|>")
    stop_ids = {token for token in (eos,) if token is not None}
    if template in ("pqr", "chatml"):
        # A new/closed instruction segment means this completion has crossed
        # into framing rather than continuing the answer.
        for spelling in ("<|im_start|>", "<|im_end|>"):
            token = _special_id(adapter.tokenizer, spelling)
            if token is not None:
                stop_ids.add(token)

    output: list[int] = []
    stop_reason = "max_new_tokens"
    printer = _TokenStream(adapter, stream)
    for index in range(max_new_tokens):
        token = _pick_token(
            logits,
            generated=output,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )
        if token in stop_ids:
            stop_reason = "stop_token"
            break
        output.append(token)
        printer.write(token)
        if index + 1 == max_new_tokens:
            break
        token_tensor = torch.tensor([[token]], dtype=torch.long, device=adapter.device)
        logits = adapter.cached_logits(token_tensor, cache)[0, -1]
    printer.finish()
    if str(adapter.device).startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return Completion(
        text=_decode(adapter, output),
        generated_ids=tuple(output),
        prompt_tokens=len(prompt_ids),
        elapsed_seconds=elapsed,
        stop_reason=stop_reason,
        cache_bytes=_cache_bytes(cache),
    )


def _format_bytes(value: int) -> str:
    if value <= 0:
        return "unknown"
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if amount < 1024.0 or unit == "GiB":
            return f"{amount:.2f} {unit}"
        amount /= 1024.0
    return f"{amount:.2f} GiB"


def _print_help() -> None:
    print(
        "Commands:\n"
        "  /help   show this help\n"
        "  /reset  clear conversation history\n"
        "  /stats  show statistics for the last answer\n"
        "  /exit   close the model\n"
        "\n"
        "Tip: these checkpoints are base models. Ask for a direct completion,\n"
        "especially code, rather than expecting polished assistant behaviour."
    )


def _print_stats(result: Completion | None) -> None:
    if result is None:
        print("No answer has been generated yet.")
        return
    print(
        f"prompt={result.prompt_tokens} tokens | generated={len(result.generated_ids)} "
        f"tokens | {result.tokens_per_second:.2f} tok/s | "
        f"elapsed={result.elapsed_seconds:.2f}s | stop={result.stop_reason} | "
        f"KV={_format_bytes(result.cache_bytes)}"
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="c_qtok",
        help="c_qtok (default) or l_mod; aliases coqtok/qode/legacy are accepted",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="override the promoted checkpoint path",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto (default), cuda, or cpu",
    )
    parser.add_argument(
        "--template",
        choices=("auto", "pqr", "chatml", "chat", "completion"),
        default="auto",
        help="auto uses grounded [U] framing for C-QTok and User/Assistant for L-Mod",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 is deterministic greedy; try 0.7-0.9 for sampling",
    )
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--system", default=None)
    parser.add_argument("--no-history", action="store_true")
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--once", default=None, help="generate once and exit")
    args = parser.parse_args(argv)

    key = MODEL_ALIASES.get(str(args.model).lower())
    if key is None:
        parser.error("--model must be c_qtok/coqtok/qode, l_mod/legacy, or p138m_sft/sft")
    args.model = key
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.temperature < 0:
        parser.error("--temperature cannot be negative")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    if args.top_k < 0:
        parser.error("--top-k cannot be negative")
    if args.repetition_penalty < 1.0:
        parser.error("--repetition-penalty must be >= 1.0")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is false")
    torch.manual_seed(args.seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    checkpoint = resolve_checkpoint(args.checkpoint or DEFAULT_CHECKPOINTS[args.model])
    template = args.template
    if template == "auto":
        template = {"c_qtok": "pqr", "p138m_sft": "chatml"}.get(args.model, "chat")

    print(f"Loading {args.model} from {checkpoint} ...", flush=True)
    adapter = load_pqode(checkpoint, device)
    parameter_count = sum(parameter.numel() for parameter in adapter.model.parameters())
    if args.max_new_tokens >= adapter.max_context:
        raise SystemExit(
            f"--max-new-tokens {args.max_new_tokens} must be smaller than "
            f"native context {adapter.max_context}"
        )
    max_prompt = adapter.max_context - args.max_new_tokens
    print(
        f"Ready: {parameter_count / 1e6:.2f}M parameters | device={device} | "
        f"native context={adapter.max_context} | KV cache=ON | template={template}"
    )
    if args.model == "c_qtok":
        print("C-QTok mode anchors the latest [U] instruction with token ids 11/12.")
    print("Type /help for commands. This is a base model, not chat-SFT.\n")

    history: list[Turn] = []
    last: Completion | None = None

    def run_one(user: str) -> Completion:
        prompt_ids = build_prompt_ids(
            adapter,
            model_key=args.model,
            template=template,
            history=() if args.no_history else history,
            user=user,
            system=args.system,
            max_prompt_tokens=max_prompt,
        )
        print("Qode> ", end="", flush=True)
        result = complete(
            adapter,
            prompt_ids,
            template=template,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            stream=not args.no_stream,
        )
        if args.no_stream:
            print(result.text, end="")
        print()
        _print_stats(result)
        if not args.no_history:
            history.append(Turn(user=user, assistant=result.text))
        return result

    if args.once is not None:
        run_one(args.once)
        return 0

    while True:
        try:
            user = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nClosed.")
            return 0
        if not user:
            continue
        command = user.lower()
        if command in {"/exit", "/quit", "/q"}:
            print("Closed.")
            return 0
        if command == "/help":
            _print_help()
            continue
        if command == "/reset":
            history.clear()
            print("Conversation history cleared.")
            continue
        if command == "/stats":
            _print_stats(last)
            continue
        try:
            last = run_one(user)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(
                "CUDA out of memory. Close another GPU job (for example the benchmark) "
                "and try again, or restart with --device cpu."
            )


if __name__ == "__main__":
    raise SystemExit(main())
