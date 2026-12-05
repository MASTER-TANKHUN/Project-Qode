"""PQode1 chat format: ChatML + visible thinking + tool calls, with the loss mask.

One conversation is one row segment:

    <|bos|>
    <|im_start|>system\\n{system}\\neffort: {low|medium|high|auto}<|im_end|>\\n
    <|im_start|>user\\n{text}<|im_end|>\\n
    <|im_start|>assistant\\n<think>{reasoning}</think>{answer}<|im_end|>\\n
    <|im_start|>assistant\\n<|tool_call|>{"name": ..., "arguments": {...}}<|im_end|>\\n
    <|im_start|>tool\\n<|tool_result|>{result text}<|im_end|>\\n
    ...
    <|eos|>

``<think>`` and ``</think>`` are the reserved specials 15 and 16 (``<|reserved_0|>``/``<|reserved_1|>``),
so they cost one token each and cannot be produced by ordinary text. The web UI renders them as a live
"thinking" panel that folds when ``</think>`` arrives. Reasoning is written in English; the answer is in
the user's language. With effort ``low`` the think block may be empty (``<think></think>``) or absent.

Loss mask (1 = trained): everything the assistant writes -- think block, answer, tool-call JSON -- and
its closing ``<|im_end|>``. System, user and tool-result turns are context only. The final ``<|eos|>``
is supervised too, so the model learns to stop (the p138m HumanEval lesson: an unsupervised end token
gives a model that never stops).
"""

from __future__ import annotations

import json
from typing import Any

BOS, EOS = 1, 2
IM_START, IM_END = 11, 12
TOOL_CALL, TOOL_RESULT = 13, 14
THINK_START, THINK_END = 15, 16          # <|reserved_0|>, <|reserved_1|>
EFFORTS = ("low", "medium", "high", "auto")
DISPLAY = {THINK_START: "<think>", THINK_END: "</think>", TOOL_CALL: "<tool_call>", TOOL_RESULT: "<tool_result>"}


def _text(tok, s: str) -> list[int]:
    return list(tok.encode(s)) if s else []


def encode_conversation(tok, messages: list[dict[str, Any]], *, system: str | None = None,
                        effort: str = "auto") -> tuple[list[int], list[int]]:
    """``messages``: dicts with ``role`` in user/assistant/tool and ``content``; an assistant turn may
    also carry ``thinking`` (str) and ``tool_call`` ({"name", "arguments"}). Returns (ids, loss_mask)."""
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {EFFORTS}")
    ids, mask = [BOS], [0]

    def add(tokens: list[int], learn: int) -> None:
        ids.extend(tokens)
        mask.extend([learn] * len(tokens))

    sys_text = (system + "\n" if system else "") + f"effort: {effort}"
    add([IM_START, *_text(tok, f"system\n{sys_text}"), IM_END, *_text(tok, "\n")], 0)
    for m in messages:
        role = m["role"]
        if role not in ("user", "assistant", "tool"):
            raise ValueError(f"unknown role {role!r}")
        add([IM_START, *_text(tok, f"{role}\n")], 0)
        if role == "assistant":
            body: list[int] = []
            if m.get("thinking") is not None:
                body += [THINK_START, *_text(tok, m["thinking"]), THINK_END]
            if m.get("tool_call") is not None:
                body += [TOOL_CALL, *_text(tok, json.dumps(m["tool_call"], ensure_ascii=False))]
            body += _text(tok, m.get("content") or "")
            add(body + [IM_END], 1)
            add(_text(tok, "\n"), 0)
        elif role == "tool":
            add([TOOL_RESULT, *_text(tok, m.get("content") or ""), IM_END, *_text(tok, "\n")], 0)
        else:
            add([*_text(tok, m.get("content") or ""), IM_END, *_text(tok, "\n")], 0)
    add([EOS], 1)
    return ids, mask


def generation_prompt(tok, messages: list[dict[str, Any]], *, system: str | None = None,
                      effort: str = "auto", think: bool | None = None) -> list[int]:
    """Prompt ids ending in ``<|im_start|>assistant\\n`` (plus ``<think>`` when thinking is forced)."""
    ids, _ = encode_conversation(tok, messages, system=system, effort=effort)
    ids = ids[:-1]                                   # drop the EOS
    ids += [IM_START, *_text(tok, "assistant\n")]
    if think:
        ids.append(THINK_START)
    return ids


def render_for_display(tok, ids: list[int]) -> str:
    """Decode with the specials spelled as the web UI expects."""
    out, run = [], []
    for i in ids:
        if i in DISPLAY or i in (IM_START, IM_END, BOS, EOS):
            if run:
                out.append(tok.decode(run))
                run = []
            out.append(DISPLAY.get(i, ""))
        else:
            run.append(i)
    if run:
        out.append(tok.decode(run))
    return "".join(out)
