"""Render instruction-style anneal documents as text, in the exact PQode1 chat layout.

The corpus builder packs *text*. A component that lists ``special_tokens`` in corpus_mix_v2.yaml
has those spellings encoded as real specials (``build_corpus_v2_shards.encode_batch``), so a
chat-style anneal document can be written as plain text here and still reach the model as the
same token layout ``train/chat_format.py`` uses for SFT:

    <|im_start|>system\\neffort: low<|im_end|>\\n
    <|im_start|>user\\n{question}<|im_end|>\\n
    <|im_start|>assistant\\n<|reserved_0|>{thinking}<|reserved_1|>{answer}<|im_end|>\\n

BOS/EOS are not written: the builder adds document boundaries. In pretraining every token is
trained, so there is no loss mask here; the point of the anneal rows is that the model has
already seen the chat layout, thinking tags and EOS behaviour before SFT starts.

``matches_chat_format`` checks a rendering against ``chat_format.encode_conversation`` token by
token. Run it on a sample whenever this file or chat_format.py changes.
"""

from __future__ import annotations

import json
from typing import Any

from train.chat_format import EFFORTS

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
TOOL_CALL, TOOL_RESULT = "<|tool_call|>", "<|tool_result|>"
THINK_START, THINK_END = "<|reserved_0|>", "<|reserved_1|>"

#: spellings a chat-style anneal component must list under ``special_tokens``
SPECIALS = (IM_START, IM_END, TOOL_CALL, TOOL_RESULT, THINK_START, THINK_END)


def render_chat(messages: list[dict[str, Any]], *, system: str | None = None,
                effort: str = "auto") -> str:
    """Same message dicts as ``chat_format.encode_conversation``; returns text with special spellings."""
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {EFFORTS}")
    sys_text = (system + "\n" if system else "") + f"effort: {effort}"
    parts = [f"{IM_START}system\n{sys_text}{IM_END}\n"]
    for m in messages:
        role = m["role"]
        if role == "assistant":
            body = ""
            if m.get("thinking") is not None:
                body += f"{THINK_START}{m['thinking']}{THINK_END}"
            if m.get("tool_call") is not None:
                body += TOOL_CALL + json.dumps(m["tool_call"], ensure_ascii=False)
            body += m.get("content") or ""
            parts.append(f"{IM_START}assistant\n{body}{IM_END}\n")
        elif role == "tool":
            parts.append(f"{IM_START}tool\n{TOOL_RESULT}{m.get('content') or ''}{IM_END}\n")
        elif role == "user":
            parts.append(f"{IM_START}user\n{m.get('content') or ''}{IM_END}\n")
        else:
            raise ValueError(f"unknown role {role!r}")
    return "".join(parts)


def render_qa_plain(question: str, answer: str, title: str | None = None) -> str:
    """The plain-document form, for rows that should not look like chat."""
    head = f"{title}\n\n" if title else ""
    return f"{head}Question:\n{question.strip()}\n\nAnswer:\n{answer.strip()}\n"


def contains_special_spelling(text: str) -> bool:
    """Source text that already contains a special spelling must be dropped or it would be
    encoded as a real control token inside user content."""
    return "<|" in text and any(s in text for s in SPECIALS)


def matches_chat_format(tok: Any, messages: list[dict[str, Any]], *, system: str | None = None,
                        effort: str = "auto") -> bool:
    """True when the rendered text encodes to exactly the SFT token layout (minus BOS/EOS).

    ``tok`` must be the tiktoken-backed QTok artifact (``train.tokenizer_qtok.load_qtok``).
    """
    from train.chat_format import BOS, EOS, encode_conversation

    expected, _ = encode_conversation(tok, messages, system=system, effort=effort)
    if expected[0] == BOS:
        expected = expected[1:]
    if expected and expected[-1] == EOS:
        expected = expected[:-1]
    text = render_chat(messages, system=system, effort=effort)
    got = tok.encoding.encode(text, allowed_special=set(SPECIALS), disallowed_special=())
    return list(got) == list(expected)
