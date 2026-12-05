"""CoQTok-v7 prompt-lookup-first speculative drafting reference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch


def prompt_lookup_draft(
    token_ids: Sequence[int],
    *,
    ngram_size: int = 3,
    max_draft_tokens: int = 6,
) -> tuple[int, ...]:
    """Copy after the latest earlier occurrence of the prompt suffix n-gram."""
    tokens = tuple(int(token) for token in token_ids)
    if ngram_size <= 0 or max_draft_tokens <= 0:
        raise ValueError("ngram_size and max_draft_tokens must be positive")
    if len(tokens) <= ngram_size:
        return ()
    needle = tokens[-ngram_size:]
    # Latest match tends to be the most locally relevant. The match itself must
    # end before the live suffix starts, and it must have at least one follower.
    for start in range(len(tokens) - ngram_size - 1, -1, -1):
        if tokens[start : start + ngram_size] != needle:
            continue
        follower = start + ngram_size
        available = min(max_draft_tokens, len(tokens) - follower)
        if available > 0:
            return tokens[follower : follower + available]
    return ()


@dataclass(frozen=True)
class Draft:
    token_ids: tuple[int, ...]
    source: Literal["prompt_lookup", "mtp"]
    ngram_size: int | None = None


@torch.no_grad()
def hybrid_draft(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    ngram_size: int = 3,
    max_draft_tokens: int = 6,
) -> Draft:
    """Use prompt lookup as the floor; MTP only fills lookup silence."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("reference hybrid_draft currently requires batch size 1")
    lookup = prompt_lookup_draft(
        input_ids[0].tolist(),
        ngram_size=ngram_size,
        max_draft_tokens=max_draft_tokens,
    )
    if lookup:
        return Draft(lookup, "prompt_lookup", ngram_size)
    if not getattr(model, "mtp_modules", None):
        return Draft((), "mtp")
    # mtp_draft includes the ordinary NTP t+1 token. Limit the returned chain
    # to the serving draft budget, independent of the training depth.
    drafted = model.mtp_draft(
        input_ids,
        max_additional_tokens=max(0, max_draft_tokens - 1),
    )[0, :max_draft_tokens]
    return Draft(tuple(int(token) for token in drafted.tolist()), "mtp")


@dataclass(frozen=True)
class VerificationResult:
    accepted: tuple[int, ...]
    rejected_draft_token: int | None
    target_token: int | None
    all_accepted: bool


@torch.no_grad()
def verify_greedy_draft(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    draft: Sequence[int],
) -> VerificationResult:
    """Verify a draft in one target forward pass, accepting a consecutive prefix."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must be [1, non-empty sequence]")
    draft_ids = tuple(int(token) for token in draft)
    if not draft_ids:
        return VerificationResult((), None, None, True)
    draft_tensor = torch.tensor([draft_ids], dtype=torch.long, device=input_ids.device)
    combined = torch.cat((input_ids, draft_tensor), dim=1)
    logits = model(combined)["logits"]
    start = input_ids.shape[1] - 1
    greedy = logits[0, start : start + len(draft_ids)].argmax(-1).tolist()
    accepted: list[int] = []
    for proposed, target in zip(draft_ids, greedy):
        if proposed != int(target):
            return VerificationResult(
                tuple(accepted), proposed, int(target), False
            )
        accepted.append(proposed)
    return VerificationResult(tuple(accepted), None, None, True)
