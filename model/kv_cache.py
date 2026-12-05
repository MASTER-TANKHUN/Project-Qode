"""Inference KV-cache state shared by the Legacy/GQA and CoQTok/MLA arms.

The cache stores the representation native to each attention mechanism:

* GQA stores unrepeated, RoPE-applied K plus V (``n_kv_heads`` only).
* MLA stores normalized ``c_KV`` plus the shared, RoPE-applied ``k_R``.  It
  never expands historical tokens into per-head K/V tensors.

Local MLA layers retain ``recent sliding window UNION current instruction
anchor``.  Global layers retain the complete context.  Absolute positions are
stored explicitly because an anchored prefix and a recent window are not
contiguous; this is the RoPE discontinuity called out by Full-v7 §15.2.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LayerKVCache:
    """Cached tensors for one attention layer.

    Exactly one of ``(key, value)`` or ``(latent, rope)`` is populated.
    ``positions`` is shared by the batch; local retention uses the union of
    each batch member's anchor so rectangular tensors remain possible.
    """

    kind: str
    positions: torch.Tensor
    key: torch.Tensor | None = None
    value: torch.Tensor | None = None
    latent: torch.Tensor | None = None
    rope: torch.Tensor | None = None

    @property
    def tokens(self) -> int:
        return int(self.positions.numel())

    @property
    def bytes(self) -> int:
        tensors = (self.positions, self.key, self.value, self.latent, self.rope)
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in tensors
            if tensor is not None
        )

    def validate(self) -> None:
        if self.positions.ndim != 1 or self.positions.dtype != torch.long:
            raise ValueError("cached positions must be a 1D int64 tensor")
        if self.tokens > 1 and not bool(torch.all(self.positions[1:] > self.positions[:-1])):
            raise ValueError("cached positions must be strictly increasing")
        if self.kind == "gqa":
            if self.key is None or self.value is None or self.latent is not None or self.rope is not None:
                raise ValueError("GQA cache requires only key and value tensors")
            if self.key.shape != self.value.shape or self.key.shape[2] != self.tokens:
                raise ValueError("GQA key/value cache shapes do not match positions")
        elif self.kind == "mla":
            if self.latent is None or self.rope is None or self.key is not None or self.value is not None:
                raise ValueError("MLA cache requires only latent and rope tensors")
            if self.latent.shape[1] != self.tokens or self.rope.shape[1] != self.tokens:
                raise ValueError("MLA latent/RoPE cache shapes do not match positions")
        else:
            raise ValueError(f"unknown cache kind {self.kind!r}")


@dataclass(frozen=True)
class KVCacheStep:
    """Absolute positions and anchor state for one appended token chunk."""

    positions: torch.Tensor       # (Q,)
    anchor_start: torch.Tensor    # (B,Q), -1 when absent
    anchor_end: torch.Tensor      # (B,Q), -1 while open/absent


class PQodeKVCache:
    """Mutable, model-bound cache for autoregressive inference.

    The API assumes every batch member advances by the same number of tokens;
    padded/ragged continuous batching belongs in the serving scheduler rather
    than being guessed inside the model.  A cache is bound to one model object
    to prevent accidentally mixing L-Mod and C-QTok states.
    """

    def __init__(
        self,
        *,
        model_id: int,
        n_layers: int,
        max_context: int,
        sliding_window: int | None,
        anchor_start_token_id: int | None,
        anchor_end_token_id: int | None,
        anchor_max_tokens: int,
    ) -> None:
        if n_layers <= 0 or max_context <= 0:
            raise ValueError("n_layers and max_context must be positive")
        self.model_id = model_id
        self.max_context = max_context
        self.sliding_window = sliding_window
        self.anchor_start_token_id = anchor_start_token_id
        self.anchor_end_token_id = anchor_end_token_id
        self.anchor_max_tokens = anchor_max_tokens
        self.layers: list[LayerKVCache | None] = [None] * n_layers
        self.seen_tokens = 0
        self.batch_size: int | None = None
        self.device: torch.device | None = None
        self._anchor_start: torch.Tensor | None = None
        self._anchor_end: torch.Tensor | None = None

    def reset(self) -> None:
        self.layers = [None] * len(self.layers)
        self.seen_tokens = 0
        self.batch_size = None
        self.device = None
        self._anchor_start = None
        self._anchor_end = None

    @property
    def bytes(self) -> int:
        return sum(layer.bytes for layer in self.layers if layer is not None)

    @property
    def stored_tokens_per_layer(self) -> tuple[int, ...]:
        return tuple(0 if layer is None else layer.tokens for layer in self.layers)

    def _initialize_batch(self, input_ids: torch.Tensor) -> None:
        self.batch_size = int(input_ids.shape[0])
        self.device = input_ids.device
        self._anchor_start = torch.full(
            (self.batch_size,), -1, dtype=torch.long, device=input_ids.device
        )
        self._anchor_end = torch.full_like(self._anchor_start, -1)

    def begin_step(self, input_ids: torch.Tensor) -> KVCacheStep:
        """Validate and append one equally-sized chunk for the whole batch."""
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("cached input_ids must be non-empty with shape [batch, tokens]")
        if input_ids.dtype != torch.long:
            raise ValueError("cached input_ids must use torch.long token ids")
        if self.batch_size is None:
            self._initialize_batch(input_ids)
        if input_ids.shape[0] != self.batch_size:
            raise ValueError(
                f"cache batch size is {self.batch_size}, got {input_ids.shape[0]}"
            )
        if input_ids.device != self.device:
            raise ValueError(f"cache device is {self.device}, got {input_ids.device}")

        q_len = int(input_ids.shape[1])
        end = self.seen_tokens + q_len
        if end > self.max_context:
            raise ValueError(
                f"cached sequence length {end} exceeds model context {self.max_context}"
            )
        positions = torch.arange(
            self.seen_tokens, end, dtype=torch.long, device=input_ids.device
        )

        assert self._anchor_start is not None and self._anchor_end is not None
        current_start = self._anchor_start.clone()
        current_end = self._anchor_end.clone()
        starts: list[torch.Tensor] = []
        ends: list[torch.Tensor] = []
        if self.anchor_start_token_id is None:
            starts = [current_start] * q_len
            ends = [current_end] * q_len
        else:
            assert self.anchor_end_token_id is not None
            for offset, position in enumerate(positions):
                token = input_ids[:, offset]
                is_start = token == self.anchor_start_token_id
                current_start = torch.where(is_start, position, current_start)
                current_end = torch.where(
                    is_start, torch.full_like(current_end, -1), current_end
                )
                is_first_end = (
                    (token == self.anchor_end_token_id)
                    & (current_start >= 0)
                    & (current_end < 0)
                )
                current_end = torch.where(is_first_end, position, current_end)
                starts.append(current_start.clone())
                ends.append(current_end.clone())

        self._anchor_start = current_start
        self._anchor_end = current_end
        self.seen_tokens = end
        return KVCacheStep(
            positions=positions,
            anchor_start=torch.stack(starts, dim=1),
            anchor_end=torch.stack(ends, dim=1),
        )

    def attention_mask(
        self,
        key_positions: torch.Tensor,
        step: KVCacheStep,
        *,
        local: bool,
    ) -> torch.Tensor:
        """Return exact causal/global or causal/anchored-local permissions."""
        if key_positions.ndim != 1:
            raise ValueError("key_positions must be 1D")
        query = step.positions[:, None]
        key = key_positions[None, :]
        causal = key <= query
        if not local:
            assert self.batch_size is not None
            return causal[None, None].expand(self.batch_size, 1, -1, -1)
        if self.sliding_window is None:
            raise ValueError("a local cache mask requires sliding_window")

        recent = causal & ((query - key) < self.sliding_window)
        start = step.anchor_start[:, :, None]
        end = step.anchor_end[:, :, None]
        query_b = step.positions[None, :, None]
        effective_end = torch.where(end >= 0, end, query_b)
        capped_end = torch.minimum(
            effective_end,
            start + self.anchor_max_tokens - 1,
        )
        anchor = (
            (start >= 0)
            & (key_positions[None, None, :] >= start)
            & (key_positions[None, None, :] <= capped_end)
        )
        return (causal[None] & (recent[None] | anchor))[:, None]

    def retention_mask(self, key_positions: torch.Tensor, *, local: bool) -> torch.Tensor:
        """Keys needed by any member of the batch for the *next* query."""
        if not local:
            return torch.ones_like(key_positions, dtype=torch.bool)
        if self.sliding_window is None:
            raise ValueError("local retention requires sliding_window")
        # At next absolute query q=seen_tokens, recent keys satisfy q-k < W.
        recent = key_positions >= (self.seen_tokens - self.sliding_window + 1)
        assert self._anchor_start is not None and self._anchor_end is not None
        start = self._anchor_start[:, None]
        effective_end = torch.where(
            self._anchor_end[:, None] >= 0,
            self._anchor_end[:, None],
            torch.full_like(start, self.seen_tokens - 1),
        )
        capped_end = torch.minimum(
            effective_end,
            start + self.anchor_max_tokens - 1,
        )
        anchor = (
            (start >= 0)
            & (key_positions[None, :] >= start)
            & (key_positions[None, :] <= capped_end)
        ).any(dim=0)
        return recent | anchor

    def set_layer(self, index: int, state: LayerKVCache) -> None:
        state.validate()
        self.layers[index] = state

