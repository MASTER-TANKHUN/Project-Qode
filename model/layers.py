"""Backbone primitives: RMSNorm, RoPE, GQA, MLA, SwiGLU, and MTP.

Master plan §5 fixes the R0 backbone as tied embedding -> hybrid causal blocks
(efficient mixer + periodic GQA + dense SwiGLU FFN) -> tied LM head. R0 as built
here is the dense-attention baseline: every block is a GQA block. The efficient
memory mixer is the subject of the §8 bake-off and slots in behind the same
block interface, which is why `Block` takes its mixer as a constructed module
rather than branching on a string.

Precision follows §9A.3 rather than the ambient autocast dtype: norms and the
softmax accumulate in fp32 even when the surrounding compute is bf16. Letting
autocast decide would make numerics depend on where a module happened to be
called from.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .kv_cache import KVCacheStep, LayerKVCache, PQodeKVCache


class RMSNorm(nn.Module):
    """§9A.4: RMSNorm, weight init 1.0, no bias.

    The cast to fp32 is not defensive style -- §9A.3 requires fp32 accumulation
    for norms, and an rsqrt over a bf16 mean-square loses enough precision at
    small d_model to move early-training loss.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * self.weight.float()).to(dtype)


class RotaryEmbedding(nn.Module):
    """RoPE, §9A.5. Applied in GQA layers only.

    The cos/sin table is a non-persistent buffer: it is a pure function of
    (theta, head_dim, max_context) and re-deriving it on load is cheaper than
    carrying it in every checkpoint, where it would also silently pin the
    context length a checkpoint can be resumed at.
    """

    def __init__(self, head_dim: int, max_context: int, theta: float) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        self._build(max_context)

    def _build(self, max_context: int) -> None:
        self.max_context = max_context
        inv_freq = 1.0 / (
            self.theta
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        pos = torch.arange(max_context, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_context:
            raise ValueError(
                f"sequence length {seq_len} exceeds the RoPE table built for "
                f"{self.max_context}. Extending it here would silently apply "
                f"native-context RoPE beyond its trained range; §9A.5 requires "
                f"the extension method to be an explicit decision."
            )
        if self.cos.device != device:
            self.cos = self.cos.to(device)
            self.sin = self.sin.to(device)
        return self.cos[:seq_len], self.sin[:seq_len]

    def at_positions(
        self, positions: torch.Tensor, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """RoPE values at absolute (possibly non-contiguous) positions.

        Local caches retain an instruction prefix and a recent window, so their
        key positions are intentionally discontinuous.  RoPE must be indexed by
        the original absolute position rather than by the compact cache slot.
        """
        if positions.ndim != 1 or positions.dtype != torch.long:
            raise ValueError("RoPE positions must be a 1D int64 tensor")
        if positions.numel() == 0:
            raise ValueError("RoPE positions cannot be empty")
        maximum = int(positions.max().item()) + 1
        cos, sin = self(maximum, device)
        return cos.index_select(0, positions), sin.index_select(0, positions)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, n_heads, T, head_dim). cos/sin: (T, head_dim/2)."""
    x1, x2 = x.float().chunk(2, dim=-1)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


def build_anchored_local_attention_mask(
    input_ids: torch.Tensor,
    *,
    window: int,
    anchor_start_token_id: int | None = None,
    anchor_end_token_id: int | None = None,
    anchor_max_tokens: int = 256,
) -> torch.Tensor:
    """Causal ``recent window UNION semantic instruction segment`` mask.

    For every query, the latest start/end-delimited segment preceding that query
    is anchored. Supporting more than one segment matters for packed grounded
    trajectories: otherwise every document after the first would keep attending
    to the wrong instruction. No arbitrary prefix is retained when delimiters
    are absent, because a packed row may begin mid-document. Returned True
    entries are allowed by ``scaled_dot_product_attention`` and the shape is
    ``(B, 1, T, T)``.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must have shape (B,T), got {tuple(input_ids.shape)}")
    if window <= 0 or anchor_max_tokens <= 0:
        raise ValueError("window and anchor_max_tokens must be positive")
    if (anchor_start_token_id is None) != (anchor_end_token_id is None):
        raise ValueError("anchor start and end ids must be set together")

    b, t = input_ids.shape
    if t == 0:
        raise ValueError("cannot build an attention mask for an empty sequence")
    pos = torch.arange(t, device=input_ids.device)
    query_pos = pos[:, None]
    key_pos = pos[None, :]
    causal = key_pos <= query_pos
    recent = causal & ((query_pos - key_pos) < window)

    anchor_for_query = torch.zeros((b, t, t), dtype=torch.bool, device=input_ids.device)
    if anchor_start_token_id is not None:
        positions = pos.unsqueeze(0).expand(b, -1)
        start_marks = torch.where(
            input_ids == anchor_start_token_id,
            positions,
            torch.full_like(positions, -1),
        )
        latest_start = torch.cummax(start_marks, dim=1).values
        has_start = latest_start >= 0

        # next_end_at_or_after[p] is the first end marker at p or later. Gather
        # it at each query's latest start to pair every start with its own end.
        end_marks = torch.where(
            input_ids == anchor_end_token_id,
            positions,
            torch.full_like(positions, t),
        )
        next_end_at_or_after = torch.flip(
            torch.cummin(torch.flip(end_marks, dims=(1,)), dim=1).values,
            dims=(1,),
        )
        safe_start = latest_start.clamp(min=0)
        paired_end = next_end_at_or_after.gather(1, safe_start)
        capped_end = torch.minimum(
            paired_end,
            safe_start + anchor_max_tokens - 1,
        ).clamp(max=t - 1)
        anchor_for_query = (
            has_start[:, :, None]
            & (key_pos[None, :, :] >= safe_start[:, :, None])
            & (key_pos[None, :, :] <= capped_end[:, :, None])
        )

    allowed = causal[None, :, :] & (recent[None, :, :] | anchor_for_query)
    return allowed[:, None, :, :]


def _flash_serves_gqa() -> bool:
    """Whether SDPA can take unrepeated KV heads without leaving the fast path.

    ``enable_gqa`` is implemented by the flash kernel. The cuDNN and
    memory-efficient kernels reject it, so on a build without flash (the
    Windows wheels this project trains on locally) it drops SDPA to the math
    path, which is slower than materialising the repeated heads.
    """
    check = getattr(torch.backends.cuda, "is_flash_attention_available", None)
    return bool(check is not None and check())


class GroupedQueryAttention(nn.Module):
    """§5 GQA. Causal, RoPE'd, no biases, optional QK-norm.

    Dispatches to torch SDPA. Where the build has the flash kernel (Linux, e.g.
    Colab) KV heads go in unrepeated; elsewhere they are repeated first so the
    cuDNN kernel can serve the call.
    """

    def __init__(self, cfg: ModelConfig, rope: RotaryEmbedding) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.rope = rope
        self.native_gqa = self.n_rep > 1 and _flash_serves_gqa()

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.kv_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        if cfg.qk_norm:
            self.q_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
            self.k_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        else:
            self.q_norm = self.k_norm = None

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q, k, v = self._project(x)

        cos, sin = self.rope(t, x.device)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if attention_mask is not None and hasattr(attention_mask, "attend"):
            # DocumentMask (model/doc_mask.py): flex attention, or a dense same-document mask
            out = attention_mask.attend(q, k, v)
            out = out.transpose(1, 2).contiguous().view(b, t, -1)
            return self.o_proj(out)

        if self.n_rep > 1 and not self.native_gqa:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            is_causal=attention_mask is None,
            enable_gqa=self.native_gqa,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.o_proj(out)

    def forward_cached(
        self,
        x: torch.Tensor,
        *,
        state: LayerKVCache | None,
        cache: PQodeKVCache,
        step: KVCacheStep,
    ) -> tuple[torch.Tensor, LayerKVCache]:
        """Cached GQA using unrepeated KV heads and absolute-position RoPE."""
        b, t, _ = x.shape
        q, key, value = self._project(x)
        cos, sin = self.rope.at_positions(step.positions, x.device)
        q = apply_rope(q, cos, sin)
        key = apply_rope(key, cos, sin)

        if state is not None:
            if state.kind != "gqa" or state.key is None or state.value is None:
                raise ValueError("attempted to feed a non-GQA state to GQA")
            positions = torch.cat((state.positions, step.positions))
            key = torch.cat((state.key, key), dim=2)
            value = torch.cat((state.value, value), dim=2)
        else:
            positions = step.positions

        if state is None:
            # Fresh prefill: the mask is plain lower-triangular. is_causal with repeated KV heads keeps
            # SDPA on a fused kernel (fp32 too); the masked enable_gqa call takes the math path and
            # builds a T x T score tensor (14.7 GiB at 8K, OOM at 16K on a 12 GB card).
            rep = lambda t: t.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else t
            out = F.scaled_dot_product_attention(q, rep(key), rep(value), is_causal=True)
        else:
            allowed = cache.attention_mask(positions, step, local=False)
            out = F.scaled_dot_product_attention(
                q,
                key,
                value,
                attn_mask=allowed,
                is_causal=False,
                enable_gqa=self.n_rep > 1,
            )
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        next_state = LayerKVCache(
            kind="gqa",
            positions=positions.detach(),
            key=key.detach(),
            value=value.detach(),
        )
        return self.o_proj(out), next_state


class MultiheadLatentAttention(nn.Module):
    """DeepSeek-style MLA with CoQTok's local/global layer policy.

    Keys and values share a compressed latent ``c_KV``.  Positional information
    travels through a separate shared RoPE key, allowing an inference path to
    cache only ``c_KV + k_R`` rather than expanded per-head keys and values.
    This training implementation expands K/V before SDPA; that is mathematically
    equivalent and keeps the kernel path simple while preserving cache-compatible
    weights for a later absorbed-projection decoder.
    """

    def __init__(self, cfg: ModelConfig, layer_index: int, rope: RotaryEmbedding) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.qk_nope_dim = cfg.head_dim
        self.qk_rope_dim = cfg.mla_qk_rope_dim_resolved
        self.v_head_dim = cfg.mla_v_head_dim_resolved
        self.q_lora_rank = cfg.mla_q_lora_rank_resolved
        self.kv_lora_rank = cfg.mla_kv_lora_rank_resolved
        self.layer_index = layer_index
        self.uses_local_attention = (
            cfg.sliding_window is not None
            and layer_index not in cfg.attention_layer_indices
        )

        if rope.head_dim == self.qk_rope_dim:
            self.rope = rope
        else:
            self.rope = RotaryEmbedding(self.qk_rope_dim, rope.max_context, rope.theta)

        self.q_a_proj = nn.Linear(cfg.d_model, self.q_lora_rank, bias=False)
        self.q_a_norm = RMSNorm(self.q_lora_rank, cfg.rms_norm_eps)
        self.q_b_proj = nn.Linear(
            self.q_lora_rank,
            cfg.n_heads * (self.qk_nope_dim + self.qk_rope_dim),
            bias=False,
        )

        # One projection implements W_DKV and W_KR as disjoint output rows.
        self.kv_a_proj_with_rope = nn.Linear(
            cfg.d_model, self.kv_lora_rank + self.qk_rope_dim, bias=False
        )
        self.kv_a_norm = RMSNorm(self.kv_lora_rank, cfg.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            cfg.n_heads * (self.qk_nope_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(cfg.n_heads * self.v_head_dim, cfg.d_model, bias=False)
        # Inference-only W_UV @ W_O absorption.  It is derived lazily after a
        # checkpoint is loaded and is deliberately absent from state_dict.
        self._absorbed_o_weight: torch.Tensor | None = None
        self._absorbed_o_signature: tuple[object, ...] | None = None

    @property
    def cache_elements_per_token(self) -> int:
        return self.kv_lora_rank + self.qk_rope_dim

    def _inference_absorbed_o(self) -> torch.Tensor:
        """Return per-head latent->model output weights, rebuilding if stale."""
        kv_weight = self.kv_b_proj.weight
        out_weight = self.o_proj.weight
        signature: tuple[object, ...] = (
            kv_weight.device,
            kv_weight.dtype,
            kv_weight.data_ptr(),
            kv_weight._version,
            out_weight.data_ptr(),
            out_weight._version,
        )
        if self._absorbed_o_weight is None or self._absorbed_o_signature != signature:
            up = kv_weight.view(
                self.n_heads,
                self.qk_nope_dim + self.v_head_dim,
                self.kv_lora_rank,
            )
            value_up = up[:, self.qk_nope_dim :]
            output = out_weight.view(-1, self.n_heads, self.v_head_dim)
            # [H,V,R] x [D,H,V] -> [H,R,D]
            self._absorbed_o_weight = torch.einsum(
                "hvr,dhv->hrd", value_up, output
            ).detach()
            self._absorbed_o_signature = signature
        return self._absorbed_o_weight

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        b, t, _ = x.shape

        q_latent = self.q_a_norm(self.q_a_proj(x))
        q = self.q_b_proj(q_latent).view(
            b, t, self.n_heads, self.qk_nope_dim + self.qk_rope_dim
        )
        q_nope, q_rope = torch.split(q, [self.qk_nope_dim, self.qk_rope_dim], dim=-1)

        compressed = self.kv_a_proj_with_rope(x)
        kv_latent, k_rope = torch.split(
            compressed, [self.kv_lora_rank, self.qk_rope_dim], dim=-1
        )
        kv = self.kv_b_proj(self.kv_a_norm(kv_latent)).view(
            b, t, self.n_heads, self.qk_nope_dim + self.v_head_dim
        )
        k_nope, value = torch.split(kv, [self.qk_nope_dim, self.v_head_dim], dim=-1)

        cos, sin = self.rope(t, x.device)
        q_rope = apply_rope(q_rope.transpose(1, 2), cos, sin).transpose(1, 2)
        k_rope = apply_rope(k_rope[:, None, :, :], cos, sin).transpose(1, 2)
        k_rope = k_rope.expand(-1, -1, self.n_heads, -1)

        query = torch.cat((q_nope, q_rope), dim=-1).transpose(1, 2)
        key = torch.cat((k_nope, k_rope), dim=-1).transpose(1, 2)
        value = value.transpose(1, 2)

        mask = attention_mask if self.uses_local_attention else None
        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            is_causal=mask is None,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.v_head_dim)
        return self.o_proj(out)

    def forward_cached(
        self,
        x: torch.Tensor,
        *,
        state: LayerKVCache | None,
        cache: PQodeKVCache,
        step: KVCacheStep,
    ) -> tuple[torch.Tensor, LayerKVCache]:
        """Absorbed-projection MLA cache: historical state is only c_KV+k_R.

        The key up-projection is absorbed into the query and the value
        up-projection is applied after the probability-weighted latent sum.
        This is algebraically identical to expanding every historical K/V, but
        keeps the Full-v7 cache contract at ``kv_rank + rope_dim`` elements.
        """
        b, t, _ = x.shape
        q_latent = self.q_a_norm(self.q_a_proj(x))
        q = self.q_b_proj(q_latent).view(
            b, t, self.n_heads, self.qk_nope_dim + self.qk_rope_dim
        )
        q_nope, q_rope = torch.split(
            q, [self.qk_nope_dim, self.qk_rope_dim], dim=-1
        )

        compressed = self.kv_a_proj_with_rope(x)
        latent, k_rope = torch.split(
            compressed, [self.kv_lora_rank, self.qk_rope_dim], dim=-1
        )
        latent = self.kv_a_norm(latent)
        cos, sin = self.rope.at_positions(step.positions, x.device)
        q_rope = apply_rope(q_rope.transpose(1, 2), cos, sin).transpose(1, 2)
        k_rope = apply_rope(k_rope[:, None], cos, sin)[:, 0]

        if state is not None:
            if state.kind != "mla" or state.latent is None or state.rope is None:
                raise ValueError("attempted to feed a non-MLA state to MLA")
            positions = torch.cat((state.positions, step.positions))
            latent = torch.cat((state.latent, latent), dim=1)
            k_rope = torch.cat((state.rope, k_rope), dim=1)
        else:
            positions = step.positions

        # Linear.weight is [H*(Dk+Dv), R].  Splitting it by head exposes the
        # two up-projections without materializing expanded historical K/V.
        up = self.kv_b_proj.weight.view(
            self.n_heads,
            self.qk_nope_dim + self.v_head_dim,
            self.kv_lora_rank,
        )
        key_up = up[:, : self.qk_nope_dim]
        absorbed_query = torch.einsum("bqhd,hdr->bhqr", q_nope, key_up)
        joint_query = torch.cat((absorbed_query, q_rope.transpose(1, 2)), dim=-1)
        joint_key = torch.cat((latent, k_rope), dim=-1)
        scale = 1.0 / math.sqrt(self.qk_nope_dim + self.qk_rope_dim)
        score = torch.einsum("bhqd,bkd->bhqk", joint_query.float(), joint_key.float())
        score = score * scale
        allowed = cache.attention_mask(
            positions, step, local=self.uses_local_attention
        )
        score = score.masked_fill(~allowed, float("-inf"))
        probability = torch.softmax(score, dim=-1).to(latent.dtype)
        weighted_latent = torch.einsum("bhqk,bkr->bhqr", probability, latent)
        out = torch.einsum(
            "bhqr,hrd->bqd", weighted_latent, self._inference_absorbed_o()
        )

        keep = cache.retention_mask(
            positions, local=self.uses_local_attention
        )
        next_state = LayerKVCache(
            kind="mla",
            positions=positions[keep].detach(),
            latent=latent[:, keep].detach(),
            rope=k_rope[:, keep].detach(),
        )
        return out, next_state


class SwiGLU(nn.Module):
    """§5 / §9: dense SwiGLU FFN. Three matrices -- gate, up, down."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """Pre-norm residual block.

    `mixer` is injected rather than selected here so the §8 bake-off can swap
    GQA for a linear/recurrent mixer without this file learning about variants.
    """

    def __init__(self, cfg: ModelConfig, mixer: nn.Module) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.mixer = mixer
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + self.mixer(self.attn_norm(x), attention_mask=attention_mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x

    def forward_cached(
        self,
        x: torch.Tensor,
        *,
        state: LayerKVCache | None,
        cache: PQodeKVCache,
        step: KVCacheStep,
    ) -> tuple[torch.Tensor, LayerKVCache]:
        if not hasattr(self.mixer, "forward_cached"):
            raise NotImplementedError(
                f"mixer {type(self.mixer).__name__} has no cached inference path"
            )
        mixed, next_state = self.mixer.forward_cached(
            self.attn_norm(x), state=state, cache=cache, step=step
        )
        x = x + mixed
        x = x + self.ffn(self.ffn_norm(x))
        return x, next_state


class MTPModule(nn.Module):
    """One sequential multi-token-prediction depth.

    It follows the causal-chain construction from the DeepSeek-V3 report:
    normalize and concatenate the previous depth's hidden state with the known
    embedding at t+k, project 2d -> d, then run one ordinary Transformer block.
    Embedding, final norm, and LM head live on the parent model and are shared.
    """

    def __init__(self, cfg: ModelConfig, mixer: nn.Module) -> None:
        super().__init__()
        self.hidden_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.embedding_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.fusion_proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        self.block = Block(cfg, mixer)

    def forward(
        self,
        hidden: torch.Tensor,
        token_embedding: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden.shape != token_embedding.shape:
            raise ValueError(
                f"MTP hidden/embedding shapes differ: {tuple(hidden.shape)} vs "
                f"{tuple(token_embedding.shape)}"
            )
        fused = self.fusion_proj(
            torch.cat(
                (self.hidden_norm(hidden), self.embedding_norm(token_embedding)), dim=-1
            )
        )
        return self.block(fused, attention_mask=attention_mask)


def init_weights(module: nn.Module, cfg: ModelConfig) -> None:
    """§9A.4. Applied depth-first by the model after construction.

    Output projections (o_proj, down_proj) are scaled by 1/sqrt(2*n_layers):
    with a pre-norm residual stream, unscaled output projections make the
    residual variance grow linearly with depth, which at 32 layers is the
    difference between a stable start and a loss spike in the first few hundred
    steps.
    """
    scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)
    for name, param in module.named_parameters():
        if param.dim() < 2:
            continue  # norms and biases are set by their own modules
        std = cfg.init_std
        if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
            std = cfg.init_std * scale
        nn.init.normal_(param, mean=0.0, std=std)
