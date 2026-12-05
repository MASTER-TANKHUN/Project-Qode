"""The causal LM. Master plan §5 (R0 overview), §9A.3/§9A.4 (precision, init).

Nothing here selects an architecture. Shapes come from ModelConfig, the mixer
comes from model.registry, and the loss comes from model.chunked_ce. That is
deliberate: §8 requires variants that differ only in the factor under test, and
the cheapest way to guarantee that is to leave this file with no variant
knowledge at all.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .chunked_ce import chunked_cross_entropy
from .config import ModelConfig
from .kv_cache import PQodeKVCache
from .layers import (
    Block,
    MTPModule,
    RMSNorm,
    RotaryEmbedding,
    build_anchored_local_attention_mask,
    init_weights,
)
from .registry import build_mixer
from .doc_mask import DocumentMask

IGNORE_INDEX = -100


class PQodeLM(nn.Module):
    def __init__(self, cfg: ModelConfig, max_context: int | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        # The RoPE table is sized for the largest context this instance will
        # ever see, which is not always native_context: the §7.1 8K profile
        # point runs the 40M model past its 2K native length on purpose.
        self.max_context = max_context or cfg.native_context

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, self.max_context, cfg.rope_theta)
        self.layers = nn.ModuleList(
            Block(cfg, build_mixer(cfg, i, self.rope)) for i in range(cfg.n_layers)
        )
        self.norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.mtp_modules = nn.ModuleList(
            MTPModule(cfg, build_mixer(cfg, cfg.n_layers + depth, self.rope))
            for depth in range(cfg.mtp_depth)
        )

        if cfg.tie_word_embeddings:
            self.lm_head = None  # the embedding matrix IS the head
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.apply(lambda m: None)  # no-op; init is applied below by name
        init_weights(self, cfg)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=cfg.init_std)
        for module in self.modules():
            if isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    # -- forward ----------------------------------------------------------

    @property
    def head_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight

    def _local_attention_mask(self, input_ids: torch.Tensor) -> torch.Tensor | DocumentMask | None:
        if self.cfg.doc_mask_token_id is not None:
            if self.cfg.sliding_window is not None:
                raise ValueError("doc masking and sliding-window attention cannot be combined")
            return DocumentMask.from_input_ids(input_ids, self.cfg.doc_mask_token_id)
        if self.cfg.sliding_window is None:
            return None
        return build_anchored_local_attention_mask(
            input_ids,
            window=self.cfg.sliding_window,
            anchor_start_token_id=self.cfg.anchor_start_token_id,
            anchor_end_token_id=self.cfg.anchor_end_token_id,
            anchor_max_tokens=self.cfg.anchor_max_tokens,
        )

    def backbone_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Unnormalized trunk output; MTP consumes this causal representation."""
        x = self.embed_tokens(input_ids)
        # Runtime switch, not config: recomputing activations in backward changes
        # memory and speed only, so it stays out of the run identity (32K rows).
        ckpt = getattr(self, "activation_checkpointing", False) and self.training and torch.is_grad_enabled()
        for layer in self.layers:
            if ckpt:
                x = torch.utils.checkpoint.checkpoint(layer, x, attention_mask=attention_mask, use_reentrant=False)
            else:
                x = layer(x, attention_mask=attention_mask)
        return x

    def hidden_states(self, input_ids: torch.Tensor) -> torch.Tensor:
        attention_mask = self._local_attention_mask(input_ids)
        return self.norm(self.backbone_hidden_states(input_ids, attention_mask))

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        ce_chunk_size: int = 1024,
        compute_auxiliary_loss: bool = True,
        return_hidden_states: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Returns loss when labels are given, else logits.

        Logits are only materialized on the no-labels path. During training the
        (N, V) logit tensor never exists: chunked_ce recomputes it per chunk,
        which the week-0 F4 finding identified as the thing that pushed the
        first benchmark into WDDM spill on this 12 GB card.
        """
        attention_mask = self._local_attention_mask(input_ids)
        backbone_hidden = self.backbone_hidden_states(input_ids, attention_mask)
        hidden = self.norm(backbone_hidden)
        if labels is None:
            result = {"logits": hidden @ self.head_weight.t()}
            if return_hidden_states:
                result["hidden_states"] = hidden
            return result

        # z-loss is a training regulariser. In eval mode the loss is plain
        # cross-entropy, so held-out loss and perplexity are what they claim.
        z_loss_coeff = self.cfg.z_loss_coeff if self.training else 0.0
        ntp_loss = chunked_cross_entropy(
            hidden,
            self.head_weight,
            labels,
            chunk_size=ce_chunk_size,
            ignore_index=IGNORE_INDEX,
            z_loss_coeff=z_loss_coeff,
        )

        if not self.mtp_modules or not compute_auxiliary_loss:
            result = {"loss": ntp_loss, "ntp_loss": ntp_loss}
            if return_hidden_states:
                result["hidden_states"] = hidden
            return result
        if input_ids.shape[1] <= len(self.mtp_modules):
            raise ValueError(
                f"sequence length {input_ids.shape[1]} must exceed MTP depth "
                f"{len(self.mtp_modules)}"
            )

        # At depth k, h_i^(k-1) is fused with Emb(t_{i+k}) and predicts
        # t_{i+k+1}.  Cropping by one at every module preserves the complete
        # causal chain; no module sees the token it is asked to predict.
        mtp_hidden = backbone_hidden
        mtp_losses: list[torch.Tensor] = []
        for depth, module in enumerate(self.mtp_modules, start=1):
            mtp_hidden = mtp_hidden[:, :-1, :]
            future_embedding = self.embed_tokens(input_ids[:, depth:])
            depth_mask = (
                attention_mask[..., : mtp_hidden.shape[1], : mtp_hidden.shape[1]]
                if attention_mask is not None else None
            )
            mtp_hidden = module(
                mtp_hidden,
                future_embedding,
                attention_mask=depth_mask,
            )
            mtp_losses.append(
                chunked_cross_entropy(
                    self.norm(mtp_hidden),
                    self.head_weight,
                    labels[:, depth:],
                    chunk_size=ce_chunk_size,
                    ignore_index=IGNORE_INDEX,
                    z_loss_coeff=z_loss_coeff,
                )
            )

        mtp_loss = torch.stack(mtp_losses).mean()
        loss = ntp_loss + self.cfg.mtp_loss_weight * mtp_loss
        result = {
            "loss": loss,
            "ntp_loss": ntp_loss,
            "mtp_loss": mtp_loss,
            "mtp_weighted_loss": self.cfg.mtp_loss_weight * mtp_loss,
        }
        if return_hidden_states:
            result["hidden_states"] = hidden
        return result

    # -- cached inference -------------------------------------------------

    def new_kv_cache(self) -> PQodeKVCache:
        """Create an empty cache bound to this exact model instance."""
        return PQodeKVCache(
            model_id=id(self),
            n_layers=len(self.layers),
            max_context=self.max_context,
            sliding_window=self.cfg.sliding_window,
            anchor_start_token_id=self.cfg.anchor_start_token_id,
            anchor_end_token_id=self.cfg.anchor_end_token_id,
            anchor_max_tokens=self.cfg.anchor_max_tokens,
        )

    @torch.no_grad()
    def forward_cached(
        self,
        input_ids: torch.Tensor,
        cache: PQodeKVCache | None = None,
    ) -> dict[str, Any]:
        """Prefill or advance the autoregressive KV cache.

        Only newly supplied tokens are evaluated and returned.  MTP remains a
        separate speculative-drafting system; the primary NTP decoder caches
        only the trunk, exactly as ordinary greedy generation requires.
        """
        if cache is None:
            cache = self.new_kv_cache()
        if cache.model_id != id(self):
            raise ValueError("KV cache belongs to a different model instance")
        if len(cache.layers) != len(self.layers):
            raise ValueError("KV cache layer count does not match this model")

        step = cache.begin_step(input_ids)
        hidden = self.embed_tokens(input_ids)
        for index, layer in enumerate(self.layers):
            hidden, state = layer.forward_cached(
                hidden,
                state=cache.layers[index],
                cache=cache,
                step=step,
            )
            cache.set_layer(index, state)
        hidden = self.norm(hidden)
        return {
            "logits": hidden @ self.head_weight.t(),
            "cache": cache,
        }

    # -- accounting -------------------------------------------------------

    def parameter_report(self) -> dict[str, Any]:
        """Measured counts, to be compared against ModelConfig's analytic ones.

        These are separate on purpose. The analytic count is what the budget was
        planned from; this is what was actually allocated. A test asserts they
        agree, which is how a mixer that silently adds parameters gets caught.
        """
        total = sum(p.numel() for p in self.parameters())
        embedding = self.embed_tokens.weight.numel()
        if self.lm_head is not None:
            embedding += self.lm_head.weight.numel()
        auxiliary = sum(p.numel() for p in self.mtp_modules.parameters())
        return {
            "total_measured": total,
            "embedding_measured": embedding,
            "non_embedding_measured": total - embedding,
            "core_lm_measured": total - auxiliary,
            "core_non_embedding_measured": total - embedding - auxiliary,
            "auxiliary_train_time_measured": auxiliary,
            "total_analytic": self.cfg.total_params_actual,
            "non_embedding_analytic": self.cfg.non_embedding_params_actual,
            "core_non_embedding_analytic": self.cfg.core_non_embedding_params_actual,
            "auxiliary_train_time_analytic": self.cfg.auxiliary_train_time_params,
            "tied": self.cfg.tie_word_embeddings,
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def optimizer_param_groups(self, weight_decay: float) -> list[dict[str, Any]]:
        """§9A.1: weight decay on 2D weights only; 0 on norms, biases, embeddings.

        Built here rather than in the trainer because the rule is a statement
        about this model's parameters, and a trainer that re-derived it by name
        matching would drift the moment a module is renamed.
        """
        decay, no_decay = [], []
        embedding_ids = {id(self.embed_tokens.weight)}
        for param in self.parameters():
            if not param.requires_grad:
                continue
            if param.dim() >= 2 and id(param) not in embedding_ids:
                decay.append(param)
            else:
                no_decay.append(param)
        return [
            {"params": decay, "weight_decay": weight_decay, "group": "decay_2d"},
            {"params": no_decay, "weight_decay": 0.0, "group": "no_decay"},
        ]

    # -- inference drafting ----------------------------------------------

    @torch.no_grad()
    def mtp_draft(
        self,
        input_ids: torch.Tensor,
        *,
        first_token: torch.Tensor | None = None,
        max_additional_tokens: int | None = None,
    ) -> torch.Tensor:
        """Draft NTP t+1 followed by the sequential MTP chain.

        This is a correctness reference, not the absorbed-cache serving kernel.
        Each MTP depth sees the full prompt-aligned sequence, including the
        already drafted future embeddings exactly as it did under teacher
        forcing.  Running a module on only the final position would discard its
        causal attention over earlier fused states and would not be the model
        that was trained.
        """
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
        if first_token is not None:
            if first_token.ndim == 1:
                first_token = first_token[:, None]
            if first_token.shape != (input_ids.shape[0], 1):
                raise ValueError("first_token must have shape [batch] or [batch, 1]")

        attention_mask = self._local_attention_mask(input_ids)
        backbone = self.backbone_hidden_states(input_ids, attention_mask)
        ntp = (
            first_token.to(device=input_ids.device, dtype=torch.long)
            if first_token is not None
            else (self.norm(backbone[:, -1:, :]) @ self.head_weight.t()).argmax(-1)
        )
        drafts = [ntp]
        limit = len(self.mtp_modules)
        if max_additional_tokens is not None:
            if max_additional_tokens < 0:
                raise ValueError("max_additional_tokens cannot be negative")
            limit = min(limit, max_additional_tokens)

        mtp_hidden = backbone
        prompt_length = input_ids.shape[1]
        for depth, module in enumerate(self.mtp_modules[:limit], start=1):
            known = torch.cat((input_ids, *drafts), dim=1)
            future_ids = known[:, depth : depth + prompt_length]
            if future_ids.shape[1] != prompt_length:
                raise AssertionError("MTP draft chain did not provide enough known future tokens")
            mtp_hidden = module(
                mtp_hidden,
                self.embed_tokens(future_ids),
                attention_mask=attention_mask,
            )
            next_token = (
                self.norm(mtp_hidden[:, -1:, :]) @ self.head_weight.t()
            ).argmax(-1)
            drafts.append(next_token)
        return torch.cat(drafts, dim=1)


def build_model(cfg: ModelConfig, max_context: int | None = None) -> PQodeLM:
    return PQodeLM(cfg, max_context=max_context)
