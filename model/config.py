"""Model configuration, the architecture ladder, and exact parameter/FLOP accounting.

Master plan §16 Stage A requires a "parameter/FLOP counter" before any
architecture research begins, and §7.3 requires parameter accounting to report
core LM parameters separately from auxiliary train-time parameters. This module
is that counter, and it is analytic: it computes counts from the config rather
than by instantiating a model, so the ladder can be validated without a GPU and
without allocating 676M parameters.

Two accountings are reported, deliberately:

    params_mha      full-attention accounting -- the convention §7 uses
    params_actual   the mixer selected by the run (GQA, MLA, ...)

They differ, and the difference is the point. §7.1 and §7.2 quote figures that
only reproduce under MHA; quietly reporting a smaller mixer count against a
"~34M" target would make the ladder look like it drifted when it had not.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs" / "m2_train"
LADDER_PATH = CONFIG_ROOT / "model_ladder_v1.yaml"


@dataclass(frozen=True)
class ModelConfig:
    """One rung of the ladder, fully resolved.

    Frozen because a run manifest hashes this object; a config that can be
    mutated after the manifest is written is a reproducibility hole.
    """

    name: str
    vocab_size: int
    d_model: int
    n_layers: int
    ffn_hidden: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    native_context: int
    rope_theta: float
    tie_word_embeddings: bool = True
    z_loss_coeff: float = 1e-4
    init_std: float = 0.02
    rms_norm_eps: float = 1e-5

    # -- architecture variation ------------------------------------------
    # The §8 bake-off exists to choose a sequence mixer, so the mixer is a
    # config value resolved through model.registry, never a branch in the
    # model code. `mixer_layers` names which layer indices get the periodic
    # global attention of §5; an empty tuple means "every layer is `mixer`".
    mixer: str = "gqa"
    mixer_kwargs: tuple[tuple[str, Any], ...] = ()
    attention_every_n: int = 1
    sliding_window: int | None = None

    # MLA follows DeepSeek's low-rank joint KV compression with decoupled
    # RoPE.  None resolves to the CoQTok ratios in the properties below, while
    # explicit values are written into the two-arm run manifest.  The content
    # Q/K width remains head_dim; the rotary width is additional.
    mla_kv_lora_rank: int | None = None
    mla_q_lora_rank: int | None = None
    mla_qk_rope_dim: int | None = None
    mla_v_head_dim: int | None = None

    # Anchored local attention.  Only a semantic segment delimited by these
    # token ids is anchored; position zero is deliberately not an attention
    # sink because packed pretraining rows often begin in the middle of a doc.
    anchor_start_token_id: int | None = None
    anchor_end_token_id: int | None = None
    anchor_max_tokens: int = 256

    # Number of *additional* sequential MTP predictions.  depth=1 predicts
    # t+2, depth=6 predicts t+2..t+7.  The main NTP head is not counted here.
    mtp_depth: int = 0
    mtp_loss_weight: float = 0.0
    # RMSNorm over each query and key head before RoPE (OLMo 2, Qwen3). Bounds
    # the attention logits, which is what lets a small model hold a high LR.
    # GQA only; the MLA path does not read it.
    qk_norm: bool = False
    # Document masking for packed rows (long-context stage): the BOS id, or None for plain
    # causal attention. See model/doc_mask.py.
    doc_mask_token_id: int | None = None

    # -- tokenizer binding ------------------------------------------------
    # vocab_size above is authoritative for the built model, but it must be
    # traceable to the tokenizer that produced the data. A run whose tokenizer
    # id is unknown cannot be reproduced, and a checkpoint whose vocab does not
    # match its tokenizer is silently corrupt, so both travel with the config.
    tokenizer_id: str = "UNBOUND"
    tokenizer_revision: str = "UNBOUND"

    def __post_init__(self) -> None:
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"{self.name}: n_heads*head_dim ({self.n_heads}*{self.head_dim}"
                f"={self.n_heads * self.head_dim}) must equal d_model ({self.d_model})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"{self.name}: n_heads ({self.n_heads}) must be divisible by "
                f"n_kv_heads ({self.n_kv_heads})"
            )
        if self.attention_every_n <= 0:
            raise ValueError("attention_every_n must be positive")
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError("sliding_window must be positive when set")
        if self.anchor_max_tokens <= 0:
            raise ValueError("anchor_max_tokens must be positive")
        if (self.anchor_start_token_id is None) != (self.anchor_end_token_id is None):
            raise ValueError("anchor_start_token_id and anchor_end_token_id must be set together")
        if self.mtp_depth < 0:
            raise ValueError("mtp_depth cannot be negative")
        if self.mtp_loss_weight < 0:
            raise ValueError("mtp_loss_weight cannot be negative")
        if self.mtp_depth and self.mtp_loss_weight <= 0:
            raise ValueError("mtp_loss_weight must be positive when mtp_depth is enabled")
        for field_name, value in (
            ("mla_kv_lora_rank", self.mla_kv_lora_rank),
            ("mla_q_lora_rank", self.mla_q_lora_rank),
            ("mla_qk_rope_dim", self.mla_qk_rope_dim),
            ("mla_v_head_dim", self.mla_v_head_dim),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{field_name} must be positive when set")
        if self.mla_qk_rope_dim_resolved % 2:
            raise ValueError("mla_qk_rope_dim must be even for RoPE")

    # -- variation ---------------------------------------------------------

    def with_overrides(self, **kwargs: Any) -> "ModelConfig":
        """Return a new config with fields replaced.

        Frozen configs plus explicit derivation is what keeps an architecture
        sweep honest: every variant is a named delta from a named base, so the
        manifest can record what was varied instead of just what was run.
        """
        unknown = set(kwargs) - {f.name for f in fields(self)}
        if unknown:
            raise KeyError(f"unknown ModelConfig fields: {sorted(unknown)}")
        return replace(self, **kwargs)

    def bind_tokenizer(self, tokenizer_id: str, revision: str, vocab_size: int) -> "ModelConfig":
        """Bind this config to a concrete tokenizer artifact.

        vocab_size comes FROM the tokenizer rather than from the ladder: the
        ladder's 32,768 is the master plan §6.1 default used for parameter
        accounting, and the M2 agent plan's Dependencies section makes the
        frozen Gate-D tokenizer the source of truth. Multiple tokenizers will be
        trained against this ladder, so a config that hardcoded vocab would
        force a code edit per candidate.
        """
        return replace(
            self,
            vocab_size=vocab_size,
            tokenizer_id=tokenizer_id,
            tokenizer_revision=revision,
        )

    @property
    def attention_layer_indices(self) -> tuple[int, ...]:
        """Which layers use the periodic global/sliding attention of §5.

        attention_every_n == 1 (the R0 dense baseline) means all of them.
        """
        n = self.attention_every_n
        if n <= 1:
            return tuple(range(self.n_layers))
        # Anchor on the last layer: the final block should see global context
        # regardless of how the period divides the depth.
        return tuple(i for i in range(self.n_layers) if (self.n_layers - 1 - i) % n == 0)

    @property
    def local_attention_layer_indices(self) -> tuple[int, ...]:
        if self.sliding_window is None:
            return ()
        global_layers = set(self.attention_layer_indices)
        return tuple(i for i in range(self.n_layers) if i not in global_layers)

    # -- derived shapes ---------------------------------------------------

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def mla_kv_lora_rank_resolved(self) -> int:
        # CoQTok's cost tables use 192 cached elements at head_dim=64:
        # 128 content latent + 64 decoupled RoPE.
        return self.mla_kv_lora_rank or (2 * self.head_dim)

    @property
    def mla_q_lora_rank_resolved(self) -> int:
        # Approximately d/5, rounded down to a whole head and never zero.
        # d=1280 -> 256 and the 40M d=384 rung -> 64.
        if self.mla_q_lora_rank is not None:
            return self.mla_q_lora_rank
        return max(self.head_dim, (self.d_model // (5 * self.head_dim)) * self.head_dim)

    @property
    def mla_qk_rope_dim_resolved(self) -> int:
        return self.mla_qk_rope_dim or self.head_dim

    @property
    def mla_v_head_dim_resolved(self) -> int:
        return self.mla_v_head_dim or self.head_dim

    @property
    def mla_cache_elements_per_token_per_layer(self) -> int:
        """What an absorbed-projection MLA decoder caches: c_KV + k_R."""
        return self.mla_kv_lora_rank_resolved + self.mla_qk_rope_dim_resolved

    @property
    def embedding_params(self) -> int:
        # Tied: the LM head reuses the embedding matrix, so it is counted once.
        # Counting it twice would inflate every total by up to 40% at 40M.
        n = self.vocab_size * self.d_model
        return n if self.tie_word_embeddings else 2 * n

    @property
    def attention_params_actual(self) -> int:
        """Analytic count supplied by the selected mixer registry entry."""
        # Local import avoids a config -> registry -> config import cycle.
        from .registry import get

        return get(self.mixer).params(self)

    @property
    def attention_params_mha(self) -> int:
        """The 4*d^2 convention §7 quotes its ladder figures under."""
        return 4 * self.d_model * self.d_model

    @property
    def ffn_params(self) -> int:
        # SwiGLU has three matrices, not two: gate, up, down.
        return 3 * self.d_model * self.ffn_hidden

    @property
    def norm_params(self) -> int:
        """Per layer: pre-attention and pre-FFN RMSNorm weights, no biases."""
        return 2 * self.d_model

    def _layer_params(self, attention: int) -> int:
        return attention + self.ffn_params + self.norm_params

    @property
    def core_non_embedding_params_actual(self) -> int:
        return self.n_layers * self._layer_params(self.attention_params_actual) + self.d_model

    @property
    def mtp_module_params(self) -> int:
        if not self.mtp_depth:
            return 0
        # Two input RMSNorms + d x 2d fusion projection + one Transformer
        # block. Embedding, final RMSNorm, and LM head are shared with the main
        # model and therefore do not appear here.
        return (
            2 * self.d_model
            + 2 * self.d_model * self.d_model
            + self._layer_params(self.attention_params_actual)
        )

    @property
    def auxiliary_train_time_params(self) -> int:
        return self.mtp_depth * self.mtp_module_params

    @property
    def non_embedding_params_actual(self) -> int:
        return self.core_non_embedding_params_actual + self.auxiliary_train_time_params

    @property
    def non_embedding_params_mha(self) -> int:
        return self.core_non_embedding_params_mha + self.auxiliary_train_time_params

    @property
    def core_non_embedding_params_mha(self) -> int:
        return self.n_layers * self._layer_params(self.attention_params_mha) + self.d_model

    @property
    def total_params_actual(self) -> int:
        return self.embedding_params + self.non_embedding_params_actual

    @property
    def total_params_mha(self) -> int:
        return self.embedding_params + self.non_embedding_params_mha

    # -- FLOPs ------------------------------------------------------------

    def flops_per_token(self, context: int | None = None) -> dict[str, float]:
        """Forward+backward FLOPs per training token.

        Uses the 6*N convention for matmul work (2 forward, 4 backward) and
        prices attention separately, because the 6*N rule omits the quadratic
        term and that omission grows with context -- at 8K it is not negligible,
        which is exactly the regime the 360M and 676M rungs train in.

        Attention score+value FLOPs per token, causal (hence the 0.5):
            2 * 2 * n_layers * context * d_model * 0.5
        """
        ctx = context if context is not None else self.native_context

        # Matmul parameters only. Embedding lookup is a gather, not a matmul;
        # the tied LM head IS a matmul and is included.
        # Norm weights are not matmuls.  There are two per trunk block, a final
        # norm, and four per MTP module (two fusion norms + two block norms).
        norm_params = self.d_model * (2 * self.n_layers + 1 + 4 * self.mtp_depth)
        matmul_params = self.non_embedding_params_actual - norm_params
        head_params = self.vocab_size * self.d_model
        # The tied head is evaluated once for NTP and once per MTP depth even
        # though its parameters are stored only once.
        dense = 6.0 * (matmul_params + (1 + self.mtp_depth) * head_params)

        if self.sliding_window is None:
            trunk_span = self.n_layers * ctx
        else:
            local_span = min(ctx, self.sliding_window + self.anchor_max_tokens)
            trunk_span = (
                len(self.attention_layer_indices) * ctx
                + len(self.local_attention_layer_indices) * local_span
            )
        # MTP blocks are appended after the trunk and use the local policy.
        mtp_span = self.mtp_depth * (
            min(ctx, self.sliding_window + self.anchor_max_tokens)
            if self.sliding_window is not None else ctx
        )
        attn = 6.0 * (trunk_span + mtp_span) * self.d_model
        return {
            "context": float(ctx),
            "dense_flops_per_token": dense,
            "attention_flops_per_token": attn,
            "total_flops_per_token": dense + attn,
        }

    # -- budgets ----------------------------------------------------------

    def token_budget(self, tokens_per_parameter: float, non_embedding: bool = False) -> int:
        """Token budget at a given tokens/parameter ratio.

        Exists so there is one blessed way to do this arithmetic, and it uses
        the ACTUAL parameter count. The rung *names* come from the MHA-
        equivalent convention §7 quotes its ladder under, and they overstate the
        real GQA model by 7-12% -- most at 676M, where the real count is 592.5M.
        Writing `20 * 676e6` by hand over-budgets that rung by ~14%, and the
        error would look like a modelling choice rather than a units mistake.

        `non_embedding=True` uses the non-embedding count, which is the more
        defensible denominator for scaling comparisons across vocabularies --
        relevant here because several tokenizers will be trained on this ladder.
        """
        if tokens_per_parameter <= 0:
            raise ValueError("tokens_per_parameter must be positive")
        base = (
            self.non_embedding_params_actual if non_embedding else self.total_params_actual
        )
        return int(round(tokens_per_parameter * base))

    def checkpoint_bytes(self, bytes_per_parameter: int = 12) -> int:
        """Disk per checkpoint.

        12 = 4 (fp32 weights) + 8 (two fp32 Adam moments). This is an
        **empirical rule for the current trainer layout**, not a constant:
        it moves if the optimizer changes (SGD/Lion/8-bit Adam), if the master
        weight policy changes, or if optimizer state is stored in anything other
        than fp32. Verified against a real 40M checkpoint to within 0.03%; a
        gate test re-asserts it against a live save.
        """
        return self.total_params_actual * bytes_per_parameter

    # -- reporting --------------------------------------------------------

    def accounting(self) -> dict[str, Any]:
        """The §7.3 three-way report, including MTP separately from the core."""
        core_total = self.embedding_params + self.core_non_embedding_params_actual
        return {
            "name": self.name,
            # Which convention downstream arithmetic must use. Stated in the
            # report itself so a copied-out number carries its own units.
            "parameter_count_convention": "actual",
            "actual_total_parameters": self.total_params_actual,
            "nominal_mha_equivalent_parameters": self.total_params_mha,
            "core_lm_parameters": {
                "total_actual": core_total,
                "non_embedding_actual": self.core_non_embedding_params_actual,
                "total_mha_convention": self.embedding_params + self.core_non_embedding_params_mha,
                "non_embedding_mha_convention": self.core_non_embedding_params_mha,
                "embedding": self.embedding_params,
                "embedding_fraction_of_total": (
                    self.embedding_params / self.total_params_actual
                ),
            },
            "auxiliary_train_time_parameters": self.auxiliary_train_time_params,
            "inference_system_parameters": 0,
            "shapes": {
                "d_model": self.d_model,
                "n_layers": self.n_layers,
                "ffn_hidden": self.ffn_hidden,
                "n_heads": self.n_heads,
                "n_kv_heads": self.n_kv_heads,
                "head_dim": self.head_dim,
                "kv_dim": self.kv_dim,
                "vocab_size": self.vocab_size,
                "native_context": self.native_context,
                "rope_theta": self.rope_theta,
                "mixer": self.mixer,
                "global_attention_layers": list(self.attention_layer_indices),
                "local_attention_layers": list(self.local_attention_layer_indices),
                "sliding_window": self.sliding_window,
                "mla_q_lora_rank": self.mla_q_lora_rank_resolved,
                "mla_kv_lora_rank": self.mla_kv_lora_rank_resolved,
                "mla_qk_rope_dim": self.mla_qk_rope_dim_resolved,
                "mla_v_head_dim": self.mla_v_head_dim_resolved,
                "mla_cache_elements_per_token_per_layer": (
                    self.mla_cache_elements_per_token_per_layer if self.mixer == "mla" else None
                ),
                "mtp_depth": self.mtp_depth,
                "mtp_loss_weight": self.mtp_loss_weight,
            },
            "flops": self.flops_per_token(),
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # qk_norm arrived after runs were already checkpointed. Omitting it when
        # off keeps their identity hash, and so their resume, unchanged.
        if not data["qk_norm"]:
            del data["qk_norm"]
        # Same for doc masking: absent when off, so earlier runs keep their identity.
        if data.get("doc_mask_token_id") is None:
            data.pop("doc_mask_token_id", None)
        return data


@dataclass(frozen=True)
class LadderRung:
    """A rung as declared in the ladder file: the model plus the run-level
    parameters that belong to the rung rather than to the architecture."""

    model: ModelConfig
    global_batch_tokens: int
    profile_context: int
    expected_params_mha: dict[str, int]
    derivation_note: str


def load_ladder(path: str | Path | None = None) -> dict[str, Any]:
    with Path(path or LADDER_PATH).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def rung(name: str, path: str | Path | None = None) -> LadderRung:
    """Resolve one rung by name, e.g. rung("40M")."""
    ladder = load_ladder(path)
    if name not in ladder["rungs"]:
        raise KeyError(
            f"unknown rung {name!r}; ladder declares {sorted(ladder['rungs'])}"
        )
    spec = ladder["rungs"][name]
    model = ModelConfig(
        name=name,
        vocab_size=ladder["vocab_size"],
        d_model=spec["d_model"],
        n_layers=spec["n_layers"],
        ffn_hidden=spec["ffn_hidden"],
        n_heads=spec["n_heads"],
        n_kv_heads=spec["n_kv_heads"],
        head_dim=ladder["head_dim"],
        native_context=spec["native_context"],
        rope_theta=float(spec["rope_theta"]),
        tie_word_embeddings=ladder["tie_word_embeddings"],
        z_loss_coeff=float(ladder["precision"]["z_loss_coeff"]),
        init_std=float(ladder["initialization"]["linear_std"]),
        qk_norm=bool(spec.get("qk_norm", False)),
    )
    return LadderRung(
        model=model,
        global_batch_tokens=spec["global_batch_tokens"],
        profile_context=spec["profile_context"],
        expected_params_mha=spec["expected_params_mha"],
        derivation_note=spec.get("derivation_note", ""),
    )


def all_rungs(path: str | Path | None = None) -> dict[str, LadderRung]:
    ladder = load_ladder(path)
    return {name: rung(name, path) for name in ladder["rungs"]}
