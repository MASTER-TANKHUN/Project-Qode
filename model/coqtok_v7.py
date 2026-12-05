"""Frozen CoQTok-v7 shape used by the final 40M package comparison.

The source of truth is ``FinalTokenizer/10_COQTOK_V6.md`` sections 15-16.
Section 16 measured a matched-parameter depth Pareto and moved the default
away from an unsupported deep shape: L=8 and L=24 were tied within the
pre-registered ~0.5% quality tolerance while L=8 was 2.5x faster.  The 40M
arm therefore uses the *measured* L8 x d512 point, with the same 8/3 SwiGLU
rounding (1344) as that experiment.

This module is deliberately a versioned factory rather than another collection
of CLI defaults.  A production command, a benchmark loader, and a test all get
the exact same object, so a later flag edit cannot silently turn "v7" into a
different architecture.
"""

from __future__ import annotations

from typing import Any

from .config import ModelConfig, rung


SPEC_VERSION = "CoQTok-v7-40M-2026-08-22"
SPEC_SOURCE = "FinalTokenizer/10_COQTOK_V6.md sections 15-16"

# QTok V2's frozen semantic control ids.
ANCHOR_START_TOKEN_ID = 11  # <|im_start|>
ANCHOR_END_TOKEN_ID = 12  # <|im_end|>

# Exact measured-shape adaptation of section 16 to the CoQTok blocks.
V7_SHAPE: dict[str, Any] = {
    "n_layers": 8,
    "d_model": 512,
    "ffn_hidden": 1344,  # round(8/3 * 512) to a multiple of 64
    "n_heads": 8,
    "n_kv_heads": 2,  # retained for config/accounting parity; MLA compresses jointly
    "head_dim": 64,
    "mixer": "mla",
    "attention_every_n": 8,  # seven local layers, final layer global
    "sliding_window": 1024,
    "mla_kv_lora_rank": 128,
    # d/5 is 102.4.  128 is the nearest head-aligned rank and is closer than 64.
    "mla_q_lora_rank": 128,
    "mla_qk_rope_dim": 64,
    "mla_v_head_dim": 64,
    "anchor_start_token_id": ANCHOR_START_TOKEN_ID,
    "anchor_end_token_id": ANCHOR_END_TOKEN_ID,
    "anchor_max_tokens": 256,
    "mtp_depth": 6,
    # v7 fixes the depth but not the coefficient.  0.1 is retained from the
    # already-tested DeepSeek-style auxiliary recipe and is explicitly recorded.
    "mtp_loss_weight": 0.1,
}

EXPECTED_CORE_PARAMETERS = 30_419_456
EXPECTED_AUXILIARY_PARAMETERS = 19_674_624
EXPECTED_TOTAL_PARAMETERS = 50_094_080


def build_coqtok_v7_40m(
    *,
    tokenizer_id: str = "QTok-16k",
    tokenizer_revision: str = "V2",
    vocab_size: int = 16_384,
    base: ModelConfig | None = None,
) -> ModelConfig:
    """Build and validate the one frozen C-QTok-v7 40M configuration."""
    cfg = (base or rung("40M").model).with_overrides(**V7_SHAPE).bind_tokenizer(
        tokenizer_id, tokenizer_revision, vocab_size
    )
    validate_coqtok_v7_40m(cfg)
    return cfg


def validate_coqtok_v7_40m(cfg: ModelConfig) -> None:
    """Fail closed if a config is labelled v7 but differs from the freeze."""
    expected = {
        **V7_SHAPE,
        "tokenizer_id": "QTok-16k",
        "tokenizer_revision": "V2",
        "vocab_size": 16_384,
        "tie_word_embeddings": True,
    }
    drift = {
        name: {"expected": value, "actual": getattr(cfg, name)}
        for name, value in expected.items()
        if getattr(cfg, name) != value
    }
    if drift:
        rendered = ", ".join(
            f"{name}={item['actual']!r} (expected {item['expected']!r})"
            for name, item in sorted(drift.items())
        )
        raise ValueError(f"{SPEC_VERSION} config drift: {rendered}")

    if cfg.attention_layer_indices != (7,):
        raise ValueError("CoQTok-v7 must have exactly one global trunk layer: final layer 7")
    if cfg.local_attention_layer_indices != tuple(range(7)):
        raise ValueError("CoQTok-v7 must have seven local trunk layers")

    counts = (
        cfg.embedding_params + cfg.core_non_embedding_params_actual,
        cfg.auxiliary_train_time_params,
        cfg.total_params_actual,
    )
    expected_counts = (
        EXPECTED_CORE_PARAMETERS,
        EXPECTED_AUXILIARY_PARAMETERS,
        EXPECTED_TOTAL_PARAMETERS,
    )
    if counts != expected_counts:
        raise ValueError(
            f"{SPEC_VERSION} parameter drift: core/aux/total={counts}, "
            f"expected {expected_counts}"
        )


def spec_receipt(cfg: ModelConfig) -> dict[str, Any]:
    """Machine-readable record of measured, chosen, and deliberately absent pieces."""
    validate_coqtok_v7_40m(cfg)
    return {
        "spec_version": SPEC_VERSION,
        "source": SPEC_SOURCE,
        "frozen_model": cfg.to_dict(),
        "parameter_accounting": cfg.accounting(),
        "decisions": {
            "depth": {
                "value": 8,
                "status": "MEASURED_PARETO_DEFAULT",
                "evidence": "section 16: L8 within 0.55% BpB of L24 and 2.5x faster",
            },
            "mtp": {
                "depth": 6,
                "class_dependent": False,
                "status": "MEASURED_GLOBAL_DEPTH",
            },
            "mtp_loss_weight": {
                "value": 0.1,
                "status": "EXPLICIT_ENGINEERING_CHOICE_NOT_FIXED_BY_V7",
            },
            "mla_q_lora_rank": {
                "value": 128,
                "status": "HEAD_ALIGNED_NEAREST_TO_D_OVER_5",
            },
        },
        "forbidden_or_deferred_in_frozen_checkpoint": {
            "class_router": "REMOVED_V7",
            "class_dependent_mtp": "REMOVED_V7",
            "segment_type_attention_bias": "EXPERIMENTAL_UNMEASURED",
            "calibration_head": "DEFER_UNTIL_PASS_FAIL_LABELS",
            "w4a8_qat_default": "REMOVED_V7",
            "early_exit_drafting": "REMOVED_V7",
            "tcc_pretokenizer": "REMOVED_V7",
            "symbol_grounding": "NEXT_ABLATION_NOT_FROZEN_CORE",
        },
    }
