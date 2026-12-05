"""Correctness and storage invariants for GQA and absorbed MLA KV caches."""

from __future__ import annotations

import torch

from model.config import ModelConfig
from model.transformer import build_model


def tiny_config(mixer: str) -> ModelConfig:
    common = dict(
        name=f"tiny-{mixer}",
        vocab_size=128,
        d_model=32,
        n_layers=2,
        ffn_hidden=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        native_context=32,
        rope_theta=10_000,
        mixer=mixer,
        tokenizer_id="test",
        tokenizer_revision="test",
    )
    if mixer == "mla":
        common.update(
            attention_every_n=2,
            sliding_window=4,
            mla_q_lora_rank=8,
            mla_kv_lora_rank=16,
            mla_qk_rope_dim=8,
            mla_v_head_dim=8,
            anchor_start_token_id=11,
            anchor_end_token_id=12,
            anchor_max_tokens=8,
        )
    return ModelConfig(**common)


def _sequence() -> torch.Tensor:
    # Positions 1..4 are the retained semantic instruction; at the end,
    # positions 9..11 are the recent W-1 keys required by the next query.
    return torch.tensor([[9, 11, 50, 51, 12, 60, 61, 62, 63, 64, 65, 66]])


def test_gqa_cached_prefill_and_incremental_logits_match_uncached():
    torch.manual_seed(41)
    model = build_model(tiny_config("gqa")).eval()
    ids = _sequence()
    expected = model(ids)["logits"]

    prefill = model.forward_cached(ids)
    torch.testing.assert_close(prefill["logits"], expected, atol=2e-6, rtol=2e-5)
    cache = prefill["cache"]
    assert cache.stored_tokens_per_layer == (ids.shape[1], ids.shape[1])
    for state in cache.layers:
        assert state is not None and state.kind == "gqa"
        assert state.key is not None and state.value is not None
        assert state.key.shape[1] == model.cfg.n_kv_heads

    cache = model.new_kv_cache()
    pieces = [model.forward_cached(ids[:, i : i + 1], cache)["logits"] for i in range(ids.shape[1])]
    actual = torch.cat(pieces, dim=1)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)


def test_mla_absorbed_cache_matches_uncached_across_chunk_boundaries():
    torch.manual_seed(43)
    model = build_model(tiny_config("mla")).eval()
    ids = _sequence()
    expected = model(ids)["logits"]

    cache = model.new_kv_cache()
    chunks = (ids[:, :7], ids[:, 7:10], ids[:, 10:])
    actual = torch.cat(
        [model.forward_cached(chunk, cache)["logits"] for chunk in chunks], dim=1
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    local, global_ = cache.layers
    assert local is not None and global_ is not None
    assert local.kind == global_.kind == "mla"
    assert local.key is None and local.value is None
    assert local.latent is not None and local.rope is not None
    assert local.latent.shape[-1] == model.cfg.mla_kv_lora_rank_resolved
    assert local.rope.shape[-1] == model.cfg.mla_qk_rope_dim_resolved
    assert local.positions.tolist() == [1, 2, 3, 4, 9, 10, 11]
    assert global_.positions.tolist() == list(range(ids.shape[1]))


def test_mla_tokenwise_cache_is_exact_and_bounded_by_window_plus_anchor():
    torch.manual_seed(47)
    model = build_model(tiny_config("mla")).eval()
    ids = _sequence()
    expected = model(ids)["logits"]
    cache = model.new_kv_cache()
    outputs = []
    for index in range(ids.shape[1]):
        outputs.append(model.forward_cached(ids[:, index : index + 1], cache)["logits"])
        local = cache.layers[0]
        assert local is not None
        assert local.tokens <= model.cfg.sliding_window + model.cfg.anchor_max_tokens
    actual = torch.cat(outputs, dim=1)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


def test_cache_rejects_cross_model_reuse_and_context_overflow():
    first = build_model(tiny_config("gqa")).eval()
    second = build_model(tiny_config("gqa")).eval()
    cache = first.new_kv_cache()
    first.forward_cached(torch.tensor([[1, 2]]), cache)
    try:
        second.forward_cached(torch.tensor([[3]]), cache)
    except ValueError as error:
        assert "different model" in str(error)
    else:
        raise AssertionError("cross-model cache reuse was accepted")

    cache = first.new_kv_cache()
    try:
        first.forward_cached(torch.ones((1, 33), dtype=torch.long), cache)
    except ValueError as error:
        assert "exceeds model context" in str(error)
    else:
        raise AssertionError("context overflow was accepted")

