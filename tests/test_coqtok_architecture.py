"""CoQTok MLA, anchored windows, and sequential MTP invariants."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import model.transformer as transformer_module
from model.config import ModelConfig, rung
from model.coqtok_v7 import (
    EXPECTED_AUXILIARY_PARAMETERS,
    EXPECTED_CORE_PARAMETERS,
    EXPECTED_TOTAL_PARAMETERS,
    build_coqtok_v7_40m,
    spec_receipt,
)
from model.layers import build_anchored_local_attention_mask
from model.transformer import build_model
from model.chunked_ce import chunked_cross_entropy


def tiny_coqtok(**overrides) -> ModelConfig:
    cfg = ModelConfig(
        name="tiny-coqtok",
        vocab_size=128,
        d_model=32,
        n_layers=2,
        ffn_hidden=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        native_context=32,
        rope_theta=10_000,
        mixer="mla",
        attention_every_n=2,
        sliding_window=4,
        mla_q_lora_rank=8,
        mla_kv_lora_rank=16,
        mla_qk_rope_dim=8,
        mla_v_head_dim=8,
        anchor_start_token_id=11,
        anchor_end_token_id=12,
        anchor_max_tokens=8,
        mtp_depth=2,
        mtp_loss_weight=0.1,
        tokenizer_id="QTok-16k",
        tokenizer_revision="V2",
    )
    return cfg.with_overrides(**overrides) if overrides else cfg


def test_anchored_mask_is_causal_window_union_latest_semantic_segment():
    ids = torch.tensor(
        [
            [9, 11, 50, 51, 12, 60, 61, 62],
            [9, 10, 20, 21, 22, 23, 24, 25],
        ]
    )
    mask = build_anchored_local_attention_mask(
        ids,
        window=3,
        anchor_start_token_id=11,
        anchor_end_token_id=12,
        anchor_max_tokens=8,
    )[:, 0]

    assert mask[0, 7].nonzero().flatten().tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert mask[1, 7].nonzero().flatten().tolist() == [5, 6, 7]
    assert not bool(mask[:, torch.triu(torch.ones(8, 8, dtype=torch.bool), diagonal=1)].any())


def test_packed_rows_switch_to_each_documents_own_instruction_anchor():
    ids = torch.tensor([[9, 11, 20, 12, 30, 31, 11, 40, 41, 12, 50, 51]])
    mask = build_anchored_local_attention_mask(
        ids,
        window=3,
        anchor_start_token_id=11,
        anchor_end_token_id=12,
        anchor_max_tokens=8,
    )[0, 0]
    assert mask[5].nonzero().flatten().tolist() == [1, 2, 3, 4, 5]
    assert mask[11].nonzero().flatten().tolist() == [6, 7, 8, 9, 10, 11]
    assert not bool(mask[11, 1])


def test_mla_forward_is_causal_and_parameter_accounting_is_exact():
    torch.manual_seed(7)
    cfg = tiny_coqtok(mtp_depth=0, mtp_loss_weight=0.0)
    model = build_model(cfg).eval()
    report = model.parameter_report()
    assert report["total_measured"] == report["total_analytic"]
    assert report["non_embedding_measured"] == report["non_embedding_analytic"]

    prefix = torch.tensor([[1, 20, 21, 22, 23]])
    a = torch.cat((prefix, torch.tensor([[30, 31, 32]])), dim=1)
    b = torch.cat((prefix, torch.tensor([[80, 81, 82]])), dim=1)
    with torch.no_grad():
        logits_a = model(a)["logits"][:, : prefix.shape[1]]
        logits_b = model(b)["logits"][:, : prefix.shape[1]]
    torch.testing.assert_close(logits_a, logits_b, atol=0.0, rtol=0.0)


def test_local_global_pattern_is_anchored_on_final_layer():
    cfg = rung("40M").model.with_overrides(
        mixer="mla", attention_every_n=8, sliding_window=1024
    )
    assert cfg.attention_layer_indices == (3, 11)
    assert cfg.local_attention_layer_indices == (0, 1, 2, 4, 5, 6, 7, 8, 9, 10)
    model = build_model(cfg)
    assert [layer.mixer.uses_local_attention for layer in model.layers] == [
        True, True, True, False, True, True, True, True, True, True, True, False
    ]


def test_mtp_targets_are_shifted_sequentially(monkeypatch):
    calls: list[torch.Tensor] = []

    def fake_ce(hidden, weight, labels, **kwargs):
        calls.append(labels.detach().clone())
        return hidden.sum() * 0 + labels.float().mean()

    monkeypatch.setattr(transformer_module, "chunked_cross_entropy", fake_ce)
    model = build_model(tiny_coqtok(sliding_window=None))
    inputs = torch.tensor([[1, 20, 21, 22, 23, 24]])
    labels = torch.tensor([[20, 21, 22, 23, 24, 2]])
    output = model(inputs, labels=labels)

    assert len(calls) == 3
    torch.testing.assert_close(calls[0], labels)
    torch.testing.assert_close(calls[1], labels[:, 1:])
    torch.testing.assert_close(calls[2], labels[:, 2:])
    expected_mtp = torch.stack((labels[:, 1:].float().mean(), labels[:, 2:].float().mean())).mean()
    torch.testing.assert_close(output["mtp_loss"], expected_mtp)
    torch.testing.assert_close(output["loss"], output["ntp_loss"] + 0.1 * expected_mtp)


def test_eval_can_skip_auxiliary_mtp_work(monkeypatch):
    calls = 0

    def fake_ce(hidden, weight, labels, **kwargs):
        nonlocal calls
        calls += 1
        return hidden.sum() * 0 + labels.float().mean()

    monkeypatch.setattr(transformer_module, "chunked_cross_entropy", fake_ce)
    model = build_model(tiny_coqtok())
    inputs = torch.tensor([[1, 20, 21, 22, 23, 24]])
    labels = torch.tensor([[20, 21, 22, 23, 24, 2]])
    output = model(inputs, labels=labels, compute_auxiliary_loss=False)
    assert calls == 1
    assert set(output) == {"loss", "ntp_loss"}


def test_training_can_return_normalized_hidden_states_for_external_kd():
    model = build_model(tiny_coqtok())
    inputs = torch.tensor([[1, 20, 21, 22, 23, 24]])
    labels = torch.tensor([[20, 21, 22, 23, 24, 2]])
    output = model(inputs, labels=labels, return_hidden_states=True)
    assert output["hidden_states"].shape == (*inputs.shape, model.cfg.d_model)
    assert output["hidden_states"].requires_grad


def test_mtp_draft_exposes_ntp_plus_fixed_sequential_depth():
    model = build_model(tiny_coqtok(mtp_depth=2))
    inputs = torch.tensor([[1, 20, 21, 22, 23]])
    drafted = model.mtp_draft(inputs)
    assert drafted.shape == (1, 3)  # t+1 from NTP, then two MTP modules
    assert torch.all((drafted >= 0) & (drafted < model.cfg.vocab_size))
    limited = model.mtp_draft(inputs, max_additional_tokens=1)
    assert limited.shape == (1, 2)


def test_final_two_arm_parameter_lock():
    base = rung("40M").model
    legacy = base.bind_tokenizer("Modern-32k", "V2-plain", 32768)
    coqtok = build_coqtok_v7_40m(base=base)

    assert legacy.total_params_actual == 31_466_880
    assert coqtok.total_params_actual == EXPECTED_TOTAL_PARAMETERS
    assert (
        coqtok.embedding_params + coqtok.core_non_embedding_params_actual
        == EXPECTED_CORE_PARAMETERS
    )
    assert coqtok.auxiliary_train_time_params == EXPECTED_AUXILIARY_PARAMETERS
    assert coqtok.mla_cache_elements_per_token_per_layer == 192
    assert coqtok.attention_layer_indices == (7,)
    assert coqtok.local_attention_layer_indices == tuple(range(7))

    receipt = spec_receipt(coqtok)
    assert receipt["decisions"]["mtp"]["class_dependent"] is False
    assert receipt["forbidden_or_deferred_in_frozen_checkpoint"]["class_router"] == "REMOVED_V7"


def test_chunked_ce_backward_accepts_bf16_hidden_with_fp32_tied_weight():
    torch.manual_seed(19)
    hidden = torch.randn(13, 16, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(128, 16, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, 128, (13,))
    loss = chunked_cross_entropy(hidden, weight, targets, chunk_size=5)
    loss.backward()
    assert torch.isfinite(loss)
    assert hidden.grad is not None and hidden.grad.dtype == torch.bfloat16
    assert weight.grad is not None and weight.grad.dtype == torch.float32
    assert torch.isfinite(hidden.grad.float()).all()
    assert torch.isfinite(weight.grad).all()

    ref_hidden = hidden.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    ref_logits = (ref_hidden @ ref_weight.to(torch.bfloat16).t()).float()
    ref_loss = F.cross_entropy(ref_logits, targets)
    ref_loss.backward()
    torch.testing.assert_close(loss, ref_loss, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(
        hidden.grad.float(), ref_hidden.grad.float(), atol=2e-3, rtol=2e-2
    )
    torch.testing.assert_close(weight.grad, ref_weight.grad, atol=2e-3, rtol=2e-2)
