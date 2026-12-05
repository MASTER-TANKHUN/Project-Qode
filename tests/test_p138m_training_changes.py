"""The p138m changes: QK-norm, native GQA, bf16 CE backward, WSD, eval without z-loss."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.chunked_ce import chunked_cross_entropy, reference_cross_entropy  # noqa: E402
from model.config import rung  # noqa: E402
from model.transformer import build_model  # noqa: E402
from train.manifest import build_manifest  # noqa: E402
from train.optim import OptimConfig, lr_at_step  # noqa: E402


def small(**overrides):
    base = rung("40M").model.with_overrides(
        d_model=128, n_layers=2, ffn_hidden=256, n_heads=4, n_kv_heads=2, head_dim=32,
        native_context=64,
    )
    return base.with_overrides(**overrides).bind_tokenizer("TEST", "0", 512)


def test_qk_norm_adds_two_head_dim_vectors_per_layer():
    plain, normed = small(), small(qk_norm=True)
    count = lambda cfg: sum(p.numel() for p in build_model(cfg, max_context=64).parameters())
    assert count(normed) - count(plain) == 2 * 2 * 32
    assert count(normed) == normed.total_params_actual
    assert "qk_norm" not in plain.to_dict()          # legacy identity unchanged
    assert normed.to_dict()["qk_norm"] is True


def test_native_gqa_matches_repeated_heads():
    torch.manual_seed(0)
    model = build_model(small(qk_norm=True), max_context=64).eval()
    ids = torch.randint(0, 512, (2, 48))
    attention = [layer.mixer for layer in model.layers]
    for module in attention:
        module.native_gqa = False
    repeated = model(ids)["logits"]
    for module in attention:
        module.native_gqa = True
    native = model(ids)["logits"]
    torch.testing.assert_close(native, repeated, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16 matmuls need CUDA")
def test_bf16_backward_tracks_the_fp32_reference():
    torch.manual_seed(0)
    hidden = torch.randn(4096, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = (0.02 * torch.randn(16_384, 256, device="cuda")).requires_grad_()
    targets = torch.randint(0, 16_384, (4096,), device="cuda")
    targets[::7] = -100
    chunked_cross_entropy(hidden, weight, targets, chunk_size=1024, z_loss_coeff=1e-4).backward()
    got_h, got_w = hidden.grad.float(), weight.grad
    hidden.grad = weight.grad = None
    ref_hidden = hidden.detach().float().requires_grad_()
    reference_cross_entropy(ref_hidden, weight, targets, z_loss_coeff=1e-4).backward()
    for got, want in ((got_h, ref_hidden.grad), (got_w, weight.grad)):
        rel = (got - want).norm() / want.norm()
        assert rel < 1e-2, float(rel)


def test_wsd_holds_peak_then_decays_linearly():
    cfg = OptimConfig(peak_lr=1e-3, total_steps=1000, warmup_steps=100, schedule="wsd",
                      decay_fraction=0.2, final_lr_fraction=0.0)
    assert lr_at_step(0, cfg) == pytest.approx(1e-5)
    assert lr_at_step(100, cfg) == lr_at_step(799, cfg) == 1e-3
    assert lr_at_step(900, cfg) == pytest.approx(5e-4)
    assert lr_at_step(1000, cfg) == pytest.approx(0.0)


def test_cosine_identity_has_no_schedule_key():
    cosine = OptimConfig(peak_lr=1e-3, total_steps=10, warmup_steps=1)
    wsd = OptimConfig(peak_lr=1e-3, total_steps=10, warmup_steps=1, schedule="wsd")
    loader = type("L", (), {"micro_batch_size": 1, "seed": 0, "shuffle": True, "drop_last": True})()
    make = lambda optim: build_manifest(run_id="t", model_config=small(), optim_config=optim,
                                        loader_config=loader, data_manifest={}, precision={},
                                        training={}).identity["optimizer"]
    assert "schedule" not in make(cosine)
    assert make(wsd)["schedule"] == "wsd"


def test_eval_loss_is_plain_cross_entropy():
    torch.manual_seed(0)
    cfg = small().with_overrides(z_loss_coeff=0.5)
    model = build_model(cfg, max_context=64)
    ids = torch.randint(0, 512, (2, 33))
    inputs, labels = ids[:, :-1], ids[:, 1:]
    with torch.no_grad():
        model.train()
        trained = model(inputs, labels=labels)["ntp_loss"]
        model.eval()
        evaluated = model(inputs, labels=labels)["ntp_loss"]
        logits = model(inputs)["logits"]
    plain = torch.nn.functional.cross_entropy(logits.reshape(-1, 512).float(), labels.reshape(-1))
    torch.testing.assert_close(evaluated, plain, rtol=1e-5, atol=1e-5)
    assert trained > evaluated
