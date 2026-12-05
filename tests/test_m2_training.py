"""Optimizer schedule, run manifest, and checkpoint/resume exactness.

Master plan §16 Stage A gates architecture research on "checkpoint/resume
exactness", and §7.1 makes validating it a purpose of the 40M rung. The
standard asserted here is the strict one:

    A run stopped at step N and resumed from its step-N checkpoint produces
    bitwise-identical subsequent steps to a run that was never stopped.

Anything weaker -- "close enough", "the curves overlap" -- cannot distinguish a
correct resume from one that silently reseeds the data order or drops the Adam
moments, because both of those also produce a plausible curve.

These run on CPU in fp32. Not a compromise: bf16 on CUDA has non-deterministic
reduction orders, so a bitwise comparison there would fail for reasons that have
nothing to do with resume logic. The state machine under test is device-agnostic.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from m2_harness import (
    SEQ_LEN, VOCAB, build_run, losses_of, opt_cfg, tiny_config, tiny_shards,
)
from train.data_loader import LoaderConfig
from train.manifest import build_manifest, stable_hash
from train.optim import (
    LearningRateNotSet, OptimConfig, build_optimizer, clip_grad_norm,
    lr_at_step, warmup_steps_for,
)
from train.trainer import derive_grad_accum
from model.transformer import build_model


# ---------------------------------------------------------------------------
# LR schedule -- §9A.1
# ---------------------------------------------------------------------------


def test_missing_peak_lr_is_refused():
    """§9A.1 puts peak LR behind the §8.1.1 sweep, and the ladder ships null."""
    with pytest.raises(LearningRateNotSet):
        OptimConfig(peak_lr=None, total_steps=10, warmup_steps=1)
    with pytest.raises(LearningRateNotSet):
        OptimConfig(peak_lr=0.0, total_steps=10, warmup_steps=1)


def test_warmup_is_linear_and_reaches_peak():
    cfg = opt_cfg()
    assert lr_at_step(0, cfg) == pytest.approx(1e-3 / 100)
    assert lr_at_step(49, cfg) == pytest.approx(1e-3 * 50 / 100)
    assert lr_at_step(99, cfg) == pytest.approx(1e-3)


def test_cosine_decays_to_the_specified_floor():
    """§9A.1: cosine decay to 10% of peak -- not to zero."""
    cfg = opt_cfg()
    assert lr_at_step(999, cfg) == pytest.approx(1e-4, rel=1e-3)
    assert lr_at_step(5000, cfg) == pytest.approx(1e-4)  # clamped past the end


def test_schedule_is_monotonic_after_warmup():
    cfg = opt_cfg()
    lrs = [lr_at_step(s, cfg) for s in range(100, 1000)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))


def test_no_step_gets_zero_learning_rate():
    cfg = opt_cfg()
    assert all(lr_at_step(s, cfg) > 0 for s in range(0, 1000, 7))


def test_warmup_respects_the_minimum():
    """§9A.1: ~1% of total tokens, minimum 200 steps."""
    assert warmup_steps_for(1_000_000, 1000) == 200        # 1% of 1000 = 10 -> floor
    assert warmup_steps_for(1_000_000_000, 1000) == 10_000  # 1% dominates


def test_warmup_longer_than_the_run_is_rejected():
    with pytest.raises(ValueError):
        opt_cfg(total_steps=10, warmup_steps=100)


def test_scheduler_lr_is_a_function_of_the_step_only():
    """Set step 500, then 10, then 500 again -- the last must equal the first.

    A scheduler carrying an internal counter would drift here, which is exactly
    what breaks after a resume.
    """
    model = build_model(tiny_config())
    optimizer, sched = build_optimizer(model, opt_cfg())
    a = sched.set_step(500)
    sched.set_step(10)
    assert sched.set_step(500) == a
    assert optimizer.param_groups[0]["lr"] == a


def test_weight_decay_applies_only_to_2d_non_embedding_weights():
    """§9A.1: decay on 2D weights only; 0 on norms, biases, embeddings."""
    model = build_model(tiny_config())
    groups = model.optimizer_param_groups(0.1)
    decay = {id(p) for p in groups[0]["params"]}
    assert groups[0]["weight_decay"] == 0.1 and groups[1]["weight_decay"] == 0.0
    assert id(model.embed_tokens.weight) not in decay
    assert id(model.layers[0].ffn.gate_proj.weight) in decay
    assert id(model.layers[0].attn_norm.weight) not in decay
    total = sum(p.numel() for g in groups for p in g["params"])
    assert total == sum(p.numel() for p in model.parameters())


def test_clip_returns_the_preclip_norm():
    """The logged norm must be the pre-clip one, or it flattens at the threshold
    exactly when instability starts."""
    model = build_model(tiny_config())
    for p in model.parameters():
        p.grad = torch.ones_like(p) * 10.0
    norm = clip_grad_norm(model, 1.0)
    assert norm > 1.0


# ---------------------------------------------------------------------------
# Run manifest
# ---------------------------------------------------------------------------


_SHARED: dict = {}


def _shared(tmp_path):
    """One shard set per test session directory, so manifest comparisons vary
    only the field under test."""
    key = str(tmp_path)
    if key not in _SHARED:
        _SHARED[key] = tiny_shards(tmp_path, name="shared")
    return _SHARED[key]


def manifest_for(tmp_path, **kw):
    shards = kw.pop("shards", None) or tiny_shards(tmp_path, name=kw.pop("shard_name", "m"))
    model_cfg = kw.pop("model_config", tiny_config())
    return build_manifest(
        run_id="test",
        model_config=model_cfg,
        optim_config=opt_cfg(**kw.pop("optim", {})),
        loader_config=LoaderConfig(micro_batch_size=2),
        data_manifest=shards.manifest(),
        precision={"compute_dtype": "bfloat16"},
        training={"total_steps": 10},
        **kw,
    )


def test_config_hash_is_stable_across_dict_ordering():
    a = stable_hash({"x": 1, "y": [1, 2], "z": {"b": 2, "a": 1}})
    b = stable_hash({"z": {"a": 1, "b": 2}, "y": [1, 2], "x": 1})
    assert a == b


def test_notes_do_not_change_the_config_hash(tmp_path):
    """A comment must never change a run's identity, or nobody writes comments."""
    shards = tiny_shards(tmp_path, name="notes")
    plain = manifest_for(tmp_path, shards=shards)
    noted = manifest_for(tmp_path, shards=shards, notes={"why": "smoke test"})
    assert plain.config_hash == noted.config_hash


def test_changing_the_model_changes_the_config_hash(tmp_path):
    a = manifest_for(tmp_path, shards=_shared(tmp_path))
    b = manifest_for(tmp_path, shards=_shared(tmp_path), model_config=tiny_config(n_layers=3))
    assert a.config_hash != b.config_hash
    assert any("model" in d for d in b.diff_identity(a))


def test_changing_the_tokenizer_changes_the_config_hash(tmp_path):
    a = manifest_for(tmp_path, shards=_shared(tmp_path))
    b = manifest_for(
        tmp_path, shards=_shared(tmp_path),
        model_config=tiny_config().bind_tokenizer("other", "r9", VOCAB),
    )
    assert a.config_hash != b.config_hash


def test_diff_identity_explains_the_difference(tmp_path):
    a = manifest_for(tmp_path, shards=_shared(tmp_path))
    b = manifest_for(tmp_path, shards=_shared(tmp_path), optim={"peak_lr": 5e-4})
    diff = b.diff_identity(a)
    assert any("optimizer" in d for d in diff)


# ---------------------------------------------------------------------------
# Grad accumulation -- §9A.2, batch size in tokens
# ---------------------------------------------------------------------------


def test_grad_accum_reports_the_achieved_token_count():
    """The target rarely divides evenly. §9A.2 cares about the effective batch,
    so the achieved number is what gets reported, not the requested one."""
    accum, achieved = derive_grad_accum(100_000, 4, 2048)
    assert accum == 12 and achieved == 98_304
    accum, achieved = derive_grad_accum(8192, 4, 2048)
    assert accum == 1 and achieved == 8192


def test_grad_accum_is_at_least_one():
    accum, achieved = derive_grad_accum(100, 4, 2048)
    assert accum == 1 and achieved == 8192


# ---------------------------------------------------------------------------
# The loop, end to end
#
# Checkpoint and resume have their own module (test_m2_checkpointing.py); what
# is asserted here is that the loop runs, accounts for its tokens exactly, and
# produces the same numbers twice.
# ---------------------------------------------------------------------------


def test_full_trainer_loop_runs_and_records(tmp_path):
    trainer = build_run(tmp_path, "k", steps=4)
    report = trainer.preflight()
    assert report["tokenizer_lock"] == "OK"
    assert report["parameters"]["total_measured"] == report["parameters"]["total_analytic"]

    state = trainer.train()
    assert state.step == 4
    assert state.supervised_tokens == 4 * trainer.grad_accum * 2 * (SEQ_LEN - 1)
    assert (trainer.run_dir / "metrics.jsonl").exists()


def test_trainer_adds_external_byte_kd_as_a_weighted_auxiliary(tmp_path):
    class FakeDistiller:
        loss_weight = 0.05

        def preflight(self):
            return {"algorithm": "fake-k4", "prefix_bytes": 4}

        def compute_loss(self, **kwargs):
            hidden = kwargs["student_hidden"]
            # Depends on student hidden so the test also proves the external
            # objective remains connected to model gradients.
            loss = hidden.float().square().mean()
            return loss, {"byte_kd_positions": 3.0}

    trainer = build_run(tmp_path, "kd", steps=2)
    trainer.distiller = FakeDistiller()
    assert trainer.preflight()["byte_marginal_distillation"]["prefix_bytes"] == 4
    trainer.optimizer.zero_grad(set_to_none=True)
    total = trainer._micro_step(1.0)
    parts = trainer._last_micro_loss_components
    assert total > parts["ntp_loss"]
    assert parts["byte_kd_weighted_loss"] == pytest.approx(
        0.05 * parts["byte_kd_loss"]
    )
    assert parts["byte_kd_positions"] == 3.0
    assert any(parameter.grad is not None for parameter in trainer.model.parameters())


def test_preflight_catches_a_tokenizer_mismatch(tmp_path):
    trainer = build_run(tmp_path, "pf")
    trainer.preflight()  # matching binding passes
    trainer.model_config = tiny_config().bind_tokenizer("other_tok", "r1", VOCAB)
    with pytest.raises(Exception, match="tokenizer"):
        trainer.preflight()


def test_two_identical_runs_are_bitwise_identical(tmp_path):
    """Reproducibility: same config, same seed, same data -> same losses.

    Weaker than the resume test but catches a different class of bug -- an
    uncontrolled source of randomness in construction or in the step itself,
    which resume-from-checkpoint would hide because both halves would inherit it
    from the restored RNG state.
    """
    shards = tiny_shards(tmp_path, name="repro")
    a = losses_of(build_run(tmp_path, "r1", shards=shards), 5)
    b = losses_of(build_run(tmp_path, "r2", shards=shards), 5)
    assert a == pytest.approx(b, abs=0.0)


def test_manifest_config_hash_is_reproducible(tmp_path):
    """Same inputs -> same run identity, across process-independent fields.

    The context hash (host, driver, timestamp) is deliberately excluded: it
    changes between runs that are legitimately the same run.
    """
    shards = tiny_shards(tmp_path, name="hash")
    a = build_run(tmp_path, "h1", shards=shards).manifest
    b = build_run(tmp_path, "h2", shards=shards).manifest
    assert a.config_hash == b.config_hash
    assert a.diff_identity(b) == []
