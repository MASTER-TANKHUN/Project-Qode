"""Checkpoint durability and resume exactness.

The standard asserted here:

    A run stopped at step N and resumed from its step-N checkpoint continues as
    the same run -- bitwise-identical subsequent steps, the same data position,
    the same optimizer moments, the same RNG streams, and preserved history.

Anything weaker ("the curves overlap") cannot distinguish a correct resume from
one that silently reseeds the data order or drops the Adam moments, because both
produce a plausible curve. Every exactness test therefore has a negative control
somewhere in this file: if dropping the thing under test does *not* break the
comparison, the comparison was not measuring it.

Numbered comments map to the required-test list in the task these were written
for, so coverage can be checked without reading every assertion.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from m2_harness import (
    SEQ_LEN, VOCAB, adam_moments, build_run, losses_of, moments_equal, rng_draw,
    tiny_config, tiny_shards, weights_equal,
)
from train.checkpoint import (
    Checkpoint, CheckpointError, CheckpointStore, IdentityMismatch, IntegrityError,
    build_identity, compare_identity, format_resume_report, load_checkpoint,
    resolve_resume_target, write_checkpoint,
)
from train.history import TrainingHistory


def save_at(trainer, step=None):
    """Save the trainer's current state through the store."""
    return trainer._save(step if step is not None else trainer.state.step)


# ===========================================================================
# 1, 2, 3, 4, 7 -- exact resume
# ===========================================================================


def test_1_uninterrupted_matches_checkpoint_resume(tmp_path):
    """Losses after the resume point must match the run that never stopped."""
    shards = tiny_shards(tmp_path, name="exact")
    reference = losses_of(build_run(tmp_path, "a", shards=shards), 8)

    stopped = build_run(tmp_path, "b", shards=shards)
    first = losses_of(stopped, 4)
    assert first == pytest.approx(reference[:4], abs=0.0)
    save_at(stopped)

    # Fresh objects, different init seed: everything that matters must come
    # from the checkpoint, not from having been the same process.
    resumed = build_run(tmp_path, "c", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    assert resumed.resume("latest") is not None

    assert losses_of(resumed, 4) == pytest.approx(reference[4:], abs=0.0)


def test_2_resumed_model_weights_match(tmp_path):
    shards = tiny_shards(tmp_path, name="w")
    stopped = build_run(tmp_path, "a", shards=shards)
    losses_of(stopped, 3)
    save_at(stopped)

    resumed = build_run(tmp_path, "b", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    assert not weights_equal(stopped.model, resumed.model)  # differently seeded
    resumed.resume("latest")
    assert weights_equal(stopped.model, resumed.model)


def test_3_optimizer_moments_match(tmp_path):
    """Adam's exp_avg, exp_avg_sq and per-parameter step count."""
    shards = tiny_shards(tmp_path, name="m")
    stopped = build_run(tmp_path, "a", shards=shards)
    losses_of(stopped, 3)
    save_at(stopped)
    expected = adam_moments(stopped.optimizer)
    assert expected, "test is vacuous if the optimizer has no moments yet"

    resumed = build_run(tmp_path, "b", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    resumed.resume("latest")
    assert moments_equal(expected, adam_moments(resumed.optimizer))


def test_4_scheduler_position_matches(tmp_path):
    """The LR is a pure function of the step, so restoring the step restores the
    schedule -- but only if the step itself survived."""
    shards = tiny_shards(tmp_path, name="s")
    stopped = build_run(tmp_path, "a", shards=shards)
    losses_of(stopped, 3)
    save_at(stopped)

    resumed = build_run(tmp_path, "b", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    resumed.resume("latest")
    assert resumed.state.step == stopped.state.step == 3
    # The LR is a pure function of the step, so agreeing on the step is what
    # agreeing on the schedule means -- asserted at the resumed position and at
    # an arbitrary other one.
    assert resumed.scheduler.set_step(resumed.state.step) == stopped.scheduler.set_step(stopped.state.step)
    assert resumed.scheduler.set_step(37) == stopped.scheduler.set_step(37)


def test_7_step_and_token_counters_are_exact(tmp_path):
    shards = tiny_shards(tmp_path, name="t")
    stopped = build_run(tmp_path, "a", shards=shards)
    losses_of(stopped, 5)
    save_at(stopped)

    resumed = build_run(tmp_path, "b", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    resumed.resume("latest")
    for attr in ("step", "micro_steps", "tokens_seen", "supervised_tokens", "sequences_seen"):
        assert getattr(resumed.state, attr) == getattr(stopped.state, attr), attr
    assert resumed.state.supervised_tokens == 5 * 2 * (SEQ_LEN - 1)


# ===========================================================================
# 5 -- RNG streams
# ===========================================================================


def test_5_rng_sequences_match_after_resume(tmp_path):
    """All four streams. A resume that reseeds produces a different sample path
    for anything stochastic -- dropout, augmentation, sampling."""
    shards = tiny_shards(tmp_path, name="rng")
    stopped = build_run(tmp_path, "a", shards=shards)
    losses_of(stopped, 2)
    save_at(stopped)
    expected = rng_draw()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    resumed = build_run(tmp_path, "b", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    assert rng_draw() != expected  # perturbed, so the test is not vacuous
    resumed.resume("latest")
    assert rng_draw() == expected


def test_5b_skipping_rng_restore_changes_the_stream(tmp_path):
    """Negative control for the test above."""
    shards = tiny_shards(tmp_path, name="rng2")
    stopped = build_run(tmp_path, "a", shards=shards)
    losses_of(stopped, 2)
    save_at(stopped)
    expected = rng_draw()

    resumed = build_run(tmp_path, "b", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    load_checkpoint(
        resumed.store.latest(), model=resumed.model, optimizer=resumed.optimizer,
        loader=resumed.loader, current_identity=resumed.identity(), restore_rng=False,
    )
    assert rng_draw() != expected


def test_5c_cuda_rng_state_is_captured_for_every_device():
    from train.checkpoint import capture_rng_state

    state = capture_rng_state()
    assert {"python", "numpy", "torch_cpu"} <= set(state)
    if torch.cuda.is_available():
        assert len(state["torch_cuda"]) == torch.cuda.device_count()


# ===========================================================================
# 6 -- the data cursor
# ===========================================================================


def sequences_seen(trainer, n_batches):
    return [trainer.loader.next_batch()[0].clone() for _ in range(n_batches)]


def test_6_dataloader_resumes_with_no_skipped_or_repeated_data(tmp_path):
    shards = tiny_shards(tmp_path, name="cur")
    reference = build_run(tmp_path, "a", shards=shards)
    all_batches = sequences_seen(reference, 10)

    stopped = build_run(tmp_path, "b", shards=shards)
    first = sequences_seen(stopped, 4)
    assert all(torch.equal(x, y) for x, y in zip(first, all_batches[:4]))
    stopped.state.step = 4
    save_at(stopped)

    resumed = build_run(tmp_path, "c", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    resumed.resume("latest")
    rest = sequences_seen(resumed, 6)

    # Nothing skipped and nothing repeated: the concatenation is exactly the
    # uninterrupted stream.
    assert all(torch.equal(x, y) for x, y in zip(rest, all_batches[4:]))
    seen = torch.cat([b.reshape(-1) for b in first + rest])
    straight = torch.cat([b.reshape(-1) for b in all_batches])
    assert torch.equal(seen, straight)


def test_6b_cursor_names_a_concrete_position(tmp_path):
    """A resume report saying "sequences_consumed: 4194304" is not something a
    human can check. Shard id, row and epoch are."""
    shards = tiny_shards(tmp_path, name="cur2", n_seq=64)
    trainer = build_run(tmp_path, "a", shards=shards)
    trainer.loader.next_batch()
    cursor = trainer.loader.cursor()

    assert cursor["sequences_consumed"] == 2
    assert cursor["epoch"] == 0 and cursor["offset_in_epoch"] == 2
    assert cursor["shard_id"] == "cur2"
    assert 0 <= cursor["index_within_shard"] < 64
    assert cursor["shuffle_state"]["kind"] == "derived_permutation"
    assert cursor["shuffle_state"]["seed"] == trainer.loader.cfg.seed


def test_6c_cursor_survives_an_epoch_boundary(tmp_path):
    shards = tiny_shards(tmp_path, name="cur3", n_seq=8)
    stopped = build_run(tmp_path, "a", shards=shards)
    for _ in range(6):  # 8 sequences / mb 2 = 4 batches per epoch
        stopped.loader.next_batch()
    assert stopped.loader.epoch == 1
    save_at(stopped)

    resumed = build_run(tmp_path, "b", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    resumed.resume("latest")
    assert resumed.loader.epoch == 1
    assert resumed.loader.sequences_consumed == stopped.loader.sequences_consumed
    assert torch.equal(resumed.loader.next_batch()[0], stopped.loader.next_batch()[0])


# ===========================================================================
# 8 -- gradient accumulation
# ===========================================================================


def test_8_resume_is_exact_with_gradient_accumulation(tmp_path):
    shards = tiny_shards(tmp_path, name="ga", n_seq=128)
    kw = dict(shards=shards, grad_accum=3, micro_batch=2)
    reference = losses_of(build_run(tmp_path, "a", **kw), 6)
    assert build_run(tmp_path, "chk", **kw).grad_accum == 3

    stopped = build_run(tmp_path, "b", **kw)
    losses_of(stopped, 3)
    save_at(stopped)

    resumed = build_run(tmp_path, "c", seed=999, checkpoint_dir=stopped.store.dir, **kw)
    resumed.resume("latest")
    assert losses_of(resumed, 3) == pytest.approx(reference[3:], abs=0.0)


def test_8b_mid_cycle_gradients_round_trip(tmp_path):
    """A save taken mid-accumulation must restore the partial gradients.

    Without this a mid-cycle resume silently applies a short step, which is an
    untracked change to the effective batch size -- exactly what §9A.2 specifies
    in tokens to prevent.
    """
    shards = tiny_shards(tmp_path, name="mid", n_seq=128)
    kw = dict(shards=shards, grad_accum=3, micro_batch=2)

    stopped = build_run(tmp_path, "a", **kw)
    losses_of(stopped, 2)
    stopped.optimizer.zero_grad(set_to_none=True)
    stopped.state.micro_step_in_cycle = 0
    stopped._micro_step(1 / 3)  # one micro-step into the next cycle
    assert stopped.state.micro_step_in_cycle == 1
    expected = {n: p.grad.clone() for n, p in stopped.model.named_parameters() if p.grad is not None}
    assert expected
    stopped._save(stopped.state.step, mid_cycle=True)

    ckpt = stopped.store.latest()
    assert ckpt.state["has_accumulated_grads"] is True

    resumed = build_run(tmp_path, "b", seed=999, checkpoint_dir=stopped.store.dir, **kw)
    result = resumed.resume("latest")
    assert resumed.state.micro_step_in_cycle == 1
    assert any("mid-cycle" in w for w in result.warnings)
    for name, param in resumed.model.named_parameters():
        if name in expected:
            assert torch.equal(param.grad, expected[name]), name


def test_8c_boundary_saves_carry_no_gradients(tmp_path):
    """At a cycle boundary the gradients have been consumed; persisting them
    would store noise and make the checkpoint larger for nothing."""
    shards = tiny_shards(tmp_path, name="bnd")
    trainer = build_run(tmp_path, "a", shards=shards)
    losses_of(trainer, 2)
    save_at(trainer)
    assert trainer.store.latest().state["has_accumulated_grads"] is False
    assert not (trainer.store.latest().path / "grads.pt").exists()


def test_8d_latest_skips_checkpoint_with_missing_files(tmp_path):
    """Colab died right after promoting step N; Drive never received model.pt.
    `latest` must fall back to the newest complete checkpoint, not crash."""
    shards = tiny_shards(tmp_path, name="miss")
    trainer = build_run(tmp_path, "a", shards=shards)
    losses_of(trainer, 2)
    save_at(trainer)
    good = trainer.store.latest()
    losses_of(trainer, 2)
    save_at(trainer)
    broken = trainer.store.latest()
    assert broken.step > good.step
    (broken.path / "model.pt").unlink()
    assert resolve_resume_target(trainer.store, "latest").path == good.path
    assert not broken.path.exists()
    assert broken.path.with_name(f"broken_{broken.path.name}").exists()


# ===========================================================================
# 9 -- negative control: dropping optimizer state must break exactness
# ===========================================================================


def test_9_dropping_optimizer_state_breaks_exact_resume(tmp_path):
    """If resume passed without the Adam moments, test 1 would not be measuring
    what it claims."""
    shards = tiny_shards(tmp_path, name="neg")
    reference = losses_of(build_run(tmp_path, "a", shards=shards), 8)

    stopped = build_run(tmp_path, "b", shards=shards)
    losses_of(stopped, 4)
    save_at(stopped)

    resumed = build_run(tmp_path, "c", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    result = load_checkpoint(
        resumed.store.latest(), model=resumed.model, optimizer=None,
        loader=resumed.loader, current_identity=resumed.identity(),
    )
    resumed.state = result.state
    resumed.scheduler.set_step(result.state.step)
    assert any("optimizer state not restored" in w for w in result.warnings)
    assert losses_of(resumed, 4) != pytest.approx(reference[4:], abs=0.0)


def test_9b_dropping_the_data_cursor_breaks_exact_resume(tmp_path):
    """Second negative control: the data order is load-bearing too."""
    shards = tiny_shards(tmp_path, name="neg2")
    reference = losses_of(build_run(tmp_path, "a", shards=shards), 8)

    stopped = build_run(tmp_path, "b", shards=shards)
    losses_of(stopped, 4)
    save_at(stopped)

    resumed = build_run(tmp_path, "c", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    resumed.resume("latest")
    resumed.loader.sequences_consumed = 0  # rewind the cursor only
    assert losses_of(resumed, 4) != pytest.approx(reference[4:], abs=0.0)


# ===========================================================================
# 10, 11, 12 -- fail closed on identity
# ===========================================================================


def resume_into(tmp_path, stopped, *, shards=None, model_config=None, **kw):
    other = build_run(
        tmp_path, "other", seed=999, shards=shards if shards is not None else stopped.loader.shards,
        model_config=model_config, checkpoint_dir=stopped.store.dir, **kw
    )
    return other


def test_10_tokenizer_mismatch_fails_closed(tmp_path):
    """Same id and revision, different artifact hash -- the case most likely to
    slip through, because every name still looks right."""
    stopped = build_run(tmp_path, "a", shards=tiny_shards(tmp_path, name="tok_a"))
    losses_of(stopped, 2)
    save_at(stopped)

    other_tokenizer = tiny_shards(
        tmp_path, name="tok_b", tokenizer_artifact_sha256="b" * 64
    )
    resumed = resume_into(tmp_path, stopped, shards=other_tokenizer)
    with pytest.raises(IdentityMismatch, match="tokenizer_artifact_sha256"):
        resumed.resume("latest")


def test_10b_tokenizer_revision_bump_fails_closed(tmp_path):
    stopped = build_run(tmp_path, "a", shards=tiny_shards(tmp_path, name="rev_a"))
    losses_of(stopped, 2)
    save_at(stopped)

    resumed = resume_into(
        tmp_path, stopped,
        shards=tiny_shards(tmp_path, name="rev_b", tokenizer_revision="r2"),
    )
    with pytest.raises(IdentityMismatch, match="tokenizer_revision"):
        resumed.resume("latest")


def test_11_dataset_mismatch_fails_closed(tmp_path):
    """Same tokenizer, different content."""
    stopped = build_run(tmp_path, "a", shards=tiny_shards(tmp_path, name="ds_a", seed=1))
    losses_of(stopped, 2)
    save_at(stopped)

    resumed = resume_into(
        tmp_path, stopped, shards=tiny_shards(tmp_path, name="ds_b", seed=2)
    )
    with pytest.raises(IdentityMismatch) as exc:
        resumed.resume("latest")
    assert "shard_hashes" in str(exc.value) or "dataset_manifest_sha256" in str(exc.value)


def test_12_architecture_mismatch_fails_closed(tmp_path):
    shards = tiny_shards(tmp_path, name="arch")
    stopped = build_run(tmp_path, "a", shards=shards)
    losses_of(stopped, 2)
    save_at(stopped)

    resumed = resume_into(tmp_path, stopped, model_config=tiny_config(n_layers=3))
    with pytest.raises(IdentityMismatch, match="architecture_sha256"):
        resumed.resume("latest")


def test_12b_training_critical_config_mismatch_fails_closed(tmp_path):
    """A changed loader seed changes the data order, so it is not the same run."""
    shards = tiny_shards(tmp_path, name="cfg")
    stopped = build_run(tmp_path, "a", shards=shards)
    losses_of(stopped, 2)
    save_at(stopped)

    resumed = build_run(tmp_path, "b", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    resumed.loader.cfg = type(resumed.loader.cfg)(
        micro_batch_size=resumed.loader.cfg.micro_batch_size, seed=999
    )
    with pytest.raises(IdentityMismatch, match="loader_identity_sha256"):
        resumed.resume("latest")


def test_12c_environment_drift_is_context_not_blocking(tmp_path):
    """A driver update or a code change does not change what the run is."""
    base = build_identity(
        model_config=tiny_config(),
        shard_set=tiny_shards(tmp_path, name="env"),
        optim_config=build_run(tmp_path, "x").optim_config,
        loader_config=build_run(tmp_path, "y").loader.cfg,
        precision={"compute_dtype": "float32"},
        git_commit="abc123",
    )
    drifted = dict(base, git_commit="def456")
    report = compare_identity(base, drifted)
    assert report.ok, "a code change must not block a resume"
    assert any("git_commit" in c for c in report.context)


def test_12d_mismatch_can_be_overridden_deliberately(tmp_path):
    """Fail-closed by default, overridable explicitly -- and the override is
    recorded as a warning rather than passing silently."""
    shards = tiny_shards(tmp_path, name="ovr")
    stopped = build_run(tmp_path, "a", shards=shards)
    losses_of(stopped, 2)
    save_at(stopped)

    resumed = resume_into(
        tmp_path, stopped, shards=tiny_shards(tmp_path, name="ovr2", seed=5)
    )
    result = resumed.resume("latest", allow_identity_mismatch=True)
    assert result is not None
    assert any("allow_identity_mismatch" in w for w in result.warnings)


# ===========================================================================
# 13, 14, 15 -- integrity and atomicity
# ===========================================================================


def test_13_corrupted_checkpoint_fails_closed(tmp_path):
    shards = tiny_shards(tmp_path, name="corrupt")
    stopped = build_run(tmp_path, "a", shards=shards)
    losses_of(stopped, 2)
    result = save_at(stopped)
    assert Checkpoint(result.path).verify() == []

    with (result.path / "model.pt").open("r+b") as fh:
        fh.seek(64)
        fh.write(b"\xde\xad\xbe\xef")

    problems = Checkpoint(result.path).verify()
    assert any("sha256 mismatch" in p for p in problems)

    resumed = build_run(tmp_path, "b", seed=999, shards=shards,
                        checkpoint_dir=stopped.store.dir)
    with pytest.raises(IntegrityError, match="sha256"):
        resumed.resume("latest")


def test_13b_truncated_component_is_detected(tmp_path):
    trainer = build_run(tmp_path, "a")
    losses_of(trainer, 1)
    result = save_at(trainer)
    with (result.path / "optimizer.pt").open("r+b") as fh:
        fh.truncate(16)
    problems = Checkpoint(result.path).verify()
    assert any("bytes on disk" in p for p in problems)


def test_13c_missing_component_is_detected(tmp_path):
    trainer = build_run(tmp_path, "a")
    losses_of(trainer, 1)
    result = save_at(trainer)
    (result.path / "rng.pt").unlink()
    assert any("missing component" in p for p in Checkpoint(result.path).verify())


def test_13d_integrity_manifest_covers_every_component(tmp_path):
    trainer = build_run(tmp_path, "a")
    losses_of(trainer, 1)
    result = save_at(trainer)
    listed = set(result.components)
    on_disk = {p.name for p in result.path.iterdir()} - {"integrity.json"}
    assert listed == on_disk
    for meta in result.components.values():
        assert len(meta["sha256"]) == 64 and meta["bytes"] > 0


def test_14_incomplete_checkpoint_is_never_selected(tmp_path):
    """Staging directories carry a prefix the scanner does not match, so a save
    interrupted at any point before the final rename is invisible."""
    shards = tiny_shards(tmp_path, name="inc")
    trainer = build_run(tmp_path, "a", shards=shards)
    losses_of(trainer, 2)
    good = save_at(trainer)

    # A staging directory that is a byte-perfect copy of a valid checkpoint --
    # it must still be ignored, because validity is not what excludes it.
    staged = trainer.store.dir / ".incomplete_step_000000099"
    shutil.copytree(good.path, staged)

    assert trainer.store.latest().path == good.path
    assert all(c.path != staged for c in trainer.store.list_checkpoints())
    assert trainer.store.clean_incomplete() == [staged]
    assert trainer.store.latest().path == good.path


def test_14b_a_partial_directory_without_integrity_is_ignored(tmp_path):
    trainer = build_run(tmp_path, "a")
    losses_of(trainer, 1)
    good = save_at(trainer)

    partial = trainer.store.dir / "step_000000500"
    partial.mkdir()
    (partial / "model.pt").write_bytes(b"garbage")
    assert trainer.store.latest().path == good.path


def test_15_interrupted_save_leaves_the_previous_checkpoint_usable(tmp_path, monkeypatch):
    """A crash mid-write -- power loss, disk full, kill -9 -- must not damage the
    last good checkpoint. This is the property the whole staging dance exists for."""
    shards = tiny_shards(tmp_path, name="atomic")
    trainer = build_run(tmp_path, "a", shards=shards)
    losses_of(trainer, 2)
    good = save_at(trainer)
    good_step = trainer.state.step

    losses_of(trainer, 2)

    real_save = torch.save
    calls = {"n": 0}

    def exploding_save(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:  # part-way through writing components
            raise OSError(28, "No space left on device")
        return real_save(*args, **kwargs)

    monkeypatch.setattr(torch, "save", exploding_save)
    with pytest.raises(OSError):
        save_at(trainer)
    monkeypatch.undo()

    # The previous checkpoint is still the latest, still verifies, still loads.
    latest = trainer.store.latest()
    assert latest.path == good.path
    assert latest.step == good_step
    assert latest.verify() == []

    resumed = build_run(tmp_path, "b", seed=999, shards=shards,
                        checkpoint_dir=trainer.store.dir)
    assert resumed.resume("latest") is not None
    assert resumed.state.step == good_step


def test_15b_verification_failure_prevents_promotion(tmp_path, monkeypatch):
    """If the readback check fails, the checkpoint must not be promoted at all
    -- a corrupt checkpoint that reached the directory would look valid."""
    trainer = build_run(tmp_path, "a")
    losses_of(trainer, 2)
    good = save_at(trainer)
    losses_of(trainer, 1)

    import train.checkpoint as ckpt_mod

    monkeypatch.setattr(
        ckpt_mod.Checkpoint, "verify", lambda self: ["injected verification failure"]
    )
    with pytest.raises(IntegrityError, match="NOT promoted"):
        save_at(trainer)
    monkeypatch.undo()

    assert trainer.store.latest().path == good.path
    assert not any(
        p.name.startswith("step_") and p != good.path
        for p in trainer.store.dir.iterdir() if p.is_dir()
    )


def test_15c_a_step_is_never_overwritten(tmp_path):
    trainer = build_run(tmp_path, "a")
    losses_of(trainer, 2)
    save_at(trainer)
    with pytest.raises(CheckpointError, match="never overwritten"):
        save_at(trainer)


def test_15d_stale_pointer_falls_back_to_the_newest_valid_checkpoint(tmp_path):
    """A crash between promotion and the pointer write leaves the pointer stale.
    Scanning finds the newer checkpoint; the cost of the fallback failing would
    be silently repeating work."""
    trainer = build_run(tmp_path, "a")
    losses_of(trainer, 2)
    first = save_at(trainer)
    losses_of(trainer, 2)
    second = save_at(trainer)

    trainer.store.pointer_path.write_text(
        json.dumps({"checkpoint": first.path.name, "step": first.step}), encoding="utf-8"
    )
    assert trainer.store.latest().path == second.path


def test_15e_corrupt_pointer_is_survivable(tmp_path):
    trainer = build_run(tmp_path, "a")
    losses_of(trainer, 2)
    good = save_at(trainer)
    trainer.store.pointer_path.write_text("{ not json", encoding="utf-8")
    assert trainer.store.latest().path == good.path


# ===========================================================================
# retention
# ===========================================================================


def test_retention_keeps_the_configured_window(tmp_path):
    shards = tiny_shards(tmp_path, name="ret")
    trainer = build_run(tmp_path, "a", shards=shards, keep_last=2)
    for _ in range(4):
        losses_of(trainer, 1)
        save_at(trainer)
    kept = trainer.store.list_checkpoints()
    assert len(kept) == 2
    assert [c.step for c in kept] == [3, 4]


def test_retention_never_removes_the_newest(tmp_path):
    trainer = build_run(tmp_path, "a", keep_last=1)
    for _ in range(3):
        losses_of(trainer, 1)
        save_at(trainer)
    remaining = trainer.store.list_checkpoints()
    assert len(remaining) == 1
    assert remaining[0].step == 3
    assert trainer.store.latest().verify() == []


def test_retention_keeps_milestones(tmp_path):
    """Rolling checkpoints exist so a crash costs minutes; milestones exist so a
    result can be reproduced. Conflating them means either keeping every
    checkpoint of a 676M model or being unable to reproduce anything."""
    trainer = build_run(tmp_path, "a", keep_last=1)
    trainer.store.keep_every_n_steps = 2
    for _ in range(6):
        losses_of(trainer, 1)
        save_at(trainer)
    steps = [c.step for c in trainer.store.list_checkpoints()]
    assert 2 in steps and 4 in steps and 6 in steps


def test_pruning_runs_only_after_a_successful_promotion(tmp_path, monkeypatch):
    """The invariant is that a known-good checkpoint exists at every instant."""
    trainer = build_run(tmp_path, "a", keep_last=1)
    losses_of(trainer, 1)
    good = save_at(trainer)
    losses_of(trainer, 1)

    real_save = torch.save
    calls = {"n": 0}

    def exploding_save(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(28, "No space left on device")
        return real_save(*args, **kwargs)

    monkeypatch.setattr(torch, "save", exploding_save)
    with pytest.raises(OSError):
        save_at(trainer)
    monkeypatch.undo()

    assert good.path.exists()
    assert trainer.store.latest().path == good.path


# ===========================================================================
# history, ETA and observability
# ===========================================================================


def test_history_survives_resume(tmp_path):
    shards = tiny_shards(tmp_path, name="hist")
    trainer = build_run(tmp_path, "a", shards=shards, steps=4, checkpoint_interval=2)
    trainer.train()
    before = trainer.history

    resumed = build_run(tmp_path, "b", seed=999, shards=shards, steps=4,
                        checkpoint_dir=trainer.store.dir)
    result = resumed.resume("latest")
    after = result.history

    assert after.total_tokens == before.total_tokens
    assert after.total_steps == before.total_steps
    assert len(after.loss_history) == len(before.loss_history)
    assert after.best_tokens_per_second == before.best_tokens_per_second
    assert after.resume_count == before.resume_count + 1


def test_eta_uses_rolling_throughput_not_lifetime_average(tmp_path):
    """A run that slowed down must say so within a window rather than amortising
    it against hours of faster history."""
    h = TrainingHistory(window=5, target_tokens=1_000_000)
    for _ in range(20):  # fast history
        h.record_step(step=1, loss=1.0, lr=1e-3, tokens=1000,
                      compute_seconds=0.01, wall_seconds=0.01)
    fast = h.eta()["rate_tokens_per_second"]

    for _ in range(5):  # then a sustained slowdown
        h.record_step(step=1, loss=1.0, lr=1e-3, tokens=1000,
                      compute_seconds=1.0, wall_seconds=1.0)
    slow = h.eta()

    assert slow["basis"] == "rolling"
    assert slow["rate_tokens_per_second"] < fast / 10
    lifetime = h.end_to_end_throughput().tokens_per_second
    assert lifetime is not None
    assert slow["rate_tokens_per_second"] < lifetime, (
        "ETA fell back to the lifetime average, which hides the slowdown"
    )


def test_eta_remains_meaningful_immediately_after_resume(tmp_path):
    """The preserved rolling window carries the ETA until the fresh window
    fills; otherwise a resume reports an ETA computed from three steps."""
    h = TrainingHistory(window=10, target_tokens=1_000_000)
    for _ in range(10):
        h.record_step(step=1, loss=1.0, lr=1e-3, tokens=1000,
                      compute_seconds=0.01, wall_seconds=0.01)
    restored = TrainingHistory.from_state_dict(h.state_dict())
    restored.start_session()

    assert restored.recent_throughput().tokens_per_second is None  # fresh window
    eta = restored.eta()
    assert eta["basis"] == "rolling"
    assert eta["eta_hours"] is not None


def test_recent_window_is_separate_from_the_preserved_one(tmp_path):
    """If post-resume throughput diverges from the preserved figure, something
    about the restart changed -- an ETA blended across both would hide it."""
    h = TrainingHistory(window=10, target_tokens=1_000_000)
    for _ in range(10):
        h.record_step(step=1, loss=1.0, lr=1e-3, tokens=1000,
                      compute_seconds=0.01, wall_seconds=0.01)
    restored = TrainingHistory.from_state_dict(h.state_dict())
    restored.start_session()
    for _ in range(3):
        restored.record_step(step=1, loss=1.0, lr=1e-3, tokens=1000,
                             compute_seconds=1.0, wall_seconds=1.0)

    assert restored.recent_throughput().steps == 3
    assert restored.rolling_throughput().steps == 10
    assert restored.recent_throughput().tokens_per_second < restored.rolling_throughput().tokens_per_second


def test_elapsed_time_spans_restarts_without_counting_downtime(tmp_path):
    h = TrainingHistory()
    h.start_session()
    h.total_wall_seconds = 3600.0
    state = h.state_dict()
    assert state["total_wall_seconds"] >= 3600.0

    restored = TrainingHistory.from_state_dict(state)
    restored.start_session()
    assert restored.elapsed_seconds() >= 3600.0
    assert restored.elapsed_seconds() < 3600.0 + 60


def test_checkpoint_cost_is_recorded_separately_from_compute(tmp_path):
    """Checkpointing must not distort the throughput measurement."""
    shards = tiny_shards(tmp_path, name="cost")
    trainer = build_run(tmp_path, "a", shards=shards, steps=4, checkpoint_interval=2)
    trainer.train()
    h = trainer.history

    assert h.checkpoint_count >= 2
    assert h.checkpoint_seconds > 0
    assert h.checkpoint_bytes > 0
    assert h.mean_checkpoint_seconds() > 0
    # Compute time excludes checkpoint time by construction.
    assert h.total_compute_seconds < h.elapsed_seconds()
    compute = h.compute_throughput().tokens_per_second
    end_to_end = h.end_to_end_throughput().tokens_per_second
    assert compute >= end_to_end

    records = [
        json.loads(l) for l in (trainer.run_dir / "metrics.jsonl").read_text(
            encoding="utf-8"
        ).splitlines() if l.strip()
    ]
    saves = [r for r in records if r.get("kind") == "checkpoint"]
    assert saves and all(
        {"write_seconds", "verify_seconds", "bytes"} <= set(r) for r in saves
    )


def test_resume_report_names_the_position_and_verdicts(tmp_path):
    shards = tiny_shards(tmp_path, name="rep")
    trainer = build_run(tmp_path, "a", shards=shards, steps=4, checkpoint_interval=2)
    trainer.train()

    resumed = build_run(tmp_path, "b", seed=999, shards=shards, steps=4,
                        checkpoint_dir=trainer.store.dir)
    resumed.resume("latest")
    report = resumed.resume_report()

    for field in (
        "RESUMED FROM STEP", "TOKENS SEEN", "LOSS", "LR", "ROLLING THROUGHPUT",
        "ELAPSED", "ETA", "DATA POSITION", "CHECKPOINT INTEGRITY: PASS",
        "IDENTITY:             PASS",
    ):
        assert field in report, f"missing {field!r} in:\n{report}"
    assert "shard rep" in report


# ===========================================================================
# the loop: interval saves and interrupt handling
# ===========================================================================


def test_interval_checkpointing_fires_on_schedule(tmp_path):
    trainer = build_run(tmp_path, "a", steps=6, checkpoint_interval=2)
    trainer.train()
    steps = [c.step for c in trainer.store.list_checkpoints()]
    assert 6 in steps
    assert all(s % 2 == 0 for s in steps)


def test_default_checkpoint_interval_is_1000_steps():
    from train.trainer import DEFAULT_CHECKPOINT_INTERVAL, TrainerConfig

    assert DEFAULT_CHECKPOINT_INTERVAL == 1000
    assert TrainerConfig(total_steps=1, global_batch_tokens=1).checkpoint_interval_steps == 1000


def test_ctrl_c_saves_and_stops_cleanly(tmp_path):
    """Graceful shutdown at an optimizer-step boundary, then a checkpoint that
    resumes like any other."""
    shards = tiny_shards(tmp_path, name="ctrlc")
    trainer = build_run(tmp_path, "a", shards=shards, steps=100, checkpoint_interval=0)
    trainer.cfg.checkpoint_on_interrupt = True
    trainer.cfg.eval_every = 1

    def interrupt_at_step_3(model, step):
        if step == 3:
            trainer._interrupt.count = 1
        return {"noop": True}

    trainer.eval_fn = interrupt_at_step_3
    state = trainer.train()

    assert state.step == 3, "the loop must stop at a boundary, not mid-cycle"
    latest = trainer.store.latest()
    assert latest is not None and latest.step == 3
    assert latest.verify() == []
    assert latest.state["extra"]["reason"] == "interrupt"

    resumed = build_run(tmp_path, "b", seed=999, shards=shards, steps=100,
                        checkpoint_dir=trainer.store.dir)
    assert resumed.resume("latest") is not None
    assert resumed.state.step == 3


def test_interrupt_handler_escalates(tmp_path):
    from train.trainer import _InterruptHandler

    with _InterruptHandler(enabled=True) as h:
        assert not h.requested and not h.immediate
        h._handle(2, None)
        assert h.requested and not h.immediate
        h._handle(2, None)
        assert h.immediate
        h._handle(2, None)  # restores the default handler; must not raise


def test_resume_by_explicit_path(tmp_path):
    """--resume <checkpoint_path>, not just --resume latest."""
    shards = tiny_shards(tmp_path, name="path")
    trainer = build_run(tmp_path, "a", shards=shards, steps=4, checkpoint_interval=2)
    trainer.train()
    checkpoints = trainer.store.list_checkpoints()
    older = checkpoints[0]

    resumed = build_run(tmp_path, "b", seed=999, shards=shards, steps=4,
                        checkpoint_dir=trainer.store.dir)
    resumed.resume(older.path)
    assert resumed.state.step == older.step
    assert resumed.state.step < trainer.state.step


def test_resume_latest_on_an_empty_directory_returns_none(tmp_path):
    trainer = build_run(tmp_path, "a")
    assert trainer.resume("latest") is None


def test_resume_from_a_nonexistent_path_raises(tmp_path):
    trainer = build_run(tmp_path, "a")
    with pytest.raises(CheckpointError):
        trainer.resume(tmp_path / "nope")


def test_saving_does_not_rebase_the_session_clock(tmp_path):
    """Regression: state_dict() used to fold elapsed time back onto the object
    and restart the session clock, which turned session_seconds() into "time
    since the last checkpoint". max_wall_seconds is enforced against it, so a
    session limit silently never fired on a run that checkpointed regularly.
    """
    import time

    h = TrainingHistory()
    h.start_session()
    time.sleep(0.05)
    before = h.session_seconds()
    for _ in range(3):
        h.state_dict()
    after = h.session_seconds()
    assert after >= before, "the session clock went backwards across a save"
    assert h.elapsed_seconds() >= before


def test_max_session_seconds_stops_a_checkpointing_run(tmp_path):
    """The end-to-end version of the regression above."""
    import time

    shards = tiny_shards(tmp_path, name="limit", n_seq=256)
    trainer = build_run(tmp_path, "a", shards=shards, steps=10_000, checkpoint_interval=1)
    trainer.cfg.max_wall_seconds = 0.75
    started = time.perf_counter()
    state = trainer.train()
    assert state.step < 10_000, "the session limit never fired"
    assert time.perf_counter() - started < 30
