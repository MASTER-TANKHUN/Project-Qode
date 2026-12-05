"""Checkpointing Final Gate — the boundaries that actually break resume.

The unit tests in test_m2_checkpointing.py exercise the checkpoint mechanism.
This module exercises the places where a *correct* mechanism still produces a
wrong run: shard transitions, epoch wrap, the shuffle permutation, partial
batches, accumulation boundaries, and a crash that is not a polite Ctrl-C.

Everything here runs against a genuinely multi-shard, shuffled dataset with
uneven shard sizes, because a single-shard test cannot exercise a shard
transition and an evenly-divisible one cannot exercise a boundary at all.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from m2_harness import SEQ_LEN, VOCAB, build_run, losses_of, tiny_shards
from train.checkpoint import Checkpoint, CheckpointStore
from train.data_loader import LoaderConfig, ShardDataLoader
from train.shards import Shard, ShardSet, write_shard

REPO = Path(__file__).resolve().parents[1]

#: Deliberately uneven and not multiples of the micro-batch: a shard transition
#: that always lands on a batch boundary tests nothing.
SHARD_SIZES = (13, 7, 21)


def multi_shards(tmp_path, name="ms", sizes=SHARD_SIZES) -> ShardSet:
    shards = []
    for i, n in enumerate(sizes):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([99, i])))
        seqs = [rng.integers(0, VOCAB, SEQ_LEN).tolist() for _ in range(n)]
        path = tmp_path / f"{name}_{i}"
        write_shard(
            seqs, path, split="train", sequence_length=SEQ_LEN, vocab_size=VOCAB,
            tokenizer_id="tok_test", tokenizer_revision="r1",
            tokenizer_artifact_sha256="a" * 64,
        )
        shards.append(Shard(path))
    return ShardSet(shards)


def batches(trainer, n):
    return [trainer.loader.next_batch()[0].clone() for _ in range(n)]


# ===========================================================================
# G1 -- end-of-shard
# ===========================================================================


def test_g1_multi_shard_dataset_is_actually_multi_shard(tmp_path):
    """Guard against the gate silently degrading into a single-shard test."""
    s = multi_shards(tmp_path)
    assert len(s.shards) == 3
    assert len(s) == sum(SHARD_SIZES) == 41
    touched = {s.shards[0].header.name, s.shards[1].header.name, s.shards[2].header.name}
    assert len(touched) == 3


def test_g1_resume_across_a_shard_transition(tmp_path):
    """Find a resume point where the next sequence sits in a different shard,
    then resume exactly there."""
    shards = multi_shards(tmp_path, "g1")
    probe = build_run(tmp_path, "probe", shards=shards, micro_batch=2)

    transition_at = None
    previous = probe.loader.cursor()["shard_index"]
    for i in range(1, 15):
        probe.loader.next_batch()
        current = probe.loader.cursor()["shard_index"]
        if current != previous:
            transition_at = i
            break
        previous = current
    assert transition_at is not None, "no shard transition found; the fixture is wrong"

    reference = losses_of(build_run(tmp_path, "a", shards=shards, micro_batch=2), 10)
    stopped = build_run(tmp_path, "b", shards=shards, micro_batch=2)
    losses_of(stopped, transition_at)
    stopped._save(stopped.state.step)

    resumed = build_run(tmp_path, "c", seed=999, shards=shards, micro_batch=2,
                        checkpoint_dir=stopped.store.dir)
    resumed.resume("latest")
    remaining = 10 - transition_at
    assert losses_of(resumed, remaining) == pytest.approx(reference[transition_at:], abs=0.0)


def test_g1_cursor_resolves_every_shard_correctly(tmp_path):
    """The flat index -> (shard, row) mapping must be right at every boundary,
    including the first and last row of each shard."""
    shards = multi_shards(tmp_path, "g1b")
    loader = ShardDataLoader(shards, LoaderConfig(micro_batch_size=1, shuffle=False))

    expected = []
    for shard_idx, n in enumerate(SHARD_SIZES):
        expected.extend((shard_idx, row) for row in range(n))

    for flat, (shard_idx, row) in enumerate(expected):
        got = loader.resolve(flat)
        assert got["shard_index"] == shard_idx, flat
        assert got["index_within_shard"] == row, flat
        assert torch.equal(
            torch.from_numpy(shards[flat]),
            torch.from_numpy(shards.shards[shard_idx][row]),
        )


# ===========================================================================
# G2 -- end-of-epoch
# ===========================================================================


def test_g2_resume_exactly_on_an_epoch_boundary(tmp_path):
    shards = multi_shards(tmp_path, "g2")
    micro = 2
    per_epoch = (41 // micro) * micro  # 40 sequences, 20 batches

    reference = losses_of(build_run(tmp_path, "a", shards=shards, micro_batch=micro), 24)

    stopped = build_run(tmp_path, "b", shards=shards, micro_batch=micro)
    losses_of(stopped, per_epoch // micro)  # land exactly at the wrap
    assert stopped.loader.epoch == 1 and stopped.loader.offset_in_epoch == 0
    stopped._save(stopped.state.step)

    resumed = build_run(tmp_path, "c", seed=999, shards=shards, micro_batch=micro,
                        checkpoint_dir=stopped.store.dir)
    resumed.resume("latest")
    assert resumed.loader.epoch == 1 and resumed.loader.offset_in_epoch == 0
    assert losses_of(resumed, 4) == pytest.approx(reference[20:], abs=0.0)


def test_g2_resume_one_step_before_the_epoch_boundary(tmp_path):
    """The step that itself crosses the wrap, which is where an off-by-one in
    the epoch derivation would show."""
    shards = multi_shards(tmp_path, "g2b")
    micro = 2
    reference = losses_of(build_run(tmp_path, "a", shards=shards, micro_batch=micro), 24)

    stopped = build_run(tmp_path, "b", shards=shards, micro_batch=micro)
    losses_of(stopped, 19)
    assert stopped.loader.epoch == 0
    stopped._save(stopped.state.step)

    resumed = build_run(tmp_path, "c", seed=999, shards=shards, micro_batch=micro,
                        checkpoint_dir=stopped.store.dir)
    resumed.resume("latest")
    assert losses_of(resumed, 5) == pytest.approx(reference[19:], abs=0.0)
    assert resumed.loader.epoch == 1


def test_g2_epoch_tail_is_dropped_consistently(tmp_path):
    """41 sequences at micro-batch 2 leaves one over. It must be dropped the
    same way every epoch, or the data order diverges after the first wrap."""
    shards = multi_shards(tmp_path, "g2c")
    loader = ShardDataLoader(shards, LoaderConfig(micro_batch_size=2, seed=3))
    assert len(shards) == 41
    assert loader.sequences_per_epoch == 40
    for _ in range(20):
        loader.next_batch()
    assert loader.epoch == 1 and loader.offset_in_epoch == 0


# ===========================================================================
# G3 -- shuffle permutation
# ===========================================================================


def test_g3_permutation_is_reconstructed_not_replayed(tmp_path):
    """Resume rebuilds the epoch's permutation from (seed, epoch). It must equal
    the one the uninterrupted run is using, in the same epoch."""
    shards = multi_shards(tmp_path, "g3")
    a = build_run(tmp_path, "a", shards=shards, micro_batch=2)
    b = build_run(tmp_path, "b", shards=shards, micro_batch=2)
    for epoch in range(3):
        assert np.array_equal(a.loader._permutation(epoch), b.loader._permutation(epoch))
    # ...and consecutive epochs genuinely differ, or the test is vacuous.
    assert not np.array_equal(a.loader._permutation(0), a.loader._permutation(1))


def test_g3_every_sequence_appears_exactly_once_per_epoch(tmp_path):
    """A permutation that repeated or dropped an index would show as duplicate
    training on some sequences and none on others -- invisible in the loss."""
    shards = multi_shards(tmp_path, "g3b")
    loader = ShardDataLoader(shards, LoaderConfig(micro_batch_size=1, seed=11))
    order = [int(loader._permutation(0)[i]) for i in range(loader.sequences_per_epoch)]
    assert len(set(order)) == len(order) == 41


def test_g3_shuffle_survives_multiple_resumes(tmp_path):
    """Three stop/resume cycles must equal one uninterrupted run."""
    shards = multi_shards(tmp_path, "g3c")
    reference = losses_of(build_run(tmp_path, "ref", shards=shards, micro_batch=2), 12)

    collected = []
    store_dir = tmp_path / "chain"
    current = build_run(tmp_path, "s0", shards=shards, micro_batch=2,
                        checkpoint_dir=store_dir)
    for i in range(3):
        collected.extend(losses_of(current, 4))
        current._save(current.state.step)
        current = build_run(tmp_path, f"s{i+1}", seed=1000 + i, shards=shards,
                            micro_batch=2, checkpoint_dir=store_dir)
        current.resume("latest")

    assert collected == pytest.approx(reference, abs=0.0)


# ===========================================================================
# G4 -- partial batch
# ===========================================================================


def test_g4_partial_batches_are_refused_not_mishandled(tmp_path):
    """Regression. drop_last=False used to be accepted and silently skip the
    epoch tail -- the opposite of what the setting promises. It is now refused,
    because emitting a short batch would change the effective batch size that
    §9A.2 pins in tokens."""
    shards = multi_shards(tmp_path, "g4")
    with pytest.raises(ValueError, match="drop_last=False is not supported"):
        ShardDataLoader(shards, LoaderConfig(micro_batch_size=4, drop_last=False))


def test_g4_every_batch_is_full_across_many_epochs(tmp_path):
    """The positive form: no short batch is ever emitted, so tokens-per-step is
    constant and the token budget in the manifest is the token budget trained."""
    shards = multi_shards(tmp_path, "g4b")
    loader = ShardDataLoader(shards, LoaderConfig(micro_batch_size=4, seed=5))
    sizes = set()
    for _ in range(40):  # several epochs of 41 sequences at micro-batch 4
        x, y = loader.next_batch()
        sizes.add((x.shape[0], x.shape[1]))
    assert sizes == {(4, SEQ_LEN - 1)}
    assert loader.epoch >= 3


def test_g4_a_batch_never_mixes_two_epochs_permutations(tmp_path):
    shards = multi_shards(tmp_path, "g4c")
    loader = ShardDataLoader(shards, LoaderConfig(micro_batch_size=4, seed=5))
    for _ in range(30):
        before = loader.epoch
        loader.next_batch()
        # Either the epoch held, or it advanced and the batch came wholly from
        # the new one -- never half from each.
        assert loader.offset_in_epoch % 4 == 0 or loader.epoch == before


# ===========================================================================
# G5 -- gradient-accumulation boundary
# ===========================================================================


@pytest.mark.parametrize("stop_after", [1, 2, 3])
def test_g5_resume_at_every_position_in_the_accumulation_cycle(tmp_path, stop_after):
    """Stopping after 1, 2 or 3 complete optimizer steps with grad_accum=3 --
    each leaves the loader at a different offset within the shard/epoch."""
    shards = multi_shards(tmp_path, f"g5_{stop_after}")
    kw = dict(shards=shards, grad_accum=3, micro_batch=2)
    reference = losses_of(build_run(tmp_path, "a", **kw), 6)

    stopped = build_run(tmp_path, "b", **kw)
    losses_of(stopped, stop_after)
    stopped._save(stopped.state.step)

    resumed = build_run(tmp_path, "c", seed=999, checkpoint_dir=stopped.store.dir, **kw)
    resumed.resume("latest")
    assert losses_of(resumed, 6 - stop_after) == pytest.approx(reference[stop_after:], abs=0.0)


def test_g5_mid_cycle_save_across_a_shard_boundary(tmp_path):
    """The hardest combination: a partial accumulation cycle whose remaining
    micro-batches come from a different shard than the ones already accumulated."""
    shards = multi_shards(tmp_path, "g5b")
    kw = dict(shards=shards, grad_accum=4, micro_batch=2)

    stopped = build_run(tmp_path, "a", **kw)
    losses_of(stopped, 2)
    stopped.optimizer.zero_grad(set_to_none=True)
    stopped.state.micro_step_in_cycle = 0
    stopped._micro_step(0.25)
    stopped._micro_step(0.25)
    assert stopped.state.micro_step_in_cycle == 2
    expected = {n: p.grad.clone() for n, p in stopped.model.named_parameters() if p.grad is not None}
    cursor = stopped.loader.cursor()
    stopped._save(stopped.state.step, mid_cycle=True)

    resumed = build_run(tmp_path, "b", seed=999, checkpoint_dir=stopped.store.dir, **kw)
    resumed.resume("latest")
    assert resumed.state.micro_step_in_cycle == 2
    assert resumed.loader.cursor()["shard_index"] == cursor["shard_index"]
    assert resumed.loader.cursor()["index_within_shard"] == cursor["index_within_shard"]
    for name, param in resumed.model.named_parameters():
        if name in expected:
            assert torch.equal(param.grad, expected[name]), name


# ===========================================================================
# G6 -- worker restart
# ===========================================================================


def test_g6_the_loader_is_single_process_by_construction(tmp_path):
    """There is no worker pool to restart, and that is a design decision rather
    than an omission.

    A torch DataLoader with N>0 workers holds per-worker RNG and prefetch queues
    whose contents are part of the loader's position; reproducing them across a
    restart means checkpointing them. Random access over a memmap makes workers
    unnecessary -- there is no decode step to parallelise -- so the state that
    would need restoring never exists.

    Asserted rather than documented, so that adding workers later has to
    confront this test and the checkpointing question it stands for.
    """
    shards = multi_shards(tmp_path, "g6")
    loader = ShardDataLoader(shards, LoaderConfig(micro_batch_size=2))
    state = loader.state_dict()

    assert not hasattr(loader, "num_workers")
    assert not any("worker" in k for k in state)
    # The entire mutable position is one integer; everything else in the state
    # dict is a fingerprint used to refuse an incompatible resume.
    assert state["sequences_consumed"] == 0
    loader.next_batch()
    changed = {k for k in state if state[k] != loader.state_dict()[k]}
    assert changed == {"sequences_consumed", "cursor"}


# ===========================================================================
# G7 -- ungentle crash
# ===========================================================================


CRASH_SCRIPT = '''
import sys, time
sys.path.insert(0, r"{repo}")
sys.path.insert(0, r"{tests}")
import torch
from m2_harness import build_run, tiny_shards
from pathlib import Path

tmp = Path(r"{tmp}")
shards = tiny_shards(tmp, name="crash", n_seq=256)
trainer = build_run(tmp, "victim", shards=shards, steps=100000,
                    checkpoint_interval=1, checkpoint_dir=tmp / "ckpt")
trainer.cfg.log_every = 1
trainer.cfg.checkpoint_on_interrupt = False
print("READY", flush=True)
trainer.train()
'''


@pytest.mark.skipif(os.name == "nt" and not sys.executable, reason="needs an interpreter")
def test_g7_hard_kill_leaves_a_resumable_checkpoint(tmp_path):
    """A kill -9 / TerminateProcess, not a Ctrl-C.

    Ctrl-C runs the graceful path; this does not. The process dies with no
    unwinding, no atexit, possibly mid-write. What must survive: the last
    promoted checkpoint, intact and resumable, with any staging debris ignored.
    """
    script = tmp_path / "victim.py"
    script.write_text(
        CRASH_SCRIPT.format(repo=REPO, tests=REPO / "tests", tmp=tmp_path),
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [sys.executable, str(script)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        deadline = time.time() + 180
        saves = 0
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            if "[checkpoint]" in line:
                saves += 1
                if saves >= 3:
                    break
        assert saves >= 3, "the victim never checkpointed; nothing to test"
        # Hard kill: no signal handler, no cleanup, no flush.
        proc.kill()
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
        if proc.stdout:
            proc.stdout.close()

    assert proc.returncode != 0, "the process exited normally; it was not killed"

    # Restart: a completely fresh store, as a new process would build.
    store = CheckpointStore(tmp_path / "ckpt")
    latest = store.latest()
    assert latest is not None, "no checkpoint survived the kill"
    assert latest.verify() == [], "the surviving checkpoint is corrupt"

    # A real restart reopens immutable shards; it never truncates and rewrites
    # the corpus the killed process had mapped.  Rewriting happened to work on
    # POSIX, but Windows can keep the terminated mapping in delete-pending
    # cleanup briefly and rejects open("wb") with EINVAL.  Reopening is both the
    # production behaviour and the stronger resume test.
    shards = ShardSet([Shard(tmp_path / "crash")])
    resumed = build_run(tmp_path, "survivor", shards=shards, steps=100000,
                        checkpoint_dir=tmp_path / "ckpt")
    result = resumed.resume("latest")
    assert result is not None
    assert resumed.state.step == latest.step > 0
    assert result.integrity_ok


def test_g7_partial_checkpoint_is_ignored_after_a_simulated_restart(tmp_path, monkeypatch):
    """valid A -> begin B -> interrupt before commit -> restart -> ignore B,
    resume A. The restart is modelled by discarding every in-memory object and
    building a fresh store over the same directory."""
    shards = tiny_shards(tmp_path, name="g7b")
    ckpt_dir = tmp_path / "ckpt"

    trainer = build_run(tmp_path, "a", shards=shards, checkpoint_dir=ckpt_dir)
    losses_of(trainer, 3)
    a = trainer._save(trainer.state.step)
    a_step = trainer.state.step

    losses_of(trainer, 3)
    real_save = torch.save
    calls = {"n": 0}

    def die_mid_write(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError(28, "No space left on device")
        return real_save(*args, **kwargs)

    monkeypatch.setattr(torch, "save", die_mid_write)
    with pytest.raises(OSError):
        trainer._save(trainer.state.step)
    monkeypatch.undo()

    # B's staging directory is still on disk -- that is the realistic state.
    staging = [p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith(".incomplete_")]
    assert staging, "no partial checkpoint was left behind; the test is vacuous"

    del trainer
    fresh_store = CheckpointStore(ckpt_dir)
    latest = fresh_store.latest()
    assert latest.path == a.path and latest.step == a_step
    assert latest.verify() == []

    resumed = build_run(tmp_path, "b", seed=999, shards=shards, checkpoint_dir=ckpt_dir)
    assert resumed.resume("latest") is not None
    assert resumed.state.step == a_step
    # Resume sweeps staging debris on the way in, so by now B is gone and the
    # good checkpoint is untouched. (Asserted after the resume rather than
    # before: the sweep is part of what a restart is supposed to do.)
    assert all(not p.exists() for p in staging)
    assert fresh_store.latest().path == a.path
    assert fresh_store.latest().verify() == []


# ===========================================================================
# cadence and storage policy
# ===========================================================================


def test_cadence_fires_on_steps_or_wall_clock(tmp_path):
    """Step count alone makes the crash-loss window a function of step duration,
    which varies by an order of magnitude across the ladder."""
    store = CheckpointStore(tmp_path / "c", interval_steps=1000, interval_seconds=60)

    assert store.should_save(1000)[0] is True
    assert store.should_save(1000)[1] == "interval_steps"
    assert store.should_save(999, now=0.0)[0] is False       # establishes the epoch
    assert store.should_save(999, now=30.0)[0] is False
    due, why = store.should_save(999, now=61.0)
    assert due and why == "interval_seconds"


def test_cadence_step_only_when_seconds_is_none(tmp_path):
    store = CheckpointStore(tmp_path / "c2", interval_steps=100, interval_seconds=None)
    assert store.should_save(50, now=1e9)[0] is False
    assert store.should_save(100)[0] is True


def test_storage_estimate_matches_measured_checkpoint_size(tmp_path):
    """The per-rung disk plan is derived from parameter count; this asserts the
    derivation against a real checkpoint rather than trusting arithmetic that
    was once wrong by 15%."""
    shards = tiny_shards(tmp_path, name="size")
    trainer = build_run(tmp_path, "a", shards=shards)
    losses_of(trainer, 2)
    result = trainer._save(trainer.state.step)

    params = sum(p.numel() for p in trainer.model.parameters())
    predicted_model = params * 4          # fp32 weights
    predicted_optim = params * 8          # two fp32 Adam moments

    # 5% rather than 1%: torch.save writes a pickle header and per-tensor
    # metadata whose size is roughly constant, so it is a larger fraction of a
    # 90k-parameter test model than of a real rung. At 40M the same formula
    # predicts the measured 120.07 MB / 240.16 MB to within 0.03%, which is the
    # accuracy the per-rung disk plan actually relies on.
    assert result.components["model.pt"]["bytes"] == pytest.approx(predicted_model, rel=0.05)
    assert result.components["optimizer.pt"]["bytes"] == pytest.approx(predicted_optim, rel=0.05)
    # The ratio is the load-bearing part of the plan: Adam state is 2x weights.
    ratio = result.components["optimizer.pt"]["bytes"] / result.components["model.pt"]["bytes"]
    assert 1.9 < ratio < 2.1


# ===========================================================================
# Data-consumption trace -- the instrument for the integration gate
# ===========================================================================


def test_trace_hash_matches_between_control_and_resumed_run(tmp_path):
    """The comparison that will carry the integration gate.

    On CUDA weights are not bitwise reproducible, so a control-vs-resumed
    comparison cannot be made on them. The logical trajectory -- data stream,
    schedule, accumulation boundaries -- is exact regardless of reduction order,
    and this asserts it end to end.
    """
    from train.trace import DataConsumptionTrace, format_comparison

    shards = multi_shards(tmp_path, "trace")
    kw = dict(shards=shards, micro_batch=2, grad_accum=2, steps=12)

    control = build_run(tmp_path, "control", **kw)
    control.train()

    stopped = build_run(tmp_path, "stopped", checkpoint_interval=4, **kw)
    stopped.cfg.max_wall_seconds = None
    stopped.cfg.total_steps = 6
    stopped.train()

    resumed = build_run(tmp_path, "resumed", seed=999, checkpoint_dir=stopped.store.dir, **kw)
    resumed.resume("latest")
    resumed.train()

    result = control.trace.compare(resumed.trace)
    assert result["comparable"], format_comparison(result)
    assert result["identical"], format_comparison(result)
    assert result["shared_steps"] >= 10


def test_trace_detects_a_diverged_data_stream(tmp_path):
    """Negative control: if the trace could not tell a wrong data order from a
    right one, the test above would prove nothing."""
    shards = multi_shards(tmp_path, "trace_neg")
    kw = dict(shards=shards, micro_batch=2, steps=8)

    control = build_run(tmp_path, "c", **kw)
    control.train()

    diverged = build_run(tmp_path, "d", **kw)
    diverged.loader.sequences_consumed = 6  # silently wrong cursor
    diverged.train()

    result = control.trace.compare(diverged.trace)
    assert result["comparable"]
    assert not result["identical"]
    assert result["first_divergent_step"] is not None


def test_trace_survives_the_checkpoint_and_chains(tmp_path):
    from train.trace import DataConsumptionTrace

    shards = multi_shards(tmp_path, "trace_ck")
    trainer = build_run(tmp_path, "a", shards=shards, steps=6, checkpoint_interval=3)
    trainer.train()
    assert trainer.trace.n_records == 6

    resumed = build_run(tmp_path, "b", seed=999, shards=shards, steps=6,
                        checkpoint_dir=trainer.store.dir)
    resumed.resume("latest")
    # Restored, not restarted: the chain continues from the checkpointed value.
    assert resumed.trace.n_records > 0
    assert resumed.trace.rolling_sha256 != "0" * 64
    assert resumed.trace.hash_at(0) == trainer.trace.hash_at(0)


def test_trace_lookahead_does_not_consume_data(tmp_path):
    """Tracing must not perturb the cursor it describes."""
    from train.trace import sequence_identities

    shards = multi_shards(tmp_path, "trace_peek")
    loader = ShardDataLoader(shards, LoaderConfig(micro_batch_size=2, seed=4))
    before = loader.sequences_consumed
    peeked = sequence_identities(loader, 8)
    assert loader.sequences_consumed == before
    assert len(peeked) == 8
    # And the peek is truthful: the next batch really is those sequences.
    x, _ = loader.next_batch()
    first = shards[peeked[0]["flat"]]
    assert torch.equal(x[0], torch.from_numpy(first)[:-1])


def test_trace_lookahead_crosses_an_epoch_boundary(tmp_path):
    from train.trace import sequence_identities

    shards = multi_shards(tmp_path, "trace_ep")
    loader = ShardDataLoader(shards, LoaderConfig(micro_batch_size=2, seed=4))
    for _ in range(19):
        loader.next_batch()
    peeked = sequence_identities(loader, 8)
    assert {p["epoch"] for p in peeked} == {0, 1}


# ===========================================================================
# Parameter-count convention -- nominal name vs actual arithmetic
# ===========================================================================


def test_rung_names_are_nominal_and_actual_counts_are_smaller(tmp_path):
    """The rung NAME comes from the MHA-equivalent convention; the model built
    is GQA. Every arithmetic use must take the actual count."""
    from model.config import all_rungs

    for name, r in all_rungs().items():
        actual = r.model.total_params_actual
        nominal = r.model.total_params_mha
        assert actual < nominal, name
        assert (nominal - actual) / nominal > 0.05, (
            f"{name}: the gap is small enough that a test using the wrong one "
            f"might still pass -- check the accounting"
        )


def test_token_budget_uses_actual_parameters(tmp_path):
    """Guard against `target_tokens = 20 * 676e6`."""
    from model.config import rung

    m = rung("676M").model
    assert m.token_budget(20) == 20 * 592_528_640
    assert m.token_budget(20) != 20 * 676_414_720
    # ~12% is the size of the mistake this prevents at 676M.
    error = (20 * m.total_params_mha - m.token_budget(20)) / m.token_budget(20)
    assert 0.10 < error < 0.15
    with pytest.raises(ValueError):
        m.token_budget(0)


def test_accounting_states_its_convention(tmp_path):
    """A number copied out of a report should carry its own units."""
    from model.config import rung

    acc = rung("676M").model.accounting()
    assert acc["parameter_count_convention"] == "actual"
    assert acc["actual_total_parameters"] == 592_528_640
    assert acc["nominal_mha_equivalent_parameters"] == 676_414_720


def test_checkpoint_bytes_helper_matches_the_policy_file(tmp_path):
    import yaml
    from model.config import all_rungs

    policy = yaml.safe_load(
        (REPO / "configs" / "m2_train" / "checkpoint_policy_v1.yaml").read_text(encoding="utf-8")
    )
    for name, r in all_rungs().items():
        assert r.model.checkpoint_bytes() == policy["rungs"][name]["checkpoint_bytes"], name


def test_ladder_declares_both_conventions(tmp_path):
    import yaml
    from model.config import all_rungs

    ladder = yaml.safe_load(
        (REPO / "configs" / "m2_train" / "model_ladder_v1.yaml").read_text(encoding="utf-8")
    )
    for name, r in all_rungs().items():
        spec = ladder["rungs"][name]
        assert spec["parameter_count_convention"] == "actual"
        assert spec["actual_total_parameters"] == r.model.total_params_actual
        assert spec["nominal_mha_equivalent_parameters"] == r.model.total_params_mha


def test_effective_batch_change_fails_closed(tmp_path):
    """grad-accum is part of the run's identity.

    The effective batch sets how much data each optimizer step consumes, so
    changing it changes the trajectory as surely as changing the LR. Before this
    was blocking, a resume with a different grad-accum passed every other check.
    """
    from train.checkpoint import IdentityMismatch

    shards = multi_shards(tmp_path, "batch", sizes=(40, 40, 40))
    stopped = build_run(tmp_path, "a", shards=shards, grad_accum=2, micro_batch=2)
    losses_of(stopped, 2)
    stopped._save(stopped.state.step)

    resumed = build_run(tmp_path, "b", seed=999, shards=shards, grad_accum=4,
                        micro_batch=2, checkpoint_dir=stopped.store.dir)
    with pytest.raises(IdentityMismatch, match="global_batch_tokens"):
        resumed.resume("latest")
