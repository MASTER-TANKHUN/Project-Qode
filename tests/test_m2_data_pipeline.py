"""Shards and the loader, tested on the properties training silently depends on.

Master plan §16 Stage A calls for a deterministic pipeline and a packed sequence
loader. Both failure modes these tests target are silent: a loader that is
non-deterministic still trains, and a tokenizer mismatch still produces a
falling loss curve. Neither shows up in a metric.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from train.data_loader import LoaderConfig, ShardDataLoader
from train.shards import (
    Shard, ShardSet, ShardTruncated, TokenizerMismatch, check_receipt_and_hashes, dtype_for_vocab, write_shard,
)

SEQ_LEN = 16
VOCAB = 512


def make_shard(tmp_path, name, n_seq, *, split="train", vocab=VOCAB, tok="tok_a", rev="r1", offset=0):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([7, offset])))
    seqs = [rng.integers(0, vocab, SEQ_LEN).tolist() for _ in range(n_seq)]
    path = tmp_path / name
    write_shard(
        seqs, path, split=split, sequence_length=SEQ_LEN, vocab_size=vocab,
        tokenizer_id=tok, tokenizer_revision=rev,
    )
    return path


# -- shards ------------------------------------------------------------------


def test_dtype_is_the_smallest_exact_one():
    assert dtype_for_vocab(32_768) == np.uint16
    assert dtype_for_vocab(65_536) == np.uint16
    assert dtype_for_vocab(65_537) == np.uint32
    with pytest.raises(ValueError):
        dtype_for_vocab(0)


def test_roundtrip_is_exact(tmp_path):
    seqs = [[i % VOCAB for i in range(SEQ_LEN)] for _ in range(5)]
    path = tmp_path / "s0"
    header = write_shard(
        seqs, path, split="train", sequence_length=SEQ_LEN, vocab_size=VOCAB,
        tokenizer_id="tok_a", tokenizer_revision="r1",
    )
    shard = Shard(path)
    assert len(shard) == 5
    assert header.n_tokens == 5 * SEQ_LEN
    for i, expected in enumerate(seqs):
        assert shard[i].tolist() == expected
    assert shard.verify()


def test_out_of_range_token_is_rejected(tmp_path):
    """A token id at or above vocab_size indexes past the embedding table. It
    would either crash mid-run or, after a uint16 cast, become a different
    valid token."""
    with pytest.raises(ValueError, match="outside"):
        write_shard(
            [[VOCAB] * SEQ_LEN], tmp_path / "bad", split="train",
            sequence_length=SEQ_LEN, vocab_size=VOCAB,
            tokenizer_id="t", tokenizer_revision="r",
        )


def test_ragged_sequence_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="expected"):
        write_shard(
            [[1] * (SEQ_LEN - 1)], tmp_path / "bad", split="train",
            sequence_length=SEQ_LEN, vocab_size=VOCAB,
            tokenizer_id="t", tokenizer_revision="r",
        )


def test_corruption_is_detected(tmp_path):
    path = make_shard(tmp_path, "s0", 4)
    shard = Shard(path)
    assert shard.verify()
    with shard.bin_path.open("r+b") as fh:
        fh.seek(0)
        fh.write(b"\xff\xff")
    assert not Shard(path).verify()


def test_optional_loss_mask_roundtrips_and_masks_shifted_labels(tmp_path):
    seqs = [[10, 11, 12, 13] + [14] * (SEQ_LEN - 4)]
    masks = [[0, 1, 0, 1] + [1] * (SEQ_LEN - 4)]
    path = tmp_path / "masked"
    header = write_shard(
        seqs,
        path,
        split="train",
        sequence_length=SEQ_LEN,
        vocab_size=VOCAB,
        tokenizer_id="tok_a",
        tokenizer_revision="r1",
        loss_masks=masks,
    )
    shard = Shard(path)
    assert header.loss_mask_sha256 is not None
    assert header.loss_mask_true_tokens == SEQ_LEN - 2
    assert shard.verify()
    assert shard.get_loss_mask(0).tolist() == [bool(value) for value in masks[0]]

    loader = ShardDataLoader(
        ShardSet([shard]), LoaderConfig(micro_batch_size=1, shuffle=False)
    )
    inputs, labels = loader.next_batch()
    assert inputs[0, :3].tolist() == [10, 11, 12]
    # A token mask applies to that token as a target, hence the one-position
    # shift relative to input_ids.
    assert labels[0, :3].tolist() == [11, -100, 13]


def test_loss_mask_corruption_and_resume_drift_are_detected(tmp_path):
    seqs = [[index % VOCAB for index in range(SEQ_LEN)] for _ in range(4)]
    ones = [[1] * SEQ_LEN for _ in seqs]
    path = tmp_path / "masked"
    write_shard(
        seqs, path, split="train", sequence_length=SEQ_LEN, vocab_size=VOCAB,
        tokenizer_id="tok_a", tokenizer_revision="r1", loss_masks=ones,
    )
    original = ShardDataLoader(
        ShardSet([Shard(path)]), LoaderConfig(micro_batch_size=1, shuffle=False)
    )
    state = original.state_dict()
    with path.with_suffix(".mask.bin").open("r+b") as handle:
        handle.seek(0)
        handle.write(b"\x00")
    assert not Shard(path).verify()

    zeros_path = tmp_path / "different_mask"
    write_shard(
        seqs, zeros_path, split="train", sequence_length=SEQ_LEN, vocab_size=VOCAB,
        tokenizer_id="tok_a", tokenizer_revision="r1",
        loss_masks=[[0] * SEQ_LEN for _ in seqs],
    )
    changed = ShardDataLoader(
        ShardSet([Shard(zeros_path)]), LoaderConfig(micro_batch_size=1, shuffle=False)
    )
    with pytest.raises(RuntimeError, match="loss-mask hashes"):
        changed.load_state_dict(state)


def test_truncated_or_missing_shard_files_raise_not_skip(tmp_path):
    # SFT2 2026-12-01: a truncated train_0001.mask.bin was silently skipped and half the data never trained.
    seqs = [[i % VOCAB for i in range(SEQ_LEN)] for _ in range(4)]
    for name in ("train_0000", "train_0001"):
        write_shard(seqs, tmp_path / name, split="train", sequence_length=SEQ_LEN, vocab_size=VOCAB,
                    tokenizer_id="tok_a", tokenizer_revision="r1", loss_masks=[[1] * SEQ_LEN for _ in seqs])
    (tmp_path / "BUILD_RECEIPT.json").write_text('{"train_rows": 8}', encoding="utf-8")
    full = ShardSet.from_dir(tmp_path, split="train")
    assert "SHA OK" in check_receipt_and_hashes(full, tmp_path, "train_rows")
    full.close()

    mask = tmp_path / "train_0001.mask.bin"
    mask.write_bytes(mask.read_bytes()[:-5])
    with pytest.raises(ShardTruncated, match="mask.bin"):
        ShardSet.from_dir(tmp_path, split="train")
    mask.unlink()
    with pytest.raises(ShardTruncated, match="missing"):
        ShardSet.from_dir(tmp_path, split="train")
    (tmp_path / "train_0001.json").unlink()   # a whole shard gone: only the receipt can tell
    short = ShardSet.from_dir(tmp_path, split="train")
    with pytest.raises(ShardTruncated, match="train_rows=8"):
        check_receipt_and_hashes(short, tmp_path, "train_rows")
    short.close()


# -- the tokenizer version lock ---------------------------------------------


def test_shards_from_two_tokenizers_cannot_form_a_set(tmp_path):
    a = Shard(make_shard(tmp_path, "a", 4, tok="tok_a"))
    b = Shard(make_shard(tmp_path, "b", 4, tok="tok_b", offset=1))
    with pytest.raises(TokenizerMismatch, match="not\\s+interchangeable"):
        ShardSet([a, b])


def test_revision_bump_is_also_a_mismatch(tmp_path):
    """Same tokenizer id, retrained -- ids move. This is the case most likely to
    slip through, because the name still looks right."""
    a = Shard(make_shard(tmp_path, "a", 4, tok="tok_a", rev="r1"))
    b = Shard(make_shard(tmp_path, "b", 4, tok="tok_a", rev="r2", offset=1))
    with pytest.raises(TokenizerMismatch):
        ShardSet([a, b])


def test_mixing_splits_is_rejected(tmp_path):
    a = Shard(make_shard(tmp_path, "a", 4, split="train"))
    b = Shard(make_shard(tmp_path, "b", 4, split="validation", offset=1))
    with pytest.raises(ValueError, match="optimistic"):
        ShardSet([a, b])


def test_model_data_tokenizer_lock(tmp_path):
    s = ShardSet([Shard(make_shard(tmp_path, "a", 4, tok="tok_a", rev="r1"))])
    s.assert_compatible_with("tok_a", "r1", VOCAB)
    with pytest.raises(TokenizerMismatch, match="vocab_size"):
        s.assert_compatible_with("tok_a", "r1", VOCAB + 1)
    with pytest.raises(TokenizerMismatch, match="tokenizer_id"):
        s.assert_compatible_with("tok_z", "r1", VOCAB)


def test_shardset_indexes_across_shard_boundaries(tmp_path):
    a = Shard(make_shard(tmp_path, "a", 3, offset=0))
    b = Shard(make_shard(tmp_path, "b", 5, offset=1))
    s = ShardSet([a, b])
    assert len(s) == 8
    assert s[0].tolist() == a[0].tolist()
    assert s[2].tolist() == a[2].tolist()
    assert s[3].tolist() == b[0].tolist()
    assert s[7].tolist() == b[4].tolist()
    with pytest.raises(IndexError):
        s[8]


# -- the loader --------------------------------------------------------------


_loader_seq = iter(range(1000))


def loader(tmp_path, n_seq=32, micro=4, **kw):
    """Each call gets its own shard file.

    Not just hygiene: an open memmap holds a file lock on Windows, so rewriting
    a shard that a live loader is reading fails with EINVAL. That is the right
    behaviour -- shards must not be mutated under a running job -- but it means
    a test wanting two independent loaders needs two files.
    """
    name = f"a{next(_loader_seq)}"
    s = ShardSet([Shard(make_shard(tmp_path, name, n_seq))])
    return ShardDataLoader(s, LoaderConfig(micro_batch_size=micro, **kw))


def test_same_seed_gives_the_same_batches(tmp_path):
    a = loader(tmp_path, seed=11)
    b = loader(tmp_path, seed=11)
    for _ in range(10):
        xa, ya = a.next_batch()
        xb, yb = b.next_batch()
        assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_different_seed_gives_different_batches(tmp_path):
    a = loader(tmp_path, seed=11)
    b = loader(tmp_path, seed=12)
    assert not torch.equal(a.next_batch()[0], b.next_batch()[0])


def test_seed_and_epoch_do_not_alias(tmp_path):
    """(seed=1, epoch=2) must not equal (seed=2, epoch=1).

    A seed+epoch sum would make them identical, which correlates the arms of a
    seed-paired experiment without changing anything visible.
    """
    a = loader(tmp_path, seed=1)
    a.sequences_consumed = 2 * a.sequences_per_epoch
    b = loader(tmp_path, seed=2)
    b.sequences_consumed = 1 * b.sequences_per_epoch
    assert not torch.equal(a.next_batch()[0], b.next_batch()[0])


def test_labels_are_the_inputs_shifted_by_one(tmp_path):
    x, y = loader(tmp_path).next_batch()
    assert x.shape == y.shape == (4, SEQ_LEN - 1)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_position_is_a_pure_function_of_the_counter(tmp_path):
    """Resume is only exact if a fresh loader fast-forwarded to position N
    yields exactly what a running loader yields at N."""
    running = loader(tmp_path, seed=5)
    for _ in range(7):
        running.next_batch()
    expected = running.next_batch()

    fresh = loader(tmp_path, seed=5)
    fresh.load_state_dict({**running.state_dict(), "sequences_consumed": 7 * 4})
    got = fresh.next_batch()
    assert torch.equal(expected[0], got[0]) and torch.equal(expected[1], got[1])


def test_epoch_advances_and_reshuffles(tmp_path):
    ld = loader(tmp_path, n_seq=32, micro=4, seed=3)
    first = [ld.next_batch()[0] for _ in range(8)]
    assert ld.epoch == 1
    second = [ld.next_batch()[0] for _ in range(8)]
    assert not all(torch.equal(a, b) for a, b in zip(first, second))
    # Same sequences, different order: every epoch is a permutation.
    fa = torch.cat([b.reshape(-1) for b in first]).sort().values
    fb = torch.cat([b.reshape(-1) for b in second]).sort().values
    assert torch.equal(fa, fb)


def test_epoch_quantizes_to_the_micro_batch(tmp_path):
    """drop_last means an epoch is a whole number of micro-batches, so every
    optimizer step sees the same token count (§9A.2)."""
    ld = loader(tmp_path, n_seq=30, micro=4)
    assert ld.sequences_per_epoch == 28


def test_a_batch_never_straddles_two_epochs(tmp_path):
    ld = loader(tmp_path, n_seq=30, micro=4, seed=9)
    for _ in range(7):
        ld.next_batch()
    assert ld.offset_in_epoch == 0 and ld.epoch == 1
    ld.next_batch()
    assert ld.epoch == 1


def test_resume_against_different_data_is_refused(tmp_path, tmp_path_factory):
    ld = loader(tmp_path, n_seq=32)
    state = ld.state_dict()
    other = tmp_path_factory.mktemp("other")
    bigger = ShardSet([Shard(make_shard(other, "a", 64))])
    fresh = ShardDataLoader(bigger, LoaderConfig(micro_batch_size=4))
    with pytest.raises(RuntimeError, match="corpus size"):
        fresh.load_state_dict(state)
    fresh.load_state_dict(state, strict=False)  # explicit opt-out still works


def test_resume_against_a_changed_seed_is_refused(tmp_path):
    state = loader(tmp_path, seed=1).state_dict()
    with pytest.raises(RuntimeError, match="seed"):
        loader(tmp_path, seed=2).load_state_dict(state)
