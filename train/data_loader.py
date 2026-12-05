"""Deterministic, resumable batch iteration over token shards.

Master plan §16 Stage A: "deterministic tokenizer/data pipeline", "packed
sequence loader", "checkpoint/resume exactness". Those three are one problem.
A loader is only resume-exact if the sequence a run sees at step N is a pure
function of (seed, N) -- not of how many times the process was restarted, how
many workers ran, or where an iterator happened to be when it was killed.

The design that buys this:

  * **State is one integer.** `sequences_consumed`. Epoch and within-epoch
    offset are derived from it, never tracked separately, so they cannot
    disagree after a restart.
  * **Permutation is derived, not stored.** Epoch e's ordering is
    `Generator(PCG64(SeedSequence([seed, e]))).permutation(n)`. Recomputing it
    on resume is O(n) once and removes the need to checkpoint an ordering that
    could be restored against a different shard set.
  * **No shuffle buffer.** A streaming shuffle buffer's contents are part of the
    loader's state; reproducing them across a restart means checkpointing the
    buffer. Random access over a memmap makes the buffer unnecessary.

The cost is that the permutation is over sequence indices rather than tokens,
which is exactly what the packed representation makes correct: pack.py already
shuffled documents with its own seed before packing them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import torch

from .shards import ShardSet


@dataclass(frozen=True)
class LoaderConfig:
    micro_batch_size: int
    seed: int = 20260814
    #: Reshuffle each epoch. Off is useful for exact-repeat debugging, where a
    #: second pass must present identical batches to the first.
    shuffle: bool = True
    #: Drop a final partial micro-batch at the end of an epoch. Required to be
    #: True: every optimizer step must see the same token count, because §9A.2
    #: specifies batch size in tokens so that it cannot change mid-run. False is
    #: rejected at construction rather than accepted and quietly mishandled.
    drop_last: bool = True


class ShardDataLoader:
    """Iterates (input_ids, labels) micro-batches.

    Each packed sequence of length T yields T-1 supervised positions:
    input = seq[:-1], labels = seq[1:]. The lost position is the price of not
    reaching across a sequence boundary for a label, which would leak the first
    token of an unrelated document into the previous one's loss.
    """

    def __init__(
        self,
        shard_set: ShardSet,
        cfg: LoaderConfig,
        device: torch.device | str = "cpu",
    ) -> None:
        if not cfg.drop_last:
            # This used to be accepted and was silently wrong: with
            # drop_last=False the epoch is not quantized to the micro-batch, so
            # the final 0 < n % micro_batch sequences triggered the
            # epoch-boundary path and were skipped entirely -- the opposite of
            # what the setting promises.
            #
            # The fix is to refuse rather than to emit a short batch. §9A.2
            # specifies batch size in tokens precisely so the effective batch
            # cannot change mid-run, and a partial batch changes it silently.
            # Full-coverage iteration for evaluation lives in eval/harness.py,
            # which walks the shards directly and has no optimizer to perturb.
            raise ValueError(
                "drop_last=False is not supported for training. It would either "
                "skip the epoch tail (the old behaviour) or emit a short batch, "
                "which changes the effective batch size §9A.2 pins in tokens. "
                "Use eval/harness.py for full-coverage iteration."
            )
        self.shards = shard_set
        self.cfg = cfg
        self.device = torch.device(device)
        self.sequences_consumed = 0
        self._epoch_cache: tuple[int, np.ndarray] | None = None

    # -- derived position -------------------------------------------------

    @property
    def n_sequences(self) -> int:
        return len(self.shards)

    @property
    def sequences_per_epoch(self) -> int:
        n = self.n_sequences
        if self.cfg.drop_last:
            per = self.cfg.micro_batch_size
            return (n // per) * per
        return n

    @property
    def epoch(self) -> int:
        return self.sequences_consumed // self.sequences_per_epoch

    @property
    def offset_in_epoch(self) -> int:
        return self.sequences_consumed % self.sequences_per_epoch

    @property
    def supervised_tokens_per_micro_batch(self) -> int:
        return self.cfg.micro_batch_size * (self.shards.sequence_length - 1)

    # -- ordering ---------------------------------------------------------

    def _permutation(self, epoch: int) -> np.ndarray:
        if self._epoch_cache is not None and self._epoch_cache[0] == epoch:
            return self._epoch_cache[1]
        n = self.n_sequences
        if self.cfg.shuffle:
            # SeedSequence([seed, epoch]) rather than seed+epoch: the latter
            # makes (seed=1, epoch=2) and (seed=2, epoch=1) the same run, which
            # silently correlates arms of a seed-paired experiment.
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.cfg.seed, epoch])))
            order = rng.permutation(n)
        else:
            order = np.arange(n)
        self._epoch_cache = (epoch, order)
        return order

    # -- iteration --------------------------------------------------------

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        while True:
            yield self.next_batch()

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        per = self.cfg.micro_batch_size
        order = self._permutation(self.epoch)
        start = self.offset_in_epoch

        indices = []
        for i in range(per):
            pos = start + i
            if pos >= self.sequences_per_epoch:
                # Crossing an epoch boundary mid-micro-batch. Rather than mixing
                # two permutations in one batch, advance the counter to the
                # boundary and take the whole batch from the next epoch, so a
                # batch is always drawn from a single epoch's ordering.
                self.sequences_consumed += i
                return self.next_batch()
            indices.append(int(order[pos]))

        rows = np.stack([self.shards[i] for i in indices])
        target_masks = np.stack([self.shards.get_loss_mask(i) for i in indices])
        self.sequences_consumed += per

        batch = torch.from_numpy(rows).to(torch.int64)
        # clone, not merely contiguous: for batch size one PyTorch may regard a
        # sliced view as contiguous because the size-one stride is irrelevant.
        # In-place label masking would then overwrite the overlapping inputs.
        input_ids = batch[:, :-1].clone()
        labels = batch[:, 1:].clone()
        label_mask = torch.from_numpy(target_masks[:, 1:])
        labels.masked_fill_(~label_mask, -100)
        #: Supervised targets in this batch, counted here on the host so the
        #: trainer need not sync the device to count them.
        self.last_supervised_tokens = int(label_mask.sum())
        if self.device.type != "cpu":
            input_ids = input_ids.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
        return input_ids, labels

    def take(self, n_micro_batches: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [self.next_batch() for _ in range(n_micro_batches)]

    # -- cursor -----------------------------------------------------------

    def resolve(self, global_index: int) -> dict[str, Any]:
        """Which shard and row a flat sequence index lands on."""
        offsets = self.shards._offsets
        shard_idx = int(np.searchsorted(offsets, global_index, side="right") - 1)
        shard = self.shards.shards[shard_idx]
        return {
            "shard_index": shard_idx,
            "shard_id": shard.header.name,
            "index_within_shard": global_index - int(offsets[shard_idx]),
            "shard_sha256": shard.header.content_sha256,
        }

    def cursor(self) -> dict[str, Any]:
        """Exactly where the next batch comes from.

        Reported in full rather than as the bare counter because a resume report
        that says "sequences_consumed: 4194304" is not something a human can
        check against a corpus, and the failure this guards against -- resuming
        into the wrong position -- is only ever caught by someone noticing.

        `shuffle_state` is the *reconstruction* state, not a captured RNG. The
        permutation is a pure function of (seed, epoch), so there is no live
        generator whose internal state could drift; recording the inputs is
        strictly stronger than recording a snapshot of a stream.
        """
        epoch = self.epoch
        offset = self.offset_in_epoch
        cursor: dict[str, Any] = {
            "sequences_consumed": self.sequences_consumed,
            "epoch": epoch,
            "offset_in_epoch": offset,
            "sequences_per_epoch": self.sequences_per_epoch,
            "shuffle_state": {
                "kind": "derived_permutation",
                "algorithm": "numpy.Generator(PCG64(SeedSequence([seed, epoch]))).permutation",
                "seed": self.cfg.seed,
                "epoch": epoch,
                "shuffle": self.cfg.shuffle,
                "n_sequences": self.n_sequences,
            },
        }
        if offset < self.sequences_per_epoch:
            global_index = int(self._permutation(epoch)[offset])
            cursor["next_sequence_index"] = global_index
            cursor.update(self.resolve(global_index))
        return cursor

    # -- checkpointing ----------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        """Everything needed to resume. Deliberately small.

        The shard fingerprint is included so resuming against a different,
        larger, or reordered corpus fails loudly. Resuming a position counter
        into a different dataset would be a silent data-order corruption, and
        the resulting loss curve would look entirely normal.
        """
        return {
            "sequences_consumed": self.sequences_consumed,
            "seed": self.cfg.seed,
            "micro_batch_size": self.cfg.micro_batch_size,
            "shuffle": self.cfg.shuffle,
            "drop_last": self.cfg.drop_last,
            "n_sequences": self.n_sequences,
            "sequence_length": self.shards.sequence_length,
            "tokenizer_id": self.shards.tokenizer_id,
            "tokenizer_revision": self.shards.tokenizer_revision,
            "shard_names": [s.header.name for s in self.shards.shards],
            "shard_hashes": [s.header.content_sha256 for s in self.shards.shards],
            "loss_mask_hashes": [s.header.loss_mask_sha256 for s in self.shards.shards],
            "dataset_manifest_sha256": self.shards.manifest_hash(),
            "cursor": self.cursor(),
        }

    def load_state_dict(self, state: dict[str, Any], strict: bool = True) -> None:
        if strict:
            problems = []
            if state["n_sequences"] != self.n_sequences:
                problems.append(
                    f"corpus size {state['n_sequences']} -> {self.n_sequences}"
                )
            if state["sequence_length"] != self.shards.sequence_length:
                problems.append(
                    f"sequence_length {state['sequence_length']} -> "
                    f"{self.shards.sequence_length}"
                )
            if state["seed"] != self.cfg.seed:
                problems.append(f"seed {state['seed']} -> {self.cfg.seed}")
            if state["micro_batch_size"] != self.cfg.micro_batch_size:
                problems.append(
                    f"micro_batch_size {state['micro_batch_size']} -> "
                    f"{self.cfg.micro_batch_size}; the permutation is over "
                    f"sequences but drop_last quantizes the epoch to it, so the "
                    f"data order after this point would not match the run being resumed"
                )
            if state["shard_hashes"] != [s.header.content_sha256 for s in self.shards.shards]:
                problems.append("shard content hashes differ")
            if state.get("loss_mask_hashes", [None] * len(self.shards.shards)) != [
                s.header.loss_mask_sha256 for s in self.shards.shards
            ]:
                problems.append("loss-mask hashes differ")
            if state["tokenizer_id"] != self.shards.tokenizer_id:
                problems.append(
                    f"tokenizer_id {state['tokenizer_id']!r} -> "
                    f"{self.shards.tokenizer_id!r}"
                )
            if problems:
                raise RuntimeError(
                    "cannot resume the loader against this data: "
                    + "; ".join(problems)
                    + ". Pass strict=False only if the change is intended and recorded."
                )
        self.sequences_consumed = int(state["sequences_consumed"])
        self._epoch_cache = None
