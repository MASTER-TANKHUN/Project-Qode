"""Memory-mapped token shards, with the tokenizer binding written into the shard.

data_pipeline/pack.py already produces packed fixed-length sequences and writes
them as JSONL, correctly describing a binary format as "a later optimization".
This is that optimization, and it is needed now for two reasons that are about
correctness rather than speed:

1. **Deterministic O(1) random access.** A resumable loader must be able to
   fetch sequence i without having parsed sequences 0..i-1. JSONL cannot do
   that, so resume would either replay the file or drift.

2. **Tokenizer version lock.** Master plan §16 Stage A requires a deterministic
   tokenizer/data pipeline, and the M2 agent plan makes the frozen Gate-D
   tokenizer the source of truth while Gate D is still open. Several tokenizers
   will therefore be trained against the same ladder. Token ids are meaningless
   without knowing which tokenizer produced them, and mixing two tokenizers'
   shards in one run produces a model that trains to a plausible-looking loss on
   nonsense. The binding travels in the shard header, and the loader refuses a
   mismatch rather than warning about it.

Layout, per shard:

    <name>.bin    raw little-endian token ids, no header, memory-mappable
    <name>.json   ShardHeader -- shapes, tokenizer binding, content hash
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

SHARD_FORMAT_VERSION = "PQodeShardV3"
#: V1 lacked tokenizer_artifact_sha256. Readable because the field defaults to
#: UNKNOWN, which is honest -- an old shard genuinely does not know its
#: tokenizer's artifact hash, and claiming otherwise would defeat the lock.
READABLE_SHARD_FORMATS = ("PQodeShardV1", "PQodeShardV2", "PQodeShardV3")


def dtype_for_vocab(vocab_size: int) -> np.dtype:
    """Smallest exact integer dtype for this vocabulary.

    uint16 holds 65,536 ids and halves both disk and page-cache pressure versus
    uint32. The boundary is checked rather than assumed because a future
    tokenizer candidate above 65,536 would otherwise wrap silently -- and a
    wrapped token id is a valid token id, so nothing downstream would complain.
    """
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    if vocab_size <= 2**16:
        return np.dtype(np.uint16)
    if vocab_size <= 2**32:
        return np.dtype(np.uint32)
    raise ValueError(f"vocab_size {vocab_size} exceeds uint32")


@dataclass(frozen=True)
class ShardHeader:
    format_version: str
    name: str
    split: str
    sequence_length: int
    n_sequences: int
    dtype: str
    vocab_size: int
    tokenizer_id: str
    tokenizer_revision: str
    content_sha256: str
    pack_config: dict[str, Any]
    #: SHA-256 of the tokenizer artifact itself (the vocab/merges file), not of
    #: its name. Two tokenizers can share an id and revision string and still
    #: differ; only the artifact hash catches that.
    tokenizer_artifact_sha256: str = "UNKNOWN"
    #: Optional uint8 target mask sidecar. A one means that token may be used as
    #: a label; zero means context-only. V1/V2 shards have no sidecar and retain
    #: their historical all-supervised behaviour.
    loss_mask_sha256: str | None = None
    loss_mask_true_tokens: int | None = None

    @property
    def n_tokens(self) -> int:
        return self.n_sequences * self.sequence_length

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "ShardHeader":
        return ShardHeader(**d)


def write_shard(
    sequences: Iterable[Sequence[int]],
    path: str | Path,
    *,
    split: str,
    sequence_length: int,
    vocab_size: int,
    tokenizer_id: str,
    tokenizer_revision: str,
    tokenizer_artifact_sha256: str = "UNKNOWN",
    pack_config: dict[str, Any] | None = None,
    loss_masks: Iterable[Sequence[int | bool]] | None = None,
) -> ShardHeader:
    """Write one shard. Every sequence must be exactly sequence_length long.

    Ragged input is rejected instead of padded: pack.py already decided what to
    do with the final partial sequence (drop or pad, per PackConfig), and a
    second silent padding policy here would make the token count depend on which
    layer handled it.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bin_path = path.with_suffix(".bin")

    dtype = dtype_for_vocab(vocab_size)
    digest = hashlib.sha256()
    mask_digest = hashlib.sha256() if loss_masks is not None else None
    mask_iter = iter(loss_masks) if loss_masks is not None else None
    mask_path = path.with_suffix(".mask.bin")
    mask_handle = mask_path.open("wb") if mask_iter is not None else None
    mask_true_tokens = 0
    count = 0

    try:
        with bin_path.open("wb") as fh:
            for seq in sequences:
                if len(seq) != sequence_length:
                    raise ValueError(
                        f"sequence {count} has length {len(seq)}, expected "
                        f"{sequence_length}; pack the data before sharding it"
                    )
                arr = np.asarray(seq, dtype=np.int64)
                if arr.min() < 0 or arr.max() >= vocab_size:
                    raise ValueError(
                        f"sequence {count} contains token ids outside [0, {vocab_size}); "
                        f"range was [{arr.min()}, {arr.max()}]"
                    )
                buf = arr.astype(dtype).tobytes()
                fh.write(buf)
                digest.update(buf)

                if mask_iter is not None:
                    try:
                        raw_mask = next(mask_iter)
                    except StopIteration as exc:
                        raise ValueError(
                            f"loss_masks ended before sequence {count}; masks and sequences "
                            "must have identical cardinality"
                        ) from exc
                    if len(raw_mask) != sequence_length:
                        raise ValueError(
                            f"loss mask {count} has length {len(raw_mask)}, expected "
                            f"{sequence_length}"
                        )
                    mask_arr = np.asarray(raw_mask)
                    if not np.isin(mask_arr, (0, 1, False, True)).all():
                        raise ValueError(f"loss mask {count} contains a value other than 0/1")
                    mask_buf = mask_arr.astype(np.uint8).tobytes()
                    assert mask_handle is not None and mask_digest is not None
                    mask_handle.write(mask_buf)
                    mask_digest.update(mask_buf)
                    mask_true_tokens += int(mask_arr.astype(np.uint8).sum())
                count += 1
        if mask_iter is not None:
            sentinel = object()
            if next(mask_iter, sentinel) is not sentinel:
                raise ValueError("loss_masks has more rows than sequences")
    finally:
        if mask_handle is not None:
            mask_handle.close()

    header = ShardHeader(
        format_version=SHARD_FORMAT_VERSION,
        name=path.stem,
        split=split,
        sequence_length=sequence_length,
        n_sequences=count,
        dtype=dtype.name,
        vocab_size=vocab_size,
        tokenizer_id=tokenizer_id,
        tokenizer_revision=tokenizer_revision,
        content_sha256=digest.hexdigest(),
        pack_config=pack_config or {},
        tokenizer_artifact_sha256=tokenizer_artifact_sha256,
        loss_mask_sha256=mask_digest.hexdigest() if mask_digest is not None else None,
        loss_mask_true_tokens=mask_true_tokens if mask_digest is not None else None,
    )
    path.with_suffix(".json").write_text(
        json.dumps(header.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    return header


class ShardTruncated(RuntimeError):
    """A shard header whose .bin or .mask.bin is missing or the wrong size. Never skipped."""


class Shard:
    """A memory-mapped shard. Opening does not read the data."""

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        self.header = ShardHeader.from_dict(
            json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        )
        if self.header.format_version not in READABLE_SHARD_FORMATS:
            raise ValueError(
                f"{path}: shard format {self.header.format_version!r}, "
                f"this build reads {READABLE_SHARD_FORMATS}"
            )
        self.bin_path = path.with_suffix(".bin")
        self.mask_path = path.with_suffix(".mask.bin")
        # A truncated copy (SFT2 2026-12-01: train_0001.mask.bin cut short on Drive) must stop the run,
        # never be skipped: check exact byte sizes before mapping.
        rows = self.header.n_sequences * self.header.sequence_length
        expected = [(self.bin_path, rows * np.dtype(self.header.dtype).itemsize)]
        if self.header.loss_mask_sha256 is not None:
            expected.append((self.mask_path, rows))
        for file, size in expected:
            if not file.is_file():
                raise ShardTruncated(f"{path}: {file.name} is missing")
            if file.stat().st_size != size:
                raise ShardTruncated(f"{path}: {file.name} is {file.stat().st_size:,} bytes, header implies {size:,}")
        self._data = np.memmap(
            self.bin_path,
            dtype=np.dtype(self.header.dtype),
            mode="r",
            shape=(self.header.n_sequences, self.header.sequence_length),
        )
        if self.header.loss_mask_sha256 is not None:
            self._loss_mask: np.memmap | None = np.memmap(
                self.mask_path,
                dtype=np.uint8,
                mode="r",
                shape=(self.header.n_sequences, self.header.sequence_length),
            )
        else:
            self._loss_mask = None

    def __len__(self) -> int:
        return self.header.n_sequences

    def __getitem__(self, index: int) -> np.ndarray:
        return np.asarray(self._data[index], dtype=np.int64)

    def get_loss_mask(self, index: int) -> np.ndarray:
        if self._loss_mask is None:
            return np.ones(self.header.sequence_length, dtype=np.bool_)
        return np.asarray(self._loss_mask[index], dtype=np.bool_)

    def close(self) -> None:
        """Release the memory map.

        Worth an explicit method: on Windows an open memmap holds a file lock,
        so a shard being read cannot be rewritten. That is the behaviour we want
        during a run -- data must not change underneath a job -- but it means
        tooling that rebuilds shards has to close them first rather than relying
        on garbage collection to get there eventually.
        """
        data = getattr(self, "_data", None)
        if data is not None:
            mmap = getattr(data, "_mmap", None)
            if mmap is not None:
                mmap.close()
            self._data = None
        loss_mask = getattr(self, "_loss_mask", None)
        if loss_mask is not None:
            mmap = getattr(loss_mask, "_mmap", None)
            if mmap is not None:
                mmap.close()
            self._loss_mask = None

    def verify(self) -> bool:
        """Re-hash the bytes on disk against the header.

        Not called on every open -- that would read the whole shard and defeat
        the memmap. Called by the preflight check before a run starts, where
        paying for it once is the point.
        """
        digest = hashlib.sha256()
        with self.bin_path.open("rb") as fh:
            for block in iter(lambda: fh.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != self.header.content_sha256:
            return False
        if self.header.loss_mask_sha256 is not None:
            if not self.mask_path.is_file():
                return False
            mask_digest = hashlib.sha256()
            with self.mask_path.open("rb") as fh:
                for block in iter(lambda: fh.read(8 << 20), b""):
                    mask_digest.update(block)
            if mask_digest.hexdigest() != self.header.loss_mask_sha256:
                return False
        return True


class TokenizerMismatch(RuntimeError):
    """Raised when shards, or a shard and a model, disagree about the tokenizer."""


class ShardSet:
    """An ordered set of shards for one split, verified to share a tokenizer."""

    def __init__(self, shards: Sequence[Shard]) -> None:
        if not shards:
            raise ValueError("ShardSet requires at least one shard")
        self.shards = list(shards)
        first = self.shards[0].header
        for shard in self.shards[1:]:
            h = shard.header
            for field in (
                "tokenizer_id", "tokenizer_revision", "vocab_size",
                "tokenizer_artifact_sha256",
            ):
                if getattr(h, field) != getattr(first, field):
                    raise TokenizerMismatch(
                        f"shard {h.name!r} has {field}={getattr(h, field)!r} but "
                        f"shard {first.name!r} has {getattr(first, field)!r}. "
                        f"Token ids from different tokenizers are not "
                        f"interchangeable; these shards cannot train one model."
                    )
            if h.sequence_length != first.sequence_length:
                raise ValueError(
                    f"shard {h.name!r} sequence_length={h.sequence_length} != "
                    f"{first.sequence_length}"
                )
            if h.split != first.split:
                raise ValueError(
                    f"shard {h.name!r} is split {h.split!r}, expected {first.split!r}; "
                    f"mixing splits is how a validation loss becomes optimistic"
                )
        # Prefix sums give O(log n) global-index -> (shard, offset) resolution,
        # which is what makes a flat deterministic permutation over the whole
        # split possible without concatenating the shards on disk.
        self._offsets = np.cumsum([0] + [len(s) for s in self.shards])

    @classmethod
    def from_dir(cls, directory: str | Path, split: str | None = None) -> "ShardSet":
        directory = Path(directory)
        shards = []
        for header_path in sorted(directory.glob("*.json")):
            # A shard is a (.json, .bin) pair. Directories legitimately hold
            # other json -- build receipts, notes -- and treating every json as
            # a header made an unrelated sidecar break the whole load.
            try:
                header = ShardHeader.from_dict(json.loads(header_path.read_text(encoding="utf-8")))
            except (TypeError, KeyError, ValueError, json.JSONDecodeError):
                # Parsed as JSON but is not a shard header. Skipped rather than
                # fatal for the same reason.
                continue
            if split is None or header.split == split:
                # A real header whose data is missing or truncated raises here (ShardTruncated).
                # It used to be skipped, which silently dropped half the SFT2 data (2026-12-01).
                shards.append(Shard(header_path.with_suffix("")))
        if not shards:
            raise FileNotFoundError(
                f"no shards for split={split!r} in {directory}"
            )
        return cls(shards)

    @property
    def tokenizer_id(self) -> str:
        return self.shards[0].header.tokenizer_id

    @property
    def tokenizer_revision(self) -> str:
        return self.shards[0].header.tokenizer_revision

    @property
    def vocab_size(self) -> int:
        return self.shards[0].header.vocab_size

    @property
    def tokenizer_artifact_sha256(self) -> str:
        return self.shards[0].header.tokenizer_artifact_sha256

    @property
    def sequence_length(self) -> int:
        return self.shards[0].header.sequence_length

    @property
    def split(self) -> str:
        return self.shards[0].header.split

    def __len__(self) -> int:
        return int(self._offsets[-1])

    def __getitem__(self, index: int) -> np.ndarray:
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard_idx = int(np.searchsorted(self._offsets, index, side="right") - 1)
        return self.shards[shard_idx][index - int(self._offsets[shard_idx])]

    def get_loss_mask(self, index: int) -> np.ndarray:
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard_idx = int(np.searchsorted(self._offsets, index, side="right") - 1)
        return self.shards[shard_idx].get_loss_mask(index - int(self._offsets[shard_idx]))

    def assert_compatible_with(self, tokenizer_id: str, tokenizer_revision: str, vocab_size: int) -> None:
        """Version lock. Called before a run starts, and again on resume."""
        problems = []
        if self.tokenizer_id != tokenizer_id:
            problems.append(f"tokenizer_id {self.tokenizer_id!r} != {tokenizer_id!r}")
        if self.tokenizer_revision != tokenizer_revision:
            problems.append(
                f"tokenizer_revision {self.tokenizer_revision!r} != {tokenizer_revision!r}"
            )
        if self.vocab_size != vocab_size:
            problems.append(f"vocab_size {self.vocab_size} != {vocab_size}")
        if problems:
            raise TokenizerMismatch(
                "data and model disagree about the tokenizer: "
                + "; ".join(problems)
            )

    def close(self) -> None:
        for shard in self.shards:
            shard.close()

    def manifest_hash(self) -> str:
        """One hash covering dataset identity and content.

        Distinct from the per-shard content hashes: this also covers the shard
        *set* -- adding, removing or reordering shards changes it even when
        every individual shard is untouched.
        """
        blob = json.dumps(self.manifest(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def manifest(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "tokenizer_id": self.tokenizer_id,
            "tokenizer_revision": self.tokenizer_revision,
            "tokenizer_artifact_sha256": self.tokenizer_artifact_sha256,
            "vocab_size": self.vocab_size,
            "sequence_length": self.sequence_length,
            "n_sequences": len(self),
            "n_tokens": len(self) * self.sequence_length,
            "shards": [
                ({
                    "name": s.header.name,
                    "n_sequences": s.header.n_sequences,
                    "content_sha256": s.header.content_sha256,
                } | ({
                    "loss_mask_sha256": s.header.loss_mask_sha256,
                    "loss_mask_true_tokens": s.header.loss_mask_true_tokens,
                } if s.header.loss_mask_sha256 is not None else {}))
                for s in self.shards
            ],
        }


def iter_verify(shard_set: ShardSet) -> Iterator[tuple[str, bool]]:
    for shard in shard_set.shards:
        yield shard.header.name, shard.verify()


def check_receipt_and_hashes(shard_set: ShardSet, directory: str | Path, rows_key: str) -> str:
    """Preflight: row count equals BUILD_RECEIPT[rows_key] (when the receipt has it), and every
    shard re-hashes to its header. Raises on any mismatch; returns a one-line summary."""
    receipt_path = Path(directory) / "BUILD_RECEIPT.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
    if rows_key in receipt and int(receipt[rows_key]) != len(shard_set):
        raise ShardTruncated(f"{directory}: {len(shard_set):,} {shard_set.split} rows loaded, "
                             f"BUILD_RECEIPT {rows_key}={int(receipt[rows_key]):,}")
    bad = [name for name, ok in iter_verify(shard_set) if not ok]
    if bad:
        raise ShardTruncated(f"{directory}: SHA mismatch in {bad}")
    rows = f"receipt {rows_key} OK" if rows_key in receipt else f"no receipt {rows_key}"
    return f"{len(shard_set.shards)} shards, {len(shard_set):,} rows, {rows}, SHA OK"
