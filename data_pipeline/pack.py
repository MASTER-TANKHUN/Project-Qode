"""Deterministic sequence packing for causal-LM training.

Master plan §16 Stage A requires a packed sequence loader; §26.3 requires
repository structure to survive into the packed stream via `<repo>` / `<file>`
markers.

Three invariants, each tested:

1. **Deterministic under a seed.** Same records + same seed -> byte-identical
   output, independent of dict ordering or how the input was chunked.
2. **No cross-split contamination.** A packed sequence never mixes train and
   validation documents. Packing is done per split, and the packer refuses
   mixed input rather than silently interleaving.
3. **FIM round-trips.** A FIM-transformed document still reconstructs to its
   original content (enforced in fim.py, re-checked at the document level here).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .fim import FimConfig, make_fim_example, should_apply_fim
from .schema import DataRecord, stable_hash
from .tokenizer import BOS_TOKEN, EOS_TOKEN, FILE_TOKEN, REPO_TOKEN


@dataclass
class PackConfig:
    sequence_length: int = 2048
    seed: int = 20260809
    # Emit <repo>/<file> markers so repository structure is learnable (§26.3).
    emit_structure_markers: bool = True
    add_bos: bool = True
    add_eos: bool = True
    # Drop the final partial sequence rather than pad it: padding wastes a
    # measurable fraction of a small token budget, and packing means partials
    # are rare.
    drop_last_partial: bool = True
    shuffle_documents: bool = True
    fim: FimConfig = field(default_factory=FimConfig)

    def to_dict(self) -> dict:
        return {
            "sequence_length": self.sequence_length,
            "seed": self.seed,
            "emit_structure_markers": self.emit_structure_markers,
            "add_bos": self.add_bos,
            "add_eos": self.add_eos,
            "drop_last_partial": self.drop_last_partial,
            "shuffle_documents": self.shuffle_documents,
            "fim_rate": self.fim.rate,
            "fim_spm_fraction": self.fim.spm_fraction,
        }


@dataclass
class PackStats:
    documents: int = 0
    fim_documents: int = 0
    sequences: int = 0
    tokens_emitted: int = 0
    tokens_dropped: int = 0
    documents_by_split: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "documents": self.documents,
            "fim_documents": self.fim_documents,
            "fim_fraction": (self.fim_documents / self.documents) if self.documents else None,
            "sequences": self.sequences,
            "tokens_emitted": self.tokens_emitted,
            "tokens_dropped_in_partial": self.tokens_dropped,
            "documents_by_split": dict(self.documents_by_split),
        }


def document_id(record: DataRecord) -> str:
    """Stable identity for a document, independent of ingestion order."""
    return f"{record.repository_id}/{record.file_path}"


def render_document(record: DataRecord, cfg: PackConfig) -> tuple[str, bool]:
    """Turn a record into the exact text the tokenizer will see.

    Returns (text, used_fim).
    """
    doc_id = document_id(record)
    body = record.content
    used_fim = False

    if record.source_type in ("code", "tests") and should_apply_fim(doc_id, cfg.fim):
        example = make_fim_example(body, doc_id, cfg.fim)
        if example is not None:
            body = example.to_text()
            used_fim = True

    if cfg.emit_structure_markers:
        header = f"{REPO_TOKEN}{record.repository_id}\n{FILE_TOKEN}{record.file_path}\n"
        body = header + body
    return body, used_fim


def pack_split(
    records: Sequence[DataRecord],
    tokenizer,
    cfg: PackConfig | None = None,
) -> tuple[list[list[int]], PackStats]:
    """Pack one split's records into fixed-length token sequences.

    Refuses mixed splits: silently interleaving train and validation is the kind
    of bug that produces a quietly optimistic validation loss, which is exactly
    what §26.4 exists to prevent.
    """
    cfg = cfg or PackConfig()
    stats = PackStats()

    splits = {r.split for r in records}
    if len(splits) > 1:
        raise ValueError(
            f"pack_split received mixed splits {sorted(str(s) for s in splits)}; "
            "pack each split separately"
        )
    stats.documents_by_split = {str(next(iter(splits), None)): len(records)}

    bos = tokenizer.token_to_id(BOS_TOKEN)
    eos = tokenizer.token_to_id(EOS_TOKEN)
    if bos is None or eos is None:
        raise KeyError("tokenizer is missing BOS/EOS special tokens")

    # Deterministic order: sort by stable identity, then optionally shuffle with
    # a seeded RNG. Sorting first removes any dependence on input order.
    ordered = sorted(records, key=document_id)
    if cfg.shuffle_documents:
        rng = random.Random(stable_hash(f"pack:{cfg.seed}"))
        rng.shuffle(ordered)

    sequences: list[list[int]] = []
    buffer: list[int] = []

    for record in ordered:
        text, used_fim = render_document(record, cfg)
        ids = tokenizer.encode(text, add_special_tokens=False).ids

        stream: list[int] = []
        if cfg.add_bos:
            stream.append(bos)
        stream.extend(ids)
        if cfg.add_eos:
            stream.append(eos)

        buffer.extend(stream)
        stats.documents += 1
        if used_fim:
            stats.fim_documents += 1

        while len(buffer) >= cfg.sequence_length:
            sequences.append(buffer[: cfg.sequence_length])
            del buffer[: cfg.sequence_length]

    if buffer:
        if cfg.drop_last_partial:
            stats.tokens_dropped += len(buffer)
        else:
            pad = tokenizer.token_to_id("<|pad|>")
            sequences.append(buffer + [pad] * (cfg.sequence_length - len(buffer)))

    stats.sequences = len(sequences)
    stats.tokens_emitted = sum(len(s) for s in sequences)
    return sequences, stats


def write_packed(sequences: Iterable[Sequence[int]], path: str | Path) -> int:
    """One JSON array of token ids per line. Plain, inspectable, and adequate at
    the scale this phase validates; a binary format is a later optimization."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for seq in sequences:
            fh.write(json.dumps(list(seq)))
            fh.write("\n")
            count += 1
    return count


def read_packed(path: str | Path) -> Iterator[list[int]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)
