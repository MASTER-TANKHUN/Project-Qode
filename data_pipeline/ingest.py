"""Ingestion adapters.

The pipeline core never imports a specific data provider. An adapter's only job
is to yield `DataRecord`s with provenance filled in as far as it can know it;
everything downstream (filtering, dedup, splitting, packing) is provider-blind.

`LocalDirectorySource` is the only adapter that performs I/O in M1. Adapters for
public datasets are declared with the same interface so they can be implemented
later without touching the pipeline -- and deliberately do not download anything
in this phase.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .language import classify_source_type, detect_language
from .schema import DataRecord, content_hash

# Files that cannot be text under any encoding. Skipped before a read is
# attempted -- cheaper than decoding and then rejecting.
BINARY_EXTENSIONS = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".tiff", ".svg",
        ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
        ".exe", ".dll", ".so", ".dylib", ".class", ".jar", ".war",
        ".pyc", ".pyo", ".o", ".a", ".lib", ".obj",
        ".mp3", ".mp4", ".avi", ".mov", ".wav", ".flac", ".ogg", ".webm",
        ".ttf", ".otf", ".woff", ".woff2", ".eot",
        ".db", ".sqlite", ".sqlite3", ".mdb",
        ".pt", ".pth", ".bin", ".safetensors", ".onnx", ".h5", ".npy", ".npz",
        ".parquet", ".arrow", ".feather",
    }
)


class Source(ABC):
    """An ingestion adapter."""

    name: str = "abstract"

    @abstractmethod
    def records(self) -> Iterator[DataRecord]:
        """Yield records. Provenance fields unknown to the adapter stay None."""

    def describe(self) -> dict:
        return {"adapter": self.name, "type": type(self).__name__}


@dataclass
class LocalDirectorySource(Source):
    """Ingest a directory tree of repositories from local disk.

    Expected layout (documented in docs/DATA_PIPELINE.md):

        <root>/
          <repository_id>/
            <files...>

    With `flat=True` the root itself is treated as a single repository, which is
    what the tiny sample corpus and most ad-hoc local testing want.
    """

    root: str | Path
    name: str = "local_dir"
    license: str | None = None
    flat: bool = False
    max_file_bytes: int = 8 * 1024 * 1024
    follow_symlinks: bool = False
    encoding: str = "utf-8"

    def records(self) -> Iterator[DataRecord]:
        root = Path(self.root).resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"ingest root does not exist: {root}")

        # Sorted walk -> deterministic ingestion order, which the split and
        # packing stages rely on for reproducibility.
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if not self.follow_symlinks and path.is_symlink():
                continue
            if path.suffix.lower() in BINARY_EXTENSIONS:
                continue
            try:
                if path.stat().st_size > self.max_file_bytes:
                    continue
            except OSError:
                continue

            relative = path.relative_to(root)
            if self.flat:
                repository_id = root.name
                file_path = relative.as_posix()
            else:
                parts = relative.parts
                if len(parts) < 2:
                    continue  # loose file at root, no repository to attribute it to
                repository_id = parts[0]
                file_path = Path(*parts[1:]).as_posix()

            try:
                text = path.read_text(encoding=self.encoding)
            except (UnicodeDecodeError, OSError):
                # Emit it as a rejected record rather than dropping it, so the
                # quality report's byte accounting stays complete.
                yield DataRecord(
                    source=self.name,
                    repository_id=repository_id,
                    file_path=file_path,
                    content="",
                    license=self.license,
                    rejected=True,
                    rejection_reason="unreadable_or_undecodable",
                )
                continue

            language = detect_language(file_path, text)
            yield DataRecord(
                source=self.name,
                repository_id=repository_id,
                file_path=file_path,
                content=text,
                license=self.license,
                language=language,
                source_type=classify_source_type(file_path, language),
                content_hash=content_hash(text),
                execution_available=None,
            )


@dataclass
class InMemorySource(Source):
    """Adapter over already-constructed records. Used by tests and by callers
    that produced records some other way."""

    items: list[DataRecord]
    name: str = "in_memory"

    def records(self) -> Iterator[DataRecord]:
        yield from self.items


class HuggingFaceDatasetSource(Source):
    """Adapter placeholder for `datasets`-backed public corpora.

    Still unimplemented, and still raising. The `datasets` streaming API has no
    structural ceiling -- an iterator over a 1 TB dataset looks exactly like an
    iterator over a small one -- so a bounded run cannot be expressed in it
    without an out-of-band counter that a caller can forget.

    Superseded in M1.5 by `hf_source.HFParquetSource`, which downloads whole
    parquet shards through `huggingface_hub` and streams them with `pyarrow`.
    There the unit of transfer is a shard whose size is known before the fetch,
    and `IngestLimits` makes the ceiling a required argument. Use that.
    """

    name = "huggingface"

    def __init__(self, dataset: str, split: str = "train", **kwargs):
        self.dataset = dataset
        self.split = split
        self.kwargs = kwargs

    def records(self) -> Iterator[DataRecord]:
        raise NotImplementedError(
            "HuggingFaceDatasetSource is a declared interface, not an implementation. "
            "M1 does not download public corpora. Implement the column mapping "
            "(especially repository_id and license) before enabling it."
        )


ADAPTERS: dict[str, type[Source]] = {
    "local_dir": LocalDirectorySource,
    "in_memory": InMemorySource,
    "huggingface": HuggingFaceDatasetSource,
}
