"""Payload reader families: containers in, raw rows out.

Every reader here answers exactly one question — how do rows come out of this
container — and deliberately answers none of the others.  It does not know
which field is the document, which split is in scope, or what one record is.
Those live in the frozen ``source_read_contract`` for the allocation, because
they differ per source and guessing them silently changes what the corpus is.

Each row is yielded as ``(origin, mapping)``.  ``origin`` identifies where the
row came from so a contract can build a stable record identity from it; the
mapping is the container's own row, unfiltered and unrenamed.

Readers declare what they can do with bytes that are *already local*: a
line-oriented stream can stop mid-container, a parquet file or whole-document
JSON blob cannot.  That is a property of the format, so it lives here.

It is emphatically not a statement about acquisition.  Every reader below is
handed a ``Path`` to a file some adapter already fetched in full, so a reader
that stops at row one still costs the whole container on the wire.  Whether an
allocation belongs in a byte-bounded stage is decided by the physical envelope
in ``m17_envelope`` — transfer and materialization — with these capabilities as
one input among several, never on their own.
"""

from __future__ import annotations

import bz2
import csv
import gzip
import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping


@dataclass(frozen=True)
class ReaderCapabilities:
    #: Rows are produced without holding the whole container in memory.
    streaming_ingest: bool
    #: Ingest can stop at the budget without reading the remaining bytes.
    early_stop_safe: bool
    #: The whole container must be local before the first row can be produced.
    container_download_required: bool

    def to_dict(self) -> dict[str, bool]:
        return {
            "streaming_ingest": self.streaming_ingest,
            "early_stop_safe": self.early_stop_safe,
            "container_download_required": self.container_download_required,
        }


STREAMED = ReaderCapabilities(True, True, False)
#: Columnar and whole-document formats need the complete file before row one.
WHOLE_CONTAINER = ReaderCapabilities(True, False, True)


@dataclass(frozen=True)
class Origin:
    """Where a row came from, in terms a contract can hash."""

    container: str
    member: str | None
    row_index: int

    def to_dict(self) -> dict[str, Any]:
        return {"container": self.container, "member": self.member, "row_index": self.row_index}


def _text_lines(handle: io.IOBase, encoding: str) -> Iterator[str]:
    for line in io.TextIOWrapper(handle, encoding=encoding, errors="strict"):
        stripped = line.strip()
        if stripped:
            yield stripped


def _json_lines(path: Path, opener, encoding: str) -> Iterator[tuple[Origin, Mapping[str, Any]]]:
    with opener(path) as handle:
        for index, line in enumerate(_text_lines(handle, encoding)):
            yield Origin(str(path), None, index), json.loads(line)


def read_jsonl(path: Path, *, encoding: str = "utf-8", **_: Any):
    return _json_lines(path, lambda p: p.open("rb"), encoding)


def read_jsonl_gz(path: Path, *, encoding: str = "utf-8", **_: Any):
    return _json_lines(path, lambda p: gzip.open(p, "rb"), encoding)


def read_jsonl_zst(path: Path, *, encoding: str = "utf-8", **_: Any):
    import zstandard

    def opener(target: Path):
        return zstandard.ZstdDecompressor().stream_reader(target.open("rb"))

    return _json_lines(path, opener, encoding)


def read_gz_text(path: Path, *, encoding: str = "utf-8", **_: Any):
    def rows():
        with gzip.open(path, "rb") as handle:
            for index, line in enumerate(_text_lines(handle, encoding)):
                yield Origin(str(path), None, index), {"line": line}

    return rows()


def read_zst_text(path: Path, *, encoding: str = "utf-8", **_: Any):
    import zstandard

    def rows():
        with path.open("rb") as raw:
            with zstandard.ZstdDecompressor().stream_reader(raw) as handle:
                for index, line in enumerate(_text_lines(handle, encoding)):
                    yield Origin(str(path), None, index), {"line": line}

    return rows()


def read_csv_gz(path: Path, *, encoding: str = "utf-8", **_: Any):
    def rows():
        with gzip.open(path, "rt", encoding=encoding, newline="") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                yield Origin(str(path), None, index), dict(row)

    return rows()


def read_json_gz(path: Path, *, encoding: str = "utf-8", **_: Any):
    return _read_whole_json(path, gzip.open, encoding)


def read_json_bz2(path: Path, *, encoding: str = "utf-8", **_: Any):
    return _read_whole_json(path, bz2.open, encoding)


def _read_whole_json(path: Path, opener, encoding: str):
    """A single JSON document. The top-level array, if any, is the row source."""

    def rows():
        with opener(path, "rt", encoding=encoding) as handle:
            document = json.load(handle)
        if isinstance(document, list):
            for index, row in enumerate(document):
                yield Origin(str(path), None, index), row
        else:
            yield Origin(str(path), None, 0), document

    return rows()


def read_parquet(path: Path, *, batch_size: int = 1024, columns=None, **_: Any):
    """Row-group streaming. The file must be local, so this is not early-stop safe."""

    def rows():
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(str(path))
        index = 0
        for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
            for row in batch.to_pylist():
                yield Origin(str(path), None, index), row
                index += 1

    return rows()


def read_tar_gz(path: Path, *, encoding: str = "utf-8", **_: Any):
    """Sequential member traversal; members are yielded as raw text."""

    def rows():
        with tarfile.open(path, "r:gz") as archive:
            index = 0
            for member in archive:
                if not member.isfile():
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                payload = handle.read().decode(encoding, errors="strict")
                yield Origin(str(path), member.name, index), {"path": member.name, "text": payload}
                index += 1

    return rows()


def read_git_tree(path: Path, *, encoding: str = "utf-8", selected=None, **_: Any):
    """Walk a checkout. Which paths are in scope comes from the contract."""

    def rows():
        root = Path(path)
        candidates = sorted(selected) if selected is not None else sorted(
            str(item.relative_to(root)).replace("\\", "/")
            for item in root.rglob("*") if item.is_file() and ".git" not in item.parts
        )
        for index, relative in enumerate(candidates):
            target = root / relative
            if not target.is_file():
                continue
            yield Origin(str(root), relative, index), {
                "path": relative, "text": target.read_text(encoding=encoding, errors="strict"),
            }

    return rows()


def read_generated(path: Path, *, encoding: str = "utf-8", **_: Any):
    """The frozen generator writes canonical JSON lines; read them back verbatim."""

    return _json_lines(Path(path), lambda p: p.open("rb"), encoding)


#: family -> (reader, capabilities). ``composite`` is absent by design: a
#: composite has no container of its own, so the stage runner reads each of its
#: components with that component's own family.
READERS: dict[str, tuple[Any, ReaderCapabilities]] = {
    "jsonl": (read_jsonl, STREAMED),
    "jsonl_gz": (read_jsonl_gz, STREAMED),
    "jsonl_zst": (read_jsonl_zst, STREAMED),
    "gz_text": (read_gz_text, STREAMED),
    "zst_text": (read_zst_text, STREAMED),
    "csv_gz": (read_csv_gz, STREAMED),
    "tar_gz": (read_tar_gz, STREAMED),
    "git_tree": (read_git_tree, STREAMED),
    "generated": (read_generated, STREAMED),
    "json_gz": (read_json_gz, WHOLE_CONTAINER),
    "json_bz2": (read_json_bz2, WHOLE_CONTAINER),
    "parquet": (read_parquet, WHOLE_CONTAINER),
}

#: Formats with no implementation. ``sql_lrz`` needs an lrzip decompressor that
#: is not a dependency of this project; naming it here keeps the shortfall
#: visible in the coverage gate instead of silently absent.
UNIMPLEMENTED_FAMILIES = frozenset({"sql_lrz", "composite"})

IMPLEMENTED_FAMILIES = frozenset(READERS)


def resolve_reader(family: str):
    try:
        return READERS[family]
    except KeyError as exc:
        raise ValueError(f"no payload reader implemented for family: {family}") from exc


def reader_capabilities(family: str) -> ReaderCapabilities:
    return resolve_reader(family)[1]


def iter_rows(family: str, path: str | Path, *, container_id: str | None = None,
              **options) -> Iterator[tuple[Origin, Mapping[str, Any]]]:
    """Rows from a container, optionally under a stable container name.

    Readers name a row's origin by the path they were handed, which is a local
    scratch or cache location.  Record identity is computed from that origin, so
    without an override the same row would get a different ``document_id`` on
    two machines whose hub caches sit in different directories — and a different
    one again when the bytes arrive as a bounded prefix rather than a whole
    file.  ``container_id`` pins the origin to the manifest's unit key instead,
    which is the same everywhere and independent of how the bytes were fetched.
    """

    reader, _capabilities = resolve_reader(family)
    rows = reader(Path(path), **options)
    if container_id is None:
        return rows

    def renamed() -> Iterator[tuple[Origin, Mapping[str, Any]]]:
        for origin, row in rows:
            member = origin.member
            if member is None and origin.container != str(path):
                # A nested reader (tar, git tree) already put the member in the
                # container slot; keep it rather than flattening it away.
                member = origin.container
            yield Origin(container_id, member, origin.row_index), row

    return renamed()


__all__ = [
    "IMPLEMENTED_FAMILIES", "READERS", "STREAMED", "UNIMPLEMENTED_FAMILIES",
    "WHOLE_CONTAINER", "Origin", "ReaderCapabilities", "iter_rows",
    "reader_capabilities", "resolve_reader",
]
