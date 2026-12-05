"""Reader families must extract rows and nothing else.

The point of separating readers from contracts is that a reader cannot quietly
change corpus semantics.  These tests pin that boundary: rows come out
unrenamed and unfiltered, origins are stable, and the declared acquisition
capabilities match what the format can actually do.
"""

from __future__ import annotations

import bz2
import csv
import gzip
import io
import json
import tarfile
import tempfile
from pathlib import Path

import pytest

from data_pipeline.m17_readers import (
    IMPLEMENTED_FAMILIES,
    READERS,
    UNIMPLEMENTED_FAMILIES,
    iter_rows,
    reader_capabilities,
    resolve_reader,
)

ROWS = [
    {"text": "first document", "url": "https://example.invalid/1", "extra": 1},
    {"text": "second document", "url": "https://example.invalid/2", "extra": 2},
    {"text": "third document", "url": "https://example.invalid/3", "extra": 3},
]


def _write(tmp: Path, family: str) -> Path:
    if family == "jsonl":
        path = tmp / "rows.jsonl"
        path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in ROWS))
    elif family == "jsonl_gz":
        path = tmp / "rows.jsonl.gz"
        with gzip.open(path, "wb") as handle:
            handle.write(b"".join(json.dumps(row).encode() + b"\n" for row in ROWS))
    elif family == "jsonl_zst":
        import zstandard

        path = tmp / "rows.jsonl.zst"
        payload = b"".join(json.dumps(row).encode() + b"\n" for row in ROWS)
        path.write_bytes(zstandard.ZstdCompressor().compress(payload))
    elif family == "json_gz":
        path = tmp / "rows.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            json.dump(ROWS, handle)
    elif family == "json_bz2":
        path = tmp / "rows.json.bz2"
        with bz2.open(path, "wt", encoding="utf-8") as handle:
            json.dump(ROWS, handle)
    elif family == "csv_gz":
        path = tmp / "rows.csv.gz"
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(ROWS[0]))
        writer.writeheader()
        writer.writerows(ROWS)
        with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
            handle.write(buffer.getvalue())
    elif family == "gz_text":
        path = tmp / "rows.txt.gz"
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write("\n".join(row["text"] for row in ROWS))
    elif family == "zst_text":
        import zstandard

        path = tmp / "rows.txt.zst"
        payload = "\n".join(row["text"] for row in ROWS).encode()
        path.write_bytes(zstandard.ZstdCompressor().compress(payload))
    elif family == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        path = tmp / "rows.parquet"
        pq.write_table(pa.Table.from_pylist(ROWS), str(path))
    elif family == "tar_gz":
        path = tmp / "rows.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for index, row in enumerate(ROWS):
                payload = row["text"].encode()
                info = tarfile.TarInfo(f"member-{index}.txt")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
    elif family in ("git_tree", "generated"):
        if family == "generated":
            path = tmp / "generated.jsonl"
            path.write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in ROWS))
        else:
            path = tmp / "checkout"
            path.mkdir()
            for index, row in enumerate(ROWS):
                (path / f"file-{index}.txt").write_text(row["text"], encoding="utf-8")
    else:  # pragma: no cover - a new family must be added to this fixture
        raise AssertionError(f"no fixture for family {family}")
    return path


@pytest.mark.parametrize("family", sorted(IMPLEMENTED_FAMILIES))
def test_every_reader_family_yields_three_rows_with_stable_origins(family: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(Path(tmp), family)
        first = list(iter_rows(family, path))
        second = list(iter_rows(family, path))
    assert len(first) == 3, family
    assert [origin.row_index for origin, _row in first] == [0, 1, 2]
    assert [o.to_dict() for o, _ in first] == [o.to_dict() for o, _ in second]


@pytest.mark.parametrize("family", ["jsonl", "jsonl_gz", "jsonl_zst", "json_gz", "json_bz2", "parquet"])
def test_structured_readers_do_not_rename_or_drop_fields(family: str) -> None:
    """A reader that reshaped rows could silently change corpus semantics."""

    with tempfile.TemporaryDirectory() as tmp:
        rows = [row for _origin, row in iter_rows(family, _write(Path(tmp), family))]
    assert [dict(row) for row in rows] == ROWS


def test_streaming_readers_can_stop_early_without_reading_the_rest() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(Path(tmp), "jsonl")
        iterator = iter_rows("jsonl", path)
        first = next(iterator)
        iterator.close()
    assert first[1]["text"] == "first document"
    assert reader_capabilities("jsonl").early_stop_safe


def test_capabilities_match_what_the_format_can_do() -> None:
    """Columnar and whole-document formats must not claim early-stop safety."""

    for family in ("jsonl", "jsonl_gz", "jsonl_zst", "csv_gz", "gz_text", "zst_text",
                   "tar_gz", "git_tree", "generated"):
        capabilities = reader_capabilities(family)
        assert capabilities.streaming_ingest and capabilities.early_stop_safe, family
        assert not capabilities.container_download_required, family
    for family in ("parquet", "json_gz", "json_bz2"):
        capabilities = reader_capabilities(family)
        assert not capabilities.early_stop_safe, family
        assert capabilities.container_download_required, family


def test_unimplemented_families_are_named_rather_than_missing() -> None:
    assert not (IMPLEMENTED_FAMILIES & UNIMPLEMENTED_FAMILIES)
    for family in sorted(UNIMPLEMENTED_FAMILIES):
        with pytest.raises(ValueError, match="no payload reader implemented"):
            resolve_reader(family)


def test_reader_registry_covers_every_family_it_claims() -> None:
    from data_pipeline.m17_read_contract import READER_FAMILIES

    assert IMPLEMENTED_FAMILIES | UNIMPLEMENTED_FAMILIES == READER_FAMILIES
    assert set(READERS) == IMPLEMENTED_FAMILIES
