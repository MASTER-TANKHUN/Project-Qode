"""The staged acquisition path for HF-hosted allocations, bounded by class.

One entrypoint covers both bounded classes, because from the stage's point of
view they differ only in how the bytes are located:

    B1  fetch a byte prefix of the selected unit, decode the complete records
    B2  read the footer, address the selected row group, decode its rows

What both then do is the same, and it matters that it is the same: the records
are written into a local container **in the family the frozen contract reads**,
and the stage runner opens that container with the production reader under the
production contract.  Re-encoding is deliberate.  Handing the runner a list of
decoded dictionaries would mean the real stage never exercised the reader the
contract names, and the one thing this run exists to prove is that the
production path works end to end.

Nothing here consults the corpus budget.  How many records a bounded fetch
happens to yield is the runner's problem; sizing the ceiling from the corpus
target is the coupling the envelope model exists to prevent.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .m17_bounded_read import decode_prefix
from .m17_evidence_fetch import NetworkBudget
from .m17_hf_range import hf_range_get, resolve_url
from .m17_rowgroup import (
    decode_row_group, fetch_row_group, parquet_footer, row_groups, select_row_groups,
)

ADAPTER_NAME = "hf_range_snapshot"


def materialize(family: str, rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Write decoded records as a container of ``family``.

    The container is rebuilt rather than the fetched bytes being saved verbatim,
    because a truncated compressed frame or a partial row group is not something
    any reader should be asked to open. What is written is whole records only.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    if family == "parquet":
        import pyarrow
        import pyarrow.parquet as pq

        pq.write_table(pyarrow.Table.from_pylist([dict(row) for row in rows]), path)
        return path

    lines = b"".join(json.dumps(dict(row), ensure_ascii=False).encode("utf-8") + b"\n"
                     for row in rows)
    if family in ("jsonl_zst", "zst_text"):
        import zstandard

        path.write_bytes(zstandard.ZstdCompressor().compress(lines))
    elif family in ("jsonl_gz", "json_gz", "gz_text"):
        with gzip.open(path, "wb") as handle:
            handle.write(lines)
    elif family == "jsonl":
        path.write_bytes(lines)
    else:
        raise ValueError(f"no bounded materializer for reader family {family!r}")
    return path


def container_name(family: str, unit: str) -> str:
    stem = unit.replace("/", "__")
    if family == "parquet" and stem.endswith(".parquet"):
        return stem
    return stem


def acquire_hf_bounded(
    source: Mapping[str, Any], *, manifest: Mapping[str, Any], output_dir: str | Path,
    reader_family: str, selected_units: Sequence[str],
    allocation_network_ceiling_bytes: int | None = None, allow_download: bool = False,
    session: Any = None, **_: Any,
) -> dict[str, Any]:
    """Acquire the selected units of one allocation, bounded by its own ceiling."""

    if not allow_download:
        raise PermissionError(
            "bounded HF acquisition requires explicit allow_download=True")
    if not allocation_network_ceiling_bytes:
        raise PermissionError(
            "bounded HF acquisition requires a declared allocation network ceiling; this "
            "adapter has no default, because a default would be a number nobody measured")

    repo = str(manifest["repo_id"])
    revision = str(manifest["revision"])
    pinned = {str(row["path"]): row.get("size") for row in manifest.get("files", [])}
    budget = NetworkBudget(ceiling_bytes=int(allocation_network_ceiling_bytes))
    root = Path(output_dir) / str(source["id"])
    containers: list[dict[str, Any]] = []
    identities: list[dict[str, Any]] = []
    stop_reason = "selection complete"

    for unit in selected_units:
        if budget.remaining() <= 0:
            stop_reason = f"allocation network ceiling spent before {unit}"
            break
        url = resolve_url(repo, revision, unit)
        total = pinned.get(unit)

        if reader_family == "parquet":
            footer = parquet_footer(url, cap_bytes=budget.remaining(), budget=budget)
            groups = select_row_groups(row_groups(footer), allocation_id=str(source["id"]),
                                       source_revision=revision, budget_bytes=1)
            rows: list[Mapping[str, Any]] = []
            for group in groups:
                if group.length > budget.remaining():
                    stop_reason = (f"row group {group.index} of {unit} needs {group.length:,} "
                                   f"bytes and {budget.remaining():,} remain")
                    break
                acquisition = fetch_row_group(url, footer=footer, group=group, budget=budget,
                                              session=session)
                identities.append(acquisition.to_dict())
                rows.extend(decode_row_group(footer, acquisition))
        else:
            want = min(budget.remaining(), int(total or budget.remaining()))
            evidence = hf_range_get(url, spec=f"0-{want - 1}", cap_bytes=want, budget=budget,
                                    expect_total=total, expect_revision=revision, retain=True,
                                    session=session)
            identities.append(evidence.to_dict())
            decoded, _stats = decode_prefix(reader_family, evidence.body or b"", container=unit)
            rows = [row for _origin, row in decoded]

        if not rows:
            continue
        path = materialize(reader_family, rows, root / container_name(reader_family, unit))
        containers.append({"path": str(path), "unit": unit, "records": len(rows),
                           "bytes": path.stat().st_size})

    return {
        "adapter": ADAPTER_NAME, "source": str(source["id"]),
        "downloaded": containers, "container_units": [row["unit"] for row in containers],
        "identities": identities, "network_bytes": budget.spent_bytes,
        "requests": budget.requests_made, "stop_reason": stop_reason,
        "cold_cache_transfer_bytes": budget.spent_bytes,
        "payload_materialized": bool(containers),
    }


__all__ = ["ADAPTER_NAME", "acquire_hf_bounded", "container_name", "materialize"]
