"""Canonical data record for the PQode corpus.

Master plan §26.1 specifies the metadata every ingested document must carry.
This module makes that specification executable rather than documentary: the
field list, its types, and its validation live in code, and every stage of the
pipeline reads and writes this one type.

Records are JSONL-compatible. One record per line, UTF-8, no BOM.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Iterator

SCHEMA_VERSION = "1.0.0"

# Values for `source_type`. Kept small on purpose -- the master plan's data
# mixture (§13.1) is expressed in these terms, so the report can compute
# mixture percentages directly from this field.
SOURCE_TYPES = frozenset(
    {
        "code",
        "docs",
        "tests",
        "evolution",  # commits / diffs / issues / PR-style data
        "algorithms",  # algorithm / math / CS explanatory text
        "natural",  # general natural language
        "unknown",
    }
)


@dataclass
class DataRecord:
    """One ingested document.

    Every field required by master plan §26.1 is present. Fields the ingestion
    adapter cannot know are left as None rather than guessed -- the quality
    report distinguishes MEASURED from NOT MEASURED on exactly this basis.
    """

    # --- provenance (§26.1) ------------------------------------------------
    source: str  # adapter name, e.g. "local_dir", "the_stack_v2"
    repository_id: str  # split unit -- see split.py
    file_path: str  # path within the repository
    content: str

    commit_or_time: str | None = None
    license: str | None = None
    language: str | None = None
    source_type: str = "unknown"

    # --- derived (filled by pipeline stages) -------------------------------
    content_hash: str | None = None
    near_dup_cluster: str | None = None
    quality_score: float | None = None
    execution_available: bool | None = None

    # --- pipeline bookkeeping ----------------------------------------------
    split: str | None = None  # "train" | "validation" | None
    rejected: bool = False
    rejection_reason: str | None = None
    schema_version: str = SCHEMA_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    # ----------------------------------------------------------------------

    def __post_init__(self) -> None:
        if self.source_type not in SOURCE_TYPES:
            raise ValueError(
                f"source_type {self.source_type!r} not in {sorted(SOURCE_TYPES)}"
            )

    @property
    def n_bytes(self) -> int:
        return len(self.content.encode("utf-8"))

    @property
    def n_lines(self) -> int:
        return self.content.count("\n") + 1 if self.content else 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, line: str) -> "DataRecord":
        data = json.loads(line)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            # forward-compatible: stash rather than crash, but never silently drop
            extra = data.setdefault("extra", {})
            for key in unknown:
                extra[key] = data.pop(key)
        return cls(**data)


# --------------------------------------------------------------------------
# hashing
# --------------------------------------------------------------------------


_WS_RUN = re.compile(r"[ \t]+")
_BLANK_RUN = re.compile(r"\n{3,}")


def normalize_for_hash(text: str) -> str:
    """Canonical form used for *exact* duplicate detection.

    Two files that differ only in line endings, trailing whitespace, BOM, or
    Unicode normalization form are the same file for corpus purposes. Anything
    beyond that (comments, identifier names, reordering) is the near-duplicate
    stage's job -- keep this conservative so "exact duplicate rate" stays a
    meaningful, defensible number.
    """
    text = text.replace("\ufeff", "")  # BOM, escaped so no codec can mangle it
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = _BLANK_RUN.sub("\n\n", text)
    return text.strip()


def content_hash(text: str, normalized: bool = True) -> str:
    """Deterministic content hash. Stable across runs, platforms, and processes.

    Uses blake2b rather than Python's built-in hash(), which is randomized per
    process by PYTHONHASHSEED and would make the pipeline non-reproducible.
    """
    payload = normalize_for_hash(text) if normalized else text
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def stable_hash(*parts: str) -> int:
    """Deterministic 64-bit integer hash of the given strings.

    Used for seeded split assignment. Same inputs -> same integer, forever.
    """
    h = hashlib.blake2b(digest_size=8)
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return int.from_bytes(h.digest(), "big")


# --------------------------------------------------------------------------
# JSONL i/o  (UTF-8 explicit everywhere -- this project runs on a CP874 host)
# --------------------------------------------------------------------------


def write_jsonl(records: Iterable[DataRecord], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(record.to_json())
            fh.write("\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> Iterator[DataRecord]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield DataRecord.from_json(line)
