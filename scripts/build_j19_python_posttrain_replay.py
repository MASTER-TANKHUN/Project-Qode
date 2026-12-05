"""J19 Python post-train replay builder: recovered helpers only.

The full builder was lost in the 2026-10-04 git reset and no copy was found.
Its protected-eval and dedupe checks now live in scripts/corpus_queue/gate_j19.py
for all 13 languages. Only the helpers pinned by
tests/test_j19_python_posttrain_replay.py are restored here.
"""

from __future__ import annotations

import hashlib
import heapq
import re

# J19 rows start with a "# owner/repo/path" line followed by a blank line.
_PATH_HEADER = re.compile(r"\A# [^\s/]+(?:/[^\s/]+)+[ \t]*\n(?:[ \t]*\n)?")


def payload_without_path_header(text: str) -> str:
    """The file body that protected-eval hashing must see, without the path header."""
    return _PATH_HEADER.sub("", text, count=1)


def push_lowest(heap: list[tuple[int, str, dict]], row: dict, capacity: int, seed: int) -> None:
    """Keep the `capacity` rows with the lowest seeded hash of document_id.

    The heap stores negated ranks so heap[0] is the current worst kept row.
    The kept set does not depend on the order rows arrive in.
    """
    doc_id = row["document_id"]
    rank = int.from_bytes(hashlib.sha256(f"{seed}:{doc_id}".encode()).digest()[:8], "big")
    heapq.heappush(heap, (-rank, doc_id, row))
    if len(heap) > capacity:
        heapq.heappop(heap)
