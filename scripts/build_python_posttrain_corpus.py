"""Python post-train corpus builder: recovered helpers only.

The full builder was lost in the 2026-10-04 git reset and no copy was found.
Only the helper pinned by tests/test_python_posttrain_corpus.py is restored here,
so a future rebuild uses the same validation split rule.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable


def _rank(seed: int, key: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big")


def deterministic_validation_ids(problem_ids: Iterable[str], fraction: float, seed: int) -> set[str]:
    """Pick round(fraction * groups) problem ids by seeded hash rank.

    Grouping by problem id keeps every row of one problem on the same side of the
    split. The result does not depend on input order.
    """
    groups = sorted(set(problem_ids))
    count = round(len(groups) * fraction)
    return set(sorted(groups, key=lambda pid: (_rank(seed, pid), pid))[:count])
