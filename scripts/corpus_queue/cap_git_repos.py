#!/usr/bin/env python3
r"""Per-repo cap for the git-history anneal sets (J48/git, J53/git) through the ``.q8`` tier sidecar.

J48 git is ~77% sqlite+curl+django and J53 git is 54% golang-go. The builder has no per-repo cap, but it takes
tier 5 before tier 4 and the 2B anneal profile keeps these components at ``min_quality 5``. So: per repo, the
newest commits stay tier 5 until the repo holds CAP_SHARE of the component's chars; the rest become tier 4
(excluded at min_quality 5, still on disk). The original sidecar is kept once as ``<name>.q8.orig``.

    python scripts/corpus_queue/cap_git_repos.py [--cap-share 0.12]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import zstandard as zstd

EXTRACTED = Path("D:/PQode/M2Data/extracted")
SETS = (EXTRACTED / "J48/git/anneal_code_git", EXTRACTED / "J53/git/anneal_code_git")
HEAD = re.compile(r"# (\S+) commit \S+ \((\d{4}-\d\d-\d\d)\)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-share", type=float, default=0.12)
    args = ap.parse_args()
    for base in SETS:
        q8 = base.with_suffix(".q8")
        orig = base.with_suffix(".q8.orig")
        if not orig.exists():
            shutil.copy2(q8, orig)
        tiers = bytearray(orig.read_bytes())
        rows = []  # (repo, date, chars, index)
        with base.with_suffix(".jsonl.zst").open("rb") as fh:
            reader = zstd.ZstdDecompressor().stream_reader(fh)
            buf = b""
            i = 0
            while chunk := reader.read(1 << 24):
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for line in lines:
                    text = json.loads(line)["text"]
                    m = HEAD.match(text)
                    assert m, text[:80]
                    rows.append((m.group(1), m.group(2), len(text), i))
                    i += 1
            assert not buf.strip()
        assert len(rows) == len(tiers), (len(rows), len(tiers))
        total = sum(r[2] for r in rows)
        cap = args.cap_share * total
        by_repo = defaultdict(list)
        for r in rows:
            by_repo[r[0]].append(r)
        kept, before = Counter(), Counter()
        for repo, rs in by_repo.items():
            used = 0
            for _, _, n, idx in sorted(rs, key=lambda r: r[1], reverse=True):  # newest first
                before[repo] += n
                if tiers[idx] >= 5 and used + n <= cap:
                    used += n
                    kept[repo] += n
                else:
                    tiers[idx] = min(tiers[idx], 4)
        q8.write_bytes(bytes(tiers))
        kept_total = sum(kept.values())
        print(f"{base.parent.parent.name}/git: {total / 1e6:.0f}M chars -> tier-5 {kept_total / 1e6:.0f}M "
              f"(cap {cap / 1e6:.0f}M per repo)")
        for repo, n in before.most_common():
            print(f"  {repo:<22} {n / 1e6:7.1f}M -> {kept[repo] / 1e6:6.1f}M ({100 * kept[repo] / kept_total:4.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
