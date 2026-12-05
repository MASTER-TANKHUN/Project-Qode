#!/usr/bin/env python3
r"""SWE-smith-style bug tasks, step 1: download the source of ~43 small Python repos (user GO 2026-10-04).

    python scripts/corpus_queue/smith_v1_fetch.py

Repos come from the SWE-rebench `filtered` table (raw/swe_v1/SWE-rebench). Filter used to pick them:
python 3.9-3.12, plain `pip install`, no conda env file, <= 20 pinned requirements, >= 80 PASS_TO_PASS
tests, licence not GPL/ND, repo not in SWE-bench Verified; the newest instance per repo gives the
commit. Dropped by hand: ZeroTwentyFifty/pact_methodology (404), roboflow/supervision (4.5 GB),
dask/distributed, tox-dev/tox, pre-commit/pre-commit, yt-dlp/yt-dlp (network/git heavy tests),
Textualize/textual (huge).

Each repo is fetched as one GitHub tarball at that commit (codeload.github.com, no git history) to
D:/PQode/M2Data/raw/swe_smith_v1/tarballs/<owner>__<name>@<sha12>.tar.gz; manifest.json records repo,
commit, licence, install command, the instance's tests, url, bytes and sha256. Resumable; logs with
timestamps. Nothing is executed here.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path("D:/PQode/M2Data/raw")
TABLE = RAW / "swe_v1/SWE-rebench/data/filtered-00000-of-00001.parquet"
OUT = RAW / "swe_smith_v1"
REPOS = [
    "richardkiss/pycoin", "dgasmith/opt_einsum", "kellyjonbrazil/jc", "scrapinghub/price-parser",
    "facelessuser/wcmatch", "stfc/fparser", "hhatto/autopep8", "scieloorg/xylose", "pavdmyt/yaspin",
    "executablebooks/mdit-py-plugins", "beetbox/mediafile", "disconnect3d/cint",
    "UC-Davis-molecular-computing/scadnano-python-package", "spdx/tools-python", "todofixthis/filters",
    "hgrecco/pint", "jmoiron/humanize", "LordGolias/sqf", "manmartgarc/stochatreat",
    "astanin/python-tabulate", "model-bakers/model_bakery", "pydicom/pydicom", "pika/pika",
    "David-Wobrock/sqlvalidator", "agronholm/anyio", "construct/construct",
    "executablebooks/markdown-it-py", "PyCQA/pyflakes", "google/yapf", "joke2k/faker", "mahmoud/boltons",
    "daviddrysdale/python-phonenumbers", "networkx/networkx", "googlefonts/picosvg", "Infinidat/munch",
    "litl/backoff", "adamchainz/apig-wsgi", "devsnd/tinytag", "numpy/numpy-financial", "aio-libs/aiosmtpd",
    "adamchainz/ec2-metadata", "python/cherry-picker", "Bachmann1234/diff_cover",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def plain(v):
    """parquet hands back numpy arrays; make them JSON lists."""
    return v.tolist() if hasattr(v, "tolist") else v


def main() -> int:
    d = pd.read_parquet(TABLE)
    d = d[d.repo.isin(REPOS)].sort_values("created_at").groupby("repo").tail(1).set_index("repo")
    missing = set(REPOS) - set(d.index)
    if missing:
        log(f"not in table: {sorted(missing)}")
        return 1
    (OUT / "tarballs").mkdir(parents=True, exist_ok=True)
    man_path = OUT / "manifest.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    total = 0
    for i, repo in enumerate(REPOS, 1):
        r = d.loc[repo]
        sha = r.base_commit
        name = f"{repo.replace('/', '__')}@{sha[:12]}.tar.gz"
        dest = OUT / "tarballs" / name
        url = f"https://codeload.github.com/{repo}/tar.gz/{sha}"
        if repo in manifest and dest.exists() and dest.stat().st_size == manifest[repo]["bytes"]:
            total += manifest[repo]["bytes"]
            continue
        for attempt in range(3):
            try:
                data = urllib.request.urlopen(url, timeout=120).read()
                break
            except Exception as e:      # noqa: BLE001 - network: retry then give up on this repo
                log(f"{repo}: attempt {attempt + 1} failed: {e}")
                time.sleep(5)
        else:
            continue
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
        ic = r.install_config or {}
        manifest[repo] = {
            "repo": repo, "commit": sha, "instance_id": r.instance_id, "created_at": str(r.created_at),
            "licence": r.license_name, "python": ic.get("python"), "install": ic.get("install"),
            "test_cmd": plain(ic.get("test_cmd")), "pip_packages": plain(ic.get("pip_packages")),
            "requirements": r.requirements, "FAIL_TO_PASS": list(r.FAIL_TO_PASS),
            "PASS_TO_PASS": list(r.PASS_TO_PASS), "url": url, "file": name, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        man_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        total += len(data)
        log(f"{i}/{len(REPOS)} {repo} {len(data) / 1e6:.1f} MB (total {total / 1e6:.0f} MB)")
    log(f"have {len(manifest)}/{len(REPOS)} repos, {total / 1e6:.0f} MB")
    log("FETCH_DONE")
    return 0 if len(manifest) == len(REPOS) else 1


if __name__ == "__main__":
    sys.exit(main())
