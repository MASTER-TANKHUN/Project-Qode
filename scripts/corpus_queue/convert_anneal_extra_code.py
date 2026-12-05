#!/usr/bin/env python3
r"""J48 ``anneal_code_snap`` / ``anneal_code_git``: 70 hand-picked permissive repos for the ~2B anneal (user, 2026-10-28).

Input: ``D:/PQode/M2Data/raw/anneal_extra_v1/repos/<name>`` (fetched by ``fetch.sh`` from ``repos.tsv``; repo
licences checked 2026-10-29: all permissive; zstd is BSD/GPLv2 dual, used as BSD; redis pinned to tag 7.2.4,
the last BSD release, and its history is rendered only up to that tag).

Two outputs, so the builder can weight them apart:
  * ``anneal_code_snap``: one document per file of the working tree, ``# <repo>/<path>`` + text. File screens are
    the J46 ones (``convert_own_projects.prepare``: text only, <= 1 MB, no minified, no secrets, no generated,
    csv/json skipped here), except the licence rule: these files are third-party by construction, so a file is
    dropped only when its header names a copyleft licence and no permissive one (zstd's dual header stays).
  * ``anneal_code_git``: one document per non-merge commit of the ``history`` repos, message + diff
    (``render_commit``), streamed from ``git log`` (django / curl / sqlite are 30k+ commits).
Exact duplicates (whitespace-normalised) are dropped across both. Run ``decontam_anneal.py`` on J48 afterwards.

    python scripts/corpus_queue/convert_anneal_extra_code.py                  # repos.tsv  -> J48
    python scripts/corpus_queue/convert_anneal_extra_code.py repos2.tsv J53   # 2026-10-29 elite extras -> J53
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.corpus_queue.convert_own_projects import (  # noqa: E402
    CODE_EXT, COPYLEFT, PERMISSIVE, SKIP_DIRS, ext_of, prepare, render_commit, walk_dir)
from scripts.corpus_queue.extract_to_jsonl import OUT, hash64  # noqa: E402
import scripts.corpus_queue.convert_own_projects as own  # noqa: E402

# prepare() would skip every file whose header has a copyright line but no permissive keyword ("unknown"), e.g. all
# of PostgreSQL; here the repo licence is already checked and copyleft headers are screened in main().
own.licence_verdict = lambda text: None

LIST, JOB = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("repos.tsv", "J48")
TIER = 5
RAW = Path("D:/PQode/M2Data/raw/anneal_extra_v1")
#: only these subtrees are taken (the rest is tests/benchmarks/book text)
ONLY = {"typescript": ("src/",), "zig": ("lib/std/",), "craftinginterpreters": ("c/", "java/", "tool/"),
        # repos2.tsv; lz4 programs/ is GPLv2, so lz4 (history too) is lib/ only
        "lz4": ("lib/",), "duckdb": ("src/",), "rust-analyzer": ("crates/",), "polars": ("crates/",),
        "bevy": ("crates/",), "threejs": ("src/",), "scikit-learn": ("sklearn/",), "pandas": ("pandas/",),
        "mypy": ("mypy/", "mypyc/"), "libsodium": ("src/",), "brotli": ("c/",), "protobuf": ("src/",),
        "bitcoin": ("src/",), "godot": ("core/",)}
SNAP_SKIP = {"golang-go"}  # its working tree is already in sss_code (J43); history only
EXTRA_SKIP = {"third_party", "thirdparty", "3rdparty", "deps", "external", "extern", "node_modules", "fixtures",
              "__snapshots__", "testdata", "vendored", "3rd-party", "vendored-meson", "bundled"}  # taskflow/3rd-party = Eigen (MPL)
MAX_COMMIT_CHARS = 200_000  # a mass rename/reformat commit is noise, not a lesson


def log(msg: str) -> None:
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def git_commits(repo: Path, paths: tuple[str, ...] = ()):
    """Stream (sha, date, message, diff) per non-merge commit, oldest first, up to HEAD (redis: detached at 7.2.4)."""
    sep = "\x1e"
    proc = subprocess.Popen(["git", "-c", f"safe.directory={repo.as_posix()}", "-C", str(repo), "log", "--no-merges",
                             "--reverse", "-p", "--no-color", "--no-ext-diff", f"--format={sep}%H%n%ad%n%B%n{sep}DIFF",
                             "--date=short", "HEAD", "--", *paths], stdout=subprocess.PIPE)
    buf, parts = "", []
    for raw in proc.stdout:
        line = raw.decode("utf-8", "replace")
        if line.startswith(sep):
            parts.append(buf)
            buf = line[1:]
            # parts: [..., head, "DIFF..."] -> a full commit is ready when a new head starts after a diff
            if len(parts) >= 2 and parts[-1].startswith("DIFF"):
                head, patch = parts[-2], parts[-1]
                sha, date, message = (head.split("\n", 2) + ["", ""])[:3]
                yield sha.strip(), date.strip(), message, patch[4:]
                parts = []
        else:
            buf += line
    parts.append(buf)
    if len(parts) >= 2 and parts[-1].startswith("DIFF"):
        sha, date, message = (parts[-2].split("\n", 2) + ["", ""])[:3]
        yield sha.strip(), date.strip(), message, parts[-1][4:]
    if proc.wait() != 0:
        raise RuntimeError(f"git log failed in {repo}")


def main() -> int:
    rows = [l.split("\t") for l in (RAW / LIST).read_text("utf-8").splitlines() if l.strip() and not l.startswith("#")]
    SKIP_DIRS.update(EXTRA_SKIP)  # walk_dir reads the shared set
    SKIP_DIRS.discard("packages")  # react / vue-core / vite / svelte keep their code under packages/
    out_dir = OUT / JOB
    out_dir.mkdir(parents=True, exist_ok=True)
    seen, stats, skipped = set(), Counter(), []
    per = {"anneal_code_snap": Counter(), "anneal_code_git": Counter()}  # repo -> chars
    sub = {name: out_dir / name.rsplit("_", 1)[1] for name in per}  # J48/snap, J48/git: one builder source each
    for d in sub.values():
        d.mkdir(exist_ok=True)
    files = {name: (sub[name] / f"{name}.jsonl.zst").open("wb") for name in per}
    writers = {name: zstd.ZstdCompressor(level=6).stream_writer(fh) for name, fh in files.items()}
    hashes = {name: bytearray() for name in per}

    def emit(name: str, repo: str, rid: str, text: str, kind: str, pl: str, body: str) -> None:
        key = hashlib.sha1(re.sub(r"\s+", " ", body).strip().encode("utf-8")).digest()
        if key in seen:
            stats["skip:duplicate"] += 1
            return
        seen.add(key)
        lang = "code" if pl in CODE_EXT or kind == "git_commit" else "en"
        row = {"text": text, "src": JOB, "domain": "code" if lang == "code" else "text", "lang": lang, "q": TIER,
               "id": rid, "project": repo, "kind": kind, "pl": pl}
        writers[name].write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        hashes[name] += hash64(text).to_bytes(8, "big")
        per[name][repo] += len(text)

    log(f"START {len(rows)} repos")
    for i, (repo, _url, mode, *_rest) in enumerate(rows, 1):
        root = RAW / "repos" / repo
        only = ONLY.get(repo)
        n0 = sum(per["anneal_code_snap"].values())
        for rel, fn, raw in ([] if repo in SNAP_SKIP else walk_dir(root, set())):
            if only and not rel.startswith(only):
                continue
            if ext_of(fn) in ("csv", "json"):
                continue
            # third-party by construction: J46's "unknown licence" skip would drop every file with a copyright line
            head = raw[:3000].decode("utf-8", "replace")
            if COPYLEFT.search(head) and not PERMISSIVE.search(head):
                stats["skip:licence_copyleft"] += 1
                skipped.append(f"copyleft {repo}/{rel}")
                continue
            got = prepare(fn, raw, stats, skipped, f"{repo}/{rel}")
            if got:
                text = got[0]
                emit("anneal_code_snap", repo, f"{JOB.lower()}:{repo}/{rel}", f"# {repo}/{rel}\n{text}", "file", ext_of(fn), text)
        msg = f"{i}/{len(rows)} {repo} snap {(sum(per['anneal_code_snap'].values()) - n0) / 1e6:.1f}M chars"
        if mode == "history":
            c = 0
            for sha, date, message, diff in git_commits(root, only or ()):
                text = render_commit(repo, sha, date, message, diff, stats)
                if not text or len(text) > MAX_COMMIT_CHARS or (COPYLEFT.search(text) and not PERMISSIVE.search(text)):
                    stats["git:skip"] += 1
                    continue
                emit("anneal_code_git", repo, f"{JOB.lower()}:{repo}/git/{sha[:12]}", text, "git_commit", "diff", text)
                c += 1
            msg += f" | git {c} commits {per['anneal_code_git'][repo] / 1e6:.1f}M chars"
        log(msg)

    for name in per:
        writers[name].close()
        files[name].close()
        (sub[name] / f"{name}.h64").write_bytes(bytes(hashes[name]))
        (sub[name] / f"{name}.q8").write_bytes(bytes([TIER]) * (len(hashes[name]) // 8))
    report = {"job": JOB, "docs": {n: len(h) // 8 for n, h in hashes.items()},
              "chars": {n: sum(c.values()) for n, c in per.items()},
              "per_repo_chars": {n: dict(c.most_common()) for n, c in per.items()},
              "stats": dict(sorted(stats.items())), "skipped_examples": skipped[:300]}
    (out_dir / "_report_anneal_code.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"docs {report['docs']} chars {report['chars']}")
    log("ANNEAL CODE DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
