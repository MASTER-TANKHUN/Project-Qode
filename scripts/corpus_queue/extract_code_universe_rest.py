#!/usr/bin/env python3
r"""J18: the part of the frozen Gate-D code universe that Selection B did not take.

Gate D sampled 703 MB (65,105 files) out of a 1.17 GB universe to hit its
per-domain quota. The other 43,652 files were never assigned a role -- they are
not ``lm_held``, not ``final_untouched``, not ``builder`` -- so they are ordinary
training material that the quota simply had no room for. At ~140M parameters and
50 tokens/parameter the corpus needs every clean code token it can get: the
Gate-D ``lm_train`` code alone would be repeated ~3x.

What makes this safe to add, checked from the manifests rather than assumed:

* The universe is exact-deduplicated (``KEEP_FIRST_BY_MANIFEST_ORDER``; zero
  repeated ``content_sha256``), so an unselected file cannot be a byte copy of
  a selected one -- including the selected files that became protected roles.
* Gate-D roles are assigned per document, not per repository, so taking other
  files from the same repositories does not leak a held-out repository.
* Only ``LICENSE_EVIDENCE_FOUND`` rows are read. The 2,939 rows marked
  ``LICENSE_FILE_PRESENT_NOT_LEGAL_CLEARANCE`` stay out, as does the copyleft
  partition (``torvalds/linux`` is not in the universe at all).

Output follows ``extract_to_jsonl.py`` exactly (normalized text with a
``# repo/path`` header, ``.h64`` and ``.q8`` sidecars), so the shard builder
reads it like any other extracted source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import (  # noqa: E402
    CODE_MAX_BYTES,
    CODE_MIN_BYTES,
    CODE_SKIP_DIRS,
    MIN_CHARS,
    OUT,
    RECEIPTS,
    hash64,
    looks_generated,
    normalize,
    now_utc,
)

MANIFESTS = Path(r"D:\PQode\M2Data\manifests\GATE_D_CODE_CORPUS_V2")
UNIVERSE = MANIFESTS / "gate_d_code_universe_v1.jsonl"
SELECTED = MANIFESTS / "gate_d_code_selected_b_v1.jsonl"
MATERIALIZED = Path(r"D:\PQode\M2Data\work\EXTRA_CODE_CORPUS_V1\materialized")
JOB = "J18"
TIER = 4                       # same claim as the Gate-D code it was sampled beside
FILES_PER_SHARD = 8_000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    started = time.time()
    selected: set[str] = set()
    with SELECTED.open(encoding="utf-8") as fh:
        for line in fh:
            selected.add(json.loads(line)["content_sha256"])

    rows = []
    skipped = Counter()
    with UNIVERSE.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["content_sha256"] in selected:
                skipped["selected_by_gate_d"] += 1
            elif row.get("license_status") != "LICENSE_EVIDENCE_FOUND":
                skipped["not_legal_clearance"] += 1
            elif row.get("partition") != "permissive_candidate":
                skipped["not_permissive"] += 1
            elif row.get("corpus_origin") != "EXTRACODECORPUS_WAVE_ACQUIRED":
                skipped["other_origin"] += 1
            else:
                rows.append(row)
    # Stable order: repository, then path. Shard boundaries are then a pure
    # function of the manifest, and a re-run writes identical files.
    rows.sort(key=lambda r: (r["repository"], r["path"]))
    print(f"universe rest: {len(rows):,} files to read; skipped {dict(skipped)}", flush=True)

    out_dir = args.out / JOB
    out_dir.mkdir(parents=True, exist_ok=True)
    counters = Counter()
    languages = Counter()
    bytes_out = 0
    cctx = zstd.ZstdCompressor(level=6, threads=-1)

    for shard_index in range(0, len(rows), FILES_PER_SHARD):
        batch = rows[shard_index:shard_index + FILES_PER_SHARD]
        base = out_dir / f"universe_rest_{shard_index // FILES_PER_SHARD:03d}"
        out_jsonl = base.with_suffix(".jsonl.zst")
        tmp = out_jsonl.with_name(out_jsonl.name + ".incomplete")
        hashes = bytearray()
        tiers = bytearray()
        with tmp.open("wb") as fh, cctx.stream_writer(fh) as writer:
            for row in batch:
                repo, rel = row["repository"], row["path"]
                if any(part in CODE_SKIP_DIRS for part in Path(rel).parts):
                    counters["skip_dir"] += 1
                    continue
                path = MATERIALIZED / repo.replace("/", "__") / rel
                try:
                    raw_bytes = path.read_bytes()
                except OSError:
                    counters["missing_file"] += 1
                    continue
                if hashlib.sha256(raw_bytes).hexdigest() != row["content_sha256"]:
                    # The manifest pins content; a working tree that drifted
                    # from it is not the file the licence probe was run on.
                    counters["content_mismatch"] += 1
                    continue
                if not CODE_MIN_BYTES <= len(raw_bytes) <= CODE_MAX_BYTES:
                    counters["size"] += 1
                    continue
                try:
                    raw = raw_bytes.decode("utf-8-sig")
                except UnicodeDecodeError:
                    counters["not_utf8"] += 1
                    continue
                if looks_generated(raw, rel):
                    counters["generated"] += 1
                    continue
                text = normalize(f"# {repo}/{rel}\n\n{raw}")
                if len(text) < MIN_CHARS:
                    counters["short"] += 1
                    continue
                language = row.get("language_primary") or "unknown"
                record = {"text": text, "src": JOB, "domain": "code", "lang": language,
                          "q": TIER, "id": f"{repo}/{rel}", "content_sha256": row["content_sha256"]}
                writer.write((json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                hashes += hash64(text).to_bytes(8, "big")
                tiers.append(TIER)
                counters["emitted"] += 1
                languages[language] += 1
                bytes_out += len(text.encode("utf-8"))
        os.replace(tmp, out_jsonl)
        base.with_suffix(".h64").write_bytes(bytes(hashes))
        base.with_suffix(".q8").write_bytes(bytes(tiers))
        print(f"  {out_jsonl.name}: {counters['emitted']:,} docs so far, {bytes_out/1e6:,.1f} MB", flush=True)

    receipt = {
        "job": JOB,
        "status": "PASS" if counters["emitted"] else "EMPTY",
        "source": "GATE_D_CODE_CORPUS_V2 universe minus Selection B",
        "domain": "code",
        "lang": "code",
        "quality_tier": TIER,
        "docs_emitted": counters["emitted"],
        "documents_on_disk": counters["emitted"],
        "files_on_disk": len(list(out_dir.glob("*.jsonl.zst"))),
        "text_bytes": bytes_out,
        "dropped": {k: v for k, v in counters.items() if k != "emitted"},
        "manifest_skips": dict(skipped),
        "languages": dict(languages.most_common()),
        "quality_tier_histogram": {str(TIER): counters["emitted"]},
        "out_dir": str(out_dir),
        "elapsed_seconds": round(time.time() - started, 1),
        "finished_utc": now_utc(),
    }
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    (RECEIPTS / f"{JOB}.extract.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: receipt[k] for k in ("status", "docs_emitted", "text_bytes", "dropped")}, indent=1))
    return 0 if counters["emitted"] else 2


if __name__ == "__main__":
    sys.exit(main())
