#!/usr/bin/env python3
r"""Register small hand-made document sets as extracted jobs the corpus builder can read.

  J30  Linewise course documents      work/LINEWISE_V1/pretrain_docs.jsonl          (tier 5)
  J31  Own sites recovered from J14   work/OWN_SITES_RECOVERED_V1/docs.jsonl        (tier 5)

Each becomes ``extracted/<job>/<name>.jsonl.zst`` + ``.h64`` + ``.q8`` sidecars, the layout
``build_corpus_v2_shards.py`` expects. Destined for the anneal profile.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.corpus_queue.extract_to_jsonl import OUT, RECEIPTS, hash64, normalize, now_utc  # noqa: E402

SETS = {
    "J30": ("linewise", Path(r"D:\PQode\M2Data\work\LINEWISE_V1\pretrain_docs.jsonl"), "code"),
    "J31": ("own_sites_recovered", Path(r"D:\PQode\M2Data\work\OWN_SITES_RECOVERED_V1\docs.jsonl"), "code"),
    "J38": ("about_pqode", Path(r"D:\PQode\M2Data\raw\about_pqode_v1\about_pqode_v1.jsonl"), "about"),
}


def main() -> int:
    for job, (name, src, domain) in SETS.items():
        out = OUT / job
        out.mkdir(parents=True, exist_ok=True)
        base = out / name
        hashes, tiers, n, nbytes = bytearray(), bytearray(), 0, 0
        with (base.with_suffix(".jsonl.zst")).open("wb") as fh, zstd.ZstdCompressor(level=6).stream_writer(fh) as w:
            for line in src.open(encoding="utf-8"):
                rec = json.loads(line)
                text = normalize(rec["text"])
                row = {"text": text, "src": job, "domain": domain, "lang": rec.get("lang", "th"), "q": 5,
                       "kind": rec.get("kind")}
                w.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                hashes += hash64(text).to_bytes(8, "big")
                tiers.append(5)
                n += 1
                nbytes += len(text.encode("utf-8"))
        base.with_suffix(".h64").write_bytes(bytes(hashes))
        base.with_suffix(".q8").write_bytes(bytes(tiers))
        receipt = {"job": job, "status": "PASS", "source": str(src), "docs_emitted": n, "documents_on_disk": n,
                   "files_on_disk": 1, "text_bytes": nbytes, "quality_tier_histogram": {"5": n},
                   "finished_utc": now_utc()}
        (RECEIPTS / f"{job}.extract.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(job, name, n, "docs", round(nbytes / 1e6, 1), "MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
