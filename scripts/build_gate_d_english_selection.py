"""Materialize the English universe and select T = 700,000,000 canonical bytes.

The admitted English ledger (`m2_admitted_data_ledger.jsonl`) is SOURCE-level:
one row, 4,025 documents, 1,482,772,090 usable UTF-8 bytes.  No per-document
manifest exists, so the frozen selection rule in the Gate-D corpus protocol
(§2.2) -- which orders documents by a hash of their own `document_sha256` --
could not be applied to anything.  This script materialises that missing
per-document universe first, then applies the rule.

Read semantics are the frozen `m2-read-contracts-v1` contract for
`knowledge_longform` (dolma_jsonl_gzip; one JSON object per non-empty line with
a non-empty `text` field; raw JSONL line order; record_id = record.id else line
number) under the frozen canonical-document policy (UTF-8 strict, NFC, CRLF/CR
to LF, trailing spaces before LF removed, outer whitespace trimmed).

Selection rule, quoted from protocol §2.2:

    order admitted documents by
    sha256(protocol_version || source_id || snapshot_id || document_sha256)
    and admit whole documents in that order until the English byte target is
    met.  No ordering by title, length, genre or anything visible after the
    fact; no document cut in the middle.

The target is the common domain target T = 700,000,000 canonical admitted
bytes.  Code's realized 700,173,251 B is NOT the target for any other domain.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path

PROTOCOL = "GATE_D_ADMISSION_SIZE_POLICY_V1"
SELECTION_RULE = "DOMAIN_HASH_ORDER_SELECTION_V1"
CONTRACT_VERSION = "m2-read-contracts-v1"
PARSER_VERSION = "m2_materializer_v1"
NORMALIZATION_VERSION = "PQ26_CANONICAL_TEXT_V1"
SOURCE_ID = "knowledge_longform"
SNAPSHOT_ID = "3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7"
RAW_SHA256 = "f7e3716e1e2be607a044920ffec69d1395598cca178d4ccbbd343f206b31effb"
RAW_BYTES = 570083371
LEDGER_DOCS = 4025
LEDGER_BYTES = 1482772090
TARGET = 700_000_000
NUL = "\x00"
SHARD_TARGET = 200_000_000


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    text = "\n".join(line.rstrip(" \t") for line in text.split("\n"))
    return text.strip()


def document_id(record_id: str, raw_sha: str) -> str:
    parts = (SOURCE_ID, SNAPSHOT_ID, record_id, raw_sha)
    return sha256_hex(NUL.join(parts).encode("utf-8"))[:32]


def selection_rank(doc_sha: str) -> str:
    parts = (PROTOCOL, SOURCE_ID, SNAPSHOT_ID, doc_sha)
    return sha256_hex(NUL.join(parts).encode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()

    raw: Path = args.raw
    if raw.stat().st_size != RAW_BYTES:
        raise SystemExit(f"raw size {raw.stat().st_size} != pinned {RAW_BYTES}")
    h = hashlib.sha256()
    with raw.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    if h.hexdigest() != RAW_SHA256:
        raise SystemExit("raw sha256 mismatch -- refusing to build")
    print("raw payload sha256 VERIFIED from local bytes", flush=True)

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    universe_path = outdir / "english_universe_v1.jsonl"
    selected_path = outdir / "english_selected_v1.jsonl"
    receipt_path = outdir / "english_selection_receipt_v1.json"

    st = {"lines_seen": 0, "empty_lines": 0, "non_object": 0,
          "missing_text": 0, "empty_after_canonicalization": 0,
          "decode_errors": 0, "quarantined": 0, "duplicate_doc_ids": 0,
          "admitted_docs": 0, "canonical_admitted_bytes": 0}
    rows = []
    seen = set()
    texts = {}

    t0 = time.perf_counter()
    with gzip.open(raw, "rt", encoding="utf-8", errors="strict") as fh:
        for lineno, line in enumerate(fh, 1):
            st["lines_seen"] += 1
            if not line.strip():
                st["empty_lines"] += 1
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                st["non_object"] += 1
                st["quarantined"] += 1
                continue
            if not isinstance(rec, dict):
                st["non_object"] += 1
                st["quarantined"] += 1
                continue
            rawtext = rec.get("text")
            if not isinstance(rawtext, str) or not rawtext:
                st["missing_text"] += 1
                continue
            record_id = str(rec.get("id") or lineno)
            raw_sha = sha256_hex(rawtext.encode("utf-8"))
            text = canonical(rawtext)
            if not text:
                st["empty_after_canonicalization"] += 1
                continue
            data = text.encode("utf-8")
            doc_id = document_id(record_id, raw_sha)
            if doc_id in seen:
                st["duplicate_doc_ids"] += 1
                st["quarantined"] += 1
                continue
            seen.add(doc_id)
            meta = rec.get("metadata") or {}
            row = {
                "document_id": doc_id,
                "raw_record_id": record_id,
                "title": (meta.get("title") if isinstance(meta, dict) else "") or "",
                "source_url": (meta.get("url") if isinstance(meta, dict) else "") or "",
                "license": (meta.get("license") if isinstance(meta, dict) else "") or "",
                "language": (meta.get("language") if isinstance(meta, dict) else "") or "",
                "source_id": SOURCE_ID,
                "source_revision": SNAPSHOT_ID,
                "raw_line": lineno,
                "raw_sha256": raw_sha,
                "canonical_bytes": len(data),
                "text_sha256": sha256_hex(data),
                "admission_state": "ADMITTED",
            }
            rows.append(row)
            texts[doc_id] = text
            st["admitted_docs"] += 1
            st["canonical_admitted_bytes"] += len(data)

    with universe_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # --- selection, protocol section 2.2 -------------------------------------
    ranked = sorted(rows, key=lambda r: selection_rank(r["text_sha256"]))
    chosen, realized = [], 0
    for row in ranked:
        chosen.append(row)
        realized += row["canonical_bytes"]
        if realized >= TARGET:
            break

    with selected_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in chosen:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    shard_dir = outdir / "english_text_v1"
    shard_dir.mkdir(exist_ok=True)
    shard_files, idx, written, sfh = [], 0, 0, None
    for row in chosen:
        if sfh is None:
            path = shard_dir / f"english_text_v1-{idx:03d}.jsonl.gz"
            sfh = gzip.open(path, "wt", encoding="utf-8", compresslevel=6)
        sfh.write(json.dumps({"id": row["document_id"],
                              "text": texts[row["document_id"]]},
                             ensure_ascii=False) + "\n")
        written += row["canonical_bytes"]
        if written >= SHARD_TARGET:
            sfh.close()
            shard_files.append(path.name)
            sfh, idx, written = None, idx + 1, 0
    if sfh is not None:
        sfh.close()
        shard_files.append(path.name)

    def digest(p: Path) -> str:
        hh = hashlib.sha256()
        with p.open("rb") as fh:
            for blk in iter(lambda: fh.read(1 << 22), b""):
                hh.update(blk)
        return hh.hexdigest()

    receipt = {
        "artifact": "GATE_D_ENGLISH_SELECTION_V1",
        "status": "SELECTED",
        "identity": {
            "source_id": SOURCE_ID, "source_revision": SNAPSHOT_ID,
            "raw_artifact": raw.name, "raw_bytes": RAW_BYTES,
            "raw_sha256": RAW_SHA256, "raw_sha256_verified_this_run": True,
            "contract_version": CONTRACT_VERSION,
            "parser_version": PARSER_VERSION,
            "normalization_version": NORMALIZATION_VERSION,
            "reader_source_sha256": sha256_hex(Path(__file__).read_bytes()),
        },
        "universe": {
            "path": universe_path.name, "rows": len(rows),
            "canonical_bytes": st["canonical_admitted_bytes"],
            "sha256": digest(universe_path),
        },
        "ledger_crosscheck": {
            "ledger_docs": LEDGER_DOCS, "measured_docs": st["admitted_docs"],
            "docs_match": st["admitted_docs"] == LEDGER_DOCS,
            "ledger_bytes": LEDGER_BYTES,
            "measured_bytes": st["canonical_admitted_bytes"],
            "bytes_match": st["canonical_admitted_bytes"] == LEDGER_BYTES,
            "byte_delta": st["canonical_admitted_bytes"] - LEDGER_BYTES,
        },
        "selection": {
            "rule": SELECTION_RULE,
            "rank": "sha256(protocol_version NUL source_id NUL snapshot_id NUL text_sha256)",
            "protocol_version": PROTOCOL,
            "stop_condition": "first document whose inclusion reaches the target",
            "target_bytes": TARGET,
            "realized_bytes": realized,
            "overshoot_bytes": realized - TARGET,
            "overshoot_pct": round(100.0 * (realized - TARGET) / TARGET, 4),
            "selected_docs": len(chosen),
            "path": selected_path.name,
            "sha256": digest(selected_path),
        },
        "summary": st,
        "text_shards": {"dir": shard_dir.name, "files": shard_files},
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    receipt_path.write_text(json.dumps(receipt, indent=1, ensure_ascii=False),
                            encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in
                      ("universe", "ledger_crosscheck", "selection", "summary")},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
