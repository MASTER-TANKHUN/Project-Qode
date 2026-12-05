"""Full Thai Wikipedia extraction into a freezable Gate-D universe manifest.

This is an EXTRACTION, not an estimate.  It materialises canonical text shards
and an explicit per-document manifest, so the Thai domain identity can be frozen
by hash rather than re-derived by rerunning a script.

Read semantics are the frozen `m2_thai_wikibooks_xml_v1` contract
(pqode/configs/m2_thai_wikibooks_contract_v1.json), which Thai Wikipedia may
reuse because it ships the same MediaWiki export schema.  Identity fields
(source_id, snapshot_identity, source_url base) are Wikipedia's, not Wikibooks'.

Two deliberate departures from `corpus/estimate_thwiki_yield.py`, both toward
the contract and away from the estimate:

  1. Real streaming XML parsing (`iterparse`), not regex over a text buffer.
     The contract requires "fail the artifact if XML is not well formed"; a
     regex reader cannot make that determination, and it decodes only a hand
     written entity table.
  2. No blank-line collapsing.  The estimator collapsed 3+ newlines to 2.  That
     rule appears nowhere in the frozen contract, so it is not applied here.

Consequence, stated rather than buried: the 8.232% projection was produced under
slightly different text semantics and is a DIAGNOSTIC.  It is not byte
comparable with this run's output, and this run's measurement supersedes it.

Admission is SIZE_NEUTRAL: no document-length window.  The retired
1,200-40,000 byte window is not applied and not reported.
"""
from __future__ import annotations

import argparse
import bz2
import gzip
import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_pipeline.thai_wikipedia_text_policy import (  # noqa: E402
    policy_identity, to_plain_text)

PARSER_VERSION = "m2_thai_wikibooks_xml_v1"
READER_IMPL = "gate_d_thai_iterparse_v1"
NORMALIZATION_VERSION = "PQ26_CANONICAL_TEXT_V1"
ADMISSION_PROTOCOL = "SIZE_NEUTRAL_V1"
SOURCE_ID = "thai-wikipedia"
SNAPSHOT_IDENTITY = "thwiki-20260801"
SOURCE_URL_BASE = "https://th.wikipedia.org/wiki/"
LICENSE_ID = "CC-BY-SA-4.0"
PAYLOAD_SHA256 = "fdc9c3d18d24ee1a1030c7d087ad2106be352e705d01ceb1d060f687c8ce03f2"
PAYLOAD_SHA1 = "35d4e91a2940ce098e1c3eca8eb97b0a6b00b80c"
PAYLOAD_BYTES = 496804191

MW_NS = "{http://www.mediawiki.org/xml/export-0.11/}"
SHARD_TARGET = 200_000_000  # uncompressed canonical bytes per shard

THAI_LO, THAI_HI = 0x0E00, 0x0E7F
NUL = "\x00"


def has_thai(text: str) -> bool:
    return any(THAI_LO <= ord(ch) <= THAI_HI for ch in text)


def canonical(text: str) -> str:
    """Frozen contract order: newline policy, NFC, whitespace policy."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    text = "\n".join(line.rstrip(" \t") for line in text.split("\n"))
    return text.strip()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_doc_id(record_id: str, raw_sha256: str) -> str:
    parts = (SOURCE_ID, SNAPSHOT_IDENTITY, record_id, raw_sha256)
    return sha256_hex(NUL.join(parts).encode("utf-8"))[:32]


def local(tag: str) -> str:
    return tag[len(MW_NS):] if tag.startswith(MW_NS) else tag


class ShardWriter:
    def __init__(self, outdir: Path):
        self.outdir = outdir
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.index = -1
        self.fh = None
        self.written = 0
        self.shards = []
        self._roll()

    def _roll(self):
        if self.fh is not None:
            self.fh.close()
            self.shards.append(self.path.name)
        self.index += 1
        self.written = 0
        self.path = self.outdir / f"thai_text_v1-{self.index:03d}.jsonl.gz"
        self.fh = gzip.open(self.path, "wt", encoding="utf-8", compresslevel=6)

    def write(self, doc_id: str, text: str, nbytes: int):
        self.fh.write(json.dumps({"id": doc_id, "text": text},
                                 ensure_ascii=False) + "\n")
        self.written += nbytes
        if self.written >= SHARD_TARGET:
            self._roll()

    def close(self):
        self.fh.close()
        self.shards.append(self.path.name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--verify-payload", action="store_true")
    ap.add_argument("--text-policy", default="thai_text_policy_v1",
                    choices=["thai_text_policy_v1", "raw_wikitext"],
                    help="thai_text_policy_v1 applies THAI_WIKIPEDIA_TEXT_"
                         "POLICY_V1; raw_wikitext reproduces the superseded "
                         "2026-08-19 wikitext-preserving extraction")
    args = ap.parse_args()
    strip_markup = args.text_policy == "thai_text_policy_v1"

    dump: Path = args.dump
    if not dump.exists():
        raise SystemExit(f"payload not found: {dump}")
    size = dump.stat().st_size
    if size != PAYLOAD_BYTES:
        raise SystemExit(f"payload size {size} != pinned {PAYLOAD_BYTES}")

    if args.verify_payload:
        h1, h256 = hashlib.sha1(), hashlib.sha256()
        with open(dump, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 22), b""):
                h1.update(blk)
                h256.update(blk)
        if h1.hexdigest() != PAYLOAD_SHA1 or h256.hexdigest() != PAYLOAD_SHA256:
            raise SystemExit("payload hash mismatch -- refusing to extract")
        print("payload hashes VERIFIED from local bytes", flush=True)

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    manifest_path = outdir / "thai_universe_v1.jsonl"
    receipt_path = outdir / "thai_extraction_receipt_v1.json"
    shards = ShardWriter(outdir / "thai_text_v1")

    st = {
        "pages_seen": 0, "ns0_pages": 0, "non_ns0_pages": 0,
        "redirects_excluded": 0, "empty_after_canonicalization": 0,
        "no_thai_script": 0, "admitted_docs": 0,
        "canonical_admitted_bytes": 0, "quarantined": 0,
        "decode_errors": 0, "duplicate_doc_ids": 0,
        "duplicate_record_ids": 0, "missing_revision": 0,
        # content-retention diagnostics
        "documents_before_strip": 0,
        "documents_nonempty_after_strip": 0,
        "documents_empty_after_strip": 0,
        "raw_canonical_bytes": 0,
        "plain_text_canonical_bytes": 0,
        "removed_bytes": 0,
    }
    unknown_tags: dict[str, int] = {}
    seen_doc_ids: set[str] = set()
    seen_record_ids: set[str] = set()
    dup_examples = []

    t0 = time.perf_counter()
    fh_out = manifest_path.open("w", encoding="utf-8", newline="\n")
    stream = bz2.open(dump, "rb")
    try:
        ctx = ET.iterparse(stream, events=("end",))
        for _, elem in ctx:
            if local(elem.tag) != "page":
                continue
            st["pages_seen"] += 1

            ns_el = elem.find(MW_NS + "ns")
            ns = ns_el.text if ns_el is not None else None
            if ns != "0":
                st["non_ns0_pages"] += 1
                elem.clear()
                continue
            st["ns0_pages"] += 1

            if elem.find(MW_NS + "redirect") is not None:
                st["redirects_excluded"] += 1
                elem.clear()
                continue

            title_el = elem.find(MW_NS + "title")
            pid_el = elem.find(MW_NS + "id")
            rev = elem.find(MW_NS + "revision")
            if title_el is None or pid_el is None or rev is None:
                st["quarantined"] += 1
                st["missing_revision"] += 1
                elem.clear()
                continue

            title = title_el.text or ""
            page_id = pid_el.text or ""
            rev_id_el = rev.find(MW_NS + "id")
            ts_el = rev.find(MW_NS + "timestamp")
            text_el = rev.find(MW_NS + "text")
            raw = (text_el.text or "") if text_el is not None else ""

            record_id = f"{page_id}:{title}"
            raw_sha = sha256_hex(raw.encode("utf-8"))
            doc_id = stable_doc_id(record_id, raw_sha)

            if record_id in seen_record_ids:
                st["duplicate_record_ids"] += 1
            seen_record_ids.add(record_id)

            raw_canonical = canonical(raw)
            st["documents_before_strip"] += 1
            st["raw_canonical_bytes"] += len(raw_canonical.encode("utf-8"))
            if strip_markup:
                text, unk = to_plain_text(raw)
                for k, v in unk.items():
                    unknown_tags[k] = unknown_tags.get(k, 0) + v
            else:
                text = raw_canonical
            st["plain_text_canonical_bytes"] += len(text.encode("utf-8"))
            if text:
                st["documents_nonempty_after_strip"] += 1
            else:
                st["documents_empty_after_strip"] += 1

            if not text:
                st["empty_after_canonicalization"] += 1
                state = "EXCLUDED_EMPTY"
                nbytes, csha = 0, ""
            elif not has_thai(text):
                st["no_thai_script"] += 1
                state = "EXCLUDED_NO_THAI_SCRIPT"
                data = text.encode("utf-8")
                nbytes, csha = len(data), sha256_hex(data)
            else:
                data = text.encode("utf-8")
                nbytes, csha = len(data), sha256_hex(data)
                state = "ADMITTED"

            if state == "ADMITTED":
                if doc_id in seen_doc_ids:
                    st["duplicate_doc_ids"] += 1
                    if len(dup_examples) < 10:
                        dup_examples.append(record_id)
                    state = "QUARANTINED_DUPLICATE_DOC_ID"
                    st["quarantined"] += 1
                else:
                    seen_doc_ids.add(doc_id)
                    st["admitted_docs"] += 1
                    st["canonical_admitted_bytes"] += nbytes
                    shards.write(doc_id, text, nbytes)

            fh_out.write(json.dumps({
                "stable_doc_id": doc_id,
                "page_id": page_id,
                "record_id": record_id,
                "title": title,
                "namespace": 0,
                "revision_id": (rev_id_el.text if rev_id_el is not None else ""),
                "timestamp": (ts_el.text if ts_el is not None else ""),
                "source_id": SOURCE_ID,
                "source_revision": SNAPSHOT_IDENTITY,
                "license_id": LICENSE_ID,
                "raw_sha256": raw_sha,
                "canonical_bytes": nbytes,
                "canonical_sha256": csha,
                "admission_state": state,
            }, ensure_ascii=False) + "\n")

            elem.clear()

            if st["pages_seen"] % 100000 == 0:
                print("  %9s pages  %8s admitted  %10.1f MB  %6.0fs"
                      % (format(st["pages_seen"], ","),
                         format(st["admitted_docs"], ","),
                         st["canonical_admitted_bytes"] / 1e6,
                         time.perf_counter() - t0), flush=True)
    except ET.ParseError as exc:
        fh_out.close()
        shards.close()
        raise SystemExit(f"XML NOT WELL FORMED -- artifact failed: {exc}")
    finally:
        stream.close()

    fh_out.close()
    shards.close()

    h = hashlib.sha256()
    with manifest_path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    manifest_sha = h.hexdigest()

    receipt = {
        "artifact": "GATE_D_THAI_UNIVERSE_V1",
        "status": "EXTRACTED",
        "parser_identity": {
            "parser_version": PARSER_VERSION,
            "reader_implementation": READER_IMPL,
            "reader_source_sha256": sha256_hex(Path(__file__).read_bytes()),
            "normalization_version": NORMALIZATION_VERSION,
            "admission_protocol_version": ADMISSION_PROTOCOL,
            "contract": "pqode/configs/m2_thai_wikibooks_contract_v1.json",
            "size_window_applied": None,
            "text_policy": args.text_policy,
            **(policy_identity() if strip_markup else {}),
        },
        "content_retention": {
            "raw_canonical_bytes": st["raw_canonical_bytes"],
            "plain_text_canonical_bytes": st["plain_text_canonical_bytes"],
            "removed_bytes": st["raw_canonical_bytes"] - st["plain_text_canonical_bytes"],
            "removed_fraction": (
                round((st["raw_canonical_bytes"] - st["plain_text_canonical_bytes"])
                      / st["raw_canonical_bytes"], 6)
                if st["raw_canonical_bytes"] else 0.0),
            "documents_before_strip": st["documents_before_strip"],
            "documents_nonempty_after_strip": st["documents_nonempty_after_strip"],
            "documents_empty_after_strip": st["documents_empty_after_strip"],
            "unknown_html_tags_kept": dict(sorted(
                unknown_tags.items(), key=lambda kv: -kv[1])[:50]),
        },
        "payload": {
            "file": dump.name,
            "bytes": PAYLOAD_BYTES,
            "sha1": PAYLOAD_SHA1,
            "sha256": PAYLOAD_SHA256,
            "hash_verified_this_run": bool(args.verify_payload),
        },
        "identity": {
            "source_id": SOURCE_ID,
            "snapshot_identity": SNAPSHOT_IDENTITY,
            "source_url_base": SOURCE_URL_BASE,
            "record_id": "page_id:title",
            "stable_doc_id": "sha256(source_id NUL snapshot NUL record_id NUL raw_sha256)[:32]",
        },
        "summary": st,
        "duplicate_record_id_examples": dup_examples,
        "manifest": {
            "path": manifest_path.name,
            "sha256": manifest_sha,
            "rows": st["ns0_pages"] - st["redirects_excluded"] - st["missing_revision"],
        },
        "text_shards": {"dir": "thai_text_v1", "files": shards.shards},
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    receipt_path.write_text(json.dumps(receipt, indent=1, ensure_ascii=False),
                            encoding="utf-8")

    print("\n" + json.dumps({"summary": st,
                             "manifest_sha256": manifest_sha}, indent=1))
    print("\nTHAI_ADMITTED_CANONICAL_BYTES = %s"
          % format(st["canonical_admitted_bytes"], ","))
    print("target T = 700,000,000 -> %s"
          % ("SUFFICIENT" if st["canonical_admitted_bytes"] >= 700_000_000
             else "SHORT"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
