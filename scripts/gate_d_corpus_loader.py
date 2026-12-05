"""Resolve a frozen Gate-D role manifest to tokenizer Origins.

The role manifests (`gate_d_builder_v1.jsonl` and friends) carry identity, not
text: document id, document sha256, canonical bytes, domain.  That is
deliberate — the partition is an identity artifact and must not embed a second
copy of the corpus.  This module is the join that turns identity back into bytes,
and it verifies every document against its recorded `document_sha256` rather than
trusting the join.

Thai and English text live in gzip JSONL shards written by their extraction and
selection runs.  Code text lives as files in the materialized repository trees,
so code rows are joined through the code selection manifest to get
repository/path, then read and canonicalized by the same rule the corpus build
used.

A hash mismatch is fatal.  Silently training on text that is not the text the
manifest froze would make every downstream number unreproducible while looking
perfectly normal.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import unicodedata
from pathlib import Path

THAI_DIR = Path(r"D:\PQode\M2Data\manifests\GATE_D_THAI_V2\thai_text_v1")
ENGLISH_DIR = Path(r"D:\PQode\M2Data\manifests\GATE_D_ENGLISH_V1\english_text_v1")
CODE_SELECTED = Path(r"D:\PQode\M2Data\manifests\GATE_D_CODE_CORPUS_V2\gate_d_code_selected_b_v1.jsonl")
EXTRA_MATERIALIZED = Path(r"D:\PQode\M2Data\work\EXTRA_CODE_CORPUS_V1\materialized")
EXISTING_MATERIALIZED = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\materialized")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    text = "\n".join(line.rstrip(" \t") for line in text.split("\n"))
    return text.strip()


def load_role(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _shard_lookup(shard_dir: Path, wanted: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for shard in sorted(shard_dir.glob("*.jsonl.gz")):
        with gzip.open(shard, "rt", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec["id"] in wanted:
                    out[rec["id"]] = rec["text"]
        if len(out) == len(wanted):
            break
    return out


def _code_paths(wanted: set[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    with CODE_SELECTED.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["content_sha256"] not in wanted:
                continue
            if r.get("corpus_origin") == "EXTRACODECORPUS_WAVE_ACQUIRED":
                p = EXTRA_MATERIALIZED / r["repository"].replace("/", "__") / r["path"]
            else:
                slug = r.get("repo", r["repository"])
                if slug.endswith(".git"):
                    slug = slug[:-4]
                p = EXISTING_MATERIALIZED / slug / r["path"]
            out[r["content_sha256"]] = p
    return out


def resolve_text(rows: list[dict]) -> dict[str, bytes]:
    """document_id -> canonical UTF-8 bytes, verified against document_sha256."""
    by_domain: dict[str, set[str]] = {"thai": set(), "english": set(), "code": set()}
    for r in rows:
        by_domain[r["domain"]].add(r["document_id"])

    text: dict[str, bytes] = {}
    for domain, shard_dir in (("thai", THAI_DIR), ("english", ENGLISH_DIR)):
        if not by_domain[domain]:
            continue
        found = _shard_lookup(shard_dir, by_domain[domain])
        missing = by_domain[domain] - set(found)
        if missing:
            raise SystemExit(f"{domain}: {len(missing)} documents not found in "
                             f"{shard_dir}; first {sorted(missing)[:3]}")
        for doc_id, t in found.items():
            text[doc_id] = t.encode("utf-8")

    if by_domain["code"]:
        paths = _code_paths(by_domain["code"])
        missing = by_domain["code"] - set(paths)
        if missing:
            raise SystemExit(f"code: {len(missing)} documents unresolved in "
                             f"{CODE_SELECTED.name}")
        for sha, p in paths.items():
            text[sha] = p.read_bytes()

    bad = []
    for r in rows:
        data = text[r["document_id"]]
        if r["domain"] == "code":
            # code identity is the content hash of the file bytes themselves
            ok = sha256_hex(data) == r["document_sha256"]
        else:
            ok = sha256_hex(data) == r["document_sha256"]
        if not ok or len(data) != r["canonical_bytes"]:
            bad.append(r["document_id"])
    if bad:
        raise SystemExit(f"HASH MISMATCH on {len(bad)} documents, refusing to "
                         f"proceed; first {bad[:3]}")
    return text


def to_origins(rows: list[dict], text: dict[str, bytes]):
    """Origins in the manifest's own order, which is deterministic."""
    import sys
    sys.path.insert(0, str(Path(
        r"C:\Users\OS\3D Objects\Project Qode\Tokenizer-Project\CV-BPE-PQ\v2.6")))
    import pq253_construction as q25
    return [q25.Origin(r["domain"], text[r["document_id"]]) for r in rows]
