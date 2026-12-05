#!/usr/bin/env python3
r"""Extracted documents + the frozen Gate-D pack -> deduplicated, mixed, packed token shards.

This is the stage that turns "we downloaded a lot of things" into "we have a
training set", and the three jobs it does are the three that need *global*
knowledge, which is why they are here and not in the extractor:

**1. Exact deduplication across every source.** The ``.h64`` sidecars written by
``extract_to_jsonl.py`` are truncated sha256 of normalized text. Loading them
all is ~8 bytes per document, so a 30M-document corpus costs 240 MB of RAM
instead of the tens of GB the strings would. Precedence follows the corpus
plan's order — an earlier component in ``components:`` keeps the document and
every later component drops it — so a page that exists in both Wikipedia and a
web crawl is admitted once, as encyclopedic text.

**2. Mixture.** ``corpus_mix_v1.yaml`` gives target token shares. Bytes-per-token
differs by a factor of 1.4 between code and Thai, so shares are converted to
byte budgets using a *measured* per-component ratio (sampled here, not assumed),
and a component smaller than its share is repeated up to ``epochs_max`` and then
reported short rather than silently topped up from somewhere else.

**3. Packing.** Documents are framed ``BOS + text + EOS`` and packed to fixed
2048-token rows, identical to the Gate-D build so the two are interchangeable.

**Selection is top tier first, then uniform.** Within a component, documents
are ranked by (quality tier descending, a per-document hash-derived uniform
key) and taken in that order until the component's share is met. The tier that
the budget runs out in is therefore sampled uniformly across the whole source,
not truncated to whichever files happen to come first -- a prefix of Wikipedia
is a prefix of its page ids. A survey pass reads every document's byte length
(decompression only, no JSON parse) so the cut is computed, not guessed.

**Validation is held out by document, before selection.** A hash-chosen
``validation_fraction`` of every component's documents never enters training in
any epoch. Carving validation *rows* from the packed stream, as an earlier
revision did, lets a repeated component put the same document on both sides.

Refusals, all fail-closed:

* ``lm_held`` / ``FINAL_UNTOUCHED`` / ``calibration`` / ``builder`` are refused
  by path. The builder exits; it does not warn and continue.
* validation is carved from the training pool and labelled ``carved_from``,
  never taken from a protected holdout.
* a tokenizer whose artifact hash does not match the frozen manifest aborts the
  build before a single token is written.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml
import zstandard as zstd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from train.shards import write_shard  # noqa: E402
from train.tokenizer_qtok import (  # noqa: E402
    DEFAULT_DIST,
    MODERN_32K_DIST,
    load_modern_32k,
    load_qtok,
)

EXTRACTED = Path(r"D:\PQode\M2Data\extracted")
DENY_DIR = Path(r"D:\PQode\M2Data\manifests\decontam")
GATE_D_PACK = Path(r"D:\PQode\M2Data\work\GATE_D_PACK")
DEFAULT_OUT = Path(r"D:\PQode\M2Data\work\M2_SHARDS_V2_2048")
RECEIPTS = Path(r"D:\PQode\M2Data\manifests\CORPUS_QUEUE_V1")
MIX_PATH = REPO / "configs" / "m2_train" / "corpus_mix_v1.yaml"

FORBIDDEN = ("lm_held", "final_untouched", "calibration", "builder", "eval_reserve", "baseline_models")
SEQ_PER_SHARD = 32_000

#: Article titles of the WikiText-103 validation and test sets. WikiText is cut
#: from Wikipedia, so an English Wikipedia dump contains every held-out article
#: verbatim; training on them makes the WikiText perplexity a memory test.
WIKITEXT_HELDOUT_TITLES = Path(r"D:\PQode\M2Data\work\GIBC_DECONTAM\wikitext103_heldout_titles.json")
DECONTAM_SOURCES = ("J06",)

#: Independent hash streams. The validation draw and the selection order must
#: not be the same numbers, or "held out" would mean "last in line".
VALIDATION_SALT = 0x56414C4944415445    # "VALIDATE"
SELECTION_SALT = 0x53454C4543544F52     # "SELECTOR"
#: Bytes of a jsonl record that are not document text: the key names, src,
#: domain, lang, q and id fields. Only used to turn line length into an
#: estimate; the emitted token counts are exact.
JSONL_OVERHEAD_BYTES = 80
#: Smallest validation slice per component, so a 1% component still gets a
#: measurable held-out loss.
MIN_VALIDATION_TOKENS = 65_536


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:,.1f} {unit}"
        n /= 1024.0
    return f"{n:,.1f} PB"


def guard(path: Path) -> None:
    lowered = str(path).lower()
    for role in FORBIDDEN:
        if role in lowered:
            raise SystemExit(
                f"REFUSED: {path} names the protected role {role!r}. "
                f"Gate D reserves it; the pipeline may read lm_train only."
            )


def hash64(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


# ---------------------------------------------------------------------------
# Component readers
# ---------------------------------------------------------------------------


def component_files(source: str) -> list[Path]:
    if source.startswith("GATE_D:"):
        return []
    directory = EXTRACTED / source
    guard(directory)
    return sorted(directory.glob("*.jsonl.zst"))


def read_component_lines(source: str) -> Iterator[bytes]:
    """One raw jsonl record per document, in the order the .h64 sidecars record.

    Every non-empty line is a document -- the extractor writes exactly one line
    per hash -- so the position here IS the sidecar index. Parsing is left to
    the caller: the emit pass decodes only the documents it selected, and the
    survey pass decodes none.
    """
    dctx = zstd.ZstdDecompressor()
    for path in component_files(source):
        with path.open("rb") as raw, dctx.stream_reader(raw) as stream:
            for line in io.BufferedReader(stream, buffer_size=1 << 20):
                line = line.strip()
                if line:
                    yield line


def parse_text(line: bytes) -> str | None:
    try:
        return json.loads(line)["text"]
    except (json.JSONDecodeError, KeyError, UnicodeDecodeError):
        return None


def read_component_docs(source: str) -> Iterator[str | None]:
    """Document text, index-aligned with the sidecars (None for a bad record).

    An unparseable record still occupies its index. Skipping it, as an earlier
    revision did, shifts every later document against its hash and its tier.
    """
    if source.startswith("GATE_D:"):
        yield from read_gate_d(source.split(":", 1)[1])
        return
    for line in read_component_lines(source):
        yield parse_text(line)


def component_doc_bytes(source: str) -> np.ndarray:
    """Per-document text size in bytes: exact for Gate-D, estimated from the
    record length for extracted jsonl. Decompression only, no JSON parse."""
    if source.startswith("GATE_D:"):
        domain = source.split(":", 1)[1]
        meta = json.loads((GATE_D_PACK / "lm_train.idx.json").read_text(encoding="utf-8"))
        return np.array([e["length"] for e in meta["index"] if e["domain"] == domain], dtype=np.int64)
    sizes = [max(1, len(line) - JSONL_OVERHEAD_BYTES) for line in read_component_lines(source)]
    return np.array(sizes, dtype=np.int64)


def title_key(title: str) -> str:
    """WikiText writes ``M @-@ 82 ( Michigan highway )`` where Wikipedia writes
    ``M-82 (Michigan highway)``. Keeping only case-folded letters and digits
    makes both the same key without re-implementing WikiText's tokenizer."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", title).casefold() if ch.isalnum())


def load_decontam_titles(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {title_key(t) for split in ("validation", "test") for t in data.get(split, [])}


def component_title_hits(source: str, titles: set[str]) -> np.ndarray:
    """Documents whose first line (the article title, for J06) is held out."""
    hits = []
    for line in read_component_lines(source):
        text = parse_text(line) or ""
        hits.append(title_key(text.split("\n", 1)[0]) in titles)
    return np.array(hits, dtype=bool)


def unit_interval(hashes: np.ndarray, salt: int) -> np.ndarray:
    """A deterministic uniform [0, 1) per document; independent per salt.

    splitmix64's finalizer over the content hash, so the same document gets
    the same draw in every build and a different draw for every purpose.
    """
    with np.errstate(over="ignore"):
        z = hashes.astype(np.uint64) ^ np.uint64(salt)
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def priority_order(candidates: np.ndarray, tiers: np.ndarray, draw: np.ndarray) -> np.ndarray:
    """Indices of ``candidates`` ranked top tier first, uniform within a tier."""
    index = np.flatnonzero(candidates)
    return index[np.lexsort((draw[index], -tiers[index].astype(np.int16)))]


def take_prefix(order: np.ndarray, est_tokens: np.ndarray, want: float) -> np.ndarray:
    """The shortest prefix of ``order`` whose estimated tokens reach ``want``."""
    if want <= 0 or order.size == 0:
        return order[:0]
    cumulative = np.cumsum(est_tokens[order])
    stop = int(np.searchsorted(cumulative, want, side="left")) + 1
    return order[:stop]


def read_gate_d(domain: str) -> Iterator[str]:
    idx_path = GATE_D_PACK / "lm_train.idx.json"
    bin_path = GATE_D_PACK / "lm_train.bin"
    guard(idx_path)
    meta = json.loads(idx_path.read_text(encoding="utf-8"))
    entries = [e for e in meta["index"] if e["domain"] == domain]
    with bin_path.open("rb") as fh:
        for entry in entries:
            fh.seek(entry["offset"])
            yield fh.read(entry["length"]).decode("utf-8", errors="replace")


def component_tiers(source: str, uniform: int, from_sidecar: bool, n: int) -> np.ndarray:
    """Per-document quality tier, in the same order as the hashes.

    A uniform tier is not a lesser answer than a sidecar -- for Wikipedia or a
    hand-picked repository, every document really does carry the same claim.
    The sidecar exists only for sources that ship a per-document classifier
    score, and using it is what turns "FineWeb-Edu" into "the score-4+ band of
    FineWeb-Edu", which is a different corpus.
    """
    if not from_sidecar or source.startswith("GATE_D:"):
        return np.full(n, uniform, dtype=np.uint8)
    blobs = []
    for path in component_files(source):
        sidecar = path.with_name(path.name.replace(".jsonl.zst", ".q8"))
        if not sidecar.exists():
            raise SystemExit(
                f"{path} has no .q8 sidecar but its component sets "
                f"quality_from_sidecar: true. Re-run extract_to_jsonl.py for "
                f"this source -- silently falling back to the uniform tier "
                f"would admit the whole low band as if it were the top one."
            )
        blobs.append(np.frombuffer(sidecar.read_bytes(), dtype=np.uint8))
    tiers = np.concatenate(blobs) if blobs else np.zeros(0, np.uint8)
    if tiers.size != n:
        raise SystemExit(f"{source}: {tiers.size} tiers vs {n} hashes; sidecars are out of sync")
    return tiers


def component_hashes(source: str) -> np.ndarray:
    """Load the h64 sidecars, or derive them for the Gate-D roles (141k docs)."""
    if source.startswith("GATE_D:"):
        domain = source.split(":", 1)[1]
        return np.fromiter((hash64(t) for t in read_gate_d(domain)), dtype=np.uint64)
    blobs = []
    for path in component_files(source):
        sidecar = path.with_name(path.name.replace(".jsonl.zst", ".h64"))
        if not sidecar.exists():
            raise SystemExit(f"missing hash sidecar for {path}; re-run extract_to_jsonl.py")
        blobs.append(np.frombuffer(sidecar.read_bytes(), dtype=">u8").astype(np.uint64))
    return np.concatenate(blobs) if blobs else np.zeros(0, dtype=np.uint64)


# ---------------------------------------------------------------------------


def measure_bytes_per_token(tok, source: str, sample_docs: int = 1000) -> float:
    """Measure, do not assume. Code and Thai differ by ~1.4x on this tokenizer."""
    chars = 0
    tokens = 0
    for index, text in enumerate(read_component_docs(source)):
        if index >= sample_docs:
            break
        if not text:
            continue
        piece = text[:20_000]
        chars += len(piece.encode("utf-8"))
        tokens += len(tok.encode(piece))
    return (chars / tokens) if tokens else 3.8


CALIBRATION_DOCS = 6000
CALIBRATION_SALT = 0x43414C4942524154    # "CALIBRAT"


def calibrate_bytes_per_token(tok, source: str, chosen: np.ndarray, doc_bytes: np.ndarray,
                              hashes: np.ndarray) -> float | None:
    """Record-size bytes per real token, on a uniform sample of the chosen documents.

    ``doc_bytes`` for jsonl is the record length, so it counts JSON escapes and
    metadata as text; code (``\\n``, ``\\"``, licence/path fields) inflates the
    most. ``measure_bytes_per_token`` measures clean text on the first 1,000
    records only, so the two disagree and the p676m_4k build came out -9.5% to
    +11.6% per component. Dividing record sizes by real token counts of the same
    documents cancels both errors.
    """
    if chosen.size == 0:
        return None
    rate = min(1.0, CALIBRATION_DOCS / chosen.size)
    sample = chosen[unit_interval(hashes[chosen], CALIBRATION_SALT) < rate]
    if sample.size == 0:
        return None
    mask = np.zeros(doc_bytes.size, dtype=bool)
    mask[sample] = True
    size = tokens = 0
    for batch in iter_selected(source, mask, batch_docs=1024):
        for (i, _), ids in zip(batch, encode_batch(tok, [text for _, text in batch])):
            size += int(doc_bytes[i])
            tokens += len(ids)
    return (size / tokens) if tokens else None


ENCODE_THREADS = max(1, min(12, (os.cpu_count() or 4) - 2))


def component_specials(comp: dict) -> frozenset[str]:
    """Special-token spellings a component may contain as real specials (repo-level code docs use
    ``<|repo_name|>`` and ``<|file_sep|>``). Everything else stays plain text, as before."""
    return frozenset(comp.get("special_tokens") or ())


def encode_batch(tok, texts: list[str], allowed_special: frozenset[str] = frozenset()) -> list[list[int]]:
    """``tok.encode`` over a batch, on tiktoken's thread pool when available.

    Same Encoding object and the same ``disallowed_special=()`` as
    ``QTokArtifact.encode``, so the ids are identical; only the wall clock is
    not.
    """
    encoding = getattr(tok, "encoding", None)
    if encoding is not None and hasattr(encoding, "encode_batch"):
        return encoding.encode_batch(texts, num_threads=ENCODE_THREADS, allowed_special=set(allowed_special),
                                     disallowed_special=())
    if allowed_special:
        raise SystemExit("special-token components need the tiktoken-backed QTok encoding")
    return [tok.encode(text) for text in texts]


def iter_selected(source: str, mask: np.ndarray, batch_docs: int = 1024) -> Iterator[list[tuple[int, str]]]:
    """(index, text) for the masked documents, in file order, in batches.

    Only selected records are JSON-decoded; a uniform 10% draw from Wikipedia
    still has to decompress every file, but it no longer parses all of them.
    """
    selected = np.flatnonzero(mask)
    if not selected.size:
        return
    last = int(selected[-1])
    batch: list[tuple[int, str]] = []
    if source.startswith("GATE_D:"):
        stream: Iterator[tuple[int, str | None]] = enumerate(read_gate_d(source.split(":", 1)[1]))
        for i, text in stream:
            if i > last:
                break
            if mask[i] and text:
                batch.append((i, text))
                if len(batch) >= batch_docs:
                    yield batch
                    batch = []
    else:
        for i, line in enumerate(read_component_lines(source)):
            if i > last:
                break
            if not mask[i]:
                continue
            text = parse_text(line)
            if not text:
                continue
            batch.append((i, text))
            if len(batch) >= batch_docs:
                yield batch
                batch = []
    if batch:
        yield batch


def fim_permute(ids: list[int], rng: np.random.Generator, pre: int, mid: int, suf: int) -> list[int]:
    """PSM fill-in-the-middle (Bavarian et al. 2022): split at two random token
    positions and reorder to ``<fim_prefix> P <fim_suffix> S <fim_middle> M``, so the
    model learns to write a middle that fits code on both sides."""
    if len(ids) < 8:
        return ids
    a, b = sorted(int(x) for x in rng.integers(0, len(ids) + 1, size=2))
    return [pre, *ids[:a], suf, *ids[b:], mid, *ids[a:b]]


class Packer:
    """``BOS + doc + EOS`` framing cut into fixed rows; the tail carries over.

    Same stream semantics as the list buffer it replaces -- documents are laid
    end to end and a row may straddle two of them -- but rows leave as uint16
    arrays, so a 32,000-row shard buffer is 131 MB instead of ~2.4 GB of
    Python ints.
    """

    def __init__(self, seq_len: int, bos: int, eos: int, dtype: Any) -> None:
        self.seq_len = seq_len
        self.bos = bos
        self.eos = eos
        self.dtype = dtype
        self.pending: list[np.ndarray] = []
        self.pending_len = 0

    def add(self, ids: list[int]) -> list[np.ndarray]:
        framed = np.empty(len(ids) + 2, dtype=self.dtype)
        framed[0] = self.bos
        framed[1:-1] = ids
        framed[-1] = self.eos
        self.pending.append(framed)
        self.pending_len += framed.size
        if self.pending_len < self.seq_len:
            return []
        flat = np.concatenate(self.pending)
        n_rows = flat.size // self.seq_len
        cut = n_rows * self.seq_len
        rows = list(flat[:cut].reshape(n_rows, self.seq_len))
        tail = flat[cut:]
        self.pending = [tail] if tail.size else []
        self.pending_len = int(tail.size)
        return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", type=Path, default=MIX_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--profile", default=None,
                    help="named profile from the mix (q40m / q100m / ladder / anneal)")
    ap.add_argument("--target-tokens", type=float, default=None, help="override the profile's target")
    ap.add_argument("--min-quality", type=int, default=None, help="override the profile's floor")
    ap.add_argument(
        "--tokenizer", choices=("qtok16k", "modern32k"), default="qtok16k",
        help="frozen tokenizer artifact used for encoding and shard identity",
    )
    ap.add_argument(
        "--tokenizer-dist", type=Path, default=None,
        help="override the selected tokenizer distribution path (hash lock still applies)",
    )
    ap.add_argument("--decontam-titles", type=Path, default=WIKITEXT_HELDOUT_TITLES,
                    help="WikiText-103 validation/test titles to drop from English Wikipedia")
    ap.add_argument("--no-decontam", action="store_true",
                    help="keep WikiText's held-out articles (only if WikiText is never reported)")
    ap.add_argument("--dry-run", action="store_true", help="plan and report; write nothing")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.glob("*.bin")) and not args.dry_run:
        raise SystemExit(f"{args.out} already holds shards; pick a new --out rather than "
                         f"mixing two builds' shards in one directory")

    started = time.time()
    mix = yaml.safe_load(args.mix.read_text(encoding="utf-8"))
    profiles = mix.get("profiles") or {}
    profile_name = args.profile or ("q40m" if profiles else None)
    profile = profiles.get(profile_name, {}) if profile_name else {}
    if profile_name and not profile:
        raise SystemExit(f"unknown profile {profile_name!r}; mix defines {sorted(profiles)}")
    target_tokens = int(args.target_tokens or profile.get("target_total_tokens")
                        or mix.get("target_total_tokens"))
    min_quality = args.min_quality if args.min_quality is not None else int(profile.get("min_quality", 0))
    # A profile may set its own row length: p676m trains mostly at 4K, then a
    # long-context stage at 16K/32K, each built as its own profile.
    seq_len = int(profile.get("sequence_length") or mix["sequence_length"])
    # Per-component quality floors. The user admitted Stack Exchange (tier 3)
    # into the S/A-only p676m mixture on purpose (2026-10-02); this keeps that
    # exception explicit instead of lowering the floor for everything.
    floor_overrides = {str(k): int(v) for k, v in (profile.get("min_quality_overrides") or {}).items()}
    # Fill-in-the-middle on code components only (user, 2026-10-02: ~20% of code files).
    # Validation documents are never permuted, so code loss stays comparable across builds.
    fim_rate = float(profile.get("fim_rate", 0.0))
    # Windows line endings on a share of code train docs (2026-10-29: lc16k had none and forgot \r\n,
    # held code BPB 0.40 -> 0.67). Chat-format components and validation docs stay as they are.
    crlf_rate = float(profile.get("crlf_rate", 0.0))
    seed = int(mix["seed"])

    print("=" * 78)
    print(f"BUILD M2 CORPUS SHARDS   mix={mix['name']}   profile={profile_name}")
    print(f"target={target_tokens:,} tokens   min_quality={min_quality}")
    if profile.get("description"):
        print(f"  {' '.join(str(profile['description']).split())}")
    print("=" * 78, flush=True)

    if args.tokenizer == "modern32k":
        tok = load_modern_32k(args.tokenizer_dist or MODERN_32K_DIST)
    else:
        tok = load_qtok(args.tokenizer_dist or DEFAULT_DIST)
    print(f"tokenizer {tok.tokenizer_id}@{tok.tokenizer_revision}  vocab {tok.vocab_size:,}  "
          f"artifact {tok.artifact_sha256[:16]}", flush=True)
    fim_ids: tuple[int, int, int] = (0, 0, 0)
    if fim_rate:
        sp = getattr(tok, "special_tokens", {})
        missing = [n for n in ("<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>") if n not in sp]
        if missing:
            raise SystemExit(f"fim_rate set but the tokenizer has no {missing}")
        fim_ids = (sp["<|fim_prefix|>"], sp["<|fim_middle|>"], sp["<|fim_suffix|>"])
        print(f"FIM on code components: rate {fim_rate}, ids {fim_ids}", flush=True)

    components = [c for c in mix["components"] if c.get("weight", 0) > 0
                  or (profile.get("weights") or {}).get(c["id"], 0) > 0]
    overrides = profile.get("weights") or {}
    if overrides:
        # A profile that names weights replaces the default set entirely rather
        # than scaling it: the anneal is a different recipe, not a reweighted
        # version of the pretraining one.
        components = [c for c in components if c["id"] in overrides]
        components = [{**c, "weight": overrides[c["id"]]} for c in components]
    if not components:
        raise SystemExit(f"profile {profile_name!r} selected no components")

    # -- pass 1: global exact dedup, in declaration order --------------------
    print("\n[1/4] global exact dedup")
    # Concatenate every component's hashes in declaration order, then let
    # np.unique(return_index=True) pick the first occurrence of each value.
    # "First in concatenation order" is exactly the precedence the corpus plan
    # asks for, so precedence falls out of the data layout instead of needing a
    # separate tie-break rule. A Python set over 30M ints would cost ~2.5 GB and
    # a minute of interpreter loop; this is 240 MB and a few seconds.
    per_source: list[np.ndarray] = []
    for comp in components:
        hashes = component_hashes(comp["source"])
        per_source.append(hashes)
        if hashes.size == 0:
            print(f"  {comp['id']:20} NO DATA (source {comp['source']} not extracted)", flush=True)

    sizes = [h.size for h in per_source]
    total_docs = sum(sizes)
    if not total_docs:
        print("FATAL: nothing extracted; run extract_to_jsonl.py first", file=sys.stderr)
        return 2

    combined = np.concatenate([h for h in per_source if h.size])
    _, first_index = np.unique(combined, return_index=True)
    keep_global = np.zeros(combined.size, dtype=bool)
    keep_global[first_index] = True
    # Benchmark deny lists (decontam_thai_exams.py and friends): document hashes
    # whose text overlaps an eval set. Dropped here, before any selection.
    denied = 0
    for deny_file in sorted(DENY_DIR.glob("*.deny.h64")):
        deny = np.frombuffer(deny_file.read_bytes(), dtype=">u8").astype(np.uint64)
        hit = np.isin(combined, deny)
        denied += int((hit & keep_global).sum())
        keep_global &= ~hit
        print(f"  deny list {deny_file.name}: {deny.size:,} hashes", flush=True)
    if denied:
        print(f"  benchmark-overlap documents dropped: {denied:,}", flush=True)
    del combined, first_index

    keep_masks: dict[str, np.ndarray] = {}
    tier_masks: dict[str, np.ndarray] = {}
    hash_arrays: dict[str, np.ndarray] = {}
    cursor = 0
    for comp, hashes in zip(components, per_source):
        size = hashes.size
        keep = keep_global[cursor:cursor + size].copy()
        cursor += size
        deduped = int(keep.sum())
        tiers = component_tiers(comp["source"], int(comp.get("tier", 3)),
                                bool(comp.get("quality_from_sidecar")), size)
        tier_masks[comp["id"]] = tiers
        hash_arrays[comp["id"]] = hashes
        floor = floor_overrides.get(comp["id"], min_quality)
        if floor:
            keep &= tiers >= floor
        keep_masks[comp["id"]] = keep
        if size:
            selected = int(keep.sum())
            print(f"  {comp['id']:20} {size:>11,} docs  -{size - deduped:>9,} dup  "
                  f"-{deduped - selected:>9,} below q{min_quality}  "
                  f"= {selected:>11,} kept", flush=True)
    kept_total = sum(int(m.sum()) for m in keep_masks.values())
    print(f"  {'TOTAL':20} {total_docs:>11,} docs  "
          f"-{total_docs - int(keep_global.sum()):>9,} dup  "
          f"-{int(keep_global.sum()) - kept_total:>9,} below q{min_quality}  "
          f"= {kept_total:>11,} kept", flush=True)
    del per_source, keep_global

    hist: Counter = Counter()
    for comp in components:
        tiers = tier_masks[comp["id"]]
        for tier, count in zip(*np.unique(tiers, return_counts=True)):
            hist[int(tier)] += int(count)
    if hist:
        print("\n  quality tiers across all extracted documents:")
        for tier in sorted(hist, reverse=True):
            mark = "  <- admitted" if tier >= min_quality else ""
            print(f"    tier {tier}: {hist[tier]:>12,} docs{mark}")

    # A component whose documents are all below the quality floor has nothing to
    # contribute, but it still holds a share of the mixture. Left alone, the
    # build would deliver that share as zero and the corpus would silently come
    # out short -- 15% short, on the first q40m dry run, from peS2o, Gutenberg
    # and Stack Exchange together. Drop them and renormalize the survivors, and
    # say so, so the delivered mixture is the one that gets reported.
    live = [c for c in components if keep_masks[c["id"]].size and keep_masks[c["id"]].sum()]
    for comp in (c for c in components if c not in live):
        size = keep_masks[comp["id"]].size
        reason = ("no documents at or above the quality floor"
                  if size else f"source {comp['source']} not extracted")
        print(f"  {comp['id']:20} DROPPED ({comp['weight']:.0%} of the mix) - {reason}", flush=True)
    if not live:
        print("FATAL: every component was dropped", file=sys.stderr)
        return 2
    weight_sum = sum(c["weight"] for c in live)
    if abs(weight_sum - 1.0) > 1e-6:
        print(f"  renormalizing {len(live)} surviving components: "
              f"weights summed to {weight_sum:.3f}", flush=True)

    # -- pass 2: survey, decontamination, held-out validation, selection ------
    print("\n[2/4] survey + selection (top tier first, uniform within a tier)")
    decontam_titles: set[str] = set()
    if not args.no_decontam and any(c["source"] in DECONTAM_SOURCES for c in live):
        if not args.decontam_titles.is_file():
            raise SystemExit(
                f"{args.decontam_titles} is missing, and the mix includes English "
                f"Wikipedia, which contains every WikiText held-out article verbatim. "
                f"Pass --no-decontam only if WikiText will not be reported."
            )
        decontam_titles = load_decontam_titles(args.decontam_titles)
        print(f"  WikiText-103 held-out titles: {len(decontam_titles):,}", flush=True)

    val_fraction = float(mix["validation_fraction"])
    epochs_override = profile.get("epochs_max") or {}
    plan = []
    for comp in live:
        cid = comp["id"]
        keep = keep_masks[cid]
        tiers = tier_masks[cid]
        hashes = hash_arrays[cid]
        doc_bytes = component_doc_bytes(comp["source"])
        if doc_bytes.size != keep.size:
            raise SystemExit(f"{cid}: {doc_bytes.size:,} records vs {keep.size:,} hashes; "
                             f"the jsonl and its sidecars are out of sync")
        # long-context profiles take only long documents from a component
        min_bytes = int((profile.get("min_doc_bytes") or {}).get(cid, 0))
        if min_bytes:
            keep = keep & (doc_bytes >= min_bytes)
        decontam_hits = 0
        if decontam_titles and comp["source"] in DECONTAM_SOURCES:
            hits = component_title_hits(comp["source"], decontam_titles) & keep
            decontam_hits = int(hits.sum())
            keep = keep & ~hits

        bpt = measure_bytes_per_token(tok, comp["source"])
        held = keep & (unit_interval(hashes, VALIDATION_SALT) < val_fraction)
        pool = keep & ~held
        draw = unit_interval(hashes, SELECTION_SALT)

        share = comp["weight"] / weight_sum
        want = target_tokens * share
        max_epochs = int(epochs_override.get(cid, comp.get("epochs_max", 1)))
        order = priority_order(pool, tiers, draw)
        # A later stage of the same mix (32K after 16K) would take the same top of this fixed order, i.e. a
        # second epoch of the earlier stage. The docs an identical build of `skip_selected_tokens` took go to
        # the back of the order, so fresh documents come first and the old ones only if the supply runs out.
        skip_total = float(profile.get("skip_selected_tokens") or 0)
        n_skip = 0
        if skip_total and order.size:
            n_skip = take_prefix(order, doc_bytes / bpt + 2.0, skip_total * share).size
            order = np.concatenate([order[n_skip:], order[:n_skip]])

        def select(bpt: float) -> tuple[np.ndarray, list[np.ndarray]]:
            est = doc_bytes / bpt + 2.0                 # + BOS and EOS
            chosen_epochs: list[np.ndarray] = []
            remaining = want
            while remaining > 0 and len(chosen_epochs) < max_epochs and order.size:
                chosen = take_prefix(order, est, remaining)
                remaining -= float(est[chosen].sum())
                chosen_epochs.append(np.sort(chosen))   # file order for streaming
            return est, chosen_epochs

        est_tokens, epochs = select(bpt)
        # Second pass: re-measure on the documents the first pass picked, then pick again.
        calibrated = calibrate_bytes_per_token(tok, comp["source"], epochs[0] if epochs else order[:0],
                                               doc_bytes, hashes)
        if calibrated:
            bpt = calibrated
            est_tokens, epochs = select(bpt)
        del doc_bytes
        supply = float(est_tokens[order].sum())
        val_want = max(val_fraction * want, MIN_VALIDATION_TOKENS)
        val_index = np.sort(take_prefix(priority_order(held, tiers, draw), est_tokens, val_want))

        by_tier_supply = {int(t): float(est_tokens[order][tiers[order] == t].sum())
                          for t in np.unique(tiers[order])}
        first = epochs[0] if epochs else order[:0]
        by_tier_taken = {int(t): float(est_tokens[first][tiers[first] == t].sum())
                         for t in np.unique(tiers[first])}
        planned = float(sum(est_tokens[e].sum() for e in epochs))
        plan.append({
            **comp, "weight": share, "declared_weight": comp["weight"],
            "bytes_per_token": bpt, "want_tokens": int(want), "epochs_max": max_epochs,
            "supply_tokens_est": supply, "planned_tokens_est": planned,
            "supply_by_tier_est": by_tier_supply, "taken_by_tier_est": by_tier_taken,
            "epoch_index": epochs, "val_index": val_index,
            "validation_docs": int(held.sum()), "decontam_dropped": decontam_hits,
        })
        tiers_text = "  ".join(
            f"t{t} {by_tier_taken.get(t, 0) / 1e6:,.0f}/{by_tier_supply[t] / 1e6:,.0f}M"
            for t in sorted(by_tier_supply, reverse=True))
        short = "  SHORT" if planned < 0.98 * want else ""
        print(f"  {cid:20} {share:>6.2%}  want {want / 1e6:>8,.1f}M  supply {supply / 1e6:>8,.1f}M  "
              f"epochs {want / supply if supply else 0:>5.2f} (cap {max_epochs})  "
              f"bpt {bpt:.2f}  val {float(est_tokens[val_index].sum()) / 1e6:.2f}M{short}", flush=True)
        print(f"  {'':20} tiers taken/supply (epoch 1): {tiers_text}"
              + (f"  decontam -{decontam_hits}" if decontam_hits else "")
              + (f"  earlier-stage docs moved back {n_skip:,}" if n_skip else ""), flush=True)
        del est_tokens, draw, held, pool, order
        hash_arrays.pop(cid, None)

    planned_total = sum(p["planned_tokens_est"] for p in plan)
    print(f"  {'TOTAL':20} planned {planned_total / 1e9:.3f}B of {target_tokens / 1e9:.3f}B "
          f"target (estimate from record sizes; delivered counts are exact)", flush=True)

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return 0

    # -- pass 3: tokenize + pack --------------------------------------------
    print("\n[3/4] tokenize and pack")
    args.out.mkdir(parents=True, exist_ok=True)
    dtype = np.uint16 if tok.vocab_size <= 2**16 else np.uint32

    shard_counter = {"train": 0}
    rows: list[np.ndarray] = []
    totals = Counter()
    per_component: dict[str, dict[str, Any]] = {}
    val_rows_total = 0

    def flush_shard(split: str, payload: list[np.ndarray], name: str, extra: dict[str, Any]) -> None:
        if not payload:
            return
        write_shard(
            payload, args.out / name, split=split, sequence_length=seq_len,
            vocab_size=tok.vocab_size, tokenizer_id=tok.tokenizer_id,
            tokenizer_revision=tok.tokenizer_revision,
            tokenizer_artifact_sha256=tok.artifact_sha256,
            pack_config={
                "mix": mix["name"], "profile": profile_name,
                "target_tokens": target_tokens,
                "framing": "BOS+doc+EOS", "seed": seed,
                "tokenizer_profile": args.tokenizer,
                "selection": "tier_desc_then_uniform_v1",
                **extra,
            },
        )
        print(f"    wrote {name}: {len(payload):,} rows", flush=True)

    train_packer = Packer(seq_len, tok.bos_id, tok.eos_id, dtype)

    def emit_train(new_rows: list[np.ndarray]) -> None:
        nonlocal rows
        rows.extend(new_rows)
        while len(rows) >= SEQ_PER_SHARD:
            flush_shard("train", rows[:SEQ_PER_SHARD], f"train_{shard_counter['train']:04d}", {})
            shard_counter["train"] += 1
            rows = rows[SEQ_PER_SHARD:]

    for comp in plan:
        cid = comp["id"]
        got_tokens = 0
        got_docs = 0
        fim_docs = 0
        crlf_docs = 0
        by_tier = Counter()
        tiers = tier_masks[cid]
        val_packer = Packer(seq_len, tok.bos_id, tok.eos_id, dtype)
        val_rows: list[np.ndarray] = []
        val_tokens = 0
        epochs_used = 0
        for epoch, index in enumerate(comp["epoch_index"], start=1):
            epochs_used = epoch
            mask = np.zeros(tiers.size, dtype=bool)
            mask[index] = True
            val_mask = np.zeros(tiers.size, dtype=bool)
            if epoch == 1:
                val_mask[comp["val_index"]] = True
            for batch in iter_selected(comp["source"], mask | val_mask, batch_docs=1024):
                texts = [text for _, text in batch]
                if crlf_rate and comp["domain"] == "code" and "<|im_start|>" not in component_specials(comp):
                    for j, (i, text) in enumerate(batch):
                        if (not val_mask[i] and "\r" not in text
                                and np.random.default_rng((seed, epoch, i, 2)).random() < crlf_rate):
                            texts[j] = text.replace("\n", "\r\n")
                            crlf_docs += 1
                ids_list = encode_batch(tok, texts, component_specials(comp))
                for (i, _), ids in zip(batch, ids_list):
                    if val_mask[i]:
                        val_rows.extend(val_packer.add(ids))
                        val_tokens += len(ids) + 2
                        continue
                    # Rows with structural specials (chat turns, repo markers) keep their layout.
                    if fim_rate and comp["domain"] == "code" and not comp.get("special_tokens"):
                        rng = np.random.default_rng((seed, epoch, i, len(ids)))
                        if rng.random() < fim_rate:
                            ids = fim_permute(ids, rng, *fim_ids)
                            fim_docs += 1
                    emit_train(train_packer.add(ids))
                    got_tokens += len(ids) + 2
                    got_docs += 1
                    if epoch == 1:
                        by_tier[int(tiers[i])] += len(ids) + 2
        # A validation shard per component, so held-out loss can be reported by
        # domain. The partial last row is dropped rather than padded.
        flush_shard("validation", val_rows, f"validation_{cid}",
                    {"carved_from": "document_holdout", "component": cid,
                     "lang": comp["lang"], "domain": comp["domain"]})
        val_rows_total += len(val_rows)

        per_component[cid] = {
            "requested_tokens": comp["want_tokens"],
            "delivered_tokens": got_tokens,
            "documents": got_docs,
            "fim_documents": fim_docs,
            "crlf_documents": crlf_docs,
            "epochs_used": epochs_used,
            "epochs_max": comp["epochs_max"],
            "short_by_tokens": max(0, comp["want_tokens"] - got_tokens),
            "delivered_by_tier_epoch1": {str(k): v for k, v in sorted(by_tier.items(), reverse=True)},
            "supply_tokens_est": round(comp["supply_tokens_est"]),
            "supply_by_tier_est": {str(k): round(v) for k, v in comp["supply_by_tier_est"].items()},
            "validation_tokens": val_tokens,
            "validation_rows": len(val_rows),
            "validation_docs_held_out": comp["validation_docs"],
            "decontam_dropped_docs": comp["decontam_dropped"],
            "bytes_per_token": round(comp["bytes_per_token"], 4),
            "lang": comp["lang"],
            "domain": comp["domain"],
            "source": comp["source"],
        }
        totals[comp["lang"]] += got_tokens
        status = "OK" if got_tokens >= comp["want_tokens"] * 0.98 else "SHORT"
        print(f"  {cid:20} {got_tokens/1e6:>9,.1f}M tok  {got_docs:>10,} docs  "
              f"{epochs_used} epoch(s)  val {val_tokens/1e6:.2f}M  {status}", flush=True)

    # The pack buffer's tail (< one row) is dropped, as the Gate-D build does.
    flush_shard("train", rows, f"train_{shard_counter['train']:04d}", {})

    # -- pass 4: receipt ----------------------------------------------------
    elapsed = time.time() - started
    total_tokens = sum(v["delivered_tokens"] for v in per_component.values())
    receipt = {
        "mix": mix["name"],
        "profile": profile_name,
        "out_dir": str(args.out),
        "sequence_length": seq_len,
        "target_tokens": target_tokens,
        "delivered_tokens": total_tokens,
        "min_quality": min_quality,
        "min_quality_overrides": floor_overrides,
        "selection": "tier_desc_then_uniform_v1",
        "validation": "document_holdout",
        "validation_fraction": val_fraction,
        "decontamination": ({"wikitext103_titles": str(args.decontam_titles),
                             "keys": len(decontam_titles)} if decontam_titles else None),
        "tokens_by_lang": dict(totals),
        "components": per_component,
        "missing_components": mix.get("missing"),
        "tokenizer": tok.identity(),
        "validation_rows": val_rows_total,
        "elapsed_seconds": round(elapsed, 1),
        "finished_utc": now_utc(),
    }
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    receipt_name = f"corpus_v2_shards.{profile_name}.{args.tokenizer}.receipt.json"
    for path in (RECEIPTS / receipt_name, args.out / "BUILD_RECEIPT.json"):
        path.write_text(json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"DELIVERED {total_tokens:,} tokens in {elapsed/60:.1f} min")
    for lang, count in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"  {lang:6} {count/1e9:6.3f}B  {count/max(total_tokens,1):6.1%}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
