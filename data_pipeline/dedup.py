"""Deduplication: exact, then near-duplicate.

Master plan §13.3 requires exact file hashing, normalized duplicate detection,
near-duplicate/MinHash detection, and repository-lineage protection so that
near-identical copies cannot straddle the train/validation boundary (§26.4).

Design constraints that shaped this implementation:

* **Deterministic.** No `hash()` (randomized per process), no `random` without an
  explicit seed, no set-iteration order dependence. Same corpus in, same
  clusters out, on any machine.
* **Streaming-friendly.** Banded LSH over MinHash signatures, so the memory cost
  is proportional to the number of documents rather than to their pairwise
  product. This is what makes it extendable to a real corpus later.
"""

from __future__ import annotations

import hashlib
import re
import struct
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .schema import DataRecord, content_hash, normalize_for_hash

# 64-bit MinHash over code-token shingles. Two independent parameters:
#   num_perm  -- signature length; more permutations = tighter Jaccard estimate
#   bands     -- LSH banding; threshold ~= (1/bands)^(bands/num_perm)
#
# num_perm was raised 64 -> 128 on measured evidence. Estimation error against
# exact Jaccard, on a fixture near the decision threshold:
#
#     num_perm=32   err 0.073
#     num_perm=64   err 0.026
#     num_perm=128  err 0.013     <- chosen
#     num_perm=256  err 0.013     (no further gain, 2x the cost)
#
# Error matters most exactly where it decides, so halving it near a 0.80
# threshold is worth one extra pass over the shingle set.
DEFAULT_NUM_PERM = 128
DEFAULT_BANDS = 16
DEFAULT_SHINGLE = 5

_MERSENNE = (1 << 61) - 1
_MAX64 = (1 << 64) - 1

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]")


RECALL_MARGIN = 0.05


def bands_for_threshold(
    num_perm: int, threshold: float, margin: float = RECALL_MARGIN
) -> int:
    """Choose an LSH band count for a target Jaccard threshold.

    Banding, not the threshold, decides which pairs are ever *compared*: a pair
    sharing no band never becomes a candidate and its Jaccard is never computed.
    So lowering `jaccard_threshold` without re-banding finds no extra duplicates
    -- it silently loses recall while appearing to loosen the criterion.

    The S-curve for `b` bands of `r` rows inflects near `(1/b)^(1/r)`, where the
    probability of becoming a candidate is ~0.5. Placing the inflection *at* the
    threshold would therefore miss about half of all genuine duplicates sitting
    right at it. The asymmetry matters: a false candidate is cheap (the exact
    signature comparison rejects it a microsecond later), a missed candidate is
    permanent. So aim the inflection a margin *below* the threshold and accept
    the extra comparisons.

    Choice: the coarsest banding (fewest candidates) whose inflection still sits
    at or below `threshold - margin`.
    """
    target = max(threshold - margin, 0.05)
    best: int | None = None
    best_inflection = -1.0
    for bands in range(1, num_perm + 1):
        if num_perm % bands:
            continue
        rows = num_perm // bands
        inflection = (1.0 / bands) ** (1.0 / rows)
        if inflection <= target and inflection > best_inflection:
            best, best_inflection = bands, inflection
    # Every banding overshoots only when the target is very low; fall back to
    # the finest available, which maximizes recall.
    return best if best is not None else num_perm


@dataclass
class DedupConfig:
    num_perm: int = DEFAULT_NUM_PERM
    # None = derive from jaccard_threshold. Set explicitly only to override.
    bands: int | None = None
    shingle_size: int = DEFAULT_SHINGLE
    jaccard_threshold: float = 0.80
    seed: int = 0xC0DE
    # Short documents are not merely noisy -- they are systematically
    # mis-scored, because any fixed-size edit is a large *fraction* of a small
    # file. Measured on a 92-token file: adding a routine 22-token vendoring
    # header drops true Jaccard to 0.78, below a 0.80 threshold, even though the
    # two files are the same code. The identical header on a 500-token file
    # leaves Jaccard above 0.95.
    #
    # So the floor is a correctness requirement, not a performance tweak: below
    # it, near-duplicate scores are not comparable to those above it. Files under
    # this size are exact-deduped only, and the quality report counts them.
    min_tokens_for_near_dup: int = 100

    def __post_init__(self) -> None:
        if self.bands is None:
            self.bands = bands_for_threshold(self.num_perm, self.jaccard_threshold)


def _permutations(num_perm: int, seed: int) -> list[tuple[int, int]]:
    """Deterministic (a, b) coefficient pairs for the hash family h(x)=a*x+b."""
    coeffs = []
    for i in range(num_perm):
        digest = hashlib.blake2b(
            f"{seed}:{i}".encode("utf-8"), digest_size=16
        ).digest()
        a = int.from_bytes(digest[:8], "big") % (_MERSENNE - 1) + 1
        b = int.from_bytes(digest[8:], "big") % _MERSENNE
        coeffs.append((a, b))
    return coeffs


def tokenize_for_shingles(text: str) -> list[str]:
    """Code-aware tokenization. Splitting on whitespace alone collapses
    structurally different code (punctuation carries meaning in source)."""
    return _TOKEN_RE.findall(text)


def shingles_from_tokens(tokens: Sequence[str], size: int) -> set[int]:
    """Hashed k-shingles over an already-tokenized document.

    Split out from `shingles()` so the near-duplicate stage can tokenize once
    and reuse the result for both the length floor and the shingle set. On a
    real corpus the regex tokenizer is a top-three cost; running it twice per
    document bought nothing.
    """
    if len(tokens) < size:
        if not tokens:
            return set()
        return {
            int.from_bytes(
                hashlib.blake2b(" ".join(tokens).encode("utf-8"), digest_size=8).digest(),
                "big",
            )
        }
    out = set()
    join = " ".join
    for i in range(len(tokens) - size + 1):
        out.add(
            int.from_bytes(
                hashlib.blake2b(join(tokens[i : i + size]).encode("utf-8"), digest_size=8).digest(),
                "big",
            )
        )
    return out


def shingles(text: str, size: int) -> set[int]:
    """Hashed k-shingles over code tokens."""
    return shingles_from_tokens(tokenize_for_shingles(normalize_for_hash(text)), size)


# --------------------------------------------------------------------------
# MinHash
# --------------------------------------------------------------------------
#
# The reference implementation below is one Python-level modular multiply per
# (permutation, shingle) pair: 128 x ~1,500 = 190k bignum operations for an
# average 8 KB source file. At ~100k files that is hours, which makes the whole
# reconnaissance impractical.
#
# `_minhash_numpy` is a vectorized path that is **bit-exact** with the reference
# one -- not an approximation of it. Exactness matters because the committed
# fixtures pin measured Jaccard estimates, and because a silently different hash
# family would make M1's measurements and M1.5's incomparable.
#
# Exactness in uint64 is the whole difficulty: the modulus is 2^61-1, so a
# single a*g product needs 122 bits and numpy has no 128-bit integer. The
# schoolbook split below keeps every intermediate provably under 2^64:
#
#     a*g = (a1*g1)*2^64 + (a1*g0 + a0*g1)*2^32 + a0*g0     (32-bit halves)
#
# and reduces each term using 2^61 = 1 (mod M), hence 2^64 = 8 (mod M).
# `test_recon.py` asserts equality against the reference path on real text.


def _minhash_python(grams: set[int], perms: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    return tuple(min(((a * g + b) % _MERSENNE) for g in grams) for a, b in perms)


def _minhash_numpy(grams: set[int], a_arr, b_arr, np) -> tuple[int, ...]:
    u64 = np.uint64
    M = u64(_MERSENNE)
    MASK32 = u64(0xFFFFFFFF)
    MASK29 = u64((1 << 29) - 1)
    S32, S29, S61 = u64(32), u64(29), u64(61)
    EIGHT = u64(8)
    TWO32 = u64(1 << 32)

    # Reduction mod M is plain `%`. The obvious "optimization" -- fold with
    # 2^61 = 1 (mod M) and finish with a conditional subtract -- was measured
    # and is *slower*, because numpy has a fast path for division by a uint64
    # scalar while the alternatives need either a masked ufunc or an extra
    # temporary. On a (128, 8192) block, 20 repetitions:
    #
    #     x % M                                    0.043 s   <- kept
    #     fold + np.subtract(where=y>=M)           0.108 s
    #     fold + np.minimum(y, y-M)                0.154 s
    #
    # Recorded because it looks like a missed optimization otherwise.
    def mred(x):
        return x % M

    g_all = mred(np.fromiter(grams, dtype=np.uint64, count=len(grams)))

    a = a_arr[:, None]
    a1, a0 = a >> S32, a & MASK32
    b = b_arr[:, None]

    best = np.full(a_arr.shape[0], _MAX64, dtype=np.uint64)
    # Chunked so peak temporary memory is bounded by the block, not by the
    # largest file in the corpus.
    block = 8192
    for start in range(0, g_all.shape[0], block):
        g = g_all[None, start : start + block]
        g1, g0 = g >> S32, g & MASK32

        hi = a1 * g1                        # < 2^58
        mid = mred(a1 * g0 + a0 * g1)       # < 2^62 before folding
        lo = a0 * g0                        # < 2^64, exact

        t_hi = mred(hi * EIGHT)             # 2^64 = 8 (mod M)
        t_mid = mred((mid >> S29) + (mid & MASK29) * TWO32)   # * 2^32 (mod M)
        t_lo = mred(lo)

        val = mred(t_hi + t_mid + t_lo)     # sum < 3*2^61
        val = mred(val + b)
        np.minimum(best, val.min(axis=1), out=best)

    return tuple(int(x) for x in best)


class _MinHasher:
    """Holds the permutation coefficients in whichever form the backend wants."""

    def __init__(self, perms: Sequence[tuple[int, int]]):
        self.perms = perms
        self.backend = "python"
        self._np = None
        try:
            import numpy as np
        except ImportError:
            return
        self._np = np
        self._a = np.array([a for a, _ in perms], dtype=np.uint64)
        self._b = np.array([b for _, b in perms], dtype=np.uint64)
        self.backend = "numpy"

    def signature(self, grams: set[int]) -> tuple[int, ...]:
        if not grams:
            return tuple([_MAX64] * len(self.perms))
        if self.backend == "numpy":
            return _minhash_numpy(grams, self._a, self._b, self._np)
        return _minhash_python(grams, self.perms)


def minhash_signature(
    text: str, cfg: DedupConfig, perms: Sequence[tuple[int, int]]
) -> tuple[int, ...]:
    return _MinHasher(perms).signature(shingles(text, cfg.shingle_size))


def _pack_signature(sig: Sequence[int]) -> bytes:
    """Signature as fixed-width big-endian bytes, so a band slice is a cheap
    `bytes` key instead of a tuple of Python ints."""
    return struct.pack(f">{len(sig)}Q", *sig)


def estimate_jaccard(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    return sum(1 for x, y in zip(sig_a, sig_b) if x == y) / len(sig_a)


@dataclass
class DedupStats:
    total: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0
    unique: int = 0
    clusters: int = 0
    bytes_exact_removed: int = 0
    bytes_near_removed: int = 0
    # Documents below min_tokens_for_near_dup, which received exact dedup only.
    # Reported so the near-duplicate rate is never mistaken for a rate over the
    # whole corpus when part of the corpus was never eligible.
    too_short_for_near_dup: int = 0

    # --- cost instrumentation (M1.5) --------------------------------------
    # Recall-biased banding is a deliberate choice (see bands_for_threshold),
    # and its price is paid in candidates. On a tiny corpus the price is
    # invisible; on a real one a single hot bucket -- a license header, a
    # framework scaffold -- can turn the near-dup stage quadratic. These fields
    # exist so the cost is measured rather than assumed.
    eligible_for_near_dup: int = 0
    skipped_already_rejected: int = 0
    lsh_buckets: int = 0
    candidate_pairs: int = 0        # sum of per-record candidate-set sizes
    jaccard_comparisons: int = 0    # signature comparisons actually performed
    candidates_below_threshold: int = 0
    peak_bucket_size: int = 0
    candidates_p50: int = 0
    candidates_p95: int = 0
    candidates_p99: int = 0
    candidates_max: int = 0
    seconds: float = 0.0
    backend: str = "python"

    def to_dict(self) -> dict:
        # Eligibility is counted where it happens, not inferred by subtraction.
        # `total - too_short` was wrong whenever the filter chain rejected
        # anything: upstream-rejected records never reach the LSH stage at all,
        # so they inflated the denominator and deflated the reported rate.
        eligible = self.eligible_for_near_dup
        return {
            "total": self.total,
            "unique": self.unique,
            "exact_duplicates": self.exact_duplicates,
            "near_duplicates": self.near_duplicates,
            "exact_duplicate_rate": (self.exact_duplicates / self.total) if self.total else None,
            "near_duplicate_rate": (self.near_duplicates / self.total) if self.total else None,
            "near_dup_eligible_documents": eligible,
            "near_dup_eligibility_rate": (eligible / self.total) if self.total else None,
            "near_duplicate_rate_among_eligible": (
                (self.near_duplicates / eligible) if eligible else None
            ),
            "too_short_for_near_dup": self.too_short_for_near_dup,
            "skipped_already_rejected": self.skipped_already_rejected,
            "near_dup_clusters": self.clusters,
            "bytes_exact_removed": self.bytes_exact_removed,
            "bytes_near_removed": self.bytes_near_removed,
            "lsh": {
                "buckets": self.lsh_buckets,
                "candidate_pairs": self.candidate_pairs,
                "jaccard_comparisons": self.jaccard_comparisons,
                "candidates_below_threshold": self.candidates_below_threshold,
                "peak_bucket_size": self.peak_bucket_size,
                "candidates_per_eligible_record": {
                    "p50": self.candidates_p50,
                    "p95": self.candidates_p95,
                    "p99": self.candidates_p99,
                    "max": self.candidates_max,
                },
                "mean_candidates_per_eligible_record": (
                    (self.candidate_pairs / eligible) if eligible else None
                ),
            },
        }

    def runtime_to_dict(self) -> dict:
        """Run properties, deliberately kept OUT of `to_dict()`.

        Wall-clock time differs between two runs over the same corpus, and the
        MinHash backend differs between two machines that produce bit-identical
        signatures. Both belong in a reconnaissance report and neither belongs
        in the reproducibility comparison -- `to_dict()` is what the corpus is,
        this is what the run cost.
        """
        return {
            "seconds": round(self.seconds, 3),
            "records_per_second": (
                round(self.total / self.seconds, 1) if self.seconds > 0 else None
            ),
            "minhash_backend": self.backend,
        }


class Deduplicator:
    """Exact + near-duplicate detection over a record stream.

    Records are *marked*, never dropped -- consistent with the filter stage and
    with §26.2's no-silent-deletion rule. `record.rejection_reason` becomes
    "exact_duplicate" or "near_duplicate", and `near_dup_cluster` is set on every
    record that belongs to a cluster (including the representative), so cluster
    membership is queryable after the fact.
    """

    def __init__(self, cfg: DedupConfig | None = None):
        self.cfg = cfg or DedupConfig()
        if self.cfg.num_perm % self.cfg.bands != 0:
            raise ValueError(
                f"num_perm ({self.cfg.num_perm}) must be divisible by bands ({self.cfg.bands})"
            )
        self._perms = _permutations(self.cfg.num_perm, self.cfg.seed)
        self._rows = self.cfg.num_perm // self.cfg.bands
        self._hasher = _MinHasher(self._perms)

    def run(self, records: Iterable[DataRecord]) -> tuple[list[DataRecord], DedupStats]:
        cfg = self.cfg
        stats = DedupStats()
        stats.backend = self._hasher.backend
        out: list[DataRecord] = []
        started = time.perf_counter()

        seen_exact: dict[str, int] = {}          # content_hash -> index of representative
        # Band key is (band, packed rows) with the rows packed to bytes rather
        # than kept as a tuple of ints: 16 bands x N documents is the largest
        # structure in the stage, and a 10-element tuple key costs several times
        # what the equivalent 64-byte string does.
        buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
        signatures: dict[int, tuple[int, ...]] = {}
        cluster_of: dict[int, str] = {}
        candidate_counts: list[int] = []

        for record in records:
            idx = len(out)
            out.append(record)
            stats.total += 1

            if record.content_hash is None:
                record.content_hash = content_hash(record.content)

            # ---- exact ----
            first = seen_exact.get(record.content_hash)
            if first is not None:
                cluster = cluster_of.get(first)
                if cluster is None:
                    cluster = f"exact:{record.content_hash[:16]}"
                    # Tag the REPRESENTATIVE too. Without this the surviving copy
                    # has no cluster id, so split.lineage_key() falls back to its
                    # repository -- and an identical file vendored into two
                    # repositories is then free to land on opposite sides of the
                    # train/validation boundary, which is exactly the leak §26.4
                    # exists to prevent.
                    cluster_of[first] = cluster
                    out[first].near_dup_cluster = cluster
                    stats.clusters += 1
                record.near_dup_cluster = cluster
                cluster_of[idx] = cluster
                record.rejected = True
                record.rejection_reason = "exact_duplicate"
                stats.exact_duplicates += 1
                stats.bytes_exact_removed += record.n_bytes
                continue
            seen_exact[record.content_hash] = idx

            # Records already rejected upstream still get hashed (so duplicate
            # statistics cover the whole corpus) but are not used as near-dup
            # representatives -- they are not going into training anyway.
            if record.rejected:
                stats.skipped_already_rejected += 1
                continue

            # Tokenize once, on the normalized text, and reuse for both the
            # length floor and the shingles. Previously the floor was measured
            # on raw text and the shingles on normalized text, so the two could
            # in principle disagree about the same document.
            tokens = tokenize_for_shingles(normalize_for_hash(record.content))
            if len(tokens) < cfg.min_tokens_for_near_dup:
                stats.too_short_for_near_dup += 1
                continue

            # ---- near ----
            stats.eligible_for_near_dup += 1
            sig = self._hasher.signature(
                shingles_from_tokens(tokens, cfg.shingle_size)
            )
            signatures[idx] = sig
            packed = _pack_signature(sig)

            candidates: set[int] = set()
            band_keys = []
            for band in range(cfg.bands):
                key = (band, packed[band * self._rows * 8 : (band + 1) * self._rows * 8])
                band_keys.append(key)
                bucket = buckets[key]
                if bucket:
                    candidates.update(bucket)
                    if len(bucket) > stats.peak_bucket_size:
                        stats.peak_bucket_size = len(bucket)

            candidate_counts.append(len(candidates))
            stats.candidate_pairs += len(candidates)

            matched: int | None = None
            for cand in sorted(candidates):  # sorted -> deterministic winner
                stats.jaccard_comparisons += 1
                if estimate_jaccard(sig, signatures[cand]) >= cfg.jaccard_threshold:
                    matched = cand
                    break
                stats.candidates_below_threshold += 1

            if matched is not None:
                cluster = cluster_of.get(matched)
                if cluster is None:
                    cluster = f"nd:{out[matched].content_hash[:16]}"
                    cluster_of[matched] = cluster
                    out[matched].near_dup_cluster = cluster
                    stats.clusters += 1
                record.near_dup_cluster = cluster
                cluster_of[idx] = cluster
                record.rejected = True
                record.rejection_reason = "near_duplicate"
                stats.near_duplicates += 1
                stats.bytes_near_removed += record.n_bytes
            else:
                for key in band_keys:
                    buckets[key].append(idx)

        stats.unique = stats.total - stats.exact_duplicates - stats.near_duplicates
        stats.lsh_buckets = len(buckets)
        if candidate_counts:
            candidate_counts.sort()
            n = len(candidate_counts)

            def pct(q: float) -> int:
                return candidate_counts[min(n - 1, int(q * n))]

            stats.candidates_p50 = pct(0.50)
            stats.candidates_p95 = pct(0.95)
            stats.candidates_p99 = pct(0.99)
            stats.candidates_max = candidate_counts[-1]
        stats.seconds = time.perf_counter() - started
        return out, stats
