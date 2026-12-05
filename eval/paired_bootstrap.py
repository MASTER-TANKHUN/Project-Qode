"""Paired bootstrap by document — Gate D primary interval machinery.

The preregistration (§5) requires paired 95% bootstrap intervals "resampled by
document, not by token".  That distinction is the whole point: tokens within a
document are strongly dependent, so resampling tokens understates the interval
and would manufacture significance.  The document is the resampling unit here,
and both arms are resampled on the SAME document draw — that is what makes the
interval paired and what lets it absorb the between-document variance that both
arms share.

Bits-per-byte is a ratio of sums, not a mean of ratios:

    BpB = sum(bits over documents) / sum(raw bytes over documents)

so each bootstrap replicate re-aggregates both numerator and denominator over
the drawn multiset.  Averaging per-document BpB would silently weight a 200-byte
document equally with a 200 KB one.

Byte denominators are RAW bytes and are identical across arms by construction —
that is the only reason arms are comparable at all when their tokenizations
differ.  `paired_bootstrap` asserts it rather than trusting it.

Determinism: the resampling draw is derived from a fixed integer seed via
`random.Random`, so a rerun on the same inputs yields identical intervals.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    point: float
    lo: float
    hi: float
    replicates: int
    excludes_zero: bool

    def as_dict(self) -> dict:
        return {"point": self.point, "ci95_lo": self.lo, "ci95_hi": self.hi,
                "replicates": self.replicates,
                "excludes_zero": self.excludes_zero}


def bits_per_byte(bits: list[float], raw_bytes: list[int]) -> float:
    total_bytes = sum(raw_bytes)
    if total_bytes <= 0:
        raise ValueError("total raw bytes must be positive")
    return sum(bits) / total_bytes


def relative_delta(bits_a: list[float], bits_b: list[float],
                   raw_bytes: list[int]) -> float:
    """Relative BpB of arm A versus baseline arm B, in percent.

    Negative means arm A is better (fewer bits per byte).  This is the sign
    convention the preregistration's D-PASS bounds are written in: an upper
    bound "no worse than +0.5%" is an upper bound on this quantity.
    """
    b = bits_per_byte(bits_b, raw_bytes)
    if b <= 0:
        raise ValueError("baseline bits-per-byte must be positive")
    return 100.0 * (bits_per_byte(bits_a, raw_bytes) - b) / b


def paired_bootstrap(bits_a: list[float], bits_b: list[float],
                     raw_bytes: list[int], *, replicates: int = 10_000,
                     seed: int = 20260819, alpha: float = 0.05) -> Interval:
    """Paired bootstrap over documents of the relative BpB difference A vs B."""
    n = len(raw_bytes)
    if not (len(bits_a) == len(bits_b) == n):
        raise ValueError("arms must cover the same documents in the same order")
    if n == 0:
        raise ValueError("no documents")
    if any(x <= 0 for x in raw_bytes):
        raise ValueError("every document must have positive raw bytes")

    point = relative_delta(bits_a, bits_b, raw_bytes)
    rng = random.Random(seed)
    deltas = []
    for _ in range(replicates):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = sum(bits_a[i] for i in idx)
        sb = sum(bits_b[i] for i in idx)
        sy = sum(raw_bytes[i] for i in idx)
        if sb <= 0 or sy <= 0:
            continue
        deltas.append(100.0 * (sa / sy - sb / sy) / (sb / sy))
    deltas.sort()
    lo = deltas[int((alpha / 2) * len(deltas))]
    hi = deltas[min(len(deltas) - 1, int((1 - alpha / 2) * len(deltas)))]
    return Interval(point, lo, hi, len(deltas), (lo > 0) or (hi < 0))


def stratified_paired_bootstrap(strata: dict[str, tuple[list[float], list[float], list[int]]],
                                **kw) -> dict[str, Interval]:
    """Per-domain intervals plus a pooled overall interval.

    The preregistration requires overall AND separate Thai / English / code
    figures.  The overall interval resamples documents across the pooled set, so
    domain composition varies between replicates exactly as it would under
    resampling — it is not an average of the per-domain points.
    """
    out = {name: paired_bootstrap(a, b, y, **kw) for name, (a, b, y) in strata.items()}
    pa, pb, py = [], [], []
    for a, b, y in strata.values():
        pa += a
        pb += b
        py += y
    out["overall"] = paired_bootstrap(pa, pb, py, **kw)
    return out
