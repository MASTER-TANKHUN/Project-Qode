"""Tests for the Gate-D evaluation machinery.

PIPELINE VALIDATION / NON-AUTHORITATIVE. These exercise the machinery on
synthetic inputs with known answers. No corpus-dependent number here is Gate-D
evidence.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.capability_probes import (fim_split_integrity,  # noqa: E402
                                    identifier_copying, thai_word_integrity,
                                    token_boundaries)
from eval.paired_bootstrap import (bits_per_byte,  # noqa: E402
                                   paired_bootstrap, relative_delta,
                                   stratified_paired_bootstrap)

fails = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global fails
    if not cond:
        fails += 1
        print("FAIL %s %s" % (name, detail))


# ---------------------------------------------------------------- bootstrap
def test_bootstrap() -> None:
    print("-- paired bootstrap --")
    n = 300
    y = [100 + (i % 7) * 50 for i in range(n)]

    # Arm A uniformly 2% better than B on every document: the interval must be
    # tight around -2% and exclude zero.
    b = [1.5 * yi for yi in y]
    a = [0.98 * x for x in b]
    r = paired_bootstrap(a, b, y, replicates=2000, seed=1)
    check("uniform 2% win point", abs(r.point + 2.0) < 1e-9, r.point)
    check("uniform 2% win excludes zero", r.excludes_zero, r.as_dict())
    check("uniform win interval is tight", (r.hi - r.lo) < 0.05, r.as_dict())

    # Identical arms: the point is exactly zero and the interval contains it.
    r0 = paired_bootstrap(b, b, y, replicates=2000, seed=1)
    check("identical arms point zero", abs(r0.point) < 1e-12, r0.point)
    check("identical arms do not exclude zero", not r0.excludes_zero, r0.as_dict())

    # Pure noise with no systematic difference must NOT come out significant.
    import random
    rng = random.Random(7)
    bn = [1.5 * yi for yi in y]
    an = [x * (1.0 + rng.uniform(-0.30, 0.30)) for x in bn]
    rn = paired_bootstrap(an, bn, y, replicates=3000, seed=2)
    check("noise interval contains zero", rn.lo <= 0 <= rn.hi, rn.as_dict())

    # Determinism: same seed, same interval.
    r1 = paired_bootstrap(a, b, y, replicates=500, seed=99)
    r2 = paired_bootstrap(a, b, y, replicates=500, seed=99)
    check("bootstrap is deterministic", r1 == r2)
    r3 = paired_bootstrap(an, bn, y, replicates=500, seed=100)
    check("different seed gives a different draw", r3 != paired_bootstrap(
        an, bn, y, replicates=500, seed=101))

    # BpB is a ratio of sums, not a mean of ratios. One huge document that is
    # much worse must dominate, and a mean-of-ratios would hide it.
    yy = [10, 10, 1_000_000]
    bb = [10.0, 10.0, 1_000_000.0]
    aa = [5.0, 5.0, 2_000_000.0]
    check("ratio of sums dominates", relative_delta(aa, bb, yy) > 50,
          relative_delta(aa, bb, yy))
    check("bpb aggregates correctly",
          abs(bits_per_byte([2.0, 4.0], [1, 3]) - 1.5) < 1e-12)

    # Mismatched arms must be rejected, not silently truncated.
    try:
        paired_bootstrap([1.0], [1.0, 2.0], [1, 2])
        check("mismatched arms rejected", False)
    except ValueError:
        pass

    # Stratified: per-domain plus pooled overall.
    s = stratified_paired_bootstrap(
        {"thai": (a[:100], b[:100], y[:100]),
         "english": (a[100:200], b[100:200], y[100:200]),
         "code": (a[200:], b[200:], y[200:])}, replicates=800, seed=5)
    check("stratified has all four keys",
          set(s) == {"thai", "english", "code", "overall"}, sorted(s))
    check("stratified overall matches pooled point",
          abs(s["overall"].point + 2.0) < 1e-9, s["overall"].point)
    print("   bootstrap checks done")


# ------------------------------------------------------------------- probes
def _by_fixed_width(width: int):
    def enc(text: str) -> list[bytes]:
        data = text.encode("utf-8")
        return [data[i:i + width] for i in range(0, len(data), width)]
    return enc


def test_thai_word_integrity() -> None:
    print("-- thai_word_integrity --")
    # "กิน" + "ข้าว": gold boundary at the byte offset between the two words.
    w1, w2 = "กิน", "ข้าว"
    text = w1 + w2
    cut = len(w1.encode("utf-8"))
    gold = {0, cut, len(text.encode("utf-8"))}

    perfect = [w1.encode("utf-8"), w2.encode("utf-8")]
    r = thai_word_integrity(perfect, gold)
    check("word-aligned tokenizer scores 1.0", r["score"] == 1.0, r)
    check("only interior boundaries counted", r["total"] == 1, r)

    # A tokenizer that cuts mid-word misses the interior boundary entirely.
    blob = text.encode("utf-8")
    bad = [blob[:cut - 1], blob[cut - 1:]]
    rb = thai_word_integrity(bad, gold)
    check("mid-word cut scores 0.0", rb["score"] == 0.0, rb)

    # One token for everything also misses it: no interior boundary exists.
    rw = thai_word_integrity([blob], gold)
    check("whole-string token scores 0.0", rw["score"] == 0.0, rw)

    # Degenerate input must not report a fake perfect score.
    rn = thai_word_integrity([blob], {0, len(blob)})
    check("no interior gold gives score None", rn["score"] is None, rn)
    print("   thai_word_integrity checks done")


def test_identifier_copying() -> None:
    print("-- identifier_copying --")
    ident = "MyVeryLongIdentifierName"
    ctx = [("x = ", ";"), ("def ", "():"), ("  return ", "\n"), ("", "")]

    # A whitespace-splitting tokenizer keeps the identifier intact everywhere
    # EXCEPT where punctuation fuses to it, which is the realistic failure.
    def enc_ws(text: str) -> list[bytes]:
        out, cur = [], b""
        for ch in text.encode("utf-8"):
            b = bytes([ch])
            if b in (b" ", b"\n"):
                if cur:
                    out.append(cur)
                    cur = b""
                out.append(b)
            else:
                cur += b
        if cur:
            out.append(cur)
        return out

    r = identifier_copying(enc_ws, ident, ctx)
    check("punctuation fusion detected as unstable", not r.stable, r.as_dict())
    check("fusion recorded as -1 token count", -1 in r.token_counts, r.token_counts)

    # A tokenizer that always isolates the identifier is stable.
    def enc_ideal(text: str) -> list[bytes]:
        data = text.encode("utf-8")
        i = data.find(ident.encode("utf-8"))
        if i < 0:
            return [data] if data else []
        out = []
        if i:
            out.append(data[:i])
        out.append(data[i:i + len(ident)])
        if data[i + len(ident):]:
            out.append(data[i + len(ident):])
        return out

    ri = identifier_copying(enc_ideal, ident, ctx)
    check("isolating tokenizer is stable", ri.stable, ri.as_dict())
    check("stable means one segmentation", ri.distinct_segmentations == 1,
          ri.as_dict())

    # Fixed-width tokenization re-segments the identifier as context shifts it.
    rf = identifier_copying(_by_fixed_width(5), ident, ctx)
    check("offset-sensitive tokenizer is unstable", not rf.stable, rf.as_dict())
    print("   identifier_copying checks done")


def test_fim() -> None:
    print("-- fim --")
    text = "def add(a, b):\n    return a + b\n"
    data = text.encode("utf-8")
    cut_a, cut_b = 15, 25

    def enc_ws(t: str) -> list[bytes]:
        out, cur = [], b""
        for ch in t.encode("utf-8"):
            b = bytes([ch])
            if b in (b" ", b"\n"):
                if cur:
                    out.append(cur)
                    cur = b""
                out.append(b)
            else:
                cur += b
        if cur:
            out.append(cur)
        return out

    r = fim_split_integrity(enc_ws, text, cut_a, cut_b)
    check("fim parts roundtrip losslessly",
          all(r[p]["roundtrip_lossless"] for p in ("prefix", "middle", "suffix")), r)

    # A byte tokenizer can never be disturbed by a cut: integrity must hold.
    def enc_byte(t: str) -> list[bytes]:
        return [bytes([c]) for c in t.encode("utf-8")]

    rb = fim_split_integrity(enc_byte, text, cut_a, cut_b)
    check("byte tokenizer has perfect fim integrity", rb["fim_integrity"], rb)

    # Cutting mid-token must be reported, not hidden.
    rc = fim_split_integrity(_by_fixed_width(7), text, 3, 10)
    check("mid-token cut flagged", not rc["fim_integrity"], rc)

    # Out-of-range cuts are an error, not a clamp.
    try:
        fim_split_integrity(enc_byte, text, 5, len(data) + 1)
        check("bad cut rejected", False)
    except ValueError:
        pass

    check("token_boundaries includes both ends",
          token_boundaries([b"ab", b"cd"]) == {0, 2, 4})
    print("   fim checks done")




# ------------------------------------------------------ thai boost control
def test_thai_boost_control() -> None:
    from eval.thai_boost_control import (interpret, plan_allocation,
                                         verify_control_validity)
    print("-- thai_boost_control --")
    avail = {"thai": 35_000_000, "english": 35_000_000, "code": 35_000_000}
    base = plan_allocation("bpe_baseline", 30_000_000, avail)
    boost = plan_allocation("bpe_thai_boost", 30_000_000, avail)
    check("boost raises thai bytes",
          boost.per_domain_bytes["thai"] > base.per_domain_bytes["thai"])
    check("totals preserved",
          abs(sum(boost.per_domain_bytes.values()) - 30_000_000) <= 2,
          boost.per_domain_bytes)
    v = verify_control_validity(base, boost)
    check("control is valid", v["valid_control"], v)

    # A reservoir that cannot supply the boost must raise, never silently shrink.
    try:
        plan_allocation("bpe_thai_boost", 30_000_000,
                        {"thai": 1_000_000, "english": 35_000_000,
                         "code": 35_000_000})
        check("insufficient thai supply rejected", False)
    except ValueError:
        pass
    try:
        plan_allocation("bpe_thai_boost_v2", 10, avail)
        check("unregistered allocation rejected", False)
    except KeyError:
        pass

    check("architectural reading", interpret(-2.0, -1.5).startswith("ARCHITECTURAL"))
    check("allocation reading", interpret(-2.0, -0.1).startswith("ALLOCATION"))
    check("no advantage reading", interpret(-0.2, -0.1).startswith("NO THAI"))
    check("anomalous reading", interpret(-0.2, -3.0).startswith("ANOMALOUS"))
    print("   thai_boost_control checks done")


if __name__ == "__main__":
    test_bootstrap()
    test_thai_word_integrity()
    test_identifier_copying()
    test_fim()
    test_thai_boost_control()
    print("\nRESULT: %s (%d failures)" % ("PASS" if not fails else "FAIL", fails))
    sys.exit(1 if fails else 0)
