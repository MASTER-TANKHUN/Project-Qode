"""§6 capability probe scoring — tokenizer-level metrics.

Three of the eight §6 probes are implementable against a tokenizer alone, with
no trained language model.  Those are implemented here, because they are the
ones that gate the interpretation of a BpB win:

    thai_word_integrity   fraction of gold word boundaries that fall on token
                          boundaries.  Pure tokenizer property.
    identifier_copying    whether a long identifier survives tokenization as a
                          reusable unit, measured as segmentation stability
                          across contexts.  Pure tokenizer property.
    fim                   whether FIM_PREFIX / FIM_SUFFIX / FIM_MIDDLE splits
                          leave the surrounding text's tokenization intact.

The remaining five (`thai_understanding`, `code_completion`, `numbers`,
`rare_names`, `mixed_comments`) require a trained LM and are not implementable
before Gate D training; they are named here so the gap is explicit rather than
silently missing.

The preregistration singles out `identifier_copying` and `thai_word_integrity`:
"If PQ wins on BpB but loses both of these, the BpB win is suspect."  So these
two are not decoration — they are the falsifier for the headline claim.

A tokenizer is any object with `encode(str) -> list[int]` and
`decode(list[int]) -> str`, plus an `id_to_bytes(int) -> bytes` mapping used to
recover token boundaries.  A `SpanTokenizer` protocol adapter is provided for
tokenizers that can report offsets directly.
"""
from __future__ import annotations

from dataclasses import dataclass


def token_boundaries(pieces: list[bytes]) -> set[int]:
    """Byte offsets at which tokens begin or end, including 0 and the end."""
    out, pos = {0}, 0
    for p in pieces:
        pos += len(p)
        out.add(pos)
    return out


# --------------------------------------------------------------------------
# thai_word_integrity
# --------------------------------------------------------------------------

def thai_word_integrity(pieces: list[bytes], gold_boundaries: set[int]) -> dict:
    """Fraction of gold word boundaries that coincide with token boundaries.

    Thai is unspaced, so a tokenizer is free to cut mid-word.  A cut inside a
    word forces the model to reassemble the word from fragments that carry no
    independent meaning, which is exactly the failure PQ's atom floor is meant
    to prevent.

    Only INTERIOR gold boundaries are scored.  Offset 0 and the final offset are
    boundaries for every tokenizer trivially, so counting them inflates the
    score toward 1.0 on short strings and hides real differences.
    """
    tok = token_boundaries(pieces)
    total_len = sum(len(p) for p in pieces)
    interior = {b for b in gold_boundaries if 0 < b < total_len}
    if not interior:
        return {"respected": 0, "total": 0, "score": None}
    hit = len(interior & tok)
    return {"respected": hit, "total": len(interior),
            "score": hit / len(interior)}


# --------------------------------------------------------------------------
# identifier_copying
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CopyResult:
    identifier: str
    contexts: int
    distinct_segmentations: int
    stable: bool
    token_counts: list[int]

    def as_dict(self) -> dict:
        return {"identifier": self.identifier, "contexts": self.contexts,
                "distinct_segmentations": self.distinct_segmentations,
                "stable": self.stable, "token_counts": self.token_counts}


def identifier_copying(encode_pieces, identifier: str,
                       contexts: list[tuple[str, str]]) -> CopyResult:
    """Does one identifier tokenize the same way everywhere it appears?

    An identifier the model must copy verbatim after a single exposure is only
    copyable if the token sequence it produced on first sight is the sequence it
    produces on second sight.  If the surrounding bytes change its segmentation,
    the model has to learn every variant separately, and one exposure teaches it
    none of the others.

    `encode_pieces(text) -> list[bytes]`.  Each context is a (prefix, suffix)
    pair; the identifier's own segmentation is recovered by locating it inside
    the encoded stream by byte offset, so this measures the identifier's
    segmentation and not the context's.
    """
    seen, counts = set(), []
    ident = identifier.encode("utf-8")
    for prefix, suffix in contexts:
        text = prefix + identifier + suffix
        pieces = encode_pieces(text)
        start = len(prefix.encode("utf-8"))
        end = start + len(ident)
        bounds = token_boundaries(pieces)
        if start not in bounds or end not in bounds:
            # The identifier was fused with neighbouring bytes: it has no
            # segmentation of its own here, which is itself a copy failure.
            seen.add(("FUSED", prefix[-1:] if prefix else "", suffix[:1]))
            counts.append(-1)
            continue
        inner, pos = [], 0
        for p in pieces:
            if start <= pos < end:
                inner.append(bytes(p))
            pos += len(p)
        seen.add(tuple(inner))
        counts.append(len(inner))
    return CopyResult(identifier, len(contexts), len(seen),
                      len(seen) == 1 and -1 not in counts, counts)


# --------------------------------------------------------------------------
# fim
# --------------------------------------------------------------------------

FIM_PREFIX = "<|fim_prefix|>"
FIM_SUFFIX = "<|fim_suffix|>"
FIM_MIDDLE = "<|fim_middle|>"


def fim_split_integrity(encode_pieces, text: str, cut_a: int, cut_b: int) -> dict:
    """Does splitting text for FIM disturb the tokenization of the parts kept?

    In FIM the model sees prefix and suffix and must produce the middle.  If
    cutting at `cut_a` re-segments the bytes BEFORE the cut, then the prefix the
    model sees at inference is tokenized differently from the same bytes seen
    during training, and the probe measures re-segmentation noise instead of
    infilling ability.

    Cuts are byte offsets into the UTF-8 encoding.  Returns per-part alignment
    and an overall verdict.
    """
    data = text.encode("utf-8")
    if not (0 <= cut_a <= cut_b <= len(data)):
        raise ValueError("cuts must satisfy 0 <= cut_a <= cut_b <= len(bytes)")
    whole = token_boundaries(encode_pieces(text))

    parts = {
        "prefix": data[:cut_a],
        "middle": data[cut_a:cut_b],
        "suffix": data[cut_b:],
    }
    out, aligned_all = {}, True
    for name, blob in parts.items():
        piece_text = blob.decode("utf-8", errors="strict")
        pieces = encode_pieces(piece_text)
        rebuilt = b"".join(pieces)
        lossless = rebuilt == blob
        offset = {"prefix": 0, "middle": cut_a, "suffix": cut_b}[name]
        shifted = {b + offset for b in token_boundaries(pieces)}
        aligned = shifted <= whole
        aligned_all &= aligned and lossless
        out[name] = {"bytes": len(blob), "tokens": len(pieces),
                     "roundtrip_lossless": lossless,
                     "boundaries_align_with_whole": aligned}
    out["cut_a_is_token_boundary"] = cut_a in whole
    out["cut_b_is_token_boundary"] = cut_b in whole
    out["fim_integrity"] = bool(aligned_all and cut_a in whole and cut_b in whole)
    return out


NOT_IMPLEMENTABLE_WITHOUT_LM = (
    "thai_understanding", "code_completion", "numbers",
    "rare_names", "mixed_comments",
)
