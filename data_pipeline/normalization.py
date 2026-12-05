"""Domain-aware, deterministic normalization for M1.7.

Normalization is intentionally split into three profiles.  The training/raw
representation is never replaced by a detector representation: code comments,
string literals, LaTeX symbols, paragraph breaks and HTML provenance can all be
meaningful to a downstream consumer even when they are ignored for dedup.
"""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum

from .schema import content_hash
from .schema_v2 import M17Record


class NormalizationProfile(str, Enum):
    TEXT = "TEXT"
    MATH = "MATH"
    CODE = "CODE"


_BOILERPLATE_LINE = re.compile(
    r"(?i)^\s*(?:cookie policy|accept cookies|enable javascript|all rights reserved)\s*$"
)
_MATH_WS = re.compile(r"[ \t\f\v]+")
_EXCESS_BLANKS = re.compile(r"\n{3,}")
_ALL_WS = re.compile(r"\s+")
_CODE_COMMENT_START = re.compile(r"//|#|/\*")
_CODE_LINE_COMMENT_START = re.compile(r"//|#")
_NUMERIC = re.compile(r"\b(?:0x[0-9A-Fa-f]+|\d+(?:\.\d+)?)\b")


@dataclass(frozen=True)
class NormalizedRepresentations:
    profile: NormalizationProfile
    raw: str
    training: str
    detection: str
    normalized_hash: str


def _hash(value: str) -> str:
    return hashlib.blake2b(value.encode("utf-8"), digest_size=16).hexdigest()


def _strip_html_comments(text: str) -> str:
    """Remove complete HTML comments in one forward pass.

    An unterminated opener is retained, matching the previous regex semantics,
    without retrying a suffix scan at every later ``<!--``.
    """

    parts: list[str] = []
    cursor = 0
    while True:
        start = text.find("<!--", cursor)
        if start < 0:
            parts.append(text[cursor:])
            break
        end = text.find("-->", start + 4)
        if end < 0:
            parts.append(text[cursor:])
            break
        parts.append(text[cursor:start])
        cursor = end + 3
    return "".join(parts)


def _strip_html_tags(text: str) -> str:
    """Replace complete HTML-like tags with spaces in one forward pass."""

    parts: list[str] = []
    cursor = 0
    length = len(text)
    while cursor < length:
        start = text.find("<", cursor)
        if start < 0:
            parts.append(text[cursor:])
            break
        parts.append(text[cursor:start])
        if start + 1 >= length:
            parts.append("<")
            break
        first = text[start + 1]
        excluded = (
            text.startswith("http://", start + 1)
            or text.startswith("https://", start + 1)
            or first == "/"
        )
        if excluded or not ("A" <= first <= "Z" or "a" <= first <= "z"):
            parts.append("<")
            cursor = start + 1
            continue
        end = text.find(">", start + 2)
        if end < 0:
            # With no later closing delimiter, no later candidate can match.
            parts.append(text[start:])
            break
        parts.append(" ")
        cursor = end + 1
    return "".join(parts)


def _quoted_end(text: str, start: int, quote: str) -> int | None:
    """Return the exclusive end of the string beginning at ``start``."""

    length = len(text)
    triple = text.startswith(quote * 3, start)
    cursor = start + (3 if triple else 1)
    while cursor < length:
        ch = text[cursor]
        if ch == "\\":
            cursor += 2
            continue
        if ch != quote:
            cursor += 1
            continue
        if triple:
            if text.startswith(quote * 3, cursor):
                return cursor + 3
            # The legacy triple-string alternative fails at an unescaped lone
            # delimiter, then its single-string alternative consumes the first
            # two delimiters of the opener.
            return start + 2
        return cursor + 1
    if triple:
        # Triple parsing failed; the single-string alternative still matches
        # the first two delimiters of the opener.
        return start + 2
    return None


def _replace_code_strings(text: str) -> str:
    """Replace quoted code strings with a linear deterministic scanner."""

    parts: list[str] = []
    cursor = 0
    length = len(text)
    next_single = text.find("'", cursor)
    next_double = text.find('"', cursor)
    while cursor < length:
        if 0 <= next_single < cursor:
            next_single = text.find("'", cursor)
        if 0 <= next_double < cursor:
            next_double = text.find('"', cursor)
        starts = [value for value in (next_single, next_double) if value >= 0]
        if not starts:
            parts.append(text[cursor:])
            break
        start = min(starts)
        parts.append(text[cursor:start])
        quote = text[start]
        end = _quoted_end(text, start, quote)
        if end is None:
            # No same-quote terminator remains. Every later delimiter of this
            # type was escaped while scanning this candidate and therefore
            # cannot begin a valid match either. Retain it, disable that quote
            # type, and continue only for strings using the other delimiter.
            parts.append(quote)
            if quote == "'":
                next_single = -1
            else:
                next_double = -1
            cursor = start + 1
            continue
        parts.append(" <STRING> ")
        cursor = end
    return "".join(parts)


def _strip_code_comments(text: str) -> str:
    """Replace code comments without retrying unterminated block suffixes."""

    parts: list[str] = []
    cursor = 0
    length = len(text)
    while match := _CODE_COMMENT_START.search(text, cursor):
        start = match.start()
        parts.append(text[cursor:start])
        marker = match.group()
        if marker == "/*":
            end = text.find("*/", match.end())
            if end < 0:
                # Preserve the unmatched opener, then process only line
                # comments in the suffix. No later block opener can match.
                parts.append(text[start:match.end()])
                cursor = match.end()
                while line := _CODE_LINE_COMMENT_START.search(text, cursor):
                    line_start = line.start()
                    parts.extend((text[cursor:line_start], " "))
                    newline = text.find("\n", line_start + len(line.group()))
                    cursor = length if newline < 0 else newline
                parts.append(text[cursor:])
                return "".join(parts)
            parts.append(" ")
            cursor = end + 2
            continue
        parts.append(" ")
        newline = text.find("\n", match.end())
        cursor = length if newline < 0 else newline
    parts.append(text[cursor:])
    return "".join(parts)


def normalize_text(text: str) -> NormalizedRepresentations:
    """Unicode-safe text normalization preserving meaningful paragraphs."""

    raw = text
    value = text.replace("\ufeff", "")
    value = unicodedata.normalize("NFC", value)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = html.unescape(value)
    value = _strip_html_comments(value)
    value = _strip_html_tags(value)
    lines: list[str] = []
    for line in value.split("\n"):
        clean = line.rstrip()
        if _BOILERPLATE_LINE.match(clean):
            continue
        lines.append(clean)
    # Collapse only excessive empty paragraphs; do not whitespace-tokenize.
    detection = _EXCESS_BLANKS.sub("\n\n", "\n".join(lines)).strip()
    training = detection
    return NormalizedRepresentations(NormalizationProfile.TEXT, raw, training, detection, _hash(detection))


def normalize_math(text: str) -> NormalizedRepresentations:
    """Normalize math spacing while retaining equation/operator semantics."""

    raw = text
    value = unicodedata.normalize("NFC", text.replace("\ufeff", ""))
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    # Whitespace around operators is safe for detection, but training keeps
    # paragraph/equation line boundaries and all symbols intact.
    training = "\n".join(_MATH_WS.sub(" ", line).rstrip() for line in value.split("\n"))
    training = _EXCESS_BLANKS.sub("\n\n", training).strip()
    detection = _ALL_WS.sub("", training)
    # Delimiters are semantic in training but should not split exact math
    # duplicates merely because one source used $...$ and another \(...\).
    detection = detection.replace("\\(", "$").replace("\\)", "$")
    return NormalizedRepresentations(NormalizationProfile.MATH, raw, training, detection, _hash(detection))


def _code_detection(text: str) -> str:
    """Build a conservative code detector representation without mutating code."""

    value = _strip_code_comments(text)
    value = _replace_code_strings(value)
    value = _NUMERIC.sub(" <NUMBER> ", value)
    # Preserve identifiers, operators and delimiters; normalize only layout.
    # ``" ".join(value.split())`` is the C fast path for ``_ALL_WS.sub(" ",
    # value).strip()``: ``str.split()`` with no separator splits on runs of
    # ``str.isspace()`` characters and drops leading/trailing runs, and re's
    # ``\s`` agrees with ``str.isspace()`` on every one of the 1,114,112
    # codepoints (asserted by tests/test_normalization_complexity.py). This is
    # the dominant cost of code detection, so the equivalence is pinned rather
    # than assumed.
    return " ".join(value.split())


def normalize_code(text: str) -> NormalizedRepresentations:
    """Normalize line endings/BOM only for training; use a separate detector."""

    raw = text
    training = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    detection = _code_detection(training)
    return NormalizedRepresentations(NormalizationProfile.CODE, raw, training, detection, _hash(detection))


def profile_for_record(record: M17Record) -> NormalizationProfile:
    if record.is_code_like:
        return NormalizationProfile.CODE
    if record.record_type == "math" or record.subdomain in {
        "math", "mathematics", "natural_mathematics", "verified_math_reasoning", "formal_mathematics",
    }:
        return NormalizationProfile.MATH
    # Academic is a broad record type.  Only explicit formal-math metadata
    # opts into symbol-preserving math normalization; ordinary biology,
    # computer-science, and other papers remain TEXT.
    if record.record_type == "academic":
        content_format = str(record.content_format or "").lower()
        if content_format in {"latex", "tex", "mathml"}:
            return NormalizationProfile.MATH
    return NormalizationProfile.TEXT


def normalize_record(record: M17Record, profile: NormalizationProfile | None = None) -> NormalizedRepresentations:
    selected = profile or profile_for_record(record)
    if selected is NormalizationProfile.TEXT:
        result = normalize_text(record.payload)
    elif selected is NormalizationProfile.MATH:
        result = normalize_math(record.payload)
    else:
        result = normalize_code(record.payload)
    record.normalized_hash = result.normalized_hash
    if record.content_hash is None:
        # Raw hash deliberately remains raw and is separate from normalized hash.
        record.content_hash = content_hash(result.raw, normalized=False)
    record.extra["normalization_profile"] = selected.value
    record.extra["detection_representation"] = result.detection
    return result


__all__ = [
    "NormalizationProfile",
    "NormalizedRepresentations",
    "normalize_code",
    "normalize_math",
    "normalize_record",
    "normalize_text",
    "profile_for_record",
]
