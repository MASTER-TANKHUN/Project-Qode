"""THAI_WIKIPEDIA_TEXT_POLICY_V1 — deterministic wikitext to plain Thai prose.

Objective: remove MediaWiki structural syntax while preserving human-visible
prose deterministically, so a bits-per-byte comparison on the Thai stratum
measures Thai natural language rather than MediaWiki boilerplate.

Principles, in priority order:

    REMOVE STRUCTURE       templates, tables, refs, media and category links
                           are structure, not prose, and leave as whole nodes
    PRESERVE VISIBLE PROSE what a reader sees on the rendered page survives,
                           including link labels and formatted text
    FAIL CONSERVATIVELY    an unrecognised HTML tag keeps its visible body and
                           is counted for audit, rather than silently deleting
                           text this policy did not anticipate

Structure is identified by PARSING, not by regular expressions.  Nested
wikitext defeats regexes: `{{t|a={{n|x}}|b=[[l|t]]}}` is one template
containing a template and a link, and `\\{\\{.*?\\}\\}` truncates it at the first
`}}`.  This module walks the node tree produced by `mwparserfromhell`, whose
parser resolves lists, tables, refs and parser functions structurally.

Parser identity is pinned by `policy_identity()` and recorded in every receipt.

Size neutrality is preserved.  There is NO minimum-document-size rule.  A
document that becomes empty carries no training content and is recorded as
empty; a document that retains 15 bytes of real Thai prose is kept.  Length is
never an admission criterion (SIZE_NEUTRAL_V1).
"""
from __future__ import annotations

import hashlib
import unicodedata
from collections import Counter
from pathlib import Path

import mwparserfromhell
from mwparserfromhell.nodes import (Argument, Comment, ExternalLink, Heading,
                                    HTMLEntity, Tag, Template, Text, Wikilink)

POLICY_VERSION = "THAI_WIKIPEDIA_TEXT_POLICY_V1"
BLANK_LINE_POLICY = "BLANK_LINE_POLICY_V1"
PARSER_LIBRARY = "mwparserfromhell"

# Link namespace prefixes whose whole node is structure, not prose.
DROP_LINK_PREFIXES = frozenset({
    "file", "image", "media",
    "category",
    # Thai Wikipedia namespace aliases
    "ไฟล์",              # file
    "ภาพ",                     # image
    "สื่อ",              # media
    "หมวดหมู่",  # category
})

# Tags whose entire node is structure: contents are dropped with the tag.
DROP_TAG_CONTENTS = frozenset({
    "ref", "references", "reflist",
    "table",
    "gallery", "imagemap", "timeline", "graph", "maplink", "mapframe",
    "math", "chem", "ce",
    "syntaxhighlight", "source", "score",
    "templatestyles", "indicator", "inputbox",
    "noinclude", "includeonly", "onlyinclude",
    "hr",
})

# Tags that are formatting or layout: the tag disappears, the body survives.
KEEP_TAG_CONTENTS = frozenset({
    "b", "i", "u", "s", "strike", "del", "ins", "em", "strong",
    "small", "big", "sub", "sup", "font", "tt", "var", "kbd", "samp",
    "code", "pre", "nowiki", "poem", "q", "cite", "abbr", "bdi", "mark",
    "span", "div", "p", "center", "blockquote", "section",
    "ul", "ol", "li", "dl", "dt", "dd",
    "tr", "td", "th", "caption", "tbody", "thead", "tfoot",
    "ruby", "rt", "rb", "data", "time", "wbr",
})

# Tags that render as a line break.
BREAK_TAGS = frozenset({"br"})


def _link_prefix(title: str) -> str:
    t = title.strip().lstrip(":").strip()
    if ":" not in t:
        return ""
    return t.split(":", 1)[0].strip().lower()


def _link_display(title: str) -> str:
    """Readable text for a bare [[target]] link: strip a leading ':' only."""
    return title.strip().lstrip(":").strip()


class _Renderer:
    def __init__(self) -> None:
        self.unknown_tags: Counter[str] = Counter()

    def render(self, code) -> str:
        if code is None:
            return ""
        return "".join(self.node(n) for n in code.nodes)

    def node(self, n) -> str:
        if isinstance(n, Text):
            return str(n)
        if isinstance(n, Comment):
            return ""
        if isinstance(n, (Template, Argument)):
            # Templates and parser functions drop as WHOLE nodes.  Flattening
            # their parameters is what turns a corpus into template vocabulary.
            return ""
        if isinstance(n, HTMLEntity):
            try:
                return n.normalize()
            except ValueError:
                return ""
        if isinstance(n, Heading):
            return "\n" + self.render(n.title).strip() + "\n"
        if isinstance(n, Wikilink):
            if _link_prefix(str(n.title)) in DROP_LINK_PREFIXES:
                return ""
            if n.text is not None:
                return self.render(n.text)
            return _link_display(str(n.title))
        if isinstance(n, ExternalLink):
            if n.brackets and n.title is not None:
                return self.render(n.title)
            return ""  # bare URL is not prose
        if isinstance(n, Tag):
            name = str(n.tag).strip().lower()
            if name in BREAK_TAGS:
                return "\n"
            if name in DROP_TAG_CONTENTS:
                return ""
            if name in KEEP_TAG_CONTENTS:
                return self.render(n.contents)
            self.unknown_tags[name] += 1
            return self.render(n.contents)  # fail conservatively: keep prose
        return ""


def blank_line_policy(text: str) -> str:
    """BLANK_LINE_POLICY_V1 — the exact transform of pq26_pool_build.norm,
    plus the frozen read contract's NFC and trailing-space rules.

        pq26_pool_build.norm:
            re.sub(r"\\n{3,}", "\\n\\n", t.replace("\\r\\n","\\n").replace("\\r","\\n")).strip()
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFC", text)
    text = "\n".join(line.rstrip(" \t") for line in text.split("\n"))
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()


def to_plain_text(wikitext: str) -> tuple[str, Counter]:
    """Apply THAI_WIKIPEDIA_TEXT_POLICY_V1.  Returns (text, unknown_tag_counts)."""
    code = mwparserfromhell.parse(wikitext)
    r = _Renderer()
    return blank_line_policy(r.render(code)), r.unknown_tags


def policy_identity() -> dict:
    src = Path(__file__).read_bytes()
    return {
        "policy_version": POLICY_VERSION,
        "blank_line_policy": BLANK_LINE_POLICY,
        "blank_line_transform": "CRLF/CR -> LF; NFC; strip trailing spaces before LF; runs of >=3 LF -> exactly 2 LF; strip outer whitespace",
        "parser_library": PARSER_LIBRARY,
        "parser_library_version": mwparserfromhell.__version__,
        "policy_source_sha256": hashlib.sha256(src).hexdigest(),
        "size_neutral": "SIZE_NEUTRAL_V1 preserved; no minimum-document-size rule",
    }
