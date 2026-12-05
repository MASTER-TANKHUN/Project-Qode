"""Golden vectors for THAI_WIKIPEDIA_TEXT_POLICY_V1.

Frozen expected output. A change to any of these is a change to the Thai
corpus composition and must be ratified as a policy amendment, not merged as a
bug fix.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.thai_wikipedia_text_policy import (  # noqa: E402
    blank_line_policy, to_plain_text)

TH_MITO = "ไมโทคอนเดรีย"
TH_CELL = TH_MITO + "ของเซลล์"
TH_HEAD = "หัวข้อ"
TH_BODY = "เนื้อหา"

GOLDEN: list[tuple[str, str, str]] = [
    # --- templates ---------------------------------------------------------
    ("template dropped whole",
     "A{{cite web|title=T|date=2020}}B", "AB"),
    ("nested template dropped whole",
     "A{{outer|a={{inner|x}}|b=y}}B", "AB"),
    ("template containing a link drops entirely",
     "A{{t|b=[[L|TEXT]]}}B", "AB"),
    ("parser function dropped",
     "A{{#if:cond|then}}B", "AB"),
    ("template argument dropped",
     "A{{{param|default}}}B", "AB"),
    # Declared property: malformed, unclosed wikitext is left as literal text,
    # because MediaWiki renders it literally too -- a reader of the live page
    # sees these characters. Measured residue is ~150 tokens across 42.7 MB.
    ("malformed unclosed template is left literal, as MediaWiki renders it",
     "A{{cite web|title=T\nB", "A{{cite web|title=T\nB"),
    # --- links -------------------------------------------------------------
    ("piped internal link keeps the label",
     "[[%s|%s]]" % (TH_MITO, TH_CELL), TH_CELL),
    ("bare internal link keeps readable target",
     "[[%s]]" % TH_MITO, TH_MITO),
    ("leading colon link keeps readable target",
     "[[:%s]]" % TH_MITO, TH_MITO),
    ("nested link inside a piped label survives",
     "[[A|x ''y'' z]]", "x y z"),
    ("File link dropped whole, caption included",
     "A[[File:x.png|thumb|200px|CAP]]B", "AB"),
    ("Thai file namespace dropped whole",
     "A[[ไฟล์:x.png|thumb|CAP]]B", "AB"),
    ("Category link dropped",
     "A[[Category:BIO]]B", "AB"),
    ("Thai category namespace dropped",
     "A[[หมวดหมู่:BIO]]B", "AB"),
    ("bracketed external link keeps the label only",
     "A[http://e.com LABEL]B", "ALABELB"),
    ("bare external URL dropped",
     "A http://bare.com B", "A  B"),
    # --- formatting --------------------------------------------------------
    ("bold and italic markup removed, text kept",
     "'''bold''' and ''ital''", "bold and ital"),
    ("heading text kept without equals signs",
     "X\n== %s ==\n%s" % (TH_HEAD, TH_BODY), "X\n\n%s\n\n%s" % (TH_HEAD, TH_BODY)),
    ("list markers removed, item text kept",
     "* one\n# two\n: three", "one\n two\n three"),
    ("formatting html keeps visible body",
     "<div><span>%s</span></div>" % TH_BODY, TH_BODY),
    ("br becomes a newline",
     "A<br />B", "A\nB"),
    ("nowiki body is kept as text",
     "<nowiki>A</nowiki>", "A"),
    # --- structural drops --------------------------------------------------
    ("ref node dropped whole",
     "A<ref name=r>CITE</ref>B", "AB"),
    ("self-closing ref dropped",
     "A<ref name=r />B", "AB"),
    ("references block dropped",
     "A<references />B", "AB"),
    ("table dropped whole",
     "A\n{| class=wikitable\n! h\n|-\n| c\n|}\nB", "A\n\nB"),
    ("nested table dropped whole",
     "A\n{|\n|\n{|\n| inner\n|}\n|}\nB", "A\n\nB"),
    ("comment dropped",
     "A<!-- note -->B", "AB"),
    ("horizontal rule dropped",
     "A\n----\nB", "A\n\nB"),
    ("math dropped",
     "A<math>x^2</math>B", "AB"),
    ("gallery dropped whole",
     "A<gallery>\nFile:x.png|c\n</gallery>B", "AB"),
    # --- entities, unicode, mixed script -----------------------------------
    ("named entities decoded",
     "A&amp;B&lt;C", "A&B<C"),
    ("numeric entity decoded",
     "A&#65;B", "AABB".replace("AABB", "AAB")),
    ("nbsp decoded to its character",
     "A&nbsp;B", "A B"),
    ("mixed Thai and English prose preserved",
     "%s uses ATP" % TH_BODY, "%s uses ATP" % TH_BODY),
    ("NFC normalization applied",
     "é", "é"),
    # --- whitespace --------------------------------------------------------
    ("three or more newlines collapse to two",
     "A\n\n\n\n\nB", "A\n\nB"),
    ("trailing spaces before newline removed",
     "A   \nB", "A\nB"),
    ("outer whitespace stripped",
     "  \n A \n  ", "A"),
    ("crlf normalized",
     "A\r\nB\rC", "A\nB\nC"),
    # --- empty results (size neutrality) -----------------------------------
    ("a page that is only structure becomes empty",
     "{{stub}}\n[[Category:X]]\n<ref>r</ref>", ""),
    ("a very short real sentence is KEPT, not size-filtered",
     "{{stub}}%s" % TH_BODY, TH_BODY),
]


def test_golden() -> int:
    failures = []
    for name, src, want in GOLDEN:
        got, _ = to_plain_text(src)
        if got != want:
            failures.append((name, src, want, got))
    for name, src, want, got in failures:
        print("FAIL %-45s\n  in   %r\n  want %r\n  got  %r" % (name, src, want, got))
    print("golden vectors: %d passed, %d failed"
          % (len(GOLDEN) - len(failures), len(failures)))
    return len(failures)


def test_determinism() -> int:
    """Same input, same output, twice; and the transform is idempotent on
    already-clean prose."""
    bad = 0
    for _, src, _ in GOLDEN:
        a, _ = to_plain_text(src)
        b, _ = to_plain_text(src)
        if a != b:
            print("NON-DETERMINISTIC:", repr(src))
            bad += 1
        if blank_line_policy(a) != a:
            print("BLANK-LINE POLICY NOT IDEMPOTENT:", repr(a))
            bad += 1
    print("determinism/idempotence: %s" % ("ok" if not bad else "%d FAILURES" % bad))
    return bad


def test_size_neutrality() -> int:
    """No code path may drop a document for being short."""
    short, _ = to_plain_text("%s" % TH_BODY[:3])
    if not short:
        print("FAIL: short non-empty document was dropped")
        return 1
    print("size neutrality: short non-empty document retained (%d bytes)"
          % len(short.encode("utf-8")))
    return 0


if __name__ == "__main__":
    rc = test_golden() + test_determinism() + test_size_neutrality()
    print("\nRESULT:", "PASS" if rc == 0 else "FAIL (%d)" % rc)
    sys.exit(1 if rc else 0)
