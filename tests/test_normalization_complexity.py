"""Pathological complexity regressions for shared M1.7 normalization."""

from __future__ import annotations

import itertools
import re
import unittest

from data_pipeline.normalization import (
    _NUMERIC,
    _code_detection,
    _replace_code_strings,
    _strip_code_comments,
    _strip_html_comments,
    _strip_html_tags,
)
from profiling.profile_m17_normalization_complexity import profile


class NormalizationComplexityTests(unittest.TestCase):
    def test_code_detection_layout_collapse_matches_the_regex_definition(self) -> None:
        """``" ".join(s.split())`` must equal ``re.sub(r"\\s+", " ", s).strip()``.

        ``_code_detection`` uses the split/join fast path because the regex
        substitution was ~36% of heavy-builder feature extraction. The two agree
        only because re's ``\\s`` and ``str.isspace()`` classify every codepoint
        identically, so that is asserted exhaustively rather than assumed.
        """

        whitespace = re.compile(r"\s")
        mismatched = [
            codepoint for codepoint in range(0x110000)
            if (whitespace.fullmatch(chr(codepoint)) is not None)
            != chr(codepoint).isspace()
        ]
        self.assertEqual(mismatched, [])

        collapse = re.compile(r"\s+")

        def reference(text: str) -> str:
            value = _strip_code_comments(text)
            value = _replace_code_strings(value)
            value = _NUMERIC.sub(" <NUMBER> ", value)
            return collapse.sub(" ", value).strip()

        for length in range(6):
            for chars in itertools.product(" \t\n/*'1a", repeat=length):
                payload = "".join(chars)
                self.assertEqual(_code_detection(payload), reference(payload), payload)

        for payload in (
            "", "   ", "  x　y", "a\x1cb", "\v\f1.5\r\nz",
            "0xFF    42", " x", "\N{MONGOLIAN VOWEL SEPARATOR}q",
        ):
            self.assertEqual(_code_detection(payload), reference(payload), repr(payload))

    def test_linear_scanners_preserve_previous_regex_semantics(self) -> None:
        string_pattern = re.compile(
            r"(?s)(?:'''(?>\\.|[^'\\])*'''|\"\"\"(?>\\.|[^\"\\])*\"\"\"|"
            r"'(?>\\.|[^'\\])*'|\"(?>\\.|[^\"\\])*\")"
        )
        for length in range(8):
            for chars in itertools.product("'\"\\ab", repeat=length):
                payload = "".join(chars)
                self.assertEqual(
                    _replace_code_strings(payload),
                    string_pattern.sub(" <STRING> ", payload),
                )

        comment_pattern = re.compile(r"<!--.*?-->", re.DOTALL)
        tag_pattern = re.compile(r"<(?!(?:https?://|/))[A-Za-z][^>]*>", re.DOTALL)
        for length in range(6):
            for chars in itertools.product("<!->a/", repeat=length):
                payload = "".join(chars)
                self.assertEqual(_strip_html_comments(payload), comment_pattern.sub("", payload))
                self.assertEqual(_strip_html_tags(payload), tag_pattern.sub(" ", payload))

        code_comment_pattern = re.compile(r"(?m)//[^\n]*|#[^\n]*|/\*.*?\*/", re.DOTALL)
        for length in range(7):
            for chars in itertools.product("/*#\na", repeat=length):
                payload = "".join(chars)
                self.assertEqual(
                    _strip_code_comments(payload),
                    code_comment_pattern.sub(" ", payload),
                )

    def test_all_normalization_primitives_scale_near_linearly(self) -> None:
        result = profile((64 * 1024, 256 * 1024, 1024 * 1024))
        for row in result["cases"]:
            samples = row["samples"]
            # Input grows 4x. A generous 8x ceiling tolerates noisy CI while
            # rejecting the ~16x signature of quadratic retry scans.
            self.assertLessEqual(
                samples[-1]["seconds"],
                max(0.35, samples[-2]["seconds"] * 8.0),
                row["case"],
            )
            self.assertLess(samples[-1]["seconds"], 3.0, row["case"])

    def test_multi_megabyte_adversarial_records_remain_bounded(self) -> None:
        result = profile((2 * 1024 * 1024,))
        for row in result["cases"]:
            sample = row["samples"][0]
            self.assertLess(sample["seconds"], 5.0, row["case"])


if __name__ == "__main__":
    unittest.main()
