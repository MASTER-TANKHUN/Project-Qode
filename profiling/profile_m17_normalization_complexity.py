#!/usr/bin/env python3
"""Empirical scaling guard for every M1.7 normalization primitive."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.normalization import normalize_code, normalize_math, normalize_text
from data_pipeline.schema import normalize_for_hash


Case = tuple[str, Callable[[int], str], Callable[[str], object]]


def complexity_cases() -> tuple[Case, ...]:
    return (
        ("text_html_comment_closed", lambda n: "<!--x-->" * (n // 8), normalize_text),
        ("text_html_comment_unterminated", lambda n: "<!--" * (n // 4), normalize_text),
        ("text_html_tag_closed", lambda n: "<a x>" * (n // 5), normalize_text),
        ("text_html_tag_unterminated", lambda n: "<a" * (n // 2), normalize_text),
        ("text_entities", lambda n: "&amp;" * (n // 5), normalize_text),
        ("text_unicode_combining", lambda n: "e\u0301" * (n // 2), normalize_text),
        ("text_line_endings_and_bom", lambda n: "\ufeffx\r\nx\r" * (n // 6), normalize_text),
        ("text_boilerplate_lines", lambda n: ("all rights reserved\n" * (n // 20)), normalize_text),
        ("text_repeated_delimiters", lambda n: "<><!---->\n\n\n" * (n // 12), normalize_text),
        ("math_horizontal_whitespace", lambda n: "x \t\f\v + y\n" * (n // 10), normalize_math),
        ("math_blank_runs", lambda n: "x\n\n\n\n" * (n // 5), normalize_math),
        ("math_general_whitespace", lambda n: " x\t\n\r" * (n // 5), normalize_math),
        ("math_unicode_line_endings", lambda n: "e\u0301\r\n" * (n // 4), normalize_math),
        ("code_line_comments", lambda n: "// comment\n" * (n // 11), normalize_code),
        ("code_hash_comments", lambda n: "# comment\n" * (n // 10), normalize_code),
        ("code_block_comments_closed", lambda n: "/*comment*/" * (n // 11), normalize_code),
        ("code_block_comments_unterminated", lambda n: "/*" * (n // 2), normalize_code),
        ("code_block_openers_no_closer", lambda n: "/*x" * (n // 3), normalize_code),
        ("code_escaped_string", lambda n: '"' + (r"\n\t" * (n // 4)) + '"', normalize_code),
        ("code_unterminated_escaped_string", lambda n: '"' + (r'\"' * (n // 2)), normalize_code),
        ("code_repeated_delimiters", lambda n: "'\"\\" * (n // 3), normalize_code),
        ("code_numeric_literals", lambda n: "0xCAFE 1234 1.25 " * (n // 17), normalize_code),
        ("code_whitespace", lambda n: " \t\n\r" * (n // 4), normalize_code),
        ("code_line_endings_and_bom", lambda n: "\ufeffx\r\nx\r" * (n // 6), normalize_code),
        ("legacy_hash_whitespace", lambda n: " x \t\r\n\n\n" * (n // 8), normalize_for_hash),
        (
            "code_multimegabyte_mixed",
            lambda n: ("def f(x):\n    # c\n    return \"v\\n\" + str(1234)\n" * (n // 51)),
            normalize_code,
        ),
    )


def profile(sizes: tuple[int, ...]) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for name, build, normalize in complexity_cases():
        samples: list[dict[str, object]] = []
        for requested in sizes:
            payload = build(requested)
            started = time.perf_counter()
            normalize(payload)
            elapsed = time.perf_counter() - started
            samples.append({
                "requested_bytes": requested,
                "input_bytes": len(payload.encode("utf-8")),
                "seconds": elapsed,
                "mib_per_second": (len(payload.encode("utf-8")) / (1024 * 1024)) / elapsed,
            })
        ratios = [
            float(samples[index]["seconds"]) / max(float(samples[index - 1]["seconds"]), 1e-9)
            for index in range(1, len(samples))
        ]
        rows.append({"case": name, "samples": samples, "time_ratios": ratios})
    return {"sizes": list(sizes), "cases": rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="262144,1048576,4194304")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = profile(tuple(int(value) for value in args.sizes.split(",")))
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8", newline="\n")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
