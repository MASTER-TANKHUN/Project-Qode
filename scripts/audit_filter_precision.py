"""Precision diagnostics for individual filter predicates.

The sampled audit (`data_pipeline/audit.py`) shows *what* a filter rejected. It
does not say whether the filter was right. For four categories the samples
looked wrong enough to be worth a direct test, and each test here is a
**measurement over the rejected population**, not a threshold change:

* `pii:credit_card` -- the pattern accepts any 16-digit run with a plausible
  prefix and never checks the Luhn digit. Measure how many matches are actually
  Luhn-valid.
* `minified` -- the name rule fires on any path containing ".min.". Measure how
  often that hits a file which is not JS/CSS (an R doc page for `which.min` is
  not a minified asset).
* `non_ascii_heavy` -- measure whether the rejected files contain replacement
  characters (real decode damage) or clean non-Latin script (a language policy
  wearing an encoding filter's name).
* `low_alnum` -- measure how much of the file is comment/box-drawing decoration,
  which is what pushes hand-written C below the alphanumeric floor.

Nothing here modifies the pipeline. Running it does not change any number in
`real_corpus_recon_*.json`.

    python scripts/audit_filter_precision.py --tag shard0
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.filters import FilterConfig, PII_PATTERNS, apply_filters
from data_pipeline.hf_source import HFParquetSource, IngestLimits

CC_RE = dict(PII_PATTERNS)["credit_card"]
DIGITS = re.compile(r"\d")


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in DIGITS.findall(number)]
    if len(digits) < 13:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def script_of(ch: str) -> str:
    o = ord(ch)
    if o < 128:
        return "ascii"
    if ch == "�":
        return "replacement_char"
    if 0x0E00 <= o <= 0x0E7F:
        return "thai"
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
        return "han"
    if 0x3040 <= o <= 0x30FF:
        return "kana"
    if 0xAC00 <= o <= 0xD7AF:
        return "hangul"
    if 0x0400 <= o <= 0x04FF:
        return "cyrillic"
    if 0x0600 <= o <= 0x06FF:
        return "arabic"
    if 0x2500 <= o <= 0x257F:
        return "box_drawing"
    cat = unicodedata.category(ch)
    if cat.startswith("L"):
        return "other_letter"
    return "other_symbol"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="codeparrot/github-code")
    ap.add_argument(
        "--revision", default="b5661e6b17396364b2bcf8e68977b0d28e1ebd19"
    )
    ap.add_argument("--shard", action="append", default=None)
    ap.add_argument("--max-bytes", type=int, default=1_200_000_000)
    ap.add_argument("--max-records", type=int, default=200_000)
    ap.add_argument("--tag", default="shard0")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    shards = args.shard or ["data/train-00000-of-01126.parquet"]
    source = HFParquetSource(
        dataset=args.dataset,
        limits=IngestLimits(
            max_bytes=args.max_bytes,
            max_records=args.max_records,
            max_shards=len(shards),
        ),
        revision=args.revision,
        shard_files=shards,
    )

    cfg = FilterConfig()
    cc = {"files": 0, "luhn_valid_files": 0, "matches": 0, "luhn_valid_matches": 0}
    minified = {
        "files": 0, "by_extension": Counter(), "name_rule_non_js_css": 0,
        "fired_by_name_rule": 0, "fired_by_line_length_rule": 0,
    }
    nonascii = {"files": 0, "dominant_script": Counter(), "with_replacement_char": 0}
    lowalnum = {"files": 0, "comment_or_decoration_heavy": 0, "mean_alnum": 0.0}
    # Corpus-wide, not per-rejection. CodeParrot's documented preprocessing
    # dropped files containing lines over 1000 characters, and our minified
    # content rule requires longest > 1000 -- so that rule may be structurally
    # unable to fire on this source. Measure rather than assume.
    line_len = {"files": 0, "max_over_1000": 0, "max_over_500": 0, "observed_max": 0}
    seen = 0

    for rec in source.records():
        seen += 1
        reason = apply_filters(rec, cfg)

        longest = max((len(ln) for ln in rec.content.split("\n")), default=0)
        line_len["files"] += 1
        line_len["observed_max"] = max(line_len["observed_max"], longest)
        if longest > 1000:
            line_len["max_over_1000"] += 1
        if longest > 500:
            line_len["max_over_500"] += 1

        if reason is None:
            continue
        text = rec.content

        if reason == "pii:credit_card":
            cc["files"] += 1

            hits = [m.group(0) for m in CC_RE.finditer(text)]
            cc["matches"] += len(hits)
            valid = [h for h in hits if luhn_ok(h)]
            cc["luhn_valid_matches"] += len(valid)
            if valid:
                cc["luhn_valid_files"] += 1

        elif reason == "minified":
            minified["files"] += 1
            name = rec.file_path.rsplit("/", 1)[-1].lower()
            ext = "." + name.rsplit(".", 1)[-1] if "." in name else "(none)"
            minified["by_extension"][ext] += 1
            by_name = ".min." in name or name.endswith(
                (".min.js", ".min.css", ".bundle.js")
            )
            if by_name:
                minified["fired_by_name_rule"] += 1
            else:
                minified["fired_by_line_length_rule"] += 1
            if ".min." in name and ext not in (".js", ".css"):
                minified["name_rule_non_js_css"] += 1

        elif reason == "non_ascii_heavy":
            nonascii["files"] += 1
            counts = Counter(script_of(c) for c in text if ord(c) > 127)
            if counts:
                nonascii["dominant_script"][counts.most_common(1)[0][0]] += 1
            if "�" in text:
                nonascii["with_replacement_char"] += 1

        elif reason == "low_alnum":
            lowalnum["files"] += 1
            n = len(text) or 1
            lowalnum["mean_alnum"] += sum(1 for c in text if c.isalnum()) / n
            deco = sum(1 for c in text if c in "*#/-=_|+~<>")
            if deco / n > 0.10:
                lowalnum["comment_or_decoration_heavy"] += 1

    if lowalnum["files"]:
        lowalnum["mean_alnum"] = round(lowalnum["mean_alnum"] / lowalnum["files"], 3)

    report = {
        "dataset": f"{args.dataset}@{args.revision[:8]}",
        "shards": shards,
        "files_scanned": seen,
        "credit_card": {
            **cc,
            "luhn_valid_file_fraction": (
                round(cc["luhn_valid_files"] / cc["files"], 4) if cc["files"] else None
            ),
            "note": "the shipped pattern does not check Luhn; files without any "
            "Luhn-valid match are almost certainly false positives",
        },
        "minified": {
            "files": minified["files"],
            "by_extension": dict(minified["by_extension"].most_common()),
            "name_rule_non_js_css": minified["name_rule_non_js_css"],
            "fired_by_name_rule": minified["fired_by_name_rule"],
            "fired_by_line_length_rule": minified["fired_by_line_length_rule"],
            "note": "'.min.' anywhere in the filename also matches files named "
            "after functions such as which.min",
        },
        "line_length_corpus_wide": {
            **line_len,
            "note": "CodeParrot dropped files with lines over 1000 characters "
            "before publishing. If max_over_1000 is 0, our minified content "
            "rule (longest > 1000 AND mean > 200) cannot fire on this source "
            "and is therefore UNTESTED here, not validated.",
        },
        "non_ascii_heavy": {
            "files": nonascii["files"],
            "dominant_script": dict(nonascii["dominant_script"].most_common()),
            "with_replacement_char": nonascii["with_replacement_char"],
            "note": "files without a replacement character are clean non-Latin "
            "text, not decode damage",
        },
        "low_alnum": lowalnum,
    }

    out = Path(args.out) / f"real_corpus_filter_precision_{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[precision] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
