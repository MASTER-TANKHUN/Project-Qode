"""Data-quality and tokenizer-efficiency reporting.

The governing rule, from the M1 brief and from the project's own history with
contaminated benchmarks: **never fabricate an unavailable statistic.** Every
figure is tagged MEASURED or NOT MEASURED, and the Markdown rendering keeps that
tag visible so a reader cannot mistake an absent check for a passed one.
"""

from __future__ import annotations

import json
import platform
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .language import CONFIG_LANGUAGES, DOC_LANGUAGES
from .pipeline import PipelineResult
from .schema import DataRecord
from .split import split_quality_warnings

NOT_MEASURED = "NOT MEASURED"


def _distribution(records: Iterable[DataRecord], key) -> dict[str, int]:
    counter: Counter = Counter()
    for record in records:
        value = key(record)
        counter[str(value) if value is not None else "unknown"] += 1
    return dict(counter.most_common())


def _bytes_by(records: Iterable[DataRecord], key) -> dict[str, int]:
    counter: Counter = Counter()
    for record in records:
        value = key(record)
        counter[str(value) if value is not None else "unknown"] += record.n_bytes
    return dict(counter.most_common())


# --------------------------------------------------------------------------
# tokenizer efficiency
# --------------------------------------------------------------------------


@dataclass
class TokenizerEfficiency:
    documents: int
    tokens: int
    bytes_: int
    chars: int
    lines: int
    by_language: dict[str, dict[str, float]]

    @property
    def tokens_per_byte(self) -> float:
        return self.tokens / self.bytes_ if self.bytes_ else 0.0

    @property
    def bytes_per_token(self) -> float:
        return self.bytes_ / self.tokens if self.tokens else 0.0

    @property
    def tokens_per_char(self) -> float:
        return self.tokens / self.chars if self.chars else 0.0

    @property
    def tokens_per_line(self) -> float:
        return self.tokens / self.lines if self.lines else 0.0

    def to_dict(self) -> dict:
        return {
            "status": "MEASURED",
            "documents": self.documents,
            "tokens": self.tokens,
            "bytes": self.bytes_,
            "chars": self.chars,
            "lines": self.lines,
            "tokens_per_byte": round(self.tokens_per_byte, 5),
            "bytes_per_token": round(self.bytes_per_token, 4),
            "tokens_per_char": round(self.tokens_per_char, 5),
            "tokens_per_line": round(self.tokens_per_line, 4),
            "by_language": self.by_language,
        }


def measure_tokenizer_efficiency(
    records: Sequence[DataRecord], tokenizer
) -> TokenizerEfficiency:
    total_tokens = total_bytes = total_chars = total_lines = 0
    per_lang: dict[str, dict[str, float]] = {}

    for record in records:
        ids = tokenizer.encode(record.content, add_special_tokens=False).ids
        n_tok = len(ids)
        n_bytes = record.n_bytes
        n_chars = len(record.content)
        n_lines = record.n_lines

        total_tokens += n_tok
        total_bytes += n_bytes
        total_chars += n_chars
        total_lines += n_lines

        lang = record.language or "unknown"
        bucket = per_lang.setdefault(
            lang, {"documents": 0, "tokens": 0, "bytes": 0, "chars": 0, "lines": 0}
        )
        bucket["documents"] += 1
        bucket["tokens"] += n_tok
        bucket["bytes"] += n_bytes
        bucket["chars"] += n_chars
        bucket["lines"] += n_lines

    for bucket in per_lang.values():
        bucket["tokens_per_byte"] = (
            round(bucket["tokens"] / bucket["bytes"], 5) if bucket["bytes"] else 0.0
        )
        bucket["bytes_per_token"] = (
            round(bucket["bytes"] / bucket["tokens"], 4) if bucket["tokens"] else 0.0
        )
        bucket["tokens_per_line"] = (
            round(bucket["tokens"] / bucket["lines"], 4) if bucket["lines"] else 0.0
        )

    return TokenizerEfficiency(
        documents=len(records),
        tokens=total_tokens,
        bytes_=total_bytes,
        chars=total_chars,
        lines=total_lines,
        by_language=dict(sorted(per_lang.items())),
    )


# --------------------------------------------------------------------------
# full report
# --------------------------------------------------------------------------


def build_report(
    result: PipelineResult,
    tokenizer=None,
    tokenizer_efficiency: TokenizerEfficiency | None = None,
    corpus_label: str = "unspecified",
    extra: dict[str, Any] | None = None,
) -> dict:
    accepted = result.accepted
    all_records = result.records

    repositories = {r.repository_id for r in all_records}

    report: dict[str, Any] = {
        "report_version": "1.0.0",
        "corpus_label": corpus_label,
        "environment": {
            "python": sys.version.split()[0],
            "platform": f"{platform.system()} {platform.release()}",
        },
        "config": result.config.to_dict(),
        "corpus": {
            "status": "MEASURED",
            "source_repositories": len(repositories),
            "files_seen": len(all_records),
            "files_accepted": len(accepted),
            "files_rejected": len(all_records) - len(accepted),
            "bytes_before_filtering": result.filter_stats.bytes_seen,
            "bytes_after_filtering": sum(r.n_bytes for r in accepted),
        },
        "filtering": {"status": "MEASURED", **result.filter_stats.to_dict()},
        "deduplication": {"status": "MEASURED", **result.dedup_stats.to_dict()},
        "split": {
            "status": "MEASURED",
            **result.split_stats.to_dict(),
            "warnings": split_quality_warnings(result.split_stats, result.config.split),
        },
        "distributions": {
            "status": "MEASURED",
            "source": _distribution(all_records, lambda r: r.source),
            "language_all": _distribution(all_records, lambda r: r.language),
            "language_accepted": _distribution(accepted, lambda r: r.language),
            "license_all": _distribution(all_records, lambda r: r.license),
            "source_type_accepted": _distribution(accepted, lambda r: r.source_type),
            "bytes_by_language_accepted": _bytes_by(accepted, lambda r: r.language),
        },
        "benchmark_overlap": result.exclusions.to_dict(),
    }

    # §13.1 mixture, computed from what was actually accepted.
    total_bytes = sum(r.n_bytes for r in accepted) or 1
    mixture: Counter = Counter()
    for record in accepted:
        if record.language in DOC_LANGUAGES:
            bucket = "docs"
        elif record.source_type == "tests":
            bucket = "tests"
        elif record.language in CONFIG_LANGUAGES:
            bucket = "config"
        elif record.source_type == "code":
            bucket = "code"
        else:
            bucket = record.source_type
        mixture[bucket] += record.n_bytes
    report["mixture_by_bytes"] = {
        "status": "MEASURED",
        "fractions": {k: round(v / total_bytes, 4) for k, v in mixture.most_common()},
        "target_reference": "master plan §13.1",
    }

    if tokenizer_efficiency is None and tokenizer is not None:
        tokenizer_efficiency = measure_tokenizer_efficiency(accepted, tokenizer)

    if tokenizer_efficiency is not None:
        eff = tokenizer_efficiency.to_dict()
        if tokenizer is not None:
            actual = tokenizer.get_vocab_size()
            configured = (extra or {}).get("tokenizer_config", {}).get("vocab_size")
            if configured and actual < configured:
                eff["vocab_size_actual"] = actual
                eff["vocab_size_configured"] = configured
                eff["caveat"] = (
                    f"The corpus yielded only {actual} merges against a configured "
                    f"{configured}. Vocabulary is corpus-limited, so these efficiency "
                    "figures describe this tokenizer only and do not predict a full "
                    f"{configured}-token tokenizer trained on a real corpus."
                )
        report["tokenizer_efficiency"] = eff
        report["estimated_tokens"] = {
            "status": "MEASURED",
            "accepted_corpus_tokens": tokenizer_efficiency.tokens,
            "method": "exact tokenization of the accepted corpus",
        }
    else:
        report["tokenizer_efficiency"] = {
            "status": NOT_MEASURED,
            "note": "No tokenizer supplied to the report builder.",
        }
        report["estimated_tokens"] = {
            "status": NOT_MEASURED,
            "note": "Requires a trained tokenizer.",
        }

    # Explicitly enumerate what this phase does not know, so the gaps are part
    # of the artifact rather than something a reader has to infer.
    report["not_measured"] = {
        "execution_available": "No sandbox execution was run; the field is None for every record.",
        "quality_score": "No learned or heuristic quality model is applied in M1.",
        "commit_or_time": "Local-directory ingestion carries no VCS metadata.",
        "time_based_holdout": "Interface exists (SplitConfig.time_cutoff); unused without commit dates.",
        "tokenizer_comparison": "No reference-tokenizer baseline was run; no efficiency claim is made relative to any other tokenizer.",
        "real_corpus_scale": "All figures are from the tiny validation corpus unless corpus_label says otherwise.",
    }

    if extra:
        report.update(extra)
    return report


def _pct(value: float | None) -> str:
    return f"{value * 100:.2f}%" if isinstance(value, (int, float)) else "n/a"


def _table(rows: Iterable[tuple[str, Any]]) -> str:
    return "\n".join(f"| {k} | {v} |" for k, v in rows)


def render_markdown(report: dict) -> str:
    corpus = report["corpus"]
    filt = report["filtering"]
    dedup = report["deduplication"]
    split = report["split"]
    dist = report["distributions"]
    overlap = report["benchmark_overlap"]
    eff = report.get("tokenizer_efficiency", {})

    lines: list[str] = []
    add = lines.append

    add(f"# Data quality report — `{report['corpus_label']}`")
    add("")
    add(
        "> Every figure below is tagged **MEASURED** or **NOT MEASURED**. "
        "An absent measurement is never reported as a passing one."
    )
    add("")

    add("## Corpus")
    add("")
    add("| metric | value |")
    add("|---|---:|")
    add(
        _table(
            [
                ("source repositories", corpus["source_repositories"]),
                ("files seen", corpus["files_seen"]),
                ("files accepted", corpus["files_accepted"]),
                ("files rejected", corpus["files_rejected"]),
                ("bytes before filtering", f"{corpus['bytes_before_filtering']:,}"),
                ("bytes after filtering", f"{corpus['bytes_after_filtering']:,}"),
                ("acceptance rate", _pct(filt.get("acceptance_rate"))),
            ]
        )
    )
    add("")

    add("## Filtering — rejection attribution")
    add("")
    reasons = filt.get("rejection_reasons", {})
    if reasons:
        add("| reason | files | bytes removed |")
        add("|---|---:|---:|")
        by_bytes = filt.get("bytes_by_reason", {})
        for reason, count in reasons.items():
            add(f"| `{reason}` | {count} | {by_bytes.get(reason, 0):,} |")
    else:
        add("No records were rejected by the filter chain.")
    add("")

    add("## Deduplication")
    add("")
    add("| metric | value |")
    add("|---|---:|")
    add(
        _table(
            [
                ("records considered", dedup["total"]),
                ("unique", dedup["unique"]),
                ("exact duplicates", dedup["exact_duplicates"]),
                ("exact duplicate rate", _pct(dedup["exact_duplicate_rate"])),
                ("near duplicates", dedup["near_duplicates"]),
                ("near duplicate rate (all records)", _pct(dedup["near_duplicate_rate"])),
                ("near-dup eligible documents", dedup["near_dup_eligible_documents"]),
                (
                    "near duplicate rate (eligible only)",
                    _pct(dedup["near_duplicate_rate_among_eligible"]),
                ),
                ("too short for near-dup", dedup["too_short_for_near_dup"]),
                ("near-dup clusters", dedup["near_dup_clusters"]),
            ]
        )
    )
    add("")
    if dedup.get("too_short_for_near_dup"):
        add(
            f"> {dedup['too_short_for_near_dup']} document(s) were below the minimum "
            "token count for near-duplicate detection and received exact dedup only. "
            "Quote the **eligible-only** rate when comparing corpora; the all-records "
            "rate is diluted by documents that were never eligible."
        )
        add("")

    add("## Train / validation split")
    add("")
    add(
        "Splitting is **repository-disjoint** and lineage-aware "
        "(master plan §26.4). A random chunk-level split is never used."
    )
    add("")
    add("| metric | train | validation |")
    add("|---|---:|---:|")
    add(f"| records | {split['train_records']} | {split['validation_records']} |")
    add(f"| repositories | {split['train_repositories']} | {split['validation_repositories']} |")
    add(f"| lineages | {split['train_lineages']} | {split['validation_lineages']} |")
    add(f"| bytes | {split['train_bytes']:,} | {split['validation_bytes']:,} |")
    add("")
    overlap_repos = split.get("repository_overlap", [])
    verdict = "✅ none" if not overlap_repos else f"❌ {overlap_repos}"
    add(f"**Repository overlap between splits:** {verdict}")
    add("")
    for warning in split.get("warnings", []):
        add(f"> WARNING: {warning}")
        add("")
    if split.get("excluded_records"):
        add(f"Excluded records: {split['excluded_records']} — {split.get('exclusion_reasons')}")
        add("")

    add("## Distributions")
    add("")
    for title, key in (
        ("Source", "source"),
        ("Language (accepted)", "language_accepted"),
        ("License", "license_all"),
        ("Source type (accepted)", "source_type_accepted"),
    ):
        add(f"### {title}")
        add("")
        table = dist.get(key, {})
        if table:
            add("| value | files |")
            add("|---|---:|")
            for name, count in table.items():
                add(f"| `{name}` | {count} |")
        else:
            add("_empty_")
        add("")

    mix = report.get("mixture_by_bytes", {})
    if mix.get("fractions"):
        add("### Mixture by bytes (vs master plan §13.1)")
        add("")
        add("| bucket | fraction |")
        add("|---|---:|")
        for name, frac in mix["fractions"].items():
            add(f"| `{name}` | {frac * 100:.2f}% |")
        add("")

    add("## Tokenizer efficiency")
    add("")
    if eff.get("status") == "MEASURED":
        add("| metric | value |")
        add("|---|---:|")
        add(
            _table(
                [
                    ("documents", eff["documents"]),
                    ("tokens", f"{eff['tokens']:,}"),
                    ("bytes", f"{eff['bytes']:,}"),
                    ("tokens / byte", eff["tokens_per_byte"]),
                    ("**bytes / token**", f"**{eff['bytes_per_token']}**"),
                    ("tokens / char", eff["tokens_per_char"]),
                    ("tokens / line", eff["tokens_per_line"]),
                ]
            )
        )
        add("")
        add("### By language")
        add("")
        add("| language | docs | tokens | bytes/token | tokens/line |")
        add("|---|---:|---:|---:|---:|")
        for lang, bucket in eff["by_language"].items():
            add(
                f"| `{lang}` | {bucket['documents']} | {bucket['tokens']:,} | "
                f"{bucket['bytes_per_token']} | {bucket['tokens_per_line']} |"
            )
        add("")
        add(
            "> No comparison against a reference tokenizer was run, so **no claim "
            "of superiority is made**. These are absolute figures only."
        )
    else:
        add(f"**{NOT_MEASURED}** — {eff.get('note', '')}")
    add("")

    add("## Benchmark / private-eval overlap")
    add("")
    add(f"**Status: {overlap['status']}**")
    add("")
    add(overlap["note"])
    add("")
    if overlap.get("lists_missing"):
        add("Lists not present:")
        add("")
        for path in overlap["lists_missing"]:
            add(f"- `{path}`")
        add("")

    add("## Explicitly NOT measured in this phase")
    add("")
    for key, note in report.get("not_measured", {}).items():
        add(f"- **`{key}`** — {note}")
    add("")

    return "\n".join(lines) + "\n"


def write_report(report: dict, output_dir: str | Path, stem: str = "data_quality_report") -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{stem}.json"
    md_path = out / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
