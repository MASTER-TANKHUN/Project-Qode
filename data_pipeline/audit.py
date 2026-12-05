"""Filter-precision auditing.

A rejection *rate* says how much the chain removed. It says nothing about
whether the chain removed the right things. A filter that drops 40% of a corpus
is either doing its job or destroying it, and the number is identical either
way.

This module takes a deterministic sample from each rejection category and
describes each sampled file by shape rather than by content, so the sample can
be committed and read by a human without republishing anyone's source.

What is deliberately NOT emitted:

* **file bodies or excerpts** -- the corpus is third-party copyrighted code;
* **repository and path for `secret:*` and `pii:*` rejections** -- those point
  at a live credential in a public repository, and a committed report that says
  "this repo, this path, an AWS key" is a disclosure, not an audit.

Everything else (repository, path, language, license, and numeric shape) is
public GitHub metadata and is what makes a false positive recognisable.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .schema import DataRecord

# Categories whose sample must not identify the file. A path is enough to
# locate the secret.
SENSITIVE_PREFIXES = ("secret:", "pii:")

# Filters whose false positives would be most expensive, in the sense that the
# rejected material is exactly the kind of thing we want to train on. Listed so
# the report always inspects them even when they are not the highest-volume
# categories.
PRIORITY_REASONS = (
    "generated_marker",
    "repetitive_boilerplate",
    "vendor_or_generated_dir",
    "minified",
    "blob_dominated",
    "low_entropy",
    "low_alnum",
    "non_ascii_heavy",
)


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


@dataclass
class FileShape:
    """A file described numerically. No content survives this."""

    reason: str
    repository: str | None
    path: str | None
    language: str | None
    license: str | None
    n_bytes: int
    n_lines: int
    max_line_length: int
    mean_line_length: float
    alnum_fraction: float
    non_ascii_fraction: float
    distinct_line_fraction: float
    shannon_entropy: float
    long_token_fraction: float
    leading_ws_lines_fraction: float

    def to_dict(self) -> dict:
        return {
            "reason": self.reason,
            "repository": self.repository,
            "path": self.path,
            "language": self.language,
            "license": self.license,
            "n_bytes": self.n_bytes,
            "n_lines": self.n_lines,
            "max_line_length": self.max_line_length,
            "mean_line_length": round(self.mean_line_length, 1),
            "alnum_fraction": round(self.alnum_fraction, 3),
            "non_ascii_fraction": round(self.non_ascii_fraction, 3),
            "distinct_line_fraction": round(self.distinct_line_fraction, 3),
            "shannon_entropy": round(self.shannon_entropy, 2),
            "long_token_fraction": round(self.long_token_fraction, 3),
            "indented_line_fraction": round(self.leading_ws_lines_fraction, 3),
        }


def describe(record: DataRecord, long_token_chars: int = 80) -> FileShape:
    text = record.content
    lines = text.split("\n")
    stripped = [ln.strip() for ln in lines if ln.strip()]
    tokens = text.split()
    n = len(text) or 1

    sensitive = any(
        (record.rejection_reason or "").startswith(p) for p in SENSITIVE_PREFIXES
    )

    return FileShape(
        reason=record.rejection_reason or "accepted",
        repository=None if sensitive else record.repository_id,
        path=None if sensitive else record.file_path,
        language=record.language,
        license=record.license,
        n_bytes=record.n_bytes,
        n_lines=len(lines),
        max_line_length=max((len(ln) for ln in lines), default=0),
        mean_line_length=(sum(len(ln) for ln in lines) / len(lines)) if lines else 0.0,
        alnum_fraction=sum(1 for c in text if c.isalnum()) / n,
        non_ascii_fraction=sum(1 for c in text if ord(c) > 127) / n,
        distinct_line_fraction=(len(set(stripped)) / len(stripped)) if stripped else 0.0,
        shannon_entropy=_entropy(text),
        long_token_fraction=(
            sum(1 for t in tokens if len(t) > long_token_chars) / len(tokens)
        )
        if tokens
        else 0.0,
        leading_ws_lines_fraction=(
            sum(1 for ln in lines if ln[:1] in (" ", "\t")) / len(lines)
        )
        if lines
        else 0.0,
    )


@dataclass
class ReasonAudit:
    reason: str
    count: int
    bytes_rejected: int
    samples: list[FileShape] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "reason": self.reason,
            "count": self.count,
            "bytes_rejected": self.bytes_rejected,
            "samples": [s.to_dict() for s in self.samples],
        }


def audit_rejections(
    records: Iterable[DataRecord],
    samples_per_reason: int = 5,
    reasons: Sequence[str] | None = None,
) -> list[ReasonAudit]:
    """Deterministic sample of rejected files, grouped by reason.

    The sample is the first `samples_per_reason` files in `(repository, path)`
    order, not a random draw. A random sample would need a seed to be
    reproducible and would still change whenever the corpus grew; sorted order
    gives the same sample for the same prefix of the same shard, which is what
    makes two runs comparable.
    """
    buckets: dict[str, list[DataRecord]] = {}
    counts: Counter = Counter()
    byte_counts: Counter = Counter()

    for rec in records:
        if not rec.rejected:
            continue
        reason = rec.rejection_reason or "unknown"
        if reasons is not None and reason not in reasons:
            continue
        counts[reason] += 1
        byte_counts[reason] += rec.n_bytes
        buckets.setdefault(reason, []).append(rec)

    out: list[ReasonAudit] = []
    for reason, _count in counts.most_common():
        chosen = sorted(
            buckets[reason], key=lambda r: (r.repository_id, r.file_path)
        )[:samples_per_reason]
        out.append(
            ReasonAudit(
                reason=reason,
                count=counts[reason],
                bytes_rejected=byte_counts[reason],
                samples=[describe(r) for r in chosen],
            )
        )
    return out


def render_audit_markdown(
    audits: Sequence[ReasonAudit],
    total_seen: int,
    header: str = "Real-corpus filter audit",
    context: dict | None = None,
) -> str:
    lines = [f"# {header}", ""]
    lines += [
        "Deterministic samples from each rejection category, described by shape",
        "rather than content. No file bodies appear here; `secret:*` and `pii:*`",
        "samples additionally have repository and path withheld, because naming",
        "them would republish the location of a live credential.",
        "",
    ]
    if context:
        lines.append("| Run property | Value |")
        lines.append("|---|---|")
        for k, v in context.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")

    lines += ["## Rejection volume", "", "| Reason | Files | % of seen | Bytes |", "|---|---:|---:|---:|"]
    for a in audits:
        pct = (a.count / total_seen * 100) if total_seen else 0.0
        lines.append(f"| `{a.reason}` | {a.count:,} | {pct:.2f}% | {a.bytes_rejected:,} |")
    lines.append("")

    lines += ["## Samples", ""]
    for a in audits:
        lines.append(f"### `{a.reason}` — {a.count:,} files")
        lines.append("")
        if not a.samples:
            lines.append("_no samples_")
            lines.append("")
            continue
        lines.append(
            "| repository | path | lang | license | bytes | lines | maxline | "
            "meanline | alnum | distinct | entropy | longtok |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in a.samples:
            repo = s.repository or "_withheld_"
            path = f"`{s.path}`" if s.path else "_withheld_"
            lines.append(
                f"| {repo} | {path} | {s.language or '—'} | {s.license or '—'} | "
                f"{s.n_bytes:,} | {s.n_lines:,} | {s.max_line_length:,} | "
                f"{s.mean_line_length:.0f} | {s.alnum_fraction:.2f} | "
                f"{s.distinct_line_fraction:.2f} | {s.shannon_entropy:.2f} | "
                f"{s.long_token_fraction:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)
