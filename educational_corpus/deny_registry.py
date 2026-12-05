"""Metadata-only benchmark/exam deny registry with exact and fuzzy hooks."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

DEFAULT_FAMILIES = [
    "MMLU", "MMLU-Pro", "GPQA", "ARC", "HellaSwag", "TruthfulQA", "GSM8K",
    "MATH", "HumanEval", "MBPP", "SWE-bench", "LiveCodeBench", "BIG-bench",
    "CommonsenseQA", "DROP", "TriviaQA", "TGAT", "TPAT", "A-Level", "O-NET",
    "NT", "RT", "university_admission", "professional_licensing", "academic_competition",
]


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    value = re.sub(r"\s+", " ", value).strip()
    return value


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def shingles(value: str, size: int = 5) -> set[str]:
    tokens = normalize_text(value).split()
    return {" ".join(tokens[index:index + size]) for index in range(max(0, len(tokens) - size + 1))}


def build_fingerprints(samples: Iterable[dict[str, str]]) -> dict[str, Any]:
    """Create metadata fingerprints without writing benchmark payload text."""

    exact: list[dict[str, str]] = []
    fuzzy: list[dict[str, Any]] = []
    for sample in samples:
        family = str(sample["family"])
        text = str(sample["text"])
        normalized = normalize_text(text)
        exact.append({"family": family, "sha256": sha256_text(text), "normalized_sha256": sha256_text(normalized)})
        fuzzy.append({"family": family, "shingle_size": 5, "shingle_sha256": sorted(sha256_text(item) for item in shingles(text))})
    return {
        "schema_version": "educational-deny-registry-v1",
        "payload_text_committed": False,
        "families": [{"name": family, "policy": "EVAL_RESERVE"} for family in DEFAULT_FAMILIES],
        "exact_fingerprints": exact,
        "fuzzy_fingerprints": fuzzy,
        "identity_aliases": {family: [family.casefold()] for family in DEFAULT_FAMILIES},
    }


class DenyRegistry:
    def __init__(self, payload: dict[str, Any]):
        self.payload = payload
        self.exact = {row["sha256"]: row["family"] for row in payload.get("exact_fingerprints", [])}
        self.normalized = {row["normalized_sha256"]: row["family"] for row in payload.get("exact_fingerprints", [])}
        self.fuzzy = {
            row["family"]: set(row.get("shingle_sha256", [])) for row in payload.get("fuzzy_fingerprints", [])
        }
        self.aliases = {family: tuple(values) for family, values in payload.get("identity_aliases", {}).items()}

    @classmethod
    def from_json(cls, path: str | Path) -> "DenyRegistry":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("payload_text_committed") is not False:
            raise ValueError("deny registry must not contain benchmark payload text")
        return cls(payload)

    def check(self, text: str, *, source_url: str | None = None, title: str | None = None) -> dict[str, Any] | None:
        raw_hash = sha256_text(text)
        normalized_hash = sha256_text(normalize_text(text))
        if raw_hash in self.exact:
            return {"family": self.exact[raw_hash], "match_type": "exact"}
        if normalized_hash in self.normalized:
            return {"family": self.normalized[normalized_hash], "match_type": "normalized"}
        haystack = f"{source_url or ''} {title or ''}".casefold()
        for family, aliases in self.aliases.items():
            if any(alias in haystack for alias in aliases):
                return {"family": family, "match_type": "identity"}
        observed = {sha256_text(item) for item in shingles(text)}
        for family, protected in self.fuzzy.items():
            if not protected:
                continue
            score = len(observed & protected) / max(1, len(protected))
            if score >= 0.80:
                return {"family": family, "match_type": "fuzzy", "score": round(score, 4)}
        return None
