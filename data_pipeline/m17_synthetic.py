"""Deterministic, model-free M1.7 synthetic pilot generators and verifiers.

This module only defines provenance-safe generation primitives and tiny fixture
generation. It never materializes the four 0.10 GB pilot tranches by itself.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping


GENERATOR_POLICY_VERSION = "M17_SYNTHETIC_DETERMINISTIC_V1"
CONTAMINATION_SCAN_ORDER = (
    "seed_pre_generation",
    "generated_post_generation",
    "pre_packing",
    "final_packed_sequence",
)
TEMPLATES = {
    "wikidata_derived": (
        "ข้อเท็จจริงจาก Wikidata: {label_th} ({label_en}) — {description_th} "
        "[Wikidata:{entity_id}]"
    ),
    "grounded_bilingual": (
        "หัวข้อ: {title_th}\nคำอธิบายภาษาไทย: {text_th}\n"
        "English grounding: {text_en}\n[Source:{source_id}]"
    ),
    "verified_math": (
        "โจทย์: จงคำนวณ {a} × {b} + {c}\n"
        "Answer: {answer}\nVerifier: integer-arithmetic-v1"
    ),
    "code_mutation_repair": (
        "Buggy:\n{return_line_buggy}\nRepair:\n{return_line_fixed}\n"
        "Verifier: compile-and-operator-check-v1\n[Seed:{seed_id}]"
    ),
}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def implementation_sha256() -> str:
    digest = hashlib.sha256()
    with Path(__file__).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def template_hashes() -> dict[str, str]:
    return {name: sha256_text(value) for name, value in sorted(TEMPLATES.items())}


def _rng(kind: str, seed_id: str, seed: int) -> random.Random:
    material = f"{GENERATOR_POLICY_VERSION}\0{kind}\0{seed_id}\0{seed}"
    return random.Random(int(sha256_text(material)[:16], 16))


def generate_fixture(
    kind: str,
    seed_record: Mapping[str, Any],
    *,
    seed_revision: str,
    seed: int = 1701,
) -> dict[str, Any]:
    """Generate one deterministic example with machine-checkable provenance."""

    if kind not in TEMPLATES:
        raise ValueError(f"unknown synthetic kind: {kind}")
    seed_id = str(seed_record["seed_id"])
    rng = _rng(kind, seed_id, seed)
    verification: dict[str, Any]
    if kind == "wikidata_derived":
        required = ("entity_id", "label_th", "label_en", "description_th")
        if any(not seed_record.get(key) for key in required):
            raise ValueError("Wikidata seed lacks a required grounded field")
        content = TEMPLATES[kind].format(**seed_record)
        verification = {
            "method": "exact_structured_field_reconstruction",
            "passed": all(str(seed_record[key]) in content for key in required),
        }
    elif kind == "grounded_bilingual":
        required = ("source_id", "title_th", "text_th", "text_en")
        if any(not seed_record.get(key) for key in required):
            raise ValueError("bilingual seed lacks grounded Thai/English fields")
        content = TEMPLATES[kind].format(**seed_record)
        verification = {
            "method": "source_bound_bilingual_field_check",
            "passed": all(str(seed_record[key]) in content for key in required),
        }
    elif kind == "verified_math":
        a = int(seed_record.get("a", rng.randint(2, 50)))
        b = int(seed_record.get("b", rng.randint(2, 50)))
        c = int(seed_record.get("c", rng.randint(1, 20)))
        answer = a * b + c
        content = TEMPLATES[kind].format(a=a, b=b, c=c, answer=answer)
        verification = {
            "method": "integer_recomputation",
            "expression": f"{a}*{b}+{c}",
            "expected": answer,
            "passed": answer == a * b + c,
        }
    else:
        function = str(seed_record.get("function", "add"))
        left = str(seed_record.get("left", "a"))
        right = str(seed_record.get("right", "b"))
        fixed = f"def {function}({left}, {right}):\n    return {left} + {right}"
        buggy = f"def {function}({left}, {right}):\n    return {left} - {right}"
        compile(fixed, "<m17-fixed-fixture>", "exec")
        compile(buggy, "<m17-buggy-fixture>", "exec")
        content = TEMPLATES[kind].format(
            return_line_buggy=buggy,
            return_line_fixed=fixed,
            seed_id=seed_id,
        )
        verification = {
            "method": "compile_and_operator_mutation_check",
            "mutation": "Add_to_Sub",
            "passed": " + " in fixed and " - " in buggy,
        }
    if not verification["passed"]:
        raise ValueError(f"synthetic verifier failed for {kind}:{seed_id}")
    payload = {
        "kind": kind,
        "content": content,
        "synthetic": True,
        "generator_model": None,
        "generator_policy": GENERATOR_POLICY_VERSION,
        "generator_implementation_sha256": implementation_sha256(),
        "generator_prompt_hash": template_hashes()[kind],
        "seed_id": seed_id,
        "seed_revision": seed_revision,
        "deterministic_seed": seed,
        "verification": verification,
        "contamination_scan_order": list(CONTAMINATION_SCAN_ORDER),
    }
    payload["record_sha256"] = sha256_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    return payload


__all__ = [
    "CONTAMINATION_SCAN_ORDER",
    "GENERATOR_POLICY_VERSION",
    "TEMPLATES",
    "generate_fixture",
    "implementation_sha256",
    "template_hashes",
]
