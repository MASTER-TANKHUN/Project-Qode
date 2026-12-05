"""Regression tests for the unified two-arm benchmark protocol."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval import benchmarks
from scripts.run_code_benchmarks import eos_ids, strip_terminal_stop
from scripts.run_benchmarks import model_config_payload, resolve_checkpoint


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _current_model_payload() -> dict[str, object]:
    return {
        "name": "40M",
        "vocab_size": 16384,
        "d_model": 384,
        "n_layers": 12,
        "ffn_hidden": 1024,
        "n_heads": 6,
        "n_kv_heads": 2,
        "head_dim": 64,
        "native_context": 2048,
        "rope_theta": 10000.0,
        "mixer": "mla",
        "mixer_kwargs": [],
        "attention_every_n": 8,
        "sliding_window": 1024,
        "mla_kv_lora_rank": 128,
        "mla_q_lora_rank": 64,
        "mla_qk_rope_dim": 64,
        "mla_v_head_dim": 64,
        "anchor_start_token_id": 11,
        "anchor_end_token_id": 12,
        "anchor_max_tokens": 256,
        "mtp_depth": 6,
        "mtp_loss_weight": 0.1,
        "tokenizer_id": "QTok-16k",
        "tokenizer_revision": "V2",
    }


def test_current_checkpoint_config_is_reassembled_and_cross_checked(tmp_path: Path) -> None:
    checkpoint = tmp_path / "c_qtok" / "checkpoints" / "step_000004226"
    model = _current_model_payload()
    architecture = {
        key: value
        for key, value in model.items()
        if key not in {"name", "tokenizer_id", "tokenizer_revision"}
    }
    _write_json(
        checkpoint / "identity.json",
        {
            "architecture": architecture,
            "tokenizer_id": "QTok-16k",
            "tokenizer_revision": "V2",
            "vocab_size": 16384,
        },
    )
    _write_json(checkpoint / "manifest.json", {"identity": {"model": model}})

    recovered = model_config_payload(checkpoint)
    assert recovered == model

    model["mtp_depth"] = 5
    _write_json(checkpoint / "manifest.json", {"identity": {"model": model}})
    with pytest.raises(ValueError, match="configs disagree"):
        model_config_payload(checkpoint)


def test_checkpoint_pointer_accepts_v2_and_rejects_escape(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "run" / "checkpoints"
    promoted = checkpoint_dir / "step_000004226"
    _write_json(promoted / "identity.json", {})
    (promoted / "model.pt").write_bytes(b"weights")
    _write_json(checkpoint_dir / "latest.json", {"checkpoint": promoted.name})

    assert resolve_checkpoint(tmp_path / "run") == promoted.resolve()

    _write_json(checkpoint_dir / "latest.json", {"checkpoint": "../outside"})
    with pytest.raises(ValueError, match="escapes"):
        resolve_checkpoint(checkpoint_dir / "latest.json")


def test_encode_pair_keeps_a_token_changed_by_the_bpe_boundary() -> None:
    class BoundaryTokenizer:
        @staticmethod
        def encode(text: str) -> list[int]:
            return {
                "context": [1, 2],
                "context continuation": [1, 3, 4],
            }[text]

    prefix, continuation = benchmarks._encode_pair(  # noqa: SLF001
        BoundaryTokenizer(), "context", " continuation"
    )
    assert prefix == [1]
    assert continuation == [3, 4]


def test_lambada_uses_default_english_config_once(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake_rows(pattern: str) -> list[dict[str, str]]:
        seen.append(pattern)
        return [{"text": "the final word"}]

    monkeypatch.setattr(benchmarks, "_parquet_rows", fake_rows)
    assert benchmarks.load_lambada() == [("the final", " word")]
    assert seen == ["EleutherAI__lambada_openai/default/test/*.parquet"]


def test_eos_ids_supports_native_qtok_and_huggingface_spellings() -> None:
    class Tokenizer:
        eos_id = 2

    class Config:
        eos_token_id = [2, 12]

    class Model:
        config = Config()

    class Adapter:
        tokenizer = Tokenizer()
        model = Model()

    assert eos_ids(Adapter()) == {2, 12}


def test_eos_ids_ignores_missing_and_boolean_values() -> None:
    class Tokenizer:
        eos_id = True

    class Model:
        config = object()

    class Adapter:
        tokenizer = Tokenizer()
        model = Model()

    assert eos_ids(Adapter()) == set()


def test_terminal_eos_is_not_decoded_as_python_source() -> None:
    assert strip_terminal_stop([41, 42, 2], {2}) == [41, 42]
    assert strip_terminal_stop([41, 42], {2}) == [41, 42]
