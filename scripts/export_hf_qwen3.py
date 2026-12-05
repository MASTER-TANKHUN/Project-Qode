#!/usr/bin/env python3
r"""Export a PQode GQA checkpoint as a Hugging Face Qwen3 model (for llama.cpp / vLLM).

    python scripts/export_hf_qwen3.py <checkpoint dir> <out dir> [--check]

The PQode trunk is the Qwen3 block exactly: pre-norm RMSNorm (x * w, fp32),
per-head RMSNorm on q and k before RoPE, half-split (NeoX) RoPE, SwiGLU, no
biases, tied embeddings, no embedding or logit scaling. So the export is a
rename. The MTP module is a training aid and is not exported.

Weights are written in fp32 (the checkpoint dtype) so every GGUF type is cut
from the same numbers. The tokenizer is QTok-16k's tokenizer.json, which gives
the same ids as the production tiktoken file.

--check loads the export with transformers and compares last-position logits
with the PQode model on a few Thai / English / code prompts.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from run_benchmarks import load_pqode, model_config_payload, resolve_checkpoint  # noqa: E402
from train.tokenizer_qtok import BOS_ID, DEFAULT_DIST, EOS_ID, PAD_ID, load_qtok  # noqa: E402

RENAME = {
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "mixer.q_proj.weight": "self_attn.q_proj.weight",
    "mixer.k_proj.weight": "self_attn.k_proj.weight",
    "mixer.v_proj.weight": "self_attn.v_proj.weight",
    "mixer.o_proj.weight": "self_attn.o_proj.weight",
    "mixer.q_norm.weight": "self_attn.q_norm.weight",
    "mixer.k_norm.weight": "self_attn.k_norm.weight",
    "ffn.gate_proj.weight": "mlp.gate_proj.weight",
    "ffn.up_proj.weight": "mlp.up_proj.weight",
    "ffn.down_proj.weight": "mlp.down_proj.weight",
}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
PROMPTS = ("ประเทศไทยมีภูมิอากาศแบบร้อนชื้น เพราะ", "The capital of France is",
           "def is_prime(n: int) -> bool:\n    ")


def hf_config(cfg: dict) -> dict:
    unsupported = {"mixer": "gqa", "attention_every_n": 1, "sliding_window": None, "qk_norm": True,
                   "tie_word_embeddings": True}
    for key, want in unsupported.items():
        if cfg.get(key) != want:
            raise SystemExit(f"{key}={cfg.get(key)!r}: only {want!r} maps onto Qwen3")
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": cfg["vocab_size"],
        "hidden_size": cfg["d_model"],
        "intermediate_size": cfg["ffn_hidden"],
        "num_hidden_layers": cfg["n_layers"],
        "num_attention_heads": cfg["n_heads"],
        "num_key_value_heads": cfg["n_kv_heads"],
        "head_dim": cfg["head_dim"],
        "hidden_act": "silu",
        "max_position_embeddings": cfg["native_context"],
        "rms_norm_eps": cfg["rms_norm_eps"],
        "rope_theta": cfg["rope_theta"],
        "rope_scaling": None,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "use_sliding_window": False,
        "tie_word_embeddings": True,
        "bos_token_id": BOS_ID,
        "eos_token_id": EOS_ID,
        "pad_token_id": PAD_ID,
        "torch_dtype": "float32",
    }


def export(ck: Path, out: Path) -> None:
    cfg = model_config_payload(ck)
    if cfg.get("tokenizer_id") != "QTok-16k":
        raise SystemExit(f"tokenizer {cfg.get('tokenizer_id')!r}: only QTok-16k is exported")
    load_qtok()  # verifies the tokenizer files against their frozen hashes
    raw = torch.load(ck / "model.pt", map_location="cpu", weights_only=True)
    raw = raw.get("model", raw)
    tensors: dict[str, torch.Tensor] = {}
    for name, t in raw.items():
        if name.startswith("mtp_modules."):
            continue
        if name == "embed_tokens.weight":
            tensors["model.embed_tokens.weight"] = t
        elif name == "norm.weight":
            tensors["model.norm.weight"] = t
        elif name.startswith("layers."):
            _, idx, rest = name.split(".", 2)
            tensors[f"model.layers.{idx}.{RENAME[rest]}"] = t
        else:
            raise SystemExit(f"unmapped weight {name}")
    expected = 2 + 11 * cfg["n_layers"]
    if len(tensors) != expected:
        raise SystemExit(f"{len(tensors)} tensors, expected {expected}")
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().float() for k, v in tensors.items()}, out / "model.safetensors",
              metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(hf_config(cfg), indent=1), encoding="utf-8")
    (out / "generation_config.json").write_text(json.dumps(
        {"bos_token_id": BOS_ID, "eos_token_id": EOS_ID, "pad_token_id": PAD_ID}, indent=1), encoding="utf-8")
    for f in TOKENIZER_FILES:
        shutil.copyfile(DEFAULT_DIST / f, out / f)
    (out / "PQODE_EXPORT.json").write_text(json.dumps(
        {"source": str(ck), "pqode_config": cfg, "dropped": "mtp_modules.*"}, indent=1), encoding="utf-8")
    print(f"exported {len(tensors)} tensors -> {out}", flush=True)


@torch.no_grad()
def check(ck: Path, out: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ref = load_pqode(ck, "cuda")
    hf = AutoModelForCausalLM.from_pretrained(out, torch_dtype=torch.float32).cuda().eval()
    hf_tok = AutoTokenizer.from_pretrained(out)
    worst = 0.0
    for p in PROMPTS:
        ids = ref.encode(p)
        assert hf_tok.encode(p, add_special_tokens=False) == ids, f"tokenizer ids differ on {p!r}"
        x = torch.tensor([ids], device="cuda")
        a = ref.logits(x)[0].float()
        b = hf(x).logits[0].float()
        diff = (a - b).abs().max().item()
        agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
        worst = max(worst, diff)
        print(f"  max|dlogit| {diff:.2e}  argmax agree {agree:.3f}  ({len(ids)} tok) {p[:20]!r}", flush=True)
    if worst > 1e-2:
        raise SystemExit(f"logits differ by {worst:.3e}: the export is not the same model")
    print("CHECK OK", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    ck = resolve_checkpoint(a.checkpoint)
    export(ck, a.out)
    if a.check:
        check(ck, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
