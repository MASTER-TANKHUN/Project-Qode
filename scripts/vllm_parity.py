"""Check that vLLM generates the same greedy tokens as transformers for an exported PQode model.

Two steps, because QTok lives on the Windows side and vLLM runs in WSL:

1. Windows (transformers + QTok):
     python scripts/vllm_parity.py ref --hf D:/PQode/M2Data/work/hf_export/p138m_C2_fp32
   Encodes the prompts, runs greedy with transformers and writes <hf>/parity_ref.json.

2. WSL (vLLM; QTok not needed, token ids come from the json):
     . ~/vllm-env2/bin/activate
     VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=TRITON_ATTN \
       python scripts/vllm_parity.py check --hf /mnt/d/PQode/M2Data/work/hf_export/p138m_C2_fp32
   The venv uses uv-managed Python (the system one has no Python.h for Triton), and the two
   env vars avoid FlashInfer, whose JIT needs nvcc (no CUDA toolkit in WSL).
   Result 2026-10-04, p138m C2 fp32: 4/4 identical over 64 tokens.
   Runs vLLM with skip_tokenizer_init=True and compares token by token.

Exact agreement is expected in float32. In bfloat16 small drifts after many tokens
are normal; the first-divergence position is printed so they are easy to judge.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROMPTS = [
    "def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is a prime number.\"\"\"\n",
    "<|im_start|>user\nเขียนฟังก์ชัน Python หาค่าเฉลี่ยของ list<|im_end|>\n<|im_start|>assistant\n",
    "The three laws of motion are",
    "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n",
]
MAX_NEW = 64


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def make_ref(hf_dir: Path) -> None:
    import torch
    from transformers import Qwen3ForCausalLM

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from train.tokenizer_qtok import load_tokenizer_for_id

    meta = json.loads((hf_dir / "pqode_export.json").read_text(encoding="utf-8"))
    tok = load_tokenizer_for_id(meta["tokenizer_id"])
    model = Qwen3ForCausalLM.from_pretrained(hf_dir, dtype=torch.float32).eval()
    eos = tok.eos_id
    rows = []
    for i, text in enumerate(PROMPTS, 1):
        ids = [tok.bos_id, *tok.encode(text)]
        out = model.generate(torch.tensor([ids]), max_new_tokens=MAX_NEW, do_sample=False,
                             eos_token_id=eos, pad_token_id=tok.pad_id)
        gen = out[0, len(ids):].tolist()
        rows.append({"prompt_ids": ids, "ref": gen})
        log(f"ref {i}/{len(PROMPTS)}: {len(gen)} tokens  {tok.decode(gen)[:60]!r}")
    (hf_dir / "parity_ref.json").write_text(json.dumps({"eos": eos, "rows": rows}), encoding="utf-8")
    log(f"wrote {hf_dir / 'parity_ref.json'}")


def check(hf_dir: Path, dtype: str) -> None:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    data = json.loads((hf_dir / "parity_ref.json").read_text(encoding="utf-8"))
    log(f"loading vLLM ({dtype})")
    llm = LLM(model=str(hf_dir), skip_tokenizer_init=True, dtype=dtype,
              gpu_memory_utilization=0.5, max_model_len=2048, enforce_eager=True)
    params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW,
                            stop_token_ids=[data["eos"]], detokenize=False)
    prompts = [TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in data["rows"]]
    outputs = llm.generate(prompts, params)
    exact = 0
    for i, (row, out) in enumerate(zip(data["rows"], outputs), 1):
        got = list(out.outputs[0].token_ids)
        if got and got[-1] == data["eos"] and (not row["ref"] or row["ref"][-1] != data["eos"]):
            got = got[:-1]  # transformers drops nothing; vLLM may include the stop token
        ref = row["ref"]
        first = next((k for k, (a, b) in enumerate(zip(ref, got)) if a != b), None)
        same = first is None and len(ref) == len(got)
        exact += same
        where = "identical" if same else f"first difference at token {first if first is not None else min(len(ref), len(got))}"
        log(f"prompt {i}: ref {len(ref)} / vllm {len(got)} tokens, {where}")
    log(f"vLLM parity: {exact}/{len(outputs)} identical")
    print("VLLM_PARITY_OK" if exact == len(outputs) else "VLLM_PARITY_DIFF", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["ref", "check"])
    parser.add_argument("--hf", type=Path, required=True)
    parser.add_argument("--dtype", default="float32")
    args = parser.parse_args()
    if args.mode == "ref":
        make_ref(args.hf)
    else:
        check(args.hf, args.dtype)


if __name__ == "__main__":
    main()
