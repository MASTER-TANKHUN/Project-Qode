#!/usr/bin/env python3
"""Held-out NTP loss and MTP draft acceptance for the MTP-weight sweep arms.

For each run dir, loads the latest checkpoint and measures on validation rows:
  * ntp_loss   -- the main model's held-out cross-entropy (quality; lower is better)
  * mtp_loss   -- the depth-1 MTP head's held-out cross-entropy
  * accept     -- greedy speculative acceptance: the MTP head's argmax at i (given the
                  real token i+1) equals the main model's own argmax at i+1. That is the
                  share of drafts a greedy server would keep (speed; higher is better).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from model.config import rung  # noqa: E402
from model.transformer import build_model  # noqa: E402
from train.shards import ShardSet  # noqa: E402


@torch.no_grad()
def measure(run_dir: Path, val: ShardSet, layers: int, rows: int, seed: int) -> dict:
    ckpt = json.loads((run_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
    ckpt_dir = run_dir / "checkpoints" / Path(ckpt.get("path") or ckpt.get("checkpoint") or ckpt["name"]).name
    weights = torch.load(ckpt_dir / "model.pt", map_location="cuda", weights_only=True)
    state = weights["model"] if "model" in weights else weights
    depth = 1 if any(k.startswith("mtp_modules.") for k in state) else 0
    cfg = rung("676M").model.with_overrides(
        n_layers=layers, qk_norm=True, rope_theta=10000.0, native_context=4096,
        mtp_depth=depth, mtp_loss_weight=0.1 if depth else 0.0,
    ).bind_tokenizer(val.tokenizer_id, val.tokenizer_revision, val.vocab_size)
    model = build_model(cfg, max_context=4096).cuda()
    model.load_state_dict(state, strict=True)
    model.eval()

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(val))[:rows]
    ntp_sum = mtp_sum = 0.0
    n_tok = 0
    agree = drafts = 0
    for i in idx:
        ids = torch.from_numpy(np.asarray(val[int(i)], dtype=np.int64))[None].cuda()
        x, y = ids[:, :-1], ids[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x, labels=y, compute_auxiliary_loss=bool(depth))
            ntp_sum += float(out["ntp_loss"]) * y.numel()
            n_tok += y.numel()
            if depth:
                mtp_sum += float(out["mtp_loss"]) * y.numel()
                mask = model._local_attention_mask(x)
                backbone = model.backbone_hidden_states(x, mask)
                ntp_arg = (model.norm(backbone) @ model.head_weight.t()).argmax(-1)       # predicts x[i+1]
                h = model.mtp_modules[0](backbone[:, :-1, :], model.embed_tokens(x[:, 1:]),
                                         attention_mask=mask[..., :-1, :-1] if mask is not None else None)
                mtp_arg = (model.norm(h) @ model.head_weight.t()).argmax(-1)             # predicts x[i+2]
                agree += int((mtp_arg == ntp_arg[:, 1:]).sum())
                drafts += mtp_arg.numel()
    return {"run": run_dir.name, "checkpoint": ckpt_dir.name, "mtp_depth": depth,
            "ntp_loss": ntp_sum / n_tok, "mtp_loss": (mtp_sum / n_tok) if depth else None,
            "accept": (agree / drafts) if drafts else None, "rows": int(len(idx))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--val-data", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    val = ShardSet.from_dir(args.val_data, split="validation")
    results = []
    for run in args.runs:
        r = measure(run, val, args.layers, args.rows, args.seed)
        print(json.dumps(r), flush=True)
        results.append(r)
    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
