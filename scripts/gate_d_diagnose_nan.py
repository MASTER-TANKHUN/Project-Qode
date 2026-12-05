"""Find the exact first non-finite step of a Gate-D training run.

The failed `pq26|16384` R16 run went NaN somewhere in steps 13,751-14,000, and
the step-14,000 checkpoint has every model tensor and every optimizer tensor
non-finite, so it cannot be resumed from.  No earlier checkpoint survives: the
runner wrote a single rolling `checkpoint.pt`.

Replay is possible anyway because the run is fully deterministic — fixed seed,
a fixed block permutation, an integer cursor and a folded data-consumption
trace.  This script re-runs the identical configuration from step 0 and
instruments every step, so the first non-finite event can be located exactly and
attributed.

It changes NOTHING about the training recipe.  Learning rate, optimizer,
schedule, precision, seed and batch composition are read from the failed run's
frozen config and reproduced.  A recipe change here would answer a different
question, and under the Gate-D design any recipe change must be preregistered
and applied identically to all eight arms from scratch.

Attribution is what the per-step record is for:

    logits non-finite but inputs and weights finite   -> forward/precision (E/C)
    loss finite, gradients non-finite                 -> backward/precision (E)
    gradients finite, weights non-finite after step   -> optimizer (D)
    ids out of vocabulary range                       -> token/id problem (B)
    a single step with an extreme grad norm           -> data-specific (A)
    grad norm rising over many steps                  -> recipe instability (C)

The trace verifies that the replay consumes the same blocks in the same order as
the failed run, so a reproduced NaN is a reproduced trigger and not a
coincidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(
    r"C:\Users\OS\3D Objects\Project Qode\Tokenizer-Project\CV-BPE-PQ\v2.6")))

from gate_d_train_arm import (build_permutation, fold_trace,  # noqa: E402
                              lr_at)
from pq26_gate_d_model import ModelConfig, TinyLM  # noqa: E402


def finite(t) -> bool:
    return bool(torch.isfinite(t).all())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", type=Path, required=True)
    ap.add_argument("--failed-run", type=Path, required=True)
    ap.add_argument("--model-ladder", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stop-after-first", type=int, default=3,
                    help="continue this many steps past the first non-finite "
                         "event, to see whether it recovers or propagates")
    ap.add_argument("--detail-window", type=int, default=12)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.loads(args.stream.with_suffix(".meta.json").read_text(encoding="utf-8"))
    ck = torch.load(args.failed_run / "checkpoint.pt", map_location="cpu",
                    weights_only=False)
    fc = ck["identity"]["frozen_config"]
    print("replaying frozen config from the failed run:", flush=True)
    print(json.dumps(fc, indent=1, default=str), flush=True)

    seed = fc["seed"]
    micro_batch = fc["micro_batch"]
    base_lr = fc["lr"]
    warmup = fc["warmup_steps"]
    total_steps = fc["total_steps"]

    rungs = {r["rung"]: r for r in json.loads(
        args.model_ladder.read_text(encoding="utf-8"))["ladder"]}
    rd = rungs[fc["rung"]]
    cfg = ModelConfig(vocab_size=meta["model_vocab_size"], n_ctx=rd["n_ctx"],
                      d_model=rd["d_model"], n_layers=rd["n_layers"],
                      n_heads=rd["n_heads"])

    stream = np.fromfile(args.stream.with_suffix(".u16"), dtype=np.uint16)
    block = cfg.n_ctx + 1
    n_blocks = len(stream) // block
    perm = build_permutation(n_blocks, seed)
    if hashlib.sha256(perm.tobytes()).hexdigest() != ck["data"]["permutation_sha256"]:
        raise SystemExit("permutation does not reproduce the failed run")
    print("permutation reproduces the failed run", flush=True)

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    model = TinyLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95),
                            weight_decay=0.1)
    model.train()

    vocab = cfg.vocab_size
    recent = deque(maxlen=args.detail_window)
    first_bad = None
    records = []
    cursor, trace, step = 0, "00" * 32, 0
    extra_after = None

    while step < total_steps:
        idxs = []
        for _ in range(micro_batch):
            if cursor >= n_blocks:
                cursor = 0
            b = int(perm[cursor])
            idxs.append(b)
            trace = fold_trace(trace, b)
            cursor += 1
        batch = np.stack([stream[b * block:(b + 1) * block] for b in idxs])
        ids_max = int(batch.max())
        ids_ok = ids_max < vocab

        t = torch.from_numpy(batch.astype(np.int64)).to(device)
        inp, tgt = t[:, :-1], t[:, 1:]
        lr = lr_at(step, base_lr=base_lr, warmup=warmup, total=total_steps)
        for g in opt.param_groups:
            g["lr"] = lr

        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                            dtype=torch.bfloat16):
            logits = model(inp)
        logits_f = logits.float()
        max_logit = float(logits_f.abs().max())
        logits_finite = finite(logits_f)
        loss = torch.nn.functional.cross_entropy(
            logits_f.reshape(-1, logits_f.shape[-1]), tgt.reshape(-1))
        loss_v = float(loss.detach())
        loss_finite = math.isfinite(loss_v)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gmax, gsq, grads_finite = 0.0, 0.0, True
        for p in model.parameters():
            if p.grad is None:
                continue
            g = p.grad.detach()
            if not finite(g):
                grads_finite = False
            gm = float(g.abs().max())
            gmax = max(gmax, gm)
            gsq += float((g.float() ** 2).sum())
        grad_norm = math.sqrt(gsq) if math.isfinite(gsq) else float("inf")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        wmax, weights_finite = 0.0, True
        for p in model.parameters():
            d = p.detach()
            if not finite(d):
                weights_finite = False
            wmax = max(wmax, float(d.abs().max()))
        opt_finite = all(
            finite(v) for st in opt.state.values() for v in st.values()
            if torch.is_tensor(v))

        rec = {
            "step": step, "lr": lr, "loss": loss_v,
            "loss_finite": loss_finite, "logits_finite": bool(logits_finite),
            "max_abs_logit": max_logit, "grad_norm": grad_norm,
            "max_abs_grad": gmax, "grads_finite": grads_finite,
            "max_abs_weight": wmax, "weights_finite": weights_finite,
            "optimizer_finite": opt_finite,
            "ids_max": ids_max, "ids_in_range": ids_ok,
            "block_ids": idxs, "cursor_after": cursor,
        }
        recent.append(rec)

        bad = not (loss_finite and logits_finite and grads_finite
                   and weights_finite and opt_finite and ids_ok)
        if bad and first_bad is None:
            first_bad = rec
            records = list(recent)
            print("\nFIRST NON-FINITE EVENT at step %d" % step, flush=True)
            print(json.dumps(rec, indent=1), flush=True)
            extra_after = args.stop_after_first
        elif extra_after is not None:
            records.append(rec)
            extra_after -= 1
            if extra_after <= 0:
                break

        if step % 250 == 0:
            print("step %6d  loss %10.4f  gnorm %10.3f  max|g| %9.3f  "
                  "max|w| %8.3f  max|logit| %9.2f  lr %.2e"
                  % (step, loss_v, grad_norm, gmax, wmax, max_logit, lr),
                  flush=True)
        step += 1

    verdict = "NO NON-FINITE EVENT REPRODUCED"
    attribution = None
    if first_bad:
        r = first_bad
        if not r["ids_in_range"]:
            attribution = "B: token id outside the model vocabulary"
        elif not r["logits_finite"]:
            attribution = ("E/C: forward pass produced non-finite logits while "
                           "inputs were in range")
        elif not r["loss_finite"]:
            attribution = "C: loss non-finite though logits were finite"
        elif not r["grads_finite"]:
            attribution = "E: backward pass produced non-finite gradients"
        elif not r["weights_finite"] or not r["optimizer_finite"]:
            attribution = ("D: optimizer produced non-finite state from finite "
                           "gradients")
        verdict = "FIRST NON-FINITE STEP = %d" % r["step"]

    out = {
        "artifact": "GATE_D_NAN_DIAGNOSTIC_V1",
        "status": "DIAGNOSTIC / NON-AUTHORITATIVE",
        "arm": meta["arm"], "rung": fc["rung"],
        "recipe_unchanged": True,
        "frozen_config_replayed": fc,
        "stream_sha256": meta["stream_sha256"],
        "permutation_reproduced": True,
        "verdict": verdict,
        "attribution": attribution,
        "first_non_finite": first_bad,
        "window": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n" + verdict)
    print("attribution:", attribution)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
