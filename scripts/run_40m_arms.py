#!/usr/bin/env python3
r"""The 40M seven-arm protocol — resolve the shapes, preregister, run, compare.

Source: ``HANDOFF_TO_M2_PIPELINE.md`` §4, which offers seven arms and says
plainly that they are a proposal, not an order. Two are changed here and the
changes are recorded rather than absorbed:

**A4 measures 2048 -> 1024, not 1024 -> 2048.** The handoff assumed the
reference arm inherits the probe stack's 1024 context. Our ladder declares 2048
for the 40M rung and the shards are packed at 2048, so the reference *is* 2048
and A4 is the cheaper half. The quantity measured — what the 1024<->2048 step
costs in memory and throughput at a cheap rung — is identical either way, and
this direction keeps A1 equal to the config the ladder actually declares.

**A6 is EPOCH-9, not EPOCH-3.** As written, A5 ("one third of the data, equal
steps") and A6 ("one third of the data, three passes, equal steps") are the same
run: at a fixed step count, using a third of the data *is* three epochs over it.
Running both would have bought one data point at twice the price. A6 is moved to
one ninth, so A1/A5/A6 give repetition factors 1/3/9 — three points on the curve
whose shape decides whether the 676M rung is reachable at all (it would need
~29 epochs at Chinchilla). §16.4 of ``10_COQTOK_V6.md`` makes exactly this
methodological point about fitting a function rather than picking a constant
from one measurement.

Everything else is fixed across arms: tokenizer, corpus, step count, LR horizon,
optimizer, seed. That is Protocol B.

    python scripts/run_40m_arms.py --data <shard dir> --plan     # resolve + preregister
    python scripts/run_40m_arms.py --data <shard dir> --run      # execute sequentially
    python scripts/run_40m_arms.py --data <shard dir> --run A3   # one arm
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from model.config import rung  # noqa: E402

RESULTS = REPO / "results" / "m2_arms_40m"
HEAD_DIM = 64
N_KV_HEADS = 2


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def total_params(d: int, layers: int, ffn: int, vocab: int) -> int:
    """Tied embedding, GQA, SwiGLU, two RMSNorms per block plus a final norm."""
    kv_dim = N_KV_HEADS * HEAD_DIM
    per_layer = 2 * d * d + 2 * d * kv_dim + 3 * d * ffn + 2 * d
    return vocab * d + layers * per_layer + d


def match_shape(layers: int, d: int, target: int, vocab: int) -> dict[str, int]:
    """Given a depth and a width, solve ffn_hidden to land on the target size.

    Depth arms are only interpretable if size is held constant, so something has
    to absorb the change. ffn_hidden is the right absorber: it is the one shape
    that does not also change head count, head dim, or the KV cache, so the arm
    still differs from the reference in depth and width alone.
    """
    kv_dim = N_KV_HEADS * HEAD_DIM
    fixed = vocab * d + d + layers * (2 * d * d + 2 * d * kv_dim + 2 * d)
    ffn = max(64, int(round((target - fixed) / (layers * 3 * d) / 64)) * 64)
    return {
        "n_layers": layers,
        "d_model": d,
        "ffn_hidden": ffn,
        "n_heads": d // HEAD_DIM,
        "head_dim": HEAD_DIM,
        "n_kv_heads": N_KV_HEADS,
        "params": total_params(d, layers, ffn, vocab),
    }


def build_arms(vocab: int, steps: int, peak_lr: float, base: Any, n_shards: int) -> list[dict[str, Any]]:
    ref_ffn = base.ffn_hidden
    target = total_params(base.d_model, base.n_layers, ref_ffn, vocab)

    reference = {
        "n_layers": base.n_layers, "d_model": base.d_model, "ffn_hidden": ref_ffn,
        "n_heads": base.n_heads, "head_dim": base.head_dim, "n_kv_heads": base.n_kv_heads,
        "params": target,
    }
    shallow = match_shape(base.n_layers // 2, 512, target, vocab)
    deep = match_shape(base.n_layers * 2, 256, target, vocab)

    third = max(1, round(n_shards / 3))
    ninth = max(1, round(n_shards / 9))

    return [
        {
            "arm": "A1", "name": "REFERENCE",
            "why": "the anchor; every other arm is read against it",
            "shape": reference, "steps": steps, "peak_lr": peak_lr,
            "seq_len": base.native_context, "shard_limit": None, "varies": "nothing",
        },
        {
            "arm": "A2", "name": "DEPTH-SHALLOW",
            "why": "10_COQTOK_V6 §16: quality saturates at L=8-16 while cost does not",
            "shape": shallow, "steps": steps, "peak_lr": peak_lr,
            "seq_len": base.native_context, "shard_limit": None, "varies": "depth (half), width to match size",
        },
        {
            "arm": "A3", "name": "DEPTH-DEEP",
            "why": "the other side of the same curve; burden of proof sits on depth",
            "shape": deep, "steps": steps, "peak_lr": peak_lr,
            "seq_len": base.native_context, "shard_limit": None, "varies": "depth (double), width to match size",
        },
        {
            "arm": "A4", "name": "CTX-1024",
            "why": "price of context at a cheap rung, before paying it at an expensive one",
            "shape": reference, "steps": steps, "peak_lr": peak_lr,
            "seq_len": 1024, "shard_limit": None, "varies": "context length",
        },
        {
            "arm": "A5", "name": "DATA-33",
            "why": "does 3x less unique data cost anything at equal steps?",
            "shape": reference, "steps": steps, "peak_lr": peak_lr,
            "seq_len": base.native_context, "shard_limit": third, "varies": "unique data (1/3, ~3 epochs)",
        },
        {
            "arm": "A6", "name": "EPOCH-9",
            "why": "third point on the repetition curve; 676M would need ~29 epochs",
            "shape": reference, "steps": steps, "peak_lr": peak_lr,
            "seq_len": base.native_context, "shard_limit": ninth, "varies": "unique data (1/9, ~9 epochs)",
        },
        {
            "arm": "A7", "name": "LR-SENSITIVITY",
            "why": "if this moves more than A2/A3, every depth result is hyperparameter noise",
            "shape": reference, "steps": steps, "peak_lr": peak_lr * 2,
            "seq_len": base.native_context, "shard_limit": None, "varies": "peak LR (x2)",
        },
    ]


READOUT = """\
Preregistered read-out criteria. Written before any arm ran; changing them
after seeing results invalidates the comparison.

  A7 (LR) moves >= the A2/A3 gap   -> the depth result is hyperparameter noise.
                                      Per-arm LR tuning is required before any
                                      depth claim. This check comes FIRST.
  A5 ~= A1                          -> unique data is not the bottleneck;
                                      spend on diversity, not volume.
  A6 ~= A1                          -> repetition is cheap; the 676M rung is
                                      reachable on this corpus.
  A6 clearly worse                  -> 676M does not belong in the ladder until
                                      the corpus grows.
  A4 vs A1                          -> the memory/throughput price of 2048 over
                                      1024, measured rather than assumed.
  |delta| < 0.5%                    -> read as a tie. Scores are per-arm files,
                                      so there is no cross-arm confidence
                                      interval to appeal to.
"""


def command_for(arm: dict[str, Any], data: Path, val: Path | None, run_dir: Path,
                lr_provenance: str, micro_batch: int, seed: int,
                global_batch_tokens: int) -> list[str]:
    shape = arm["shape"]
    # Scale micro-batch inversely with context so every arm puts the same number
    # of tokens through each micro-step. Holding micro-batch constant instead
    # would halve A4's per-kernel work and charge the difference to "context",
    # which is the one thing A4 is supposed to measure cleanly.
    micro_batch = micro_batch * (2048 // arm["seq_len"])
    cmd = [
        sys.executable, str(REPO / "scripts" / "train_pqode.py"),
        "--rung", "40M",
        "--data", str(data),
        "--run-dir", str(run_dir),
        "--run-id", f"{arm['arm']}_{arm['name']}",
        "--steps", str(arm["steps"]),
        "--micro-batch", str(micro_batch),
        "--global-batch-tokens", str(global_batch_tokens),
        "--peak-lr", f"{arm['peak_lr']:g}",
        "--lr-provenance", lr_provenance,
        "--seed", str(seed),
        "--layers", str(shape["n_layers"]),
        "--d-model", str(shape["d_model"]),
        "--ffn-hidden", str(shape["ffn_hidden"]),
        "--n-heads", str(shape["n_heads"]),
        "--head-dim", str(shape["head_dim"]),
        "--n-kv-heads", str(shape["n_kv_heads"]),
        "--checkpoint-interval", "1000",
        "--log-every", "50",
        "--eval-every", "500",
    ]
    if val:
        cmd += ["--val-data", str(val)]
    if arm["shard_limit"]:
        cmd += ["--shard-limit", str(arm["shard_limit"])]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="train shard directory (2048)")
    ap.add_argument("--data-1024", type=Path, default=None,
                    help="train shards repacked to 1024, for A4; see repack_context.py")
    ap.add_argument("--val-data", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, default=RESULTS)
    ap.add_argument("--steps", type=int, default=None,
                    help="explicit step count; by default derived from --tokens-per-param")
    ap.add_argument(
        "--tokens-per-param", type=float, default=22.0,
        help="token budget as a multiple of ACTUAL parameters (not the rung name). "
             "22 by project decision, 2026-08-22 -- Chinchilla's 20 plus a margin. "
             "At 40M that is 553.9M tokens per arm, ~3.0 h on this card.",
    )
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument(
        "--global-batch-tokens", type=int, default=131072,
        help="tokens per optimizer step (§9A.2 counts batch in tokens, not sequences). "
             "The ladder declares 393,216 for the 40M rung, which at these step counts "
             "would make one arm a 15-hour run; 131,072 x 2,000 steps = 262M tokens = "
             "10.4 tok/param, above the 5.8 the §16 depth experiment used to rank "
             "depths, and below Chinchilla's 504M. Raise --steps to 4,000 for Chinchilla.",
    )
    ap.add_argument("--peak-lr", type=float, default=6e-4)
    ap.add_argument("--lr-provenance", default=None)
    ap.add_argument("--seed", type=int, default=20260822)
    ap.add_argument("--plan", action="store_true", help="resolve shapes, write preregistration, exit")
    ap.add_argument("--run", nargs="*", default=None, help="execute; optionally name specific arms")
    args = ap.parse_args()

    base = rung("40M").model
    vocab = 16384  # QTok-16k; asserted against the shards by train_pqode.py

    n_shards = len(sorted(args.data.glob("train_*.bin"))) if args.data.is_dir() else 0
    if not n_shards:
        print(f"FATAL: no train_*.bin under {args.data}", file=sys.stderr)
        return 2

    ref_params = total_params(base.d_model, base.n_layers, base.ffn_hidden, vocab)
    if args.steps is None:
        budget = int(args.tokens_per_param * ref_params)
        args.steps = max(1, round(budget / args.global_batch_tokens))

    provenance = args.lr_provenance or (
        f"NOT SWEPT — {args.peak_lr:g} carried from the integration gate; §8.1.1 sweep still owed. "
        f"Arm A7 exists precisely because this value is unjustified."
    )
    arms = build_arms(vocab, args.steps, args.peak_lr, base, n_shards)
    tokens_per_step = args.global_batch_tokens
    print("=" * 78)
    print(f"40M SEVEN-ARM PROTOCOL   steps={args.steps:,}  micro={args.micro_batch}  "
          f"batch {tokens_per_step:,} tok/step  "
          f"~{args.steps * tokens_per_step / 1e6:,.0f}M tokens/arm "
          f"({args.steps * tokens_per_step / arms[0]['shape']['params']:.1f} tok/param)")
    print(f"budget rule: {args.tokens_per_param}x actual params "
          f"({ref_params:,}) = {args.tokens_per_param * ref_params / 1e6:,.1f}M tokens")
    print(f"data: {args.data}  ({n_shards} train shards)")
    print("=" * 78)
    print(f"{'arm':4} {'name':16} {'L':>3} {'d':>5} {'ffn':>5} {'H':>3} {'params':>12} "
          f"{'ctx':>5} {'shards':>7}  varies")
    for arm in arms:
        shape = arm["shape"]
        delta = shape["params"] / arms[0]["shape"]["params"] - 1
        print(f"{arm['arm']:4} {arm['name']:16} {shape['n_layers']:>3} {shape['d_model']:>5} "
              f"{shape['ffn_hidden']:>5} {shape['n_heads']:>3} {shape['params']:>12,} "
              f"{arm['seq_len']:>5} {str(arm['shard_limit'] or n_shards):>7}  "
              f"{arm['varies']}  ({delta:+.2%})")
    print()
    print(READOUT)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    prereg = {
        "protocol": "PQODE_M2_40M_ARMS_V1",
        "written_utc": now_utc(),
        "fixed_across_arms": {
            "tokenizer": "QTok-16k@V2",
            "data": str(args.data),
            "steps": args.steps,
            "tokens_per_step": tokens_per_step,
            "tokens_per_param": args.tokens_per_param,
            "actual_params_reference_arm": ref_params,
            "seed": args.seed,
            "optimizer": "AdamW b(0.9,0.95) wd 0.1 on 2D weights, clip 1.0 (§9A.1)",
            "schedule": "linear warmup -> cosine to 10% of peak",
        },
        "peak_lr": args.peak_lr,
        "lr_provenance": provenance,
        "deviations_from_handoff_section_4": [
            "A4 measures 2048->1024 rather than 1024->2048; same quantity, and it "
            "keeps A1 equal to the config the ladder declares.",
            "A6 is EPOCH-9 rather than EPOCH-3, because at fixed steps A5 and A6 as "
            "written are the same run. A1/A5/A6 now give repetition 1/3/9.",
        ],
        "readout_criteria": READOUT,
        "arms": arms,
    }
    (args.run_dir / "PREREGISTRATION.json").write_text(
        json.dumps(prereg, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"preregistration -> {args.run_dir / 'PREREGISTRATION.json'}")

    if args.plan or args.run is None:
        return 0

    wanted = set(args.run) if args.run else None
    results: dict[str, Any] = {}
    for arm in arms:
        if wanted and arm["arm"] not in wanted:
            continue
        data = args.data
        if arm["arm"] == "A4":
            if not args.data_1024:
                print(f"\n[{arm['arm']}] SKIP — needs --data-1024 (run repack_context.py first)")
                results[arm["arm"]] = {"status": "SKIP", "reason": "no 1024 shards"}
                continue
            data = args.data_1024
        cmd = command_for(arm, data, args.val_data, args.run_dir, provenance,
                          args.micro_batch, args.seed, args.global_batch_tokens)
        print(f"\n{'=' * 78}\n[{arm['arm']} {arm['name']}] {' '.join(cmd[1:])}\n{'=' * 78}", flush=True)
        started = time.time()
        proc = subprocess.run(cmd, cwd=REPO)
        elapsed = time.time() - started
        results[arm["arm"]] = {
            "status": "PASS" if proc.returncode == 0 else "FAIL",
            "returncode": proc.returncode,
            "minutes": round(elapsed / 60, 1),
        }
        print(f"[{arm['arm']}] {results[arm['arm']]['status']} in {elapsed/60:.1f} min", flush=True)

    (args.run_dir / "ARM_RESULTS.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("\n" + json.dumps(results, indent=2, sort_keys=True))
    return 0 if all(r.get("status") == "PASS" for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
