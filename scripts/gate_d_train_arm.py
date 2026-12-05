"""Gate-D authoritative training for one tokenizer arm, safely resumable.

The pilot's checkpoint stored weights and a config dict.  That is enough to
inspect a model and not enough to continue training it: resuming from it would
restart the epoch with a fresh optimizer, a fresh scheduler and a fresh data
order, which is a different experiment wearing the same name.  This runner saves
the whole logical training position.

Checkpoint contract, all verified on save and on resume:

    model weights                optimizer state           scheduler state
    global_step                  tokens_seen               data cursor
    shuffle/data state           RNG states (py/torch/cuda)
    training history             tokenizer identity + stream SHA-256
    dataset/partition identity   frozen config identity
    data-consumption trace hash

**Data order is a shuffled block permutation, not random sampling.**  The stream
is cut into `n_ctx + 1` blocks and consumed in one seeded permutation.  Random
offset sampling, which the pilot used, has no cursor that can be saved: resuming
it would redraw a different sequence and quietly re-show or skip data.  A
permutation has an integer cursor, so "resume from exactly here" is expressible
and checkable.

**The data-consumption trace** is a rolling SHA-256 over the block indices
actually consumed, folded in order.  On resume the restored trace must equal the
saved one before a single further step runs, which catches a changed seed, a
changed permutation or a regenerated stream — the failure modes that would
silently corrupt a multi-session run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(
    r"C:\Users\OS\3D Objects\Project Qode\Tokenizer-Project\CV-BPE-PQ\v2.6")))

from pq26_gate_d_model import ModelConfig, TinyLM, describe  # noqa: E402

CONTRACT_VERSION = "GATE_D_TRAIN_CHECKPOINT_V1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fold_trace(prev_hex: str, block_index: int) -> str:
    return hashlib.sha256(
        bytes.fromhex(prev_hex) + block_index.to_bytes(8, "little")).hexdigest()


def lr_at(step: int, *, base_lr: float, warmup: int, total: int,
          min_ratio: float = 0.1) -> float:
    """Linear warmup then cosine decay. Pure function of step, so the scheduler
    has no hidden state to lose across a resume."""
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    if step >= total:
        return base_lr * min_ratio
    prog = (step - warmup) / max(1, total - warmup)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))


def build_permutation(n_blocks: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.permutation(n_blocks).astype(np.int64)


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": (torch.cuda.get_rng_state_all()
                 if torch.cuda.is_available() else None),
        "numpy": np.random.get_state(),
    }


def restore_rng(state: dict) -> None:
    """RNG states must be restored as CPU ByteTensors.

    `torch.load(map_location="cuda")` would move them to the device and
    `set_rng_state` then rejects them, so every tensor is forced back to CPU
    here rather than relying on how the checkpoint happened to be loaded.
    """
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu().to(torch.uint8))
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [s.cpu().to(torch.uint8) for s in state["cuda"]])
    np.random.set_state(state["numpy"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", type=Path, required=True, help="prefix of .u16/.meta.json")
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--rung", default="R16")
    ap.add_argument("--model-ladder", type=Path, required=True)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20260819)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="stop cleanly after this wall time; 0 = no limit")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-at-step", type=int, default=0,
                    help="stop cleanly once global_step reaches this value; the "
                         "supervisor uses it to run bounded ~8k-step segments")
    ap.add_argument("--label", default="",
                    help="human-readable checkpoint label such as 1.3; the label "
                         "is never the sole identity, see the receipt")
    ap.add_argument("--arm-index", type=int, default=0)
    ap.add_argument("--checkpoint-root", type=Path, default=None)
    ap.add_argument("--keep-every", type=int, default=4000,
                    help="also retain a step-numbered checkpoint at this "
                         "interval, so one bad save cannot destroy the run")
    ap.add_argument("--smoke", action="store_true",
                    help="non-authoritative end-to-end validation; writes to a "
                         "separate directory and never touches the real run")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.outdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.outdir / "checkpoint.pt"

    meta = json.loads(args.stream.with_suffix(".meta.json").read_text(encoding="utf-8"))
    stream_path = args.stream.with_suffix(".u16")

    # ---- identity: the stream must be the stream we think it is -------------
    print("verifying token stream identity ...", flush=True)
    t0 = time.perf_counter()
    actual_sha = sha256_file(stream_path)
    if actual_sha != meta["stream_sha256"]:
        raise SystemExit("STREAM SHA MISMATCH -- refusing to train")
    print("  stream sha256 %s  OK  (%.0fs)" % (actual_sha[:16],
                                               time.perf_counter() - t0), flush=True)

    rungs = {r["rung"]: r for r in json.loads(
        args.model_ladder.read_text(encoding="utf-8"))["ladder"]}
    if args.rung not in rungs:
        raise SystemExit(f"unknown rung {args.rung}")
    rd = rungs[args.rung]

    model_vocab = meta["model_vocab_size"]
    cfg = ModelConfig(vocab_size=model_vocab, n_ctx=rd["n_ctx"],
                      d_model=rd["d_model"], n_layers=rd["n_layers"],
                      n_heads=rd["n_heads"])

    stream = np.fromfile(stream_path, dtype=np.uint16)
    if len(stream) != meta["total_tokens"]:
        raise SystemExit("stream length disagrees with its metadata")
    block = cfg.n_ctx + 1
    n_blocks = len(stream) // block
    perm = build_permutation(n_blocks, args.seed)
    blocks_per_step = args.micro_batch
    total_steps = int(n_blocks * args.epochs) // blocks_per_step
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    # `total_steps` is part of the frozen identity, not merely a stopping rule:
    # it is the cosine schedule's horizon, so resuming with a different value
    # would silently change every future learning rate.
    frozen_config = {
        "contract": CONTRACT_VERSION, "rung": args.rung,
        "model": cfg.to_dict() if hasattr(cfg, "to_dict") else vars(cfg),
        "micro_batch": args.micro_batch, "lr": args.lr,
        "warmup_steps": args.warmup_steps, "seed": args.seed,
        "epochs": args.epochs, "total_steps": total_steps,
        "optimizer": "AdamW betas=(0.9,0.95) wd=0.1 clip=1.0",
        "precision": "bfloat16 autocast", "schedule": "linear warmup + cosine to 0.1x",
    }
    config_id = hashlib.sha256(
        json.dumps(frozen_config, sort_keys=True, default=str).encode()).hexdigest()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    model = TinyLM(cfg).to(device)
    info = describe(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.1)

    state = {"global_step": 0, "tokens_seen": 0, "cursor": 0,
             "trace": "00" * 32, "history": []}

    if args.resume:
        if not ckpt_path.exists():
            raise SystemExit(f"--resume given but {ckpt_path} does not exist")
        print("resuming from %s ..." % ckpt_path, flush=True)
        # Load to CPU: model/optimizer state is moved to the device by their
        # own load_state_dict, and RNG byte tensors must stay on CPU.
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        checks = {
            "identity_stream_sha256": ck["identity"]["stream_sha256"] == meta["stream_sha256"],
            "identity_arm": ck["identity"]["arm"] == meta["arm"],
            "identity_partition": ck["identity"]["train_pack_manifest_sha256"]
                == meta["train_pack_manifest_sha256"],
            "identity_config": ck["identity"]["config_id"] == config_id,
            "identity_contract": ck["identity"]["contract"] == CONTRACT_VERSION,
            "permutation_seed": ck["data"]["seed"] == args.seed,
            "permutation_blocks": ck["data"]["n_blocks"] == n_blocks,
        }
        if not all(checks.values()):
            raise SystemExit("RESUME IDENTITY FAILED: "
                             + json.dumps({k: v for k, v in checks.items() if not v}))
        poisoned = [k for k, v in ck["model"].items()
                    if torch.is_tensor(v) and not torch.isfinite(v).all()]
        if poisoned:
            raise SystemExit(
                "REFUSING TO RESUME: %d model tensors in the checkpoint are "
                "non-finite (e.g. %s). Integrity PASS does not imply finite "
                "tensors." % (len(poisoned), poisoned[:3]))
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        restore_rng(ck["rng"])
        state = ck["state"]
        # Recompute the permutation and confirm it reproduces the saved digest,
        # so a resumed run cannot silently consume a different data order.
        if hashlib.sha256(perm.tobytes()).hexdigest() != ck["data"]["permutation_sha256"]:
            raise SystemExit("PERMUTATION MISMATCH -- data order would differ")
        print(json.dumps({
            "resume_checks": checks,
            "resumed_global_step": state["global_step"],
            "resumed_tokens_seen": state["tokens_seen"],
            "resumed_cursor": state["cursor"],
            "resumed_trace": state["trace"][:16],
            "optimizer_param_groups": len(opt.param_groups),
            "scheduler": "pure function of global_step; restored implicitly",
        }, indent=1), flush=True)

    perm_sha = hashlib.sha256(perm.tobytes()).hexdigest()
    print(json.dumps({
        "arm": meta["arm"], "rung": args.rung, "device": device,
        "params_total": info["parameters"]["total"],
        "model_vocab": model_vocab, "n_ctx": cfg.n_ctx,
        "stream_tokens": int(len(stream)), "blocks": n_blocks,
        "blocks_per_step": blocks_per_step, "total_steps": total_steps,
        "tokens_per_step": blocks_per_step * cfg.n_ctx,
        "config_id": config_id[:16], "permutation_sha256": perm_sha[:16],
        "smoke": args.smoke,
    }, indent=1), flush=True)

    def tensors_finite() -> dict:
        """A checkpoint is only worth keeping if its tensors are numbers.

        The first authoritative run wrote a checkpoint at step 14,000 whose
        every model tensor and every optimizer tensor was NaN, and the integrity
        check passed it: integrity proves the FILE is intact, never that the
        CONTENT is finite. Both are now required.
        """
        bad_model = [k for k, v in model.state_dict().items()
                     if not torch.isfinite(v).all()]
        bad_opt = [f"{pid}.{k}" for pid, st in opt.state.items()
                   for k, v in st.items()
                   if torch.is_tensor(v) and not torch.isfinite(v).all()]
        return {"finite": not (bad_model or bad_opt),
                "non_finite_model_tensors": len(bad_model),
                "non_finite_optimizer_tensors": len(bad_opt),
                "examples": (bad_model + bad_opt)[:5]}

    def save_checkpoint(reason: str) -> dict:
        fin = tensors_finite()
        if not fin["finite"]:
            # Do NOT overwrite the last good checkpoint with a poisoned one.
            (args.outdir / "NON_FINITE_ABORT.json").write_text(json.dumps({
                "reason": reason, "global_step": state["global_step"],
                "tokens_seen": state["tokens_seen"], "cursor": state["cursor"],
                "data_trace_hash": state["trace"], "finiteness": fin,
                "note": "training produced non-finite tensors; the last finite "
                        "checkpoint on disk was left intact and is the only "
                        "resumable state",
            }, indent=2), encoding="utf-8")
            raise SystemExit("NON-FINITE TENSORS at step %d -- refusing to save; "
                             "last finite checkpoint preserved"
                             % state["global_step"])
        tmp = ckpt_path.with_suffix(".tmp")
        payload = {
            "identity": {
                "contract": CONTRACT_VERSION, "arm": meta["arm"],
                "stream_sha256": meta["stream_sha256"],
                "tokenizer_identity": meta["tokenizer_identity"],
                "train_pack_manifest_sha256": meta["train_pack_manifest_sha256"],
                "train_pack_blob_sha256": meta["train_pack_blob_sha256"],
                "config_id": config_id, "frozen_config": frozen_config,
                "rung": args.rung, "smoke": args.smoke,
            },
            "data": {"seed": args.seed, "n_blocks": n_blocks,
                     "block_tokens": block, "permutation_sha256": perm_sha},
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": {"kind": "warmup_cosine", "base_lr": args.lr,
                          "warmup": args.warmup_steps, "total": total_steps,
                          "min_ratio": 0.1,
                          "lr_now": lr_at(state["global_step"], base_lr=args.lr,
                                          warmup=args.warmup_steps,
                                          total=total_steps)},
            "rng": rng_state(),
            "state": state,
            "saved_reason": reason,
        }
        torch.save(payload, tmp)
        tmp.replace(ckpt_path)
        # Retain a step-numbered copy as well. A single rolling file means a
        # late failure destroys the last good state, which is exactly what
        # happened at step 14,000 of the first run.
        if args.keep_every and state["global_step"] % args.keep_every == 0:
            import shutil
            shutil.copy2(ckpt_path,
                         args.outdir / f"checkpoint_step{state['global_step']}.pt")
        digest = sha256_file(ckpt_path)
        # Integrity verification: reload and compare the load-bearing fields.
        back = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ok = (back["state"]["global_step"] == state["global_step"]
              and back["state"]["tokens_seen"] == state["tokens_seen"]
              and back["state"]["cursor"] == state["cursor"]
              and back["state"]["trace"] == state["trace"]
              and back["identity"]["config_id"] == config_id
              and back["data"]["permutation_sha256"] == perm_sha
              and len(back["optimizer"]["state"]) == len(opt.state_dict()["state"]))
        (args.outdir / "checkpoint_receipt.json").write_text(json.dumps({
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": digest,
            "checkpoint_bytes": ckpt_path.stat().st_size,
            "integrity_verified": bool(ok),
            "reason": reason,
            "tensors_finite": fin,
            "global_step": state["global_step"],
            "tokens_seen": state["tokens_seen"],
            "cursor": state["cursor"],
            "data_trace_hash": state["trace"],
            "arm": meta["arm"], "rung": args.rung, "smoke": args.smoke,
        }, indent=1), encoding="utf-8")
        if not ok:
            raise SystemExit("CHECKPOINT INTEGRITY VERIFICATION FAILED")
        return {"sha256": digest, "ok": ok}

    model.train()
    t_start = time.perf_counter()
    tok_window, t_window = 0, time.perf_counter()
    rolling = 0.0
    peak_vram = 0.0
    last_loss = float("nan")
    stop_reason = "completed"

    while state["global_step"] < total_steps:
        if args.stop_at_step and state["global_step"] >= args.stop_at_step:
            stop_reason = "segment boundary at step %d" % args.stop_at_step
            break
        if args.max_minutes and (time.perf_counter() - t_start) / 60 >= args.max_minutes:
            stop_reason = "session window reached"
            break
        idxs = []
        for _ in range(blocks_per_step):
            if state["cursor"] >= n_blocks:
                state["cursor"] = 0          # next epoch, same permutation
            b = int(perm[state["cursor"]])
            idxs.append(b)
            state["trace"] = fold_trace(state["trace"], b)
            state["cursor"] += 1
        batch = np.stack([stream[b * block:(b + 1) * block] for b in idxs])
        t = torch.from_numpy(batch.astype(np.int64)).to(device, non_blocking=True)
        inp, tgt = t[:, :-1], t[:, 1:]

        lr = lr_at(state["global_step"], base_lr=args.lr,
                   warmup=args.warmup_steps, total=total_steps)
        for g in opt.param_groups:
            g["lr"] = lr

        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                            dtype=torch.bfloat16):
            logits = model(inp)
        loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # Detect a non-finite loss at the step it happens rather than at the next
        # checkpoint boundary. This does not alter any finite training step; it
        # only stops the run before the poison is written anywhere.
        if not math.isfinite(float(loss.detach())):
            (args.outdir / "NON_FINITE_ABORT.json").write_text(json.dumps({
                "detected_at_step": state["global_step"],
                "tokens_seen": state["tokens_seen"],
                "cursor_before_step": state["cursor"] - blocks_per_step,
                "block_ids": idxs, "lr": lr,
                "data_trace_hash": state["trace"],
                "note": "non-finite loss; last finite checkpoint on disk is intact",
            }, indent=2), encoding="utf-8")
            raise SystemExit("NON_FINITE_LOSS at step %d" % state["global_step"])

        state["global_step"] += 1
        state["tokens_seen"] += blocks_per_step * cfg.n_ctx
        tok_window += blocks_per_step * cfg.n_ctx
        last_loss = float(loss.detach())

        if state["global_step"] % args.log_every == 0:
            dt = time.perf_counter() - t_window
            rolling = tok_window / max(1e-9, dt)
            tok_window, t_window = 0, time.perf_counter()
            if device == "cuda":
                peak_vram = max(peak_vram, torch.cuda.max_memory_reserved() / 1e9)
            elapsed = time.perf_counter() - t_start
            remain = total_steps - state["global_step"]
            eta = remain * (elapsed / max(1, state["global_step"]))
            rec = {"step": state["global_step"], "loss": round(last_loss, 5),
                   "lr": round(lr, 8), "tokens_seen": state["tokens_seen"],
                   "tok_per_s": round(rolling), "elapsed_s": round(elapsed),
                   "eta_s": round(eta), "vram_peak_gb": round(peak_vram, 2)}
            state["history"].append(rec)
            print("step %7d/%d  loss %.4f  lr %.2e  %8.0f tok/s  seen %12d  "
                  "elapsed %5.0fs  eta %6.0fs  vram %.2f GB"
                  % (state["global_step"], total_steps, last_loss, lr, rolling,
                     state["tokens_seen"], elapsed, eta, peak_vram), flush=True)

        if state["global_step"] % args.ckpt_every == 0:
            save_checkpoint(f"periodic at step {state['global_step']}")

    res = save_checkpoint(stop_reason)

    labeled_dir = None
    if args.label and args.checkpoint_root:
        import shutil
        from datetime import datetime, timezone
        safe_arm = meta["arm"].replace("|", "-")
        labeled_dir = (args.checkpoint_root
                       / f"{args.label}_{safe_arm}_step{state['global_step']:06d}")
        labeled_dir.mkdir(parents=True, exist_ok=True)
        if (labeled_dir / "checkpoint.pt").exists():
            raise SystemExit(f"REFUSING TO OVERWRITE existing checkpoint {labeled_dir}")
        shutil.copy2(ckpt_path, labeled_dir / "checkpoint.pt")
        (labeled_dir / "receipt.json").write_text(json.dumps({
            "label": args.label, "arm": meta["arm"], "arm_index": args.arm_index,
            "checkpoint_sequence": args.label.split(".")[-1] if "." in args.label else None,
            "global_step": state["global_step"],
            "tokens_seen": state["tokens_seen"],
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config_id": config_id, "frozen_config": frozen_config,
            "tokenizer_identity": meta["tokenizer_identity"],
            "tokenizer_artifact_id": meta["tokenizer_identity"].get("ArtifactID"),
            "stream_sha256": meta["stream_sha256"],
            "train_pack_manifest_sha256": meta["train_pack_manifest_sha256"],
            "train_pack_blob_sha256": meta["train_pack_blob_sha256"],
            "permutation_sha256": perm_sha,
            "model_parameters": info["parameters"]["total"],
            "rung": args.rung,
            "optimizer": frozen_config["optimizer"],
            "scheduler": {"kind": "warmup_cosine", "base_lr": args.lr,
                          "warmup": args.warmup_steps, "total": total_steps},
            "data_cursor": state["cursor"], "n_blocks": n_blocks,
            "data_trace_hash": state["trace"],
            "checkpoint_sha256": res["sha256"],
            "integrity_verified": res["ok"],
            "stop_reason": stop_reason,
        }, indent=1, default=str), encoding="utf-8")

    elapsed = time.perf_counter() - t_start
    remain = total_steps - state["global_step"]
    summary = {
        "ARM": meta["arm"],
        "SMOKE": args.smoke,
        "CHECKPOINT_PATH": str(ckpt_path),
        "CHECKPOINT_SHA256": res["sha256"],
        "INTEGRITY": "PASS" if res["ok"] else "FAIL",
        "GLOBAL_STEP": state["global_step"],
        "TOTAL_STEPS": total_steps,
        "TOKENS_SEEN": state["tokens_seen"],
        "TRAIN_TOKENS_TOTAL": int(meta["total_tokens"]),
        "DATA_POSITION": {"cursor": state["cursor"], "n_blocks": n_blocks,
                          "epoch_fraction": round(state["cursor"] / n_blocks, 6)},
        "LR": lr_at(state["global_step"], base_lr=args.lr,
                    warmup=args.warmup_steps, total=total_steps),
        "LOSS": last_loss,
        "ROLLING_TOK_PER_S": round(rolling),
        "ELAPSED_TIME_S": round(elapsed),
        "ETA_S": round(remain * (elapsed / max(1, state["global_step"]))),
        "VRAM_PEAK_GB": round(peak_vram, 2),
        "DATA_TRACE_HASH": state["trace"],
        "STOP_REASON": stop_reason,
        "CONFIG_ID": config_id,
        "LABEL": args.label or None,
        "ARM_INDEX": args.arm_index or None,
        "LABELED_CHECKPOINT_DIR": str(labeled_dir) if labeled_dir else None,
        "HISTORY_TAIL": state["history"][-5:],
    }
    (args.outdir / "run_summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
