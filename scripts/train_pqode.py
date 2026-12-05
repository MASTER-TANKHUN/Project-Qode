"""Entry point for M2 training runs, and the Stage A smoke test.

    python scripts/train_pqode.py --rung 40M --data results/shards/train --steps 1000 \
        --peak-lr 6e-4 --lr-provenance "sweep 2026-08-15, §8.1.1"

    python scripts/train_pqode.py --rung 40M --smoke --steps 20

`--smoke` synthesizes random shards and runs a short loop. It proves the factory
turns -- shapes, memory, throughput, checkpointing -- without pretending to be
training: the data is noise, so the loss stays at ln(V) and is meaningless. It
exists because master plan §16 Stage A must pass before there is any real data,
and PQ2.6 Gate D has not selected a tokenizer yet.

Every run refuses to start without an explicit peak LR and an explicit statement
of where that LR came from (§9A.1, §8.1.1).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.harness import EvalConfig, format_sanity, held_out_loss, run_sanity_suite
from model.config import rung
from model.coqtok_v7 import build_coqtok_v7_40m, spec_receipt
from model.transformer import build_model
from train.checkpoint import CheckpointStore
from train.coqtok_v7_data import (
    CoQTokV7DataError,
    assess_section15_data_axis,
    combine_with_grounded_overlays,
)
from train.data_loader import LoaderConfig, ShardDataLoader
from train.manifest import build_manifest
from train.optim import OptimConfig, build_optimizer, warmup_steps_for
from train.shards import Shard, ShardSet, check_receipt_and_hashes, write_shard
from train.trainer import Trainer, TrainerConfig


def synth_shards(directory: Path, *, n_seq: int, seq_len: int, vocab: int, split: str) -> ShardSet:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"synth_{split}"
    if not path.with_suffix(".json").exists():
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([1, len(split)])))
        seqs = (rng.integers(0, vocab, (n_seq, seq_len))).tolist()
        write_shard(
            seqs, path, split=split, sequence_length=seq_len, vocab_size=vocab,
            tokenizer_id="SYNTHETIC", tokenizer_revision="noise",
            pack_config={"synthetic": True, "note": "random ids; loss is meaningless"},
        )
    return ShardSet([Shard(path)])


def main() -> int:
    p = argparse.ArgumentParser(description="PQode M2 trainer")
    p.add_argument("--rung", default="40M", help="ladder rung: 40M / 100M / 360M / 676M")
    p.add_argument("--data", type=Path, help="directory of train shards")
    p.add_argument(
        "--aux-data", type=Path, default=None,
        help="Full-v7 execution-grounded overlay directory (loss-masked PQodeShardV3)",
    )
    p.add_argument("--val-data", type=Path, help="directory of validation shards")
    p.add_argument("--run-dir", type=Path, default=REPO / "results" / "m2_runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument(
        "--global-batch-tokens", type=int, default=None,
        help="override the rung's effective batch (§9A.2, in tokens). Part of run "
             "identity: a resume with a different value is refused.",
    )
    p.add_argument("--seq-len", type=int, default=None, help="override; defaults to the rung's native context")
    p.add_argument("--peak-lr", type=float, default=None)
    p.add_argument("--lr-provenance", default=None)
    p.add_argument("--seed", type=int, default=20260814)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--coqtok-v7", action="store_true",
        help="use and validate the frozen CoQTok-v7 40M factory; shape flags are forbidden",
    )
    p.add_argument(
        "--allow-provisional-v7-data", action="store_true",
        help="explicitly train despite the §15 unique mutation+tests supply/provenance gap",
    )
    p.add_argument("--mixer", default=None, help="override the sequence mixer (see model/registry.py)")
    p.add_argument(
        "--attention-every-n", type=int, default=None,
        help="make every Nth trunk layer global, anchored on the final layer",
    )
    p.add_argument("--sliding-window", type=int, default=None)
    p.add_argument("--mla-kv-lora-rank", type=int, default=None)
    p.add_argument("--mla-q-lora-rank", type=int, default=None)
    p.add_argument("--mla-qk-rope-dim", type=int, default=None)
    p.add_argument("--mla-v-head-dim", type=int, default=None)
    p.add_argument("--anchor-start-token-id", type=int, default=None)
    p.add_argument("--anchor-end-token-id", type=int, default=None)
    p.add_argument("--anchor-max-tokens", type=int, default=None)
    p.add_argument(
        "--mtp-depth", type=int, default=None,
        help="number of additional sequential targets (6 predicts t+2 through t+7)",
    )
    p.add_argument("--mtp-loss-weight", type=float, default=None)
    # Restored 2026-10-04: these flags were lost when this file was reset to git
    # after the KodCode incident; rebuilt from the 2026-09-26..10-02 patches.
    p.add_argument("--rope-theta", type=float, default=None,
                   help="override RoPE base; raise it (e.g. 1e6) for the 16K/32K long-context stage, "
                        "together with --init-from the 4K checkpoint")
    p.add_argument("--native-context", type=int, default=None,
                   help="override the rung's native context (e.g. 4096, 16384, 32768)")
    p.add_argument("--qk-norm", action="store_true", help="RMSNorm on query/key heads (GQA)")
    p.add_argument("--doc-mask", action="store_true",
                   help="document masking on packed rows (BOS id 1): long-context stage")
    p.add_argument("--schedule", choices=("cosine", "wsd"), default="cosine",
                   help="LR schedule; wsd = warmup, constant, linear decay over --decay-fraction")
    p.add_argument("--decay-fraction", type=float, default=0.2)
    p.add_argument("--warmup-steps", type=int, default=None,
                   help="override the 1%%-of-tokens, minimum-200 rule (short LR sweeps)")
    p.add_argument("--final-lr-fraction", type=float, default=None,
                   help="LR floor as a fraction of peak (default 0.10)")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile each block in place (Linux; checkpoints are unchanged)")
    p.add_argument("--peak-tflops", type=float, default=None,
                   help="dense bf16 peak of this GPU, for MFU only (A100: 312)")
    p.add_argument("--activation-checkpointing", action="store_true",
                   help="recompute each block in backward: ~1/3 more compute, far less memory (32K rows)")
    p.add_argument(
        "--byte-kd-teacher", type=Path, default=None,
        help="local Hugging Face byte-level BPE teacher; enables v7 auxiliary k=4 KD",
    )
    p.add_argument("--byte-kd-weight", type=float, default=0.05)
    p.add_argument("--byte-kd-prefix-bytes", type=int, default=4)
    p.add_argument("--byte-kd-top-k", type=int, default=64)
    p.add_argument("--byte-kd-positions-per-sequence", type=int, default=4)
    p.add_argument("--byte-kd-max-teacher-tokens", type=int, default=2048)
    p.add_argument("--byte-kd-temperature", type=float, default=1.0)
    p.add_argument("--byte-kd-seed", type=int, default=20260822)
    # Shape overrides for the 40M arm protocol. A2/A3 vary depth at matched
    # parameters, which means d_model, ffn_hidden and n_heads all move together;
    # exposing them individually is what lets one arm differ from the reference
    # in exactly one *factor* while several fields change to hold size constant.
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--ffn-hidden", type=int, default=None)
    p.add_argument("--n-heads", type=int, default=None)
    p.add_argument("--head-dim", type=int, default=None)
    p.add_argument("--n-kv-heads", type=int, default=None)
    p.add_argument(
        "--shard-limit", type=int, default=None,
        help="use only the first N train shards (arms A5/A6: less unique data at equal steps). "
             "Shards are domain-mixed at build time, so a prefix is a representative sample.",
    )
    p.add_argument(
        "--init-from", type=Path, default=None,
        help="checkpoint dir whose model.pt seeds the weights of a NEW run (fresh "
             "optimizer, step 0) -- post-training. Ignored once the run has its own "
             "checkpoints, since --resume then restores everything.",
    )
    p.add_argument(
        "--resume", nargs="?", const="latest", default=None,
        help="'latest' (the default when the flag is given bare) or a checkpoint directory",
    )
    p.add_argument("--checkpoint-interval", type=int, default=1000)
    p.add_argument(
        "--checkpoint-interval-seconds", type=float, default=900.0,
        help="wall-clock ceiling on the crash-loss window; fires whichever comes first. "
             "0 disables, leaving step count alone to govern.",
    )
    p.add_argument("--keep-last", type=int, default=3)
    p.add_argument("--keep-every-n-steps", type=int, default=None)
    p.add_argument("--target-tokens", type=float, default=None, help="for ETA; defaults to the planned run")
    p.add_argument(
        "--allow-identity-mismatch", action="store_true",
        help="resume across a tokenizer/dataset/architecture change. Fails closed without it.",
    )
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--ce-chunk", type=int, default=1024)
    p.add_argument("--abort-on-spill", action="store_true")
    p.add_argument(
        "--max-session-seconds", type=float, default=None,
        help="stop this session after N seconds (a checkpoint is written); resume with --resume latest",
    )
    p.add_argument("--smoke", action="store_true", help="synthetic data; proves the factory turns")
    p.add_argument("--sanity-only", action="store_true", help="run the generation sanity suite and exit")
    p.add_argument(
        "--preflight-only", action="store_true",
        help="validate model/data/KD identity and write receipts, then exit before any train step",
    )
    args = p.parse_args()

    ladder = rung(args.rung)
    model_cfg = ladder.model
    model_overrides = {
        key: value
        for key, value in (
            ("mixer", args.mixer),
            ("n_layers", args.layers),
            ("d_model", args.d_model),
            ("ffn_hidden", args.ffn_hidden),
            ("n_heads", args.n_heads),
            ("head_dim", args.head_dim),
            ("n_kv_heads", args.n_kv_heads),
            ("attention_every_n", args.attention_every_n),
            ("sliding_window", args.sliding_window),
            ("mla_kv_lora_rank", args.mla_kv_lora_rank),
            ("mla_q_lora_rank", args.mla_q_lora_rank),
            ("mla_qk_rope_dim", args.mla_qk_rope_dim),
            ("mla_v_head_dim", args.mla_v_head_dim),
            ("anchor_start_token_id", args.anchor_start_token_id),
            ("anchor_end_token_id", args.anchor_end_token_id),
            ("anchor_max_tokens", args.anchor_max_tokens),
            ("mtp_depth", args.mtp_depth),
            ("mtp_loss_weight", args.mtp_loss_weight),
            ("qk_norm", True if args.qk_norm else None),
            ("doc_mask_token_id", 1 if args.doc_mask else None),
            ("rope_theta", args.rope_theta),
            ("native_context", args.native_context),
        )
        if value is not None
    }
    if args.coqtok_v7:
        if args.rung.upper() != "40M":
            p.error("--coqtok-v7 is frozen only for --rung 40M")
        if args.smoke:
            p.error("--coqtok-v7 requires the real frozen QTok corpus, not --smoke")
        if model_overrides:
            p.error(
                "--coqtok-v7 forbids architecture overrides; frozen fields were supplied: "
                + ", ".join(sorted(model_overrides))
            )
        if args.aux_data is None:
            p.error("--coqtok-v7 requires --aux-data with the grounded Full-v7 overlay")
        if args.shard_limit is not None:
            p.error(
                "--coqtok-v7 forbids --shard-limit because the overlay receipt is bound "
                "to the complete base-manifest hash"
            )
        # Section 15 calls byte-marginal KD an auxiliary term rather than a
        # defining architectural component.  A no-KD ablation must therefore
        # remain a valid CoQTok-v7 run; k=4 is frozen only when KD is enabled.
        if args.byte_kd_teacher is not None and args.byte_kd_prefix_bytes != 4:
            p.error("--coqtok-v7 freezes byte-marginal KD to k=4")
        if args.seq_len is not None and args.seq_len != 2048:
            p.error("--coqtok-v7 is frozen to 2,048-token training rows")
        model_cfg = build_coqtok_v7_40m(base=ladder.model)
    elif args.aux_data is not None:
        p.error("--aux-data is reserved for --coqtok-v7 so it cannot be mixed silently")
    elif args.allow_provisional_v7_data:
        p.error("--allow-provisional-v7-data is meaningful only with --coqtok-v7")
    elif model_overrides:
        # with_overrides runs ModelConfig.__post_init__, so an override set that
        # breaks n_heads*head_dim == d_model fails here rather than at the first
        # matmul with a shape error that says nothing about which flag was wrong.
        model_cfg = model_cfg.with_overrides(**model_overrides)
    seq_len = args.seq_len or model_cfg.native_context

    # -- data, and the tokenizer binding it implies --------------------------
    auxiliary_receipts: list[dict] = []
    data_axis_assessment: dict | None = None
    if args.smoke:
        shard_dir = Path(args.run_dir) / "_synthetic"
        micro = args.micro_batch or 4
        train_shards = synth_shards(
            shard_dir, n_seq=max(64, micro * 8), seq_len=seq_len,
            vocab=model_cfg.vocab_size, split="train",
        )
    else:
        if not args.data:
            p.error("--data is required unless --smoke is given")
        base_train_shards = ShardSet.from_dir(args.data, split="train")
        # Row count vs BUILD_RECEIPT + SHA of every shard, before any step (SFT2 2026-12-01 lost half its rows).
        print(f"train data       {check_receipt_and_hashes(base_train_shards, args.data, 'train_rows')}", flush=True)
        if args.shard_limit:
            if args.shard_limit > len(base_train_shards.shards):
                p.error(
                    f"--shard-limit {args.shard_limit} exceeds the "
                    f"{len(base_train_shards.shards)} "
                    f"shards in {args.data}"
                )
            train_shards = ShardSet(base_train_shards.shards[: args.shard_limit])
        elif args.coqtok_v7:
            assert args.aux_data is not None
            try:
                train_shards, auxiliary_receipts = combine_with_grounded_overlays(
                    base_train_shards, [args.aux_data], scan_rows=True
                )
                data_axis_assessment = assess_section15_data_axis(
                    auxiliary_receipts[0]
                )
                if (
                    data_axis_assessment["status"] != "PASS"
                    and not args.allow_provisional_v7_data
                    and not args.preflight_only
                    and not args.sanity_only
                ):
                    p.error(
                        "Full-v7 data-axis gate is not satisfied: "
                        f"{data_axis_assessment['actual_unique_mutation_repair_jobs']} "
                        "unique repair jobs vs "
                        f"{data_axis_assessment['section15_minimum_concrete_jobs']} "
                        "and the source is not the frozen-repo mutation machine. "
                        "Build the missing data, or pass --allow-provisional-v7-data "
                        "to record an explicit non-Full-v7 exception."
                    )
            except (
                CoQTokV7DataError,
                ValueError,
                FileNotFoundError,
                OSError,
                json.JSONDecodeError,
            ) as exc:
                p.error(f"Full-v7 auxiliary data failed validation: {exc}")
        else:
            train_shards = base_train_shards
        seq_len = train_shards.sequence_length
        micro = args.micro_batch or 4

    # The model takes its vocab FROM the data's tokenizer rather than from the
    # ladder default. Gate D has not chosen a tokenizer, and several candidates
    # will be trained against this ladder.
    if args.coqtok_v7:
        try:
            model_cfg = build_coqtok_v7_40m(
                tokenizer_id=train_shards.tokenizer_id,
                tokenizer_revision=train_shards.tokenizer_revision,
                vocab_size=train_shards.vocab_size,
                base=ladder.model,
            )
        except ValueError as exc:
            p.error(f"Full-v7 tokenizer/config lock failed: {exc}")
        if seq_len != model_cfg.native_context:
            p.error(
                f"Full-v7 shard length {seq_len} differs from frozen context "
                f"{model_cfg.native_context}"
            )
    else:
        model_cfg = model_cfg.bind_tokenizer(
            train_shards.tokenizer_id, train_shards.tokenizer_revision, train_shards.vocab_size
        )

    device = torch.device(args.device)
    if device.type == "cuda":
        # Autocast already runs the matmuls in bf16; this covers the fp32
        # stragglers, which would otherwise use CUDA cores on an A100.
        torch.set_float32_matmul_precision("high")
    model = build_model(model_cfg, max_context=max(seq_len, model_cfg.native_context)).to(device)
    if args.init_from:
        weights = torch.load(args.init_from / "model.pt", map_location=device, weights_only=True)
        model.load_state_dict(weights["model"] if "model" in weights else weights, strict=True)
        print(f"init-from        {args.init_from}")
    model.activation_checkpointing = args.activation_checkpointing
    if args.compile:
        # Per block and in place, so state_dict keys, checkpoints and the
        # object the trainer holds are the same as an eager run's.
        for layer in model.layers:
            layer.compile()
        # The MTP depths and the shared final norm run every training step too (+3% tok/s at 8 layers
        # on the 4070, 2026-10-22).
        for module in model.mtp_modules:
            module.compile()
        model.norm.compile()

    if args.sanity_only:
        results = run_sanity_suite(model, model_cfg.vocab_size, device=str(device))
        print(format_sanity(results))
        return 0 if all(r.passed for r in results) else 1

    distiller = None
    if args.byte_kd_teacher is not None:
        if args.smoke:
            p.error("--byte-kd-teacher cannot be combined with synthetic --smoke shards")
        if (
            model_cfg.tokenizer_id != "QTok-16k"
            or model_cfg.tokenizer_revision != "V2"
            or model_cfg.vocab_size != 16_384
        ):
            p.error("v7 byte-marginal KD is frozen to QTok-16k@V2 vocab=16384")
        from train.hf_byte_teacher import ByteMarginalKDConfig, HFByteMarginalDistiller
        from train.tokenizer_qtok import load_qtok

        student_tokenizer = load_qtok()
        if student_tokenizer.artifact_sha256 != train_shards.tokenizer_artifact_sha256:
            p.error(
                "frozen QTok artifact hash differs from the training shards; refusing KD alignment"
            )
        distiller = HFByteMarginalDistiller(
            args.byte_kd_teacher,
            student_tokenizer=student_tokenizer,
            device=device,
            config=ByteMarginalKDConfig(
                prefix_bytes=args.byte_kd_prefix_bytes,
                top_k=args.byte_kd_top_k,
                positions_per_sequence=args.byte_kd_positions_per_sequence,
                max_teacher_tokens_per_sequence=args.byte_kd_max_teacher_tokens,
                temperature=args.byte_kd_temperature,
                loss_weight=args.byte_kd_weight,
                seed=args.byte_kd_seed,
            ),
        )

    # -- learning rate: explicit or nothing ----------------------------------
    if args.peak_lr is None:
        p.error(
            "--peak-lr is required. §9A.1 puts it behind the §8.1.1 sweep and the "
            "ladder ships peak_lr: null so no default can be inherited by accident."
        )
    if not args.lr_provenance:
        p.error("--lr-provenance is required: say where --peak-lr came from (a sweep, a paper, a guess)")

    tokens_per_step = args.global_batch_tokens or (
        ladder.global_batch_tokens if not args.smoke else micro * seq_len
    )
    optim_config = OptimConfig(
        peak_lr=args.peak_lr,
        total_steps=args.steps,
        warmup_steps=args.warmup_steps if args.warmup_steps is not None else min(
            args.steps - 1 if args.steps > 1 else 1,
            warmup_steps_for(args.steps * tokens_per_step, tokens_per_step),
        ),
        lr_provenance=args.lr_provenance,
        schedule=args.schedule,
        decay_fraction=args.decay_fraction,
        **({"final_lr_fraction": args.final_lr_fraction} if args.final_lr_fraction is not None else {}),
    )
    optimizer, scheduler = build_optimizer(model, optim_config)

    loader = ShardDataLoader(
        train_shards, LoaderConfig(micro_batch_size=micro, seed=args.seed), device=device
    )

    # A resume must land in the run it is resuming, not mint a fresh directory
    # beside it -- otherwise `--resume latest` finds nothing the second time and
    # silently starts over from step 0.
    if args.resume and args.resume != "latest":
        resume_path = Path(args.resume)
        run_dir = resume_path.parent.parent
        run_id = args.run_id or run_dir.name
    elif args.resume and args.run_id:
        run_id = args.run_id
        run_dir = Path(args.run_dir) / run_id
    else:
        run_id = args.run_id or f"{args.rung}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        run_dir = Path(args.run_dir) / run_id
    checkpoint_dir = run_dir / "checkpoints"

    precision_identity = {
        "compute_dtype": "bfloat16" if device.type == "cuda" else "float32",
        "master_weights": "float32",
        "loss_dtype": "float32",
        "z_loss_coeff": model_cfg.z_loss_coeff,
    }
    # Distillation is part of the numerical contract only when it is enabled.
    # Keeping a synthetic ``enabled: false`` field here would change the
    # precision hash of legacy NTP runs and make their otherwise-identical
    # checkpoints impossible to resume after KD support was added.
    if distiller is not None:
        precision_identity["distillation"] = distiller.identity()
    notes = None
    if args.smoke:
        notes = {"smoke": True}
    elif args.coqtok_v7:
        notes = {
            "coqtok_v7": spec_receipt(model_cfg),
            "grounded_overlay_receipts": auxiliary_receipts,
            "section15_data_axis": data_axis_assessment,
            "provisional_data_override": args.allow_provisional_v7_data,
        }
    manifest = build_manifest(
        run_id=run_id,
        model_config=model_cfg,
        optim_config=optim_config,
        loader_config=loader.cfg,
        data_manifest=train_shards.manifest(),
        precision=precision_identity,
        training={
            "total_steps": args.steps,
            "global_batch_tokens": tokens_per_step,
            "sequence_length": seq_len,
            "rung": args.rung,
            "objective": (
                "NTP + 0.1*mean(MTP1..6) + auxiliary byte-prefix KD"
                if distiller is not None else
                ("NTP + weighted MTP" if model_cfg.mtp_depth else "NTP")
            ),
        },
        notes=notes,
    )

    eval_fn = None
    if args.val_data:
        val_shards = ShardSet.from_dir(args.val_data, split="validation")
        print(f"val data         {check_receipt_and_hashes(val_shards, args.val_data, 'val_rows')}", flush=True)
        val_shards.assert_compatible_with(
            model_cfg.tokenizer_id, model_cfg.tokenizer_revision, model_cfg.vocab_size
        )
        eval_fn = lambda m, step: held_out_loss(
            m, val_shards, EvalConfig(micro_batch_size=micro), device=device
        )

    trainer = Trainer(
        model=model, model_config=model_cfg, optimizer=optimizer, scheduler=scheduler,
        optim_config=optim_config, loader=loader,
        cfg=TrainerConfig(
            total_steps=args.steps,
            global_batch_tokens=tokens_per_step,
            ce_chunk_size=args.ce_chunk,
            log_every=args.log_every,
            eval_every=args.eval_every,
            abort_on_spill=args.abort_on_spill,
            checkpoint_interval_steps=args.checkpoint_interval,
            checkpoint_interval_seconds=args.checkpoint_interval_seconds or None,
            keep_last_checkpoints=args.keep_last,
            keep_every_n_steps=args.keep_every_n_steps,
            target_tokens=int(args.target_tokens) if args.target_tokens else None,
            max_wall_seconds=args.max_session_seconds,
            **({"peak_flops": args.peak_tflops * 1e12} if args.peak_tflops else {}),
        ),
        manifest=manifest, run_dir=run_dir, device=device,
        store=CheckpointStore(
            checkpoint_dir,
            interval_steps=args.checkpoint_interval,
            interval_seconds=args.checkpoint_interval_seconds or None,
            keep_last=args.keep_last,
            keep_every_n_steps=args.keep_every_n_steps,
        ),
        eval_fn=eval_fn,
        distiller=distiller,
    )

    report = trainer.preflight()
    manifest.write(run_dir / "run_manifest.json")
    (run_dir / "preflight.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )

    print(f"run_id           {run_id}")
    print(f"config_hash      {manifest.config_hash[:16]}")
    print(f"rung             {args.rung}  mixer={model_cfg.mixer}  seq_len={seq_len}")
    if model_cfg.sliding_window is not None:
        print(f"attention        global={list(model_cfg.attention_layer_indices)}  "
              f"local={list(model_cfg.local_attention_layer_indices)}  "
              f"window={model_cfg.sliding_window}")
    if model_cfg.mtp_depth:
        print(f"MTP              depth={model_cfg.mtp_depth}  "
              f"weight={model_cfg.mtp_loss_weight:g}")
    if distiller is not None:
        kd = distiller.config
        print(
            f"byte KD          k={kd.prefix_bytes} topK={kd.top_k} "
            f"positions/seq={kd.positions_per_sequence} "
            f"teacher_cap={kd.max_teacher_tokens_per_sequence} weight={kd.loss_weight:g}"
        )
        print(f"KD teacher       {distiller.path}")
    if data_axis_assessment is not None:
        print(
            "v7 data axis     "
            f"{data_axis_assessment['status']}  unique repairs="
            f"{data_axis_assessment['actual_unique_mutation_repair_jobs']:,}/"
            f"{data_axis_assessment['section15_minimum_concrete_jobs']:,}"
        )
    print(f"tokenizer        {model_cfg.tokenizer_id}@{model_cfg.tokenizer_revision} "
          f"vocab={model_cfg.vocab_size:,}")
    print(f"parameters       {report['parameters']['total_measured']:,} total, "
          f"{report['parameters']['non_embedding_measured']:,} non-embedding")
    print(f"grad_accum       {trainer.grad_accum}  effective batch "
          f"{trainer.effective_batch_tokens:,} tokens/step")
    print(f"planned          {report['planned_tokens']:,} tokens, "
          f"{report['planned_flops']:.3e} FLOPs")
    if args.smoke:
        print("MODE             SMOKE -- synthetic random ids. The loss is meaningless.")
    if args.preflight_only:
        print("MODE             PREFLIGHT ONLY -- zero train steps will run.")
    print("-" * 100)

    if args.preflight_only:
        print(f"validated        model/data/KD identity; artifacts {run_dir}")
        return 0

    if args.resume:
        result = trainer.resume(
            args.resume, allow_identity_mismatch=args.allow_identity_mismatch
        )
        if result is None:
            print(f"--resume {args.resume}: no checkpoint found; starting from step 0")
        else:
            print(trainer.resume_report())
            print("-" * 100)
    elif trainer.store.latest() is not None:
        # Refusing is safer than overwriting: the checkpoints are the only
        # record of however many days that run already spent.
        print(
            f"ERROR: {checkpoint_dir} already holds checkpoints "
            f"(latest step {trainer.store.latest().step}). Pass --resume latest to "
            f"continue it, or choose a different --run-id to start a new run."
        )
        return 2

    state = trainer.train()

    print("-" * 100)
    summary = trainer.history.summary()
    print(f"finished at step {state.step}, {state.supervised_tokens:,} supervised tokens")
    compute = summary["compute_throughput"]["tokens_per_second"]
    e2e = summary["end_to_end_throughput"]["tokens_per_second"]
    print(f"throughput       compute {compute:,.0f} tok/s | end-to-end {e2e:,.0f} tok/s"
          if compute and e2e else "throughput       n/a")
    ck = summary["checkpoint"]
    if ck["count"]:
        print(f"checkpoints      {ck['count']} saves, {ck['mean_seconds']:.2f}s mean, "
              f"{ck['total_bytes']/1024**2:,.0f} MB total, "
              f"{ck['overhead_fraction']*100:.2f}% of wall-clock")
    print(f"elapsed          {summary['elapsed_hours']:.3f} h")
    print(f"artifacts        {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
