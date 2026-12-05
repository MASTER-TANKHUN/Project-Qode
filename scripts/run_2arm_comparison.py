#!/usr/bin/env python3
"""Pre-register and execute the final two-arm package comparison.

This is intentionally a diagonal comparison:

    L-Mod   Legacy GQA + plain Modern-32k
    C-QTok  CoQTok MLA/local-global/MTP + QTok-16k

It answers which complete package wins.  It cannot attribute the result to the
architecture or tokenizer independently, because both change together.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from model.config import ModelConfig, rung  # noqa: E402
from model.coqtok_v7 import build_coqtok_v7_40m, spec_receipt  # noqa: E402
from train.coqtok_v7_data import (  # noqa: E402
    assess_section15_data_axis,
    validate_grounded_overlay,
)
from train.shards import ShardSet, iter_verify  # noqa: E402
from train.tokenizer_qtok import load_modern_32k, load_qtok  # noqa: E402

DEFAULT_C_DATA = Path(r"D:\PQode\M2Data\work\M2_SHARDS_q40m_2048")
DEFAULT_C_AUX_DATA = Path(r"D:\PQode\M2Data\work\M2_SHARDS_coqtok_v7_grounded_2048")
DEFAULT_L_DATA = Path(r"D:\PQode\M2Data\work\M2_SHARDS_lmod_2048")
RESULTS = REPO / "results" / "m2_2arm_40m"
BYTE_KD_TEACHER = Path(
    r"D:\PQode\M2Data\baseline_models\HuggingFaceTB__SmolLM2-135M"
)

TARGET_TOKENS = 553_859_328
GLOBAL_BATCH_TOKENS = 131_072
DEFAULT_STEPS = math.ceil(TARGET_TOKENS / GLOBAL_BATCH_TOKENS)
PEAK_LR = 6e-4
SEED = 20260822
SEQ_LEN = 2048
ARM_ORDER = ("L-Mod", "C-QTok")


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def build_arm_configs() -> dict[str, ModelConfig]:
    base = rung("40M").model
    modern = load_modern_32k()
    qtok = load_qtok()
    return {
        "L-Mod": base.bind_tokenizer(
            modern.tokenizer_id, modern.tokenizer_revision, modern.vocab_size
        ),
        "C-QTok": build_coqtok_v7_40m(
            tokenizer_id=qtok.tokenizer_id,
            tokenizer_revision=qtok.tokenizer_revision,
            vocab_size=qtok.vocab_size,
            base=base,
        ),
    }


def validate_data(
    directory: Path,
    cfg: ModelConfig,
    expected_artifact_sha256: str,
    *,
    verify_bytes: bool,
) -> dict[str, Any]:
    train = ShardSet.from_dir(directory, split="train")
    validation = ShardSet.from_dir(directory, split="validation")
    try:
        for shard_set in (train, validation):
            shard_set.assert_compatible_with(
                cfg.tokenizer_id, cfg.tokenizer_revision, cfg.vocab_size
            )
            if shard_set.tokenizer_artifact_sha256 != expected_artifact_sha256:
                raise RuntimeError(
                    f"{directory}: shard tokenizer artifact "
                    f"{shard_set.tokenizer_artifact_sha256} != frozen "
                    f"{expected_artifact_sha256}"
                )
            if shard_set.sequence_length != SEQ_LEN:
                raise RuntimeError(
                    f"{directory}: sequence length {shard_set.sequence_length} != {SEQ_LEN}"
                )

        byte_checks: dict[str, bool] = {}
        if verify_bytes:
            for split_name, shard_set in (("train", train), ("validation", validation)):
                for name, ok in iter_verify(shard_set):
                    byte_checks[f"{split_name}/{name}"] = ok
                    if not ok:
                        raise RuntimeError(f"{directory}: content hash mismatch in {name}")

        return {
            "directory": str(directory),
            "train": train.manifest(),
            "validation": validation.manifest(),
            "byte_hashes_verified": verify_bytes,
            "byte_hash_results": byte_checks,
        }
    finally:
        train.close()
        validation.close()


def validate_c_auxiliary_data(
    base_directory: Path,
    overlay_directory: Path,
    *,
    verify_bytes: bool,
) -> dict[str, Any]:
    """Independently validate C-QTok's loss-masked grounded overlay."""
    base = ShardSet.from_dir(base_directory, split="train")
    overlay = ShardSet.from_dir(overlay_directory, split="train")
    try:
        receipt = validate_grounded_overlay(
            base, overlay, overlay_directory, scan_rows=True
        )
        byte_checks: dict[str, bool] = {}
        if verify_bytes:
            for name, ok in iter_verify(overlay):
                byte_checks[name] = ok
                if not ok:
                    raise RuntimeError(
                        f"{overlay_directory}: content/loss-mask hash mismatch in {name}"
                    )
        return {
            "directory": str(overlay_directory),
            "manifest": overlay.manifest(),
            "receipt": receipt,
            "section15_data_axis": assess_section15_data_axis(receipt),
            "byte_hashes_verified": verify_bytes,
            "byte_hash_results": byte_checks,
        }
    finally:
        base.close()
        overlay.close()


def training_command(
    arm: str,
    data: Path,
    *,
    steps: int,
    micro_batch: int,
    run_root: Path,
    c_aux_data: Path = DEFAULT_C_AUX_DATA,
    allow_provisional_v7_data: bool = False,
    resume_existing: bool = False,
    run_id_override: str | None = None,
    c_byte_kd: bool = False,
) -> list[str]:
    run_id = run_id_override or arm.lower().replace("-", "_")
    command = [
        sys.executable,
        str(REPO / "scripts" / "train_pqode.py"),
        "--rung", "40M",
        "--data", str(data),
        "--val-data", str(data),
        "--run-dir", str(run_root),
        "--run-id", run_id,
        "--steps", str(steps),
        "--micro-batch", str(micro_batch),
        "--global-batch-tokens", str(GLOBAL_BATCH_TOKENS),
        "--peak-lr", str(PEAK_LR),
        "--lr-provenance", "two-arm prereg 2026-08-22; provisional fixed LR, not swept",
        "--seed", str(SEED),
        "--target-tokens", str(steps * GLOBAL_BATCH_TOKENS),
        "--checkpoint-interval", "500",
        "--checkpoint-interval-seconds", "900",
        "--keep-last", "3",
        "--keep-every-n-steps", "1000",
        "--eval-every", "500",
        "--log-every", "1",
        "--abort-on-spill",
    ]
    if arm == "C-QTok":
        command.extend(
            [
                "--coqtok-v7",
                "--aux-data", str(c_aux_data),
                "--ce-chunk", "256",
            ]
        )
        if c_byte_kd:
            command.extend(
                [
                    "--byte-kd-teacher", str(BYTE_KD_TEACHER),
                    "--byte-kd-prefix-bytes", "4",
                    "--byte-kd-top-k", "64",
                    "--byte-kd-positions-per-sequence", "4",
                    "--byte-kd-max-teacher-tokens", "2048",
                    "--byte-kd-temperature", "1.0",
                    "--byte-kd-weight", "0.05",
                    "--byte-kd-seed", str(SEED),
                ]
            )
        if allow_provisional_v7_data:
            command.append("--allow-provisional-v7-data")
    else:
        command.extend(["--ce-chunk", "512"])
    if resume_existing:
        command.extend(["--resume", "latest"])
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c-data", type=Path, default=DEFAULT_C_DATA)
    parser.add_argument("--c-aux-data", type=Path, default=DEFAULT_C_AUX_DATA)
    parser.add_argument("--l-data", type=Path, default=DEFAULT_L_DATA)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--l-micro-batch", type=int, default=4)
    parser.add_argument("--c-micro-batch", type=int, default=4)
    parser.add_argument("--c-run-id", default=None)
    parser.add_argument(
        "--c-byte-kd", action="store_true",
        help="enable optional k=4 byte-marginal KD for C-QTok (off by default)",
    )
    parser.add_argument(
        "--allow-provisional-v7-data", action="store_true",
        help="explicitly permit C-QTok despite the recorded §15 data-axis evidence gap",
    )
    parser.add_argument(
        "--resume-existing", action="store_true",
        help="append --resume latest to selected production arms",
    )
    parser.add_argument("--plan", action="store_true", help="write and print the preregistration")
    parser.add_argument(
        "--run", nargs="*", choices=ARM_ORDER, metavar="ARM",
        help="execute selected arms sequentially; bare --run executes both",
    )
    parser.add_argument(
        "--no-byte-verify", action="store_true",
        help="skip re-hashing shard payloads (headers and tokenizer locks still checked)",
    )
    args = parser.parse_args()
    if args.steps <= 0 or args.l_micro_batch <= 0 or args.c_micro_batch <= 0:
        parser.error("steps and micro-batches must be positive")
    if not args.plan and args.run is None:
        args.plan = True

    configs = build_arm_configs()
    tokenizers = {"L-Mod": load_modern_32k(), "C-QTok": load_qtok()}
    data_dirs = {"L-Mod": args.l_data, "C-QTok": args.c_data}
    micros = {"L-Mod": args.l_micro_batch, "C-QTok": args.c_micro_batch}

    datasets: dict[str, Any] = {}
    commands: dict[str, list[str]] = {}
    for arm in ARM_ORDER:
        datasets[arm] = validate_data(
            data_dirs[arm],
            configs[arm],
            tokenizers[arm].artifact_sha256,
            verify_bytes=not args.no_byte_verify,
        )
        commands[arm] = training_command(
            arm,
            data_dirs[arm],
            steps=args.steps,
            micro_batch=micros[arm],
            run_root=args.results / "runs",
            c_aux_data=args.c_aux_data,
            allow_provisional_v7_data=args.allow_provisional_v7_data,
            resume_existing=args.resume_existing,
            run_id_override=args.c_run_id if arm == "C-QTok" else None,
            c_byte_kd=args.c_byte_kd,
        )
    datasets["C-QTok"]["grounded_overlay"] = validate_c_auxiliary_data(
        args.c_data,
        args.c_aux_data,
        verify_bytes=not args.no_byte_verify,
    )

    prereg = {
        "schema": "PQodeTwoArmPreregV1",
        "created_utc": now_utc(),
        "question": "Which complete package wins: L-Mod or C-QTok?",
        "identifiability_limit": (
            "Diagonal two-arm comparison: architecture and tokenizer vary together. "
            "Results cannot identify either factor independently."
        ),
        "fixed": {
            "legacy_shape": "L12 d384 ffn1024 h6 head64 (frozen live L-Mod arm)",
            "coqtok_v7_shape": "L8 d512 ffn1344 h8 head64 (section-16 measured shallow default)",
            "sequence_length": SEQ_LEN,
            "target_tokens": args.steps * GLOBAL_BATCH_TOKENS,
            "global_batch_tokens": GLOBAL_BATCH_TOKENS,
            "steps": args.steps,
            "planned_tokens": args.steps * GLOBAL_BATCH_TOKENS,
            "optimizer": "AdamW beta=(0.9,0.95), wd=0.1 on 2D non-embedding weights",
            "schedule": "linear warmup then cosine to 0.1x peak",
            "peak_lr": PEAK_LR,
            "lr_status": "PROVISIONAL_FIXED_NOT_SWEPT",
            "seed": SEED,
            "c_grounded_overlay": str(args.c_aux_data),
            "c_byte_kd": args.c_byte_kd,
        },
        "not_fixed": {
            "micro_batch": micros,
            "reason": "micro-batch is a memory implementation detail; global batch is fixed",
            "compute": "equal tokens/steps, not equal FLOPs",
        },
        "arms": {
            arm: {
                "model": configs[arm].to_dict(),
                "accounting": configs[arm].accounting(),
                "coqtok_v7_spec": spec_receipt(configs[arm]) if arm == "C-QTok" else None,
                "tokenizer": tokenizers[arm].identity(),
                "dataset": datasets[arm],
                "command": commands[arm],
            }
            for arm in ARM_ORDER
        },
    }

    args.results.mkdir(parents=True, exist_ok=True)
    prereg_path = args.results / "preregistration.json"
    prereg_path.write_text(
        json.dumps(prereg, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if args.plan:
        print(f"preregistration  {prereg_path}")
        print(f"steps            {args.steps:,}")
        print(f"planned tokens   {args.steps * GLOBAL_BATCH_TOKENS:,}")
        for arm in ARM_ORDER:
            cfg = configs[arm]
            report = cfg.accounting()
            print(
                f"{arm:8} params={cfg.total_params_actual:,} "
                f"core={report['core_lm_parameters']['total_actual']:,} "
                f"aux={report['auxiliary_train_time_parameters']:,} "
                f"micro={micros[arm]}"
            )
            print("  " + subprocess.list2cmdline(commands[arm]))
        data_axis = datasets["C-QTok"]["grounded_overlay"]["section15_data_axis"]
        if data_axis["status"] != "PASS":
            print(
                "C-QTok DATA AXIS PROVISIONAL: "
                f"{data_axis['actual_unique_mutation_repair_jobs']:,}/"
                f"{data_axis['section15_minimum_concrete_jobs']:,} unique mutation jobs; "
                "production C-QTok remains fail-closed without an explicit override."
            )

    if args.run is not None:
        selected = list(args.run) or list(ARM_ORDER)
        data_axis = datasets["C-QTok"]["grounded_overlay"]["section15_data_axis"]
        if (
            "C-QTok" in selected
            and data_axis["status"] != "PASS"
            and not args.allow_provisional_v7_data
        ):
            parser.error(
                "refusing C-QTok production: §15 data-axis gate is provisional; "
                "build the frozen-repo mutation corpus or explicitly pass "
                "--allow-provisional-v7-data"
            )
        for arm in selected:
            print(f"\nSTART {arm} {now_utc()}", flush=True)
            completed = subprocess.run(commands[arm], cwd=REPO, check=False)
            if completed.returncode:
                print(f"FAILED {arm}: exit {completed.returncode}", file=sys.stderr, flush=True)
                return completed.returncode
            print(f"DONE  {arm} {now_utc()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
