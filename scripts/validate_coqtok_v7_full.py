#!/usr/bin/env python3
"""Validate Full-v7 architecture, grounded data, anchors, and real byte-KD.

This command never constructs an optimizer and never calls ``Trainer.train``.
It is safe to run while production training is intentionally paused.  The
report separates implementation correctness from evidence sufficiency: a
small repeated corpus can be mechanically perfect while still falling short
of §15's mutation+tests-as-a-primary-axis claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from model.coqtok_v7 import build_coqtok_v7_40m, spec_receipt  # noqa: E402
from model.transformer import build_model  # noqa: E402
from scripts.build_coqtok_v7_grounded_shards import (  # noqa: E402
    _read_records,
    _selection_indices,
    record_to_rows,
)
from train.byte_marginal import byte_prefix_marginal_kl  # noqa: E402
from train.coqtok_v7_data import (  # noqa: E402
    assess_section15_data_axis,
    validate_grounded_overlay,
)
from train.hf_byte_teacher import (  # noqa: E402
    DEFAULT_TEACHER,
    ByteMarginalKDConfig,
    HFByteMarginalDistiller,
)
from train.shards import ShardSet, iter_verify  # noqa: E402
from train.tokenizer_qtok import load_qtok  # noqa: E402


DEFAULT_BASE = Path(r"D:\PQode\M2Data\work\M2_SHARDS_q40m_2048")
DEFAULT_OVERLAY = Path(r"D:\PQode\M2Data\work\M2_SHARDS_coqtok_v7_grounded_2048")
DEFAULT_REPORT = REPO / "results" / "m2_2arm_40m" / "full_v7_validation.json"
DEFAULT_MUTATION_AUDIT = REPO / "results" / "m2_2arm_40m" / "mutation_supply_audit.json"

def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def mutation_candidate_audit(path: Path) -> dict[str, Any]:
    audit = json.loads(path.read_text(encoding="utf-8"))
    if audit.get("schema") != "CoQTokV7MutationSupplyAuditV1":
        raise RuntimeError(f"unexpected mutation audit schema in {path}")
    manifest = Path(audit["candidate_manifest"])
    if not manifest.is_file():
        raise RuntimeError(f"mutation candidate manifest is missing: {manifest}")
    actual_sha = sha256_file(manifest)
    if actual_sha != audit.get("candidate_manifest_sha256"):
        raise RuntimeError("mutation candidate manifest hash differs from its audit")
    totals = audit.get("totals") or {}
    return {
        "status": audit.get("status"),
        "execution_performed": audit.get("execution_performed"),
        "training_admission_performed": audit.get("training_admission_performed"),
        "candidate_jobs": totals.get("candidate_jobs"),
        "section15_minimum_jobs": totals.get("section15_minimum_jobs"),
        "configured_candidate_cap_per_module": totals.get(
            "configured_candidate_cap_per_module"
        ),
        "candidate_manifest": str(manifest.resolve()),
        "candidate_manifest_sha256": actual_sha,
        "next_gate": (
            "sandbox execution: mutant must fail selected tests and the original "
            "must pass before any record is training-admitted"
        ),
    }


def shifted_row(shards: ShardSet, index: int) -> tuple[torch.Tensor, torch.Tensor]:
    row = torch.from_numpy(shards[index]).to(torch.long)
    mask = torch.from_numpy(shards.get_loss_mask(index))
    inputs = row[:-1].clone()
    labels = row[1:].clone()
    labels.masked_fill_(~mask[1:], -100)
    return inputs, labels


def alignment_audit(
    distiller: HFByteMarginalDistiller,
    shards: ShardSet,
    *,
    sample_rows: int,
    stream_id: int,
) -> tuple[dict[str, Any], list[Any]]:
    count = min(max(1, sample_rows), len(shards))
    indices = np.linspace(0, len(shards) - 1, num=count, dtype=np.int64)
    prepared_rows = []
    supervised = 0
    for ordinal, raw_index in enumerate(indices.tolist()):
        inputs, labels = shifted_row(shards, int(raw_index))
        supervised += int((labels != -100).sum().item())
        prepared = distiller._prepare_row(
            inputs,
            labels,
            optimizer_step=stream_id,
            micro_step=ordinal,
            row_index=0,
        )
        if prepared is not None:
            prepared_rows.append(prepared)
    lengths = sorted(len(item.teacher_ids) for item in prepared_rows)
    positions = sum(len(item.selected) for item in prepared_rows)
    return {
        "sample_rows": count,
        "rows_with_aligned_kd_positions": len(prepared_rows),
        "row_coverage": len(prepared_rows) / count,
        "selected_positions": positions,
        "sample_supervised_labels": supervised,
        "teacher_tokens_min": lengths[0] if lengths else None,
        "teacher_tokens_median": lengths[len(lengths) // 2] if lengths else None,
        "teacher_tokens_max": lengths[-1] if lengths else None,
    }, prepared_rows


def source_reconstruction_audit(
    overlay: ShardSet,
    overlay_receipt: dict[str, Any],
    tokenizer: Any,
) -> dict[str, Any]:
    """Rebuild every selected row/mask from the execution-gated source."""

    records = _read_records(Path(overlay_receipt["source"]))
    unique_rows: list[list[int]] = []
    unique_masks: list[list[int]] = []
    for record in records:
        rows, masks, _ = record_to_rows(
            record,
            tokenizer,
            sequence_length=int(overlay_receipt["sequence_length"]),
            continuation_context=int(overlay_receipt["continuation_context"]),
        )
        unique_rows.extend(rows)
        unique_masks.extend(masks)
    pack = overlay.shards[0].header.pack_config
    selected, _ = _selection_indices(
        len(unique_rows), len(overlay), int(pack["seed"])
    )
    for output_index, source_index in enumerate(selected):
        if not np.array_equal(overlay[output_index], np.asarray(unique_rows[source_index])):
            raise RuntimeError(
                f"overlay row {output_index} differs from reconstructed source window {source_index}"
            )
        if not np.array_equal(
            overlay.get_loss_mask(output_index),
            np.asarray(unique_masks[source_index], dtype=np.bool_),
        ):
            raise RuntimeError(
                f"overlay mask {output_index} differs from reconstructed source window {source_index}"
            )
    return {
        "status": "PASS",
        "records_revalidated": len(records),
        "unique_windows_rebuilt": len(unique_rows),
        "materialized_rows_compared": len(selected),
        "token_rows_exact": True,
        "loss_masks_exact": True,
    }


def full_model_forward_audit(cfg: Any, overlay: ShardSet) -> dict[str, Any]:
    """Run the real frozen shape through NTP+MTP without gradients/optimizer."""

    # Sixty-four tokens are enough to exercise every real projection and all
    # six sequential MTP depths without turning validation into a CPU training
    # benchmark.
    smoke_length = min(64, overlay.sequence_length - 1)
    inputs = labels = None
    selected_row = None
    for row_index in range(min(len(overlay), 512)):
        row_inputs, row_labels = shifted_row(overlay, row_index)
        candidate_labels = row_labels[:smoke_length]
        if int((candidate_labels != -100).sum().item()) > cfg.mtp_depth:
            inputs = row_inputs[:smoke_length][None, :]
            labels = candidate_labels[None, :]
            selected_row = row_index
            break
    if inputs is None or labels is None or selected_row is None:
        raise RuntimeError("could not find a grounded row for full-model forward validation")

    torch.manual_seed(20260822)
    model = build_model(cfg, max_context=smoke_length).eval()
    report = model.parameter_report()
    with torch.no_grad():
        output = model(
            inputs,
            labels=labels,
            ce_chunk_size=64,
            compute_auxiliary_loss=True,
        )
    losses = {
        name: float(output[name].item())
        for name in ("loss", "ntp_loss", "mtp_loss", "mtp_weighted_loss")
    }
    if not all(math.isfinite(value) for value in losses.values()):
        raise RuntimeError(f"full frozen model returned non-finite losses: {losses}")
    expected = losses["ntp_loss"] + losses["mtp_weighted_loss"]
    if not math.isclose(losses["loss"], expected, rel_tol=1e-6, abs_tol=1e-6):
        raise RuntimeError("full frozen model NTP/MTP objective does not add up")
    return {
        "status": "PASS",
        "inference_only": True,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "source_overlay_row": selected_row,
        "sequence_tokens": smoke_length,
        "supervised_labels": int((labels != -100).sum().item()),
        "losses": losses,
        "parameter_report": report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--overlay", type=Path, default=DEFAULT_OVERLAY)
    parser.add_argument("--teacher", type=Path, default=DEFAULT_TEACHER)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--mutation-audit", type=Path, default=DEFAULT_MUTATION_AUDIT)
    parser.add_argument("--sample-rows", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--skip-teacher-forward", action="store_true",
        help="audit mappings/alignment but skip the real teacher logits + k=4 DP smoke",
    )
    parser.add_argument(
        "--skip-model-forward", action="store_true",
        help="skip the inference-only full frozen NTP+MTP shape smoke",
    )
    args = parser.parse_args()
    if args.sample_rows <= 0:
        parser.error("--sample-rows must be positive")

    qtok = load_qtok()
    cfg = build_coqtok_v7_40m(
        tokenizer_id=qtok.tokenizer_id,
        tokenizer_revision=qtok.tokenizer_revision,
        vocab_size=qtok.vocab_size,
    )
    base = ShardSet.from_dir(args.base, split="train")
    overlay = ShardSet.from_dir(args.overlay, split="train")
    try:
        if base.tokenizer_artifact_sha256 != qtok.artifact_sha256:
            raise RuntimeError("base corpus does not use the frozen QTok artifact")
        overlay_receipt = validate_grounded_overlay(
            base, overlay, args.overlay, scan_rows=True
        )
        reconstruction = source_reconstruction_audit(
            overlay, overlay_receipt, qtok
        )
        model_forward = (
            {"status": "SKIPPED"}
            if args.skip_model_forward else full_model_forward_audit(cfg, overlay)
        )
        overlay_hashes = {name: ok for name, ok in iter_verify(overlay)}
        if not all(overlay_hashes.values()):
            raise RuntimeError("an overlay shard content/loss-mask hash failed")

        device = torch.device(args.device)
        distiller = HFByteMarginalDistiller(
            args.teacher,
            student_tokenizer=qtok,
            device=device,
            config=ByteMarginalKDConfig(
                prefix_bytes=4,
                top_k=64,
                positions_per_sequence=4,
                max_teacher_tokens_per_sequence=2048,
                temperature=1.0,
                loss_weight=0.05,
                seed=20260822,
            ),
        )
        kd_preflight = distiller.preflight()
        base_alignment, base_prepared = alignment_audit(
            distiller, base, sample_rows=args.sample_rows, stream_id=0
        )
        overlay_alignment, overlay_prepared = alignment_audit(
            distiller, overlay, sample_rows=args.sample_rows, stream_id=1
        )
        if not base_prepared or not overlay_prepared:
            raise RuntimeError("byte-KD produced no aligned positions in a sampled corpus arm")

        teacher_smoke: dict[str, Any] = {"status": "SKIPPED"}
        if not args.skip_teacher_forward:
            # The shortest eligible row makes this a small inference-only
            # validation while still exercising the actual frozen teacher,
            # non-renormalized top-K probabilities, trie DP, and student groups.
            prepared = min(
                [*base_prepared, *overlay_prepared], key=lambda item: len(item.teacher_ids)
            )
            with torch.no_grad():
                teacher_ids, teacher_probs, _, teacher_tokens = distiller._teacher_topk([prepared])
                student_logits = torch.zeros(
                    (len(prepared.selected), qtok.vocab_size),
                    dtype=torch.float32,
                    device=device,
                )
                kd_loss, kd_stats = byte_prefix_marginal_kl(
                    student_logits,
                    student_space=distiller.student_space,
                    teacher_topk_ids=teacher_ids,
                    teacher_topk_probabilities=teacher_probs,
                    teacher_prefixes=distiller.teacher_prefixes,
                    temperature=distiller.config.temperature,
                )
            if not torch.isfinite(kd_loss):
                raise RuntimeError("real byte-KD smoke returned a non-finite loss")
            teacher_smoke = {
                "status": "PASS",
                "inference_only": True,
                "optimizer_steps": 0,
                "teacher_tokens": teacher_tokens,
                "positions": kd_stats.positions,
                "loss_from_uniform_student": float(kd_loss.item()),
                "mean_topk_mass": kd_stats.mean_topk_mass,
                "mean_mapped_mass": kd_stats.mean_mapped_mass,
                "mean_categories": kd_stats.mean_categories,
                "mean_trie_nodes": kd_stats.mean_trie_nodes,
            }

        data_axis = assess_section15_data_axis(overlay_receipt)
        candidate_audit = mutation_candidate_audit(args.mutation_audit)
        data_axis["mutation_candidate_supply"] = candidate_audit
        implementation_checks = {
            "architecture_factory": "PASS",
            "full_model_ntp_mtp_forward": model_forward["status"],
            "base_tokenizer_artifact": "PASS",
            "overlay_receipt_and_row_scan": "PASS",
            "overlay_content_and_mask_hashes": "PASS",
            "overlay_source_reconstruction": reconstruction["status"],
            "anchored_instruction_rows": "PASS",
            "byte_kd_k4_mapping_and_alignment": "PASS",
            "byte_kd_real_teacher_forward": teacher_smoke["status"],
            "mutation_candidate_supply_audit": (
                "PASS" if candidate_audit["candidate_jobs"] >= candidate_audit["section15_minimum_jobs"]
                else "FAIL"
            ),
            "training_steps_executed": 0,
        }
        report = {
            "schema": "CoQTokV7FullValidationV1",
            "created_utc": now_utc(),
            "overall_status": (
                "READY_FULL_V7" if data_axis["status"] == "PASS"
                else "IMPLEMENTATION_READY_DATA_AXIS_PROVISIONAL"
            ),
            "implementation_checks": implementation_checks,
            "architecture": spec_receipt(cfg),
            "full_model_forward": model_forward,
            "base_manifest": base.manifest(),
            "base_manifest_sha256": base.manifest_hash(),
            "overlay_manifest": overlay.manifest(),
            "overlay_receipt": overlay_receipt,
            "overlay_hash_results": overlay_hashes,
            "overlay_source_reconstruction": reconstruction,
            "data_axis": data_axis,
            "mutation_candidate_audit": candidate_audit,
            "byte_kd": {
                "preflight": kd_preflight,
                "base_alignment_sample": base_alignment,
                "overlay_alignment_sample": overlay_alignment,
                "teacher_smoke": teacher_smoke,
            },
        }
        atomic_json(args.report, report)
        print(json.dumps({
            "overall_status": report["overall_status"],
            "implementation_checks": implementation_checks,
            "data_axis": data_axis,
            "base_alignment": base_alignment,
            "overlay_alignment": overlay_alignment,
            "teacher_smoke": teacher_smoke,
            "report": str(args.report.resolve()),
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        base.close()
        overlay.close()


if __name__ == "__main__":
    raise SystemExit(main())
