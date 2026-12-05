"""On-the-fly Hugging Face teacher for CoQTok-v7 byte-prefix KD."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .byte_marginal import (
    ALGORITHM_VERSION,
    PrefixSpace,
    byte_prefix_marginal_kl,
    choose_positions_stateless,
    hf_byte_bpe_token_bytes,
    qtok_token_bytes,
    token_bytes_sha256,
)


DEFAULT_TEACHER = Path(
    r"D:\PQode\M2Data\baseline_models\HuggingFaceTB__SmolLM2-135M"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ByteMarginalKDConfig:
    prefix_bytes: int = 4
    top_k: int = 64
    positions_per_sequence: int = 4
    # Bound teacher attention independently of the teacher checkpoint's native
    # context.  A 2,048-token QTok row can expand to >6k teacher tokens; letting
    # a nominally sparse auxiliary term run 8k attention would dominate both
    # memory and wall time on the 12 GB training card.
    max_teacher_tokens_per_sequence: int = 2048
    temperature: float = 1.0
    loss_weight: float = 0.05
    seed: int = 20260822

    def __post_init__(self) -> None:
        if self.prefix_bytes != 4:
            raise ValueError("CoQTok-v7 requires byte-marginal k=4")
        if (
            self.top_k <= 0
            or self.positions_per_sequence <= 0
            or self.max_teacher_tokens_per_sequence <= 0
        ):
            raise ValueError(
                "top_k, positions_per_sequence, and max_teacher_tokens_per_sequence "
                "must be positive"
            )
        if self.temperature <= 0 or self.loss_weight <= 0:
            raise ValueError("temperature and loss_weight must be positive")


@dataclass(frozen=True)
class _PreparedRow:
    source_row: int
    teacher_ids: tuple[int, ...]
    selected: tuple[tuple[int, int], ...]  # (student position, teacher logit position)


class HFByteMarginalDistiller:
    """Frozen byte-level BPE teacher with sparse aligned-position supervision."""

    def __init__(
        self,
        teacher_path: str | Path,
        *,
        student_tokenizer: Any,
        device: torch.device | str,
        config: ByteMarginalKDConfig | None = None,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.path = Path(teacher_path).resolve()
        if not self.path.is_dir():
            raise FileNotFoundError(f"byte-marginal teacher not found: {self.path}")
        self.config = config or ByteMarginalKDConfig()
        self.loss_weight = self.config.loss_weight
        self.device = torch.device(device)
        self.student_tokenizer = student_tokenizer
        self.student_token_bytes = qtok_token_bytes(student_tokenizer)
        self.student_space = PrefixSpace.from_token_bytes(
            self.student_token_bytes, prefix_bytes=self.config.prefix_bytes
        )
        self.student_special_ids = {
            int(token_id) for token_id in student_tokenizer.special_tokens.values()
        }

        self.teacher_tokenizer = AutoTokenizer.from_pretrained(
            str(self.path), local_files_only=True, use_fast=True
        )
        if not getattr(self.teacher_tokenizer, "is_fast", False):
            raise RuntimeError("byte-marginal alignment requires a fast byte-level BPE tokenizer")
        self.teacher_token_bytes = hf_byte_bpe_token_bytes(self.teacher_tokenizer)
        self.teacher_prefixes = tuple(
            piece[: self.config.prefix_bytes] if piece else None
            for piece in self.teacher_token_bytes
        )
        self.teacher_mapping_sha256 = token_bytes_sha256(self.teacher_token_bytes)

        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.teacher = AutoModelForCausalLM.from_pretrained(
            str(self.path),
            local_files_only=True,
            torch_dtype=dtype,
        ).to(self.device)
        self.teacher.eval()
        self.teacher.requires_grad_(False)
        self.teacher_context = int(
            getattr(self.teacher.config, "max_position_embeddings", 2048)
        )
        if self.config.top_k > int(self.teacher.config.vocab_size):
            raise ValueError("teacher top_k exceeds teacher vocabulary")

        files = {}
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            path = self.path / name
            if not path.exists():
                raise FileNotFoundError(f"teacher identity file missing: {path}")
            files[name] = _sha256_file(path)
        self._identity = {
            "enabled": True,
            "role": "auxiliary_not_primary",
            "algorithm": ALGORITHM_VERSION,
            "config": asdict(self.config),
            "teacher_path": str(self.path),
            "teacher_model_type": str(self.teacher.config.model_type),
            "teacher_architecture": list(getattr(self.teacher.config, "architectures", [])),
            "teacher_vocab_size": int(self.teacher.config.vocab_size),
            "teacher_files_sha256": files,
            "teacher_token_bytes_sha256": self.teacher_mapping_sha256,
            "student_prefix_mapping_sha256": self.student_space.mapping_sha256,
            "student_tokenizer_artifact_sha256": student_tokenizer.artifact_sha256,
            "approximation": (
                "top-K bounded token-prefix trie with explicit residual OTHER; "
                "no renormalisation of omitted teacher mass"
            ),
            "mfu_accounting": "student FLOPs only; teacher forward reported separately",
        }

    def identity(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._identity, sort_keys=True))

    def preflight(self) -> dict[str, Any]:
        ordinary_student = sum(piece is not None for piece in self.student_token_bytes)
        ordinary_teacher = sum(piece is not None for piece in self.teacher_token_bytes)
        first_bytes = {piece[0] for piece in self.student_token_bytes if piece}
        if first_bytes != set(range(256)):
            missing = sorted(set(range(256)) - first_bytes)
            raise RuntimeError(f"student tokenizer lacks byte fallback coverage: {missing}")
        return {
            **self.identity(),
            "student_ordinary_tokens": ordinary_student,
            "teacher_ordinary_tokens": ordinary_teacher,
            "student_prefix_groups": len(self.student_space.prefixes),
            "byte_fallback_coverage": "256/256",
        }

    def _row_bytes(self, row: torch.Tensor) -> tuple[bytes, tuple[int | None, ...]]:
        pieces: list[bytes] = []
        boundaries: list[int | None] = []
        offset = 0
        for raw_token_id in row.detach().cpu().tolist():
            token_id = int(raw_token_id)
            piece = self.student_token_bytes[token_id]
            if piece is None:
                # Preserve a valid text boundary without pretending a control
                # spelling belongs to the corpus. Such positions are never KD
                # targets, but later ordinary-token offsets remain alignable.
                pieces.append(b"\n")
                offset += 1
                boundaries.append(None)
            else:
                pieces.append(piece)
                offset += len(piece)
                boundaries.append(offset)
        return b"".join(pieces), tuple(boundaries)

    def _teacher_ids_exact(self, raw: bytes) -> tuple[int, ...] | None:
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return None
        ids = tuple(
            int(token_id)
            for token_id in self.teacher_tokenizer.encode(text, add_special_tokens=False)
        )
        try:
            reconstructed = b"".join(self.teacher_token_bytes[token_id] or b"" for token_id in ids)
        except IndexError:
            return None
        # A special/normalising teacher is not a byte-level BPE teacher for this
        # row. Fail this row closed instead of aligning plausible wrong offsets.
        if any(self.teacher_token_bytes[token_id] is None for token_id in ids):
            return None
        return ids if reconstructed == raw else None

    def _prepare_row(
        self,
        input_row: torch.Tensor,
        label_row: torch.Tensor,
        *,
        optimizer_step: int,
        micro_step: int,
        row_index: int,
    ) -> _PreparedRow | None:
        # Loss-masked grounded rows can have a large PAD tail.  Feeding that
        # tail to the teacher (specials are represented by a neutral newline)
        # both wastes context and can push an otherwise valid row over the
        # teacher's context limit.  A causal teacher needs no token after the
        # final position whose label can contribute, so trim there before byte
        # reconstruction.  This is also safer than trimming on PAD id: context
        # masks, not token spelling, are the authoritative loss policy.
        valid_positions = torch.nonzero(label_row != -100, as_tuple=False).flatten()
        if valid_positions.numel() == 0:
            return None
        stop = int(valid_positions[-1].item()) + 1
        input_row = input_row[:stop]
        label_row = label_row[:stop]
        raw, student_boundaries = self._row_bytes(input_row)
        teacher_ids = self._teacher_ids_exact(raw)
        if not teacher_ids:
            return None
        teacher_after: dict[int, int] = {}
        offset = 0
        for position, token_id in enumerate(teacher_ids):
            piece = self.teacher_token_bytes[token_id]
            assert piece is not None
            offset += len(piece)
            teacher_after[offset] = position

        labels = [int(value) for value in label_row.detach().cpu().tolist()]
        aligned = []
        for student_position, boundary in enumerate(student_boundaries):
            if (
                boundary is None
                or labels[student_position] == -100
                or labels[student_position] in self.student_special_ids
            ):
                continue
            teacher_position = teacher_after.get(boundary)
            if (
                teacher_position is not None
                and teacher_position
                < min(self.teacher_context, self.config.max_teacher_tokens_per_sequence)
            ):
                aligned.append((student_position, teacher_position))
        selected = choose_positions_stateless(
            aligned,
            count=self.config.positions_per_sequence,
            seed=self.config.seed,
            optimizer_step=optimizer_step,
            micro_step=micro_step,
            row=row_index,
        )
        if not selected:
            return None
        # Teacher logits at position p are causal: input after p cannot affect
        # them.  Retain only through the latest selected teacher position rather
        # than forwarding the complete row.  The selected positions are exact
        # token boundaries from the full byte reconstruction, so the truncated
        # token-id prefix is identical to the corresponding causal prefix.
        teacher_stop = max(teacher_position for _, teacher_position in selected) + 1
        return _PreparedRow(
            row_index, teacher_ids[:teacher_stop], tuple(selected)
        )

    @torch.no_grad()
    def _teacher_topk(
        self, rows: list[_PreparedRow]
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]], int]:
        max_len = max(len(row.teacher_ids) for row in rows)
        pad_id = self.teacher_tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.teacher_tokenizer.eos_token_id
        if pad_id is None:
            pad_id = 0
        input_ids = torch.full(
            (len(rows), max_len), int(pad_id), dtype=torch.long, device=self.device
        )
        attention_mask = torch.zeros_like(input_ids)
        selected: list[tuple[int, int]] = []
        for row_index, row in enumerate(rows):
            ids = torch.tensor(row.teacher_ids, dtype=torch.long, device=self.device)
            input_ids[row_index, : len(row.teacher_ids)] = ids
            attention_mask[row_index, : len(row.teacher_ids)] = 1
            selected.extend((row_index, teacher_position) for _, teacher_position in row.selected)

        base = getattr(self.teacher, "model", None)
        if base is None:
            base = self.teacher.get_base_model()
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            hidden = base(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
            rows_index = torch.tensor([row for row, _ in selected], device=self.device)
            positions_index = torch.tensor([position for _, position in selected], device=self.device)
            selected_hidden = hidden[rows_index, positions_index]
            head = self.teacher.get_output_embeddings().weight
            logits = selected_hidden @ head.t()
        scaled = logits.float() / self.config.temperature
        normalizer = torch.logsumexp(scaled, dim=-1, keepdim=True)
        values, ids = torch.topk(scaled, k=self.config.top_k, dim=-1)
        probabilities = torch.exp(values - normalizer)
        teacher_tokens = int(attention_mask.sum().item())
        return ids, probabilities, selected, teacher_tokens

    def compute_loss(
        self,
        *,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        student_hidden: torch.Tensor,
        student_head_weight: torch.Tensor,
        optimizer_step: int,
        micro_step: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        rows = []
        for row_index in range(input_ids.shape[0]):
            prepared = self._prepare_row(
                input_ids[row_index],
                labels[row_index],
                optimizer_step=optimizer_step,
                micro_step=micro_step,
                row_index=row_index,
            )
            if prepared is not None:
                rows.append(prepared)
        if not rows:
            zero = student_hidden.sum() * 0.0
            return zero, {
                "byte_kd_positions": 0.0,
                "byte_kd_teacher_tokens": 0.0,
                "byte_kd_alignment_rows": 0.0,
            }

        teacher_ids, teacher_probs, _, teacher_tokens = self._teacher_topk(rows)
        hidden_positions = [
            (prepared.source_row, student_position)
            for prepared in rows
            for student_position, _ in prepared.selected
        ]
        row_index = torch.tensor([row for row, _ in hidden_positions], device=input_ids.device)
        position_index = torch.tensor(
            [position for _, position in hidden_positions], device=input_ids.device
        )
        selected_student_hidden = student_hidden[row_index, position_index]
        student_logits = selected_student_hidden @ student_head_weight.to(
            selected_student_hidden.dtype
        ).t()
        loss, stats = byte_prefix_marginal_kl(
            student_logits,
            student_space=self.student_space,
            teacher_topk_ids=teacher_ids,
            teacher_topk_probabilities=teacher_probs,
            teacher_prefixes=self.teacher_prefixes,
            temperature=self.config.temperature,
        )
        return loss, {
            "byte_kd_positions": float(stats.positions),
            "byte_kd_teacher_tokens": float(teacher_tokens),
            "byte_kd_alignment_rows": float(len(rows)),
            "byte_kd_topk_mass": stats.mean_topk_mass,
            "byte_kd_mapped_mass": stats.mean_mapped_mass,
            "byte_kd_categories": stats.mean_categories,
            "byte_kd_trie_nodes": stats.mean_trie_nodes,
        }
