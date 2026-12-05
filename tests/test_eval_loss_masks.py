from __future__ import annotations

import torch

from eval.harness import EvalConfig, held_out_loss
from train.shards import Shard, ShardSet, write_shard


class CapturingModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.labels: list[torch.Tensor] = []

    def forward(self, input_ids, *, labels, **kwargs):
        self.labels.append(labels.detach().cpu().clone())
        return {"loss": input_ids.sum() * 0.0 + 2.0}


def test_held_out_loss_respects_v3_target_mask(tmp_path):
    path = tmp_path / "validation_0000"
    write_shard(
        [[1, 10, 11, 12, 2, 3]],
        path,
        split="validation",
        sequence_length=6,
        vocab_size=128,
        tokenizer_id="QTok-16k",
        tokenizer_revision="V2",
        tokenizer_artifact_sha256="test",
        loss_masks=[[0, 1, 0, 1, 1, 0]],
    )
    shards = ShardSet([Shard(path)])
    model = CapturingModel()
    try:
        result = held_out_loss(
            model,
            shards,
            EvalConfig(max_sequences=1, micro_batch_size=1),
            device="cpu",
        )
    finally:
        shards.close()
    assert result["eval_loss"] == 2.0
    assert model.labels[0].tolist() == [[10, -100, 12, 2, -100]]
