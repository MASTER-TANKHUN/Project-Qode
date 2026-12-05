from __future__ import annotations

import torch

from serving.speculative import (
    hybrid_draft,
    prompt_lookup_draft,
    verify_greedy_draft,
)


def test_prompt_lookup_uses_latest_prior_suffix_match():
    # Live suffix [1,2,3] previously occurs twice; the latest one is followed
    # by 8,9 and is therefore the source.
    tokens = [1, 2, 3, 7, 1, 2, 3, 8, 9, 1, 2, 3]
    assert prompt_lookup_draft(tokens, ngram_size=3, max_draft_tokens=4) == (8, 9, 1, 2)


def test_hybrid_draft_never_calls_mtp_when_lookup_fires():
    class Model:
        mtp_modules = [object()]

        def mtp_draft(self, *args, **kwargs):
            raise AssertionError("MTP must only fill prompt-lookup silence")

    inputs = torch.tensor([[1, 2, 3, 4, 1, 2, 3]])
    result = hybrid_draft(Model(), inputs, max_draft_tokens=3)
    assert result.source == "prompt_lookup" and result.token_ids == (4, 1, 2)


def test_hybrid_draft_uses_mtp_only_when_lookup_is_silent():
    class Model:
        mtp_modules = [object()] * 6

        def mtp_draft(self, input_ids, max_additional_tokens):
            assert max_additional_tokens == 3
            return torch.tensor([[10, 11, 12, 13]])

    result = hybrid_draft(
        Model(), torch.tensor([[1, 2, 3, 4]]), max_draft_tokens=4
    )
    assert result.source == "mtp" and result.token_ids == (10, 11, 12, 13)


def test_target_verification_accepts_only_consecutive_matching_prefix():
    class Model:
        def __call__(self, input_ids):
            # At the three verification positions, target greedy is 5,6,7.
            logits = torch.full((1, input_ids.shape[1], 16), -10.0)
            logits[0, 1, 5] = 10
            logits[0, 2, 6] = 10
            logits[0, 3, 7] = 10
            return {"logits": logits}

    result = verify_greedy_draft(Model(), torch.tensor([[1, 2]]), [5, 9, 7])
    assert result.accepted == (5,)
    assert result.rejected_draft_token == 9 and result.target_token == 6
    assert not result.all_accepted
