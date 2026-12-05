"""Real logits-backed candidate enumeration for the v7 adaptive policy.

The implementation uses deterministic beam enumeration, never iid sampling.
It is intentionally cache-agnostic so it is a correctness reference that works
with both PQode and Hugging Face benchmark adapters.  An absorbed-MLA KV-cache
decoder can replace the mechanics later, but it must reproduce this ordering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.nn.functional as F

from .adaptive_candidates import Candidate, CandidateBatch, prompt_digest


class LogitsTextModel(Protocol):
    tokenizer: Any
    device: str

    def logits(self, input_ids: torch.Tensor) -> torch.Tensor: ...
    def encode(self, text: str) -> list[int]: ...

    @property
    def max_context(self) -> int: ...


@dataclass(frozen=True)
class BeamConfig:
    max_new_tokens: int = 128
    per_beam_topk: int = 8
    length_penalty: float = 0.0
    eos_token_id: int | None = None

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0 or self.per_beam_topk <= 0:
            raise ValueError("generation lengths/top-k must be positive")


@dataclass
class _Beam:
    tokens: tuple[int, ...]
    logprob: float
    finished: bool = False

    def rank_score(self, prompt_len: int, penalty: float) -> float:
        generated = max(1, len(self.tokens) - prompt_len)
        return self.logprob / (generated**penalty) if penalty else self.logprob


class EnumeratedBeamCandidateSource:
    def __init__(self, model: LogitsTextModel, config: BeamConfig | None = None) -> None:
        self.model = model
        self.config = config or BeamConfig()

    def _decode(self, ids: tuple[int, ...]) -> str:
        try:
            return str(self.model.tokenizer.decode(list(ids)))
        except TypeError:
            return str(self.model.tokenizer.decode(ids))

    def enumerate(
        self,
        prompt: str,
        count: int,
        *,
        exclude_keys: frozenset[str] = frozenset(),
    ) -> CandidateBatch:
        if count <= 0:
            raise ValueError("count must be positive")
        cfg = self.config
        prompt_ids = self.model.encode(prompt)
        max_prompt = max(1, self.model.max_context - cfg.max_new_tokens)
        prompt_ids = prompt_ids[-max_prompt:]
        if not prompt_ids:
            raise ValueError("prompt encoded to no tokens")

        # Search wider than the requested number so content-level dedup and an
        # expansion's exclusions still leave enough distinct answers.
        width = min(32, max(count + len(exclude_keys) + 4, count * 2))
        beams = [_Beam(tuple(prompt_ids), 0.0)]
        root_agreement: float | None = None
        model_calls = 0

        for _ in range(cfg.max_new_tokens):
            active = [beam for beam in beams if not beam.finished]
            if not active:
                break
            # Finished beams are kept as candidates but are not fed through the
            # model again. Active beams have equal length at each search depth.
            tensor = torch.tensor(
                [beam.tokens for beam in active],
                dtype=torch.long,
                device=self.model.device,
            )
            logits = self.model.logits(tensor)[:, -1].float()
            model_calls += 1
            log_probs = F.log_softmax(logits, dim=-1)
            if root_agreement is None:
                probs = log_probs[0].exp()
                root_agreement = float((probs * probs).sum().item())

            expanded: list[_Beam] = [beam for beam in beams if beam.finished]
            k = min(cfg.per_beam_topk, log_probs.shape[-1])
            values, indices = torch.topk(log_probs, k=k, dim=-1)
            for row, beam in enumerate(active):
                for value, token in zip(values[row].tolist(), indices[row].tolist()):
                    token = int(token)
                    expanded.append(
                        _Beam(
                            beam.tokens + (token,),
                            beam.logprob + float(value),
                            finished=cfg.eos_token_id is not None and token == cfg.eos_token_id,
                        )
                    )
            expanded.sort(
                key=lambda beam: beam.rank_score(len(prompt_ids), cfg.length_penalty),
                reverse=True,
            )
            beams = expanded[:width]

        p_hash = prompt_digest(prompt)
        candidates: list[Candidate] = []
        seen = set(exclude_keys)
        for beam in sorted(
            beams,
            key=lambda item: item.rank_score(len(prompt_ids), cfg.length_penalty),
            reverse=True,
        ):
            generated = beam.tokens[len(prompt_ids) :]
            if cfg.eos_token_id is not None and cfg.eos_token_id in generated:
                generated = generated[: generated.index(cfg.eos_token_id)]
            candidate = Candidate(
                content=self._decode(generated),
                token_ids=generated,
                score=beam.rank_score(len(prompt_ids), cfg.length_penalty),
                conditioning_digest=p_hash,
                generation_method="enumerated",
                metadata={"raw_logprob": beam.logprob, "finished": beam.finished},
            )
            if candidate.key in seen:
                continue
            seen.add(candidate.key)
            candidates.append(candidate)
            if len(candidates) == count:
                break
        if len(candidates) != count:
            raise RuntimeError(
                f"beam enumeration found only {len(candidates)} distinct answers; requested {count}"
            )
        return CandidateBatch(
            candidates=tuple(candidates),
            agreement=float(root_agreement if root_agreement is not None else 1.0),
            agreement_metric="sum_p_squared",
            trace={
                "method": "deterministic_beam_enumeration",
                "agreement_scope": "full-vocabulary collision probability at first decode token",
                "beam_width": width,
                "model_calls": model_calls,
                "sampled": False,
            },
        )
