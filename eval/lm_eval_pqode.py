r"""lm-evaluation-harness adapter for PQode checkpoints.

GIBC V2 Track 01 scores every submission with lm-evaluation-harness on
HellaSwag, ARC-Easy, PIQA, WinoGrande and WikiText-103 perplexity. The in-house
suite in ``eval/benchmarks.py`` follows the harness conventions but is not the
harness, so a number from it is not the number a judge will reproduce. This
adapter puts a PQode checkpoint behind the harness's own ``LM`` interface:
request construction, prompt formatting, normalization and metrics are the
harness's, and only the forward pass is ours.

Tokenization mirrors ``HFLM`` exactly, because that is what the published
baselines were scored with:

* trailing whitespace on the context moves to the continuation;
* the continuation is the suffix of ``encode(context + continuation)`` after
  ``encode(context)``, so a BPE merge across the boundary is scored as the
  model would actually see it;
* an empty context is replaced by BOS, the token every training document
  starts with, and BOS is also the prefix of the first rolling window.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from lm_eval import utils as lm_utils  # noqa: E402
from lm_eval.api.model import LM  # noqa: E402
from lm_eval.api.registry import register_model  # noqa: E402


@register_model("pqode")
class PQodeHarnessLM(LM):
    """A PQode checkpoint driven through the harness ``LM`` interface."""

    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda",
        batch_tokens: int = 32_768,
        dtype: str = "bfloat16",
    ) -> None:
        super().__init__()
        from scripts.run_benchmarks import load_pqode, resolve_checkpoint

        self.checkpoint = resolve_checkpoint(Path(checkpoint))
        adapter = load_pqode(self.checkpoint, device)
        self.model = adapter.model.eval()
        self.tokenizer = adapter.tokenizer
        self.max_length = int(adapter.context)
        self.device_name = device
        # Budget in *input* tokens per forward pass. The logit tensor is
        # batch_tokens x vocab, so this is the knob that bounds eval memory.
        self.batch_tokens = int(batch_tokens)
        self.autocast_dtype = {"bfloat16": torch.bfloat16, "float32": None}[dtype]
        self.bos_id = int(self.tokenizer.bos_id)
        self.eos_id = int(self.tokenizer.eos_id)

    # -- accounting -------------------------------------------------------

    @property
    def trainable_parameters(self) -> int:
        # De-duplicated by identity: the tied LM head is the embedding matrix,
        # and the rules count it once, as the optimizer does.
        unique = {id(p): p for p in self.model.parameters() if p.requires_grad}
        return sum(p.numel() for p in unique.values())

    # -- forward ----------------------------------------------------------

    def _logits(self, rows: list[list[int]], width: int) -> torch.Tensor:
        tensor = torch.full((len(rows), width), self.eos_id, dtype=torch.long)
        for index, ids in enumerate(rows):
            tensor[index, : len(ids)] = torch.as_tensor(ids, dtype=torch.long)
        tensor = tensor.to(self.device_name)
        use_autocast = self.autocast_dtype is not None and tensor.device.type == "cuda"
        with torch.no_grad(), torch.autocast(
            "cuda", dtype=self.autocast_dtype or torch.float32, enabled=use_autocast
        ):
            # Right padding is safe: the model is causal, and only positions
            # before each row's own length are read back.
            return self.model(tensor)["logits"]

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]
        whole = self.tokenizer.encode(context + continuation)
        context_enc = self.tokenizer.encode(context)
        return context_enc, whole[len(context_enc):]

    def _score(
        self, items: list[tuple[list[int], list[int]]], disable_tqdm: bool
    ) -> list[tuple[float, bool]]:
        """(context tokens, continuation tokens) -> (summed log-prob, greedy match)."""
        windows = []
        for index, (context_enc, continuation_enc) in enumerate(items):
            full = (context_enc + continuation_enc)[-(self.max_length + 1):]
            n_cont = min(len(continuation_enc), len(full) - 1)
            windows.append((index, full[:-1], full[len(full) - n_cont:], n_cont))

        results: list[tuple[float, bool] | None] = [None] * len(items)
        # Longest first, so the first row of every chunk sets its padded width.
        order = sorted(range(len(windows)), key=lambda i: -len(windows[i][1]))
        progress = tqdm(total=len(order), disable=disable_tqdm, desc="pqode loglikelihood")
        cursor = 0
        while cursor < len(order):
            width = max(1, len(windows[order[cursor]][1]))
            per_chunk = max(1, self.batch_tokens // width)
            chunk = [windows[i] for i in order[cursor: cursor + per_chunk]]
            cursor += len(chunk)
            logits = self._logits([w[1] for w in chunk], width)
            for row, (index, inputs, targets, n_cont) in enumerate(chunk):
                if n_cont <= 0:
                    results[index] = (0.0, True)
                    continue
                end = len(inputs)
                sliced = logits[row, end - n_cont: end].float()
                target = torch.as_tensor(targets, dtype=torch.long, device=sliced.device)
                logprobs = F.log_softmax(sliced, dim=-1)
                total = float(logprobs.gather(-1, target.unsqueeze(-1)).sum())
                greedy = bool((sliced.argmax(dim=-1) == target).all())
                results[index] = (total, greedy)
            progress.update(len(chunk))
        progress.close()
        return [r for r in results if r is not None]

    # -- harness interface ------------------------------------------------

    def loglikelihood(self, requests, disable_tqdm: bool = False) -> list[tuple[float, bool]]:
        items = []
        for request in requests:
            context, continuation = request.args
            if context == "":
                items.append(([self.bos_id], self.tokenizer.encode(continuation)))
            else:
                items.append(self._encode_pair(context, continuation))
        return self._score(items, disable_tqdm)

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False) -> list[float]:
        scores = []
        for request in tqdm(requests, disable=disable_tqdm, desc="pqode rolling"):
            (text,) = request.args
            windows = [
                lm_utils.make_disjoint_window(window)
                for window in lm_utils.get_rolling_token_windows(
                    token_list=self.tokenizer.encode(text),
                    prefix_token=self.bos_id,
                    max_seq_len=self.max_length,
                    context_len=1,
                )
            ]
            parts = self._score([(list(c), list(t)) for c, t in windows], disable_tqdm=True)
            scores.append(sum(total for total, _ in parts))
        return scores

    def generate_until(self, requests, disable_tqdm: bool = False) -> list[str]:
        """Greedy decoding. None of the Track 01 tasks generate; kept for demos."""
        outputs = []
        for request in tqdm(requests, disable=disable_tqdm, desc="pqode generate"):
            context, gen_kwargs = request.args
            until = gen_kwargs.get("until") or []
            if isinstance(until, str):
                until = [until]
            max_new = int(gen_kwargs.get("max_gen_toks", 256))
            prompt = self.tokenizer.encode(context)[-(self.max_length - max_new):] or [self.bos_id]
            generated: list[int] = []
            for _ in range(max_new):
                window = (prompt + generated)[-self.max_length:]
                next_id = int(self._logits([window], len(window))[0, len(window) - 1].argmax())
                if next_id == self.eos_id:
                    break
                generated.append(next_id)
                if until and any(stop in self.tokenizer.decode(generated) for stop in until):
                    break
            text = self.tokenizer.decode(generated)
            for stop in until:
                text = text.split(stop)[0]
            outputs.append(text)
        return outputs
