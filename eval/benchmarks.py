r"""The 40M checkpoint suite: HellaSwag, ARC-C, PIQA, WinoGrande, MMLU, GSM8K, LAMBADA.

``goal/conversation.md`` sets these seven and their score bands, and is explicit
about the one thing that makes the numbers comparable at all:

    "ให้รัน weights ทุกตัวด้วย harness + commit + prompt + shots + tokenizer
     settings ชุดเดียวกัน แล้วทำตารางใหม่เอง"

So a PQode checkpoint and a Hugging Face baseline go through the *same* code
path here. Only the tokenizer differs, which it must — a model can only be
scored with the tokenizer it was trained on.

**Scoring follows the lm-evaluation-harness conventions**, because the published
numbers this project compares against were produced that way and a different
convention would silently reprice every baseline:

* multiple choice is scored by the summed log-probability of each continuation
  given the context, with the context tokens masked out;
* ``acc_norm`` divides that by the continuation's **character** length, not its
  token count. Character normalization is what the harness does, and it matters
  here more than usual: QTok-16k and GPT-NeoX's tokenizer split the same ending
  into different numbers of tokens, so token-normalized scores would not be
  comparable across models at all;
* WinoGrande uses *partial evaluation* — the option is substituted into the
  blank and only the text **after** the blank is scored, since the text before
  it differs between the two candidates and would otherwise dominate;
* LAMBADA is exact match on the final word, greedy;
* GSM8K is generative. A 40M model is expected to score ~0 and conversation.md
  says so; it is here to confirm the number is 0 for the right reason.

Nothing here is trained on. The data lives under ``eval_reserve``, a path the
corpus builder refuses by name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence

import torch
import torch.nn.functional as F

EVAL_ROOT = Path(r"D:\PQode\M2Data\eval_reserve")


# ---------------------------------------------------------------------------
# Model adapter
# ---------------------------------------------------------------------------


class ScorableModel(Protocol):
    def logits(self, input_ids: torch.Tensor) -> torch.Tensor: ...
    def encode(self, text: str) -> list[int]: ...
    @property
    def max_context(self) -> int: ...


@dataclass
class PQodeAdapter:
    """A PQode checkpoint plus its QTok artifact."""

    model: Any
    tokenizer: Any
    context: int = 2048
    device: str = "cuda"

    def logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.model(input_ids)["logits"].float()

    def new_kv_cache(self) -> Any:
        return self.model.new_kv_cache()

    def cached_logits(self, input_ids: torch.Tensor, cache: Any) -> torch.Tensor:
        with torch.no_grad():
            return self.model.forward_cached(input_ids, cache)["logits"].float()

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    @property
    def max_context(self) -> int:
        return self.context


@dataclass
class HFAdapter:
    """A Hugging Face causal LM, driven through the identical interface."""

    model: Any
    tokenizer: Any
    device: str = "cuda"

    def logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.model(input_ids).logits.float()

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    @property
    def max_context(self) -> int:
        limit = getattr(self.model.config, "max_position_embeddings", 2048)
        return min(int(limit), 2048)


# ---------------------------------------------------------------------------
# Core scoring
# ---------------------------------------------------------------------------


def _encode_pair(
    model: ScorableModel, context: str, continuation: str
) -> tuple[list[int], list[int]]:
    """Encode a context/continuation pair without assuming a stable BPE cut."""
    ctx_ids = model.encode(context)
    full_ids = model.encode(context + continuation)

    # BPE can merge the last context token with the first continuation token,
    # so the context is not always a prefix of the full encoding. Fall back to
    # the longest shared prefix, which is what the boundary really is.
    shared = 0
    for a, b in zip(ctx_ids, full_ids):
        if a != b:
            break
        shared += 1

    return full_ids[:shared], full_ids[shared:]


def continuation_logprob(
    model: ScorableModel, context: str, continuation: str, device: str
) -> tuple[float, int]:
    """Summed log P(continuation | context), and the continuation's token count.

    The context is encoded separately from ``context + continuation`` rather
    than being split by string length, because BPE merges across the boundary:
    a naive split would score a different token sequence than the model would
    actually see.
    """
    prefix_ids, cont_ids = _encode_pair(model, context, continuation)

    if not cont_ids:
        return float("-inf"), 0

    window = model.max_context
    ids = (prefix_ids + cont_ids)[-window:]
    n_cont = min(len(cont_ids), len(ids) - 1)
    if n_cont <= 0:
        return float("-inf"), 0

    tensor = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model.logits(tensor)[0]                 # (T, V)
    log_probs = F.log_softmax(logits[:-1], dim=-1)   # predicting positions 1..T-1
    targets = torch.tensor(ids[1:], dtype=torch.long, device=device)
    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return float(token_lp[-n_cont:].sum().item()), n_cont


@dataclass
class BenchmarkResult:
    name: str
    n: int
    acc: float
    acc_norm: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def format(self) -> str:
        norm = f"  acc_norm {self.acc_norm * 100:5.2f}" if self.acc_norm is not None else ""
        return f"{self.name:14} n={self.n:>6,}  acc {self.acc * 100:5.2f}{norm}"


def score_multiple_choice(
    model: ScorableModel,
    items: Iterable[tuple[str, list[str], int]],
    device: str,
    name: str,
    limit: int | None = None,
) -> BenchmarkResult:
    """items: (context, choices, gold_index)."""
    correct = 0
    correct_norm = 0
    total = 0
    for context, choices, gold in items:
        if limit and total >= limit:
            break
        scores = []
        for choice in choices:
            total_lp, _ = continuation_logprob(model, context, choice, device)
            # Character normalization, per the harness. See the module docstring
            # for why this is not token normalization.
            chars = max(len(choice), 1)
            scores.append((total_lp, total_lp / chars))
        if max(range(len(scores)), key=lambda i: scores[i][0]) == gold:
            correct += 1
        if max(range(len(scores)), key=lambda i: scores[i][1]) == gold:
            correct_norm += 1
        total += 1
    if not total:
        return BenchmarkResult(name, 0, 0.0, 0.0)
    return BenchmarkResult(name, total, correct / total, correct_norm / total)


# ---------------------------------------------------------------------------
# Dataset loaders -- each yields (context, choices, gold)
# ---------------------------------------------------------------------------


def _parquet_rows(pattern: str) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    paths = sorted(EVAL_ROOT.glob(pattern))
    if not paths:
        raise FileNotFoundError(
            f"no eval data at {EVAL_ROOT / pattern}; run scripts/corpus_queue/fetch_eval_suite.py"
        )
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(pq.read_table(path).to_pylist())
    return rows


def load_hellaswag() -> list[tuple[str, list[str], int]]:
    out = []
    for row in _parquet_rows("Rowan__hellaswag/data/validation-*.parquet"):
        # The harness normalizes the activity label into the context and strips
        # the bracketed placeholders HellaSwag ships in its raw text.
        ctx = f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}".strip()
        ctx = re.sub(r"\[.*?\]", "", ctx).replace("  ", " ")
        endings = [" " + re.sub(r"\[.*?\]", "", e).replace("  ", " ").strip() for e in row["endings"]]
        out.append((ctx, endings, int(row["label"])))
    return out


def load_arc_challenge() -> list[tuple[str, list[str], int]]:
    out = []
    for row in _parquet_rows("allenai__ai2_arc/ARC-Challenge/test-*.parquet"):
        choices = row["choices"]
        labels = list(choices["label"])
        texts = list(choices["text"])
        answer = row["answerKey"]
        if answer not in labels:
            continue  # a handful of rows carry a key with no matching option
        out.append((f"Question: {row['question']}\nAnswer:",
                    [" " + t for t in texts], labels.index(answer)))
    return out


def load_piqa() -> list[tuple[str, list[str], int]]:
    out = []
    for row in _parquet_rows("ybisk__piqa/plain_text/validation/*.parquet"):
        out.append((f"Question: {row['goal']}\nAnswer:",
                    [" " + row["sol1"], " " + row["sol2"]], int(row["label"])))
    return out


def load_winogrande() -> list[tuple[str, list[str], int]]:
    """Partial evaluation: score only what follows the blank.

    Both candidates share everything after the blank and differ before it, so
    scoring the whole sentence would mostly measure the prior on the option
    word rather than whether it fits. The harness scores the suffix given each
    substituted prefix, which is the comparison that means something.
    """
    out = []
    for row in _parquet_rows("allenai__winogrande/winogrande_xl/validation-*.parquet"):
        sentence = row["sentence"]
        idx = sentence.index("_")
        suffix = sentence[idx + 1:]
        contexts = [sentence[:idx] + row["option1"], sentence[:idx] + row["option2"]]
        gold = int(row["answer"]) - 1
        # Encoded as a "choice" of one shared continuation over two contexts;
        # score_multiple_choice cannot express that, so it is folded here.
        out.append((contexts, [suffix], gold))
    return out


def score_winogrande(model: ScorableModel, device: str, limit: int | None = None) -> BenchmarkResult:
    correct = 0
    total = 0
    for contexts, (suffix,), gold in load_winogrande():
        if limit and total >= limit:
            break
        scores = [continuation_logprob(model, ctx, suffix, device)[0] for ctx in contexts]
        if max(range(len(scores)), key=lambda i: scores[i]) == gold:
            correct += 1
        total += 1
    return BenchmarkResult("winogrande", total, correct / total if total else 0.0)


MMLU_LETTERS = ["A", "B", "C", "D"]


def load_mmlu() -> list[tuple[str, list[str], int]]:
    out = []
    for row in _parquet_rows("cais__mmlu/all/test-*.parquet"):
        choices = list(row["choices"])
        if len(choices) != 4:
            continue
        body = "\n".join(f"{MMLU_LETTERS[i]}. {c}" for i, c in enumerate(choices))
        subject = str(row.get("subject", "")).replace("_", " ")
        ctx = (f"The following is a multiple choice question about {subject}.\n\n"
               f"{row['question']}\n{body}\nAnswer:")
        out.append((ctx, [f" {letter}" for letter in MMLU_LETTERS], int(row["answer"])))
    return out


def load_lambada() -> list[tuple[str, str]]:
    # ``lambada_openai`` ships default/en plus four translated configurations.
    # The task named LAMBADA in this suite is the canonical English OpenAI set,
    # not a silent multilingual aggregate. ``default`` and ``en`` are byte-
    # identical in the pinned artifact; use the default config exactly once.
    rows = _parquet_rows("EleutherAI__lambada_openai/default/test/*.parquet")
    out = []
    for row in rows:
        text = row["text"].strip()
        context, _, last = text.rpartition(" ")
        if context and last:
            out.append((context, " " + last))
    return out


def score_lambada(model: ScorableModel, device: str, limit: int | None = None) -> BenchmarkResult:
    """Exact match on the final word, plus its mean log-probability.

    conversation.md asks for "ดู trend" rather than a threshold here, so the
    log-probability is reported alongside accuracy: at 40M the accuracy can sit
    at zero while the log-probability is still improving run over run, and the
    trend is the part that says whether training is working.
    """
    hits = 0
    total = 0
    lp_sum = 0.0
    for context, target in load_lambada():
        if limit and total >= limit:
            break
        prefix_ids, target_ids = _encode_pair(model, context, target)
        if not target_ids:
            continue
        prefix_ids = prefix_ids[-(model.max_context - len(target_ids)):]
        tensor = torch.tensor(
            [prefix_ids + target_ids], dtype=torch.long, device=device
        )
        logits = model.logits(tensor)[0]
        start = len(prefix_ids) - 1
        predicted = logits[start:start + len(target_ids)].argmax(-1).tolist()
        log_probs = F.log_softmax(logits[start:start + len(target_ids)], dim=-1)
        gold = torch.tensor(target_ids, dtype=torch.long, device=device)
        lp_sum += float(log_probs.gather(-1, gold.unsqueeze(-1)).sum().item())
        if predicted == target_ids:
            hits += 1
        total += 1
    return BenchmarkResult(
        "lambada", total, hits / total if total else 0.0,
        extra={"mean_target_logprob": lp_sum / total if total else 0.0},
    )


_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def score_gsm8k(model: ScorableModel, device: str, limit: int = 200,
                max_new_tokens: int = 96) -> BenchmarkResult:
    """Greedy generation, then the last number in the output.

    Expected to be ~0 at 40M. It is in the suite so that a zero can be shown to
    come from "the model cannot do arithmetic yet" rather than from a broken
    generation path -- the mean generated length is reported for that reason.
    """
    rows = _parquet_rows("openai__gsm8k/main/test-*.parquet")[:limit]
    correct = 0
    lengths = []
    for row in rows:
        prompt = f"Question: {row['question']}\nAnswer:"
        ids = model.encode(prompt)[-(model.max_context - max_new_tokens):]
        tensor = torch.tensor([ids], dtype=torch.long, device=device)
        cache = model.new_kv_cache() if hasattr(model, "new_kv_cache") else None
        next_logits = (
            model.cached_logits(tensor, cache)[0, -1]
            if cache is not None else model.logits(tensor)[0, -1]
        )
        generated: list[int] = []
        for _ in range(max_new_tokens):
            nxt = int(next_logits.argmax().item())
            generated.append(nxt)
            token = torch.tensor([[nxt]], dtype=torch.long, device=device)
            if cache is not None:
                next_logits = model.cached_logits(token, cache)[0, -1]
            else:
                tensor = torch.cat([tensor, token], dim=1)
                next_logits = model.logits(tensor)[0, -1]
        lengths.append(len(generated))
        try:
            text = model.tokenizer.decode(generated)
        except Exception:  # noqa: BLE001
            text = ""
        gold = _NUMBER.findall(str(row["answer"]).split("####")[-1])
        got = _NUMBER.findall(text)
        if gold and got and got[-1].replace(",", "") == gold[-1].replace(",", ""):
            correct += 1
    return BenchmarkResult(
        "gsm8k", len(rows), correct / len(rows) if rows else 0.0,
        extra={"mean_generated_tokens": sum(lengths) / len(lengths) if lengths else 0},
    )


SUITE: dict[str, Callable[..., BenchmarkResult]] = {
    "hellaswag": lambda m, d, limit=None: score_multiple_choice(m, load_hellaswag(), d, "hellaswag", limit),
    "arc_challenge": lambda m, d, limit=None: score_multiple_choice(m, load_arc_challenge(), d, "arc_challenge", limit),
    "piqa": lambda m, d, limit=None: score_multiple_choice(m, load_piqa(), d, "piqa", limit),
    "winogrande": lambda m, d, limit=None: score_winogrande(m, d, limit),
    "mmlu": lambda m, d, limit=None: score_multiple_choice(m, load_mmlu(), d, "mmlu", limit),
    "lambada": lambda m, d, limit=None: score_lambada(m, d, limit),
    "gsm8k": lambda m, d, limit=None: score_gsm8k(m, d, limit or 200),
}

#: conversation.md's bands, carried next to the code that produces the numbers
#: so a report cannot quote a target the source never stated.
TARGETS_40M = {
    "hellaswag":     {"healthy": 25.0, "good": 28.0, "hard": 32.0, "chance": 25.0},
    "arc_challenge": {"healthy": 20.0, "good": 24.0, "hard": 27.0, "chance": 25.0},
    "piqa":          {"healthy": 55.0, "good": 58.0, "hard": 62.0, "chance": 50.0},
    "winogrande":    {"healthy": 50.0, "good": 51.0, "hard": 53.0, "chance": 50.0},
    "mmlu":          {"healthy": 24.0, "good": 26.0, "hard": 27.0, "chance": 25.0},
    "gsm8k":         {"healthy": 0.0,  "good": 0.5,  "hard": 1.0,  "chance": 0.0},
    "lambada":       {"healthy": 0.0,  "good": 0.0,  "hard": 0.0,  "chance": 0.0},
}
