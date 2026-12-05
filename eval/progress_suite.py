r"""Fixed-subset progress suite: score a checkpoint every ~10% of pretraining.

``eval/benchmarks.py`` is the full 40M gate suite. This one is the cheap,
repeatable check the p676m plan asks for during pretraining (P676M_PLAN /
benchmark plan, "during pretrain, every ~10%"): it has to catch breakage and
show the trend in well under an hour on the 4070, so every task uses a fixed
subset. The same items are drawn every time, so successive checkpoints and the
Hugging Face baselines can be compared directly.

Tasks:

* ``bpb_<domain>`` -- bits per UTF-8 byte on the Gate-D ``lm_held`` pack
  (thai / english / code). Bytes, not tokens, so QTok and a baseline's
  tokenizer are comparable. Caveat: lm_held is held out from Gate-D lm_train;
  the p676m mix adds other sources, so treat it as a trend line, not a proof of
  zero overlap.
* ``hellaswag``, ``arc_easy``, ``piqa`` -- English multiple choice, scored
  exactly like ``eval/benchmarks.py`` (summed log-prob, char-normalized).
* ``belebele_th``, ``xnli_th``, ``xcopa_th`` -- Thai, using the
  lm-evaluation-harness prompt formats.
* ``humaneval_plus`` -- a few greedy completions run against the base tests.
  The generated code runs in a subprocess with a timeout; it is model output,
  so run this only on a machine where that is acceptable.
* ``mbpp_plus`` -- the same, on MBPP+ (docstring task, base asserts).
* ``livecodebench`` -- 20 of the 43 easy LiveCodeBench v6 problems (AtCoder stdin
  and LeetCode method), public tests only, so it is more lenient than the
  official score.
* ``code_bugspot`` -- HumanEval+/MBPP+ reference solution vs three single-edit
  mutants (``<``/``<=``, ``+``/``-``, ``True``/``False``, ...), picked by summed
  log-prob. Chance 25%. Our own task, not a published benchmark: a mutant can
  occasionally be equivalent, so it is a trend line for early checkpoints.
"""

from __future__ import annotations

import gzip
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from eval.benchmarks import (
    EVAL_ROOT,
    BenchmarkResult,
    _parquet_rows,
    load_hellaswag,
    load_piqa,
    score_multiple_choice,
)

HELD_PACK = Path(r"D:\PQode\M2Data\work\GATE_D_PACK")
SEED = 20261002

#: default subset sizes; ``--quick`` divides them by 5
SIZES = {
    "bpb_docs": 64,
    "bpb_chars": 4000,
    "hellaswag": 500,
    "arc_easy": 500,
    "piqa": 500,
    "belebele_th": 400,
    "xnli_th": 600,
    "xcopa_th": 500,
    "humaneval_plus": 20,
    "mbpp_plus": 20,
    "livecodebench": 20,
    "code_bugspot": 200,
}

CHANCE = {
    "hellaswag": 25.0, "arc_easy": 25.0, "piqa": 50.0,
    "belebele_th": 25.0, "xnli_th": 33.3, "xcopa_th": 50.0, "humaneval_plus": 0.0,
    "mbpp_plus": 0.0, "code_bugspot": 25.0, "livecodebench": 0.0,
}


def fixed_subset(items: Sequence[Any], n: int | None, seed: int = SEED) -> list[Any]:
    """The same n items every run, in their original order."""
    if n is None or n >= len(items):
        return list(items)
    picked = sorted(random.Random(seed).sample(range(len(items)), n))
    return [items[i] for i in picked]


# ---------------------------------------------------------------------------
# Held-out bits per byte
# ---------------------------------------------------------------------------


def load_held_docs(per_domain: int, max_chars: int) -> dict[str, list[str]]:
    index = json.loads((HELD_PACK / "lm_held.idx.json").read_text(encoding="utf-8"))["index"]
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for entry in index:
        by_domain.setdefault(entry["domain"], []).append(entry)

    docs: dict[str, list[str]] = {}
    with (HELD_PACK / "lm_held.bin").open("rb") as blob:
        for domain, entries in sorted(by_domain.items()):
            texts = []
            for entry in fixed_subset(entries, per_domain):
                blob.seek(entry["offset"])
                # 4 bytes per char is the UTF-8 worst case; a cut multibyte
                # character at the end is simply dropped.
                raw = blob.read(min(entry["length"], max_chars * 4))
                texts.append(raw.decode("utf-8", errors="ignore")[:max_chars])
            docs[domain] = texts
    return docs


@torch.no_grad()
def bits_per_byte(model: Any, docs: Sequence[str], device: str) -> float:
    nats = 0.0
    n_bytes = 0
    for text in docs:
        ids = model.encode(text)[: model.max_context]
        if len(ids) < 2:
            continue
        x = torch.tensor([ids], dtype=torch.long, device=device)
        log_probs = F.log_softmax(model.logits(x)[0, :-1], dim=-1)
        targets = torch.tensor(ids[1:], dtype=torch.long, device=device)
        nats -= float(log_probs.gather(-1, targets.unsqueeze(-1)).sum().item())
        # The first token is context only; count the bytes of what was scored.
        n_bytes += len(model.tokenizer.decode(ids[1:]).encode("utf-8"))
    return nats / math.log(2) / max(n_bytes, 1)


# ---------------------------------------------------------------------------
# Loaders -- each yields (context, choices, gold)
# ---------------------------------------------------------------------------


def load_arc_easy() -> list[tuple[str, list[str], int]]:
    out = []
    for row in _parquet_rows("allenai__ai2_arc/ARC-Easy/test-*.parquet"):
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        if row["answerKey"] not in labels:
            continue
        out.append((f"Question: {row['question']}\nAnswer:",
                    [" " + t for t in texts], labels.index(row["answerKey"])))
    return out


def load_belebele_th() -> list[tuple[str, list[str], int]]:
    path = EVAL_ROOT / "belebele_th" / "data" / "tha_Thai.jsonl"
    out = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            ctx = (f"P: {row['flores_passage']}\nQ: {row['question']}\n"
                   f"A: {row['mc_answer1']}\nB: {row['mc_answer2']}\n"
                   f"C: {row['mc_answer3']}\nD: {row['mc_answer4']}\nAnswer:")
            out.append((ctx, [" A", " B", " C", " D"], int(row["correct_answer_num"]) - 1))
    return out


# lm-evaluation-harness xnli_th wording; label 0/1/2 = entailment/neutral/contradiction
XNLI_TH_WORDS = ("ใช่", "ดังนั้น", "ไม่")


def load_xnli_th() -> list[tuple[str, list[str], int]]:
    out = []
    for row in _parquet_rows("xnli_th/th/test-*.parquet"):
        premise = row["premise"].strip()
        hypothesis = row["hypothesis"].strip()
        # Whole-sentence scoring with an empty context, as the harness does;
        # the three options share premise and hypothesis, so sums compare.
        choices = [f"{premise}, ใช่ไหม? {word}, {hypothesis}" for word in XNLI_TH_WORDS]
        out.append(("", choices, int(row["label"])))
    return out


XCOPA_TH_CONNECTORS = {"cause": "เพราะ", "effect": "ดังนั้น"}


def load_xcopa_th() -> list[tuple[str, list[str], int]]:
    out = []
    for row in _parquet_rows("xcopa_th/th/test-*.parquet"):
        premise = row["premise"].strip()
        # The harness drops the final character, assuming a period. Thai
        # premises often have none, so only a real period is removed here.
        if premise.endswith("."):
            premise = premise[:-1]
        ctx = f"{premise} {XCOPA_TH_CONNECTORS[row['question']]}"
        out.append((ctx, [" " + row["choice1"], " " + row["choice2"]], int(row["label"])))
    return out


# ---------------------------------------------------------------------------
# HumanEval+ greedy completions
# ---------------------------------------------------------------------------

HUMANEVAL_STOPS = ("\nclass", "\ndef", "\n#", "\nif", "\nprint")


def load_humaneval_plus() -> list[dict[str, Any]]:
    path = EVAL_ROOT / "code_benchmarks" / "evalplus" / "HumanEvalPlus-v0.1.10.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def truncate_at_stop(text: str, stops: Sequence[str]) -> str:
    cut = len(text)
    for stop in stops:
        pos = text.find(stop)
        if pos != -1:
            cut = min(cut, pos)
    return text[:cut]


@torch.no_grad()
def greedy_complete(model: Any, prompt: str, device: str, max_new_tokens: int,
                    stops: Sequence[str]) -> str:
    ids = model.encode(prompt)[-(model.max_context - max_new_tokens):]
    tensor = torch.tensor([ids], dtype=torch.long, device=device)
    cache = model.new_kv_cache() if hasattr(model, "new_kv_cache") else None
    logits = model.cached_logits(tensor, cache)[0, -1] if cache is not None else model.logits(tensor)[0, -1]
    generated: list[int] = []
    # Stop at the model's EOS (2026-10-03 fix): before, generation ran past it, the text
    # "<|eos|><|bos|>def ..." matched no stop string, and a model that had learned to stop
    # got a SyntaxError. PQode tokenizers expose eos_id, HF ones eos_token_id.
    eos = getattr(model.tokenizer, "eos_id", None)
    if eos is None:
        eos = getattr(model.tokenizer, "eos_token_id", None)
    for step in range(max_new_tokens):
        nxt = int(logits.argmax().item())
        if nxt == eos:
            break
        generated.append(nxt)
        # Decoding every 16 tokens keeps the stop check cheap.
        if step % 16 == 15 and any(s in model.tokenizer.decode(generated) for s in stops):
            break
        token = torch.tensor([[nxt]], dtype=torch.long, device=device)
        if cache is not None:
            logits = model.cached_logits(token, cache)[0, -1]
        else:
            tensor = torch.cat([tensor, token], dim=1)
            logits = model.logits(tensor)[0, -1]
    return truncate_at_stop(model.tokenizer.decode(generated), stops)


def run_program(source: str, timeout: float = 10.0) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(source, encoding="utf-8")
        try:
            done = subprocess.run([sys.executable, str(path)], cwd=tmp, capture_output=True,
                                  timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False
    return done.returncode == 0


PROGRESS_EVERY = 25


def progress(name: str, i: int, total: int, passed: int, start: float) -> None:
    """One flushed i/N line every PROGRESS_EVERY items, so a redirected log shows where the run is."""
    if i % PROGRESS_EVERY == 0 and i < total:
        print(f"    [{time.strftime('%H:%M:%S')}] {name} {i}/{total} passed {passed}  "
              f"({time.time() - start:.0f}s)", flush=True)


def score_humaneval_plus(model: Any, device: str, n: int, max_new_tokens: int = 256) -> BenchmarkResult:
    rows = fixed_subset(load_humaneval_plus(), n)
    passed = 0
    lengths = []
    start = time.time()
    for i, row in enumerate(rows, 1):
        progress("humaneval_plus", i - 1, len(rows), passed, start)
        completion = greedy_complete(model, row["prompt"], device, max_new_tokens, HUMANEVAL_STOPS)
        lengths.append(len(completion))
        program = f"{row['prompt']}{completion}\n\n{row['test']}\n\ncheck({row['entry_point']})\n"
        passed += run_program(program)
    return BenchmarkResult("humaneval_plus", len(rows), passed / len(rows) if rows else 0.0,
                           extra={"mean_completion_chars": sum(lengths) / max(len(lengths), 1)})


# ---------------------------------------------------------------------------
# MBPP+ greedy completions (the prompt is a docstring task + one example assert)
# ---------------------------------------------------------------------------

MBPP_STOPS = ("\nassert", "\nprint", "\nif __name__", '\n"""', "\n# ", "\n\n\n")


def load_mbpp_plus() -> list[dict[str, Any]]:
    path = EVAL_ROOT / "code_benchmarks" / "evalplus" / "MbppPlus-v0.2.0.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def score_mbpp_plus(model: Any, device: str, n: int, max_new_tokens: int = 256) -> BenchmarkResult:
    rows = fixed_subset(load_mbpp_plus(), n)
    passed = 0
    start = time.time()
    for i, row in enumerate(rows, 1):
        progress("mbpp_plus", i - 1, len(rows), passed, start)
        prompt = row["prompt"].rstrip() + "\n"
        completion = greedy_complete(model, prompt, device, max_new_tokens, MBPP_STOPS)
        # ``assertion`` is evalplus' base-test block for the reference solution.
        passed += run_program(f"{prompt}{completion}\n\n{row['assertion']}\n")
    return BenchmarkResult("mbpp_plus", len(rows), passed / len(rows) if rows else 0.0)


# ---------------------------------------------------------------------------
# LiveCodeBench v6, easy problems only, public tests only. The private tests are
# zlib+pickle blobs; unpickling dataset files runs arbitrary code, so they are
# not read. A base model gets the problem as a comment block and a code fence.
# ---------------------------------------------------------------------------

LCB_STOPS = ("\n```",)


def load_livecodebench_easy() -> list[dict[str, Any]]:
    path = EVAL_ROOT / "code_benchmarks" / "livecodebench_v6" / "test6.jsonl"
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return [r for r in rows if r["difficulty"] == "easy"]


def lcb_prompt(row: dict[str, Any]) -> str:
    head = f"### Problem\n{row['question_content'].strip()}\n\n"
    if row["starter_code"].strip():
        return head + "### Solution (Python 3, complete the method)\n```python\n" + row["starter_code"]
    return head + "### Solution (Python 3, reads standard input, prints the answer)\n```python\n"


def lcb_program(row: dict[str, Any], code: str) -> list[tuple[str, str | None]]:
    """(program, stdin) per public test; functional tests call Solution().<method>."""
    tests = json.loads(row["public_test_cases"])
    if not row["starter_code"].strip():
        return [(code, t["input"]) for t in tests]
    method = re.search(r"def (\w+)\(self", row["starter_code"]).group(1)
    out = []
    for t in tests:
        args = ", ".join(line for line in t["input"].split("\n") if line.strip())
        driver = (f"\n\nimport json\n_got = Solution().{method}({args})\n"
                  f"assert json.loads(json.dumps(_got)) == json.loads({t['output']!r}), _got\n")
        out.append(("from typing import *\nimport math, collections, itertools, heapq, bisect\n" + code + driver, None))
    return out


def run_stdin_program(source: str, stdin: str | None, expected: str | None, timeout: float = 10.0) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(source, encoding="utf-8")
        try:
            done = subprocess.run([sys.executable, str(path)], cwd=tmp, capture_output=True, text=True,
                                  timeout=timeout, input=stdin if stdin is not None else "")
        except subprocess.TimeoutExpired:
            return False
    if done.returncode != 0:
        return False
    return expected is None or done.stdout.split() == expected.split()


def score_livecodebench(model: Any, device: str, n: int, max_new_tokens: int = 512) -> BenchmarkResult:
    rows = fixed_subset(load_livecodebench_easy(), n)
    passed = 0
    start = time.time()
    for i, row in enumerate(rows, 1):
        progress("livecodebench", i - 1, len(rows), passed, start)
        prompt = lcb_prompt(row)
        completion = greedy_complete(model, prompt, device, max_new_tokens, LCB_STOPS)
        code = (row["starter_code"] + completion) if row["starter_code"].strip() else completion
        tests = json.loads(row["public_test_cases"])
        programs = lcb_program(row, code)
        passed += all(run_stdin_program(src, stdin, t["output"] if stdin is not None else None)
                      for (src, stdin), t in zip(programs, tests))
    return BenchmarkResult("livecodebench", len(rows), passed / len(rows) if rows else 0.0)


# ---------------------------------------------------------------------------
# Bug spotting: the reference solution vs three one-edit mutants, by log-prob.
# Gives a code signal long before greedy completions start to pass.
# ---------------------------------------------------------------------------

MUTATIONS = (
    (" <= ", " < "), (" < ", " <= "), (" >= ", " > "), (" > ", " >= "),
    (" == ", " != "), (" != ", " == "), (" + ", " - "), (" - ", " + "),
    (" * ", " + "), (" and ", " or "), (" or ", " and "), ("True", "False"),
    ("False", "True"), ("+ 1", "+ 2"), ("- 1", "- 2"), ("[1:]", "[2:]"),
    ("[::-1]", "[::1]"), ("range(1, ", "range(0, "), ("range(0, ", "range(1, "),
    (" not ", " "), ("max(", "min("), ("min(", "max("), ("append(", "insert(0, "),
)


def mutants(code: str) -> list[str]:
    """Every single-site edit from MUTATIONS, at the first occurrence of each pattern."""
    out = []
    for old, new in MUTATIONS:
        pos = code.find(old)
        if pos != -1:
            variant = code[:pos] + new + code[pos + len(old):]
            if variant != code and variant not in out:
                out.append(variant)
    return out


def load_code_bugspot() -> list[tuple[str, list[str], int]]:
    out = []
    for i, row in enumerate(load_humaneval_plus() + load_mbpp_plus()):
        code = row["canonical_solution"]
        bad = mutants(code)
        if len(bad) < 3:
            continue
        rng = random.Random(SEED + i)
        choices = rng.sample(bad, 3)
        gold = rng.randrange(4)
        choices.insert(gold, code)
        prompt = row["prompt"] if row["task_id"].startswith("HumanEval") else row["prompt"].rstrip() + "\n"
        out.append((prompt, choices, gold))
    return out


# ---------------------------------------------------------------------------
# Suite
# ---------------------------------------------------------------------------

MC_LOADERS: dict[str, Callable[[], list[tuple[str, list[str], int]]]] = {
    "hellaswag": load_hellaswag,
    "arc_easy": load_arc_easy,
    "piqa": load_piqa,
    "belebele_th": load_belebele_th,
    "xnli_th": load_xnli_th,
    "xcopa_th": load_xcopa_th,
    "code_bugspot": load_code_bugspot,
}

#: which number goes in the table for each task
HEADLINE = {
    "hellaswag": "acc_norm", "arc_easy": "acc_norm", "piqa": "acc_norm",
    "belebele_th": "acc", "xnli_th": "acc", "xcopa_th": "acc", "humaneval_plus": "acc",
    "code_bugspot": "acc", "mbpp_plus": "acc", "livecodebench": "acc",
}

TASKS = ("bpb", *MC_LOADERS, "humaneval_plus", "mbpp_plus", "livecodebench")


def run_progress_suite(model: Any, device: str, sizes: dict[str, int],
                       only: Sequence[str] | None = None,
                       log: Callable[[str], None] = print) -> dict[str, float]:
    """Returns a flat {metric: value}; accuracies in percent, bpb as is."""
    wanted = set(only or TASKS)
    metrics: dict[str, float] = {}
    inner_log, section_start = log, [time.time()]

    def log(line: str) -> None:
        # timestamp + seconds since the previous section line; flushed so redirected logs stay live
        now = time.time()
        inner_log(f"[{time.strftime('%H:%M:%S')} +{now - section_start[0]:.0f}s]{line}")
        section_start[0] = now
        sys.stdout.flush()

    log(f"  start: {', '.join(t for t in TASKS if t in wanted)}")

    if "bpb" in wanted:
        for domain, docs in load_held_docs(sizes["bpb_docs"], sizes["bpb_chars"]).items():
            metrics[f"bpb_{domain}"] = bits_per_byte(model, docs, device)
            log(f"  bpb_{domain:10} {metrics[f'bpb_{domain}']:.4f}  ({len(docs)} docs)")

    for name, loader in MC_LOADERS.items():
        if name not in wanted:
            continue
        items = fixed_subset(loader(), sizes[name])
        result = score_multiple_choice(model, items, device, name)
        value = result.acc_norm if HEADLINE[name] == "acc_norm" else result.acc
        metrics[name] = 100.0 * (value or 0.0)
        log(f"  {name:14} {metrics[name]:6.2f}  (n={result.n}, chance {CHANCE[name]})")

    if "humaneval_plus" in wanted:
        result = score_humaneval_plus(model, device, sizes["humaneval_plus"])
        metrics["humaneval_plus"] = 100.0 * result.acc
        log(f"  humaneval_plus {metrics['humaneval_plus']:6.2f}  (n={result.n})")

    if "mbpp_plus" in wanted:
        result = score_mbpp_plus(model, device, sizes["mbpp_plus"])
        metrics["mbpp_plus"] = 100.0 * result.acc
        log(f"  mbpp_plus      {metrics['mbpp_plus']:6.2f}  (n={result.n})")

    if "livecodebench" in wanted:
        result = score_livecodebench(model, device, sizes["livecodebench"])
        metrics["livecodebench"] = 100.0 * result.acc
        log(f"  livecodebench  {metrics['livecodebench']:6.2f}  (n={result.n}, easy, public tests)")

    return metrics
