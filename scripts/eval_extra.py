#!/usr/bin/env python3
r"""Extra benchmarks beyond the progress suite: ThaiExam, WinoGrande, LAMBADA, CRUXEval-O, MultiPL-E.

    python scripts/eval_extra.py <checkpoint> <label> <out dir>
    python scripts/eval_extra.py --hf <Hugging Face model dir> <label> <out dir>   # baseline models, e.g. Qwen3-0.6B-Base

Nothing generated is executed here. CRUXEval-O is scored by ast.literal_eval of
the predicted value (no code runs); MultiPL-E programs are only written to
<out dir>/multipl_e/<lang>/ for the Docker sandbox to run.
Scores are appended to results/progress/extra.jsonl.
"""

from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from eval.benchmarks import EVAL_ROOT, score_lambada, score_multiple_choice, score_winogrande  # noqa: E402
from eval.progress_suite import fixed_subset, greedy_complete  # noqa: E402
from run_benchmarks import load_hf, load_pqode, resolve_checkpoint  # noqa: E402

DEV = "cuda"
LANGS = {"js": "js", "cpp": "cpp", "java": "java", "rs": "rs", "cs": "cs"}
N_CRUX, N_MULTIPL, N_LAMBADA = 200, 40, 1000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_thai_exam() -> list[tuple[str, list[str], int]]:
    items = []
    for f in sorted((EVAL_ROOT / "thai_exam" / "data").glob("*/*_test.jsonl")):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            keys = [k for k in "abcde" if r.get(k) not in (None, "")]
            if r.get("answer") not in keys:
                continue
            items.append((f"{r['question'].strip()}\nคำตอบ:", [" " + str(r[k]).strip() for k in keys],
                          keys.index(r["answer"])))
    return items


def cruxeval(model) -> float:
    rows = [json.loads(l) for l in (EVAL_ROOT / "code_benchmarks/cruxeval/test.jsonl").open(encoding="utf-8")]
    hit = 0
    for i, r in enumerate(fixed_subset(rows, N_CRUX)):
        pred = greedy_complete(model, f"{r['code']}\n\nassert f({r['input']}) == ", DEV, 64, ["\n"]).strip()
        try:
            hit += ast.literal_eval(pred) == ast.literal_eval(r["output"])
        except Exception:
            pass
        if i % 50 == 49:
            log(f"  cruxeval {i + 1}/{N_CRUX} hit {hit}")
    return 100 * hit / N_CRUX


def multipl_e(model, out: Path) -> None:
    for lang, ext in LANGS.items():
        rows = pq.read_table(EVAL_ROOT / f"code_benchmarks/multipl_e/humaneval-{lang}").to_pylist()
        d = out / "multipl_e" / lang
        d.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(fixed_subset(rows, N_MULTIPL)):
            completion = greedy_complete(model, r["prompt"], DEV, 384, r["stop_tokens"])
            (d / f"t{i:02d}.{ext}").write_text(f"{r['prompt']}{completion}\n{r['tests']}\n", encoding="utf-8")
        log(f"  multipl_e {lang} {N_MULTIPL} written")


def main() -> int:
    args = sys.argv[1:]
    use_hf = bool(args) and args[0] == "--hf"
    if use_hf:
        args = args[1:]
    ck, label, out = Path(args[0]), args[1], Path(args[2])
    model = load_hf(ck, DEV) if use_hf else load_pqode(resolve_checkpoint(ck), DEV)
    m: dict[str, float] = {}
    log(f"== {label}")
    r = score_multiple_choice(model, load_thai_exam(), DEV, "thai_exam")
    m["thai_exam"], m["thai_exam_norm"] = 100 * r.acc, 100 * r.acc_norm
    log(f"  thai_exam acc {m['thai_exam']:.1f} norm {m['thai_exam_norm']:.1f} (n={r.n})")
    m["winogrande"] = 100 * score_winogrande(model, DEV).acc
    log(f"  winogrande {m['winogrande']:.1f}")
    m["lambada"] = 100 * score_lambada(model, DEV, N_LAMBADA).acc
    log(f"  lambada {m['lambada']:.1f}")
    m["cruxeval_o"] = cruxeval(model)
    log(f"  cruxeval_o {m['cruxeval_o']:.1f}")
    multipl_e(model, out)
    with (REPO / "results/progress/extra.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"label": label, "source": str(ck), "metrics": m}) + "\n")
    log("EXTRA_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
