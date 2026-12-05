r"""Score pretraining checkpoints with the fixed-subset progress suite.

Meant to run on the 4070 after each ~10% checkpoint is copied down from Drive,
so it costs no Colab CU. Results append to one JSONL file, and the printed
table shows each checkpoint against the previous one from the same run and
against any baselines scored with the same suite.

    # every checkpoint in a run directory that is not scored yet
    python scripts/eval_progress.py --run D:/PQode/runs/p676m_main

    # one checkpoint, or a quick smoke pass (subsets / 5)
    python scripts/eval_progress.py --checkpoint D:/.../step_0014000 --quick

    # a Hugging Face baseline through the same suite (once; it is cached in the JSONL)
    python scripts/eval_progress.py --hf D:/PQode/M2Data/baseline_models/SmolLM2-360M

See eval/progress_suite.py for the tasks and their caveats.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from eval.progress_suite import SIZES, TASKS, run_progress_suite  # noqa: E402
from run_benchmarks import load_hf, load_pqode, resolve_checkpoint, sha256_file  # noqa: E402

DEFAULT_OUT = REPO / "results" / "progress" / "progress.jsonl"
STEP_RE = re.compile(r"step_?(\d+)")


def read_results(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_result(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def step_of(checkpoint: Path) -> int | None:
    match = STEP_RE.search(checkpoint.name)
    return int(match.group(1)) if match else None


def run_checkpoints(run_dir: Path) -> list[Path]:
    root = run_dir / "checkpoints" if (run_dir / "checkpoints").is_dir() else run_dir
    return sorted(p for p in root.glob("step_*") if (p / "model.pt").is_file())


#: --code-full: every HumanEval+/MBPP+ problem and every easy LiveCodeBench problem (loaders slice [:n])
CODE_FULL = {"humaneval_plus": 10_000, "mbpp_plus": 10_000, "livecodebench": 10_000}


def suite_sizes(quick: bool, code_full: bool = False) -> dict[str, int]:
    if code_full:
        return dict(SIZES) | CODE_FULL
    if not quick:
        return dict(SIZES)
    return {k: max(1, v // 5) if k != "bpb_chars" else v for k, v in SIZES.items()}


def score(label: str, kind: str, source: Path, adapter: Any, args: argparse.Namespace,
          sizes: dict[str, int]) -> dict[str, Any]:
    print(f"\n== {label}", flush=True)
    started = time.time()
    metrics = run_progress_suite(adapter, args.device, sizes, args.only)
    record = {
        "schema": "PQodeProgressEvalV1",
        "label": label,
        "kind": kind,
        "source": str(source),
        "step": step_of(source) if kind == "pqode" else None,
        "run": source.parent.parent.name if kind == "pqode" else None,
        "metrics": metrics,
        "sizes": sizes,
        "quick": args.quick,
        "seconds": round(time.time() - started, 1),
        "suite_sha256": sha256_file(REPO / "eval" / "progress_suite.py"),
        "scored_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    if kind == "pqode" and (source / "model.pt").is_file():
        record["model_sha256"] = sha256_file(source / "model.pt")
    return record


def print_table(records: list[dict[str, Any]]) -> None:
    """Latest record per label; for checkpoints, the change from the previous step."""
    if not records:
        return
    names = sorted({k for r in records for k in r["metrics"]})
    latest: dict[str, dict[str, Any]] = {}
    for r in records:
        latest[r["label"]] = r
    rows = sorted(latest.values(), key=lambda r: (r["kind"] != "hf", r.get("run") or "", r.get("step") or 0))

    print("\n" + "label".ljust(34) + "".join(n[:12].rjust(13) for n in names))
    previous: dict[str, dict[str, float]] = {}
    for r in rows:
        cells = []
        prev = previous.get(r.get("run") or "") if r["kind"] == "pqode" else None
        for n in names:
            value = r["metrics"].get(n)
            if value is None:
                cells.append("-".rjust(13))
                continue
            text = f"{value:.4f}" if n.startswith("bpb_") else f"{value:.2f}"
            if prev and n in prev:
                text += f"({value - prev[n]:+.2f})" if not n.startswith("bpb_") else ""
            cells.append(text.rjust(13))
        print(r["label"][:33].ljust(34) + "".join(cells))
        if r["kind"] == "pqode":
            previous[r.get("run") or ""] = r["metrics"]
    print("(bpb: lower is better; others: accuracy %, higher is better; quick runs are not comparable to full runs)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, action="append", default=[])
    ap.add_argument("--run", type=Path, action="append", default=[], help="score every unscored step_* in it")
    ap.add_argument("--hf", type=Path, action="append", default=[], help="Hugging Face baseline directory")
    ap.add_argument("--only", nargs="*", default=None, choices=list(TASKS))
    ap.add_argument("--quick", action="store_true", help="subsets / 5, for a smoke pass")
    ap.add_argument("--code-full", action="store_true",
                    help="every HumanEval+/MBPP+/easy-LCB problem (use with --only for a code-only run)")
    ap.add_argument("--rescore", action="store_true", help="score even if already in the results file")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    sizes = suite_sizes(args.quick, args.code_full)
    done = {(r["source"], r["quick"]) for r in read_results(args.out)}

    jobs: list[tuple[str, Path]] = [("pqode", resolve_checkpoint(c)) for c in args.checkpoint]
    for run_dir in args.run:
        jobs += [("pqode", c.resolve()) for c in run_checkpoints(run_dir)]
    jobs += [("hf", h.resolve()) for h in args.hf]
    if not jobs:
        print_table(read_results(args.out))
        return 0

    for kind, source in jobs:
        if not args.rescore and (str(source), args.quick) in done:
            print(f"skip (already scored): {source}")
            continue
        adapter = load_pqode(source, args.device) if kind == "pqode" else load_hf(source, args.device)
        label = f"{source.parent.parent.name}/{source.name}" if kind == "pqode" else source.name
        append_result(args.out, score(label, kind, source, adapter, args, sizes))
        del adapter
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    print_table(read_results(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
