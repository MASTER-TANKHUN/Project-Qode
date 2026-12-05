#!/usr/bin/env python3
"""Prepare and (inside a sandbox) score unified code-benchmark generations.

Preparation is safe on the host.  ``--evaluate`` executes generated programs
for EvalPlus/LiveCodeBench and therefore deliberately requires the explicit
``PQODE_CODEBENCH_SANDBOX=1`` marker set by the Docker launcher.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_RESULTS = Path(r"D:\PQode\M2Data\code_benchmark_results")
DEFAULT_DATA = Path(r"D:\PQode\M2Data\eval_reserve\code_benchmarks")
DEFAULT_TOOLS = Path(r"D:\PQode\M2Data\code_benchmarks")


def rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, payload: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in payload:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def sanitize_evalplus_solution(item: dict[str, Any]) -> str:
    """Preserve the benchmark's direct-completion candidate verbatim.

    Post-hoc code extraction can change a model answer and tree-sitter parsing
    is pathological on repetitive failed generations.  The unified protocol
    is direct completion, so the official evaluator should receive exactly the
    solution recorded during generation.
    """
    return item["solution"]


def prepare_model(model_dir: Path) -> dict[str, str]:
    prepared = model_dir / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    for benchmark in ("humaneval_plus", "mbpp_plus"):
        source = model_dir / f"{benchmark}.jsonl"
        if source.is_file():
            target = prepared / f"{benchmark}_evalplus.jsonl"
            write_jsonl(
                target,
                [
                    {
                        "task_id": x["task_id"],
                        "solution": sanitize_evalplus_solution(x),
                    }
                    for x in rows(source)
                ],
            )
            outputs[benchmark] = str(target)
    source = model_dir / "swebench_verified.jsonl"
    if source.is_file():
        target = prepared / "swebench_verified_predictions.jsonl"
        write_jsonl(
            target,
            [
                {
                    "instance_id": x["task_id"],
                    "model_patch": x["solution"],
                    "model_name_or_path": x["model"],
                }
                for x in rows(source)
            ],
        )
        outputs["swebench_verified"] = str(target)
    return outputs


def eval_evalplus(model_dir: Path, benchmark: str, data_root: Path) -> None:
    dataset = "humaneval" if benchmark == "humaneval_plus" else "mbpp"
    override = (
        data_root / "evalplus" /
        ("HumanEvalPlus-v0.1.10.jsonl.gz" if dataset == "humaneval" else "MbppPlus-v0.2.0.jsonl.gz")
    )
    samples = model_dir / "prepared" / f"{benchmark}_evalplus.jsonl"
    env = dict(os.environ)
    env[("HUMANEVAL" if dataset == "humaneval" else "MBPP") + "_OVERRIDE_PATH"] = str(override)
    subprocess.run(
        [sys.executable, "-m", "evalplus.evaluate", "--dataset", dataset, "--samples", str(samples)],
        check=True,
        env=env,
    )


def eval_livecodebench(model_dir: Path, data_root: Path, tools_root: Path) -> None:
    lcb_root = tools_root / "LiveCodeBench"
    sys.path.insert(0, str(lcb_root))
    from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
    from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics

    generated = {x["task_id"]: x["solution"] for x in rows(model_dir / "livecodebench_v6.jsonl")}
    samples = []
    generations = []
    source = data_root / "livecodebench_v6" / "test6.jsonl"
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            problem = CodeGenerationProblem(**json.loads(line))
            if problem.question_id not in generated:
                continue
            samples.append(problem.get_evaluation_sample())
            generations.append([generated[problem.question_id]])
    metrics, details, metadata = codegen_metrics(
        samples,
        generations,
        k_list=[1],
        num_process_evaluate=min(8, os.cpu_count() or 1),
        timeout=6,
    )
    target = model_dir / "prepared" / "livecodebench_v6_results.json"
    target.write_text(
        json.dumps({"metrics": metrics, "results": details, "metadata": metadata}, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--tools-root", type=Path, default=DEFAULT_TOOLS)
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--benchmarks", nargs="+", default=["humaneval_plus", "mbpp_plus", "livecodebench_v6"])
    args = parser.parse_args()

    model_dirs = [p for p in args.results_root.iterdir() if p.is_dir()]
    if args.models:
        wanted = set(args.models)
        model_dirs = [p for p in model_dirs if p.name in wanted]
    for model_dir in sorted(model_dirs):
        prepared = prepare_model(model_dir)
        print(f"prepared {model_dir.name}: {sorted(prepared)}", flush=True)
        if not args.evaluate:
            continue
        if os.environ.get("PQODE_CODEBENCH_SANDBOX") != "1":
            raise RuntimeError("refusing to execute generated code outside the benchmark Docker sandbox")
        for benchmark in args.benchmarks:
            if benchmark in {"humaneval_plus", "mbpp_plus"} and benchmark in prepared:
                eval_evalplus(model_dir, benchmark, args.data_root)
            elif benchmark == "livecodebench_v6" and (model_dir / "livecodebench_v6.jsonl").is_file():
                eval_livecodebench(model_dir, args.data_root, args.tools_root)


if __name__ == "__main__":
    main()
