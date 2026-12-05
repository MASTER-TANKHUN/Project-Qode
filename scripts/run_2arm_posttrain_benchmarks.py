#!/usr/bin/env python3
"""Wait for the two-arm queue, verify both final checkpoints, and benchmark all six models.

The existing baseline table is retained as historical evidence.  This workflow
reruns the four local baselines and both trained arms together under the current
seven-task protocol, then writes a comparison against both the rerun baselines
and the legacy scores.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from train.checkpoint import Checkpoint  # noqa: E402
from scripts.run_benchmarks import model_config_payload  # noqa: E402

RESULTS_ROOT = REPO / "results" / "m2_2arm_40m"
RUN_ROOT = RESULTS_ROOT / "runs"
BENCHMARK_ROOT = REPO / "results" / "m2_benchmarks" / "two_arm_40m_final"
LEGACY_TABLE = REPO / "results" / "m2_benchmarks" / "benchmark_table.json"
RAW_TABLE_NAME = "unified_benchmark_table.json"

TASKS = (
    "hellaswag",
    "arc_challenge",
    "piqa",
    "winogrande",
    "mmlu",
    "gsm8k",
    "lambada",
)
GATE_TASKS = TASKS[:5] + ("gsm8k",)
BASELINES = (
    "EleutherAI__pythia-160m",
    "EleutherAI__pythia-70m",
    "HuggingFaceTB__SmolLM2-135M",
    "roneneldan__TinyStories-33M",
)
ARMS = ("l_mod", "c_qtok")
HEADLINE = {
    "hellaswag": "acc_norm",
    "arc_challenge": "acc_norm",
    "piqa": "acc_norm",
    "winogrande": "acc",
    "mmlu": "acc_norm",
    "gsm8k": "acc",
    "lambada": "acc",
}
CHANCE = {
    "hellaswag": 0.25,
    "arc_challenge": 0.25,
    "piqa": 0.50,
    "winogrande": 0.50,
    "mmlu": 0.25,
    "gsm8k": 0.00,
}
# Captured before the LAMBADA-only correction. The five multiple-choice task
# implementations used by the legacy table were not changed.
LEGACY_SCORER_SHA256 = "29DD227820BFDFD394B3FF4393D1D538EA0046380A5DA99EB8C2365F188D0704"


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def process_exists(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if handle:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
            return True
        return ctypes.get_last_error() == 5
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def wait_for_process(pid: int, poll_seconds: float) -> None:
    announced = time.monotonic()
    print(f"[{now_utc()}] waiting for training queue PID {pid}", flush=True)
    while process_exists(pid):
        time.sleep(max(1.0, poll_seconds))
        if time.monotonic() - announced >= 600:
            print(f"[{now_utc()}] training queue PID {pid} still active", flush=True)
            announced = time.monotonic()
    print(f"[{now_utc()}] training queue PID {pid} finished", flush=True)
    time.sleep(10)


def latest_checkpoint(run_root: Path, arm: str) -> Path:
    checkpoint_dir = (run_root / arm / "checkpoints").resolve()
    pointer_path = checkpoint_dir / "latest.json"
    if not pointer_path.is_file():
        raise FileNotFoundError(f"{pointer_path}: final checkpoint pointer is missing")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    name = pointer.get("checkpoint") or pointer.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{pointer_path}: malformed checkpoint pointer")
    path = (checkpoint_dir / name).resolve()
    if path.parent != checkpoint_dir or not path.is_dir():
        raise ValueError(f"{pointer_path}: pointer does not resolve to a promoted checkpoint")
    return path


def verify_final_checkpoint(path: Path, arm: str, expected_step: int) -> dict[str, Any]:
    checkpoint = Checkpoint(path)
    problems = checkpoint.verify()
    if problems:
        raise RuntimeError(f"{path}: checkpoint integrity failed: {'; '.join(problems)}")
    if checkpoint.step != expected_step:
        raise RuntimeError(f"{path}: step {checkpoint.step} != expected final step {expected_step}")
    state_step = int(checkpoint.state["train_state"]["step"])
    if state_step != expected_step:
        raise RuntimeError(f"{path}: state step {state_step} != {expected_step}")

    config = model_config_payload(path)
    expected_tokenizer = "Modern-32k" if arm == "l_mod" else "QTok-16k"
    if config.get("tokenizer_id") != expected_tokenizer:
        raise RuntimeError(
            f"{path}: tokenizer {config.get('tokenizer_id')} != {expected_tokenizer}"
        )
    if arm == "c_qtok":
        required = {
            "mixer": "mla",
            "sliding_window": 1024,
            "mtp_depth": 6,
            "attention_every_n": 8,
        }
        mismatches = {key: (config.get(key), value) for key, value in required.items()
                      if config.get(key) != value}
        if mismatches:
            raise RuntimeError(f"{path}: C-QTok identity mismatch: {mismatches}")

    weights = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    bad = [name for name, value in weights.items()
           if torch.is_tensor(value) and not torch.isfinite(value).all()]
    if bad:
        raise RuntimeError(f"{path}: {len(bad)} model tensors are non-finite")
    del weights
    return {
        "arm": arm,
        "path": str(path),
        "step": checkpoint.step,
        "tokenizer_id": config["tokenizer_id"],
        "mixer": config["mixer"],
        "integrity_sha256": sha256_file(path / "integrity.json"),
        "model_sha256": checkpoint.integrity["components"]["model.pt"]["sha256"],
        "status": "PASS",
    }


def headline_score(entry: dict[str, Any], task: str) -> float:
    result = entry["scores"][task]
    metric = HEADLINE[task]
    value = result.get(metric)
    if value is None:
        raise ValueError(f"{task}: metric {metric} is missing")
    return float(value)


def gate(entry: dict[str, Any]) -> dict[str, Any]:
    above = [task for task in GATE_TASKS if headline_score(entry, task) > CHANCE[task]]
    return {"above_chance": above, "count": len(above), "required": 4,
            "passes": len(above) >= 4}


def task_comparison(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for task in TASKS:
        left_score = headline_score(left, task)
        right_score = headline_score(right, task)
        delta = (left_score - right_score) * 100
        out[task] = {
            "left_percent": left_score * 100,
            "right_percent": right_score * 100,
            "delta_percentage_points": delta,
            "result": "WIN" if delta > 1e-12 else ("LOSS" if delta < -1e-12 else "TIE"),
        }
    return out


def build_summary(raw: dict[str, Any], legacy: dict[str, Any]) -> dict[str, Any]:
    models = raw.get("models", {})
    expected = set(BASELINES + ARMS)
    missing = sorted(expected - set(models))
    if missing:
        raise RuntimeError(f"raw benchmark table is missing models: {missing}")
    for name in expected:
        entry = models[name]
        if entry.get("status") != "OK":
            raise RuntimeError(f"{name}: benchmark status is {entry.get('status')}")
        absent = sorted(set(TASKS) - set(entry.get("scores", {})))
        if absent:
            raise RuntimeError(f"{name}: missing benchmark tasks {absent}")

    baseline_entries = {name: models[name] for name in BASELINES}
    best_baseline: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        winner = max(BASELINES, key=lambda name: headline_score(models[name], task))
        best_baseline[task] = {
            "model": winner,
            "percent": headline_score(models[winner], task) * 100,
        }

    arms_vs_best: dict[str, Any] = {}
    for arm in ARMS:
        per_task = {}
        for task in TASKS:
            score = headline_score(models[arm], task) * 100
            best = best_baseline[task]
            delta = score - best["percent"]
            per_task[task] = {
                "arm_percent": score,
                "best_baseline": best["model"],
                "best_baseline_percent": best["percent"],
                "delta_percentage_points": delta,
                "result": "WIN" if delta > 1e-12 else ("LOSS" if delta < -1e-12 else "TIE"),
            }
        arms_vs_best[arm] = per_task

    legacy_deltas: dict[str, Any] = {}
    stable_tasks = TASKS[:5]
    for name in BASELINES:
        old_entry = legacy["models"][name]
        rows = {}
        for task in stable_tasks:
            old = headline_score(old_entry, task) * 100
            new = headline_score(models[name], task) * 100
            rows[task] = {"legacy_percent": old, "rerun_percent": new,
                          "delta_percentage_points": new - old}
        rows["lambada_protocol_change"] = {
            "legacy_percent": headline_score(old_entry, "lambada") * 100,
            "rerun_english_percent": headline_score(models[name], "lambada") * 100,
            "note": "legacy loader aggregated default/en/de/es/fr/it; rerun uses canonical default English once",
        }
        legacy_deltas[name] = rows

    head_to_head = task_comparison(models["c_qtok"], models["l_mod"])
    return {
        "schema": "PQodeTwoArmBenchmarkComparisonV1",
        "created_utc": now_utc(),
        "protocol": copy.deepcopy(raw["protocol"]),
        "raw_table_sha256": None,
        "legacy_table": {
            "path": str(LEGACY_TABLE),
            "sha256": sha256_file(LEGACY_TABLE),
            "legacy_scorer_sha256": LEGACY_SCORER_SHA256,
        },
        "model_gates": {name: gate(models[name]) for name in sorted(expected)},
        "c_qtok_vs_l_mod": head_to_head,
        "c_qtok_vs_l_mod_summary": {
            "wins": sum(row["result"] == "WIN" for row in head_to_head.values()),
            "losses": sum(row["result"] == "LOSS" for row in head_to_head.values()),
            "ties": sum(row["result"] == "TIE" for row in head_to_head.values()),
        },
        "best_baseline_by_task": best_baseline,
        "arms_vs_best_baseline": arms_vs_best,
        "baseline_rerun_vs_legacy": legacy_deltas,
    }


def markdown_report(raw: dict[str, Any], summary: dict[str, Any]) -> str:
    models = raw["models"]
    labels = {
        "c_qtok": "C-QTok (CoQTok + QTok-16k)",
        "l_mod": "L-Mod (Legacy + Modern-32k)",
    }
    order = ("c_qtok", "l_mod") + BASELINES
    headers = ["Model", "Hella", "ARC-C", "PIQA", "Wino", "MMLU", "GSM8K", "LAMBADA", "Gate"]
    lines = [
        "# PQode 40M two-arm unified benchmark",
        "",
        f"Generated: `{summary['created_utc']}`  ",
        f"Scorer SHA-256: `{raw['protocol']['scorer_sha256']}`  ",
        "Protocol: zero-shot; one current scorer for all six models; each model uses its own frozen tokenizer.",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|",
    ]
    short = {
        "hellaswag": "Hella", "arc_challenge": "ARC-C", "piqa": "PIQA",
        "winogrande": "Wino", "mmlu": "MMLU", "gsm8k": "GSM8K", "lambada": "LAMBADA",
    }
    del short  # column order is TASKS; names above only document the abbreviations
    for name in order:
        entry = models[name]
        values = [f"{headline_score(entry, task) * 100:.2f}" for task in TASKS]
        verdict = summary["model_gates"][name]
        lines.append(
            "| " + " | ".join([labels.get(name, name), *values,
                                 f"{verdict['count']}/6 {'PASS' if verdict['passes'] else 'no'}"]) + " |"
        )

    h2h = summary["c_qtok_vs_l_mod_summary"]
    lines += [
        "",
        "## C-QTok vs L-Mod",
        "",
        f"C-QTok: **{h2h['wins']} wins / {h2h['losses']} losses / {h2h['ties']} ties** across the seven tasks.",
        "",
        "| Task | C-QTok | L-Mod | Delta (pp) | Result |",
        "|---|---:|---:|---:|---|",
    ]
    for task, row in summary["c_qtok_vs_l_mod"].items():
        lines.append(
            f"| {task} | {row['left_percent']:.2f} | {row['right_percent']:.2f} | "
            f"{row['delta_percentage_points']:+.2f} | {row['result']} |"
        )

    lines += [
        "",
        "## Interpretation guardrails",
        "",
        "- `acc_norm` is used for HellaSwag, ARC-C, PIQA and MMLU; plain accuracy is used elsewhere.",
        "- LAMBADA is the 5,153-row English OpenAI set. The legacy table accidentally aggregated six language configs, so its old LAMBADA row is preserved only as historical evidence.",
        "- LAMBADA mean target log-probability is not used for cross-tokenizer ranking.",
        "- The 4/6 chance gate is a 40M diagnostic inherited from the preregistration, not a claim that a model is generally capable.",
        "- This two-arm experiment is diagonal: architecture and tokenizer change together, so it identifies the better package, not the isolated cause.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int, default=None)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--out-dir", type=Path, default=BENCHMARK_ROOT)
    parser.add_argument("--legacy-table", type=Path, default=LEGACY_TABLE)
    parser.add_argument("--expected-step", type=int, default=4226)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    raw_path = args.out_dir / RAW_TABLE_NAME
    command = [
        sys.executable,
        str(REPO / "scripts" / "run_benchmarks.py"),
        "--arms", str(args.run_root),
        "--baselines",
        "--only", *TASKS,
        "--device", args.device,
        "--out", str(raw_path),
        "--resume",
    ]
    if args.plan:
        print(subprocess.list2cmdline(command))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = args.out_dir / "posttrain_workflow_receipt.json"
    receipt: dict[str, Any] = {
        "schema": "PQodePosttrainBenchmarkWorkflowV1",
        "started_utc": now_utc(),
        "wait_pid": args.wait_pid,
        "expected_step": args.expected_step,
        "command": command,
        "status": "STARTED",
    }
    atomic_write(receipt_path, json.dumps(receipt, indent=2, sort_keys=True) + "\n")

    try:
        if not args.report_only:
            if args.wait_pid is not None:
                wait_for_process(args.wait_pid, args.poll_seconds)
            checkpoints = {
                arm: verify_final_checkpoint(
                    latest_checkpoint(args.run_root, arm), arm, args.expected_step
                )
                for arm in ARMS
            }
            receipt["checkpoint_validation"] = checkpoints
            receipt["status"] = "CHECKPOINTS_VERIFIED"
            atomic_write(receipt_path, json.dumps(receipt, indent=2, sort_keys=True) + "\n")
            print(f"[{now_utc()}] final checkpoints verified; starting unified benchmark", flush=True)
            subprocess.run(command, cwd=REPO, check=True)

        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        legacy = json.loads(args.legacy_table.read_text(encoding="utf-8"))
        summary = build_summary(raw, legacy)
        summary["raw_table_sha256"] = sha256_file(raw_path)
        summary_path = args.out_dir / "comparison_summary.json"
        report_path = args.out_dir / "comparison_report.md"
        atomic_write(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
        atomic_write(report_path, markdown_report(raw, summary))

        receipt.update({
            "finished_utc": now_utc(),
            "status": "PASS",
            "raw_table": str(raw_path),
            "raw_table_sha256": sha256_file(raw_path),
            "summary": str(summary_path),
            "summary_sha256": sha256_file(summary_path),
            "report": str(report_path),
            "report_sha256": sha256_file(report_path),
        })
        atomic_write(receipt_path, json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        print(f"[{now_utc()}] PASS -> {report_path}", flush=True)
        return 0
    except BaseException as exc:
        receipt.update({
            "finished_utc": now_utc(),
            "status": "FAIL",
            "error_type": type(exc).__name__,
            "error": str(exc),
        })
        atomic_write(receipt_path, json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
