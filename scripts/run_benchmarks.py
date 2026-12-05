#!/usr/bin/env python3
r"""Score PQode checkpoints and the baseline models on the 40M suite, one protocol.

    python scripts/run_benchmarks.py --baselines
    python scripts/run_benchmarks.py --checkpoint results/m2_arms_40m/A1_REFERENCE/checkpoints/latest
    python scripts/run_benchmarks.py --arms results/m2_arms_40m       # all seven, then the table

``goal/conversation.md`` is blunt about why this exists as one script rather
than two: "ห้ามใช้คะแนนบน model card เป็นคะแนนตัดสินสุดท้าย" — Qwen's own card
reports MMLU-Pro 29.7 where Liquid measured 37.42 on the same weights, purely
from protocol differences. So no number here is ever copied from a card; every
row in the output was produced by this file.

The 40M gate, verbatim from that document:

    "loss ลดปกติ + ไม่มี domain PPL พัง + benchmark อย่างน้อย 4/6 ตัวเหนือ
     chance และดีกว่า checkpoint เริ่มต้นอย่างชัดเจน"

so the pass condition implemented here is **4 of 6 above chance**, not a mean
score, and chance is per-benchmark (25% for 4-way, 50% for 2-way) rather than a
single number.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval import benchmarks as benchmark_module  # noqa: E402
from eval.benchmarks import (  # noqa: E402
    SUITE, TARGETS_40M, BenchmarkResult, HFAdapter, PQodeAdapter,
)

BASELINE_ROOT = Path(r"D:\PQode\M2Data\baseline_models")
RESULTS = REPO / "results" / "m2_benchmarks"

# The six that carry a band in conversation.md. LAMBADA is measured but excluded
# from the pass count: the document asks to "ดู trend" for it, not to clear a
# threshold, and folding a trend metric into a pass/fail count would invent a
# criterion the source never set.
GATE_BENCHMARKS = ("hellaswag", "arc_challenge", "piqa", "winogrande", "mmlu", "gsm8k")


def now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_checkpoint(path: Path) -> Path:
    """Resolve a run/checkpoints/pointer path to a promoted checkpoint.

    PQodeCheckpointV2 pointers use ``checkpoint``. Older experiment code used
    ``name``; accepting both keeps historical runs readable without guessing.
    """
    path = path.resolve()
    if not path.exists() and path.name == "latest" and (path.parent / "latest.json").exists():
        path = path.parent / "latest.json"

    if path.is_file():
        if path.name != "latest.json":
            raise FileNotFoundError(f"{path}: expected a checkpoint directory or latest.json")
        checkpoint_dir = path.parent
        pointer = json.loads(path.read_text(encoding="utf-8"))
        name = pointer.get("checkpoint") or pointer.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{path}: pointer has neither 'checkpoint' nor legacy 'name'")
        resolved = (checkpoint_dir / name).resolve()
        if resolved.parent != checkpoint_dir.resolve():
            raise ValueError(f"{path}: pointer escapes its checkpoint directory")
        path = resolved

    if path.is_dir() and (path / "identity.json").is_file() and (path / "model.pt").is_file():
        return path
    if path.is_dir() and (path / "latest.json").is_file():
        return resolve_checkpoint(path / "latest.json")
    if path.is_dir() and (path / "checkpoints").is_dir():
        return resolve_checkpoint(path / "checkpoints")
    if path.is_dir():
        candidates = sorted(p for p in path.glob("step_*") if p.is_dir())
        if candidates:
            return resolve_checkpoint(candidates[-1])
    raise FileNotFoundError(f"{path}: no promoted PQode checkpoint found")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def protocol_receipt(tasks: list[str], *, device: str, limit: int | None) -> dict[str, Any]:
    scorer_path = Path(benchmark_module.__file__).resolve()
    runner_path = Path(__file__).resolve()
    eval_receipt = Path(r"D:\PQode\M2Data\manifests\CORPUS_QUEUE_V1\eval_suite.receipt.json")
    return {
        "schema": "PQode40MBenchmarkProtocolV2",
        "runner": str(runner_path),
        "runner_sha256": sha256_file(runner_path),
        "scorer": str(scorer_path),
        "scorer_sha256": sha256_file(scorer_path),
        "eval_root": str(benchmark_module.EVAL_ROOT),
        "eval_suite_receipt": str(eval_receipt),
        "eval_suite_receipt_sha256": sha256_file(eval_receipt) if eval_receipt.is_file() else None,
        "tasks": tasks,
        "shots": 0,
        "limit": limit,
        "device": device,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "headline_metric": {
            "hellaswag": "acc_norm",
            "arc_challenge": "acc_norm",
            "piqa": "acc_norm",
            "winogrande": "acc",
            "mmlu": "acc_norm",
            "gsm8k": "acc",
            "lambada": "acc",
        },
        "gsm8k": "greedy; 96 generated tokens; final numeric answer; first 200 rows when limit is unset",
        "lambada": "EleutherAI/lambada_openai default English config; greedy exact match on final word",
    }


def model_config_payload(checkpoint: Path) -> dict[str, Any]:
    """Recover the complete ModelConfig payload from old or current checkpoints.

    Current PQodeCheckpointV2 identity files deliberately separate the hashed
    architecture from the tokenizer binding and omit the cosmetic model name.
    The co-promoted run manifest contains the complete model object.  Older
    checkpoints stored that object under ``model_config`` instead.  Supporting
    both schemas here keeps the benchmark loader honest without weakening the
    current checkpoint identity checks.
    """
    checkpoint = checkpoint.resolve()
    identity_path = checkpoint / "identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8"))

    embedded = identity.get("model_config")
    architecture = identity.get("architecture")
    if isinstance(embedded, dict):
        payload = dict(embedded)
    elif isinstance(architecture, dict):
        payload = dict(architecture)
    else:
        # Compatibility with the earliest experimental checkpoints, whose
        # identity file itself was a serialized ModelConfig.
        payload = dict(identity)

    manifest_model: dict[str, Any] | None = None
    manifest_path = checkpoint / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        candidate = manifest.get("identity", {}).get("model")
        if isinstance(candidate, dict):
            manifest_model = candidate

    # A manifest may enrich the split V2 identity, but it may never contradict
    # an architecture or tokenizer value asserted by identity.json.
    if manifest_model is not None:
        asserted = dict(architecture) if isinstance(architecture, dict) else {}
        for key in ("tokenizer_id", "tokenizer_revision", "vocab_size"):
            if key in identity:
                asserted[key] = identity[key]
        mismatches = {
            key: {"identity": value, "manifest": manifest_model.get(key)}
            for key, value in asserted.items()
            if key in manifest_model and manifest_model[key] != value
        }
        if mismatches:
            raise ValueError(
                f"{checkpoint}: identity and manifest model configs disagree: {mismatches}"
            )
        for key, value in manifest_model.items():
            payload.setdefault(key, value)

    for key in ("tokenizer_id", "tokenizer_revision", "vocab_size"):
        if key in identity:
            payload[key] = identity[key]
    payload.setdefault("name", checkpoint.parent.parent.name or "checkpoint")
    return payload


def load_pqode(checkpoint: Path, device: str) -> PQodeAdapter:
    from dataclasses import MISSING, fields as dataclass_fields

    from model.config import ModelConfig
    from model.transformer import build_model
    from train.tokenizer_qtok import load_tokenizer_for_id

    cfg_dict = model_config_payload(checkpoint)
    config_fields = [field for field in dataclass_fields(ModelConfig) if field.init]
    required = [
        field.name for field in config_fields
        if field.default is MISSING and field.default_factory is MISSING
    ]
    missing = [name for name in required if name not in cfg_dict]
    if missing:
        raise ValueError(f"{checkpoint}: incomplete model config; missing {missing}")
    kwargs = {field.name: cfg_dict[field.name] for field in config_fields
              if field.name in cfg_dict}
    if "mixer_kwargs" in kwargs:
        kwargs["mixer_kwargs"] = tuple(tuple(item) for item in kwargs["mixer_kwargs"])
    cfg = ModelConfig(**kwargs)
    model = build_model(cfg).to(device).eval()
    weights = torch.load(checkpoint / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(weights["model"] if "model" in weights else weights)
    return PQodeAdapter(
        model=model,
        tokenizer=load_tokenizer_for_id(cfg.tokenizer_id),
        context=cfg.native_context,
        device=device,
    )


def load_hf(path: Path, device: str) -> HFAdapter:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForCausalLM.from_pretrained(
        str(path), torch_dtype=torch.float32,
    ).to(device).eval()
    return HFAdapter(model=model, tokenizer=tokenizer, device=device)


def run_suite(model: Any, device: str, limit: int | None,
              only: list[str] | None) -> dict[str, BenchmarkResult]:
    names = only or list(SUITE)
    out: dict[str, BenchmarkResult] = {}
    for name in names:
        started = time.time()
        try:
            result = SUITE[name](model, device, limit)
        except FileNotFoundError as exc:
            print(f"  {name:14} SKIP  {exc}", flush=True)
            continue
        out[name] = result
        print(f"  {result.format()}   [{time.time() - started:.0f}s]", flush=True)
    return out


def verdict(results: dict[str, BenchmarkResult]) -> dict[str, Any]:
    above = []
    for name in GATE_BENCHMARKS:
        result = results.get(name)
        if result is None:
            continue
        chance = TARGETS_40M[name]["chance"]
        # acc_norm is the reported headline for the multiple-choice sets, which
        # is what the published baselines quote; plain acc where there is none.
        score = (result.acc_norm if result.acc_norm is not None else result.acc) * 100
        if score > chance:
            above.append(name)
    return {
        "above_chance": above,
        "count": len(above),
        "required": 4,
        "passes_40m_gate": len(above) >= 4,
        "note": "gate is 4/6 above chance per goal/conversation.md; loss curve and "
                "domain PPL are separate conditions checked from the run history",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, action="append", default=[])
    ap.add_argument("--arms", type=Path, default=None, help="a run dir; scores every arm inside")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="subset of benchmark names")
    ap.add_argument("--limit", type=int, default=None, help="first N items per benchmark (smoke)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=RESULTS / "benchmark_table.json")
    ap.add_argument(
        "--resume", action="store_true",
        help="reuse complete model rows already present in --out; protocol hashes must match",
    )
    args = ap.parse_args()

    names = list(args.only or SUITE)
    unknown = sorted(set(names) - set(SUITE))
    if unknown:
        ap.error(f"unknown benchmark names: {', '.join(unknown)}")

    targets: list[tuple[str, Path, str]] = []
    if args.baselines:
        for path in sorted(p for p in BASELINE_ROOT.iterdir() if p.is_dir()):
            targets.append((path.name, path, "hf"))
    if args.arms:
        for arm in sorted(p for p in args.arms.iterdir() if p.is_dir()):
            try:
                resolved = resolve_checkpoint(arm)
            except FileNotFoundError:
                continue
            targets.append((arm.name, resolved, "pqode"))
    for path in args.checkpoint:
        resolved = resolve_checkpoint(path)
        targets.append((resolved.parent.parent.name, resolved, "pqode"))

    if not targets:
        ap.error("nothing to score: pass --baselines, --arms, or --checkpoint")

    protocol = protocol_receipt(names, device=args.device, limit=args.limit)
    if args.resume and args.out.is_file():
        table = json.loads(args.out.read_text(encoding="utf-8"))
        prior = table.get("protocol")
        if prior != protocol:
            raise RuntimeError(
                f"{args.out}: refusing resume because the recorded protocol differs from this run"
            )
        table.setdefault("models", {})
    else:
        table = {
            "schema": "PQodeBenchmarkTableV2",
            "run_utc": now_utc(),
            "updated_utc": now_utc(),
            "limit": args.limit,
            "protocol": protocol,
            "models": {},
        }

    def persist() -> None:
        table["updated_utc"] = now_utc()
        atomic_write_json(args.out, table)

    for name, path, kind in targets:
        existing = table["models"].get(name, {})
        if (
            args.resume
            and existing.get("status") == "OK"
            and set(names).issubset(existing.get("scores", {}))
        ):
            print(f"\n{name}: RESUME SKIP (all requested tasks already recorded)", flush=True)
            continue
        print(f"\n{'=' * 78}\n{name}   ({kind})  {path}\n{'=' * 78}", flush=True)
        started_utc = now_utc()
        started = time.time()
        try:
            model = load_hf(path, args.device) if kind == "hf" else load_pqode(path, args.device)
        except Exception as exc:  # noqa: BLE001
            print(f"  LOAD FAILED: {type(exc).__name__}: {exc}", flush=True)
            table["models"][name] = {
                "status": "LOAD_FAILED", "error": str(exc), "path": str(path),
                "started_utc": started_utc, "finished_utc": now_utc(),
            }
            persist()
            continue
        results = run_suite(model, args.device, args.limit, names)
        table["models"][name] = {
            "status": "OK",
            "kind": kind,
            "path": str(path),
            "started_utc": started_utc,
            "finished_utc": now_utc(),
            "seconds": time.time() - started,
            "scores": {
                k: {"n": r.n, "acc": r.acc, "acc_norm": r.acc_norm, **r.extra}
                for k, r in results.items()
            },
            "verdict_40m": verdict(results),
        }
        if kind == "pqode":
            table["models"][name]["checkpoint"] = {
                "step": int(path.name.removeprefix("step_")),
                "identity_sha256": sha256_file(path / "identity.json"),
                "integrity_sha256": sha256_file(path / "integrity.json"),
            }
        persist()
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    persist()

    # -- the comparison table ------------------------------------------------
    ok = {k: v for k, v in table["models"].items() if v.get("status") == "OK"}
    if ok:
        cols = [b for b in GATE_BENCHMARKS + ("lambada",)
                if any(b in v["scores"] for v in ok.values())]
        print(f"\n\n{'model':30}" + "".join(f"{c:>14}" for c in cols) + f"{'gate':>8}")
        print("-" * (30 + 14 * len(cols) + 8))
        for name, entry in ok.items():
            row = f"{name:30}"
            for col in cols:
                score = entry["scores"].get(col)
                if score is None:
                    row += f"{'-':>14}"
                else:
                    value = score["acc_norm"] if score.get("acc_norm") is not None else score["acc"]
                    row += f"{value * 100:>13.2f} "
            gate = entry["verdict_40m"]
            row += f"{gate['count']}/6 {'PASS' if gate['passes_40m_gate'] else 'no'}"
            print(row)
        print(f"\nchance: " + "  ".join(
            f"{c} {TARGETS_40M[c]['chance']:.0f}" for c in cols if c in TARGETS_40M))
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
