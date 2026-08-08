"""Environment probe for PQode / ForgeMoE R0.

Run this before anything else. Per the master plan Week 0, no architecture work
starts until the toolchain is verified on the actual target hardware.

Usage:  python scripts/check_env.py [--json results/env.json]
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import sys
from typing import Any

# Packages the plan depends on. (import_name, why_it_matters, blocking)
PACKAGES = [
    ("torch", "everything", True),
    ("triton", "FLA kernels are Triton-based; no Triton -> no GDN-2/KDA", False),
    ("flash_attn", "GQA baseline (Gate A default mixer)", False),
    ("fla", "GDN-2 / KDA implementations (S04)", False),
    ("transformers", "tokenizer training / reference impls", False),
    ("tokenizers", "32K BPE training", False),
    ("datasets", "data pipeline", False),
    ("numpy", "everything", True),
]


def probe_packages() -> list[dict[str, Any]]:
    out = []
    for name, why, blocking in PACKAGES:
        row = {"package": name, "why": why, "blocking": blocking}
        try:
            mod = importlib.import_module(name)
            row["status"] = "ok"
            row["version"] = str(getattr(mod, "__version__", "unknown"))
        except Exception as exc:  # noqa: BLE001 - we want every failure mode
            row["status"] = "missing"
            row["version"] = None
            row["error"] = f"{type(exc).__name__}: {exc}"
        out.append(row)
    return out


def probe_torch() -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": str(exc)}

    info["available"] = True
    info["version"] = torch.__version__
    info["cuda_build"] = torch.version.cuda
    info["cuda_available"] = torch.cuda.is_available()

    if not torch.cuda.is_available():
        return info

    props = torch.cuda.get_device_properties(0)
    info["device_name"] = props.name
    info["device_count"] = torch.cuda.device_count()
    info["compute_capability"] = f"{props.major}.{props.minor}"
    info["vram_total_gb"] = round(props.total_memory / 1024**3, 2)
    info["multi_processor_count"] = props.multi_processor_count
    info["bf16_supported"] = torch.cuda.is_bf16_supported()
    return info


def smoke_test_bf16() -> dict[str, Any]:
    """Matmul + backward in bf16. If this fails, nothing downstream is trustworthy."""
    result: dict[str, Any] = {"name": "bf16 matmul + backward"}
    try:
        import torch

        if not torch.cuda.is_available():
            result["status"] = "skipped"
            result["reason"] = "no CUDA device"
            return result

        dev = torch.device("cuda")
        a = torch.randn(512, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn(512, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
        c = (a @ b).float().sum()
        c.backward()
        torch.cuda.synchronize()

        finite = bool(
            torch.isfinite(c).item()
            and torch.isfinite(a.grad).all().item()
            and torch.isfinite(b.grad).all().item()
        )
        result["status"] = "ok" if finite else "failed"
        result["all_finite"] = finite
    except Exception as exc:  # noqa: BLE001
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def smoke_test_triton() -> dict[str, Any]:
    """Compile and run a trivial Triton kernel.

    Triton on Windows is the single most likely hard blocker for the GDN-2/KDA
    branch of the plan. Importing triton is NOT sufficient evidence that it
    compiles -- this actually runs a kernel.
    """
    result: dict[str, Any] = {"name": "triton compile + launch"}
    try:
        import torch
        import triton
        import triton.language as tl

        if not torch.cuda.is_available():
            result["status"] = "skipped"
            result["reason"] = "no CUDA device"
            return result

        @triton.jit
        def _add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            x = tl.load(x_ptr + offs, mask=mask)
            y = tl.load(y_ptr + offs, mask=mask)
            tl.store(out_ptr + offs, x + y, mask=mask)

        n = 4096
        x = torch.randn(n, device="cuda")
        y = torch.randn(n, device="cuda")
        out = torch.empty_like(x)
        _add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)
        torch.cuda.synchronize()

        ok = torch.allclose(out, x + y, atol=1e-5)
        result["status"] = "ok" if ok else "failed"
        result["numerically_correct"] = bool(ok)
        result["triton_version"] = triton.__version__
    except Exception as exc:  # noqa: BLE001
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def probe_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        return {"status": "ok", "raw": out.stdout.strip()}
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="write full report to this path")
    args = ap.parse_args()

    report = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "python": sys.version.split()[0],
            "machine": platform.machine(),
        },
        "nvidia_smi": probe_nvidia_smi(),
        "torch": probe_torch(),
        "packages": probe_packages(),
        "smoke_tests": [smoke_test_bf16(), smoke_test_triton()],
    }

    print("=" * 68)
    print("PQode environment check")
    print("=" * 68)
    p = report["platform"]
    print(f"  {p['system']} {p['release']}  python {p['python']}  {p['machine']}")

    t = report["torch"]
    if t.get("available"):
        print(f"  torch {t['version']}  cuda-build {t['cuda_build']}  available={t['cuda_available']}")
        if t.get("cuda_available"):
            print(
                f"  device: {t['device_name']}  cc {t['compute_capability']}  "
                f"{t['vram_total_gb']} GB  bf16={t['bf16_supported']}"
            )
    else:
        print(f"  torch NOT AVAILABLE: {t.get('error')}")

    print("\n-- packages " + "-" * 55)
    for row in report["packages"]:
        flag = "BLOCKING" if row["blocking"] and row["status"] != "ok" else ""
        ver = row["version"] or row.get("error", "")
        print(f"  {row['status']:8s} {row['package']:14s} {str(ver)[:38]:40s} {flag}")

    print("\n-- smoke tests " + "-" * 52)
    for row in report["smoke_tests"]:
        detail = row.get("error") or row.get("reason") or ""
        print(f"  {row['status']:8s} {row['name']:28s} {str(detail)[:34]}")

    blocking_fail = [
        r for r in report["packages"] if r["blocking"] and r["status"] != "ok"
    ]
    bf16 = report["smoke_tests"][0]
    triton = report["smoke_tests"][1]

    print("\n-- verdict " + "-" * 56)
    if blocking_fail or bf16["status"] == "failed":
        print("  BLOCKED: core stack is not functional. Fix before any model work.")
    elif triton["status"] != "ok":
        print("  PARTIAL: core stack ok, Triton not functional.")
        print("           -> GQA baseline can proceed (plan default per Gate A).")
        print("           -> GDN-2 / KDA branch is BLOCKED until Triton works.")
    else:
        print("  OK: core stack and Triton functional. Kernel benchmark can proceed.")

    if args.json:
        from pathlib import Path

        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n  full report -> {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
