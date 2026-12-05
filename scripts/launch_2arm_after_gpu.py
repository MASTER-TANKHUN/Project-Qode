#!/usr/bin/env python3
"""Wait for an existing GPU job, smoke both final arms, then train them.

The launcher is deliberately fail-closed: either smoke failure stops the queue;
the production comparison is never started after a bad CUDA/VRAM check.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_2arm_comparison import (  # noqa: E402
    ARM_ORDER,
    DEFAULT_C_AUX_DATA,
    DEFAULT_C_DATA,
    DEFAULT_L_DATA,
    RESULTS,
    training_command,
)


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def process_exists(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if handle:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
            return True
        # Access denied still proves that the PID exists.
        return ctypes.get_last_error() == 5
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def replace_arg(command: list[str], flag: str, value: str) -> None:
    index = command.index(flag)
    command[index + 1] = value


def smoke_command(
    arm: str,
    data: Path,
    micro: int,
    root: Path,
    *,
    c_aux_data: Path,
    allow_provisional_v7_data: bool,
) -> list[str]:
    command = training_command(
        arm, data, steps=2, micro_batch=micro, run_root=root,
        c_aux_data=c_aux_data,
        allow_provisional_v7_data=allow_provisional_v7_data,
    )
    replace_arg(command, "--run-id", f"{arm.lower().replace('-', '_')}_gpu_smoke_{stamp()}")
    replace_arg(command, "--global-batch-tokens", str(micro * 2048))
    replace_arg(command, "--target-tokens", str(2 * micro * 2048))
    replace_arg(command, "--checkpoint-interval", "1000")
    replace_arg(command, "--checkpoint-interval-seconds", "0")
    replace_arg(command, "--eval-every", "0")
    command.extend(["--device", "cuda"])
    return command


def run_checked(label: str, command: list[str]) -> None:
    print(f"[{stamp()}] START {label}", flush=True)
    print(subprocess.list2cmdline(command), flush=True)
    completed = subprocess.run(command, cwd=REPO, check=False)
    if completed.returncode:
        raise SystemExit(f"{label} failed with exit {completed.returncode}")
    print(f"[{stamp()}] DONE {label}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int, default=None)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--c-data", type=Path, default=DEFAULT_C_DATA)
    parser.add_argument("--c-aux-data", type=Path, default=DEFAULT_C_AUX_DATA)
    parser.add_argument("--l-data", type=Path, default=DEFAULT_L_DATA)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--l-micro-batch", type=int, default=4)
    parser.add_argument("--c-micro-batch", type=int, default=1)
    parser.add_argument("--allow-provisional-v7-data", action="store_true")
    args = parser.parse_args()

    if args.wait_pid is not None:
        announced = False
        while process_exists(args.wait_pid):
            if not announced:
                print(
                    f"[{stamp()}] waiting for existing GPU job PID {args.wait_pid}",
                    flush=True,
                )
                announced = True
            time.sleep(max(1.0, args.poll_seconds))
        print(f"[{stamp()}] PID {args.wait_pid} finished; GPU queue released", flush=True)
        time.sleep(10.0)

    smoke_root = args.results / "gpu_smoke"
    run_checked(
        "L-Mod CUDA smoke",
        smoke_command(
            "L-Mod", args.l_data, args.l_micro_batch, smoke_root,
            c_aux_data=args.c_aux_data,
            allow_provisional_v7_data=args.allow_provisional_v7_data,
        ),
    )
    run_checked(
        "C-QTok CUDA smoke",
        smoke_command(
            "C-QTok", args.c_data, args.c_micro_batch, smoke_root,
            c_aux_data=args.c_aux_data,
            allow_provisional_v7_data=args.allow_provisional_v7_data,
        ),
    )

    production = [
        sys.executable,
        str(REPO / "scripts" / "run_2arm_comparison.py"),
        "--c-data", str(args.c_data),
        "--c-aux-data", str(args.c_aux_data),
        "--l-data", str(args.l_data),
        "--results", str(args.results),
        "--l-micro-batch", str(args.l_micro_batch),
        "--c-micro-batch", str(args.c_micro_batch),
        "--run",
        *ARM_ORDER,
        "--resume-existing",
    ]
    if args.allow_provisional_v7_data:
        production.append("--allow-provisional-v7-data")
    run_checked("two-arm production queue", production)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
