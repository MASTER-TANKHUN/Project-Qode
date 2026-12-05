"""Colab side of the p138m launcher. `scripts/colab/p138m.sh` sends this file
into the VM's kernel with `colab exec -f`; it is not meant to run locally.

PQODE_MODE=start  unpack the code tarball, copy the shards from Google Drive to
                  the VM's disk, and start training in the background.
PQODE_MODE=watch  block until training exits, mirroring the log to Drive. The
                  busy kernel is what keeps a Colab VM assigned; when training
                  ends this releases the VM, so an idle runtime burns no units
                  even if the machine that launched it has gone to sleep.

Checkpoints and metrics are written straight to Drive (the run directory), so
a VM that is reclaimed loses at most one checkpoint interval and the next
session resumes with --resume latest.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

env = os.environ.get
MODE = env("PQODE_MODE", "start")
DRIVE = Path(env("PQODE_DRIVE", "/content/drive/MyDrive/pqode"))
SHARD_DIR = env("PQODE_SHARDS", "M2_SHARDS_p138m_2048")
RUN_ID = env("PQODE_RUN_ID", "p138m_main")
CODE_TGZ = Path("/content/pqode_code.tgz")
CODE = Path("/content/pqode")
SHARDS = Path("/content") / SHARD_DIR
LOG = Path("/content/pqode_train.log")
PID = Path("/content/pqode_train.pid")
DRIVE_LOGS = DRIVE / "logs"

#: 6,876,222,898 delivered tokens / 524,288 per step.
DEFAULT_STEPS = 13_115


def peak_tflops(name: str) -> float | None:
    for key, value in (("A100", 312.0), ("H100", 989.0), ("L4", 121.0)):
        if key in name:
            return value
    return None


def unpack_code() -> None:
    if CODE.exists():
        shutil.rmtree(CODE)
    with tarfile.open(CODE_TGZ) as tar:
        tar.extractall(CODE, filter="data")
    print(f"code      {CODE_TGZ} -> {CODE}", flush=True)


def stage_shards() -> None:
    """Copy the shards to local disk. Reading 13 GB through the Drive mount
    at every step would stall the GPU; the copy takes a few minutes and
    preflight re-hashes every shard against its header afterwards."""
    source = DRIVE / SHARD_DIR
    files = sorted(p for p in source.iterdir() if p.is_file()) if source.is_dir() else []
    if not any(p.suffix == ".bin" for p in files):
        raise SystemExit(f"no shards in {source}; upload the {SHARD_DIR} folder to Drive first")
    SHARDS.mkdir(exist_ok=True)
    started, copied = time.time(), 0
    for src in files:
        dst = SHARDS / src.name
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            continue
        part = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, part)
        part.replace(dst)
        copied += src.stat().st_size
    print(f"shards    {len(files)} files, {copied / 1e9:.1f} GB copied in "
          f"{time.time() - started:.0f}s -> {SHARDS}", flush=True)


def ensure_packages() -> None:
    missing = []
    for module, package in (("yaml", "pyyaml"), ("tiktoken", "tiktoken")):
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def train_command() -> list[str]:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no GPU on this runtime; create the session with --gpu")
    gpu = torch.cuda.get_device_name(0)
    command = [
        sys.executable, "-u", "scripts/train_pqode.py",
        "--rung", "p138m",
        "--data", str(SHARDS), "--val-data", str(SHARDS),
        "--steps", env("PQODE_STEPS", str(DEFAULT_STEPS)),
        # Fixed across GPUs on purpose: the micro-batch is part of the run
        # identity, so a run started on an 80 GB A100 must resume on a 40 GB one.
        "--micro-batch", env("PQODE_MICRO_BATCH", "8"),
        "--global-batch-tokens", "524288",
        "--peak-lr", env("PQODE_LR", ""),
        "--lr-provenance", env("PQODE_LR_PROVENANCE", "unrecorded"),
        "--schedule", "wsd", "--decay-fraction", "0.2", "--final-lr-fraction", "0.0",
        "--run-dir", str(DRIVE / "runs"), "--run-id", RUN_ID, "--resume", "latest",
        "--checkpoint-interval", env("PQODE_CKPT_STEPS", "500"),
        "--checkpoint-interval-seconds", "1800", "--keep-last", "2",
        "--eval-every", env("PQODE_EVAL_EVERY", "500"), "--log-every", "10",
        "--max-session-seconds", env("PQODE_MAX_SECONDS", str(11 * 3600)),
    ]
    if env("PQODE_COMPILE", "1") == "1":
        command.append("--compile")
    tflops = peak_tflops(gpu)
    if tflops:
        command += ["--peak-tflops", str(tflops)]
    print(f"gpu       {gpu}", flush=True)
    return command


def start() -> None:
    if not env("PQODE_LR"):
        raise SystemExit("PQODE_LR is required (the trainer refuses a run without a peak LR)")
    if PID.exists() and Path(f"/proc/{PID.read_text().strip()}").exists():
        raise SystemExit(f"training is already running (pid {PID.read_text().strip()})")
    unpack_code()
    stage_shards()
    ensure_packages()
    command = train_command()
    print("command   " + " ".join(shlex.quote(c) for c in command), flush=True)
    log = LOG.open("ab")
    process = subprocess.Popen(command, cwd=CODE, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    PID.write_text(str(process.pid))
    # The kernel keeps the handle, so `watch` (same kernel) can reap the child
    # and read its exit code instead of guessing from /proc.
    globals()["PQODE_PROCESS"] = process
    print(f"started   pid {process.pid}; log {LOG}", flush=True)


def mirror_log() -> None:
    DRIVE_LOGS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(LOG, DRIVE_LOGS / f"{RUN_ID}.log")


def tail(lines: int) -> str:
    return "\n".join(LOG.read_text(errors="replace").splitlines()[-lines:]) if LOG.exists() else ""


def watch() -> None:
    process = globals().get("PQODE_PROCESS")
    if process is None:
        raise SystemExit("no training process in this kernel; run PQODE_MODE=start first")
    report_every = float(env("PQODE_REPORT_SECONDS", "900"))
    last = 0.0
    while process.poll() is None:
        time.sleep(30)
        if time.time() - last >= report_every:
            last = time.time()
            mirror_log()
            print(tail(1), flush=True)
    mirror_log()
    print(tail(25), flush=True)
    print(f"training exited with code {process.returncode}", flush=True)
    os.sync()
    if env("PQODE_RELEASE", "1") == "1":
        # A file the mount has accepted can still be lost if the VM goes away
        # before Drive syncs it (seen once during the shard upload), so flush
        # the mount before releasing.
        from google.colab import drive, runtime

        drive.flush_and_unmount()
        time.sleep(int(env("PQODE_RELEASE_DELAY", "30")))
        print("releasing the VM", flush=True)
        runtime.unassign()


if MODE == "start":
    start()
elif MODE == "watch":
    watch()
else:
    raise SystemExit(f"unknown PQODE_MODE {MODE!r}")
