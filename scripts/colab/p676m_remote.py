"""Colab side of the p676m launcher. `scripts/colab/p676m.sh` sends this file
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
SHARD_DIR_NAME = env("PQODE_SHARDS", "M2_SHARDS_p676m_4k_v2")


def _drive_home() -> Path:
    """Where runs, checkpoints and logs live: PQODE_DRIVE if set, else the Drive folder that
    holds the shard folder (the user asked for progress to be saved next to the shards)."""
    if env("PQODE_DRIVE"):
        return Path(env("PQODE_DRIVE"))
    root = Path("/content/drive/MyDrive")
    for depth in range(4):
        for hit in root.glob("/".join(["*"] * depth + [SHARD_DIR_NAME])) if root.is_dir() else []:
            if hit.is_dir():
                return hit.parent
    return root / "pqode"


DRIVE = _drive_home()
SHARD_DIR = SHARD_DIR_NAME
RUN_ID = env("PQODE_RUN_ID", "p676m_main")
CODE_TGZ = Path("/content/pqode_code.tgz")
CODE = Path("/content/pqode")
SHARDS = Path("/content") / SHARD_DIR
LOG = Path("/content/pqode_train.log")
PID = Path("/content/pqode_train.pid")
DRIVE_LOGS = DRIVE / "logs"

#: 14,561,942,999 delivered tokens (M2_SHARDS_p676m_4k_v2) / 1,048,576 per step.
DEFAULT_STEPS = 13_887


def peak_tflops(name: str) -> float | None:
    for key, value in (("A100", 312.0), ("H100", 989.0), ("L4", 121.0), ("PRO 6000", 730.0), ("Blackwell", 730.0)):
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
    started = time.time()

    def copy_one(src: Path) -> int:
        dst = SHARDS / src.name
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            return 0
        part = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, part)
        part.replace(dst)
        return src.stat().st_size

    # One file at a time the Drive mount gave ~7 MB/s (28 GB in over an hour on a billed A100);
    # eight in parallel moved the rest in a few minutes (2026-10-02).
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(int(env("PQODE_COPY_THREADS", "8"))) as pool:
        copied = sum(pool.map(copy_one, files))
    print(f"shards    {len(files)} files, {copied / 1e9:.1f} GB copied in "
          f"{time.time() - started:.0f}s -> {SHARDS}", flush=True)


def ensure_packages() -> None:
    missing = []
    for module, package in (("yaml", "pyyaml"), ("tiktoken", "tiktoken"), ("liger_kernel", "liger-kernel==0.8.5")):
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
        # Long-context stage (2026-10-29): PQODE_CONTEXT 16384/32768, PQODE_ROPE_THETA 1e6, PQODE_DOC_MASK=1,
        # PQODE_INIT_FROM = the 4K keep/ checkpoint (used only until this run has its own checkpoints).
        "--rung", "676M", "--native-context", env("PQODE_CONTEXT", "4096"),
        "--rope-theta", env("PQODE_ROPE_THETA", "10000"), "--qk-norm",
        "--data", str(SHARDS), "--val-data", str(SHARDS),
        "--steps", env("PQODE_STEPS", str(DEFAULT_STEPS)),
        # Fixed across GPUs on purpose: the micro-batch is part of the run
        # identity, so a run started on an 80 GB A100 must resume on a 40 GB one.
        # 4 = 33.4 GB / 32.9k tok/s on A100-40GB; 6 OOMs (bench 2026-10-02).
        "--micro-batch", env("PQODE_MICRO_BATCH", "4"),
        "--global-batch-tokens", env("PQODE_GLOBAL_BATCH", "1048576"),
        "--peak-lr", env("PQODE_LR", ""),
        "--lr-provenance", env("PQODE_LR_PROVENANCE", "unrecorded"),
        # 2026-10-24 (user, option C): no decay in the 4K stage; the anneal decays. Steps 0-5072 ran
        # with 0.2, which had not started decaying (decay would begin at 11,110), so nothing changes before here.
        # SFT2 (2026-12-01): PQODE_SCHEDULE=cosine PQODE_FINAL_LR_FRACTION=0.1 (advisor 3e-5 -> 3e-6).
        "--schedule", env("PQODE_SCHEDULE", "wsd"), "--decay-fraction", env("PQODE_DECAY_FRACTION", "0"),
        "--final-lr-fraction", env("PQODE_FINAL_LR_FRACTION", "0.0"),
        "--run-dir", str(DRIVE / "runs"), "--run-id", RUN_ID, "--resume", "latest",
        "--checkpoint-interval", env("PQODE_CKPT_STEPS", "500"),
        # A save is 6.8 GB / ~82 s (write + verify); every 1800 s it cost 6% of wall-clock (2026-10-22).
        "--checkpoint-interval-seconds", env("PQODE_CKPT_SECONDS", "3600"), "--keep-last", env("PQODE_KEEP_LAST", "2"),
        "--eval-every", env("PQODE_EVAL_EVERY", "500"), "--log-every", "10",
        "--max-session-seconds", env("PQODE_MAX_SECONDS", str(11 * 3600)),
        # The 32-layer model blows up early at >=2e-4 with a 30-step warmup (sweep 2026-10-02).
        "--warmup-steps", env("PQODE_WARMUP", "500"),
    ]
    mtp = float(env("PQODE_MTP_WEIGHT", "0.5"))  # 0.5 chosen by the 4070 MTP sweeps (2026-10-02)
    if mtp > 0:
        command += ["--mtp-depth", "1", "--mtp-loss-weight", str(mtp)]
    if env("PQODE_DOC_MASK") == "1":
        command.append("--doc-mask")
    if env("PQODE_ACT_CKPT") == "1":
        command.append("--activation-checkpointing")
    if env("PQODE_INIT_FROM"):
        command += ["--init-from", str(DRIVE / env("PQODE_INIT_FROM"))]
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
    # 35.4 of 40 GB in use with MTP: expandable segments avoid allocator retries from fragmentation.
    process = subprocess.Popen(command, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                               env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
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


def keep_final() -> None:
    """Copy the last step of the run (the end of the 4K stage, LR still at peak) to keep/.
    --keep-last prunes only checkpoints/, so keep/ survives later saves: it is the branch point
    for long context and the anneal (user, 2026-10-24)."""
    steps = int(env("PQODE_STEPS", str(DEFAULT_STEPS)))
    src = DRIVE / "runs" / RUN_ID / "checkpoints" / f"step_{steps:09d}"
    dst = DRIVE / "runs" / RUN_ID / "keep" / src.name
    if not src.is_dir() or dst.exists():
        return
    print(f"keep      copying {src.name} to keep/", flush=True)
    shutil.copytree(src, dst.with_name(".incomplete_" + src.name))
    dst.with_name(".incomplete_" + src.name).rename(dst)
    print(f"keep      {dst}", flush=True)


def watch() -> None:
    process = globals().get("PQODE_PROCESS")
    if process is None:
        raise SystemExit("no training process in this kernel; run PQODE_MODE=start first")
    report_every = float(env("PQODE_REPORT_SECONDS", "900"))
    last = 0.0
    gpu_misses = 0
    while process.poll() is None:
        time.sleep(30)
        # GPU watchdog: on 2026-10-02 a VM lost its GPU between runs and the next run crawled on the
        # CPU for 1.5 h while billing A100 rates. Two failed probes in a row: kill and release.
        probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        gpu_misses = gpu_misses + 1 if probe.returncode != 0 or "GPU" not in probe.stdout else 0
        if gpu_misses >= 2:
            print("GPU lost (nvidia-smi failed twice); stopping training and releasing the VM", flush=True)
            process.kill()
            break
        if time.time() - last >= report_every:
            last = time.time()
            mirror_log()
            print(tail(1), flush=True)
    mirror_log()
    print(tail(25), flush=True)
    print(f"training exited with code {process.returncode}", flush=True)
    if process.returncode == 0:
        keep_final()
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
