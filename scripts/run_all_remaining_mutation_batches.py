#!/usr/bin/env python3
"""Run all remaining mutation batches with 12 parallel workers (1200% CPU) across 16 cores."""

import os
import sys
import time
import subprocess
from datetime import datetime, timezone
from pathlib import Path

# Repos for tomorrow's run (DVC and Moto will be complete)
REPOS = [
    ("modin-project_modin", "pqode/coqtok-v7-mutation-modin:20260824"),
    ("Project-MONAI_MONAI", "pqode/coqtok-v7-mutation-monai:20260824"),
    ("pandas-dev_pandas", "pqode/coqtok-v7-mutation-pandas:20260824"),
]

def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def main():
    root = Path(__file__).resolve().parents[1]
    grouped_script = root / "scripts" / "run_coqtok_v7_mutation_grouped.py"
    
    print(f"[{now_str()}] Starting Full-v7 Mutation High-Performance Pipeline (12 WORKERS / 1200% CPU):")
    for r, img in REPOS:
        print(f"  - {r:25s} (Image: {img})")
    print("=" * 75, flush=True)

    total_start = time.monotonic()
    
    for idx, (repo, image) in enumerate(REPOS, start=1):
        print(f"\n[{now_str()}] [{idx}/{len(REPOS)}] Starting execution for repo: {repo} (12 workers) ...", flush=True)
        repo_start = time.monotonic()
        
        cmd = [
            sys.executable,
            str(grouped_script),
            "--repo", repo,
            "--image", image,
            "--workers", "12",
            "--groups-per-container", "20",
            "--timeout", "60",
            "--memory-mb", "1536",
        ]
        
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(root),
        )
        
        for line in proc.stdout:
            print(f"[{repo}] {line.strip()}", flush=True)
            
        proc.wait()
        elapsed = time.monotonic() - repo_start
        print(f"[{now_str()}] [{idx}/{len(REPOS)}] Finished {repo} in {elapsed/60:.1f} minutes (Exit code: {proc.returncode})", flush=True)
        
        if proc.returncode != 0:
            print(f"[ERROR] Batch for {repo} failed with code {proc.returncode}", flush=True)
            
    total_elapsed = time.monotonic() - total_start
    print(f"\n[{now_str()}] ALL REMAINING REPOSITORIES COMPLETE! Total elapsed: {total_elapsed/3600:.2f} hours.", flush=True)

if __name__ == "__main__":
    main()
