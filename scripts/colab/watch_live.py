#!/usr/bin/env python3
"""Safe read-only real-time watcher for Colab training.

Pressing Ctrl+C or closing this terminal will NEVER stop the training VM.
It only polls the remote log and displays new lines as they appear.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path

SESSION = sys.argv[1] if len(sys.argv) > 1 else "p676m"
REMOTE_LOG = "/content/pqode_train.log"
POLL_INTERVAL = 5.0  # seconds

print(f"=== Watching Colab session '{SESSION}' (Read-Only) ===", flush=True)
print("Safe to press Ctrl+C or close this window anytime (VM will NOT stop).\n", flush=True)

last_lines_seen = 0
last_err_shown = False
tmp_dir = Path(tempfile.gettempdir())
local_tmp = tmp_dir / f"colab_watch_{SESSION}.log"

try:
    while True:
        local_tmp.unlink(missing_ok=True)
        cmd = ["colab", "download", "-s", SESSION, REMOTE_LOG, str(local_tmp)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and local_tmp.is_file():
            last_err_shown = False
            try:
                lines = local_tmp.read_text(encoding="utf-8", errors="replace").splitlines()
                if len(lines) < last_lines_seen:
                    # Log file was reset (new session started)
                    last_lines_seen = 0
                if len(lines) > last_lines_seen:
                    if last_lines_seen == 0:
                        start_idx = max(0, len(lines) - 15)
                    else:
                        start_idx = last_lines_seen
                    for line in lines[start_idx:]:
                        print(line, flush=True)
                    last_lines_seen = len(lines)
            except Exception as exc:
                print(f"[watch] read error: {exc}", flush=True)
        else:
            if not last_err_shown:
                err_msg = (res.stderr or res.stdout or "").strip().splitlines()
                detail = err_msg[-1] if err_msg else "session or log file not ready"
                ts = time.strftime("%H:%M:%S")
                print(f"[{ts}] Waiting for '{SESSION}' ({detail})...", flush=True)
                last_err_shown = True
        time.sleep(POLL_INTERVAL)
except KeyboardInterrupt:
    print("\n[Watcher stopped. Training VM continues running untouched.]", flush=True)
    sys.exit(0)
