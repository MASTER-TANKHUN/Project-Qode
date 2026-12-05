"""Where is a running eval_progress.py? Reads its stack with py-spy (no pause, no restart).

The current problem (``row``) is matched against the same full-code subset the eval uses, which
gives the position i/N, plus ``passed`` so far.

    python scripts/eval_where.py            # finds the eval_progress.py process itself
    python scripts/eval_where.py --pid 36624
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.progress_suite import (  # noqa: E402
    fixed_subset, load_humaneval_plus, load_livecodebench_easy, load_mbpp_plus,
)

#: scoring frame -> (loader, field that identifies a problem)
FRAMES = {
    "score_humaneval_plus": (load_humaneval_plus, "task_id"),
    "score_mbpp_plus": (load_mbpp_plus, "task_id"),
    "score_livecodebench": (load_livecodebench_easy, "question_title"),
}


def find_pid() -> int:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*eval_progress.py*'"
         " -and $_.Name -like 'python*' }).ProcessId"],
        capture_output=True, text=True).stdout.split()
    if not out:
        sys.exit("no running eval_progress.py found")
    return int(out[0])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int)
    args = ap.parse_args()
    pid = args.pid or find_pid()

    dump = subprocess.run(["py-spy", "dump", "--pid", str(pid), "--locals", "--json"],
                          capture_output=True, text=True, encoding="utf-8")
    if dump.returncode != 0:
        sys.exit(dump.stderr.strip() or "py-spy failed")
    frames = [f for thread in json.loads(dump.stdout) for f in thread["frames"]]
    names = [f["name"] for f in frames]
    label = next((f for f in frames if f["name"] == "score"), None)
    print(f"pid {pid}, stack: {' <- '.join(names[:6])}")

    frame = next((f for f in frames if f["name"] in FRAMES), None)
    if frame is None:
        section = "bpb" if "bits_per_byte" in names else "multiple choice (bugspot)" \
            if "score_multiple_choice" in names else "loading / between sections"
        print(f"section: {section}")
        return 0

    local = {v["name"]: v.get("repr", "") for v in frame.get("locals") or []}
    loader, key = FRAMES[frame["name"]]
    match = re.search(rf'"{key}": "((?:[^"\\]|\\.)*)"', local.get("row", ""))
    rows = fixed_subset(loader(), 10_000)          # --code-full uses every problem
    passed = local.get("passed", "?")
    if not match:
        print(f"section: {frame['name'][6:]}, passed {passed}, current problem not readable")
        return 0
    wanted = json.loads(f'"{match.group(1)}"')
    index = next((i for i, r in enumerate(rows, 1) if r[key] == wanted), None)
    print(f"section: {frame['name'][6:]}  problem {index}/{len(rows)}  ({wanted})  passed so far {passed}")
    if label:
        print("checkpoint:", next((v.get("repr") for v in label.get("locals") or []
                                   if v["name"] == "label"), "?"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
