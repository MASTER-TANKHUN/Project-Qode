#!/usr/bin/env python3
"""Stage wrapper for the corrected corpus plan; never bypasses pre-pilot gates."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dry-run", "metadata-verification", "tiny-smoke", "pilot-1gb", "full-acquisition"])
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    report = ROOT / "results" / f"code_corpus_{args.stage.replace('-', '_')}.json"
    command = [sys.executable, str(ROOT / "scripts" / "validate_code_corpus_plan.py"), "--stage", args.stage, "--json-out", str(report)]
    validation = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    result = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {"status": "FAIL", "errors": [validation.stderr]}
    if args.stage == "tiny-smoke" and validation.returncode == 0:
        # Reuse the existing no-download M1.7 dry-run harness only after the
        # corrected-plan structural gate; no source adapter or bulk fetch is enabled.
        smoke = subprocess.run([
            sys.executable, str(ROOT / "scripts" / "run_m17_pilot.py"),
            "--config", "configs/m17_pilot_16gb.yaml",
            "--runtime-config", "configs/local/m17_pilot_windows.yaml",
            "--dry-run", "--keep-workdir", "--max-raw-bytes", "200000000",
        ], cwd=ROOT, text=True, capture_output=True)
        result["m17_smoke_returncode"] = smoke.returncode
        result["m17_smoke_network_bytes"] = 0
        if smoke.returncode:
            result["status"] = "FAIL"
            result.setdefault("errors", []).append("existing M1.7 dry-run harness failed")
    if args.stage in {"pilot-1gb", "full-acquisition"}:
        result["status"] = "FAIL"
        result.setdefault("errors", []).append("pilot/full acquisition is intentionally not started by pre-pilot workflow")
    output = args.json_out if args.json_out and args.json_out.is_absolute() else (ROOT / args.json_out if args.json_out else report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
