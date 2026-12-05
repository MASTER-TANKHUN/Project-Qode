#!/usr/bin/env python3
"""Run the no-payload M1.7 acquisition control-plane preflight."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import yaml
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_pipeline.m17_acquisition import validate_registry
from data_pipeline.m17_pilot import load_pilot_config, load_pilot_storage, preflight_pilot


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m17_pilot_16gb.yaml")
    parser.add_argument("--runtime-config", default="configs/local/m17_pilot_windows.yaml")
    parser.add_argument("--registry", default="configs/m17_pilot_acquisition_registry.yaml")
    parser.add_argument("--output", default="results/m17_acquisition_preflight.json")
    parser.add_argument("--allow-download", action="store_true", help="intent only; this command never downloads")
    args = parser.parse_args()
    config = load_pilot_config(ROOT / args.config)
    storage = load_pilot_storage(ROOT / args.runtime_config)
    registry = yaml.safe_load((ROOT / args.registry).read_text(encoding="utf-8"))
    registry_bytes = (ROOT / args.registry).read_bytes()
    result = validate_registry(config, registry, storage=storage)
    control = preflight_pilot(config, max_raw_bytes=config.target_raw_bytes,
                              work_dir=storage.hot_work_dir, allow_download=False,
                              storage=storage)
    result["freeze_preflight"] = control
    result["download_requested"] = bool(args.allow_download)
    result["network_bytes"] = 0
    result["payload_downloaded"] = False
    result["registry_sha256"] = hashlib.sha256(registry_bytes).hexdigest()
    output = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "PASS" and control["ready_for_real_acquisition"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
