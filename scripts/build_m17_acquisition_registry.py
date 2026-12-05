#!/usr/bin/env python3
"""Generate the acquisition registry from the authoritative pilot config."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_pipeline.m17_acquisition import build_registry
from data_pipeline.m17_pilot import load_pilot_config


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m17_pilot_16gb.yaml")
    parser.add_argument("--output", default="configs/m17_pilot_acquisition_registry.yaml")
    args = parser.parse_args()
    payload = build_registry(load_pilot_config(ROOT / args.config))
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n")
    print(json.dumps({"output": str(output), "allocations": len(payload["allocations"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
