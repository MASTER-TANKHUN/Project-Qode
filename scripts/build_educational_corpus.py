"""CLI for the PQode manifest-first educational corpus pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# A script launched by path gets ``scripts/`` as sys.path[0], not the repo
# root. Keep the CLI runnable exactly as documented without requiring a wheel.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from educational_corpus.manifest import build_master_manifest
from educational_corpus.pipeline import download_approved, process_snapshots


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = Path(r"C:\Users\OS\Downloads\deep-research-report(1).md")
DEFAULT_ROOT = Path(r"D:\PQode\educational_corpus")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    manifest = sub.add_parser("manifest", help="parse discovery report and emit source manifests")
    manifest.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    manifest.add_argument("--policy", type=Path, default=ROOT / "configs/educational_source_policy.json")
    manifest.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    download = sub.add_parser("download", help="download only APPROVED manifest rows")
    download.add_argument("--manifest", type=Path)
    download.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    process = sub.add_parser("process", help="extract, clean, dedup and emit dataset")
    process.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    process.add_argument("--deny-registry", type=Path, default=ROOT / "configs/educational_deny_registry.json")
    process.add_argument("--max-tokens", type=int, default=20_000_000)
    args = parser.parse_args()
    if args.command == "manifest":
        result = build_master_manifest(args.report, args.policy, args.output_root)
    elif args.command == "download":
        manifest_path = args.manifest or (args.output_root / "sources/source_manifest.jsonl")
        result = download_approved(manifest_path, args.output_root)
    else:
        result = process_snapshots(args.output_root, args.deny_registry, max_tokens=args.max_tokens)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
