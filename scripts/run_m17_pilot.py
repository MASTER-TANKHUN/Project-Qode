"""M1.7 pilot control-plane entry point.

Defaults to metadata-only preflight.  No source adapter is permitted to access
the network unless the operator explicitly passes ``--allow-download``; the
current pre-pilot freeze intentionally refuses that flag while blockers remain.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.m17_pilot import (  # noqa: E402
    configure_process_caches,
    load_pilot_config,
    load_pilot_storage,
    preflight_pilot,
    run_local_dry_run,
)
from data_pipeline.m17_acquisition import validate_registry
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Safe M1.7 16GB measurement-pilot runner")
    parser.add_argument("--config", default="configs/m17_pilot_16gb.yaml")
    parser.add_argument("--runtime-config", default="configs/local/m17_pilot_windows.yaml")
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--download-dir", default=None)
    parser.add_argument("--max-raw-bytes", type=int, default=None)
    parser.add_argument("--source", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--keep-workdir", action="store_true")
    parser.add_argument("--report-dir", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-in-flight", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--progress-interval", type=float, default=1.0)
    parser.add_argument(
        "--profile-normalization", action="store_true",
        help=(
            "record per-profile normalization cost (TEXT/MATH/CODE) in the run's "
            "execution telemetry; operational only, does not change semantics, "
            "RunIdentity, or corpus identity"
        ),
    )
    parser.add_argument(
        "--acquisition-preflight", action="store_true",
        help="validate the reviewed acquisition registry without downloading payloads",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_pilot_config(args.config)
    storage = load_pilot_storage(args.runtime_config)
    configured_environment = configure_process_caches(storage)
    work_dir = Path(args.work_dir) if args.work_dir else storage.hot_work_dir
    cache_dir = Path(args.cache_dir) if args.cache_dir else storage.cache_dir
    download_dir = Path(args.download_dir) if args.download_dir else storage.download_dir
    report_dir = Path(args.report_dir) if args.report_dir else storage.report_dir
    runtime_storage = replace(
        storage,
        hot_work_dir=work_dir,
        cache_dir=cache_dir,
        download_dir=download_dir,
        report_dir=report_dir,
    )
    max_raw_bytes = args.max_raw_bytes or config.target_raw_bytes
    if args.dry_run and args.allow_download:
        raise SystemExit("--dry-run and --allow-download are mutually exclusive")

    known_sources = {source.id for source in config.sources}
    unknown = sorted(set(args.source) - known_sources)
    if unknown:
        raise SystemExit(f"unknown --source values: {', '.join(unknown)}")

    preflight = preflight_pilot(
        config,
        max_raw_bytes=max_raw_bytes,
        work_dir=work_dir,
        allow_download=args.allow_download,
        storage=runtime_storage,
        report_dir=report_dir,
        cache_dir=cache_dir,
        download_dir=download_dir,
    )
    preflight["configured_process_environment"] = configured_environment
    if args.source:
        preflight["selected_sources"] = sorted(args.source)
    print(json.dumps({"preflight": preflight}, indent=2, sort_keys=True))

    if args.dry_run:
        summary = run_local_dry_run(
            config,
            work_dir=work_dir,
            report_dir=report_dir,
            keep_workdir=args.keep_workdir,
            workers=args.workers,
            max_in_flight=args.max_in_flight,
            batch_size=args.batch_size,
            resume=args.resume,
            progress_interval=args.progress_interval,
            profile_normalization=args.profile_normalization,
        )
        print(json.dumps({"dry_run": summary}, indent=2, sort_keys=True))
        return 0 if summary["status"] == "PASS" else 1

    if args.acquisition_preflight or args.allow_download:
        registry_path = Path("configs/m17_pilot_acquisition_registry.yaml")
        if not registry_path.is_file():
            raise SystemExit(f"acquisition registry missing: {registry_path}")
        registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
        registry_result = validate_registry(config, registry, storage=runtime_storage)
        print(json.dumps({"acquisition_preflight": registry_result}, indent=2, sort_keys=True))
        if registry_result["status"] != "PASS":
            raise SystemExit(
                "real acquisition remains fail-closed: reviewed registry has unresolved mappings; "
                "no payload was downloaded"
            )
        if args.allow_download:
            print("acquisition registry preflight passed; no stage was selected, so no payload was downloaded")
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
