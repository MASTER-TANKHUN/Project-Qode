"""Profile the M1.7 dry-run path to establish a baseline."""

import time
import cProfile
import pstats
import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.m17_pilot import run_local_dry_run, load_pilot_config


def main():
    config = load_pilot_config("configs/m17_pilot_16gb.yaml")

    work = Path(tempfile.mkdtemp(prefix="m17_profile_"))
    report = Path(tempfile.mkdtemp(prefix="m17_report_"))

    pr = cProfile.Profile()
    pr.enable()
    t0 = time.perf_counter()

    summary = run_local_dry_run(
        config,
        work_dir=work,
        report_dir=report,
        keep_workdir=True,
    )

    t1 = time.perf_counter()
    pr.disable()

    status = summary["status"]
    print(f"\nDry run wall time: {t1 - t0:.3f}s")
    print(f"Status: {status}")
    print()

    # Print top functions by cumulative time
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(40)
    print(s.getvalue())

    # Print top functions by total (self) time
    s2 = io.StringIO()
    ps2 = pstats.Stats(pr, stream=s2).sort_stats("tottime")
    ps2.print_stats(30)
    print("=== BY SELF TIME ===")
    print(s2.getvalue())


if __name__ == "__main__":
    main()
