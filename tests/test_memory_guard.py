"""Short, CPU-only regression checks for the corrected memory guard.

Run:  python tests/test_memory_guard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from profiling.memory_guard import GIB, classify_memory  # noqa: E402


def gb(value: float) -> int:
    return round(value * GIB)


def main() -> int:
    physical = gb(11.99)
    cases = [
        ("A@8192 allocator beyond physical", "SPILL", gb(17.41), gb(18.10), gb(11.99), False),
        ("B@8192 allocator beyond physical", "SPILL", gb(15.52), gb(15.83), gb(11.99), False),
        ("B@4096 near-full residency only", "TIGHT", gb(9.45), gb(10.19), gb(11.99), False),
        ("C@8192 has capacity margin", "OK", gb(6.60), gb(8.12), gb(9.67), False),
        ("D@8192 research-safe default", "OK", gb(3.98), gb(4.68), gb(5.88), False),
        ("D@32768 capacity-tight", "TIGHT", gb(8.63), gb(9.96), gb(11.59), False),
        ("explicit paging evidence", "SPILL", gb(6.0), gb(7.0), gb(9.0), True),
    ]

    passed = 0
    for name, expected, allocated, reserved, device_used, paging in cases:
        actual = classify_memory(
            allocated, reserved, device_used, physical, paging_evidence=paging
        )
        ok = actual == expected
        passed += ok
        print(f"  {'PASS' if ok else 'FAIL':<5} {name:<40} {actual}")

    # The exact physical boundary is not an over-physical allocation.
    boundary = classify_memory(physical, physical, physical, physical)
    boundary_ok = boundary == "TIGHT"
    passed += boundary_ok
    print(f"  {'PASS' if boundary_ok else 'FAIL':<5} {'exact physical boundary is not spill':<40} {boundary}")

    total = len(cases) + 1
    print(f"\n  {passed}/{total} checks passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
