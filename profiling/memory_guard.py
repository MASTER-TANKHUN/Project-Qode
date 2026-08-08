"""Three-state CUDA memory classification for PQode benchmarks.

The classifier intentionally does not accept throughput.  A slow run can have
many causes, and near-full WDDM residency can still be a valid, full-speed run.
SPILL therefore requires allocator-over-physical or explicit paging evidence;
device residency is retained only as a capacity-pressure signal.
"""

from __future__ import annotations

from typing import Literal


MemoryStatus = Literal["OK", "TIGHT", "SPILL"]

GIB = 1024**3
TIGHT_TORCH_FRACTION = 0.90
TIGHT_DEVICE_FRACTION = 0.95


def classify_memory(
    allocated_bytes: int,
    reserved_bytes: int,
    device_used_bytes: int,
    physical_vram_bytes: int,
    *,
    paging_evidence: bool = False,
) -> MemoryStatus:
    """Classify a completed measurement as OK, TIGHT, or SPILL.

    SPILL is positive-evidence only: torch allocated/reserved more logical
    memory than physical VRAM, or an external monitor explicitly observed
    paging.  Near-full ``device_used`` is never sufficient for SPILL.

    TIGHT means the run stayed within physical VRAM but either torch consumed
    at least 90% of it or the driver reports at least 95% residency.  Its timing
    remains valid, but it is not eligible as a research-safe default.
    """
    values = (allocated_bytes, reserved_bytes, device_used_bytes, physical_vram_bytes)
    if any(not isinstance(value, int) for value in values):
        raise TypeError("memory counters must be integer bytes")
    if physical_vram_bytes <= 0:
        raise ValueError("physical_vram_bytes must be positive")
    if any(value < 0 for value in values[:-1]):
        raise ValueError("memory counters cannot be negative")

    worst_torch = max(allocated_bytes, reserved_bytes)
    if paging_evidence or worst_torch > physical_vram_bytes:
        return "SPILL"
    if (
        worst_torch >= TIGHT_TORCH_FRACTION * physical_vram_bytes
        or device_used_bytes >= TIGHT_DEVICE_FRACTION * physical_vram_bytes
    ):
        return "TIGHT"
    return "OK"


def status_note(
    status: MemoryStatus,
    allocated_bytes: int,
    reserved_bytes: int,
    device_used_bytes: int,
    physical_vram_bytes: int,
) -> str:
    """Human-readable reason using the same counters as ``classify_memory``."""
    allocated = allocated_bytes / GIB
    reserved = reserved_bytes / GIB
    device_used = device_used_bytes / GIB
    physical = physical_vram_bytes / GIB
    if status == "SPILL":
        return (
            f"timing invalid -- positive spill evidence: alloc {allocated:.2f}, "
            f"reserved {reserved:.2f}, device {device_used:.2f}, physical "
            f"{physical:.2f} GB"
        )
    if status == "TIGHT":
        return (
            f"valid timing but capacity-tight: alloc {allocated:.2f}, reserved "
            f"{reserved:.2f}, device {device_used:.2f}/{physical:.2f} GB"
        )
    return (
        f"valid timing with capacity margin: alloc {allocated:.2f}, reserved "
        f"{reserved:.2f}, device {device_used:.2f}/{physical:.2f} GB"
    )
