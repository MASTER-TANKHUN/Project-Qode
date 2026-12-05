"""Data-consumption trace — the evidence a resumed run is the same run.

On CUDA we do not expect bitwise-identical weights, so comparing a resumed run
against an uninterrupted control cannot be done on the weights. What *can* be
compared exactly is everything the run consumed and every schedule input it saw:

    global_step, tokens_seen, epoch, shard_id, row_id, offset,
    the identities of the next N sequences, LR, optimizer step

Those are logical, not numerical, so they must match exactly regardless of
reduction order. A rolling hash over them gives a single value to compare:

    CONTROL TRACE HASH == RESUMED TRACE HASH   over the same step range

That is the honest form of the claim. It proves the *logical* training
trajectory -- data stream, schedule, accumulation boundaries -- is identical,
while leaving the numerical trajectory stated separately as continuity rather
than bitwise equality.

Built for the M2 training-pipeline integration gate (real corpus, real shards,
40M control vs interrupted+resumed). It is deliberately cheap enough to leave on
during a long run: one small dict and one hash update per optimizer step.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence


def sequence_identities(loader: Any, count: int) -> list[dict[str, Any]]:
    """Identities of the next `count` sequences, without consuming them.

    Reads the permutation directly rather than pulling batches, so tracing does
    not perturb the very cursor it is describing.
    """
    out: list[dict[str, Any]] = []
    epoch = loader.epoch
    offset = loader.offset_in_epoch
    per_epoch = loader.sequences_per_epoch
    for i in range(count):
        pos = offset + i
        e = epoch + pos // per_epoch
        p = pos % per_epoch
        flat = int(loader._permutation(e)[p])
        resolved = loader.resolve(flat)
        out.append(
            {
                "epoch": e,
                "offset": p,
                "flat": flat,
                "shard_id": resolved["shard_id"],
                "row": resolved["index_within_shard"],
            }
        )
    return out


def trace_record(
    *,
    step: int,
    loader: Any,
    tokens_seen: int,
    supervised_tokens: int,
    lr: float,
    optimizer_step: int,
    micro_step_in_cycle: int,
    lookahead: int = 8,
) -> dict[str, Any]:
    """One step's logical fingerprint."""
    cursor = loader.cursor()
    upcoming = sequence_identities(loader, lookahead)
    return {
        "step": step,
        "tokens_seen": tokens_seen,
        "supervised_tokens": supervised_tokens,
        "epoch": cursor["epoch"],
        "offset_in_epoch": cursor["offset_in_epoch"],
        "sequences_consumed": cursor["sequences_consumed"],
        "shard_id": cursor.get("shard_id"),
        "row_id": cursor.get("index_within_shard"),
        "micro_step_in_cycle": micro_step_in_cycle,
        "optimizer_step": optimizer_step,
        # LR is rounded to 12 significant digits: it is computed in float and a
        # last-bit difference in an otherwise identical schedule would break the
        # hash for no reason worth reporting.
        "lr": float(f"{lr:.12e}"),
        "next_sequences": upcoming,
        "next_sequences_sha256": hashlib.sha256(
            json.dumps(upcoming, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }


@dataclass
class DataConsumptionTrace:
    """Rolling hash over per-step records, plus the records themselves.

    The rolling hash chains: each record's digest folds in the previous one, so
    a trace that agrees at the end agrees at every step -- a set-hash would not
    catch two steps swapped.
    """

    lookahead: int = 8
    keep_records: int = 2000
    rolling_sha256: str = "0" * 64
    n_records: int = 0
    first_step: int | None = None
    last_step: int | None = None
    records: list[dict[str, Any]] = field(default_factory=list)
    #: step -> chained hash at that step, so two traces can be compared over an
    #: overlapping range rather than only end-to-end.
    checkpoints: dict[int, str] = field(default_factory=dict)

    def record(self, entry: dict[str, Any]) -> str:
        blob = json.dumps(entry, sort_keys=True, separators=(",", ":"))
        self.rolling_sha256 = hashlib.sha256(
            (self.rolling_sha256 + blob).encode("utf-8")
        ).hexdigest()
        self.n_records += 1
        if self.first_step is None:
            self.first_step = entry["step"]
        self.last_step = entry["step"]
        self.checkpoints[entry["step"]] = self.rolling_sha256
        self.records.append(entry)
        if len(self.records) > self.keep_records:
            del self.records[: len(self.records) - self.keep_records]
        return self.rolling_sha256

    def hash_at(self, step: int) -> str | None:
        return self.checkpoints.get(step)

    def compare(self, other: "DataConsumptionTrace") -> dict[str, Any]:
        """Compare two traces over the steps they share.

        Reports the first divergent step rather than just a boolean, because
        "the hashes differ" does not say whether the run diverged immediately
        on resume or drifted later, and those have different causes.
        """
        shared = sorted(set(self.checkpoints) & set(other.checkpoints))
        if not shared:
            return {"comparable": False, "reason": "no overlapping steps"}

        first_divergence = None
        for step in shared:
            if self.checkpoints[step] != other.checkpoints[step]:
                first_divergence = step
                break

        return {
            "comparable": True,
            "shared_steps": len(shared),
            "range": (shared[0], shared[-1]),
            "identical": first_divergence is None,
            "first_divergent_step": first_divergence,
            "self_hash": self.checkpoints[shared[-1]],
            "other_hash": other.checkpoints[shared[-1]],
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "lookahead": self.lookahead,
            "rolling_sha256": self.rolling_sha256,
            "n_records": self.n_records,
            "first_step": self.first_step,
            "last_step": self.last_step,
            "checkpoints": self.checkpoints,
            "records": self.records[-self.keep_records :],
        }

    @staticmethod
    def from_state_dict(state: dict[str, Any]) -> "DataConsumptionTrace":
        t = DataConsumptionTrace(lookahead=state.get("lookahead", 8))
        t.rolling_sha256 = state.get("rolling_sha256", "0" * 64)
        t.n_records = state.get("n_records", 0)
        t.first_step = state.get("first_step")
        t.last_step = state.get("last_step")
        # JSON round-trips dict keys as strings.
        t.checkpoints = {int(k): v for k, v in state.get("checkpoints", {}).items()}
        t.records = state.get("records", [])
        return t

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.state_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        return path

    @staticmethod
    def read(path: str | Path) -> "DataConsumptionTrace":
        return DataConsumptionTrace.from_state_dict(
            json.loads(Path(path).read_text(encoding="utf-8"))
        )


def format_comparison(result: dict[str, Any]) -> str:
    if not result.get("comparable"):
        return f"DATA TRACE COMPARISON: NOT COMPARABLE ({result.get('reason')})"
    lo, hi = result["range"]
    verdict = "IDENTICAL" if result["identical"] else "DIVERGED"
    lines = [
        f"DATA TRACE COMPARISON: {verdict}",
        f"  shared steps:   {result['shared_steps']} (steps {lo}..{hi})",
        f"  control hash:   {result['self_hash'][:16]}",
        f"  resumed hash:   {result['other_hash'][:16]}",
    ]
    if not result["identical"]:
        lines.append(f"  first divergence at step {result['first_divergent_step']}")
    return "\n".join(lines)
