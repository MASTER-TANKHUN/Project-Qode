"""Generic stage runner: a deterministic plan turned into canonical records.

One path, taken by every allocation regardless of source:

    deterministic stage plan
    -> eligibility (frozen contract, implemented reader, physical envelope)
    -> acquire_*()
    -> verify payload identity / hash / licence
    -> payload reader family
    -> source_read_contract
    -> canonical M17Record
    -> existing M1.7 pipeline

Nothing here knows anything about a particular corpus.  Which field is the
document, what one record is, which split is in scope — all of that arrives
from the allocation's frozen contract, so adding a source is a review, not a
patch to this file.

The runner is also the place where acquisition capability and reader capability
finally meet, which is why the admissibility check lives here and is an
assertion rather than a warning: a stage that opens the network without being
admissible is the exact failure this whole layer exists to prevent.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping

from data_pipeline.m17_adapters import record_from_mapping
from data_pipeline.m17_envelope import StageCeilings
from data_pipeline.m17_read_contract import ReadContract, apply_contract
from data_pipeline.m17_readers import IMPLEMENTED_FAMILIES, iter_rows
from data_pipeline.schema_v2 import M17Record

STAGE_RUNNER_VERSION = "m17-stage-runner-v1"


class StageNotAdmissible(PermissionError):
    """Raised before any acquisition when the stage may not open the network."""


class OutOfDeclaredOrder(RuntimeError):
    """An allocation asked to admit content outside the frozen allocation order."""


@dataclass
class ContentAdmissionLedger:
    """Canonical content is admitted once, however many allocations reference it.

    Composite resolution establishes that five allocations naming one repository
    pay for it once.  That is a statement about acquisition.  It leaves a second
    question open, and the answer is not implied by the first: if two allocations
    both extract the same ``README.md``, the corpus now contains that text twice
    and a model would see it twice.  Physical reuse is not permission to
    duplicate training content.

    So provenance is kept in full -- every allocation that referenced the content
    is recorded -- and the canonical content itself is admitted to the corpus
    once.  Not deduplicated afterwards: never admitted twice in the first place,
    because the second copy would already have been charged against a budget.

    The award is deterministic by construction.  "Whichever allocation reached it
    first" would make corpus composition depend on execution order, so this
    ledger is given the frozen allocation order up front and refuses to admit
    for an allocation out of that order.  A rerun of the same plan therefore
    awards the same content to the same allocation, which is what makes the
    stage reproducible rather than merely repeatable.
    """

    allocation_order: tuple[str, ...]
    #: content identity -> the allocation that admitted it
    awarded_to: dict[str, str] = field(default_factory=dict)
    #: content identity -> every allocation that referenced it, in order
    referenced_by: dict[str, list[str]] = field(default_factory=dict)
    duplicates_suppressed: dict[str, int] = field(default_factory=dict)
    _position: int = 0

    def content_identity(self, content: str, *, source_revision: str) -> str:
        """Canonical-content identity: the bytes, bound to the revision they came from.

        The revision is part of the identity because the same text at two
        revisions of a source is two facts about that source, and collapsing
        them would silently drop one.  It is *not* bound to the allocation:
        that is exactly the axis this ledger deduplicates across.
        """

        import hashlib

        digest = hashlib.sha256()
        digest.update(source_revision.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content.encode("utf-8"))
        return digest.hexdigest()

    def begin(self, allocation_id: str) -> None:
        """Declare that this allocation is now reading, in the frozen order."""

        if allocation_id not in self.allocation_order:
            raise OutOfDeclaredOrder(
                f"{allocation_id} is not in the frozen allocation order for this stage")
        index = self.allocation_order.index(allocation_id)
        if index < self._position:
            raise OutOfDeclaredOrder(
                f"{allocation_id} runs at position {index} but the stage has already reached "
                f"{self._position}; admitting content out of the declared order would make the "
                "corpus depend on execution order")
        self._position = index

    def admit(self, identity: str, *, allocation_id: str) -> bool:
        """Record the reference, and answer whether this copy enters the corpus."""

        self.referenced_by.setdefault(identity, []).append(allocation_id)
        owner = self.awarded_to.get(identity)
        if owner is None:
            self.awarded_to[identity] = allocation_id
            return True
        self.duplicates_suppressed[allocation_id] = (
            self.duplicates_suppressed.get(allocation_id, 0) + 1)
        return False

    def release(self, identity: str, *, allocation_id: str) -> None:
        """Undo a claim for a record that never reached the corpus.

        The budget stop happens after the duplicate check -- deliberately, so a
        duplicate cannot consume budget -- which leaves a window where content
        has been awarded to an allocation that then stopped before emitting it.
        Left standing, that award would make the ledger disagree with the run:
        content counted as admitted that no record carries.
        """

        if self.awarded_to.get(identity) == allocation_id:
            del self.awarded_to[identity]
        references = self.referenced_by.get(identity)
        if references and references[-1] == allocation_id:
            references.pop()
            if not references:
                del self.referenced_by[identity]

    def to_dict(self) -> dict[str, Any]:
        shared = {identity: ids for identity, ids in self.referenced_by.items() if len(ids) > 1}
        return {
            "allocation_order": list(self.allocation_order),
            "canonical_contents_admitted": len(self.awarded_to),
            "content_references": sum(len(ids) for ids in self.referenced_by.values()),
            "duplicates_suppressed": dict(sorted(self.duplicates_suppressed.items())),
            "shared_content": {identity: sorted(set(ids)) for identity, ids in sorted(shared.items())},
            "awarded_to": dict(sorted(self.awarded_to.items())),
        }


class SourceFailure(RuntimeError):
    """A source could not be acquired or read. Reported, never substituted."""


@dataclass
class AllocationLedger:
    """Every ledger the stage promised to report, per allocation."""

    allocation_id: str
    logical_selected_bytes: int = 0
    network_transfer_bytes: int = 0
    existing_local_input_bytes: int = 0
    new_materialized_bytes: int = 0
    temp_working_bytes: int = 0
    admitted_corpus_bytes: int = 0
    rows_read: int = 0
    rows_ignored_by_contract: int = 0
    #: Records the contract accepted but the corpus already holds, under the
    #: same content identity from an earlier allocation in the frozen order.
    duplicate_content_suppressed: int = 0
    records_emitted: int = 0
    containers_read: list[str] = field(default_factory=list)
    payload_identities: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    retries: int = 0
    wall_seconds: float = 0.0
    stopped_at_budget: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in (
            "allocation_id", "logical_selected_bytes", "network_transfer_bytes",
            "existing_local_input_bytes", "new_materialized_bytes", "temp_working_bytes",
            "admitted_corpus_bytes", "rows_read", "rows_ignored_by_contract",
            "duplicate_content_suppressed", "records_emitted", "containers_read", "payload_identities", "failures",
            "retries", "wall_seconds", "stopped_at_budget")}


def require_admissible(*, network_enabled: bool, admissible: bool, evidence: Mapping[str, Any]) -> None:
    """Halt before the first acquisition call, not after it.

    A CLI warning would be printed after the decision to run had already been
    made.  This raises, so the failure happens while nothing has been fetched.
    """

    if network_enabled and not admissible:
        unmet = [name for name, value in sorted(evidence.items()) if not value]
        raise StageNotAdmissible(
            "refusing to open the network: 100MB_STAGE_ADMISSIBLE is NO"
            + (f" (unmet: {', '.join(unmet)})" if unmet else "")
            + "; every readiness line must pass on the same commit that runs the stage"
        )


def verify_payload_identity(acquired: Mapping[str, Any], *, expected_sha256: str | None,
                            allocation_id: str) -> str | None:
    """Bind acquired bytes to the frozen identity, or refuse to read them.

    An adapter producing bytes from a source that does not match the pinned
    identity is a stop condition, not a warning to carry into the ledger.
    """

    observed = acquired.get("evidence_sha256") or acquired.get("payload_sha256")
    if expected_sha256 and observed and observed != expected_sha256:
        raise SourceFailure(
            f"{allocation_id}: acquired payload identity {observed} does not match the "
            f"frozen identity {expected_sha256}; refusing to admit these bytes"
        )
    return observed


def read_allocation(
    *, allocation_id: str, contract: ReadContract, containers: list[Path],
    source: Mapping[str, Any], admitted_budget_bytes: int, ledger: AllocationLedger,
    container_ids: Mapping[str, str] | None = None,
    content_admission: ContentAdmissionLedger | None = None,
) -> Iterator[M17Record]:
    """Turn acquired containers into canonical records under a frozen contract.

    Ingest stops at the admitted budget.  That bounds what the corpus receives
    and nothing else: whatever the adapter transferred has already been spent by
    the time the first row appears here, which is why eligibility was decided
    upstream on the physical envelope rather than on this stop.
    """

    contract.require_usable()
    container_ids = dict(container_ids or {})
    family = contract.reader_family
    if family not in IMPLEMENTED_FAMILIES:
        raise SourceFailure(f"{allocation_id}: no payload reader for family {family}")

    for container in containers:
        ledger.containers_read.append(str(container))
        # The origin is named by the manifest's unit key, not by wherever the
        # bytes happened to land, so record identity is the same on any machine
        # and the same whether the container arrived whole or as a prefix.
        for origin, row in iter_rows(family, container, container_id=container_ids.get(str(container))):
            ledger.rows_read += 1
            projected = apply_contract(contract, origin=origin, row=row,
                                       source_revision=str(source.get("immutable_revision") or ""))
            if projected is None:
                ledger.rows_ignored_by_contract += 1
                continue
            record = record_from_mapping(
                projected,
                source_dataset=str(source.get("source_dataset") or allocation_id),
                source_family=str(source.get("source_family") or "unknown"),
                source_revision=str(source.get("immutable_revision") or "unknown"),
            )
            # Suppression comes before the budget check, not after: a duplicate
            # that consumed budget would have displaced a record the corpus does
            # not already hold.
            if content_admission is not None:
                identity = content_admission.content_identity(
                    record.content or "",
                    source_revision=str(source.get("immutable_revision") or "unknown"))
                if not content_admission.admit(identity, allocation_id=allocation_id):
                    ledger.duplicate_content_suppressed += 1
                    continue

            size = len((record.content or "").encode("utf-8"))
            if ledger.admitted_corpus_bytes + size > admitted_budget_bytes:
                ledger.stopped_at_budget = True
                if content_admission is not None:
                    content_admission.release(identity, allocation_id=allocation_id)
                return
            ledger.admitted_corpus_bytes += size
            ledger.records_emitted += 1
            yield record


def run_allocation(
    *, allocation_id: str, source: Mapping[str, Any], contract: ReadContract,
    acquire, acquire_kwargs: Mapping[str, Any], plan: Mapping[str, Any],
    expected_sha256: str | None, admitted_budget_bytes: int,
) -> tuple[AllocationLedger, list[M17Record]]:
    """Acquire, verify, read, and record one allocation, or fail closed.

    A source that cannot be acquired is reported as a source failure and left
    out of the stage.  It is never replaced by a different corpus: substituting
    one would change the recipe while the report still claimed the original.
    """

    ledger = AllocationLedger(allocation_id=allocation_id)
    ledger.logical_selected_bytes = int(plan.get("selected_bytes") or 0)
    started = time.monotonic()
    try:
        acquired = acquire(source, **acquire_kwargs)
        identity = verify_payload_identity(acquired, expected_sha256=expected_sha256,
                                           allocation_id=allocation_id)
        if identity:
            ledger.payload_identities.append(identity)

        containers: list[Path] = []
        for row in acquired.get("downloaded") or []:
            containers.append(Path(row["path"]))
            ledger.network_transfer_bytes += int(row.get("bytes") or 0)
            ledger.new_materialized_bytes += int(row.get("bytes") or 0)
        if acquired.get("path"):
            target = Path(acquired["path"])
            containers.append(target)
            # Already resident: no transfer, and no new bytes on disk.
            ledger.existing_local_input_bytes += target.stat().st_size if target.is_file() else 0
        if acquired.get("checkout"):
            containers.append(Path(acquired["checkout"]))

        records = list(read_allocation(
            allocation_id=allocation_id, contract=contract, containers=containers,
            source=source, admitted_budget_bytes=admitted_budget_bytes, ledger=ledger))
    except (SourceFailure, OSError, ValueError, PermissionError) as exc:
        ledger.failures.append(f"{type(exc).__name__}: {exc}")
        records = []
    ledger.wall_seconds = time.monotonic() - started
    return ledger, records


def stage_totals(ledgers: list[AllocationLedger]) -> dict[str, Any]:
    """Roll the per-allocation ledgers up without merging distinct ledgers."""

    def total(name: str) -> int:
        return sum(int(getattr(row, name)) for row in ledgers)

    return {
        "stage_runner_version": STAGE_RUNNER_VERSION,
        "allocations_run": len(ledgers),
        "allocations_failed": sorted(row.allocation_id for row in ledgers if row.failures),
        "logical_selected_bytes": total("logical_selected_bytes"),
        "network_transfer_bytes": total("network_transfer_bytes"),
        "existing_local_input_bytes": total("existing_local_input_bytes"),
        "new_materialized_bytes": total("new_materialized_bytes"),
        "admitted_corpus_bytes": total("admitted_corpus_bytes"),
        "rows_read": total("rows_read"),
        "rows_ignored_by_contract": total("rows_ignored_by_contract"),
        "records_emitted": total("records_emitted"),
        "allocations_stopped_at_budget": sorted(
            row.allocation_id for row in ledgers if row.stopped_at_budget),
        "source_failures": {row.allocation_id: row.failures for row in ledgers if row.failures},
    }


__all__ = [
    "STAGE_RUNNER_VERSION", "AllocationLedger", "SourceFailure", "StageNotAdmissible",
    "read_allocation", "require_admissible", "run_allocation", "stage_totals",
    "verify_payload_identity",
]
