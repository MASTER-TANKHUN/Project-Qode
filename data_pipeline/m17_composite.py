"""Composite allocations: one physical component, many logical allocations.

Five of this recipe's seven composites resolve to the *same six* pinned
repositories, and two more resolve to overlapping Common Pile datasets.  Read
naively that is thirty component acquisitions for six artifacts, and a stage
report that charges the corpus five times for bytes it moved once.

So a composite is resolved rather than acquired.  It owns no payload and no
reader: what it owns is a list of pinned components and a role it reads them in.
Two things follow, and keeping them apart is the whole design:

    physical identity     what was fetched, hashed, and paid for -- per artifact
    allocation identity   which allocation asked for it, and as what -- per use

Deduplicating the first must not collapse the second.  ``repo_docs`` and
``repo_tests`` both read ``rust-lang/rust@153ecc4``; the stage pays for that
checkout once and still emits two distinct provenance contexts, because a
documentation record and a test record are different corpus facts about the same
bytes.  A dedup that lost the second would produce a corpus whose provenance
says a record came from "the shared component", which is not a source anyone can
cite.

Component identity is the *pinned* revision, never a local path: a repository
plus commit, a dataset plus revision plus file-manifest hash.  Two machines with
different cache layouts must agree on whether they hold the same component.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

COMPOSITE_RESOLUTION_VERSION = "m17-composite-resolution-v1"

COMPONENT_REPOSITORY = "repository"
COMPONENT_DATASET = "dataset"


class CompositeResolutionError(ValueError):
    """A composite could not be resolved into pinned components."""


@dataclass(frozen=True)
class ComponentRef:
    """One pinned component, identified by what it *is* rather than where it sits."""

    kind: str
    key: str
    revision: str
    #: Extra pinning that distinguishes two states of the same named thing. For
    #: a dataset that is the file-manifest hash: a revision alone does not fix
    #: which files were selected from it.
    manifest_sha256: str | None = None

    @property
    def identity(self) -> str:
        base = f"{self.kind}:{self.key}@{self.revision}"
        return f"{base}#{self.manifest_sha256}" if self.manifest_sha256 else base

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "key": self.key, "revision": self.revision,
                "manifest_sha256": self.manifest_sha256, "identity": self.identity}


def resolve_components(manifest: Mapping[str, Any]) -> list[ComponentRef]:
    """Read a composite plan into pinned component references.

    Every branch here refuses rather than defaults.  An unpinned component is
    not a component with an unknown revision: it is a component whose bytes
    could change between two runs that both claim the same identity.
    """

    if manifest.get("manifest_kind") != "composite_materialization_plan":
        raise CompositeResolutionError(
            f"not a composite plan: {manifest.get('manifest_kind')!r}")
    inputs = manifest.get("inputs") or []
    if not inputs:
        raise CompositeResolutionError("composite plan lists no components")

    refs: list[ComponentRef] = []
    for row in inputs:
        if row.get("repository"):
            commit = str(row.get("commit") or "")
            if not commit:
                raise CompositeResolutionError(
                    f"{row['repository']}: repository component has no pinned commit")
            refs.append(ComponentRef(COMPONENT_REPOSITORY, str(row["repository"]), commit))
        elif row.get("dataset"):
            revision = str(row.get("revision") or "")
            file_manifest = str(row.get("file_manifest_sha256") or "")
            if not revision:
                raise CompositeResolutionError(
                    f"{row['dataset']}: dataset component has no pinned revision")
            if not file_manifest:
                # The revision fixes the repository; it does not fix which files
                # this composite selected from it, and the selection is part of
                # what the allocation is.
                raise CompositeResolutionError(
                    f"{row['dataset']}: dataset component has no pinned file manifest")
            refs.append(ComponentRef(COMPONENT_DATASET, str(row["dataset"]), revision,
                                     manifest_sha256=file_manifest))
        else:
            raise CompositeResolutionError(
                "composite component names neither a repository nor a dataset")
    return refs


@dataclass
class ComponentAcquisition:
    """What one physical component cost, and every allocation that used it."""

    ref: ComponentRef
    artifact: Mapping[str, Any]
    network_bytes: int = 0
    new_materialized_bytes: int = 0
    #: Allocation contexts this artifact was read in. A list, not a set: the
    #: order records which allocation caused the acquisition.
    used_by: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"component": self.ref.to_dict(), "network_bytes": self.network_bytes,
                "new_materialized_bytes": self.new_materialized_bytes,
                "used_by": list(self.used_by), "reuse_count": max(0, len(self.used_by) - 1)}


class ComponentRegistry:
    """Acquire each pinned component once, across every allocation that names it.

    The registry is the only place that decides whether bytes are paid for, so
    it is also the only place that can get the accounting wrong.  A cache hit
    charges zero network and zero new disk and still records the allocation:
    the second user of a component is free physically and is not invisible
    logically.
    """

    def __init__(self) -> None:
        self._by_identity: dict[str, ComponentAcquisition] = {}
        self.physical_acquisitions = 0

    def acquire(self, ref: ComponentRef, *, allocation_id: str,
                acquire: Callable[[ComponentRef], Mapping[str, Any]]) -> ComponentAcquisition:
        existing = self._by_identity.get(ref.identity)
        if existing is not None:
            existing.used_by.append(allocation_id)
            return existing

        artifact = acquire(ref)
        entry = ComponentAcquisition(
            ref=ref, artifact=artifact,
            network_bytes=int(artifact.get("network_bytes") or 0),
            new_materialized_bytes=int(artifact.get("new_materialized_bytes")
                                       or artifact.get("network_bytes") or 0),
            used_by=[allocation_id])
        self._by_identity[ref.identity] = entry
        self.physical_acquisitions += 1
        return entry

    @property
    def unique_components(self) -> int:
        return len(self._by_identity)

    def totals(self) -> dict[str, Any]:
        entries = list(self._by_identity.values())
        return {
            "resolution_version": COMPOSITE_RESOLUTION_VERSION,
            "physical_acquisitions": self.physical_acquisitions,
            "unique_components": len(entries),
            "component_references": sum(len(entry.used_by) for entry in entries),
            "network_bytes": sum(entry.network_bytes for entry in entries),
            "new_materialized_bytes": sum(entry.new_materialized_bytes for entry in entries),
            "components": [entry.to_dict() for entry in
                           sorted(entries, key=lambda item: item.ref.identity)],
        }


def composite_provenance(*, allocation_id: str, ref: ComponentRef,
                         role: str | None = None) -> dict[str, Any]:
    """Bind a record to both the artifact it came from and the allocation it serves.

    Two allocations reading one component produce records whose physical
    provenance is identical and whose allocation provenance is not.  Emitting
    only the first would make the two indistinguishable in the corpus; emitting
    only the second would lose the fact that the stage paid once.
    """

    return {
        "composite_allocation_id": allocation_id,
        "component_identity": ref.identity,
        "component_kind": ref.kind,
        "component_key": ref.key,
        "component_revision": ref.revision,
        "allocation_role": role or allocation_id,
        "resolution_version": COMPOSITE_RESOLUTION_VERSION,
    }


def shared_components(manifests: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Which component identities more than one allocation names.

    Reported before a run so the dedup is a prediction the stage can be held to,
    rather than a number produced by the same code that performed the fetches.
    """

    users: dict[str, list[str]] = {}
    for manifest in manifests:
        allocation_id = str(manifest.get("allocation_id") or "")
        for ref in resolve_components(manifest):
            users.setdefault(ref.identity, []).append(allocation_id)
    return {identity: sorted(ids) for identity, ids in sorted(users.items()) if len(ids) > 1}


__all__ = [
    "COMPONENT_DATASET", "COMPONENT_REPOSITORY", "COMPOSITE_RESOLUTION_VERSION",
    "ComponentAcquisition", "ComponentRef", "ComponentRegistry", "CompositeResolutionError",
    "composite_provenance", "resolve_components", "shared_components",
]
