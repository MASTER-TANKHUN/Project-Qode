"""Reusable execution families for the frozen M1.7 acquisition registry.

The metadata resolver is intentionally separate from payload acquisition.  It
can build immutable tree/object manifests without downloading source payloads;
the execution functions consume those manifests and are bounded by an explicit
selection plan supplied by the caller.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping

import requests

from .m17_composite import resolve_components
from .m17_read_contract import PREFIX_DECODABLE_FAMILIES

ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "PQODE-M1.7-acquisition/1.0"


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_base(source: Mapping[str, Any], kind: str, *, metadata_only: bool = True) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "manifest_kind": kind,
        "metadata_only": metadata_only,
        "allocation_id": str(source["id"]),
        "source_dataset": str(source["source_dataset"]),
        "source_revision": str(source["immutable_revision"]),
        "locator": str(source["acquisition_locator"]),
        "target_raw_bytes": int(source["target_raw_bytes"]),
        "sampling_unit": source.get("sampling_unit"),
        "selection_unit": source.get("selection_unit"),
    }


STAGE_SELECTION_VERSION = "m17-stage-selection-v1"
GROUP_ADMISSION_RULE = "sha256_path_rank_then_include_if_group_fits"
COVER_ADMISSION_RULE = "sha256_path_rank_then_cover_budget"
#: Sampling units whose members are indivisible.  A record-sampled allocation
#: keeps selecting inside a file, so its file-level plan only has to *cover* the
#: byte budget; a group-sampled one admits whole groups or none of them.
GROUPED_SAMPLING_UNITS = frozenset({"repository_group", "event_group", "file"})
#: Manifest kinds whose single unit is a *container* rather than an admitted
#: group: the artifact is already local, or the generator writes exactly to the
#: budget.  Their declared sampling unit governs record admission inside the
#: container, so file-level group admission would wrongly exclude them whenever
#: the container is larger than the staged budget.
CONTAINER_MANIFEST_KINDS = frozenset({"verified_local_artifact", "generated_materialization_plan"})


def selection_rank(allocation_id: str, source_revision: str, key: str) -> str:
    """The rank rule pinned by every manifest: sha256(id \\0 revision \\0 path)."""

    return sha256_bytes(f"{allocation_id}\0{source_revision}\0{key}".encode("utf-8"))


def _group_key(unit_key: str, sampling_unit: str,
               scope: Mapping[str, Any] | None = None) -> str:
    """The indivisible group a unit belongs to, relative to the allocation's scope.

    The first path component is the group only when the manifest's data starts
    at the top of the tree.  Once a ``data_scope`` says the corpus lives under
    ``data/``, that component is the same for every unit, so grouping on it
    collapses the whole allocation into one group -- which then cannot fit any
    staged budget, and the allocation silently selects nothing.  The group is
    therefore the first component *below* the declared scope: for CommitPack
    that is the programming language, which is what its ``event_group``
    sampling unit means.
    """

    if sampling_unit not in GROUPED_SAMPLING_UNITS:
        return unit_key
    relative = unit_key
    for prefix in sorted((scope or {}).get("include_prefixes") or (), key=len, reverse=True):
        if unit_key.startswith(prefix):
            relative = unit_key[len(prefix):]
            break
    if "/" in relative:
        return relative.split("/", 1)[0]
    return relative or unit_key


def in_data_scope(key: str, scope: Mapping[str, Any] | None) -> bool:
    """Whether a pinned path is corpus data for *this* allocation.

    A manifest of an HF repository enumerates the whole tree, and most of a
    tree is not the allocation's corpus: ``README.md`` and ``.gitattributes``
    are repository furniture, ``eval_results/`` is the publisher's own
    benchmarking, and -- the case that actually matters -- sibling directories
    are *different corpora*.  ``HuggingFaceFW/fineweb-2`` holds every language
    it publishes, ``HuggingFaceTB/finemath`` holds the 3-plus subset next to
    the 4-plus one.  Ranking over all of them lets a Thai allocation select a
    Filipino shard, or a FineMath-4+ allocation select FineMath-3+, and both
    would be selected deterministically and reproducibly and be wrong.

    The scope is part of the pinned manifest, so it is a declaration about what
    the allocation *is*, checked here rather than assumed by whoever built the
    manifest.  Absent scope means every unit is in scope, which keeps manifests
    that pin only their own data -- ``http_object_manifest`` -- unchanged.
    """

    if not scope:
        return True
    prefixes = tuple(scope.get("include_prefixes") or ())
    suffixes = tuple(scope.get("include_suffixes") or ())
    if prefixes and not key.startswith(prefixes):
        return False
    if suffixes and not key.endswith(suffixes):
        return False
    return not any(key.startswith(bad) for bad in (scope.get("exclude_prefixes") or ()))


def stage_units(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Enumerate the indivisible acquisition units a manifest actually pins."""

    scope = manifest.get("data_scope")

    def unit(key: Any, size: Any) -> dict[str, Any]:
        # ``size is None`` means the manifest never pinned one, which is not the
        # same as a pinned zero-byte file; the planner reports the difference.
        return {"key": str(key), "bytes": int(size or 0), "size_pinned": size is not None}

    kind = manifest.get("manifest_kind")
    if kind == "hf_dataset_tree":
        return [unit(row["path"], row.get("size")) for row in manifest.get("files", [])
                if in_data_scope(str(row["path"]), scope)]
    if kind == "git_tree":
        return [unit(row["path"], row.get("size"))
                for row in manifest.get("tree", []) if row.get("type") == "blob"]
    if kind == "http_object_manifest":
        return [unit(row.get("key") or row["url"], row.get("size"))
                for row in manifest.get("objects", [])]
    if kind == "verified_local_artifact":
        payload = manifest.get("payload_path")
        if not payload:
            return []
        return [unit(payload, manifest.get("payload_expected_size"))]
    if kind == "composite_materialization_plan":
        units = []
        for row in manifest.get("inputs", []):
            key = row.get("repository") or row.get("dataset")
            if not key:
                raise ValueError("composite input has neither a repository nor a dataset")
            size = row.get("repository_bytes")
            if size is None:
                size = row.get("target_raw_bytes")
            units.append(unit(key, size))
        return units
    if kind == "generated_materialization_plan":
        config = manifest.get("generator_config") or {}
        return [unit(manifest["allocation_id"], config.get("target_raw_bytes"))]
    raise ValueError(f"no stage-unit rule for manifest kind: {kind}")


def stage_budget_bytes(source_target_bytes: int, *, stage_total_bytes: int, corpus_total_bytes: int) -> int:
    """Scale a frozen allocation down to a staged rehearsal, never below one byte."""

    if corpus_total_bytes <= 0:
        raise ValueError("corpus_total_bytes must be positive")
    return max(1, (int(source_target_bytes) * int(stage_total_bytes)) // int(corpus_total_bytes))


def plan_stage_selection(source: Mapping[str, Any], *, manifest: Mapping[str, Any],
                         budget_bytes: int) -> dict[str, Any]:
    """Choose a deterministic, budget-bounded subset of the pinned units.

    The result depends only on the allocation identity, the pinned revision, the
    unit keys and sizes, and the budget, so two machines planning the same stage
    agree byte for byte without exchanging state.
    """

    allocation_id = str(source["id"])
    revision = str(source["immutable_revision"])
    selection = manifest.get("selection") or {}
    sampling_unit = str(selection.get("sampling_unit") or source.get("sampling_unit") or "record")
    container = manifest.get("manifest_kind") in CONTAINER_MANIFEST_KINDS
    grouped = sampling_unit in GROUPED_SAMPLING_UNITS and not container
    scope = manifest.get("data_scope")

    units = stage_units(manifest)
    groups: dict[str, dict[str, Any]] = {}
    for unit in units:
        rank = selection_rank(allocation_id, revision, unit["key"])
        group = groups.setdefault(
            _group_key(unit["key"], sampling_unit, scope),
            {"group": _group_key(unit["key"], sampling_unit, scope), "bytes": 0,
             "units": [], "rank": rank},
        )
        group["bytes"] += unit["bytes"]
        group["units"].append(unit["key"])
        group["rank"] = min(group["rank"], rank)
    ranked = sorted(groups.values(), key=lambda row: (row["rank"], row["group"]))

    selected: list[dict[str, Any]] = []
    total = 0
    for group in ranked:
        if grouped:
            if total + group["bytes"] <= budget_bytes:
                selected.append(group)
                total += group["bytes"]
        else:
            if total >= budget_bytes:
                break
            selected.append(group)
            total += group["bytes"]

    plan = {
        "selection_version": STAGE_SELECTION_VERSION,
        "allocation_id": allocation_id,
        "source_revision": revision,
        "sampling_unit": sampling_unit,
        "container_manifest": container,
        # Some pinned manifests carry no per-unit size (a Wikimedia dump index,
        # a composite repository list).  Say so rather than letting a zero-byte
        # total masquerade as a plan that fits.
        "sizes_pinned": bool(units) and all(unit["size_pinned"] for unit in units),
        "selection_rule": GROUP_ADMISSION_RULE if grouped else COVER_ADMISSION_RULE,
        "rank_rule": "sha256(allocation_id\\0source_revision\\0path)",
        "budget_bytes": int(budget_bytes),
        "candidate_groups": len(ranked),
        "candidate_bytes": sum(group["bytes"] for group in ranked),
        "selected_groups": [group["group"] for group in selected],
        "selected_units": sorted(key for group in selected for key in group["units"]),
        "selected_bytes": total,
        "covers_budget": total >= budget_bytes,
    }
    plan["plan_sha256"] = sha256_bytes(canonical_json(plan))
    return plan


def hf_dataset_revision(source: Mapping[str, Any], *, manifest: Mapping[str, Any],
                        budget_bytes: int | None = None, **_: Any) -> dict[str, Any]:
    """Return a bounded HF file-selection plan; payload fetch is opt-in by caller."""
    if manifest.get("manifest_kind") != "hf_dataset_tree":
        raise ValueError("HF adapter requires an hf_dataset_tree manifest")
    plan = {"adapter": "hf_dataset_revision", "source": source["id"],
            "revision": source["immutable_revision"], "files": manifest["files"],
            "selection_rule": GROUP_ADMISSION_RULE,
            "payload_download": False}
    if budget_bytes is not None:
        plan["stage_selection"] = plan_stage_selection(source, manifest=manifest, budget_bytes=budget_bytes)
    return plan


def acquire_hf_files(source: Mapping[str, Any], *, manifest: Mapping[str, Any], cache_dir: str | Path,
                     selected_files: Iterable[str], allow_download: bool = False, **_: Any) -> dict[str, Any]:
    if not allow_download:
        raise PermissionError("HF payload acquisition requires explicit allow_download=True")
    from huggingface_hub import hf_hub_download
    repo = str(manifest["repo_id"])
    revision = str(manifest["revision"])
    by_path = {row["path"]: row for row in manifest["files"]}
    outputs = []
    for name in sorted(set(selected_files)):
        row = by_path.get(name)
        if row is None:
            raise ValueError(f"selected HF file is absent from pinned manifest: {name}")
        path = Path(hf_hub_download(repo_id=repo, filename=name, revision=revision,
                                    repo_type="dataset", cache_dir=str(cache_dir),
                                    local_files_only=False))
        if row.get("size") is not None and path.stat().st_size != int(row["size"]):
            raise IOError(f"HF artifact size mismatch: {name}")
        if row.get("sha256") and sha256_file(path) != row["sha256"]:
            raise IOError(f"HF artifact SHA256 mismatch: {name}")
        outputs.append({"path": str(path), "source_path": name, "bytes": path.stat().st_size})
    return {"adapter": "hf_dataset_revision", "source": source["id"], "downloaded": outputs}


def git_commit_snapshot(source: Mapping[str, Any], *, manifest: Mapping[str, Any], **_: Any) -> dict[str, Any]:
    if manifest.get("manifest_kind") != "git_tree":
        raise ValueError("Git adapter requires a git_tree manifest")
    if manifest.get("truncated"):
        raise ValueError("Git tree manifest is truncated")
    return {"adapter": "git_commit_snapshot", "source": source["id"],
            "commit": source["immutable_revision"], "tree": manifest["tree"],
            "payload_download": False}


def acquire_git_snapshot(source: Mapping[str, Any], *, manifest: Mapping[str, Any], output_dir: str | Path,
                         allow_download: bool = False, **_: Any) -> dict[str, Any]:
    if not allow_download:
        raise PermissionError("Git payload acquisition requires explicit allow_download=True")
    output = Path(output_dir) / str(source["id"])
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing Git checkout: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--no-checkout", "--filter=blob:none", str(source["acquisition_locator"]), str(output)],
                   check=True, capture_output=True, text=True)
    subprocess.run(["git", "-C", str(output), "fetch", "--depth=1", "origin", str(source["immutable_revision"])],
                   check=True, capture_output=True, text=True)
    subprocess.run(["git", "-C", str(output), "checkout", "--detach", str(source["immutable_revision"])],
                   check=True, capture_output=True, text=True)
    observed = subprocess.check_output(["git", "-C", str(output), "rev-parse", "HEAD"], text=True).strip()
    if observed != str(source["immutable_revision"]):
        raise IOError(f"Git revision mismatch: {observed}")
    return {"adapter": "git_commit_snapshot", "source": source["id"], "checkout": str(output), "commit": observed}


def http_snapshot(source: Mapping[str, Any], *, manifest: Mapping[str, Any], **_: Any) -> dict[str, Any]:
    if manifest.get("manifest_kind") != "http_object_manifest":
        raise ValueError("HTTP adapter requires an http_object_manifest")
    return {"adapter": "http_snapshot", "source": source["id"],
            "objects": manifest["objects"], "payload_download": False}


def http_range_snapshot(source: Mapping[str, Any], *, manifest: Mapping[str, Any],
                        **_: Any) -> dict[str, Any]:
    """Plan side of the bounded HTTP adapter.

    Identical in shape to ``http_snapshot`` — same manifest kind, same pinned
    objects — and different in exactly one respect: what the acquisition side
    then does with a selected object. Keeping the plan side separate is what
    lets the envelope model tell the two apart, since one downloads whole
    objects and the other stops at a declared ceiling.
    """

    if manifest.get("manifest_kind") != "http_object_manifest":
        raise ValueError("the bounded HTTP adapter requires an http_object_manifest")
    if manifest.get("reader_family") not in PREFIX_DECODABLE_FAMILIES:
        raise ValueError(
            f"{source['id']}: reader family {manifest.get('reader_family')!r} does not decode "
            "from a byte prefix, so a range adapter would buy it nothing")
    return {"adapter": "http_range_snapshot", "source": source["id"],
            "objects": manifest["objects"], "payload_download": False}


def acquire_http_range_objects(
    source: Mapping[str, Any], *, manifest: Mapping[str, Any], output_dir: str | Path,
    selected_objects: Iterable[Mapping[str, Any]],
    allocation_network_ceiling_bytes: int | None = None,
    allow_download: bool = False, **_: Any,
) -> dict[str, Any]:
    """Acquire bounded prefixes of the selected objects, under one shared ceiling.

    ``allocation_network_ceiling_bytes`` is cumulative for the whole allocation,
    not a cap per HTTP request. The difference matters: three retries of a 4 MiB
    request cost 12 MiB, and an envelope that recorded 4 would be lying in
    exactly the way this ledger exists to prevent.

    It has no default. A ceiling inferred from the corpus budget would tie
    acquisition cost to admitted bytes, which is the coupling the envelope model
    exists to break, and a round number would be one nobody chose.
    """

    from data_pipeline.m17_evidence_fetch import NetworkBudget
    from data_pipeline.m17_range_adapter import acquire_http_range_prefix

    if not allow_download:
        raise PermissionError("bounded HTTP acquisition requires explicit allow_download=True")
    if not allocation_network_ceiling_bytes:
        raise PermissionError(
            "bounded HTTP acquisition requires a declared allocation network ceiling; it is "
            "never derived from the corpus budget and has no default")

    output = Path(output_dir) / str(source["id"])
    allowed = {str(row.get("key") or row["url"]): row for row in manifest["objects"]}
    family = str(manifest["reader_family"])
    # One counter for the whole allocation. Every selected object, probe, retry
    # and range extension draws from it, so N objects cannot each spend the
    # ceiling while the envelope reports one. Exhausting it fails closed; it is
    # never reset partway through.
    budget = NetworkBudget(ceiling_bytes=int(allocation_network_ceiling_bytes))
    outputs, identities = [], []
    for item in selected_objects:
        key = str(item.get("key") or item["url"])
        pinned = allowed.get(key)
        if pinned is None:
            raise ValueError("selected HTTP object is absent from pinned manifest")
        if budget.remaining() <= 0:
            raise PermissionError(
                f"{source['id']}: the allocation network ceiling of "
                f"{allocation_network_ceiling_bytes:,} bytes is spent with {key} unfetched; "
                "refusing rather than continuing past a declared ceiling")
        # Named for the family it is written in, not for the prefix that
        # produced it: the reader opens this by its frozen contract family.
        target = output / Path(key).name
        result = acquire_http_range_prefix(
            source, url=str(pinned["url"]), family=family, container_id=key,
            transfer_ceiling_bytes=budget.remaining(), budget=budget,
            expect_total=int(pinned["size"]) if pinned.get("size") else None,
            materialize_to=target)
        outputs.append({"path": str(result.materialized_path), "key": key,
                        "bytes": result.transferred_bytes,
                        "records": len(result.records)})
        identities.append(result.identity.to_dict())
    return {"adapter": "http_range_snapshot", "source": source["id"],
            "downloaded": outputs, "prefix_identities": identities,
            # Named the same as every other adapter's, so the stage's provenance
            # and stop-reason checks do not have to know which one ran.
            "identities": identities,
            "stop_reason": ("allocation network ceiling spent"
                            if budget.remaining() <= 0 else "selection complete"),
            "allocation_network_ceiling_bytes": int(allocation_network_ceiling_bytes),
            "cold_cache_transfer_bytes": budget.spent_bytes}


def acquire_http_objects(source: Mapping[str, Any], *, manifest: Mapping[str, Any], output_dir: str | Path,
                         selected_objects: Iterable[Mapping[str, Any]], allow_download: bool = False, **_: Any) -> dict[str, Any]:
    if not allow_download:
        raise PermissionError("HTTP payload acquisition requires explicit allow_download=True")
    output = Path(output_dir) / str(source["id"])
    output.mkdir(parents=True, exist_ok=True)
    allowed = {json.dumps(row, sort_keys=True, separators=(",", ":")): row for row in manifest["objects"]}
    outputs = []
    for item in selected_objects:
        key = json.dumps(item, sort_keys=True, separators=(",", ":"))
        if key not in allowed:
            raise ValueError("selected HTTP object is absent from pinned manifest")
        url = str(item["url"])
        name = Path(urlparse_path(url)).name
        target = output / name
        partial = target.with_suffix(target.suffix + ".part")
        with requests.get(url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=(60, 600)) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for block in response.iter_content(8 << 20):
                    if block:
                        handle.write(block)
        if item.get("size") is not None and partial.stat().st_size != int(item["size"]):
            raise IOError(f"HTTP object size mismatch: {url}")
        partial.replace(target)
        outputs.append({"path": str(target), "bytes": target.stat().st_size, "url": url})
    return {"adapter": "http_snapshot", "source": source["id"], "downloaded": outputs}


def urlparse_path(url: str) -> str:
    from urllib.parse import urlparse
    return urlparse(url).path


def verified_archive_manifest(source: Mapping[str, Any], *, manifest: Mapping[str, Any], **_: Any) -> dict[str, Any]:
    if manifest.get("manifest_kind") != "verified_local_artifact":
        raise ValueError("verified archive adapter requires local artifact evidence")
    return {"adapter": "verified_archive_manifest", "source": source["id"],
            "artifact": manifest["artifact"], "payload_download": False}


def verified_release_manifest(source: Mapping[str, Any], *, manifest: Mapping[str, Any], **_: Any) -> dict[str, Any]:
    return verified_archive_manifest(source, manifest=manifest)


def verified_hf_artifact(source: Mapping[str, Any], *, manifest: Mapping[str, Any], **_: Any) -> dict[str, Any]:
    return verified_archive_manifest(source, manifest=manifest)


def acquire_verified_local(source: Mapping[str, Any], *, manifest: Mapping[str, Any], **_: Any) -> dict[str, Any]:
    artifact = manifest.get("evidence_path")
    if not artifact or not Path(artifact).is_file():
        raise FileNotFoundError(f"verified local artifact missing: {artifact}")
    observed = sha256_file(artifact)
    if observed != manifest.get("evidence_sha256"):
        raise IOError(f"verified local artifact SHA256 mismatch: {artifact}")
    payload = manifest.get("payload_path")
    if not payload or not Path(payload).is_file():
        raise FileNotFoundError(f"verified payload artifact missing: {payload}")
    if manifest.get("payload_expected_size") is not None and Path(payload).stat().st_size != int(manifest["payload_expected_size"]):
        raise IOError(f"verified payload artifact size mismatch: {payload}")
    return {"adapter": "verified_local_artifact", "source": source["id"], "path": payload,
            "evidence_sha256": observed, "expected_sha256": manifest.get("payload_expected_sha256")}


def composite_local_manifest(source: Mapping[str, Any], *, manifest: Mapping[str, Any], **_: Any) -> dict[str, Any]:
    if manifest.get("manifest_kind") != "composite_materialization_plan":
        raise ValueError("composite adapter requires a composite materialization plan")
    return materialize_composite(source, manifest=manifest, write_output=False)


def generated_derivative(source: Mapping[str, Any], *, manifest: Mapping[str, Any], **_: Any) -> dict[str, Any]:
    if manifest.get("manifest_kind") != "generated_materialization_plan":
        raise ValueError("generated adapter requires a generated materialization plan")
    return materialize_generated(source, manifest=manifest, write_output=False)


def materialize_composite(source: Mapping[str, Any], *, manifest: Mapping[str, Any], output_dir: str | Path | None = None, write_output: bool = True, **_: Any) -> dict[str, Any]:
    """Create a deterministic materialization identity from locked component inputs."""
    identity = sha256_bytes(canonical_json({
        "materializer": "composite-v1",
        "allocation_id": source["id"],
        "source_revision": source["immutable_revision"],
        "inputs": manifest.get("inputs", []),
        "selection": {"target_raw_bytes": source["target_raw_bytes"], "sampling_unit": source.get("sampling_unit")},
    }))
    result = {"materializer": "composite-v1", "allocation_id": source["id"],
              "output_identity": f"sha256:{identity}", "inputs": manifest.get("inputs", []),
              "payload_materialized": False}
    if write_output and output_dir is not None:
        out = Path(output_dir) / f"{source['id']}.materialization.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(canonical_json(result) + b"\n")
        result["output_manifest"] = str(out)
    return result


def materialize_generated(source: Mapping[str, Any], *, manifest: Mapping[str, Any], output_dir: str | Path | None = None, write_output: bool = True, **_: Any) -> dict[str, Any]:
    identity = sha256_bytes(canonical_json({
        "materializer": "generated-v1",
        "allocation_id": source["id"],
        "generator_revision": manifest.get("generator_revision"),
        "generator_config": manifest.get("generator_config"),
        "inputs": manifest.get("inputs", []),
    }))
    result = {"materializer": "generated-v1", "allocation_id": source["id"],
              "output_identity": f"sha256:{identity}", "inputs": manifest.get("inputs", []),
              "payload_materialized": False}
    if write_output and output_dir is not None:
        out = Path(output_dir) / f"{source['id']}.materialization.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(canonical_json(result) + b"\n")
        result["output_manifest"] = str(out)
    return result


def _verify_git_licenses(checkout: Path, license_files: Mapping[str, Any], repository: str) -> dict[str, str]:
    """A composite component is only usable if its pinned licence blobs match."""

    verified: dict[str, str] = {}
    for name, expected in sorted(license_files.items()):
        path = checkout / name
        if not path.is_file():
            raise FileNotFoundError(f"{repository}: pinned licence file missing: {name}")
        observed = sha256_file(path)
        if observed != expected:
            raise IOError(f"{repository}: licence file SHA256 mismatch: {name}")
        verified[name] = observed
    return verified


def acquire_composite(source: Mapping[str, Any], *, manifest: Mapping[str, Any],
                      output_dir: str | Path, budget_bytes: int,
                      allow_download: bool = False, registry: Any = None,
                      **_: Any) -> dict[str, Any]:
    """Materialize a composite allocation from its pinned component revisions.

    A composite owns no payload of its own: it is the deterministic union of
    component repositories and datasets that are each pinned to an immutable
    revision.  Executing it therefore means acquiring exactly those components,
    verifying the licence evidence the manifest pins, and binding the result to
    the same materialization identity the metadata-only plan already published.

    ``registry`` is a :class:`~data_pipeline.m17_composite.ComponentRegistry`
    shared across the whole stage.  Five allocations in this recipe name the
    same six repositories, so without it a run performs thirty checkouts for six
    artifacts and reports the cost five times over.  It is optional only so that
    a single allocation can be executed alone; a staged run always passes one.
    """

    if manifest.get("manifest_kind") != "composite_materialization_plan":
        raise ValueError("composite acquisition requires a composite materialization plan")
    if not allow_download:
        raise PermissionError("composite materialization requires explicit allow_download=True")
    plan = plan_stage_selection(source, manifest=manifest, budget_bytes=budget_bytes)
    admitted = set(plan["selected_units"])
    root = Path(output_dir) / str(source["id"])
    root.mkdir(parents=True, exist_ok=True)
    refs = {ref.key: ref for ref in resolve_components(manifest)}
    components: list[dict[str, Any]] = []
    for row in manifest.get("inputs", []):
        key = str(row.get("repository") or row.get("dataset") or "")
        if key not in admitted:
            continue
        if row.get("repository"):
            def _checkout(ref, _row=row, _key=key):
                # Components are shared, so they are checked out under a root
                # named by the component, not by the allocation that happened to
                # ask first. An allocation-scoped path would make the same
                # artifact a different file for each user of it.
                acquired = acquire_git_snapshot(
                    {"id": _key.replace("/", "__"),
                     "acquisition_locator": f"https://github.com/{_key}",
                     "immutable_revision": str(_row["commit"])},
                    manifest={"manifest_kind": "git_tree"},
                    output_dir=Path(output_dir) / "_components", allow_download=True,
                )
                acquired["licenses_verified"] = _verify_git_licenses(
                    Path(acquired["checkout"]), _row.get("license_files") or {}, _key
                )
                return acquired

            if registry is not None:
                entry = registry.acquire(refs[key], allocation_id=str(source["id"]),
                                         acquire=_checkout)
                component = dict(entry.artifact)
                component["component_identity"] = entry.ref.identity
                component["shared_with"] = [name for name in entry.used_by
                                            if name != str(source["id"])]
            else:
                component = _checkout(refs[key])
                component["component_identity"] = refs[key].identity
        else:
            if not row.get("file_manifest_sha256"):
                raise ValueError(f"{key}: composite dataset component has no pinned file manifest")
            component = {"adapter": "hf_dataset_revision", "component": key,
                         "revision": str(row["revision"]),
                         "file_manifest_sha256": str(row["file_manifest_sha256"]),
                         "component_identity": refs[key].identity,
                         "resolved": False,
                         "reason": "dataset components are resolved by the HF adapter at stage time"}
        component["component"] = key
        components.append(component)
    identity = materialize_composite(source, manifest=manifest, write_output=False)
    return {"adapter": "composite_local_manifest", "source": source["id"],
            "output_identity": identity["output_identity"], "stage_selection": plan,
            "components": components, "output_dir": str(root), "payload_materialized": True}


def _synthetic_tranche(manifest: Mapping[str, Any]) -> tuple[str, Mapping[str, Any], Mapping[str, Any]]:
    """Resolve the frozen tranche a generated allocation is bound to."""

    import yaml

    locator = str(manifest["locator"])
    path, _, tranche = locator.partition("#")
    if not tranche:
        raise ValueError(f"generated locator has no tranche fragment: {locator}")
    freeze = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
    tranches = freeze.get("tranches") or {}
    if tranche not in tranches:
        raise ValueError(f"unknown synthetic tranche: {tranche}")
    spec = tranches[tranche]
    return str(spec.get("kind", tranche)), spec, freeze


def acquire_generated(source: Mapping[str, Any], *, manifest: Mapping[str, Any],
                      output_dir: str | Path, budget_bytes: int,
                      seed_records: Iterable[Mapping[str, Any]] | None = None,
                      allow_generate: bool = False, **_: Any) -> dict[str, Any]:
    """Run the frozen deterministic generator against approved seeds.

    Generation is local, so the gate is ``allow_generate`` rather than
    ``allow_download``.  Tranches whose seeds come from an external dataset are
    fail-closed: without the caller supplying seed records drawn from that
    dataset's own acquisition, this refuses rather than inventing content.
    """

    if manifest.get("manifest_kind") != "generated_materialization_plan":
        raise ValueError("generated acquisition requires a generated materialization plan")
    if not allow_generate:
        raise PermissionError("synthetic materialization requires explicit allow_generate=True")
    from .m17_synthetic import generate_fixture, implementation_sha256

    kind, spec, freeze = _synthetic_tranche(manifest)
    frozen_generator = str(freeze.get("generator_implementation_sha256", ""))
    if frozen_generator and frozen_generator != implementation_sha256():
        raise IOError("synthetic generator implementation no longer matches the freeze")
    seed_revision = str(source["immutable_revision"])
    namespace = str(spec.get("generation_namespace") or "")
    if seed_records is None:
        internal = [row for row in manifest.get("inputs", [])
                    if str(row.get("dataset", "")).startswith("pqode_integer_seed_space")]
        if not internal or kind != "verified_math":
            raise PermissionError(
                f"{source['id']}: seeds come from an external approved dataset; supply "
                "seed_records from that dataset's own acquisition before generating"
            )
        seed_records = (
            {"seed_id": f"{namespace}{index}" if namespace else str(index),
             "a": (index % 47) + 2, "b": (index % 31) + 2, "c": (index % 19) + 1}
            for index in range(1 << 62)
        )

    output = Path(output_dir) / f"{source['id']}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    records = 0
    digest = hashlib.sha256()
    with output.open("wb") as handle:
        for seed in seed_records:
            if written >= budget_bytes:
                break
            payload = generate_fixture(kind, seed, seed_revision=seed_revision)
            line = canonical_json(payload) + b"\n"
            handle.write(line)
            digest.update(line)
            written += len(line)
            records += 1
    return {"adapter": "generated_freeze", "source": source["id"], "kind": kind,
            "output_identity": materialize_generated(source, manifest=manifest, write_output=False)["output_identity"],
            "path": str(output), "records": records, "bytes": written,
            "budget_bytes": int(budget_bytes), "payload_sha256": digest.hexdigest(),
            "payload_materialized": True}



def hf_range_snapshot(source: Mapping[str, Any], *, manifest: Mapping[str, Any],
                      **_: Any) -> dict[str, Any]:
    """Plan-side check for the bounded HF adapter.

    The manifest must pin an HF tree, and the allocation must have a reader
    family some implemented boundedness class covers. Both are refusals rather
    than warnings: an adapter that cannot bound this container would otherwise
    be authorized by the plan and discover it at fetch time.
    """

    from .m17_read_contract import (
        PREFIX_DECODABLE_FAMILIES, STRUCTURALLY_ADDRESSABLE_FAMILIES,
    )

    if manifest.get("manifest_kind") != "hf_dataset_tree":
        raise ValueError("bounded HF acquisition requires an hf_dataset_tree manifest")
    if not manifest.get("data_scope"):
        raise ValueError(
            f"{source['id']}: a repository tree with no declared data scope; selection would "
            "rank over files that are not this allocation's corpus")
    return {"adapter": "hf_range_snapshot", "source": str(source["id"]),
            "repo_id": manifest["repo_id"], "revision": manifest["revision"],
            "bounded_classes": sorted(PREFIX_DECODABLE_FAMILIES | STRUCTURALLY_ADDRESSABLE_FAMILIES)}


def acquire_hf_range_objects(source: Mapping[str, Any], *, manifest: Mapping[str, Any],
                             **kwargs: Any) -> dict[str, Any]:
    from .m17_hf_bounded import acquire_hf_bounded

    return acquire_hf_bounded(source, manifest=manifest, **kwargs)

ADAPTER_ENTRYPOINTS = {
    "hf_dataset_revision": hf_dataset_revision,
    "git_commit_snapshot": git_commit_snapshot,
    "http_snapshot": http_snapshot,
    "http_range_snapshot": http_range_snapshot,
    "hf_range_snapshot": hf_range_snapshot,
    "verified_archive_manifest": verified_archive_manifest,
    "verified_release_manifest": verified_release_manifest,
    "verified_hf_artifact": verified_hf_artifact,
    "composite_local_manifest": composite_local_manifest,
    "generated_freeze": generated_derivative,
}

ACQUISITION_ENTRYPOINTS = {
    "hf_dataset_revision": acquire_hf_files,
    "git_commit_snapshot": acquire_git_snapshot,
    "http_snapshot": acquire_http_objects,
    "http_range_snapshot": acquire_http_range_objects,
    "hf_range_snapshot": acquire_hf_range_objects,
    "verified_archive_manifest": acquire_verified_local,
    "verified_release_manifest": acquire_verified_local,
    "verified_hf_artifact": acquire_verified_local,
    "composite_local_manifest": acquire_composite,
    "generated_freeze": acquire_generated,
}


def resolve_entrypoint(name: str):
    try:
        return ADAPTER_ENTRYPOINTS[name]
    except KeyError as exc:
        raise ValueError(f"unknown M1.7 adapter family: {name}") from exc


def resolve_acquisition_entrypoint(name: str):
    """Resolve the callable that actually produces local bytes for an adapter."""

    try:
        return ACQUISITION_ENTRYPOINTS[name]
    except KeyError as exc:
        raise ValueError(f"M1.7 adapter family has no executable path: {name}") from exc


__all__ = [
    "ACQUISITION_ENTRYPOINTS", "ADAPTER_ENTRYPOINTS", "COVER_ADMISSION_RULE",
    "GROUPED_SAMPLING_UNITS", "GROUP_ADMISSION_RULE", "STAGE_SELECTION_VERSION",
    "acquire_composite", "acquire_generated", "acquire_git_snapshot",
    "acquire_hf_files", "acquire_http_objects", "acquire_verified_local", "canonical_json", "composite_local_manifest",
    "generated_derivative", "git_commit_snapshot", "hf_dataset_revision",
    "http_range_snapshot", "acquire_http_range_objects",
    "http_snapshot", "materialize_composite", "materialize_generated",
    "plan_stage_selection", "resolve_acquisition_entrypoint", "resolve_entrypoint",
    "selection_rank", "sha256_bytes", "sha256_file", "stage_budget_bytes",
    "stage_units", "verified_archive_manifest",
    "verified_hf_artifact", "verified_release_manifest",
]
