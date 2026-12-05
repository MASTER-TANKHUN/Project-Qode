"""Declarative payload-to-record contracts for M1.7 sources.

A reader family knows how to get *rows* out of a container: parquet, jsonl, a
gzip stream, a git checkout.  It must not know which column is the document,
which split to take, or what counts as one record — that is corpus semantics,
it differs per allocation, and getting it wrong produces a pipeline that runs
34/34 while measuring the wrong corpus.

So semantics live here instead: one declarative, hashable contract per
allocation, reviewed and frozen separately from the code that reads bytes.  A
contract that has not been reviewed is ``NEEDS_REVIEW`` and refuses to run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

CONTRACT_VERSION = "m17-source-read-contract-v1"

#: Container formats, i.e. how rows come out. No corpus policy in this list.
READER_FAMILIES = frozenset({
    "parquet", "jsonl", "jsonl_zst", "jsonl_gz", "json_gz", "json_bz2",
    "csv_gz", "zst_text", "gz_text", "tar_gz", "sql_lrz", "git_tree",
    "composite", "generated",
})

#: A contract may only be used when it is FROZEN. The other states are
#: fail-closed by construction and exist so coverage is measurable.
STATUS_FROZEN = "FROZEN"
STATUS_NEEDS_REVIEW = "NEEDS_REVIEW"
#: The pinned manifest does not point at corpus payload. The allocation stays
#: reserved in the recipe; only its manifest is invalid. Replacing the source
#: would be a corpus-policy change and is never done automatically.
STATUS_BLOCKED_PENDING_REPIN = "BLOCKED_PENDING_REPIN"
#: The source exists and is pinned, but the publisher gates access. A 401 says
#: only that a gate is there; it says nothing about whether the terms behind it
#: are compatible with this corpus's licensing and training policy. Accepting
#: them is a policy decision, so it is never taken as an engineering fallback
#: and no credential is supplied automatically.
STATUS_BLOCKED_GATED = "BLOCKED_GATED_PENDING_MANUAL_TERMS_REVIEW"
STATUSES = frozenset({STATUS_FROZEN, STATUS_NEEDS_REVIEW, STATUS_BLOCKED_PENDING_REPIN,
                      STATUS_BLOCKED_GATED})

#: Reader-side capabilities: what the reader can do once bytes are local. None
#: of these bound a stage on their own — a line-oriented reader behind a
#: whole-file downloader still costs the whole file.
READER_CAPABILITY_FIELDS = (
    "streaming_ingest",             # records are yielded without holding the container
    "early_stop_safe",              # ingest can stop at budget without reading the rest
    "container_download_required",  # the whole container must land before record one
)

#: Acquisition-side capabilities: what the *adapter* does on the wire. Declared
#: per adapter in m17_envelope from its implementation, never inferred from a
#: file extension, and mirrored into the contract only when reviewed.
ACQUISITION_CAPABILITY_FIELDS = (
    "streaming_transport",            # the transport yields incrementally
    "partial_fetch_supported",        # a deterministic byte range can be requested
    "acquisition_early_abort_safe",   # the transfer can stop at budget and stay valid
)

CAPABILITY_FIELDS = READER_CAPABILITY_FIELDS + ACQUISITION_CAPABILITY_FIELDS

#: Why an allocation is not in a staged run. Never drop one silently.
REASON_BLOCKED_MANIFEST = "BLOCKED_PENDING_REPIN"
REASON_NO_CONTRACT = "READ_CONTRACT_NOT_FROZEN"
REASON_NO_READER = "PAYLOAD_READER_NOT_IMPLEMENTED"
REASON_UNBOUNDED = "UNBOUNDED_FOR_STAGE"
REASON_ENVELOPE_UNKNOWN = "ACQUISITION_ENVELOPE_UNKNOWN"
REASON_ENVELOPE_EXCEEDS = "ACQUISITION_ENVELOPE_EXCEEDS_CEILING"
REASON_NO_CEILINGS = "STAGE_CEILINGS_NOT_DECLARED"
REASON_GATED = "BLOCKED_GATED_PENDING_MANUAL_TERMS_REVIEW"

#: Semantic fields a contract must pin before it can be frozen. Each one is a
#: decision that changes what the corpus means, not how it is decoded.
REQUIRED_SEMANTIC_FIELDS = (
    "content_fields",          # which column(s) form the document payload
    "record_identity",         # what makes two rows the same record
    "split",                   # which split/config/subset is in scope
    "decoding",                # encoding and where normalization begins
    "document_grouping",       # what one document is, and its origin identity
    "metadata_kept",           # fields carried into the record
    "ignore",                  # files/rows deliberately excluded
    "container_traversal",     # how nested archives are walked
    "parser_version",          # bumped when this source's reading changes
)

#: Container formats whose byte prefix decodes to whole records. Bounded
#: acquisition needs this *and* a range-capable transport; neither implies the
#: other. Mirrored from m17_envelope, which owns the definition.
#: Formats whose own index names the byte range of an addressable unit, so a
#: bounded read is possible without the prefix decoding to anything. Proven by
#: tests/test_m17_rowgroup.py; see data_pipeline/m17_boundedness.py for why this
#: is a separate question from prefix-decodability.
STRUCTURALLY_ADDRESSABLE_FAMILIES = frozenset({"parquet"})

PREFIX_DECODABLE_FAMILIES = frozenset({
    "jsonl", "jsonl_gz", "jsonl_zst", "gz_text", "zst_text",
})

#: Data-bearing extensions, used only to tell "this manifest pins payload" from
#: "this manifest pins a README and some PNGs".
DATA_SUFFIXES = (
    ".parquet", ".jsonl", ".json", ".zst", ".gz", ".bz2", ".csv", ".tsv",
    ".txt", ".lrz", ".tar", ".arrow", ".riegeli",
)

_SUFFIX_FAMILY = (
    (".jsonl.zst", "jsonl_zst"), (".jsonl.gz", "jsonl_gz"), (".json.gz", "json_gz"),
    (".json.bz2", "json_bz2"), (".csv.gz", "csv_gz"), (".tar.gz", "tar_gz"),
    (".sql.lrz", "sql_lrz"), (".parquet", "parquet"), (".jsonl", "jsonl"),
    (".zst", "zst_text"), (".gz", "gz_text"),
)


@dataclass(frozen=True)
class ReadContract:
    allocation_id: str
    status: str
    reader_family: str | None
    semantics: Mapping[str, Any] = field(default_factory=dict)
    capabilities: Mapping[str, Any] = field(default_factory=dict)
    notes: str | None = None

    @property
    def usable(self) -> bool:
        return self.status == STATUS_FROZEN

    def require_usable(self) -> None:
        if self.status == STATUS_BLOCKED_GATED:
            raise PermissionError(
                f"{self.allocation_id}: the source is gated and its terms have not been "
                "reviewed; accepting them is a licensing decision, not an acquisition step"
            )
        if self.status == STATUS_BLOCKED_PENDING_REPIN:
            raise PermissionError(
                f"{self.allocation_id}: pinned manifest contains no data-bearing file, so it "
                "cannot yield records; the allocation stays reserved pending a re-pin"
            )
        if self.status != STATUS_FROZEN:
            raise PermissionError(
                f"{self.allocation_id}: read contract is {self.status}; its payload-to-record "
                "semantics have not been reviewed and frozen, so reading is refused"
            )

    def sha256(self) -> str:
        payload = {"contract_version": CONTRACT_VERSION, "allocation_id": self.allocation_id,
                   "status": self.status, "reader_family": self.reader_family,
                   "semantics": self.semantics, "capabilities": self.capabilities}
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


def manifest_data_paths(manifest: Mapping[str, Any]) -> list[str]:
    """Paths in a pinned manifest that could actually carry corpus payload."""

    kind = manifest.get("manifest_kind")
    if kind == "hf_dataset_tree":
        candidates = [str(row["path"]) for row in manifest.get("files", [])]
    elif kind == "http_object_manifest":
        candidates = [str(row.get("key") or row["url"]) for row in manifest.get("objects", [])]
    elif kind == "verified_local_artifact":
        candidates = [str(manifest.get("payload_path") or "")]
    else:
        return []
    return [path for path in candidates
            if any(path.lower().endswith(suffix) for suffix in DATA_SUFFIXES)]


def derive_reader_family(manifest: Mapping[str, Any]) -> str | None:
    """Infer the container format only. Never infers semantics."""

    kind = manifest.get("manifest_kind")
    if kind == "git_tree":
        return "git_tree"
    if kind == "composite_materialization_plan":
        return "composite"
    if kind == "generated_materialization_plan":
        return "generated"
    counts: dict[str, int] = {}
    for path in manifest_data_paths(manifest):
        lowered = path.lower()
        for suffix, family in _SUFFIX_FAMILY:
            if lowered.endswith(suffix):
                counts[family] = counts.get(family, 0) + 1
                break
    if not counts:
        return None
    # Ties broken by name so the derivation is reproducible.
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def load_read_contracts(path: str | Path) -> dict[str, ReadContract]:
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw.get("contract_version") != CONTRACT_VERSION:
        raise ValueError(f"read-contract version mismatch: {raw.get('contract_version')}")
    contracts: dict[str, ReadContract] = {}
    for allocation_id, row in (raw.get("contracts") or {}).items():
        status = str(row.get("status"))
        if status not in STATUSES:
            raise ValueError(f"{allocation_id}: unknown contract status {status}")
        family = row.get("reader_family")
        if family is not None and family not in READER_FAMILIES:
            raise ValueError(f"{allocation_id}: unknown reader family {family}")
        semantics = {key: row.get(key) for key in REQUIRED_SEMANTIC_FIELDS}
        capabilities = {key: row.get(key) for key in CAPABILITY_FIELDS}
        contracts[str(allocation_id)] = ReadContract(
            allocation_id=str(allocation_id), status=status, reader_family=family,
            semantics=semantics, capabilities=capabilities, notes=row.get("notes"),
        )
    return contracts


def stage_eligibility(
    allocation_id: str,
    contract: ReadContract | None,
    *,
    envelope: Mapping[str, Any],
    ceilings: Any | None,
    implemented_families: frozenset[str],
) -> dict[str, Any]:
    """Decide whether an allocation belongs in a byte-bounded staged run.

    The test is about physical cost, not admitted records.  Two beliefs that
    look like bounds are not:

    * a streaming reader — it consumes bytes that some adapter already pulled in
      full, so it bounds nothing about the transfer;
    * a pinned unit size — it says how large a unit is, not that the planner can
      pick one that fits.  A cover rule admits its first ranked unit whatever
      its size, so a 1.9 MB allocation can legally select a 7.9 GB artifact.

    What remains is a physical envelope that is both *known* before any I/O and
    *inside the ceilings the stage declared*.  The alternative branch is an
    adapter that can abort a partial transfer deterministically — reachable
    since ``http_range_snapshot``, but only for containers whose byte prefix
    decodes to whole records.  Range support belongs to the server and
    prefix-decodability to the format; a Parquet object can be range-fetched and
    is still unboundable, so both are required and neither is inferred from the
    other.
    """

    reasons: list[str] = []
    if contract is not None and contract.status == STATUS_BLOCKED_GATED:
        reasons.append(REASON_GATED)
    elif contract is None or contract.status == STATUS_BLOCKED_PENDING_REPIN:
        reasons.append(REASON_BLOCKED_MANIFEST if contract else REASON_NO_CONTRACT)
    elif contract.status != STATUS_FROZEN:
        reasons.append(REASON_NO_CONTRACT)
    if contract is None or contract.reader_family not in implemented_families:
        reasons.append(REASON_NO_READER)

    capabilities = dict(contract.capabilities) if contract else {}
    reader_streams = bool(capabilities.get("streaming_ingest"))
    reader_stops = bool(capabilities.get("early_stop_safe"))
    acq_streams = bool(envelope.get("streaming_transport"))
    acq_aborts = bool(envelope.get("acquisition_early_abort_safe"))
    # Boundedness is a capability with classes, not a single format test. A
    # Parquet object is not prefix-decodable and is boundable through its own
    # footer, so the question is whether SOME implemented class covers this
    # container -- never whether its bytes happen to decode from the front.
    prefix_decodable = bool(contract and contract.reader_family in PREFIX_DECODABLE_FAMILIES)
    structurally_addressable = bool(
        contract and contract.reader_family in STRUCTURALLY_ADDRESSABLE_FAMILIES)
    boundable_format = prefix_decodable or structurally_addressable
    deterministic_stop = (acq_streams and acq_aborts and reader_streams and reader_stops
                          and boundable_format)

    transfer_known = bool(envelope.get("transfer_envelope_known"))
    material_known = bool(envelope.get("materialization_envelope_known"))
    envelope_known = transfer_known and material_known
    within = False
    if ceilings is None:
        reasons.append(REASON_NO_CEILINGS)
    elif envelope_known:
        # Cold-cache transfer, and only bytes this stage newly writes. An
        # artifact that was already resident costs no new disk, so charging the
        # stage for it would defer allocations for a cost they do not incur.
        within = (
            int(envelope.get("cold_cache_transfer_bytes") or 0) <= ceilings.allocation_network_ceiling_bytes
            and int(envelope.get("new_materialized_bytes") or 0) <= ceilings.allocation_new_disk_ceiling_bytes
        )
        if not within:
            reasons.append(REASON_ENVELOPE_EXCEEDS)
    if not envelope_known and not deterministic_stop:
        reasons.append(REASON_ENVELOPE_UNKNOWN)
    if not ((envelope_known and within) or deterministic_stop):
        reasons.append(REASON_UNBOUNDED)

    return {
        "allocation_id": allocation_id,
        "eligible": not reasons,
        "reasons": sorted(set(reasons)),
        "selection_size_pinned": bool(envelope.get("selection_size_pinned")),
        "logical_selected_bytes": envelope.get("logical_selected_bytes"),
        "transfer_envelope_known": transfer_known,
        "cold_cache_transfer_bytes": envelope.get("cold_cache_transfer_bytes"),
        "materialization_envelope_known": material_known,
        "existing_local_input_bytes": envelope.get("existing_local_input_bytes"),
        "new_materialized_bytes": envelope.get("new_materialized_bytes"),
        "admitted_corpus_bytes_limit": envelope.get("admitted_corpus_bytes_limit"),
        "streaming_ingest": reader_streams,
        "early_stop_safe": reader_stops,
        "streaming_transport": acq_streams,
        "acquisition_early_abort_safe": acq_aborts,
        "deterministic_stop_rule": deterministic_stop,
        "acquisition_bounded": (envelope_known and within) or deterministic_stop,
    }


def apply_contract(contract: ReadContract, *, origin: Any, row: Mapping[str, Any],
                   source_revision: str | None = None) -> dict[str, Any] | None:
    """Project one raw reader row into a canonical mapping, or drop it.

    This is the only place corpus semantics are applied, and every decision it
    makes is read from the frozen contract rather than inferred from the row:
    which field carries the document, which rows are out of scope, what the
    record's identity is, and which metadata survives.  Returning ``None`` means
    the contract deliberately excludes this row.

    A contract that has not been reviewed raises rather than guessing, because a
    guess here produces a pipeline that runs perfectly on the wrong corpus.
    """

    contract.require_usable()
    semantics = contract.semantics

    ignore = semantics.get("ignore") or {}
    for key, values in (ignore.get("field_values") or {}).items():
        if row.get(key) in values:
            return None

    content = None
    for name in semantics.get("content_fields") or ():
        value = row.get(name)
        if isinstance(value, str) and value != "":
            content = value
            break
    if content is None:
        # A frozen contract naming fields that are absent means the payload is
        # not what the contract was reviewed against; that is a stop condition.
        raise ValueError(
            f"{contract.allocation_id}: no content field from "
            f"{list(semantics.get('content_fields') or ())} is present in this row; "
            "the payload does not match the frozen contract"
        )

    projected: dict[str, Any] = {"content": content}
    for name in semantics.get("metadata_kept") or ():
        if name in row:
            projected[name] = row[name]

    split = semantics.get("split") or {}
    if isinstance(split, Mapping) and split.get("assign"):
        projected["split"] = str(split["assign"])

    # Record identity is the contract's job, so it is computed here rather than
    # left to a fallback that hashes whatever fields happen to be present. The
    # origin participates: two byte-identical rows from different containers are
    # different records, and only the contract knows whether that matters.
    grouping = semantics.get("document_grouping") or {}
    identity_spec = semantics.get("record_identity") or {}
    origin_dict = origin.to_dict() if hasattr(origin, "to_dict") else {"origin": str(origin)}
    identity_fields = {name: row.get(name) for name in (identity_spec.get("fields") or ())}
    if identity_spec.get("require_nonempty"):
        empty = sorted(name for name, value in identity_fields.items()
                       if value is None or (isinstance(value, str) and not value.strip()))
        if empty:
            raise ValueError(
                f"{contract.allocation_id}: the frozen contract requires {', '.join(empty)} to "
                "identify a record, and this row does not carry it; a row that cannot be "
                "identified is a stop condition, not something to hash around")

    # How much of the origin enters the identity. `unit_row` is the default and
    # the strictest: two byte-identical rows at different positions stay
    # distinct. `unit` trusts the source's own id to be unique within a unit,
    # which is the right choice when the id is a publisher-assigned key and the
    # row's position is an artefact of how much of the container was fetched.
    origin_scope = str(identity_spec.get("origin_scope")
                       or ("unit_row" if identity_spec.get("include_origin", True) else "none"))
    if origin_scope == "unit_row":
        origin_part: Any = origin_dict
    elif origin_scope == "unit":
        origin_part = {"container": origin_dict.get("container"),
                       "member": origin_dict.get("member")}
    elif origin_scope == "none":
        origin_part = None
    else:
        raise ValueError(f"{contract.allocation_id}: unknown origin_scope {origin_scope!r}")

    identity_payload = {
        "allocation_id": contract.allocation_id,
        "parser_version": semantics.get("parser_version"),
        "grouping_unit": grouping.get("unit"),
        "fields": identity_fields,
        "origin": origin_part,
    }
    if identity_spec.get("include_source_revision"):
        # Scopes identity to a manifest revision. That makes a re-pin re-issue
        # every document_id for the source, which is the price of guaranteeing
        # no collision across revisions -- and it means cross-revision dedup has
        # to work on content, not on this id.
        identity_payload["source_revision"] = source_revision
    projected["document_id"] = hashlib.blake2b(
        json.dumps(identity_payload, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode("utf-8"),
        digest_size=16,
    ).hexdigest()
    # A member appears only when the container has one. A plain shard has no
    # inner path, and "#None" would read as a member literally named None.
    member = origin_dict.get("member")
    projected["provenance_chain"] = [
        contract.allocation_id,
        f"{origin_dict.get('container')}"
        + (f"#{member}" if member is not None else "")
        + f"@{origin_dict.get('row_index')}",
    ]
    return projected


def contract_coverage(
    allocation_ids: list[str],
    contracts: Mapping[str, ReadContract],
    implemented_families: frozenset[str],
) -> dict[str, Any]:
    """Report how far the payload-to-record path actually reaches."""

    frozen: list[str] = []
    needs_review: list[str] = []
    blocked: list[str] = []
    gated: list[str] = []
    missing: list[str] = []
    with_reader: list[str] = []
    for allocation_id in allocation_ids:
        contract = contracts.get(allocation_id)
        if contract is None:
            missing.append(allocation_id)
            continue
        if contract.status == STATUS_FROZEN:
            frozen.append(allocation_id)
        elif contract.status == STATUS_BLOCKED_PENDING_REPIN:
            blocked.append(allocation_id)
        elif contract.status == STATUS_BLOCKED_GATED:
            gated.append(allocation_id)
        else:
            needs_review.append(allocation_id)
        if contract.reader_family in implemented_families:
            with_reader.append(allocation_id)
    return {
        "total": len(allocation_ids),
        "read_contracts_frozen": sorted(frozen),
        "read_contracts_needs_review": sorted(needs_review),
        "read_contracts_blocked_pending_repin": sorted(blocked),
        "read_contracts_blocked_gated": sorted(gated),
        "read_contracts_missing": sorted(missing),
        "payload_readers_available": sorted(with_reader),
        # An allocation is only end-to-end when its contract is frozen *and* the
        # reader family that contract names is implemented.
        "end_to_end_ready": sorted(set(frozen) & set(with_reader)),
    }


__all__ = [
    "ACQUISITION_CAPABILITY_FIELDS", "CAPABILITY_FIELDS", "CONTRACT_VERSION", "DATA_SUFFIXES",
    "REASON_GATED", "STATUS_BLOCKED_GATED",
    "READER_CAPABILITY_FIELDS", "READER_FAMILIES", "REASON_BLOCKED_MANIFEST",
    "REASON_ENVELOPE_EXCEEDS", "REASON_ENVELOPE_UNKNOWN", "REASON_NO_CEILINGS",
    "REASON_NO_CONTRACT", "REASON_NO_READER", "REASON_UNBOUNDED",
    "REQUIRED_SEMANTIC_FIELDS", "STATUSES", "STATUS_BLOCKED_PENDING_REPIN", "STATUS_FROZEN",
    "STATUS_NEEDS_REVIEW", "ReadContract", "apply_contract", "contract_coverage",
    "derive_reader_family",
    "load_read_contracts", "manifest_data_paths", "stage_eligibility",
]
