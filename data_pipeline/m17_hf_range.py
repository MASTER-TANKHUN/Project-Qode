"""Bounded acquisition from Hugging Face, as one capability rather than seven re-pins.

Seven of the eight prefix-decodable allocations in this recipe are served by
``hf_dataset_revision``, which fetches whole files.  Making each of them bounded
by re-pinning it onto a bespoke object manifest, the way ``thai_hplt3`` was,
would be seven manifests carrying one idea.  The idea is that an HF ``resolve``
URL answers Range requests, which every evidence batch in this milestone has
already demonstrated with a 206.

What makes this worth its own module is the redirect.  ``resolve/`` does not
serve bytes: it answers 302 to a CDN, and that hop is precisely where a bounded
acquisition quietly becomes a full download.  A CDN that ignores ``Range``
answers 200 and a client that follows redirects transparently will happily
stream the whole object while every local variable still says "prefix".  So the
chain is followed explicitly, one hop at a time, the Range header is re-attached
at each hop and asserted to have survived, and the chain itself is recorded as
evidence.

Every refusal here is fail-closed and none has a fallback:

    200 to a ranged request            the server ignored the bound
    a status that is neither 200/206   an unranged answer of unknown shape
    malformed or absent Content-Range  the bound cannot be verified
    total length not the pinned one    a different object, or a republished one
    x-repo-commit not the pinned one   the revision moved under the pin
    more bytes than the cap            the connection is dropped mid-body
    a redirect chain that loops        or exceeds the declared hop limit
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import requests

from .m17_evidence_fetch import BoundedFetchError, NetworkBudget, _parse_content_range

HF_RANGE_ADAPTER = "hf_range_snapshot"
MAX_REDIRECTS = 5
_CHUNK = 1 << 16


class RangeLostInRedirect(BoundedFetchError):
    """A hop in the redirect chain answered as though no Range had been sent."""


def resolve_url(repo_id: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{path}"


@dataclass(frozen=True)
class RedirectHop:
    """One hop, recorded whether or not it was the one that served bytes."""

    url: str
    status: int
    location: str | None
    range_sent: str
    host_changed: bool

    def to_dict(self) -> dict[str, Any]:
        return {"url": self.url, "status": self.status, "location": self.location,
                "range_sent": self.range_sent, "host_changed": self.host_changed}


@dataclass(frozen=True)
class HFRangeEvidence:
    """A bounded HF read, with the whole chain that produced it."""

    url: str
    final_url: str
    requested_range: str
    content_range: str
    total_object_bytes: int
    bytes_received: int
    sha256: str
    etag: str | None
    last_modified: str | None
    repo_commit: str | None
    chain: tuple[RedirectHop, ...] = ()
    body: bytes | None = None
    aborted_early: bool = False

    @property
    def redirected(self) -> bool:
        return len(self.chain) > 1

    def to_dict(self) -> dict[str, Any]:
        return {"url": self.url, "final_url": self.final_url,
                "requested_range": self.requested_range, "content_range": self.content_range,
                "total_object_bytes": self.total_object_bytes,
                "bytes_received": self.bytes_received, "sha256": self.sha256,
                "etag": self.etag, "last_modified": self.last_modified,
                "repo_commit": self.repo_commit, "aborted_early": self.aborted_early,
                "redirect_hops": [hop.to_dict() for hop in self.chain]}


def hf_range_get(url: str, *, spec: str, cap_bytes: int, budget: NetworkBudget | None = None,
                 expect_total: int | None = None, expect_revision: str | None = None,
                 timeout: int = 60, retain: bool = False,
                 session: requests.Session | None = None,
                 max_redirects: int = MAX_REDIRECTS) -> HFRangeEvidence:
    """Fetch one byte range through the redirect chain, refusing every loose end."""

    if budget is not None and cap_bytes > budget.remaining():
        raise BoundedFetchError(
            f"a cap of {cap_bytes:,} exceeds the {budget.remaining():,} bytes left in this "
            "allocation's ceiling")

    http = session or requests
    headers = {"Range": f"bytes={spec}", "Accept-Encoding": "identity"}
    chain: list[RedirectHop] = []
    seen: set[str] = set()
    current = url

    while True:
        if current in seen:
            raise BoundedFetchError(f"{url}: redirect chain revisits {current}")
        seen.add(current)
        response = http.get(current, headers=headers, stream=True, timeout=timeout,
                            allow_redirects=False)
        location = response.headers.get("Location")
        host_changed = _host(current) != _host(url)
        chain.append(RedirectHop(url=current, status=response.status_code, location=location,
                                 range_sent=headers["Range"], host_changed=host_changed))

        if response.status_code in (301, 302, 303, 307, 308):
            response.close()
            if not location:
                raise BoundedFetchError(
                    f"{current}: {response.status_code} with no Location to follow")
            if len(chain) > max_redirects:
                raise BoundedFetchError(
                    f"{url}: more than {max_redirects} redirects; refusing to keep following "
                    "a chain whose end is not pinned")
            current = requests.compat.urljoin(current, location)
            continue
        break

    try:
        if response.status_code == 200:
            # The failure this module exists for. At this point the body is the
            # whole object and the connection is still open; it is dropped
            # unread rather than "just taking the first N bytes", because a
            # response that ignored the bound is not evidence of anything.
            raise RangeLostInRedirect(
                f"{current}: answered 200 to a ranged request"
                + (f" after {len(chain) - 1} redirect(s) from {url}" if len(chain) > 1 else "")
                + "; the Range did not survive and honouring this would transfer the whole "
                  "object")
        if response.status_code != 206:
            raise BoundedFetchError(
                f"{current}: expected 206 for a ranged request, got {response.status_code}")

        raw_range = response.headers.get("Content-Range")
        if not raw_range:
            raise BoundedFetchError(
                f"{current}: 206 without a Content-Range; the bound cannot be verified")
        try:
            first, last, total = _parse_content_range(raw_range)
        except Exception as exc:  # noqa: BLE001 - the parser's own error is the detail
            raise BoundedFetchError(f"{current}: malformed Content-Range {raw_range!r}: {exc}")
        if first is None or last is None or total is None:
            raise BoundedFetchError(
                f"{current}: incomplete Content-Range {raw_range!r}; refusing a bound that "
                "cannot be checked")
        if expect_total is not None and total != expect_total:
            raise BoundedFetchError(
                f"{current}: object is {total:,} bytes but {expect_total:,} was pinned; this "
                "is a different object or a republished one")

        repo_commit = response.headers.get("x-repo-commit")
        if expect_revision and repo_commit and repo_commit != expect_revision:
            raise BoundedFetchError(
                f"{current}: served from commit {repo_commit} but {expect_revision} is pinned; "
                "the revision moved under the pin")

        digest = hashlib.sha256()
        kept = bytearray() if retain else None
        received = 0
        aborted = False
        for chunk in response.iter_content(_CHUNK):
            if received + len(chunk) > cap_bytes:
                chunk = chunk[:cap_bytes - received]
                aborted = True
            digest.update(chunk)
            if kept is not None:
                kept.extend(chunk)
            received += len(chunk)
            if aborted:
                break

        if budget is not None:
            budget.charge(received)

        return HFRangeEvidence(
            url=url, final_url=current, requested_range=headers["Range"],
            content_range=raw_range, total_object_bytes=total, bytes_received=received,
            sha256=digest.hexdigest(), etag=response.headers.get("ETag"),
            last_modified=response.headers.get("Last-Modified"), repo_commit=repo_commit,
            chain=tuple(chain), body=bytes(kept) if kept is not None else None,
            aborted_early=aborted)
    finally:
        response.close()


def _host(url: str) -> str:
    return requests.compat.urlparse(url).netloc


@dataclass
class HFBoundedPlan:
    """What one allocation intends to spend on HF, before it spends any of it."""

    allocation_id: str
    repo_id: str
    revision: str
    objects: Sequence[Mapping[str, Any]]
    boundedness_class: str
    max_network_bytes: int
    notes: Mapping[str, str] = field(default_factory=dict)

    def urls(self) -> list[str]:
        return [resolve_url(self.repo_id, self.revision, str(row["path"])) for row in self.objects]


__all__ = [
    "HF_RANGE_ADAPTER", "MAX_REDIRECTS", "HFBoundedPlan", "HFRangeEvidence", "RangeLostInRedirect",
    "RedirectHop", "hf_range_get", "resolve_url",
]
