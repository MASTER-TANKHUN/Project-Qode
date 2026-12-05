"""Bounded HF acquisition, tested on every way the bound can be lost.

An HF ``resolve`` URL answers 302 to a CDN, and that hop is where a bounded
acquisition quietly becomes a full download: a CDN that ignores Range answers
200, and a client following redirects transparently streams the whole object
while every local variable still says "prefix". Each test below is one server
that misbehaves in exactly one way, because a single well-behaved server proves
only that the happy path works.
"""

from __future__ import annotations

import http.server
import threading

import pytest

from data_pipeline.m17_evidence_fetch import BoundedFetchError, NetworkBudget
from data_pipeline.m17_hf_range import (
    RangeLostInRedirect, hf_range_get, resolve_url,
)

OBJECT = b"".join(f'{{"id": "{index}", "text": "row {index}"}}\n'.encode()
                  for index in range(2000))
COMMIT = "af9c13333eb981300149d5ca60a8e9d659b276b9"


def _serve(handler_cls):
    server = http.server.HTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class _Base(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def _range(self):
        header = self.headers.get("Range")
        if not header:
            return None
        first, _, last = header.split("=", 1)[1].partition("-")
        start = int(first)
        end = int(last) if last else len(OBJECT) - 1
        return start, min(end, len(OBJECT) - 1)


class Honest(_Base):
    """Answers Range correctly, as huggingface.co does."""

    def do_GET(self) -> None:  # noqa: N802
        window = self._range()
        if window is None:
            self.send_response(200)
            body = OBJECT
        else:
            start, end = window
            body = OBJECT[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(OBJECT)}")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", '"abc"')
        self.send_header("x-repo-commit", COMMIT)
        self.end_headers()
        self.wfile.write(body)


class RedirectsToHonest(_Base):
    """resolve/ -> CDN, the shape huggingface.co actually has."""

    cdn = ""

    def do_GET(self) -> None:  # noqa: N802
        self.send_response(302)
        self.send_header("Location", f"{self.cdn}/cdn/object")
        self.send_header("Content-Length", "0")
        self.end_headers()


class RedirectsToRangeIgnoring(_Base):
    """The dangerous CDN: 200 with the whole object, whatever was asked."""

    served = 0

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/cdn"):
            type(self).served += len(OBJECT)
            self.send_response(200)
            self.send_header("Content-Length", str(len(OBJECT)))
            self.end_headers()
            self.wfile.write(OBJECT)
            return
        self.send_response(302)
        self.send_header("Location", "/cdn/object")
        self.send_header("Content-Length", "0")
        self.end_headers()


class MalformedContentRange(_Base):
    def do_GET(self) -> None:  # noqa: N802
        start, end = self._range()
        body = OBJECT[start:end + 1]
        self.send_response(206)
        self.send_header("Content-Range", "bytes 0-oops/???")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class NoContentRange(_Base):
    def do_GET(self) -> None:  # noqa: N802
        start, end = self._range()
        body = OBJECT[start:end + 1]
        self.send_response(206)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class WrongCommit(Honest):
    def do_GET(self) -> None:  # noqa: N802
        start, end = self._range()
        body = OBJECT[start:end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(OBJECT)}")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("x-repo-commit", "0" * 40)
        self.end_headers()
        self.wfile.write(body)


class RedirectLoop(_Base):
    def do_GET(self) -> None:  # noqa: N802
        self.send_response(302)
        self.send_header("Location", "/loop")
        self.send_header("Content-Length", "0")
        self.end_headers()


@pytest.fixture()
def honest():
    server = _serve(Honest)
    yield f"http://127.0.0.1:{server.server_port}/object"
    server.shutdown()


def _url(handler_cls):
    server = _serve(handler_cls)
    return f"http://127.0.0.1:{server.server_port}/object", server


def test_a_bounded_read_returns_only_what_it_asked_for(honest) -> None:
    evidence = hf_range_get(honest, spec="0-999", cap_bytes=1000, expect_total=len(OBJECT),
                            expect_revision=COMMIT, retain=True)
    assert evidence.bytes_received == 1000
    assert evidence.body == OBJECT[:1000]
    assert evidence.total_object_bytes == len(OBJECT)
    assert evidence.repo_commit == COMMIT
    assert not evidence.redirected


def test_a_cdn_that_ignores_range_is_refused_rather_than_streamed() -> None:
    """The failure the whole module exists for.

    Following the redirect transparently would have downloaded the object in
    full while the caller still believed it had asked for a prefix.
    """

    url, server = _url(RedirectsToRangeIgnoring)
    RedirectsToRangeIgnoring.served = 0
    try:
        with pytest.raises(RangeLostInRedirect, match="the Range did not survive"):
            hf_range_get(url, spec="0-999", cap_bytes=1000)
    finally:
        server.shutdown()


def test_the_redirect_chain_is_recorded_as_evidence() -> None:
    """A bounded read through a CDN has to be able to say which host served it."""

    cdn = _serve(Honest)
    RedirectsToHonest.cdn = f"http://127.0.0.1:{cdn.server_port}"
    url, server = _url(RedirectsToHonest)
    try:
        evidence = hf_range_get(url, spec="0-499", cap_bytes=500, expect_total=len(OBJECT))
        assert evidence.redirected
        assert [hop.status for hop in evidence.chain] == [302, 206]
        assert evidence.chain[1].host_changed
        assert all(hop.range_sent == "bytes=0-499" for hop in evidence.chain), (
            "the Range must be re-attached at every hop, not only the first")
        assert evidence.final_url != evidence.url
    finally:
        server.shutdown()
        cdn.shutdown()


def test_a_malformed_content_range_is_refused() -> None:
    url, server = _url(MalformedContentRange)
    try:
        with pytest.raises(BoundedFetchError, match="Content-Range"):
            hf_range_get(url, spec="0-99", cap_bytes=100)
    finally:
        server.shutdown()


def test_a_206_without_a_content_range_is_refused() -> None:
    """206 alone asserts nothing about which bytes arrived."""

    url, server = _url(NoContentRange)
    try:
        with pytest.raises(BoundedFetchError, match="without a Content-Range"):
            hf_range_get(url, spec="0-99", cap_bytes=100)
    finally:
        server.shutdown()


def test_an_object_of_the_wrong_length_is_refused(honest) -> None:
    with pytest.raises(BoundedFetchError, match="was pinned"):
        hf_range_get(honest, spec="0-99", cap_bytes=100, expect_total=len(OBJECT) + 1)


def test_a_revision_that_moved_under_the_pin_is_refused() -> None:
    url, server = _url(WrongCommit)
    try:
        with pytest.raises(BoundedFetchError, match="moved under the pin"):
            hf_range_get(url, spec="0-99", cap_bytes=100, expect_revision=COMMIT)
    finally:
        server.shutdown()


def test_a_redirect_loop_is_refused_rather_than_followed() -> None:
    url, server = _url(RedirectLoop)
    try:
        with pytest.raises(BoundedFetchError, match="revisits"):
            hf_range_get(url, spec="0-99", cap_bytes=100)
    finally:
        server.shutdown()


def test_the_allocation_ceiling_refuses_before_the_request_is_made(honest) -> None:
    """Fail closed, not fail after paying."""

    budget = NetworkBudget(ceiling_bytes=500)
    with pytest.raises(BoundedFetchError, match="left in this allocation's ceiling"):
        hf_range_get(honest, spec="0-999", cap_bytes=1000, budget=budget)
    assert budget.spent_bytes == 0
    assert budget.requests_made == 0


def test_the_ceiling_is_cumulative_across_requests(honest) -> None:
    """Two reads under one allocation share one budget, as HPLT's bug taught."""

    budget = NetworkBudget(ceiling_bytes=1500)
    hf_range_get(honest, spec="0-999", cap_bytes=1000, budget=budget)
    assert budget.remaining() == 500
    with pytest.raises(BoundedFetchError):
        hf_range_get(honest, spec="1000-1999", cap_bytes=1000, budget=budget)
    assert budget.spent_bytes == 1000, "the refused request must not be charged"


def test_a_body_longer_than_the_cap_is_dropped_mid_stream(honest) -> None:
    """A server may answer 206 with more than was asked; the client still stops."""

    evidence = hf_range_get(honest, spec=f"0-{len(OBJECT) - 1}", cap_bytes=256, retain=True)
    assert evidence.bytes_received == 256
    assert evidence.aborted_early
    assert evidence.body == OBJECT[:256]


def test_the_resolve_url_is_built_from_the_pinned_revision() -> None:
    url = resolve_url("HuggingFaceFW/fineweb-2", COMMIT, "data/tha_Thai/train/000_00000.parquet")
    assert url == ("https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/"
                   f"{COMMIT}/data/tha_Thai/train/000_00000.parquet")
    assert "/main/" not in url, "a branch name is not a pin"
