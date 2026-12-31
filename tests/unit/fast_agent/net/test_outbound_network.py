"""Contract tests for the guarded network boundary. No external network required."""

from __future__ import annotations

import asyncio
import hashlib
import socket
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import httpcore2
import httpx2
import pytest

from fast_agent.net import (
    BoundedFetchLimits,
    FetchError,
    NetworkPolicyError,
    OutboundNetworkPolicy,
    SafeAsyncHTTPTransport,
    compute_sha256_digest,
    fetch_document,
    fetch_optional_document,
    inspect_private_origin,
    normalize_http_origin,
    post_json_document,
    reject_inline_digest,
    resolve_and_validate_host,
    verify_digest,
)

DEFAULT = OutboundNetworkPolicy()


def _dns(monkeypatch: pytest.MonkeyPatch, *ips: str) -> AsyncMock:
    answers = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443)) for ip in ips]
    resolver = AsyncMock(return_value=answers)
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolver)
    return resolver


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ip",
    [
        "169.254.169.254",
        "0.0.0.0",
        "224.0.0.1",
        "240.0.0.1",
        "127.0.0.1",
        "::",
        "::ffff:127.0.0.1",
        "::ffff:169.254.1.1",
        "fe80::1",
        "ff02::1",
    ],
)
async def test_forbidden_answer_blocks_entire_set_even_with_private_exception(monkeypatch, ip):
    _dns(monkeypatch, "8.8.8.8", ip)
    policy = OutboundNetworkPolicy(allowed_private_origins=frozenset({"https://site.test"}))
    with pytest.raises(NetworkPolicyError):
        await resolve_and_validate_host("site.test", 443, scheme="https", policy=policy)


@pytest.mark.asyncio
async def test_loopback_only_accepts_loopback(monkeypatch):
    policy = OutboundNetworkPolicy(allowed_local_origins=frozenset({"http://localhost"}))
    _dns(monkeypatch, "::1", "127.0.0.1")
    assert await resolve_and_validate_host("localhost", 80, scheme="http", policy=policy) == (
        "::1",
        "127.0.0.1",
    )
    _dns(monkeypatch, "::1", "8.8.8.8")
    with pytest.raises(NetworkPolicyError, match="non-loopback"):
        await resolve_and_validate_host("localhost", 80, scheme="http", policy=policy)


@pytest.mark.asyncio
async def test_authority_applies_only_to_exact_https_origin(monkeypatch):
    _dns(monkeypatch, "::ffff:10.1.2.3", "fc00::1")
    origin = normalize_http_origin("https://Site.test:443/api")
    notice = await inspect_private_origin(origin)
    assert notice and notice.addresses == ("10.1.2.3", "fc00::1")
    assert await inspect_private_origin(origin, [origin]) is None
    model = OutboundNetworkPolicy(ephemeral_private_origins=frozenset({origin}))
    human = replace(model, authority="human_interactive")
    with pytest.raises(NetworkPolicyError):
        await resolve_and_validate_host("site.test", 443, scheme="https", policy=model)
    assert (
        await resolve_and_validate_host("site.test", 443, scheme="https", policy=human)
        == notice.addresses
    )
    with pytest.raises(NetworkPolicyError):
        await resolve_and_validate_host("site.test", 444, scheme="https", policy=human)


@pytest.mark.asyncio
async def test_single_dns_resolution_literal_fallback_original_tls_hostname(monkeypatch):
    resolver = _dns(monkeypatch, "1.1.1.1", "8.8.8.8")
    stream = Mock(spec=httpcore2.AsyncNetworkStream)
    stream.start_tls.return_value = stream
    stream.read.return_value = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"
    dial = AsyncMock(side_effect=[httpcore2.ConnectTimeout("Timeout"), stream])
    monkeypatch.setattr(httpcore2.AnyIOBackend, "connect_tcp", dial)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.test")
    document = await fetch_document("https://site.test/data", policy=DEFAULT)
    assert document.body == b"ok"
    resolver.assert_awaited_once_with("site.test", 443, type=socket.SOCK_STREAM)
    assert [call.args[0] for call in dial.await_args_list] == ["1.1.1.1", "8.8.8.8"]
    assert stream.start_tls.await_args.kwargs["server_hostname"] == "site.test"
    assert stream.start_tls.await_args.kwargs["ssl_context"].check_hostname


@pytest.mark.asyncio
async def test_transport_rejects_url_credentials_before_dns(monkeypatch):
    resolver = _dns(monkeypatch, "8.8.8.8")
    async with httpx2.AsyncClient(transport=SafeAsyncHTTPTransport()) as client:
        with pytest.raises(NetworkPolicyError, match="credentials"):
            await client.get("https://user:pass@site.test")
    resolver.assert_not_awaited()


@pytest.mark.asyncio
async def test_redirect_headers_post_and_digest(monkeypatch):
    requests = []

    async def handle(self, request):
        requests.append(request)
        if request.url.path == "/start":
            return httpx2.Response(307, headers={"location": "/same"})
        if request.url.path == "/same":
            return httpx2.Response(303, headers={"location": "https://other.test/end"})
        return httpx2.Response(200, content=b"done")

    monkeypatch.setattr(SafeAsyncHTTPTransport, "handle_async_request", handle)
    sensitive = {"Authorization": "secret", "X-HF-Authorization": "secret", "Cookie": "a=b"}
    doc = await post_json_document(
        "https://site.test/start",
        {"a": 1},
        policy=DEFAULT,
        headers=sensitive,
    )
    assert [req.method for req in requests] == ["POST", "POST", "GET"]
    assert requests[1].content == requests[0].content
    assert all(key in requests[1].headers for key in sensitive)
    assert all(key not in requests[2].headers for key in sensitive)
    assert doc.redirect_chain == ("https://site.test/same", "https://other.test/end")
    assert doc.url == "https://other.test/end"
    assert doc.requested_url == "https://site.test/start"
    assert doc.body == b"done"


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["https://10.0.0.2/", "http://localhost:8888/"])
async def test_redirect_cannot_inherit_interactive_exceptions(monkeypatch, target):
    policy = OutboundNetworkPolicy(
        authority="human_interactive",
        allow_any_loopback=True,
        ephemeral_private_origins=frozenset({"https://10.0.0.2"}),
    )
    redirect = AsyncMock(return_value=httpx2.Response(302, headers={"Location": target}))
    monkeypatch.setattr(SafeAsyncHTTPTransport, "handle_async_request", redirect)
    with pytest.raises(NetworkPolicyError):
        await fetch_optional_document("https://site.test", policy=policy)
    redirect.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [404, 410, 401, 403, 405, 500, 503])
async def test_optional_only_swallows_missing(monkeypatch, status):
    monkeypatch.setattr(
        SafeAsyncHTTPTransport,
        "handle_async_request",
        AsyncMock(return_value=httpx2.Response(status)),
    )
    if status in {404, 410}:
        assert await fetch_optional_document("https://site.test", policy=DEFAULT) is None
    else:
        with pytest.raises(FetchError) as exc:
            await fetch_optional_document("https://site.test", policy=DEFAULT)
        assert exc.value.status_code == status


@pytest.mark.asyncio
async def test_redirect_limit_and_timeout(monkeypatch):
    async def loop(self, request):
        return httpx2.Response(302, headers={"Location": "/loop"})

    monkeypatch.setattr(SafeAsyncHTTPTransport, "handle_async_request", loop)
    with pytest.raises(FetchError, match="redirects"):
        await fetch_document("https://site.test", policy=replace(DEFAULT, max_redirects=1))
    monkeypatch.setattr(
        SafeAsyncHTTPTransport,
        "handle_async_request",
        AsyncMock(side_effect=httpx2.ConnectTimeout("timeout")),
    )
    with pytest.raises(FetchError, match="timed out"):
        await fetch_optional_document("https://site.test", policy=DEFAULT)


class _Chunks(httpx2.AsyncByteStream):
    async def __aiter__(self):
        yield b"abc"
        yield b"def"


@pytest.mark.asyncio
@pytest.mark.parametrize("algorithm", ["sha256", "sha384", "sha512"])
async def test_stream_byte_cap_and_digest(monkeypatch, algorithm):
    async def stream(self, request):
        return httpx2.Response(200, stream=_Chunks())

    monkeypatch.setattr(SafeAsyncHTTPTransport, "handle_async_request", stream)
    digest = f"{algorithm}:{hashlib.new(algorithm, b'abcdef').hexdigest()}"
    assert verify_digest(b"abcdef", digest) == digest
    url = "https://site.test"
    doc = await fetch_document(url, policy=DEFAULT, expected_digest=digest)
    assert doc.body == b"abcdef"
    with pytest.raises(FetchError, match="5 bytes"):
        await fetch_optional_document(url, policy=DEFAULT, limits=BoundedFetchLimits(max_bytes=5))
    with pytest.raises(ValueError, match="mismatch"):
        await fetch_document(url, policy=DEFAULT, expected_digest=compute_sha256_digest(b"wrong"))


def test_reject_unverifiable_digest():
    for digest in ("md5:abc", "sha256:0", "sha256", "sha512:" + "x" * 128):
        with pytest.raises(ValueError):
            verify_digest(b"", digest)
    with pytest.raises(ValueError, match="inline JSON"):
        reject_inline_digest(compute_sha256_digest(b""))


@pytest.mark.asyncio
async def test_malformed_redirect_is_not_a_missing_optional_document(monkeypatch):
    response = httpx2.Response(302, headers={"Location": "https://[broken"})
    monkeypatch.setattr(
        SafeAsyncHTTPTransport, "handle_async_request", AsyncMock(return_value=response)
    )
    with pytest.raises((NetworkPolicyError, FetchError)):
        await fetch_optional_document("https://site.test", policy=DEFAULT)


@pytest.mark.asyncio
async def test_configured_local_redirect_keeps_only_explicit_exception(monkeypatch):
    policy = OutboundNetworkPolicy(allowed_local_origins=frozenset({"http://localhost:8080"}))

    async def redirect(self, request):
        if request.url.host == "site.test":
            return httpx2.Response(302, headers={"Location": "http://localhost:8080/doc"})
        return httpx2.Response(200, content=b"ok")

    monkeypatch.setattr(SafeAsyncHTTPTransport, "handle_async_request", redirect)
    document = await fetch_document("https://site.test", policy=policy)
    assert document.body == b"ok"
    assert document.url == "http://localhost:8080/doc"


@pytest.mark.asyncio
async def test_automatic_redirect_chain_strips_secrets_and_does_not_regrant_private_origin(
    monkeypatch,
):
    origin = "https://10.0.0.2"
    policy = OutboundNetworkPolicy(
        authority="human_interactive",
        ephemeral_private_origins=frozenset({origin}),
        source_origin=origin,
    )
    _dns(monkeypatch, "10.0.0.2")
    sent = []
    original = httpcore2.AsyncConnectionPool.handle_async_request

    async def handle(pool, request):
        sent.append(httpx2.Headers(request.headers))
        if len(sent) <= 2:
            target = "https://other.test/path" if len(sent) == 1 else origin
            return httpcore2.Response(302, headers={"Location": target}, content=b"")
        return await original(pool, request)

    monkeypatch.setattr(httpcore2.AsyncConnectionPool, "handle_async_request", handle)
    sensitive = {"Authorization": "secret", "X-HF-Authorization": "secret", "Cookie": "a=b"}
    async with httpx2.AsyncClient(
        transport=SafeAsyncHTTPTransport(policy), trust_env=False, follow_redirects=True
    ) as client:
        with pytest.raises(NetworkPolicyError, match="non-global"):
            await client.get(origin, headers=sensitive)
    assert len(sent) == 3
    assert all(name in sent[0] for name in sensitive)
    assert all(name not in hop for hop in sent[1:] for name in sensitive)


@pytest.mark.asyncio
async def test_post_redirect_cannot_forward_query_to_another_origin(monkeypatch):
    handle = AsyncMock(
        return_value=httpx2.Response(307, headers={"Location": "https://other.test"})
    )
    monkeypatch.setattr(SafeAsyncHTTPTransport, "handle_async_request", handle)
    with pytest.raises(FetchError, match="across origins"):
        await post_json_document("https://site.test", {"text": "query"}, policy=DEFAULT)
    handle.assert_awaited_once()


@pytest.mark.asyncio
async def test_unsolicited_content_encoding_is_not_decompressed(monkeypatch):
    response = httpx2.Response(200, headers={"Content-Encoding": "gzip"}, stream=_Chunks())
    monkeypatch.setattr(
        SafeAsyncHTTPTransport, "handle_async_request", AsyncMock(return_value=response)
    )
    with pytest.raises(FetchError, match="compressed"):
        await fetch_document("https://site.test", policy=DEFAULT)


@pytest.mark.asyncio
async def test_ipv6_loopback_literal_requires_explicit_local_permission(monkeypatch):
    _dns(monkeypatch, "::1")
    with pytest.raises(NetworkPolicyError):
        await resolve_and_validate_host("::1", 443, scheme="https", policy=DEFAULT)
    policy = OutboundNetworkPolicy(allowed_local_origins=frozenset({"https://[::1]"}))
    assert await resolve_and_validate_host("::1", 443, scheme="https", policy=policy) == ("::1",)
