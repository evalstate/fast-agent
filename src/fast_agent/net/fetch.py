"""Bounded, unauthenticated-by-default HTTP document retrieval."""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urljoin

import httpx2

from fast_agent.net.dns import validate_http_target
from fast_agent.net.transport import SafeAsyncHTTPTransport, strip_sensitive_headers

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fast_agent.net.policy import OutboundNetworkPolicy


class FetchError(RuntimeError):
    def __init__(self, reason: str, *, status_code: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class BoundedFetchLimits:
    timeout_seconds: float = 30.0
    max_bytes: int = 2 * 1024 * 1024


DOCUMENT_FETCH_LIMITS = BoundedFetchLimits()
SKILL_ARCHIVE_FETCH_LIMITS = BoundedFetchLimits(max_bytes=50 * 1024 * 1024)
MAX_UNPACKED_SKILL_BYTES = 100 * 1024 * 1024
SUPPORTED_DIGEST_ALGORITHMS = frozenset({"sha256", "sha384", "sha512"})


@dataclass(frozen=True, slots=True)
class FetchedDocument:
    url: str
    requested_url: str
    status_code: int
    content_type: str
    headers: dict[str, str]
    body: bytes
    redirect_chain: tuple[str, ...] = ()


class _BorrowedTransport(httpx2.AsyncBaseTransport):
    """Non-closing wrapper around a caller-owned ``SafeAsyncHTTPTransport``."""

    def __init__(self, inner: SafeAsyncHTTPTransport) -> None:
        self._inner = inner

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        return None


class _DigestVerifier:
    def __init__(self, digest: str) -> None:
        algorithm, sep, expected = digest.lower().partition(":")
        if not sep:
            raise ValueError("Invalid digest format (expected algorithm:hex).")
        if algorithm not in SUPPORTED_DIGEST_ALGORITHMS:
            raise ValueError(
                f"Unsupported digest algorithm '{algorithm}': SHA-256 or stronger is required."
            )
        self.hasher = hashlib.new(algorithm)
        if len(expected) != 2 * self.hasher.digest_size or not re.fullmatch("[0-9a-f]+", expected):
            raise ValueError(f"Invalid {algorithm} digest.")
        self.expected = expected

    def verify(self) -> str:
        if self.hasher.hexdigest() != self.expected:
            raise ValueError(f"Artifact {self.hasher.name} digest mismatch.")
        return f"{self.hasher.name}:{self.expected}"


def verify_digest(data: bytes, expected_digest: str | None) -> str | None:
    if expected_digest is None:
        return None
    verifier = _DigestVerifier(expected_digest)
    verifier.hasher.update(data)
    return verifier.verify()


def compute_sha256_digest(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def reject_inline_digest(digest: str | None) -> None:
    if digest is not None:
        raise ValueError("Digests verify URL-fetched bytes; inline JSON digests are not supported.")


async def _read_body(
    response: httpx2.Response,
    limits: BoundedFetchLimits,
    verifier: _DigestVerifier | None,
) -> bytes:
    # The request asks for identity. Never feed an unsolicited compressed body
    # into an unbounded HTTP content decoder before applying the byte cap.
    if response.headers.get("Content-Encoding", "identity").strip().lower() != "identity":
        raise FetchError("Unexpected compressed HTTP response.")
    data = bytearray()
    async for chunk in response.aiter_bytes():
        if len(data) + len(chunk) > limits.max_bytes:
            raise FetchError(f"Response exceeds {limits.max_bytes} bytes.")
        if verifier is not None:
            verifier.hasher.update(chunk)
        data.extend(chunk)
    if verifier is not None:
        verifier.verify()
    return bytes(data)


async def _request(
    url: str,
    *,
    policy: OutboundNetworkPolicy,
    headers: Mapping[str, str] | None,
    accept: str | None,
    limits: BoundedFetchLimits,
    expected_digest: str | None,
    method: str = "GET",
    payload: object = None,
    transport: SafeAsyncHTTPTransport | None = None,
) -> FetchedDocument:
    verifier = _DigestVerifier(expected_digest) if expected_digest is not None else None
    outgoing = httpx2.Headers(headers)
    outgoing["Accept-Encoding"] = "identity"
    if accept:
        outgoing["Accept"] = accept
    requested_url = url
    redirects: list[str] = []
    origin = validate_http_target(url, policy=policy)
    try:
        async with asyncio.timeout(limits.timeout_seconds):
            while True:
                hop_transport: httpx2.AsyncBaseTransport = (
                    _BorrowedTransport(transport)
                    if transport is not None and transport.policy == policy
                    else SafeAsyncHTTPTransport(policy=policy)
                )
                # A fresh client per hop also prevents forwarding Set-Cookie,
                # including domain cookies shared between distinct origins.
                async with (
                    httpx2.AsyncClient(
                        transport=hop_transport,
                        trust_env=False,
                        follow_redirects=False,
                        timeout=limits.timeout_seconds,
                    ) as client,
                    client.stream(
                        method,
                        url,
                        headers=outgoing,
                        json=payload,
                    ) as response,
                ):
                    status = response.status_code
                    if response.has_redirect_location:
                        if len(redirects) >= policy.max_redirects:
                            raise FetchError("Too many redirects.", status_code=status)
                        try:
                            target = urljoin(str(response.url), response.headers["location"])
                        except ValueError as exc:
                            raise FetchError(
                                "Invalid redirect target.", status_code=status
                            ) from exc
                        target_origin = policy.validate_origin(target)
                        if target_origin != origin:
                            policy = policy.for_cross_origin_redirect()
                            strip_sensitive_headers(outgoing)
                            outgoing.pop("Host", None)
                            if method == "POST" and status in (307, 308):
                                raise FetchError(
                                    "Refusing to forward a query across origins.",
                                    status_code=status,
                                )
                        origin = validate_http_target(target, policy=policy)
                        if method == "POST" and status in (301, 302, 303):
                            method, payload = "GET", None
                            outgoing.pop("Content-Type", None)
                            outgoing.pop("Content-Length", None)
                        redirects.append(target)
                        url = target
                        continue
                    if not response.is_success:
                        raise FetchError(
                            f"HTTP {status} {response.reason_phrase}",
                            status_code=status,
                        )
                    return FetchedDocument(
                        url=str(response.url),
                        requested_url=requested_url,
                        status_code=status,
                        content_type=response.headers.get("content-type", ""),
                        headers=dict(response.headers),
                        body=await _read_body(response, limits, verifier),
                        redirect_chain=tuple(redirects),
                    )
    except (TimeoutError, httpx2.TimeoutException) as exc:
        raise FetchError("Document fetch timed out.") from exc
    except (httpx2.HTTPError, httpx2.InvalidURL, OSError) as exc:
        raise FetchError(f"Document fetch failed: {exc}") from exc


async def fetch_document(
    url: str,
    *,
    policy: OutboundNetworkPolicy,
    headers: Mapping[str, str] | None = None,
    accept: str | None = None,
    limits: BoundedFetchLimits = DOCUMENT_FETCH_LIMITS,
    expected_digest: str | None = None,
    transport: SafeAsyncHTTPTransport | None = None,
) -> FetchedDocument:
    return await _request(
        url,
        policy=policy,
        headers=headers,
        accept=accept,
        limits=limits,
        expected_digest=expected_digest,
        transport=transport,
    )


async def fetch_optional_document(
    url: str,
    *,
    policy: OutboundNetworkPolicy,
    headers: Mapping[str, str] | None = None,
    accept: str | None = None,
    limits: BoundedFetchLimits = DOCUMENT_FETCH_LIMITS,
    expected_digest: str | None = None,
    transport: SafeAsyncHTTPTransport | None = None,
) -> FetchedDocument | None:
    try:
        return await fetch_document(
            url,
            policy=policy,
            headers=headers,
            accept=accept,
            limits=limits,
            expected_digest=expected_digest,
            transport=transport,
        )
    except FetchError as exc:
        if exc.status_code in (404, 410):
            return None
        raise


async def post_json_document(
    url: str,
    payload: object,
    *,
    policy: OutboundNetworkPolicy,
    headers: Mapping[str, str] | None = None,
    accept: str = "application/json",
    limits: BoundedFetchLimits = DOCUMENT_FETCH_LIMITS,
    transport: SafeAsyncHTTPTransport | None = None,
) -> FetchedDocument:
    return await _request(
        url,
        method="POST",
        payload=payload,
        policy=policy,
        headers=headers,
        accept=accept,
        limits=limits,
        expected_digest=None,
        transport=transport,
    )
