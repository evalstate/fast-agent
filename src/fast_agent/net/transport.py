"""Direct, DNS-pinned connections with HTTP and TLS identity left intact."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, cast

import httpcore2
import httpx2

from fast_agent.net.dns import resolve_and_validate_host
from fast_agent.net.policy import (
    NetworkPolicyError,
    OutboundNetworkPolicy,
    normalize_allowed_local_origins,
    normalize_private_https_origin,
)
from fast_agent.net.tls_trust import http_tls_context

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Generator, Iterable


class PinnedAsyncNetworkBackend(httpcore2.AsyncNetworkBackend):
    """Replace only the TCP destination. httpcore2 still owns TLS and SNI."""

    def __init__(self, policy: OutboundNetworkPolicy, *, scheme: str = "https") -> None:
        self.policy = policy
        self.scheme = scheme
        self.backend = cast("httpcore2.AsyncNetworkBackend", httpcore2.AnyIOBackend())

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[httpcore2.SOCKET_OPTION] | None = None,
    ) -> httpcore2.AsyncNetworkStream:
        addresses = await resolve_and_validate_host(
            host, port, scheme=self.scheme, policy=self.policy, connect_timeout=timeout
        )
        for index, ip in enumerate(addresses):
            try:
                return await self.backend.connect_tcp(
                    ip,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore2.ConnectError, httpcore2.ConnectTimeout):
                if index == len(addresses) - 1:
                    raise
        raise NetworkPolicyError(f"No validated addresses for '{host}'.")


@contextmanager
def _map_transport_errors() -> Generator[None]:
    """Keep the public httpx2 error contract for requests and streamed reads."""
    try:
        yield
    except (httpcore2.NetworkError, httpcore2.TimeoutException, httpcore2.ProtocolError) as exc:
        error = getattr(httpx2, type(exc).__name__, httpx2.TransportError)
        raise error(str(exc)) from exc


class _ResponseStream(httpx2.AsyncByteStream):
    def __init__(self, response: httpcore2.Response) -> None:
        self.response = response

    async def __aiter__(self) -> AsyncIterator[bytes]:
        with _map_transport_errors():
            async for chunk in self.response.aiter_stream():
                yield chunk

    async def aclose(self) -> None:
        await self.response.aclose()


def strip_sensitive_headers(headers: httpx2.Headers) -> None:
    for name in ("Authorization", "X-HF-Authorization", "Proxy-Authorization", "Cookie"):
        headers.pop(name, None)


class SafeAsyncHTTPTransport(httpx2.AsyncBaseTransport):
    """No environment proxies; no second DNS lookup by the TCP backend."""

    def __init__(
        self,
        policy: OutboundNetworkPolicy | None = None,
        *,
        allowed_local_origins: Iterable[str] | None = None,
        allowed_private_origins: Iterable[str] | None = None,
    ) -> None:
        if policy is None:
            _, local = normalize_allowed_local_origins(allowed_local_origins)
            policy = OutboundNetworkPolicy(
                allowed_local_origins=local,
                allowed_private_origins=frozenset(
                    normalize_private_https_origin(o) for o in allowed_private_origins or ()
                ),
            )
        self.policy = policy
        # connect_tcp receives no scheme. Distinct pools avoid inferring scheme
        # from a port number or sharing mutable per-request state across tasks.
        self._pools: dict[tuple[str, OutboundNetworkPolicy], httpcore2.AsyncConnectionPool] = {}

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        url = request.url
        policy = self.policy
        origin = policy.validate_origin(str(url))
        # HTTPX carries request extensions through automatic redirects (e.g. MCP SSE).
        # Keep the downgrade on the request chain, not the shared transport.
        previous = request.extensions.get("fast_agent.origin")
        if previous is not None and previous != origin:
            request.extensions["fast_agent.cross_origin"] = True
        request.extensions["fast_agent.origin"] = origin
        if request.extensions.get("fast_agent.cross_origin"):
            strip_sensitive_headers(request.headers)
            policy = policy.for_cross_origin_redirect()
            policy.validate_origin(str(url))
        pool_key = (url.scheme, policy)
        if pool_key not in self._pools:
            self._pools[pool_key] = httpcore2.AsyncConnectionPool(
                ssl_context=http_tls_context(trust_env=False) if url.scheme == "https" else None,
                network_backend=PinnedAsyncNetworkBackend(policy, scheme=url.scheme),
            )
        assert isinstance(request.stream, httpx2.AsyncByteStream)
        extensions = dict(request.extensions)
        extensions.pop("sni_hostname", None)
        core_request = httpcore2.Request(
            method=request.method,
            url=httpcore2.URL(
                scheme=url.raw_scheme,
                host=url.raw_host,
                port=url.port,
                target=url.raw_path,
            ),
            headers=request.headers.raw,
            content=request.stream,
            extensions=extensions,
        )
        with _map_transport_errors():
            response = await self._pools[pool_key].handle_async_request(core_request)
        return httpx2.Response(
            response.status,
            headers=response.headers,
            stream=_ResponseStream(response),
            extensions=response.extensions,
        )

    async def aclose(self) -> None:
        pools, self._pools = self._pools, {}
        for pool in pools.values():
            await pool.aclose()
