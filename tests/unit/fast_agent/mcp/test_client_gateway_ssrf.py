"""Tests for transport-level SSRF enforcement in MCP client_gateway."""

from __future__ import annotations

import asyncio
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx2
import pytest

from fast_agent.config import MCPServerSettings
from fast_agent.mcp import client_gateway


@pytest.mark.asyncio
async def test_safe_async_http_transport_blocks_non_https_and_private_dns_rebind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejects non-HTTPS remote URLs and DNS-rebound private IPs at dial time."""
    transport = client_gateway._SafeAsyncHTTPTransport()
    async with httpx2.AsyncClient(transport=transport) as client:
        # 1. Plaintext HTTP remote URL blocked before connect
        with pytest.raises(RuntimeError, match="must use HTTPS"):
            await client.get("http://remote.example.test/mcp")

        # 2. DNS rebinding to RFC1918 / link-local blocked at connect_tcp
        loop = asyncio.get_running_loop()

        async def _rebound_private(host: str, port: int, *args: Any, **kwargs: Any):
            del args, kwargs
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))]

        monkeypatch.setattr(loop, "getaddrinfo", _rebound_private)
        with pytest.raises(RuntimeError, match="private/non-global address '169.254.169.254'"):
            await client.get("https://rebind.example.test/mcp")

        # 3. DNS resolution failure fails closed
        async def _dns_fail(host: str, port: int, *args: Any, **kwargs: Any):
            del host, port, args, kwargs
            raise socket.gaierror("NXDOMAIN")

        monkeypatch.setattr(loop, "getaddrinfo", _dns_fail)
        with pytest.raises(RuntimeError, match="could not resolve host"):
            await client.get("https://missing.example.test/mcp")


@pytest.mark.asyncio
async def test_safe_async_http_transport_blocks_unlisted_and_allows_opted_in_loopback() -> None:
    """Explicitly opted-in loopback origin is permitted; non-opted-in loopback is blocked."""

    class _OkHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"ok")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        origin = f"http://127.0.0.1:{port}"
        # Blocked without opt-in
        blocked_transport = client_gateway._SafeAsyncHTTPTransport()
        async with httpx2.AsyncClient(transport=blocked_transport) as client:
            with pytest.raises(RuntimeError, match="loopback origin"):
                await client.get(f"{origin}/ping")

        # Allowed with exact loopback opt-in
        allowed_transport = client_gateway._SafeAsyncHTTPTransport(allowed_local_origins=[origin])
        async with httpx2.AsyncClient(transport=allowed_transport) as client:
            resp = await client.get(f"{origin}/ping")
            assert resp.status_code == 200
            assert resp.text == "ok"

        # Origin normalization handles bracketed IPv6 and scheme-specific default ports
        assert client_gateway._normalize_network_origin("http", "::1", 80) == "http://[::1]"
        assert client_gateway._normalize_network_origin("http", "::1", 443) == "http://[::1]:443"
        assert client_gateway._normalize_network_origin("https", "::1", 443) == "https://[::1]"
        assert (
            client_gateway._normalize_network_origin("https", "example.com", 80)
            == "https://example.com:80"
        )
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_client_gateway_wires_safe_transport_for_both_http_and_sse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both Streamable HTTP and SSE transports receive _SafeAsyncHTTPTransport when disallow_private_networks=True."""
    captured: dict[str, Any] = {}

    def _fake_streamable(url: str, *, http_client: httpx2.AsyncClient, **kwargs: Any):
        captured["http_url"] = url
        captured["http_client"] = http_client
        return None

    def _fake_sse(
        url: str, headers: Any = None, *, httpx_client_factory: Any = None, **kwargs: Any
    ):
        captured["sse_url"] = url
        captured["sse_factory"] = httpx_client_factory
        return None

    monkeypatch.setattr(client_gateway, "streamable_http_client", _fake_streamable)
    monkeypatch.setattr(client_gateway, "sse_client", _fake_sse)

    http_cfg = MCPServerSettings(
        name="shttp",
        transport="http",
        url="https://remote.example.test/mcp",
        disallow_private_networks=True,
        allowed_local_origins=["http://127.0.0.1:9000"],
    )
    client_gateway._create_transport(
        server_name="shttp",
        config=http_cfg,
        oauth_mode="disabled",
        oauth_active=False,
        hooks=client_gateway.MCPClientHooks(),
    )
    http_client: httpx2.AsyncClient = captured["http_client"]
    assert isinstance(http_client._transport, client_gateway._SafeAsyncHTTPTransport)
    await http_client.aclose()

    sse_cfg = MCPServerSettings(
        name="sse",
        transport="sse",
        url="https://remote.example.test/sse",
        disallow_private_networks=True,
        allowed_local_origins=["http://127.0.0.1:9000"],
    )
    client_gateway._create_transport(
        server_name="sse",
        config=sse_cfg,
        oauth_mode="disabled",
        oauth_active=False,
        hooks=client_gateway.MCPClientHooks(),
    )
    sse_factory = captured["sse_factory"]
    assert sse_factory is not None
    sse_client_obj = sse_factory()
    assert isinstance(sse_client_obj._transport, client_gateway._SafeAsyncHTTPTransport)
    await sse_client_obj.aclose()


@pytest.mark.asyncio
async def test_http_only_loopback_opt_in_does_not_allow_https_and_ipv6_falls_back_to_ipv4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact (scheme, host, port) loopback enforcement + IPv6 ConnectError fallback to IPv4."""

    class _OkHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"v4-ok")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        http_origin = f"http://localhost:{port}"
        transport = client_gateway._SafeAsyncHTTPTransport(allowed_local_origins=[http_origin])

        async with httpx2.AsyncClient(transport=transport) as client:
            # 1. HTTP-only opt-in must NOT authorize HTTPS on the same host & port
            with pytest.raises(RuntimeError, match="loopback origin 'https://localhost:"):
                await client.get(f"https://localhost:{port}/ping")

            # 2. Multi-address fallback: ::1 fails with httpcore2.ConnectError -> falls back to 127.0.0.1 -> 200
            loop = asyncio.get_running_loop()

            async def _dual_stack_loopback(host: str, p: int, *args: Any, **kwargs: Any):
                del host, args, kwargs
                return [
                    (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", p, 0, 0)),
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", p)),
                ]

            monkeypatch.setattr(loop, "getaddrinfo", _dual_stack_loopback)
            resp = await client.get(f"{http_origin}/ping", timeout=5.0)
            assert resp.status_code == 200
            assert resp.text == "v4-ok"

            # 3. Connect timeout budget covers slow DNS resolution (180ms delay vs 35ms connect timeout -> ConnectTimeout)
            async def _slow_dns(host: str, p: int, *args: Any, **kwargs: Any):
                del host, args, kwargs
                await asyncio.sleep(0.18)
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", p))]

            monkeypatch.setattr(loop, "getaddrinfo", _slow_dns)
            fresh_transport = client_gateway._SafeAsyncHTTPTransport(
                allowed_local_origins=[http_origin]
            )
            async with httpx2.AsyncClient(transport=fresh_transport) as fresh_client:
                with pytest.raises(httpx2.ConnectTimeout):
                    await fresh_client.get(
                        f"{http_origin}/ping",
                        timeout=httpx2.Timeout(5.0, connect=0.035),
                    )
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resolved_ips",
    [
        ["93.184.216.34"],
        ["127.0.0.1", "93.184.216.34"],
    ],
)
async def test_allowed_loopback_origin_blocks_non_loopback_and_mixed_dns_answers(
    monkeypatch: pytest.MonkeyPatch,
    resolved_ips: list[str],
) -> None:
    loop = asyncio.get_running_loop()

    async def _fake_getaddrinfo(host: str, port: int, *args: Any, **kwargs: Any):
        del host, args, kwargs
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in resolved_ips]

    monkeypatch.setattr(loop, "getaddrinfo", _fake_getaddrinfo)
    transport = client_gateway._SafeAsyncHTTPTransport(
        allowed_local_origins=["http://foo.localhost:8080"]
    )
    async with httpx2.AsyncClient(transport=transport) as client:
        with pytest.raises(RuntimeError, match="resolved to non-loopback address '93.184.216.34'"):
            await client.get("http://foo.localhost:8080/mcp")


@pytest.mark.asyncio
async def test_allow_any_loopback_sentinel_is_ignored_and_multicast_is_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = client_gateway._SafeAsyncHTTPTransport(
        allowed_local_origins=["__allow_any_loopback__"]
    )
    async with httpx2.AsyncClient(transport=transport) as client:
        with pytest.raises(RuntimeError, match="loopback origin 'http://127.0.0.1:8080'"):
            await client.get("http://127.0.0.1:8080/mcp")

        loop = asyncio.get_running_loop()

        async def _multicast_dns(host: str, port: int, *args: Any, **kwargs: Any):
            del host, args, kwargs
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("224.0.0.1", port))]

        monkeypatch.setattr(loop, "getaddrinfo", _multicast_dns)
        with pytest.raises(
            RuntimeError, match="resolved to private/non-global address '224.0.0.1'"
        ):
            await client.get("https://multicast.example.com/mcp")


@pytest.mark.asyncio
async def test_redirects_to_unlisted_loopback_or_private_ip_are_blocked() -> None:
    """HTTP 302 redirects to unlisted loopback or link-local IMDS IPs are blocked on the redirect hop."""

    class _RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_GET(self) -> None:
            target = (
                "http://127.0.0.1:9999/secret"
                if self.path == "/to-loopback"
                else "https://169.254.169.254/latest/meta-data"
            )
            self.send_response(302)
            self.send_header("Location", target)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        origin = f"http://127.0.0.1:{port}"
        transport = client_gateway._SafeAsyncHTTPTransport(allowed_local_origins=[origin])
        async with httpx2.AsyncClient(transport=transport, follow_redirects=True) as client:
            with pytest.raises(RuntimeError, match="loopback origin 'http://127.0.0.1:9999'"):
                await client.get(f"{origin}/to-loopback")

            with pytest.raises(
                RuntimeError, match="resolved to private/non-global address '169.254.169.254'"
            ):
                await client.get(f"{origin}/to-imds")
    finally:
        server.shutdown()
        server.server_close()
