"""MCP client construction and startup authentication policy."""

from __future__ import annotations

import asyncio
import contextvars
import ipaddress
import socket
import time
from collections.abc import Awaitable, Callable, Iterable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlsplit

import httpcore2
import httpx2
from httpx2 import HTTPStatusError
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, get_default_environment
from mcp.client.streamable_http import streamable_http_client
from mcp_types import JSONRPCMessage, JSONRPCRequest
from pydantic import TypeAdapter, ValidationError

from fast_agent.core.exceptions import walk_exception_chain
from fast_agent.core.logging.logger import get_logger
from fast_agent.home import build_child_environment
from fast_agent.mcp.client_connection import MCPClientConnection
from fast_agent.mcp.hf_auth import add_forwarded_hf_auth_header
from fast_agent.mcp.logger_textio import get_stderr_handler
from fast_agent.mcp.oauth_client import OAuthEventHandler, build_oauth_provider
from fast_agent.mcp.stdio_tracking_simple import tracking_stdio_client
from fast_agent.mcp.transport_tracking import ChannelEvent, ChannelName
from fast_agent.utils.count_display import format_count
from fast_agent.utils.text import strip_casefold
from fast_agent.utils.transports import uses_mcp_remote_transport

if TYPE_CHECKING:
    import threading
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from mcp.client import Transport
    from mcp.client.auth import OAuthClientProvider

    from fast_agent.config import MCPServerSettings
    from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
    from fast_agent.mcp.transport_tracking import TransportChannelMetrics

logger = get_logger(__name__)
type OAuthMode = Literal["disabled", "auto", "force"]
type EffectiveMCPAuthMode = Literal[
    "not_applicable",
    "provider_managed",
    "forwarded",
    "bearer",
    "oauth",
    "auto",
    "none",
]
HttpResponseHandler = Callable[[httpx2.Response], Awaitable[None]]
_JSONRPC_MESSAGE_ADAPTER = TypeAdapter(JSONRPCMessage)


@dataclass(frozen=True, slots=True)
class PreparedHttpAuth:
    headers: dict[str, str]
    oauth_provider: OAuthClientProvider | None
    user_auth_keys: set[str]

    def __iter__(self):
        yield self.headers
        yield self.oauth_provider
        yield self.user_auth_keys


@dataclass(frozen=True, slots=True)
class MCPClientHooks:
    """Optional product hooks around an SDK-owned client lifecycle."""

    active_home: str | Path | None = None
    no_home: bool = False
    stderr_line_handler: Callable[[str], None] | None = None
    http_response_handler: HttpResponseHandler | None = None
    oauth_event_handler: OAuthEventHandler | None = None
    emit_oauth_console_output: bool | None = None
    oauth_abort_event: threading.Event | None = None
    allow_oauth_paste_fallback: bool = True
    transport_metrics: TransportChannelMetrics | None = None
    suppress_sse_errors: Callable[[], None] | None = None
    suppress_http_errors: Callable[[], None] | None = None
    suppress_oauth_errors: Callable[[], None] | None = None


@dataclass(slots=True)
class AuthChallengeSignal:
    challenged: bool = False


def resolve_oauth_mode(
    server_config: MCPServerSettings,
    *,
    trigger_oauth: bool | None,
) -> OAuthMode:
    if not uses_mcp_remote_transport(server_config.transport):
        return "disabled"
    if trigger_oauth is False:
        return "disabled"
    auth_config = server_config.auth
    if auth_config is not None and auth_config.forward == "huggingface":
        return "disabled"
    if auth_config is not None and auth_config.oauth is False:
        return "disabled"
    if trigger_oauth is True:
        return "force"
    if auth_config is not None and auth_config.oauth:
        return "force"
    return "auto"


def resolve_effective_mcp_auth_mode(
    server_config: MCPServerSettings,
) -> EffectiveMCPAuthMode:
    """Project the runtime authentication policy for status and diagnostics."""
    if server_config.management == "provider":
        return "provider_managed"
    if not uses_mcp_remote_transport(server_config.transport):
        return "not_applicable"
    if server_config.auth is not None and server_config.auth.forward == "huggingface":
        if _has_user_auth_headers(server_config):
            return "bearer"
        return "forwarded"

    oauth_mode = resolve_oauth_mode(server_config, trigger_oauth=None)
    if oauth_mode == "force":
        return "oauth"
    if _has_user_auth_headers(server_config):
        return "bearer"
    if oauth_mode == "auto":
        return "auto"
    return "none"


def is_http_auth_challenge(
    error: object,
    *,
    response_challenged: bool = False,
) -> bool:
    """Classify an HTTP auth challenge without discarding structured causes."""
    exceptions = list(walk_exception_chain(error)) if isinstance(error, BaseException) else []
    if any(
        isinstance(exc, HTTPStatusError)
        and exc.response is not None
        and exc.response.status_code == 401
        for exc in exceptions
    ):
        return True
    if response_challenged:
        return True

    if exceptions:
        return any(_text_signals_auth_challenge(value) for value in exceptions)
    elif isinstance(error, list):
        values = list(error)
    else:
        values = [error]
    return any(_text_signals_auth_challenge(value) for value in values)


def _text_signals_auth_challenge(value: object) -> bool:
    normalized = " ".join(strip_casefold("" if value is None else str(value)).split())
    return any(
        marker in normalized
        for marker in (
            "http error: 401",
            "401 unauthorized",
            "401 client error: unauthorized",
            "www-authenticate",
        )
    )


def _has_user_auth_headers(config: MCPServerSettings) -> bool:
    return any(
        strip_casefold(key) in {"authorization", "x-hf-authorization"}
        for key in (config.headers or {})
    )


@asynccontextmanager
async def open_request_scoped_client(
    *,
    server_name: str,
    config: MCPServerSettings,
    callback_runtime: MCPClientCallbackRuntime,
    trigger_oauth: bool | None = None,
    hooks: MCPClientHooks | None = None,
) -> AsyncGenerator[MCPClientConnection]:
    """Open a fresh client, escalating an automatic startup once at most."""
    oauth_mode = resolve_oauth_mode(config, trigger_oauth=trigger_oauth)
    response_signal = AuthChallengeSignal()
    original_response_handler = hooks.http_response_handler if hooks is not None else None

    async def capture_response(response: httpx2.Response) -> None:
        if response.status_code == 401:
            response_signal.challenged = True
        if original_response_handler is not None:
            await original_response_handler(response)

    request_hooks = replace(
        hooks or MCPClientHooks(),
        http_response_handler=capture_response,
    )
    oauth_attempts = (True,) if oauth_mode == "force" else (False,)
    if oauth_mode == "auto" and not _has_user_auth_headers(config):
        oauth_attempts = (False, True)

    for attempt, oauth_active in enumerate(oauth_attempts):
        connection = create_client_connection(
            server_name=server_name,
            config=config,
            callback_runtime=callback_runtime,
            oauth_mode=oauth_mode,
            oauth_active=oauth_active,
            cache=False,
            hooks=request_hooks,
        )
        try:
            await connection.__aenter__()
        except Exception as exc:
            can_escalate = (
                oauth_mode == "auto"
                and attempt == 0
                and not _has_user_auth_headers(config)
                and is_http_auth_challenge(
                    exc,
                    response_challenged=response_signal.challenged,
                )
            )
            if not can_escalate:
                raise
            logger.info(
                f"{server_name}: Received authentication challenge; retrying with OAuth enabled"
            )
            continue

        try:
            yield connection
        except BaseException as exc:
            await connection.__aexit__(type(exc), exc, exc.__traceback__)
            raise
        else:
            await connection.__aexit__(None, None, None)
        return


def create_client_connection(
    *,
    server_name: str,
    config: MCPServerSettings,
    callback_runtime: MCPClientCallbackRuntime,
    oauth_mode: OAuthMode,
    oauth_active: bool,
    cache: bool = True,
    hooks: MCPClientHooks | None = None,
) -> MCPClientConnection:
    """The sole production constructor for MCP transports and client connections."""
    transport = _create_transport(
        server_name=server_name,
        config=config,
        oauth_mode=oauth_mode,
        oauth_active=oauth_active,
        hooks=hooks or MCPClientHooks(),
    )
    return MCPClientConnection(
        transport,
        callback_runtime,
        read_timeout_seconds=config.read_timeout_seconds,
        cache=cache,
        protocol_mode=config.protocol_mode,
    )


def _create_transport(
    *,
    server_name: str,
    config: MCPServerSettings,
    oauth_mode: OAuthMode,
    oauth_active: bool,
    hooks: MCPClientHooks,
) -> Transport:
    if config.transport == "stdio":
        if not config.command:
            raise ValueError(
                f"Server '{server_name}' uses stdio transport but no command is specified"
            )
        params = StdioServerParameters(
            command=config.command,
            args=config.args or [],
            env=build_child_environment(
                active_home=hooks.active_home,
                no_home=hooks.no_home,
                base=get_default_environment(),
                overrides=config.env,
            ),
            cwd=config.cwd,
        )
        errlog = get_stderr_handler(server_name, on_line=hooks.stderr_line_handler)
        channel_hook = _transport_metrics_hook(server_name, hooks.transport_metrics)
        return tracking_stdio_client(params, channel_hook=channel_hook, errlog=errlog)

    if config.transport not in {"sse", "http"}:
        raise ValueError(f"Unsupported transport: {config.transport}")
    if not config.url:
        raise ValueError(
            f"Server '{server_name}' uses {config.transport} transport but no url is specified"
        )

    suppress_errors = (
        hooks.suppress_sse_errors if config.transport == "sse" else hooks.suppress_http_errors
    )
    if suppress_errors is not None:
        suppress_errors()
    if hooks.suppress_oauth_errors is not None:
        hooks.suppress_oauth_errors()

    prepared_auth = _prepare_headers_and_auth(
        config,
        trigger_oauth=oauth_active,
        oauth_mode=oauth_mode if oauth_active else "disabled",
        oauth_event_handler=hooks.oauth_event_handler,
        emit_oauth_console_output=(
            hooks.emit_oauth_console_output
            if hooks.emit_oauth_console_output is not None
            else hooks.oauth_event_handler is None
        ),
        oauth_abort_event=hooks.oauth_abort_event,
        allow_oauth_paste_fallback=hooks.allow_oauth_paste_fallback,
    )
    if prepared_auth.user_auth_keys and prepared_auth.oauth_provider is None:
        logger.debug(
            _format_user_auth_skip_oauth_message(server_name, prepared_auth.user_auth_keys),
            user_auth_headers=sorted(prepared_auth.user_auth_keys),
        )

    safe_transport = (
        _SafeAsyncHTTPTransport(allowed_local_origins=config.allowed_local_origins)
        if config.disallow_private_networks
        else None
    )

    if config.transport == "sse":
        if safe_transport is not None:

            def _safe_sse_httpx_client_factory(
                headers: dict[str, str] | None = None,
                timeout: httpx2.Timeout | None = None,
                auth: httpx2.Auth | None = None,
            ) -> httpx2.AsyncClient:
                return httpx2.AsyncClient(
                    headers=headers,
                    timeout=timeout,
                    auth=auth,
                    follow_redirects=True,
                    transport=_SafeAsyncHTTPTransport(
                        allowed_local_origins=config.allowed_local_origins,
                    ),
                )

            return sse_client(
                config.url,
                prepared_auth.headers,
                sse_read_timeout=config.read_transport_sse_timeout_seconds,
                httpx_client_factory=_safe_sse_httpx_client_factory,
                auth=prepared_auth.oauth_provider,
            )
        return sse_client(
            config.url,
            prepared_auth.headers,
            sse_read_timeout=config.read_transport_sse_timeout_seconds,
            auth=prepared_auth.oauth_provider,
        )

    client_kwargs: dict[str, Any] = {
        "headers": prepared_auth.headers,
        "auth": prepared_auth.oauth_provider,
        "timeout": _http_timeout(config),
        "event_hooks": _http_diagnostic_hooks(server_name, hooks),
    }
    if safe_transport is not None:
        client_kwargs["transport"] = safe_transport
    http_client = httpx2.AsyncClient(**client_kwargs)
    return _managed_http_transport_context(
        http_client,
        streamable_http_client(config.url, http_client=http_client),
    )


def _transport_metrics_hook(
    server_name: str,
    metrics: TransportChannelMetrics | None,
) -> Callable[[ChannelEvent], None] | None:
    if metrics is None:
        return None

    def record(event: ChannelEvent) -> None:
        try:
            metrics.record_event(event)
        except Exception:
            logger.debug(f"{server_name}: transport metrics hook failed", exc_info=True)

    return record


def _http_post_channel(
    response: httpx2.Response,
    message: JSONRPCMessage | None = None,
) -> ChannelName:
    if (
        isinstance(message, JSONRPCRequest)
        and strip_casefold(message.method or "") == "subscriptions/listen"
    ):
        return "listen"
    content_type = strip_casefold(response.headers.get("content-type", ""))
    return "post-sse" if content_type.startswith("text/event-stream") else "post-json"


def _http_request_message(request: httpx2.Request) -> JSONRPCMessage | None:
    if request.method != "POST" or not request.content:
        return None
    return _JSONRPC_MESSAGE_ADAPTER.validate_json(request.content)


def _http_diagnostic_hooks(
    server_name: str,
    hooks: MCPClientHooks,
) -> dict[str, list[Callable]] | None:
    metrics = hooks.transport_metrics
    response_handlers: list[Callable] = []
    if hooks.http_response_handler is not None:
        response_handlers.append(hooks.http_response_handler)

    if metrics is None:
        return {"response": response_handlers} if response_handlers else None

    async def capture_request(request: httpx2.Request) -> None:
        try:
            if request.method == "GET":
                metrics.record_event(
                    ChannelEvent(
                        channel="get",
                        event_type="connect",
                        detail=(
                            f"Last-Event-ID {request.headers['last-event-id']}"
                            if "last-event-id" in request.headers
                            else None
                        ),
                    )
                )
                if "last-event-id" in request.headers:
                    metrics.record_event(
                        ChannelEvent(
                            channel="resumption",
                            event_type="connect",
                            detail=request.headers["last-event-id"],
                        )
                    )
        except Exception:
            logger.debug(f"{server_name}: HTTP diagnostics hook failed", exc_info=True)

    async def capture_response(response: httpx2.Response) -> None:
        try:
            if response.is_redirect:
                return
            request = response.request
            if request.method == "GET":
                event_type = "error" if response.status_code >= 400 else "connect"
                metrics.record_event(
                    ChannelEvent(
                        channel="get",
                        event_type=event_type,
                        status_code=response.status_code,
                        detail=f"HTTP {response.status_code}",
                    )
                )
            elif request.method == "POST":
                try:
                    message = _http_request_message(request)
                except (ValidationError, ValueError):
                    message = None
                channel = _http_post_channel(response, message)
                is_discovery = (
                    isinstance(message, JSONRPCRequest)
                    and strip_casefold(message.method or "") == "server/discover"
                )
                if message is not None:
                    metrics.record_event(
                        ChannelEvent(
                            channel=channel,
                            event_type="message",
                            message=message,
                        )
                    )
                if response.status_code >= 400:
                    if is_discovery:
                        metrics.record_discovery_response(response.status_code)
                    else:
                        metrics.record_event(
                            ChannelEvent(
                                channel=channel,
                                event_type="error",
                                status_code=response.status_code,
                                detail=f"HTTP {response.status_code}",
                            )
                        )
                elif is_discovery:
                    metrics.record_discovery_response(response.status_code)
        except Exception:
            logger.debug(f"{server_name}: HTTP diagnostics hook failed", exc_info=True)

    response_handlers.append(capture_response)
    return {
        "request": [capture_request],
        "response": response_handlers,
    }


def _prepare_headers_and_auth(
    server_config: MCPServerSettings,
    *,
    trigger_oauth: bool | None = None,
    oauth_mode: OAuthMode | None = None,
    oauth_event_handler: OAuthEventHandler | None = None,
    emit_oauth_console_output: bool = True,
    oauth_abort_event: threading.Event | None = None,
    allow_oauth_paste_fallback: bool = True,
) -> PreparedHttpAuth:
    headers: dict[str, str] = dict(server_config.headers or {})
    auth_header_keys = {"authorization", "x-hf-authorization"}
    user_auth_keys = {key for key in headers if strip_casefold(key) in auth_header_keys}

    if (
        server_config.auth is not None
        and server_config.auth.forward == "huggingface"
        and server_config.url
        and not user_auth_keys
    ):
        headers = add_forwarded_hf_auth_header(server_config.url, headers) or {}
        user_auth_keys = {key for key in headers if strip_casefold(key) in auth_header_keys}

    if server_config.auth is not None and server_config.auth.forward == "huggingface":
        return PreparedHttpAuth(headers, None, user_auth_keys)

    force_oauth = oauth_mode == "force" or (oauth_mode is None and trigger_oauth is True)
    auto_oauth = oauth_mode == "auto"
    if (
        not (force_oauth or auto_oauth)
        or not uses_mcp_remote_transport(server_config.transport)
        or (auto_oauth and user_auth_keys)
    ):
        return PreparedHttpAuth(headers, None, user_auth_keys)

    oauth_provider = build_oauth_provider(
        server_config,
        event_handler=oauth_event_handler,
        emit_console_output=emit_oauth_console_output,
        abort_event=oauth_abort_event,
        allow_paste_fallback=allow_oauth_paste_fallback,
    )
    if oauth_provider is not None:
        for header_name in (
            "Authorization",
            "authorization",
            "X-HF-Authorization",
            "x-hf-authorization",
        ):
            headers.pop(header_name, None)
    return PreparedHttpAuth(headers, oauth_provider, user_auth_keys)


def _format_user_auth_skip_oauth_message(server_name: str, user_auth_keys: set[str]) -> str:
    return (
        f"{server_name}: Using user-specified "
        f"{format_count(len(user_auth_keys), 'auth header')}; skipping OAuth provider."
    )


def _http_timeout(config: MCPServerSettings) -> httpx2.Timeout | None:
    if config.http_timeout_seconds is None and config.http_read_timeout_seconds is None:
        return None
    return httpx2.Timeout(
        config.http_timeout_seconds or 30,
        read=config.http_read_timeout_seconds or 300,
    )


@asynccontextmanager
async def _managed_http_transport_context(
    http_client: httpx2.AsyncClient,
    transport_context: AbstractAsyncContextManager,
):
    async with http_client, transport_context as streams:
        yield streams


_ALLOW_ANY_LOOPBACK_SENTINEL = "__allow_any_loopback__"


def _is_loopback_hostname(hostname: str) -> bool:
    lowered = hostname.strip().strip("[]").casefold()
    if lowered == "localhost" or lowered.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


def _normalize_network_origin(scheme: str, host: str, port: int | None) -> str:
    lowered_scheme = scheme.strip().casefold()
    clean_host = host.strip().strip("[]").casefold()
    formatted_host = f"[{clean_host}]" if ":" in clean_host else clean_host
    default_port = 80 if lowered_scheme == "http" else (443 if lowered_scheme == "https" else None)
    if port is None or port == default_port:
        return f"{lowered_scheme}://{formatted_host}"
    return f"{lowered_scheme}://{formatted_host}:{port}"


def _normalize_allowed_local_origins(origins: Iterable[str] | None) -> frozenset[str]:
    if not origins:
        return frozenset()
    normalized: set[str] = set()
    for raw in origins:
        if not isinstance(raw, str):
            continue
        item = raw.strip()
        if not item:
            continue
        if item == _ALLOW_ANY_LOOPBACK_SENTINEL:
            normalized.add(_ALLOW_ANY_LOOPBACK_SENTINEL)
            continue
        parsed = urlsplit(item)
        if (
            parsed.scheme in {"http", "https"}
            and parsed.hostname
            and _is_loopback_hostname(parsed.hostname)
        ):
            normalized.add(_normalize_network_origin(parsed.scheme, parsed.hostname, parsed.port))
    return frozenset(normalized)


def _is_origin_locally_allowed(
    scheme: str,
    host: str,
    port: int | None,
    allowed_local_origins: frozenset[str],
) -> bool:
    if not allowed_local_origins or not _is_loopback_hostname(host):
        return False
    if _ALLOW_ANY_LOOPBACK_SENTINEL in allowed_local_origins:
        return True
    return _normalize_network_origin(scheme, host, port) in allowed_local_origins


_ACTIVE_MCP_REQUEST_ORIGIN: contextvars.ContextVar[tuple[str, str, int | None] | None] = (
    contextvars.ContextVar("_ACTIVE_MCP_REQUEST_ORIGIN", default=None)
)


class _SafeNetworkBackend(httpcore2.AsyncNetworkBackend):
    """Async network backend that resolves DNS, rejects private/non-global IPs, and pins TCP connect to validated IPs."""

    def __init__(
        self,
        *,
        allowed_local_origins: frozenset[str],
        inner: httpcore2.AsyncNetworkBackend | None = None,
    ) -> None:
        self._allowed_local_origins = allowed_local_origins
        self._inner: httpcore2.AsyncNetworkBackend = inner or cast(
            "httpcore2.AsyncNetworkBackend", httpcore2.AnyIOBackend()
        )

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore2.AsyncNetworkStream:
        active_origin = _ACTIVE_MCP_REQUEST_ORIGIN.get()
        allow_loopback = active_origin is not None and _is_origin_locally_allowed(
            active_origin[0],
            host,
            port,
            self._allowed_local_origins,
        )
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        loop = asyncio.get_running_loop()
        try:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise httpcore2.ConnectTimeout(
                        f"MCP server connection timed out resolving '{host}:{port}'"
                    )
                infos = await asyncio.wait_for(
                    loop.getaddrinfo(host, port, type=socket.SOCK_STREAM),
                    timeout=remaining,
                )
            else:
                infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except TimeoutError as exc:
            raise httpcore2.ConnectTimeout(
                f"MCP server connection timed out resolving '{host}:{port}'"
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"MCP server connection blocked: could not resolve host '{host}': {exc}"
            ) from exc
        if not infos:
            raise RuntimeError(
                f"MCP server connection blocked: host '{host}' resolved to no IP addresses."
            )

        validated_ips: list[str] = []
        for info in infos:
            ip_str = str(info[4][0])
            addr = ipaddress.ip_address(ip_str)
            if allow_loopback and addr.is_loopback:
                if ip_str not in validated_ips:
                    validated_ips.append(ip_str)
                continue
            if not addr.is_global:
                raise RuntimeError(
                    f"MCP server connection blocked: host '{host}' resolved to private/non-global address '{ip_str}'."
                )
            if ip_str not in validated_ips:
                validated_ips.append(ip_str)

        last_exc: Exception | None = None
        for ip_str in validated_ips:
            attempt_timeout: float | None = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise httpcore2.ConnectTimeout(
                        f"MCP server connection timed out for '{host}:{port}'"
                    )
                attempt_timeout = remaining
            try:
                return await self._inner.connect_tcp(
                    ip_str,
                    port,
                    timeout=attempt_timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (OSError, httpcore2.ConnectError, httpcore2.ConnectTimeout) as exc:
                last_exc = exc
        if isinstance(last_exc, (httpcore2.ConnectError, httpcore2.ConnectTimeout)):
            raise last_exc
        raise RuntimeError(f"MCP server connection failed for '{host}:{port}': {last_exc}")

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore2.AsyncNetworkStream:
        del path, timeout, socket_options
        raise RuntimeError("MCP server connection blocked: Unix domain sockets are not permitted.")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _SafeAsyncHTTPTransport(httpx2.AsyncBaseTransport):
    """httpx2 transport enforcing HTTPS (unless opted-in loopback) and pinned-IP TCP dialing on every request/redirect."""

    def __init__(
        self,
        *,
        allowed_local_origins: Iterable[str] | None = None,
        inner_network_backend: httpcore2.AsyncNetworkBackend | None = None,
    ) -> None:
        self._allowed_local_origins = _normalize_allowed_local_origins(allowed_local_origins)
        self._transport = httpx2.AsyncHTTPTransport(trust_env=False)
        pool = self._transport._pool
        if not isinstance(pool, httpcore2.AsyncConnectionPool):
            raise RuntimeError(
                f"Expected AsyncConnectionPool on MCP HTTP transport, got {type(pool).__name__}"
            )
        pool._network_backend = cast(
            "Any",
            _SafeNetworkBackend(
                allowed_local_origins=self._allowed_local_origins,
                inner=inner_network_backend,
            ),
        )

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        scheme = request.url.scheme.casefold()
        host = request.url.host
        port = request.url.port
        if scheme not in {"http", "https"} or not host:
            raise RuntimeError(
                "MCP server connection blocked: endpoint URL must use HTTP or HTTPS."
            )
        locally_allowed = _is_origin_locally_allowed(
            scheme, host, port, self._allowed_local_origins
        )
        if _is_loopback_hostname(host) and not locally_allowed:
            raise RuntimeError(
                f"MCP server connection blocked: loopback origin '{_normalize_network_origin(scheme, host, port)}' is not allowed."
            )
        if not locally_allowed and scheme != "https":
            raise RuntimeError(
                "MCP server connection blocked: remote MCP endpoints must use HTTPS."
            )
        token = _ACTIVE_MCP_REQUEST_ORIGIN.set((scheme, host, port))
        try:
            return await self._transport.handle_async_request(request)
        finally:
            _ACTIVE_MCP_REQUEST_ORIGIN.reset(token)

    async def aclose(self) -> None:
        await self._transport.aclose()
