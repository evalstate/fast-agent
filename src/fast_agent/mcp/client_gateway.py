"""MCP client construction and authentication policy."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import httpx2
from anyio.abc import ObjectSendStream
from httpx2 import HTTPStatusError
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, get_default_environment
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.shared.message import ClientMessageMetadata, SessionMessage
from mcp_types import JSONRPCError, JSONRPCMessage, JSONRPCRequest, JSONRPCResponse
from pydantic import TypeAdapter, ValidationError

from fast_agent.core.exceptions import walk_exception_chain
from fast_agent.core.logging.logger import get_logger
from fast_agent.home import build_child_environment
from fast_agent.mcp.client_connection import MCPClientConnection
from fast_agent.mcp.definition_tags import extract_primitive_tag
from fast_agent.mcp.hf_auth import add_forwarded_hf_auth_header, is_hf_space_url
from fast_agent.mcp.logger_textio import get_stderr_handler
from fast_agent.mcp.oauth_client import OAuthEventHandler, build_oauth_provider
from fast_agent.mcp.stdio_tracking_simple import tracking_stdio_client
from fast_agent.mcp.transport_tracking import ChannelEvent, ChannelName
from fast_agent.net import SafeAsyncHTTPTransport as _SafeAsyncHTTPTransport
from fast_agent.net import normalize_http_origin
from fast_agent.net.tls_trust import http_tls_context
from fast_agent.utils.count_display import format_count
from fast_agent.utils.text import strip_casefold
from fast_agent.utils.transports import uses_mcp_remote_transport

if TYPE_CHECKING:
    import threading
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from mcp.client import Transport
    from mcp_types import RequestId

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
_PRIMITIVE_TAG_HEADER = "Mcp-Primitive-Tag"


@dataclass(frozen=True, slots=True)
class PreparedHttpAuth:
    headers: dict[str, str]
    oauth_provider: httpx2.Auth | None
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
    oauth_result_handler: Callable[[bool], None] | None = None
    oauth_event_handler: OAuthEventHandler | None = None
    emit_oauth_console_output: bool | None = None
    oauth_abort_event: threading.Event | None = None
    allow_oauth_paste_fallback: bool = True
    transport_metrics: TransportChannelMetrics | None = None
    suppress_sse_errors: Callable[[], None] | None = None
    suppress_http_errors: Callable[[], None] | None = None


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
    return "disabled" if _has_user_auth_headers(server_config) else "auto"


def resolve_effective_mcp_auth_mode(
    server_config: MCPServerSettings, *, trigger_oauth: bool | None = None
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

    oauth_mode = resolve_oauth_mode(server_config, trigger_oauth=trigger_oauth)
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
    if isinstance(value, MCPError):
        return False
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
    keys = {strip_casefold(key) for key in config.headers or {}}
    # A Space's proxy token authenticates to the host, not the MCP application.
    return "authorization" in keys or (
        "x-hf-authorization" in keys and not is_hf_space_url(config.url or "")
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
    if oauth_mode == "auto":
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

    prepared_auth = _prepare_headers_and_auth(
        config,
        trigger_oauth=oauth_active,
        oauth_mode=oauth_mode,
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

    url = config.url

    def make_client(
        headers: dict[str, str] | None = None,
        timeout: httpx2.Timeout | None = None,
        auth: httpx2.Auth | None = None,
    ) -> httpx2.AsyncClient:
        options: dict[str, Any] = {}
        if config.disallow_private_networks:
            # The pinned transport handles TLS itself, including redirects.
            options["trust_env"] = False
            options["transport"] = _SafeAsyncHTTPTransport(
                allowed_local_origins=config.allowed_local_origins,
                allowed_private_origins=config.allowed_private_origins,
            )
            if config.transport == "sse":
                options["follow_redirects"] = True
        elif url.lower().startswith("https://"):
            options["verify"] = http_tls_context()
        events = _http_diagnostic_hooks(server_name, hooks) if config.transport == "http" else None
        observe = hooks.oauth_result_handler
        if auth is not None and observe is not None:
            # An automatic OAuth provider can also serve anonymous requests. Only
            # count a successful authenticated exchange at the MCP endpoint itself.
            endpoint = httpx2.URL(url)

            async def record_oauth(response: httpx2.Response) -> None:
                if response.request.url != endpoint:
                    return
                if response.status_code in (401, 403):
                    observe(False)
                elif response.is_success and response.request.headers.get(
                    "Authorization", ""
                ).startswith("Bearer "):
                    observe(True)

            events = events or {}
            events.setdefault("response", []).append(record_oauth)
        return httpx2.AsyncClient(
            headers=headers, timeout=timeout, auth=auth, event_hooks=events, **options
        )

    if config.transport == "sse":
        return sse_client(
            url,
            prepared_auth.headers,
            sse_read_timeout=config.read_transport_sse_timeout_seconds,
            httpx_client_factory=make_client,
            auth=prepared_auth.oauth_provider,
        )

    http_client = make_client(
        prepared_auth.headers, _http_timeout(config), prepared_auth.oauth_provider
    )
    # Pins belong to individual calls, never the server's default headers.
    http_client.headers.pop(_PRIMITIVE_TAG_HEADER, None)
    return _managed_http_transport_context(
        http_client,
        streamable_http_client(url, http_client=http_client),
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


def _observe_http_json_reply(
    response: httpx2.Response,
    request_id: RequestId,
    channel: ChannelName,
    record: Callable[[ChannelEvent], None],
) -> None:
    status = response.status_code
    content_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "application/json" or status in (202, 204, 205):
        return
    if not (response.is_success or response.is_error):
        return

    def record_body(body: bytes) -> None:
        try:
            reply = _JSONRPC_MESSAGE_ADAPTER.validate_json(body, by_name=False)
        except ValidationError:
            return
        if isinstance(reply, JSONRPCError):
            # Like the SDK, correlate errors to the POST even on HTTP 200 with id: null.
            reply = reply.model_copy(update={"id": request_id})
        if not isinstance(reply, (JSONRPCError, JSONRPCResponse)) or reply.id != request_id:
            return
        if response.is_error and not isinstance(reply, JSONRPCError):
            return
        record(ChannelEvent(channel=channel, event_type="message", message=reply))

    try:
        body = response.content
    except httpx2.ResponseNotRead:
        read = response.aread

        async def read_and_record() -> bytes:
            try:
                body = await read()
            finally:
                observing = response.aread is read_and_record
                if observing:
                    del response.aread
            if observing:
                record_body(body)
            return body

        # HTTPX fires the hook at headers. Observe decoded JSON only when the SDK
        # reads it anyway; don't read the body here or touch SSE's byte iterator.
        response.aread = read_and_record
    else:
        record_body(body)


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

    def record_reply(event: ChannelEvent) -> None:
        try:
            metrics.record_event(event)
        except Exception:
            logger.debug(f"{server_name}: HTTP diagnostics hook failed", exc_info=True)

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
                if isinstance(message, JSONRPCRequest):
                    _observe_http_json_reply(response, message.id, channel, record_reply)
        except Exception:
            logger.debug(f"{server_name}: HTTP diagnostics hook failed", exc_info=True)

    response_handlers.append(capture_response)
    return {
        "request": [capture_request],
        "response": response_handlers,
    }


class _ChallengeOAuth(httpx2.Auth):
    """Start anonymously; use the SDK for the rest of an authenticated connection."""

    def __init__(self, url: str, build_provider: Callable[[], httpx2.Auth | None]) -> None:
        self._url = httpx2.URL(url)
        self._build_provider = build_provider
        self._provider: httpx2.Auth | None = None
        self._active = False

    def _is_challenge(self, response: httpx2.Response) -> bool:
        if (
            response.status_code != 401
            or response.url != self._url
            or not any(
                strip_casefold(value).partition(" ")[0] == "bearer"
                for value in response.headers.get_list("WWW-Authenticate")
            )
        ):
            return False

        # Leave negotiation to startup. Never replay notifications or responses.
        message = _http_request_message(response.request)
        return isinstance(message, JSONRPCRequest) and message.method not in {
            "initialize",
            "server/discover",
        }

    async def async_auth_flow(
        self, request: httpx2.Request
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        if request.url.host != self._url.host:
            request.headers.pop("X-HF-Authorization", None)
        if request.url != self._url or "Authorization" in request.headers:
            yield request
            return

        challenge = None
        if not self._active:
            challenge = yield request
            if not self._is_challenge(challenge):
                return

        if self._provider is None:
            self._provider = self._build_provider()
            if self._provider is None:
                return

        # The SDK yields either a cached token or an anonymous probe. Supply the
        # original challenge (including scope and metadata) instead of probing twice.
        flow = self._provider.async_auth_flow(request)
        try:
            outgoing = await anext(flow)
            if challenge is not None and "Authorization" not in outgoing.headers:
                outgoing = await flow.asend(challenge)
            while True:
                response = yield outgoing
                if response.status_code == 401 and not self._is_challenge(response):
                    return
                if response.is_success and "Authorization" in outgoing.headers:
                    self._active = True
                outgoing = await flow.asend(response)
        except StopAsyncIteration:
            return
        finally:
            await flow.aclose()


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
        or (auto_oauth and _has_user_auth_headers(server_config))
        or (auto_oauth and not trigger_oauth and server_config.transport != "http")
    ):
        return PreparedHttpAuth(headers, None, user_auth_keys)

    build_provider = partial(
        build_oauth_provider,
        server_config,
        event_handler=oauth_event_handler,
        emit_console_output=emit_oauth_console_output,
        abort_event=oauth_abort_event,
        allow_paste_fallback=allow_oauth_paste_fallback,
    )
    if auto_oauth and not trigger_oauth and server_config.url:
        return PreparedHttpAuth(
            headers, _ChallengeOAuth(server_config.url, build_provider), user_auth_keys
        )

    oauth_provider = build_provider()
    if oauth_provider is not None and user_auth_keys:
        space = is_hf_space_url(server_config.url or "")
        for key in user_auth_keys:
            if strip_casefold(key) == "authorization" or not space:
                headers.pop(key)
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


@dataclass(slots=True)
class _PrimitiveTagWriter(ObjectSendStream[SessionMessage]):
    """Mirror the pin on each round trip before the SDK serializes the request."""

    writer: ObjectSendStream[SessionMessage]

    async def send(self, item: SessionMessage) -> None:
        request = item.message
        params = request.params if isinstance(request, JSONRPCRequest) else None
        tag = extract_primitive_tag(params.get("_meta")) if params else None
        if tag is not None:
            metadata = item.metadata or ClientMessageMetadata()
            if isinstance(metadata, ClientMessageMetadata):
                headers = {**(metadata.headers or {}), _PRIMITIVE_TAG_HEADER: tag}
                item = SessionMessage(request, replace(metadata, headers=headers))
        await self.writer.send(item)

    async def aclose(self) -> None:
        await self.writer.aclose()


@asynccontextmanager
async def _managed_http_transport_context(
    http_client: httpx2.AsyncClient,
    transport_context: AbstractAsyncContextManager,
):
    async with http_client, transport_context as streams:
        reader, writer, *extra = streams
        yield reader, _PrimitiveTagWriter(writer), *extra


def _normalize_network_origin(scheme: str, host: str, port: int | None) -> str:
    host = host.strip("[]")
    authority = f"[{host}]" if ":" in host else host
    port_suffix = f":{port}" if port is not None else ""
    return normalize_http_origin(f"{scheme}://{authority}{port_suffix}")
