"""
OAuth v2.1 integration helpers for MCP client transports.

Provides token storage (in-memory and OS keyring), a local callback server
with paste-URL fallback, and a builder for the `mcp.client.oauth` client that can
be passed to SSE/HTTP transports as the `auth` parameter.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import socket
import sys
import threading
import time
import zlib
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qs, urlparse, urlsplit, urlunparse
from weakref import WeakKeyDictionary

import httpx2 as httpx
from mcp.client.oauth import (
    AuthContext,
    AuthorizationFailedError,
    Challenge,
    Discovery,
    InMemoryOAuthStore,
    OAuthApp,
    OAuthError,
    OAuthSteps,
    OAuthStore,
    OAuthUnavailableError,
    RegisteredClient,
    ServerSettings,
    StepContext,
    StoreKey,
    Tokens,
    UserAuth,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from mcp.shared.auth_utils import check_resource_allowed
from rich.text import Text

from fast_agent.core.keyring_utils import maybe_print_keyring_access_notice
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.oauth_callback_parse import extract_oauth_callback_params
from fast_agent.mcp.oauth_device import (
    DeviceGrantUnsupported,
    start_device_grant,
    supports_device_grant,
)
from fast_agent.mcp.oauth_prompt import (
    OAuthCallbackPromptRequest,
    resolve_live_oauth_callback_prompt,
)
from fast_agent.net import SafeAsyncHTTPTransport
from fast_agent.net.tls_trust import http_tls_context
from fast_agent.ui import console
from fast_agent.utils.async_utils import run_in_thread
from fast_agent.utils.env import env_flag
from fast_agent.utils.text import strip_to_none
from fast_agent.utils.transports import uses_mcp_remote_transport

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from fast_agent.config import MCPServerSettings
    from fast_agent.mcp.oauth_device import DeviceGrant
    from fast_agent.mcp.oauth_prompt import LiveOAuthCallbackPromptFn

logger = get_logger(__name__)

_interactive_oauth_allowed: ContextVar[bool] = ContextVar(
    "fast_agent_interactive_oauth_allowed", default=True
)


def is_interactive_oauth_allowed() -> bool:
    """Return whether interactive browser/paste OAuth prompts are allowed in this context."""
    return _interactive_oauth_allowed.get()


@contextmanager
def suppress_interactive_oauth() -> Generator[None]:
    """Suppress interactive OAuth redirects while still attaching/refreshing stored tokens."""
    token = _interactive_oauth_allowed.set(False)
    try:
        yield
    finally:
        _interactive_oauth_allowed.reset(token)


DEFAULT_CLIENT_METADATA_URL = "https://fast-agent.ai/oauth/client-v3.json"
_OAUTH_TRACE_ENV = "FAST_AGENT_TRACE_MCP_OAUTH"

OAuthEventType = Literal[
    "authorization_url",
    "wait_start",
    "wait_end",
    "callback_received",
    "oauth_error",
]


@dataclass(frozen=True, slots=True)
class OAuthEvent:
    """Lifecycle event emitted by runtime OAuth integration."""

    event_type: OAuthEventType
    server_name: str
    url: str | None = None
    message: str | None = None
    is_timeout: bool = False
    occurred_at: float = field(default_factory=time.time)


OAuthEventHandler = Callable[[OAuthEvent], Awaitable[None]]


# These are `OAuthError`s so that the SDK passes them to the caller unchanged.
class OAuthCallbackTimeoutError(AuthorizationFailedError):
    """Raised when OAuth authorization callback does not arrive in time."""


class OAuthFlowCancelledError(AuthorizationFailedError):
    """Raised when an in-flight OAuth flow is cancelled by the caller."""


class OAuthCallbackRejectedError(AuthorizationFailedError):
    """The callback arrived without an authorization, e.g. the user denied access."""


# The live UI runs one browser login at a time, so that each link is visible while
# its listener waits and logins don't compete for the redirect port.
_live_login_locks: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()
_OAUTH_CALLBACK_TIMEOUT_SECONDS = 300


def _live_login_lock() -> asyncio.Lock:
    return _live_login_locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())


@dataclass(frozen=True, slots=True)
class _OAuthCallbackContext:
    event_handler: OAuthEventHandler | None
    server_name: str
    emit_console_output: bool
    abort_event: threading.Event | None
    selected_redirect_port: int
    redirect_path: str
    allow_paste_fallback: bool
    authorization_url: str | None = None


@dataclass(frozen=True, slots=True)
class _OAuthProviderSettings:
    enabled: bool
    redirect_port: int
    redirect_path: str
    scopes: tuple[str, ...] | None
    persist_mode: str
    client_metadata_url: str | None


def _trace_url(url: str) -> str:
    """Return a diagnostic URL, without userinfo, query or fragment."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return "<invalid URL>"
    authority = parsed.netloc.rsplit("@", 1)[-1]
    return urlunparse((parsed.scheme, authority, parsed.path, "", "", ""))


def _print_oauth_trace(line: str) -> None:
    # Through the shared console, so a live UI can capture it; raw stderr is lost there.
    console.ensure_blocking_console()
    console.error_console.print(line, markup=False, highlight=False, soft_wrap=True)


def _trace_oauth_http(
    phase: str,
    request: httpx.Request,
    response: httpx.Response | None = None,
) -> None:
    if not env_flag(_OAUTH_TRACE_ENV):
        return

    url = _trace_url(str(request.url))
    status = str(response.status_code) if response is not None else "sending"
    content_type = response.headers.get("content-type", "-") if response is not None else "-"
    _print_oauth_trace(
        f"[MCP OAuth] {phase}: {request.method} {url} status={status} content-type={content_type}"
    )
    logger.info(
        "MCP OAuth HTTP trace",
        phase=phase,
        method=request.method,
        url=url,
        status_code=response.status_code if response is not None else None,
        content_type=response.headers.get("content-type") if response is not None else None,
        has_www_authenticate=(
            "www-authenticate" in response.headers if response is not None else None
        ),
    )


async def _emit_oauth_event(
    event_handler: OAuthEventHandler | None,
    event: OAuthEvent,
) -> None:
    """Emit OAuth lifecycle events without allowing callback failures to break auth flow."""
    if event_handler is None:
        return

    try:
        await event_handler(event)
    except Exception as exc:
        logger.debug(
            "OAuth event callback failed",
            event_type=event.event_type,
            server_name=event.server_name,
            error_type=type(exc).__name__,
        )


@dataclass
class _CallbackResult:
    query: str | None = None
    error: str | None = None


class _CallbackHandler(BaseHTTPRequestHandler):
    """HTTP handler to capture OAuth callback query params."""

    def __init__(self, *args, result: _CallbackResult, expected_path: str, **kwargs):
        self._result = result
        self._expected_path = expected_path.rstrip("/") or "/callback"
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)

        # Only accept the configured callback path
        if (parsed.path.rstrip("/") or "/callback") != self._expected_path:
            self.send_response(404)
            self.end_headers()
            return

        params = parse_qs(parsed.query)
        if "code" in params:
            self._result.query = parsed.query
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b"""
                <html><body>
                <h1>Authorization Successful</h1>
                <p>You can close this window.</p>
                <script>setTimeout(() => window.close(), 1000);</script>
                </body></html>
                """
            )
        elif "error" in params:
            self._result.error = params["error"][0]
            self.send_response(400)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b"""
                <html><body>
                <h1>Authorization Failed</h1>
                <p>The OAuth provider returned an error.</p>
                </body></html>
                """
            )
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # silence default logging
        return


_FALLBACK_PORTS = (3030, 3031, 3032, 8080)


class _CallbackServer:
    """Listen only on the loopback port already named in the authorization URL."""

    def __init__(self, port: int, path: str) -> None:
        self._port = port
        self._path = path
        self._result = _CallbackResult()
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        def handler(*args, **kwargs):
            return _CallbackHandler(*args, result=self._result, expected_path=self._path, **kwargs)

        self._server = HTTPServer(("127.0.0.1", self._port), handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        logger.info(f"OAuth callback server listening on {_trace_url(self.get_redirect_uri())}")

    def stop(self) -> None:
        if self._server:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
        if self._thread:
            self._thread.join(timeout=1)

    def wait(
        self,
        timeout_seconds: int = 300,
        abort_event: threading.Event | None = None,
    ) -> str:
        """Return the callback URL that the browser requested."""
        start = time.time()
        while time.time() - start < timeout_seconds:
            if abort_event is not None and abort_event.is_set():
                raise OAuthFlowCancelledError("OAuth callback wait cancelled")
            if self._result.query:
                return f"{self.get_redirect_uri()}?{self._result.query}"
            if self._result.error:
                raise OAuthCallbackRejectedError(
                    "Authorization was denied or failed at the provider."
                )
            time.sleep(0.1)
        raise TimeoutError("Timeout waiting for OAuth callback")

    def get_redirect_uri(self) -> str:
        """Return the actual redirect URI based on bound port."""
        if self._server is None:
            raise RuntimeError("Server not started; cannot determine redirect URI")
        return f"http://127.0.0.1:{self._server.server_port}{self._path}"


def _select_oauth_redirect_port(preferred_port: int) -> int:
    """Pick a redirect port likely to be bindable for this OAuth attempt.

    The authorization and token requests must name the same redirect URI. We therefore
    probe ports ahead of time and choose a concrete primary port to keep redirect URI
    and callback listener aligned.
    """

    for port in dict.fromkeys((preferred_port, *_FALLBACK_PORTS, 0)):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
                return int(sock.getsockname()[1])
        except OSError:
            continue

    # Let the callback handler offer paste fallback if binding still fails.
    return preferred_port


def _normalize_oauth_server_url(url: str | None) -> str | None:
    """Normalize an MCP endpoint URL for OAuth discovery and resource validation.

    Preserves the MCP endpoint path (for example ``/mcp`` or ``/sse``) while
    removing query/fragment parts so OAuth discovery operates on the canonical
    protected resource URL.
    """
    if not url:
        return None
    try:
        parsed = urlparse(url)
        hostname = parsed.hostname
        if hostname is None:
            return url
        port = parsed.port
        host = f"[{hostname}]" if ":" in hostname else hostname
        if port is not None and not (
            (parsed.scheme.casefold() == "http" and port == 80)
            or (parsed.scheme.casefold() == "https" and port == 443)
        ):
            host = f"{host}:{port}"
        userinfo = f"{parsed.netloc.rsplit('@', 1)[0]}@" if "@" in parsed.netloc else ""
        path = (parsed.path or "").rstrip("/")
        clean = parsed._replace(
            scheme=parsed.scheme.casefold(),
            netloc=f"{userinfo}{host}",
            path=path or "/",
            params="",
            query="",
            fragment="",
        )
        normalized = urlunparse(clean)
        if normalized.endswith("/") and normalized.count("/") > 2:
            normalized = normalized[:-1]
        return normalized
    except Exception:
        return url


def _legacy_normalize_oauth_server_url(url: str | None) -> str | None:
    if not url:
        return None
    try:
        parsed = urlparse(url)
        path = (parsed.path or "").rstrip("/")
        clean = parsed._replace(path=path or "/", params="", query="", fragment="")
        normalized = urlunparse(clean)
        if normalized.endswith("/") and normalized.count("/") > 2:
            normalized = normalized[:-1]
        return normalized
    except Exception:
        return url


def _derive_base_server_url(url: str | None, *, legacy: bool = False) -> str | None:
    """Strip a transport suffix from the normalized OAuth storage identity.

    Legacy keys preserve the original host casing and explicit default port.
    """
    normalize = _legacy_normalize_oauth_server_url if legacy else _normalize_oauth_server_url
    normalized_url = normalize(url)
    if not normalized_url:
        return None
    try:
        parsed = urlparse(normalized_url)
        path = parsed.path or ""
        for suffix in ("/mcp", "/sse"):
            if path.endswith(suffix):
                path = path[: -len(suffix)]
                break
        clean = parsed._replace(path=path or "/", params="", query="", fragment="")
        base = urlunparse(clean)
        if base.endswith("/") and base.count("/") > 2:
            base = base[:-1]
        return base
    except Exception:
        return url


def compute_server_identity(server_config: MCPServerSettings) -> str:
    """Compute a stable identity for token storage.

    Prefer the normalized base server URL; fall back to configured name, then 'default'.
    """
    base = _derive_base_server_url(server_config.url)
    if base:
        return base
    if server_config.name:
        return server_config.name
    return "default"


def compute_server_identity_candidates(
    server_config: MCPServerSettings,
) -> tuple[str, ...]:
    """Return canonical and legacy-compatible storage keys for a server."""
    canonical = compute_server_identity(server_config)
    legacy = _derive_base_server_url(server_config.url, legacy=True)
    return (canonical, legacy) if legacy and legacy != canonical else (canonical,)


def oauth_resource_key_candidates(resource: str) -> tuple[str, ...]:
    """Return canonical and legacy-compatible keys for an explicit OAuth resource."""
    canonical = _normalize_oauth_server_url(resource)
    legacy = _legacy_normalize_oauth_server_url(resource)
    if canonical is None:
        return ()
    return (canonical, legacy) if legacy and legacy != canonical else (canonical,)


def _build_prm_discovery_urls(server_url: str) -> list[str]:
    """Build PRM discovery URLs without dropping endpoint-scoped lookups.

    The order is the concrete MCP endpoint, then its parent (for deployments that
    publish at the base resource), then the root.
    """
    root = f"{_url_origin(server_url)}/.well-known/oauth-protected-resource"
    parent = _derive_base_server_url(server_url) or server_url
    paths = [urlsplit(url).path.rstrip("/") for url in (server_url, parent)]
    return list(dict.fromkeys(root + path for path in (*paths, "")))


def _url_origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}"


# The SDK applies the same limits to its own metadata requests.
_MAX_METADATA_BYTES = 256 * 1024
_METADATA_TIMEOUT_SECONDS = 30


class _DeviceAuthorizationRequired(OAuthError):
    """Switch grants after SDK discovery and scope selection, before browser registration."""

    def __init__(
        self, discovery: Discovery, scopes: Sequence[str], client: RegisteredClient | None
    ) -> None:
        super().__init__("Device authorization required")
        self.discovery = discovery
        self.scopes = tuple(scopes)
        self.client = client


class _EndpointOAuthSteps(OAuthSteps):
    """Also accept metadata that describes a parent of the MCP endpoint.

    The SDK looks for Protected Resource Metadata at the endpoint and the root, and
    accepts only those two as the `resource`. Deployments of `/api/mcp` may publish
    it at `/api`, or name `/api` as the resource.
    """

    def __init__(self, http_client_factory: Callable[[], httpx.AsyncClient]) -> None:
        self._http_client_factory = http_client_factory
        # A single authorization attempt only. Do not change silent requests or
        # repeat discovery without the server's original challenge.
        self.device_mode: ContextVar[Literal["off", "auto", "cimd"]] = ContextVar(
            "device_mode", default="off"
        )

    async def discover(self, ctx: StepContext, /) -> Discovery:
        ctx = self._without_query(ctx)
        server_url = _normalize_oauth_server_url(ctx.server_url) or ctx.server_url
        urls = _build_prm_discovery_urls(server_url)
        if ctx.challenge and (challenge_url := ctx.challenge.resource_metadata_url):
            # Only the SDK checks whether a URL on another origin is safe to request.
            if not challenge_url.startswith(f"{_url_origin(server_url)}/"):
                return await super().discover(ctx)
            urls.insert(0, challenge_url)

        for url in dict.fromkeys(urls):
            metadata = await self._fetch_resource_metadata(url)
            if metadata is None:
                continue
            params = {**(ctx.challenge.params if ctx.challenge else {}), "resource_metadata": url}
            challenge = Challenge(server_url=ctx.server_url, params=params)
            settings = ctx.settings
            resource = metadata.get("resource")
            if isinstance(resource, str) and check_resource_allowed(server_url, resource):
                settings = replace(settings, resource=resource)
            return await super().discover(replace(ctx, challenge=challenge, settings=settings))

        return await super().discover(ctx)

    def _without_query(self, ctx: StepContext) -> StepContext:
        """Keep the server URL's query, which may hold a secret, out of URLs derived from it.

        The SDK's request for a challenge goes to the MCP server itself, so it keeps the query.
        """
        original_url = ctx.server_url
        server_url = urlsplit(original_url)._replace(query="", fragment="").geturl()
        if server_url == original_url:
            return ctx

        async def restore_query(request: httpx.Request) -> None:
            if request.method == "POST" and request.url == httpx.URL(server_url):
                request.url = httpx.URL(original_url)

        def http_client_factory() -> httpx.AsyncClient:
            client = self._http_client_factory()
            hooks = client.event_hooks
            client.event_hooks = {**hooks, "request": [restore_query, *hooks["request"]]}
            return client

        challenge = ctx.challenge
        return replace(
            ctx,
            server_url=server_url,
            challenge=challenge and Challenge(server_url=server_url, params=challenge.params),
            http_client_factory=http_client_factory,
        )

    async def get_client(
        self, ctx: StepContext, discovery: Discovery, scopes: Sequence[str], /
    ) -> RegisteredClient:
        mode = self.device_mode.get()
        if mode != "off" and supports_device_grant(ctx.server_url, discovery):
            if (
                ctx.client_metadata_url
                and discovery.authorization_server.client_id_metadata_document_supported
            ):
                # Use the SDK's public client identity for both grants. No /register
                # endpoint is required, and fast-agent never fetches its own document.
                client = await super().get_client(ctx, discovery, scopes)
                raise _DeviceAuthorizationRequired(discovery, scopes, client)
            if mode == "auto" and discovery.authorization_server.registration_endpoint:
                # Device DCR has different metadata from an authorization-code client.
                raise _DeviceAuthorizationRequired(discovery, scopes, None)
        client = await super().get_client(ctx, discovery, scopes)
        # Fail before the user signs in, not at the token request after it.
        method = client.token_endpoint_auth_method
        if method not in (None, "none", "client_secret_post", "client_secret_basic"):
            raise OAuthError(f"The client was registered with unsupported {method!r:.50}")
        if method not in (None, "none") and client.kind == "dynamic" and not client.client_secret:
            raise OAuthError(f"The client was registered for {method!r} without a client_secret")
        return client

    async def _fetch_resource_metadata(self, url: str) -> dict[str, Any] | None:
        headers = {"Accept": "application/json", "Accept-Encoding": "identity"}
        try:
            async with (
                asyncio.timeout(_METADATA_TIMEOUT_SECONDS),
                self._http_client_factory() as client,
                client.stream("GET", url, headers=headers) as response,
            ):
                body = await _read_metadata_body(response) if response.is_success else None
            metadata = json.loads(body) if body else None
        except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, ValueError, RecursionError):
            return None  # The SDK repeats the request, and reports an outage.
        usable = isinstance(metadata, dict) and metadata.get("authorization_servers")
        return metadata if usable else None


async def _read_metadata_body(response: httpx.Response) -> bytes | None:
    """Return the body, or `None` if it is too large before or after decompression."""
    # Otherwise httpx decompresses each chunk before its size can be checked.
    response.headers.pop("Content-Encoding", None)
    body = bytearray()
    async for chunk in response.aiter_bytes():
        body += chunk
        if len(body) > _MAX_METADATA_BYTES:
            return None
    try:  # Some servers compress regardless. Adding 32 detects gzip and deflate.
        decompressed = zlib.decompressobj(zlib.MAX_WBITS + 32).decompress(
            body, _MAX_METADATA_BYTES + 1
        )
    except zlib.error:
        return bytes(body)
    return decompressed if len(decompressed) <= _MAX_METADATA_BYTES else None


async def _request_challenge(
    server_url: str, http_client_factory: Callable[[], httpx.AsyncClient]
) -> Challenge | None:
    """Ask the MCP server which scopes and metadata a login needs."""
    message = {"jsonrpc": "2.0", "id": 0, "method": "ping"}
    headers = {"Accept": "application/json, text/event-stream"}
    try:
        async with (
            http_client_factory() as client,
            client.stream("POST", server_url, json=message, headers=headers) as response,
        ):
            return Challenge.from_response(response, server_url)
    except httpx.HTTPError:
        return None  # Discovery reports the outage.


class FastAgentOAuth(httpx.Auth):
    """Apply fast-agent's interactive-login policy to the SDK's OAuth client."""

    def __init__(
        self, *, interactive: UserAuth, silent: UserAuth, store: KeyringOAuthStore | None
    ) -> None:
        self._interactive = interactive
        self._silent = silent
        self._unimported_store = store
        self._import_lock = asyncio.Lock()

    async def async_auth_flow(
        self, request: httpx.Request
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        await self._import_previous_credentials()
        auth = self._interactive if is_interactive_oauth_allowed() else self._silent
        flow = auth.async_auth_flow(request)
        try:
            outgoing = await anext(flow)
            while True:
                _trace_oauth_http("protected MCP request", outgoing)
                response = yield outgoing
                _trace_oauth_http("protected MCP response", outgoing, response)
                outgoing = await flow.asend(response)
        except StopAsyncIteration:
            return
        finally:
            await flow.aclose()

    async def _import_previous_credentials(self) -> None:
        """Keep users signed in who logged in before fast-agent used `mcp.client.oauth`."""
        async with self._import_lock:
            if self._unimported_store is None:
                return
            token, client = self._unimported_store.load_previous_credentials()
            if token is not None:
                try:
                    discovery = await self._silent.discover()
                    if tokens := _convert_previous_credentials(token, client, discovery):
                        await self._silent.set_tokens(tokens, overwrite=False)
                except OAuthUnavailableError as exc:
                    logger.warning("Could not check stored OAuth credentials", reason=exc.reason)
                    return
                except (OAuthError, ValueError) as exc:
                    logger.info("Ignoring stored OAuth credentials", error_type=type(exc).__name__)
            self._unimported_store = None


def _is_same_issuer(a: str, b: str) -> bool:
    """Compare issuers exactly, but ignore a trailing slash on one that has no path, as the SDK does."""
    shorter, longer = sorted((a, b), key=len)
    return a == b or (
        longer == f"{shorter}/" and re.fullmatch(r"https?://[^/?#]+", shorter) is not None
    )


def _convert_previous_credentials(
    token: OAuthToken, client: OAuthClientInformationFull | None, discovery: Discovery
) -> Tokens | None:
    """Convert credentials, unless they belong to another authorization server.

    The refresh token is kept only if its issuer and client were recorded. Otherwise it
    could be sent to a server that did not issue it.
    """
    server = discovery.authorization_server
    client_issuer = client.issuer if client else None
    for issuer in (token.bound_issuer, client_issuer):
        if issuer and not _is_same_issuer(issuer, server.issuer):
            return None

    registered = None
    if client and token.bound_issuer and token.bound_client_id == client.client_id:
        is_document = client.client_id.startswith("https://") and not client.client_secret
        registered = RegisteredClient(
            kind="metadata_document" if is_document else "dynamic",
            issuer=server.issuer,
            client_id=client.client_id,
            client_secret=client.client_secret,
            client_secret_expires_at=client.client_secret_expires_at or None,
            token_endpoint_auth_method=client.token_endpoint_auth_method,
        )
    return Tokens(
        access_token=token.access_token,
        refresh_token=token.refresh_token if registered else None,
        scopes=tuple((token.scope or "").split()),
        authorization_server=server,
        resource=discovery.resource,
        client=registered,
    )


def keyring_token_status(
    identities: tuple[str, ...], service: str = "fast-agent-mcp"
) -> Literal["saved", "missing", "unavailable"]:
    """Check only the requested token slots, without a write probe or token exchange."""
    try:
        maybe_print_keyring_access_notice(purpose="checking MCP OAuth tokens")
        import keyring

        for identity in identities:
            if keyring.get_password(service, f"oauth:tokens:{identity}"):
                return "saved"
        return "missing"
    except Exception:
        return "unavailable"


def keyring_token_present(identity: str, service: str = "fast-agent-mcp") -> bool:
    """Return True when a stored OAuth token exists for the given identity."""
    return keyring_token_status((identity,), service) == "saved"


async def _print_authorization_link(
    auth_url: str, warn_if_no_keyring: bool = False, *, show_link: bool = True
) -> None:
    """Emit a clickable authorization link using rich console markup.

    If warn_if_no_keyring is True and the OS keyring backend is unavailable,
    print a warning to indicate tokens won't be persisted.
    """
    if show_link:
        _safe_console_print(
            "[bold]Open this link to authorize:[/bold]",
            fallback="Open this link to authorize:",
        )
        _safe_console_print(
            f"[link={auth_url}]{auth_url}[/link]",
            fallback=auth_url,
        )
    if warn_if_no_keyring:
        from fast_agent.core.keyring_utils import get_keyring_status

        status = get_keyring_status()
        if not status.writable:
            backend_note = (
                "Keyring backend not available"
                if not status.available
                else f"Keyring backend '{status.name}' not writable"
            )
            warning = Text("Warning:", style="yellow")
            warning.append(f" {backend_note} — tokens will not be persisted.")
            _safe_console_print(
                warning,
                fallback=f"Warning: {backend_note} — tokens will not be persisted.",
            )
    logger.info("OAuth authorization URL emitted to console")


def _safe_stderr_write(text: str) -> None:
    line = text if text.endswith("\n") else f"{text}\n"
    try:
        sys.stderr.write(line)
        sys.stderr.flush()
        return
    except Exception:
        pass

    try:
        fd = os.open("/dev/tty", os.O_WRONLY | os.O_NOCTTY)
    except Exception:
        return

    with suppress(Exception):
        os.set_blocking(fd, True)

    try:
        with os.fdopen(fd, "w", buffering=1, encoding="utf-8", errors="replace") as tty:
            tty.write(line)
            tty.flush()
    except Exception:
        with suppress(OSError):
            os.close(fd)


def _safe_console_print(
    message: object,
    *,
    markup: bool = True,
    fallback: str | None = None,
) -> None:
    for _ in range(2):
        try:
            console.ensure_blocking_console()
            console.console.print(message, markup=markup)
            return
        except BlockingIOError:
            continue
        except Exception:
            break

    _safe_stderr_write(fallback if fallback is not None else str(message))


def _read_callback_url_with_abort(
    prompt: str,
    abort_event: threading.Event | None,
    *,
    poll_seconds: float = 0.2,
) -> str:
    """Read a callback URL from stdin while allowing cooperative cancellation."""
    import select

    _safe_stderr_write(prompt)

    while True:
        if abort_event is not None and abort_event.is_set():
            raise OAuthFlowCancelledError("OAuth callback input cancelled")

        ready, _, _ = select.select([sys.stdin], [], [], poll_seconds)
        if not ready:
            continue

        line = sys.stdin.readline()
        if line == "":
            raise RuntimeError("No callback URL received (stdin closed)")
        return line


async def _emit_oauth_error(
    context: _OAuthCallbackContext,
    message: str,
    *,
    is_timeout: bool = False,
) -> None:
    await _emit_oauth_event(
        context.event_handler,
        OAuthEvent(
            event_type="oauth_error",
            server_name=context.server_name,
            message=message,
            is_timeout=is_timeout,
        ),
    )


async def _emit_oauth_callback_received(context: _OAuthCallbackContext) -> None:
    await _emit_oauth_event(
        context.event_handler,
        OAuthEvent(
            event_type="callback_received",
            server_name=context.server_name,
            message="OAuth callback received. Completing token exchange…",
        ),
    )


async def _emit_oauth_wait_start(
    context: _OAuthCallbackContext,
    wait_start_message: str,
) -> None:
    await _emit_oauth_event(
        context.event_handler,
        OAuthEvent(
            event_type="wait_start",
            server_name=context.server_name,
            message=wait_start_message,
        ),
    )
    if context.emit_console_output:
        _safe_console_print(wait_start_message, markup=False)
        _safe_console_print(
            "[dim]Press Ctrl+C to cancel and return to prompt.[/dim]",
            fallback="Press Ctrl+C to cancel and return to prompt.",
        )


async def _emit_oauth_wait_end(context: _OAuthCallbackContext) -> None:
    await _emit_oauth_event(
        context.event_handler,
        OAuthEvent(
            event_type="wait_end",
            server_name=context.server_name,
            message="OAuth callback wait ended.",
        ),
    )


def _pasted_callback_url(context: _OAuthCallbackContext, pasted: str) -> str:
    """Return the redirect URI with the pasted URL's query, e.g. if a tunnel changed the address."""
    extract_oauth_callback_params(pasted)
    query = urlsplit(pasted.strip()).query
    return f"http://127.0.0.1:{context.selected_redirect_port}{context.redirect_path}?{query}"


async def _wait_for_device(
    grant: DeviceGrant,
    http: httpx.AsyncClient,
    context: _OAuthCallbackContext,
) -> Tokens:
    """Keep the device secret in the poller, never in the UI or event stream."""
    from fast_agent.integrations.herdr_lifecycle import herdr_blocked

    live = resolve_live_oauth_callback_prompt() if context.allow_paste_fallback else None
    message = f"Open {grant.verification_uri} and enter code {grant.user_code}"
    if live is None:
        _safe_console_print(message, markup=False)
        if grant.link != grant.verification_uri:
            _safe_console_print(f"Or open the approval link: {grant.link}", markup=False)
        _safe_console_print(
            "Check that the code matches before approving. This request resumes automatically."
        )
    tasks: set[asyncio.Future[Any]] = set()
    try:
        async with asyncio.timeout(grant.expires_in):
            if live is not None:
                request = OAuthCallbackPromptRequest(
                    server_name=context.server_name,
                    authorization_url=grant.link,
                    redirect_uri="",
                    abort_event=context.abort_event,
                    reason="Waiting for device authorization",
                    device_user_code=grant.user_code,
                    device_verification_uri=grant.verification_uri,
                )
                tasks.add(asyncio.ensure_future(live(request)))
            poll = asyncio.create_task(grant.poll(http))
            tasks.add(poll)
            with herdr_blocked(kind="auth", activate=live is not None):
                while True:
                    done, _ = await asyncio.wait(
                        tasks, timeout=0.2, return_when=asyncio.FIRST_COMPLETED
                    )
                    if context.abort_event is not None and context.abort_event.is_set():
                        raise OAuthFlowCancelledError("OAuth authorization cancelled")
                    if poll in done:
                        return poll.result()
                    if done:
                        next(iter(done)).result()
                        raise OAuthFlowCancelledError("OAuth authorization cancelled")
    except AuthorizationFailedError as exc:
        await _emit_oauth_error(context, str(exc))
        raise
    except TimeoutError:
        message = "OAuth device code expired. Reconnect to request a new one."
        await _emit_oauth_error(context, message, is_timeout=True)
        raise OAuthCallbackTimeoutError(message) from None
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _wait_for_callback_or_paste(
    server: _CallbackServer,
    context: _OAuthCallbackContext,
    live_prompt: LiveOAuthCallbackPromptFn,
) -> str:
    """Offer the link and a paste field in the live UI while the listener waits.

    Whichever delivers the callback first wins; dismissing the prompt cancels.
    """
    from fast_agent.integrations.herdr_lifecycle import herdr_blocked

    stop = threading.Event()
    shown = asyncio.Event()
    request = OAuthCallbackPromptRequest(
        server_name=context.server_name,
        authorization_url=context.authorization_url,
        redirect_uri=f"http://127.0.0.1:{context.selected_redirect_port}{context.redirect_path}",
        abort_event=context.abort_event,
        reason="Waiting for browser authorization",
        awaiting_browser=True,
        on_shown=shown.set,
    )
    # The deadline below starts once the link is visible, not while it is queued.
    callback = asyncio.ensure_future(
        run_in_thread(server.wait, timeout_seconds=sys.maxsize, abort_event=stop)
    )
    prompt = asyncio.ensure_future(live_prompt(request))
    pending: set[asyncio.Future[Any]] = {callback, prompt}
    loop = asyncio.get_running_loop()
    deadline: float | None = None
    try:
        with herdr_blocked(kind="auth", activate=True):
            while True:
                done, pending = await asyncio.wait(
                    pending, timeout=0.2, return_when=asyncio.FIRST_COMPLETED
                )
                if context.abort_event is not None and context.abort_event.is_set():
                    raise OAuthFlowCancelledError("OAuth authorization cancelled")
                if callback in done:
                    return callback.result()
                if deadline is None and shown.is_set():
                    deadline = loop.time() + _OAUTH_CALLBACK_TIMEOUT_SECONDS
                if deadline is not None and loop.time() >= deadline:
                    raise TimeoutError("Timeout waiting for OAuth callback")
                if prompt not in done:
                    continue
                if (error := prompt.exception()) is not None:
                    # The browser can still reach the listener without the prompt.
                    logger.warning(
                        "OAuth authorization prompt failed", error_type=type(error).__name__
                    )
                    if context.authorization_url:
                        await _print_authorization_link(context.authorization_url)
                    shown.set()
                    continue
                pasted = prompt.result()
                if pasted is None:
                    raise OAuthFlowCancelledError("OAuth authorization cancelled")
                try:
                    return _pasted_callback_url(context, pasted)
                except RuntimeError:
                    # Parser diagnostics may contain provider-controlled query values.
                    raise OAuthCallbackRejectedError(
                        "Invalid OAuth callback URL or authorization was denied."
                    ) from None
    finally:
        stop.set()  # Cancelling cannot interrupt the listener thread.
        prompt.cancel()
        await asyncio.gather(callback, prompt, return_exceptions=True)


async def _capture_local_oauth_callback(
    context: _OAuthCallbackContext,
) -> str:
    live_prompt = resolve_live_oauth_callback_prompt() if context.allow_paste_fallback else None
    if live_prompt is None:
        return await _listen_for_oauth_callback(context, None)

    context = replace(context, emit_console_output=False)
    # Pause the connection's startup timer while waiting for an earlier login.
    await _emit_oauth_wait_start(context, "Waiting to authorize (startup timer paused)…")
    async with _live_login_lock():
        return await _listen_for_oauth_callback(context, live_prompt)


async def _listen_for_oauth_callback(
    context: _OAuthCallbackContext,
    live_prompt: LiveOAuthCallbackPromptFn | None,
) -> str:
    # Bind only the selected primary redirect port, because the authorization URL
    # already names it.
    server = _CallbackServer(
        port=context.selected_redirect_port,
        path=context.redirect_path,
    )
    server.start()

    try:
        callback_uri = _trace_url(server.get_redirect_uri())
        await _emit_oauth_wait_start(
            context,
            f"Waiting for OAuth callback at {callback_uri} (startup timer paused)…",
        )

        try:
            if live_prompt is not None:
                result = await _wait_for_callback_or_paste(server, context, live_prompt)
            else:
                result = await run_in_thread(
                    server.wait,
                    timeout_seconds=_OAUTH_CALLBACK_TIMEOUT_SECONDS,
                    abort_event=context.abort_event,
                )
            await _emit_oauth_callback_received(context)
            return result
        except OAuthFlowCancelledError as exc:
            await _emit_oauth_error(context, "OAuth authorization cancelled.")
            raise OAuthFlowCancelledError("OAuth authorization cancelled") from exc
        except OAuthCallbackRejectedError as exc:
            await _emit_oauth_error(context, str(exc))
            raise
        except TimeoutError as exc:
            timeout_message = "OAuth authorization was not completed in time."
            await _emit_oauth_error(context, timeout_message, is_timeout=True)
            raise OAuthCallbackTimeoutError(timeout_message) from exc
        finally:
            await _emit_oauth_wait_end(context)
    finally:
        server.stop()


async def _await_with_abort(
    awaitable: Awaitable[str | None],
    abort_event: threading.Event | None,
    *,
    poll_seconds: float = 0.2,
) -> str | None:
    """Await ``awaitable`` while polling ``abort_event`` in a sibling watcher task."""
    if abort_event is None:
        return await awaitable
    if abort_event.is_set():
        task_to_close = asyncio.ensure_future(awaitable)
        task_to_close.cancel()
        with suppress(asyncio.CancelledError):
            await task_to_close
        raise OAuthFlowCancelledError("OAuth authorization cancelled")

    prompt_task: asyncio.Task[str | None] = asyncio.ensure_future(awaitable)

    async def _watch_abort() -> None:
        while not prompt_task.done():
            if abort_event.is_set():
                prompt_task.cancel()
                return
            await asyncio.sleep(poll_seconds)

    watcher = asyncio.create_task(_watch_abort())
    try:
        return await prompt_task
    except asyncio.CancelledError:
        if abort_event.is_set():
            raise OAuthFlowCancelledError("OAuth authorization cancelled") from None
        raise
    finally:
        if not watcher.done():
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher


async def _capture_pasted_oauth_callback(
    context: _OAuthCallbackContext,
    *,
    reason: str = "",
) -> str:
    live_prompt = resolve_live_oauth_callback_prompt()
    wait_context = (
        replace(context, emit_console_output=False) if live_prompt is not None else context
    )
    await _emit_oauth_wait_start(
        wait_context,
        "Waiting for pasted OAuth callback URL (startup timer paused)…",
    )

    if context.abort_event is not None and context.abort_event.is_set():
        await _emit_oauth_wait_end(wait_context)
        raise OAuthFlowCancelledError("OAuth authorization cancelled")

    callback_url = ""
    read_error = None
    try:
        from fast_agent.integrations.herdr_lifecycle import herdr_blocked

        if live_prompt is not None:
            req = OAuthCallbackPromptRequest(
                server_name=context.server_name,
                authorization_url=context.authorization_url,
                redirect_uri=f"http://127.0.0.1:{context.selected_redirect_port}{context.redirect_path}",
                abort_event=context.abort_event,
                reason=reason or "Local callback server unavailable",
            )
            with herdr_blocked(kind="auth", activate=True):
                pasted = await _await_with_abort(live_prompt(req), context.abort_event)
            if pasted is None:
                raise OAuthFlowCancelledError("OAuth authorization cancelled")
            callback_url = pasted.strip()
        else:
            if context.emit_console_output:
                _safe_stderr_write("Paste the full callback URL after authorization:")

            with herdr_blocked(kind="auth"):
                callback_url = (
                    await run_in_thread(
                        _read_callback_url_with_abort,
                        "Callback URL:",
                        context.abort_event,
                    )
                ).strip()
    except OAuthFlowCancelledError:
        await _emit_oauth_error(context, "OAuth authorization cancelled.")
        raise
    except Exception as exc:
        read_error = f"Failed to read callback URL from user ({type(exc).__name__})"
        await _emit_oauth_error(context, read_error)
    finally:
        await _emit_oauth_wait_end(wait_context)

    if read_error is not None:
        # Error reporters can inspect __context__ even if the traceback suppresses it.
        raise OAuthCallbackRejectedError(read_error)

    try:
        result = _pasted_callback_url(context, callback_url)
    except RuntimeError:
        pass
    else:
        await _emit_oauth_callback_received(context)
        return result

    # Parser diagnostics may contain decoded, provider-controlled query values.
    message = "Invalid OAuth callback URL or authorization was denied."
    await _emit_oauth_error(context, message)
    raise OAuthCallbackRejectedError(message)


async def _handle_oauth_callback(
    context: _OAuthCallbackContext,
) -> str:
    try:
        return await _capture_local_oauth_callback(context)
    except (OAuthCallbackRejectedError, OAuthCallbackTimeoutError, OAuthFlowCancelledError):
        raise
    except Exception as exc:
        reason = f"Local callback server unavailable ({type(exc).__name__})"

    if context.abort_event is not None and context.abort_event.is_set():
        raise OAuthFlowCancelledError("OAuth authorization cancelled")

    if not context.allow_paste_fallback:
        message = (
            "OAuth local callback server unavailable and paste fallback is disabled "
            "for this connection mode."
        )
        await _emit_oauth_error(context, message)
        raise OAuthError(message)

    message = f"{reason}; using paste URL fallback."
    logger.info(message)
    await _emit_oauth_error(context, message)
    return await _capture_pasted_oauth_callback(context, reason=reason)


# Windows Credential Manager limits a value to 2560 bytes of UTF-16.
_MAX_PLAIN_KEYRING_CHARS = 1280
_keyring_lock = threading.Lock()


class KeyringOAuthStore:
    """An `OAuthStore` that keeps one server's tokens in the OS keychain using 'keyring'.

    Pending logins stay in memory, and so do the tokens if the keyring can't be written.
    Reads are cached, as some keychains prompt for each one. Every write first reads the
    keyring again, so the SDK sees tokens that another process has refreshed.
    """

    def __init__(
        self,
        service_name: str,
        server_identity: str,
        legacy_identity: str | None = None,
    ) -> None:
        self._service = service_name
        self._identity = server_identity
        self._identities = tuple(dict.fromkeys(filter(None, (server_identity, legacy_identity))))
        self._transient = InMemoryOAuthStore()
        self._tokens: str | None = None
        self._loaded = False
        self._persisted = True

    async def get(self, key: StoreKey, /) -> str | None:
        if key.kind != "tokens" or key.context is None:
            return await self._transient.get(key)
        if not self._loaded:
            self._read_keyring(key.context)
        return self._tokens

    async def compare_and_set(
        self, key: StoreKey, expected: str | None, value: str | None, ttl: int | None, /
    ) -> bool:
        if key.kind != "tokens" or key.context is None:
            return await self._transient.compare_and_set(key, expected, value, ttl)
        with _keyring_lock:
            self._read_keyring(key.context)
            if self._tokens != expected:
                return False
            self._persisted = self._write_keyring(value, is_new=expected is None)
            self._tokens = value
            self._loaded = True
            return True

    def load_previous_credentials(
        self,
    ) -> tuple[OAuthToken | None, OAuthClientInformationFull | None]:
        """Return credentials that fast-agent saved before it used `mcp.client.oauth`."""
        try:
            maybe_print_keyring_access_notice(purpose="loading MCP OAuth tokens")
            token = self._first_password("oauth:tokens")
            if not token or "access_token" not in json.loads(token):
                return None, None
            client = self._first_password("oauth:client_info")
            return (
                OAuthToken.model_validate_json(token),
                OAuthClientInformationFull.model_validate_json(client) if client else None,
            )
        except Exception:
            return None, None

    def _first_password(self, prefix: str) -> str | None:
        import keyring

        passwords = (
            keyring.get_password(self._service, f"{prefix}:{identity}")
            for identity in self._identities
        )
        return next(filter(None, passwords), None)

    def _read_keyring(self, context: AuthContext) -> None:
        if not self._persisted:
            return
        try:
            maybe_print_keyring_access_notice(purpose="loading MCP OAuth tokens")
            import keyring

            payload = keyring.get_password(self._service, f"oauth:tokens:{self._identity}")
        except Exception:
            return
        self._tokens = _decode_stored_tokens(payload, context)
        self._loaded = True

    def _write_keyring(self, value: str | None, *, is_new: bool) -> bool:
        if value is None:
            clear_keyring_token(self._identity, self._service)
            return True
        try:
            maybe_print_keyring_access_notice(purpose="saving MCP OAuth tokens")
            import keyring

            payload = _encode_stored_tokens(value)
            keyring.set_password(self._service, f"oauth:tokens:{self._identity}", payload)
        except Exception as exc:
            logger.warning(
                "Could not save MCP OAuth tokens in the keyring; keeping them in memory",
                error_type=type(exc).__name__,
            )
            return False
        add_identity_to_index(self._service, self._identity)
        if is_new:
            # The tokens now include their client, so drop a registration saved separately.
            with suppress(Exception):
                keyring.delete_password(self._service, f"oauth:client_info:{self._identity}")
        return True


def _encode_stored_tokens(value: str) -> str:
    if len(value) <= _MAX_PLAIN_KEYRING_CHARS:
        return value
    return base64.b85encode(zlib.compress(value.encode())).decode()


def _decode_stored_tokens(payload: str | None, context: AuthContext) -> str | None:
    """Return the SDK's value, or `None` if there is none or an older fast-agent wrote it."""
    if not payload:
        return None
    try:
        if not payload.startswith("{"):
            payload = zlib.decompress(base64.b85decode(payload)).decode()
        value = json.loads(payload)
    except (ValueError, zlib.error):
        return None
    if "context" not in value:
        return None
    # Endpoints with the same OAuth resource share tokens, but the SDK expects its exact URL.
    if value["context"] != asdict(context):
        value["context"] = asdict(context)
        return json.dumps(value)
    return payload


# --- Keyring index helpers (to enable cross-platform token enumeration) ---


_INDEX_USERNAME = "oauth:index"


def _read_index(service: str) -> set[str]:
    try:
        maybe_print_keyring_access_notice(purpose="reading MCP OAuth token index")
        import keyring

        raw = keyring.get_password(service, _INDEX_USERNAME)
        if not raw:
            return set()
        data = json.loads(raw)
        if isinstance(data, list):
            return {str(x) for x in data}
        return set()
    except Exception:
        return set()


def _write_index(service: str, identities: set[str]) -> None:
    try:
        maybe_print_keyring_access_notice(purpose="updating MCP OAuth token index")
        import keyring

        payload = json.dumps(sorted(identities))
        keyring.set_password(service, _INDEX_USERNAME, payload)
    except Exception:
        pass


def add_identity_to_index(service: str, identity: str) -> None:
    identities = _read_index(service)
    if identity not in identities:
        identities.add(identity)
        _write_index(service, identities)


def remove_identity_from_index(service: str, identity: str) -> None:
    identities = _read_index(service)
    if identity in identities:
        identities.remove(identity)
        _write_index(service, identities)


def list_keyring_credentials(service: str = "fast-agent-mcp") -> list[str]:
    """List indexed resources containing tokens or OAuth client registration."""
    return [
        resource
        for resource in sorted(_read_index(service))
        if keyring_credential_present(resource, service)
    ]


def keyring_credential_present(resource: str, service: str = "fast-agent-mcp") -> bool:
    """Return whether a resource has tokens or OAuth client registration."""
    try:
        maybe_print_keyring_access_notice(purpose="checking MCP OAuth credentials")
        import keyring

        return bool(
            keyring.get_password(service, f"oauth:tokens:{resource}")
            or keyring.get_password(service, f"oauth:client_info:{resource}")
        )
    except Exception:
        return False


def clear_keyring_token(identity: str, service: str = "fast-agent-mcp") -> bool:
    """Remove token+client info for identity and update the index.

    Returns True if anything was removed.
    """
    removed = False
    try:
        maybe_print_keyring_access_notice(purpose="clearing MCP OAuth tokens")
        import keyring

        for prefix in ("oauth:tokens", "oauth:client_info"):
            with suppress(Exception):
                keyring.delete_password(service, f"{prefix}:{identity}")
                removed = True
        if removed:
            remove_identity_from_index(service, identity)
    except Exception:
        return False
    return removed


def _default_client_metadata_url() -> str | None:
    # Use a default CIMD URL so OAuth can avoid dynamic client registration
    # on providers that don't expose registration endpoints.
    env_client_metadata_url = os.environ.get("FAST_AGENT_OAUTH_CLIENT_METADATA_URL")
    if env_client_metadata_url is None:
        return DEFAULT_CLIENT_METADATA_URL
    return strip_to_none(env_client_metadata_url)


def _configured_oauth_scopes(scope: str | list[str] | None) -> tuple[str, ...] | None:
    scopes = " ".join(scope) if isinstance(scope, list) else scope or ""
    return tuple(scopes.split()) or None


def _oauth_provider_settings(server_config: MCPServerSettings) -> _OAuthProviderSettings:
    auth_config = server_config.auth
    client_metadata_url = _default_client_metadata_url()
    if auth_config is None:
        return _OAuthProviderSettings(
            enabled=True,
            redirect_port=3030,
            redirect_path="/callback",
            scopes=None,
            persist_mode="keyring",
            client_metadata_url=client_metadata_url,
        )

    if auth_config.client_metadata_url is not None:
        client_metadata_url = auth_config.client_metadata_url

    return _OAuthProviderSettings(
        enabled=auth_config.oauth,
        redirect_port=auth_config.redirect_port,
        redirect_path=auth_config.redirect_path,
        scopes=_configured_oauth_scopes(auth_config.scope),
        persist_mode=auth_config.persist,
        client_metadata_url=client_metadata_url,
    )


def _oauth_redirect_uris(
    *,
    selected_redirect_port: int,
    configured_redirect_port: int,
    redirect_path: str,
) -> list[str]:
    # Use 127.0.0.1 (loopback IP) for RFC 8252 compliance. Per RFC 8252
    # Section 7.3, authorization servers MUST allow any port for loopback IP
    # redirect URIs. Register fallback ports for servers that do not fully
    # implement RFC 8252 dynamic port matching.
    ports = dict.fromkeys((selected_redirect_port, configured_redirect_port, *_FALLBACK_PORTS))
    # 0 asks the OS to choose a port; it is not itself a valid redirect destination.
    return [f"http://127.0.0.1:{port}{redirect_path}" for port in ports if port != 0]


def _oauth_server_settings(
    settings: _OAuthProviderSettings,
    *,
    server_url: str,
    selected_redirect_port: int,
) -> ServerSettings:
    redirect_uris = _oauth_redirect_uris(
        selected_redirect_port=selected_redirect_port,
        configured_redirect_port=settings.redirect_port,
        redirect_path=settings.redirect_path,
    )
    return ServerSettings(
        scopes=settings.scopes,
        redirect_uri=redirect_uris[0],
        # `redirect_path` is configurable, and published client metadata documents list
        # it as it is. The SDK still checks `iss` if the authorization server sends it.
        allow_fixed_redirect_uri=True,
        registration_params={"redirect_uris": redirect_uris},
        # Many servers support S256 without advertising it. Every login uses it.
        assume_pkce_support=True,
        # The user chose this URL. Other plain HTTP URLs are still refused.
        allow_insecure_http=urlsplit(server_url).scheme.casefold() == "http",
    )


def _oauth_store(
    server_config: MCPServerSettings,
    settings: _OAuthProviderSettings,
) -> OAuthStore:
    if settings.persist_mode == "keyring":
        identities = compute_server_identity_candidates(server_config)
        return KeyringOAuthStore(
            service_name="fast-agent-mcp",
            server_identity=identities[0],
            legacy_identity=identities[1] if len(identities) > 1 else None,
        )
    return InMemoryOAuthStore()


def _oauth_http_client(server_config: MCPServerSettings) -> httpx.AsyncClient:
    """Create the client for discovery, registration and token requests."""

    async def trace_request(request: httpx.Request) -> None:
        _trace_oauth_http("OAuth request", request)

    async def trace_response(response: httpx.Response) -> None:
        _trace_oauth_http("OAuth response", response.request, response)

    client_kwargs: dict[str, Any] = {}
    if server_config.disallow_private_networks:
        client_kwargs["trust_env"] = False
        client_kwargs["transport"] = SafeAsyncHTTPTransport(
            allowed_local_origins=server_config.allowed_local_origins,
            allowed_private_origins=server_config.allowed_private_origins,
        )
    else:
        # Discovery and token endpoints may use HTTPS even for a local HTTP server.
        client_kwargs["verify"] = http_tls_context()
    return httpx.AsyncClient(
        event_hooks={"request": [trace_request], "response": [trace_response]}, **client_kwargs
    )


def build_oauth_provider(
    server_config: MCPServerSettings,
    *,
    event_handler: OAuthEventHandler | None = None,
    emit_console_output: bool = True,
    abort_event: threading.Event | None = None,
    allow_paste_fallback: bool = True,
) -> FastAgentOAuth | None:
    """
    Build the OAuth `httpx2.Auth` for the given server config if applicable.

    Returns None for unsupported transports, or when disabled via config.
    """
    if not uses_mcp_remote_transport(server_config.transport):
        return None

    settings = _oauth_provider_settings(server_config)
    server_url = server_config.url
    if not settings.enabled or not server_url:
        return None

    server_name = server_config.name or "default"
    auth_config = server_config.auth
    explicit_client = (auth_config and auth_config.client_metadata_url) or strip_to_none(
        os.getenv("FAST_AGENT_OAUTH_CLIENT_METADATA_URL")
    )
    prefer_device = env_flag(
        "FAST_AGENT_MCP_DEVICE_CODE", default=auth_config is None or auth_config.device_code
    )
    selected_redirect_port = _select_oauth_redirect_port(settings.redirect_port)
    if env_flag(_OAUTH_TRACE_ENV):
        _print_oauth_trace(
            f"[MCP OAuth] configured persistence={settings.persist_mode} "
            f"client={'metadata-url' if settings.client_metadata_url else 'dynamic-registration'}"
        )
        logger.info(
            "MCP OAuth provider configured",
            persistence=settings.persist_mode,
            client_id_mode=(
                "metadata-url"
                if settings.client_metadata_url is not None
                else "dynamic-registration"
            ),
        )

    def http_client_factory() -> httpx.AsyncClient:
        return _oauth_http_client(server_config)

    async def _show_authorization_url(authorization_url: str) -> None:
        await _emit_oauth_event(
            event_handler,
            OAuthEvent(
                event_type="authorization_url",
                server_name=server_name,
                url=authorization_url,
                message="Open this link to authorize",
            ),
        )

        if emit_console_output:
            # A live UI shows the link in its authorization sheet instead.
            sheet = allow_paste_fallback and resolve_live_oauth_callback_prompt() is not None
            # Warn if persisting to keyring but no backend is available
            await _print_authorization_link(
                authorization_url,
                warn_if_no_keyring=(settings.persist_mode == "keyring"),
                show_link=not sheet,
            )

    async def _authorize(auth: UserAuth, challenge: Challenge | None) -> None:
        try:
            if challenge is None:
                challenge = await _request_challenge(auth.server_url, http_client_factory)
            context = _OAuthCallbackContext(
                event_handler=event_handler,
                server_name=server_name,
                emit_console_output=emit_console_output,
                abort_event=abort_event,
                selected_redirect_port=selected_redirect_port,
                redirect_path=settings.redirect_path,
                allow_paste_fallback=allow_paste_fallback,
            )
            # URL-only integrations cannot display the comparison code.
            live = allow_paste_fallback and resolve_live_oauth_callback_prompt() is not None
            mode: Literal["off", "auto", "cimd"] = "off"
            if prefer_device and (live or emit_console_output):
                mode = "cimd" if explicit_client else "auto"
            prefer = steps.device_mode.set(mode)
            try:
                try:
                    request = await auth.start_authorization(challenge)
                finally:
                    steps.device_mode.reset(prefer)
            except _DeviceAuthorizationRequired as device:
                await _emit_oauth_wait_start(
                    replace(context, emit_console_output=False),
                    "Waiting for device authorization…",
                )
                try:
                    async with _live_login_lock(), http_client_factory() as http:
                        grant = await start_device_grant(
                            http, auth.server_url, device.discovery, device.scopes, device.client
                        )
                        if emit_console_output and settings.persist_mode == "keyring":
                            await _print_authorization_link(
                                grant.link, warn_if_no_keyring=True, show_link=False
                            )
                        tokens = await _wait_for_device(grant, http, context)
                except DeviceGrantUnsupported:
                    # Only registration or grant negotiation can signal this,
                    # never denial, cancellation, timeout or a polling error.
                    pass
                else:
                    await auth.set_tokens(tokens)
                    return
                finally:
                    await _emit_oauth_wait_end(context)
                request = await auth.start_authorization(challenge)
            await _show_authorization_url(request.url)
            callback_url = await _handle_oauth_callback(
                replace(context, authorization_url=request.url)
            )
            await auth.finish_authorization(callback_url)
        except Exception as exc:
            # Messages can include authorization URLs or response contents.
            logger.error("OAuth flow error", error_type=type(exc).__name__)
            raise

    store = _oauth_store(server_config, settings)
    server_settings = _oauth_server_settings(
        settings, server_url=server_url, selected_redirect_port=selected_redirect_port
    )
    steps = _EndpointOAuthSteps(http_client_factory)

    def _user_auth(*, interactive: bool) -> UserAuth:
        app = OAuthApp(
            "fast-agent",
            store=store,
            authorization_handler=_authorize if interactive else None,
            client_metadata_url=settings.client_metadata_url,
            server_settings={server_url: server_settings},
            steps=steps,
            http_client_factory=http_client_factory,
        )
        # The SDK compares this with the URL that the transport was given.
        return app.auth(server_url, user_id="local")

    # The SDK shares a failed login with concurrent requests, so a background request
    # that may not prompt needs a separate app.
    return FastAgentOAuth(
        interactive=_user_auth(interactive=True),
        silent=_user_auth(interactive=False),
        store=store if isinstance(store, KeyringOAuthStore) else None,
    )
