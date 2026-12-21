"""
OAuth v2.1 integration helpers for MCP client transports.

Provides token storage (in-memory and OS keyring), a local callback server
with paste-URL fallback, and a builder for OAuthClientProvider that can be
passed to SSE/HTTP transports as the `auth` parameter.
"""

from __future__ import annotations

import asyncio
import os
import socket
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING, Any, ClassVar, Literal
from urllib.parse import parse_qs, urlparse, urlunparse
from weakref import WeakKeyDictionary

from mcp.client.auth import (
    AuthorizationCodeResult,
    OAuthFlowError,
    TokenStorage,
)
from mcp.client.auth import OAuthClientProvider as _BaseOAuthClientProvider
from mcp.client.auth.oauth2 import check_registration_usable
from mcp.client.auth.utils import (
    build_oauth_authorization_server_metadata_discovery_urls,
    build_protected_resource_metadata_discovery_urls,
    create_client_info_from_metadata_url,
    create_client_registration_request,
    create_oauth_metadata_request,
    extract_field_from_www_auth,
    extract_resource_metadata_from_www_auth,
    extract_scope_from_www_auth,
    get_client_metadata_scopes,
    handle_protected_resource_response,
    handle_registration_response,
    should_use_client_metadata_url,
)
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthToken,
)
from mcp.shared.inbound import MCP_PROTOCOL_VERSION_HEADER
from pydantic import AnyUrl
from rich.text import Text

from fast_agent.core.keyring_utils import maybe_print_keyring_access_notice
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.oauth_callback_parse import _extract_oauth_callback_params
from fast_agent.mcp.oauth_prompt import (
    OAuthCallbackPromptRequest,
    resolve_live_oauth_callback_prompt,
)
from fast_agent.ui import console
from fast_agent.utils.async_utils import run_in_thread
from fast_agent.utils.env import env_flag
from fast_agent.utils.text import strip_to_none
from fast_agent.utils.transports import uses_mcp_remote_transport

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    import httpx2 as httpx

    from fast_agent.config import MCPServerSettings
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


class OAuthCallbackTimeoutError(TimeoutError):
    """Raised when OAuth authorization callback does not arrive in time."""


class OAuthFlowCancelledError(RuntimeError):
    """Raised when an in-flight OAuth flow is cancelled by the caller."""


class OAuthCallbackRejectedError(RuntimeError):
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
    scope: str | None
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


class InMemoryTokenStorage(TokenStorage):
    """Non-persistent token storage (process memory only)."""

    def __init__(self) -> None:
        self._tokens: OAuthToken | None = None
        self._client_info: OAuthClientInformationFull | None = None

    async def get_tokens(self) -> OAuthToken | None:
        return self._tokens

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self._tokens = tokens

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        return self._client_info

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._client_info = client_info


@dataclass
class _CallbackResult:
    authorization_code: str | None = None
    state: str | None = None
    issuer: str | None = None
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
            self._result.authorization_code = params["code"][0]
            self._result.state = params.get("state", [None])[0]
            self._result.issuer = params.get("iss", [None])[0]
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


class _CallbackServer:
    """Simple background HTTP server to receive a single OAuth callback.

    Uses 127.0.0.1 (loopback IP) instead of localhost for RFC 8252 compliance.
    Per RFC 8252 Section 7.3, authorization servers MUST allow any port for
    loopback IP redirect URIs, enabling dynamic port allocation.
    """

    # Fallback ports to try if preferred port is unavailable
    FALLBACK_PORTS: ClassVar[list[int]] = [3030, 3031, 3032, 8080, 0]  # 0 = ephemeral port

    def __init__(
        self,
        port: int,
        path: str,
        *,
        fallback_ports: list[int] | None = None,
    ) -> None:
        self._preferred_port = port
        self._path = path.rstrip("/") or "/callback"
        self._fallback_ports = list(
            self.FALLBACK_PORTS if fallback_ports is None else fallback_ports
        )
        self._result = _CallbackResult()
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._actual_port: int | None = None

    def _make_handler(self) -> Callable[..., BaseHTTPRequestHandler]:
        result = self._result
        expected_path = self._path

        def handler(*args, **kwargs):
            return _CallbackHandler(*args, result=result, expected_path=expected_path, **kwargs)

        return handler

    def _try_bind(self, port: int) -> HTTPServer | None:
        """Try to bind to the given port. Returns server if successful, None otherwise."""
        try:
            # Use 127.0.0.1 (loopback IP) for RFC 8252 compliance
            return HTTPServer(("127.0.0.1", port), self._make_handler())
        except OSError as e:
            # EADDRINUSE (98 on Linux, 48 on macOS) or similar
            logger.debug(f"Port {port} unavailable: {e}")
            return None

    def start(self) -> None:
        """Start the callback server, trying fallback ports if preferred is unavailable."""
        # Build list of ports to try: preferred first, then fallbacks
        ports_to_try = [self._preferred_port]
        for p in self._fallback_ports:
            if p not in ports_to_try:
                ports_to_try.append(p)

        for port in ports_to_try:
            server = self._try_bind(port)
            if server is not None:
                self._server = server
                # Get actual port (important when using ephemeral port 0)
                self._actual_port = self._server.server_address[1]
                self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
                self._thread.start()
                logger.info(
                    f"OAuth callback server listening on {_trace_url(self.get_redirect_uri())}"
                )
                if self._actual_port != self._preferred_port:
                    logger.info(
                        f"Note: Using port {self._actual_port} instead of preferred port {self._preferred_port}"
                    )
                return

        raise OSError(
            f"Could not bind to any port. Tried: {ports_to_try}. All ports may be in use."
        )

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
    ) -> AuthorizationCodeResult:
        start = time.time()
        while time.time() - start < timeout_seconds:
            if abort_event is not None and abort_event.is_set():
                raise OAuthFlowCancelledError("OAuth callback wait cancelled")
            if self._result.authorization_code:
                return AuthorizationCodeResult(
                    code=self._result.authorization_code,
                    state=self._result.state,
                    iss=self._result.issuer,
                )
            if self._result.error:
                raise OAuthCallbackRejectedError(
                    "Authorization was denied or failed at the provider."
                )
            time.sleep(0.1)
        raise TimeoutError("Timeout waiting for OAuth callback")

    def get_redirect_uri(self) -> str:
        """Return the actual redirect URI based on bound port."""
        if self._actual_port is None:
            raise RuntimeError("Server not started; cannot determine redirect URI")
        return f"http://127.0.0.1:{self._actual_port}{self._path}"


def _select_preferred_redirect_port(preferred_port: int) -> int:
    """Pick a redirect port likely to be bindable for this OAuth attempt.

    The MCP OAuth client currently uses the first redirect URI in metadata for the
    authorization and token exchange. We therefore probe ports ahead of time and
    choose a concrete primary port to keep redirect URI and callback listener aligned.
    """

    ports_to_try = [preferred_port]
    for port in _CallbackServer.FALLBACK_PORTS:
        if port not in ports_to_try:
            ports_to_try.append(port)

    for port in ports_to_try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
            return int(sock.getsockname()[1])
        except OSError:
            continue
        finally:
            with suppress(OSError):
                sock.close()

    raise OSError(
        f"Could not reserve any redirect port. Tried: {ports_to_try}. All ports may be in use."
    )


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


def _derive_legacy_base_server_url(url: str | None) -> str | None:
    normalized_url = _legacy_normalize_oauth_server_url(url)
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


def _derive_base_server_url(url: str | None) -> str | None:
    """Derive the token-storage identity URL from an MCP endpoint URL.

    - Strips a trailing "/mcp" or "/sse" path segment
    - Ignores query and fragment parts entirely
    """
    normalized_url = _normalize_oauth_server_url(url)
    if not normalized_url:
        return None
    try:
        parsed = urlparse(normalized_url)
        path = parsed.path or ""
        for suffix in ("/mcp", "/sse"):
            if path.endswith(suffix):
                path = path[: -len(suffix)]
                break
        if not path:
            path = "/"
        clean = parsed._replace(path=path, params="", query="", fragment="")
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
    legacy = _derive_legacy_base_server_url(server_config.url)
    return (canonical, legacy) if legacy and legacy != canonical else (canonical,)


def oauth_resource_key_candidates(resource: str) -> tuple[str, ...]:
    """Return canonical and legacy-compatible keys for an explicit OAuth resource."""
    canonical = _normalize_oauth_server_url(resource)
    legacy = _legacy_normalize_oauth_server_url(resource)
    if canonical is None:
        return ()
    return (canonical, legacy) if legacy and legacy != canonical else (canonical,)


def _build_prm_discovery_urls(
    *,
    www_auth_resource_metadata_url: str | None,
    server_url: str,
    discovery_server_url: str,
) -> list[str]:
    """Build PRM discovery URLs without dropping endpoint-scoped lookups.

    Order matters here:
    1. Explicit ``resource_metadata`` from ``WWW-Authenticate``
    2. Endpoint-path well-known URL for the concrete MCP resource
    3. Parent-path well-known URL for deployments that publish at the base resource
    4. Root well-known URL
    """

    ordered_urls: list[str] = []
    seen: set[str] = set()
    root_urls: list[str] = []

    def _record(url: str) -> None:
        if url not in seen:
            ordered_urls.append(url)
            seen.add(url)

    if www_auth_resource_metadata_url:
        _record(www_auth_resource_metadata_url)

    for candidate_server_url in (server_url, discovery_server_url):
        for url in build_protected_resource_metadata_discovery_urls(
            None,
            candidate_server_url,
        ):
            if url.endswith("/.well-known/oauth-protected-resource"):
                if url not in seen and url not in root_urls:
                    root_urls.append(url)
                continue
            _record(url)

    for url in root_urls:
        _record(url)

    return ordered_urls


class _ProtectedResourceDiscoveryOAuthClientProvider(_BaseOAuthClientProvider):
    """Preserve endpoint validation while probing both endpoint and parent PRM URLs."""

    def __init__(self, *args: Any, discovery_server_url: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._discovery_server_url = discovery_server_url

    def _prm_discovery_urls_from_response(self, response: httpx.Response) -> list[str]:
        return _build_prm_discovery_urls(
            www_auth_resource_metadata_url=extract_resource_metadata_from_www_auth(response),
            server_url=self.context.server_url,
            discovery_server_url=self._discovery_server_url,
        )

    async def _store_client_info(self, client_information: OAuthClientInformationFull) -> None:
        self.context.client_info = client_information
        await self.context.storage.set_client_info(client_information)

    async def _handle_prm_discovery_response(
        self,
        discovery_response: httpx.Response,
        *,
        url: str,
    ) -> bool:
        prm = await handle_protected_resource_response(discovery_response)
        if not prm:
            logger.debug(f"Protected resource metadata discovery failed: {_trace_url(url)}")
            return False

        await self._validate_resource_match(prm)
        self.context.protected_resource_metadata = prm
        self.context.auth_server_url = str(prm.authorization_servers[0])
        return True

    def _update_client_metadata_scope(self, response: httpx.Response) -> None:
        self.context.client_metadata.scope = get_client_metadata_scopes(
            extract_scope_from_www_auth(response),
            self.context.protected_resource_metadata,
            self.context.oauth_metadata,
            self.context.client_metadata.grant_types,
        )

    async def _client_registration_request_if_needed(
        self,
        discovered_issuer: str | None,
    ) -> httpx.Request | None:
        if self.context.client_info:
            return None

        client_metadata_url = self.context.client_metadata_url
        if (
            should_use_client_metadata_url(
                self.context.oauth_metadata,
                client_metadata_url,
            )
            and client_metadata_url is not None
        ):
            logger.debug(f"Using URL-based client ID (CIMD): {_trace_url(client_metadata_url)}")
            client_information = create_client_info_from_metadata_url(
                client_metadata_url,
                redirect_uris=self.context.client_metadata.redirect_uris,
            )
            client_information.issuer = discovered_issuer
            await self._store_client_info(client_information)
            return None

        return create_client_registration_request(
            self.context.oauth_metadata,
            self.context.client_metadata,
            self.context.get_authorization_base_url(self.context.server_url),
        )

    async def _refresh_request_if_needed(self) -> httpx.Request | None:
        if self.context.is_token_valid() or not self._may_refresh():
            return None
        return await self._refresh_token()  # pragma: no cover

    async def _handle_refresh_attempt(self, refresh_response: httpx.Response) -> None:
        if not await self._handle_refresh_response(refresh_response):  # pragma: no cover
            self._initialized = False

    @staticmethod
    def _requires_scope_step_up(response: httpx.Response) -> bool:
        return (
            response.status_code == 403
            and extract_field_from_www_auth(response, "error") == "insufficient_scope"
        )

    async def _unauthorized_auth_flow(
        self,
        request: httpx.Request,
        response: httpx.Response,
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        try:
            for url in self._prm_discovery_urls_from_response(response):
                discovery_request = create_oauth_metadata_request(url)
                _trace_oauth_http("protected-resource request", discovery_request)
                discovery_response = yield discovery_request
                _trace_oauth_http(
                    "protected-resource response",
                    discovery_request,
                    discovery_response,
                )

                if await self._handle_prm_discovery_response(
                    discovery_response,
                    url=url,
                ):
                    break

            expected_issuer = self._expected_issuer()
            self._discard_credentials_not_for(expected_issuer)

            asm_discovery_urls = build_oauth_authorization_server_metadata_discovery_urls(
                self.context.auth_server_url,
                self._discovery_server_url,
            )

            for url in asm_discovery_urls:  # pragma: no cover
                oauth_metadata_request = create_oauth_metadata_request(url)
                _trace_oauth_http("authorization-server request", oauth_metadata_request)
                oauth_metadata_response = yield oauth_metadata_request
                _trace_oauth_http(
                    "authorization-server response",
                    oauth_metadata_request,
                    oauth_metadata_response,
                )

                if await self._read_oauth_metadata(oauth_metadata_response, expected_issuer):
                    break

            # A stored token may outlive the discovered metadata. On a 401,
            # refresh only after confirming its issuer and client, before login.
            if "refresh_token" in self.context.client_metadata.grant_types and self._may_refresh():
                refresh_request = await self._refresh_token()
                _trace_oauth_http("refresh request", refresh_request)
                refresh_response = yield refresh_request
                _trace_oauth_http("refresh response", refresh_request, refresh_response)
                if await self._handle_refresh_response(refresh_response):
                    self._add_auth_header(request)
                    response = yield request
                    if response.status_code != 401 and not self._requires_scope_step_up(response):
                        return
                else:
                    self._initialized = False

            discovered_issuer = self.context.auth_server_url or (
                str(self.context.oauth_metadata.issuer)
                if self.context.oauth_metadata is not None
                else None
            )
            self._update_client_metadata_scope(response)
            registration_request = await self._client_registration_request_if_needed(
                discovered_issuer
            )
            if registration_request is not None:
                _trace_oauth_http("client-registration request", registration_request)
                registration_response = yield registration_request
                _trace_oauth_http(
                    "client-registration response",
                    registration_request,
                    registration_response,
                )
                client_information = await handle_registration_response(registration_response)
                check_registration_usable(client_information)
                if (
                    self.context.oauth_metadata is not None
                    and discovered_issuer is not None
                    and (
                        self.context.oauth_metadata.registration_endpoint is not None
                        or self.context.get_authorization_base_url(discovered_issuer)
                        == self.context.get_authorization_base_url(self.context.server_url)
                    )
                ):
                    client_information.issuer = discovered_issuer
                await self._store_client_info(client_information)

            token_request = await self._perform_authorization()
            _trace_oauth_http("token request", token_request)
            token_response = yield token_request
            _trace_oauth_http("token response", token_request, token_response)
            await self._handle_token_response(token_response)
            # A failed refresh requested a reload, but login just replaced the tokens.
            self._initialized = True
        except Exception as exc:
            # SDK exceptions can include authorization URLs or response contents.
            logger.error("OAuth flow error", error_type=type(exc).__name__)
            raise

        self._add_auth_header(request)
        yield request

    async def _scope_step_up_auth_flow(
        self,
        request: httpx.Request,
        response: httpx.Response,
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        try:
            self._update_client_metadata_scope(response)

            token_request = await self._perform_authorization()
            _trace_oauth_http("step-up token request", token_request)
            token_response = yield token_request
            _trace_oauth_http("step-up token response", token_request, token_response)
            await self._handle_token_response(token_response)
            self._initialized = True

            self._add_auth_header(request)
            yield request
        except Exception as exc:
            logger.error("OAuth step-up error", error_type=type(exc).__name__)
            raise

    async def async_auth_flow(
        self,
        request: httpx.Request,
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        """Mirror SDK auth flow but scope PRM discovery to the base protected resource."""
        async with self.context.lock:
            if not self._initialized:
                await self._initialize()  # pragma: no cover

            self.context.protocol_version = request.headers.get(MCP_PROTOCOL_VERSION_HEADER)

            refresh_request = await self._refresh_request_if_needed()
            if refresh_request is not None:
                refresh_response = yield refresh_request  # pragma: no cover
                await self._handle_refresh_attempt(refresh_response)

            if self.context.is_token_valid():
                self._add_auth_header(request)

            _trace_oauth_http("protected MCP request", request)
            response = yield request
            _trace_oauth_http("protected MCP response", request, response)

            if not _interactive_oauth_allowed.get():
                followup_flow = None
            elif response.status_code == 401:
                followup_flow = self._unauthorized_auth_flow(request, response)
            elif self._requires_scope_step_up(response):
                followup_flow = self._scope_step_up_auth_flow(request, response)
            else:
                followup_flow = None

            if followup_flow is not None:
                try:
                    next_request = await anext(followup_flow)
                except StopAsyncIteration:
                    return

                while True:
                    followup_response = yield next_request
                    try:
                        next_request = await followup_flow.asend(followup_response)
                    except StopAsyncIteration:
                        break


OAuthClientProvider = _ProtectedResourceDiscoveryOAuthClientProvider


def keyring_token_present(identity: str, service: str = "fast-agent-mcp") -> bool:
    """Return True when a stored OAuth token exists for the given identity."""
    try:
        maybe_print_keyring_access_notice(purpose="checking MCP OAuth tokens")
        import keyring

        token_key = f"oauth:tokens:{identity}"
        return keyring.get_password(service, token_key) is not None
    except Exception:
        return False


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


def _callback_server_uri(server: _CallbackServer, context: _OAuthCallbackContext) -> str:
    try:
        return server.get_redirect_uri()
    except Exception:
        return f"http://127.0.0.1:{context.selected_redirect_port}{context.redirect_path}"


async def _wait_for_callback_or_paste(
    server: _CallbackServer,
    context: _OAuthCallbackContext,
    live_prompt: LiveOAuthCallbackPromptFn,
) -> AuthorizationCodeResult:
    """Offer the link and a paste field in the live UI while the listener waits.

    Whichever delivers the callback first wins; dismissing the prompt cancels.
    """
    from fast_agent.integrations.herdr_lifecycle import herdr_blocked

    stop = threading.Event()
    shown = asyncio.Event()
    request = OAuthCallbackPromptRequest(
        server_name=context.server_name,
        authorization_url=context.authorization_url,
        redirect_uri=f"http://localhost:{context.selected_redirect_port}{context.redirect_path}",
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
        with herdr_blocked(kind="auth"):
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
                    return _extract_oauth_callback_params(pasted.strip())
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
) -> AuthorizationCodeResult:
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
) -> AuthorizationCodeResult:
    # MCP python-sdk currently uses the first redirect URI from client metadata
    # for both authorization and token exchange. Bind only the selected primary
    # redirect port so the callback listener matches that fixed redirect URI.
    server = _CallbackServer(
        port=context.selected_redirect_port,
        path=context.redirect_path,
        fallback_ports=[],
    )
    server.start()

    try:
        callback_uri = _trace_url(_callback_server_uri(server, context))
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
) -> AuthorizationCodeResult:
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
                redirect_uri=f"http://localhost:{context.selected_redirect_port}{context.redirect_path}",
                abort_event=context.abort_event,
                reason=reason or "Local callback server unavailable",
            )
            with herdr_blocked(kind="auth"):
                pasted = await _await_with_abort(live_prompt(req), context.abort_event)
            if pasted is None:
                raise OAuthFlowCancelledError("OAuth authorization cancelled")
            callback_url = pasted.strip()
        else:
            if context.emit_console_output:
                _safe_stderr_write("Paste the full callback URL after authorization:")
            from fast_agent.ui.prompt.turn_input import suspend_turn_input

            with herdr_blocked(kind="auth"), suspend_turn_input():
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
        raise RuntimeError(read_error)

    try:
        result = _extract_oauth_callback_params(callback_url)
    except RuntimeError:
        pass
    else:
        await _emit_oauth_callback_received(context)
        return result

    # Parser diagnostics may contain decoded, provider-controlled query values.
    message = "Invalid OAuth callback URL or authorization was denied."
    await _emit_oauth_error(context, message)
    raise RuntimeError(message)


async def _handle_oauth_callback(
    context: _OAuthCallbackContext,
) -> AuthorizationCodeResult:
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
        raise OAuthFlowError(message)

    message = f"{reason}; using paste URL fallback."
    logger.info(message)
    await _emit_oauth_error(context, message)
    return await _capture_pasted_oauth_callback(context, reason=reason)


class KeyringTokenStorage(TokenStorage):
    """Token storage backed by the OS keychain using 'keyring'."""

    def __init__(
        self,
        service_name: str,
        server_identity: str,
        legacy_identity: str | None = None,
    ) -> None:
        self._service = service_name
        self._identity = server_identity
        self._legacy_identity = (
            legacy_identity if legacy_identity and legacy_identity != server_identity else None
        )

    @property
    def _token_key(self) -> str:
        return f"oauth:tokens:{self._identity}"

    @property
    def _client_key(self) -> str:
        return f"oauth:client_info:{self._identity}"

    async def get_tokens(self) -> OAuthToken | None:
        try:
            maybe_print_keyring_access_notice(purpose="loading MCP OAuth tokens")
            import keyring

            identities = (self._identity, self._legacy_identity)
            for identity in identities:
                if identity is None:
                    continue
                payload = keyring.get_password(self._service, f"oauth:tokens:{identity}")
                if payload:
                    return OAuthToken.model_validate_json(payload)
            return None
        except Exception:
            return None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        try:
            maybe_print_keyring_access_notice(purpose="saving MCP OAuth tokens")
            import keyring

            keyring.set_password(self._service, self._token_key, tokens.model_dump_json())
            # Update index
            add_identity_to_index(self._service, self._identity)
        except Exception:
            pass

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        try:
            maybe_print_keyring_access_notice(purpose="loading MCP OAuth client info")
            import keyring

            identities = (self._identity, self._legacy_identity)
            for identity in identities:
                if identity is None:
                    continue
                payload = keyring.get_password(self._service, f"oauth:client_info:{identity}")
                if payload:
                    return OAuthClientInformationFull.model_validate_json(payload)
            return None
        except Exception:
            return None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        try:
            maybe_print_keyring_access_notice(purpose="saving MCP OAuth client info")
            import keyring

            keyring.set_password(self._service, self._client_key, client_info.model_dump_json())
            add_identity_to_index(self._service, self._identity)
        except Exception:
            pass


# --- Keyring index helpers (to enable cross-platform token enumeration) ---


def _index_username() -> str:
    return "oauth:index"


def _read_index(service: str) -> set[str]:
    try:
        import json

        maybe_print_keyring_access_notice(purpose="reading MCP OAuth token index")
        import keyring

        raw = keyring.get_password(service, _index_username())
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
        import json

        maybe_print_keyring_access_notice(purpose="updating MCP OAuth token index")
        import keyring

        payload = json.dumps(sorted(identities))
        keyring.set_password(service, _index_username(), payload)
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


def list_keyring_tokens(service: str = "fast-agent-mcp") -> list[str]:
    """List identities with stored tokens in keyring (using our index).

    Returns only identities that currently have a corresponding token entry.
    """
    try:
        maybe_print_keyring_access_notice(purpose="listing MCP OAuth tokens")
        import keyring

        identities = _read_index(service)
        present: list[str] = []
        for ident in sorted(identities):
            tok_key = f"oauth:tokens:{ident}"
            if keyring.get_password(service, tok_key):
                present.append(ident)
        return present
    except Exception:
        return []


def list_keyring_credentials(service: str = "fast-agent-mcp") -> list[str]:
    """List indexed resources containing tokens or OAuth client registration."""
    try:
        maybe_print_keyring_access_notice(purpose="listing MCP OAuth credentials")
        import keyring

        present: list[str] = []
        for resource in sorted(_read_index(service)):
            token = keyring.get_password(service, f"oauth:tokens:{resource}")
            client_info = keyring.get_password(service, f"oauth:client_info:{resource}")
            if token or client_info:
                present.append(resource)
        return present
    except Exception:
        return []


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

        tok_key = f"oauth:tokens:{identity}"
        cli_key = f"oauth:client_info:{identity}"
        try:
            keyring.delete_password(service, tok_key)
            removed = True
        except Exception:
            pass
        try:
            keyring.delete_password(service, cli_key)
            removed = True
        except Exception:
            pass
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


def _configured_oauth_scope(scope: str | list[str] | None) -> str | None:
    if isinstance(scope, list):
        return " ".join(scope)
    return scope


def _oauth_provider_settings(server_config: MCPServerSettings) -> _OAuthProviderSettings:
    auth_config = server_config.auth
    client_metadata_url = _default_client_metadata_url()
    if auth_config is None:
        return _OAuthProviderSettings(
            enabled=True,
            redirect_port=3030,
            redirect_path="/callback",
            scope=None,
            persist_mode="keyring",
            client_metadata_url=client_metadata_url,
        )

    if auth_config.client_metadata_url is not None:
        client_metadata_url = auth_config.client_metadata_url

    return _OAuthProviderSettings(
        enabled=auth_config.oauth,
        redirect_port=auth_config.redirect_port,
        redirect_path=auth_config.redirect_path,
        scope=_configured_oauth_scope(auth_config.scope),
        persist_mode=auth_config.persist,
        client_metadata_url=client_metadata_url,
    )


def _select_oauth_redirect_port(redirect_port: int) -> int:
    try:
        return _select_preferred_redirect_port(redirect_port)
    except OSError:
        # Defer bind failures to callback handling where we can provide richer
        # OAuth diagnostics for the active connection mode.
        return redirect_port


def _oauth_redirect_uris(
    *,
    selected_redirect_port: int,
    configured_redirect_port: int,
    redirect_path: str,
) -> list[AnyUrl]:
    # Use 127.0.0.1 (loopback IP) for RFC 8252 compliance. Per RFC 8252
    # Section 7.3, authorization servers MUST allow any port for loopback IP
    # redirect URIs. Register fallback ports for servers that do not fully
    # implement RFC 8252 dynamic port matching.
    ports_for_registration = [selected_redirect_port]
    if configured_redirect_port not in ports_for_registration:
        ports_for_registration.append(configured_redirect_port)
    for port in _CallbackServer.FALLBACK_PORTS:
        if port != 0 and port not in ports_for_registration:
            ports_for_registration.append(port)
    return [AnyUrl(f"http://127.0.0.1:{port}{redirect_path}") for port in ports_for_registration]


def _oauth_client_metadata(
    settings: _OAuthProviderSettings,
    *,
    selected_redirect_port: int,
) -> OAuthClientMetadata:
    metadata_kwargs: dict[str, Any] = {
        "client_name": "fast-agent",
        "redirect_uris": _oauth_redirect_uris(
            selected_redirect_port=selected_redirect_port,
            configured_redirect_port=settings.redirect_port,
            redirect_path=settings.redirect_path,
        ),
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
    }
    if settings.scope:
        metadata_kwargs["scope"] = settings.scope
    return OAuthClientMetadata.model_validate(metadata_kwargs)


def _oauth_token_storage(
    server_config: MCPServerSettings,
    settings: _OAuthProviderSettings,
) -> TokenStorage:
    if settings.persist_mode == "keyring":
        identities = compute_server_identity_candidates(server_config)
        # Update index on write via storage methods; creation here doesn't modify index yet.
        return KeyringTokenStorage(
            service_name="fast-agent-mcp",
            server_identity=identities[0],
            legacy_identity=identities[1] if len(identities) > 1 else None,
        )
    return InMemoryTokenStorage()


def build_oauth_provider(
    server_config: MCPServerSettings,
    *,
    event_handler: OAuthEventHandler | None = None,
    emit_console_output: bool = True,
    abort_event: threading.Event | None = None,
    allow_paste_fallback: bool = True,
) -> OAuthClientProvider | None:
    """
    Build an OAuthClientProvider for the given server config if applicable.

    Returns None for unsupported transports, or when disabled via config.
    """
    if not uses_mcp_remote_transport(server_config.transport):
        return None

    settings = _oauth_provider_settings(server_config)
    if not settings.enabled:
        return None

    oauth_server_url = _normalize_oauth_server_url(server_config.url)
    if not oauth_server_url:
        # No usable URL -> cannot build provider
        return None

    server_name = server_config.name or "default"
    selected_redirect_port = _select_oauth_redirect_port(settings.redirect_port)
    client_metadata = _oauth_client_metadata(
        settings,
        selected_redirect_port=selected_redirect_port,
    )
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

    # Local callback server handler
    last_authorization_url: list[str | None] = [None]

    async def _redirect_handler(authorization_url: str) -> None:
        last_authorization_url[0] = authorization_url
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

    async def _callback_handler() -> AuthorizationCodeResult:
        return await _handle_oauth_callback(
            _OAuthCallbackContext(
                event_handler=event_handler,
                server_name=server_name,
                emit_console_output=emit_console_output,
                abort_event=abort_event,
                selected_redirect_port=selected_redirect_port,
                redirect_path=settings.redirect_path,
                allow_paste_fallback=allow_paste_fallback,
                authorization_url=last_authorization_url[0],
            )
        )

    discovery_server_url = _derive_base_server_url(server_config.url) or oauth_server_url

    return OAuthClientProvider(
        # Keep the concrete MCP endpoint URL for validation and OAuth resource
        # selection, but scope path-based PRM discovery to the parent protected
        # resource URL so `/api/mcp` can still discover metadata published at `/api`.
        # Token storage identity is normalized separately via
        # compute_server_identity().
        server_url=oauth_server_url,
        discovery_server_url=discovery_server_url,
        client_metadata=client_metadata,
        storage=_oauth_token_storage(server_config, settings),
        redirect_handler=_redirect_handler,
        callback_handler=_callback_handler,
        client_metadata_url=settings.client_metadata_url,
    )
