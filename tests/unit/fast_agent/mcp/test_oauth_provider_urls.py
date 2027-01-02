"""Behavior of fast-agent's OAuth client against a simulated MCP and authorization server."""

from __future__ import annotations

import asyncio
import gzip
import json
import socket
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlencode, urlsplit

import httpx2 as httpx
import keyring
import pytest
from keyring.backend import KeyringBackend
from keyring.errors import PasswordDeleteError
from mcp.client.oauth import (
    AuthorizationFailedError,
    AuthorizationRequiredError,
    OAuthError,
    PreRegistrationRequiredError,
)
from mcp_types import LATEST_PROTOCOL_VERSION

from fast_agent.config import MCPServerAuthSettings, MCPServerSettings
from fast_agent.core.exceptions import walk_exception_chain
from fast_agent.mcp import oauth_client
from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
from fast_agent.mcp.mcp_connection_manager import MCPConnectionManager
from fast_agent.mcp.oauth_client import (
    OAuthCallbackRejectedError,
    OAuthEvent,
    OAuthFlowCancelledError,
    build_oauth_provider,
    compute_server_identity,
    suppress_interactive_oauth,
)
from fast_agent.mcp.oauth_prompt import OAuthCallbackPromptRequest, use_live_oauth_callback_prompt
from fast_agent.mcp_server_registry import ServerRegistry

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator

    from fast_agent.core.logging.events import Event

SERVER = "https://resource.example/api/mcp"
ISSUER = "https://auth.example"
SERVICE = "fast-agent-mcp"
IDENTITY = "https://resource.example/api"


class MemoryKeyring(KeyringBackend):
    priority = 1

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.reads = 0
        self.writable = True

    def get_password(self, service: str, username: str) -> str | None:
        self.reads += 1
        return self.values.get(username)

    def set_password(self, service: str, username: str, password: str) -> None:
        if not self.writable:
            raise RuntimeError("keyring is locked")
        self.values[username] = password

    def delete_password(self, service: str, username: str) -> None:
        if self.values.pop(username, None) is None:
            raise PasswordDeleteError


@pytest.fixture
def memory_keyring() -> Iterator[MemoryKeyring]:
    original = keyring.get_keyring()
    backend = MemoryKeyring()
    keyring.set_keyring(backend)
    yield backend
    keyring.set_keyring(original)


@dataclass
class OAuthWorld:
    """An MCP server, its authorization server, and the user's browser."""

    resources: dict[str, dict[str, Any]] = field(default_factory=dict)
    servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    challenge: str = "Bearer"
    registration: dict[str, Any] = field(default_factory=lambda: {"client_id": "dynamic"})
    registration_status: int = 201
    required_scope: str | None = None
    valid_tokens: set[str] = field(default_factory=set)
    valid_refresh_tokens: set[str] = field(default_factory=set)
    callback: Callable[[dict[str, str]], dict[str, str]] = lambda params: params
    requests: list[httpx.Request] = field(default_factory=list)
    authorizations: list[dict[str, str]] = field(default_factory=list)
    issued: int = 0

    def publish(
        self, *, resource: str = SERVER, at: str = "/api/mcp", issuer: str = ISSUER, **extra: Any
    ) -> None:
        self.resources[f"https://resource.example/.well-known/oauth-protected-resource{at}"] = {
            "resource": resource,
            "authorization_servers": [issuer],
            **extra,
        }

    def add_server(self, issuer: str = ISSUER, **extra: Any) -> None:
        self.servers[f"{issuer}/.well-known/oauth-authorization-server"] = {
            "issuer": issuer,
            "authorization_endpoint": f"{issuer}/authorize",
            "token_endpoint": f"{issuer}/token",
            "registration_endpoint": f"{issuer}/register",
            "code_challenge_methods_supported": ["S256"],
            **extra,
        }

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if document := self.resources.get(url) or self.servers.get(url):
            return httpx.Response(200, json=document)
        if request.url.path == "/register":
            return httpx.Response(self.registration_status, json=self.registration)
        if request.url.path == "/token":
            return self._token(dict(parse_qsl(request.content.decode())))
        if url.split("?")[0] == SERVER:
            return self._mcp(request)
        return httpx.Response(404)

    def _token(self, form: dict[str, str]) -> httpx.Response:
        if form["grant_type"] == "refresh_token":
            if form["refresh_token"] not in self.valid_refresh_tokens:
                return httpx.Response(400, json={"error": "invalid_grant"})
            self.valid_refresh_tokens.discard(form["refresh_token"])
        self.issued += 1
        token = {
            "access_token": f"access-{self.issued}",
            "refresh_token": f"refresh-{self.issued}",
            "expires_in": 3600,
        }
        self.valid_tokens.add(token["access_token"])
        self.valid_refresh_tokens.add(token["refresh_token"])
        return httpx.Response(200, json=token)

    def _mcp(self, request: httpx.Request) -> httpx.Response:
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if token not in self.valid_tokens:
            return httpx.Response(401, headers={"WWW-Authenticate": self.challenge})
        if self.required_scope and self.required_scope not in self.scopes_of_latest_login:
            challenge = f'Bearer error="insufficient_scope", scope="{self.required_scope}"'
            return httpx.Response(403, headers={"WWW-Authenticate": challenge})
        return httpx.Response(200, json={"token": token})

    @property
    def scopes_of_latest_login(self) -> list[str]:
        return self.authorizations[-1].get("scope", "").split() if self.authorizations else []

    async def on_event(self, event: OAuthEvent) -> None:
        """Approve in the browser once the callback listener is waiting."""
        if event.event_type == "authorization_url":
            assert event.url is not None
            self.authorizations.append(dict(parse_qsl(urlsplit(event.url).query)))
        elif event.event_type == "wait_start":
            request = self.authorizations[-1]
            params = self.callback({"code": "code", "state": request["state"]})
            async with httpx.AsyncClient(trust_env=False) as browser:
                await browser.get(f"{request['redirect_uri']}?{urlencode(params)}")

    def requested(self, path: str) -> list[dict[str, str]]:
        """Return the form or JSON body of each request to `path`."""
        found = [request for request in self.requests if request.url.path == path]
        return [
            json.loads(request.content)
            if request.headers.get("content-type") == "application/json"
            else dict(parse_qsl(request.content.decode()))
            for request in found
        ]

    def metadata_paths(self) -> list[str]:
        paths = [request.url.path for request in self.requests if request.method == "GET"]
        return [path for path in paths if "oauth-protected-resource" in path]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> OAuthWorld:
    """Replace the network that OAuth requests use, but not the client that sends them."""
    world = OAuthWorld()
    monkeypatch.setattr(
        oauth_client,
        "SafeAsyncHTTPTransport",
        lambda **_kwargs: httpx.MockTransport(world.handle),
    )
    return world


def _provider(
    world: OAuthWorld,
    *,
    url: str = SERVER,
    persist: str = "memory",
    abort_event: threading.Event | None = None,
    event_handler: oauth_client.OAuthEventHandler | None = None,
    **auth: Any,
) -> oauth_client.FastAgentOAuth:
    provider = build_oauth_provider(
        MCPServerSettings(
            name="test",
            transport="http",
            url=url,
            auth=MCPServerAuthSettings.model_validate(
                {"persist": persist, "redirect_port": 0, **auth}
            ),
            disallow_private_networks=True,
        ),
        event_handler=event_handler or world.on_event,
        emit_console_output=False,
        abort_event=abort_event,
    )
    assert provider is not None
    return provider


async def _call(
    world: OAuthWorld, provider: oauth_client.FastAgentOAuth, url: str = SERVER
) -> httpx.Response:
    transport = httpx.MockTransport(world.handle)
    async with httpx.AsyncClient(auth=provider, transport=transport) as client:
        return await asyncio.wait_for(client.post(url, json={}), 10)


def test_server_identity_canonicalizes_host_case_and_default_ports() -> None:
    lower = MCPServerSettings(
        name="lower",
        transport="http",
        url="https://example.com/api/mcp",
    )
    upper = MCPServerSettings(
        name="upper",
        transport="http",
        url="HTTPS://EXAMPLE.COM/api/mcp",
    )
    default_port = MCPServerSettings(
        name="port",
        transport="http",
        url="https://example.com:443/api/mcp",
    )

    assert {
        compute_server_identity(lower),
        compute_server_identity(upper),
        compute_server_identity(default_port),
    } == {"https://example.com/api"}


@pytest.mark.asyncio
@pytest.mark.parametrize("url", [SERVER, f"{SERVER}?login#fragment"])
@pytest.mark.parametrize("published", [True, False])
async def test_login_requests_the_endpoint_as_resource(
    world: OAuthWorld, url: str, published: bool
) -> None:
    if published:
        world.publish()
        world.add_server()
    else:
        world.add_server("https://resource.example")

    response = await _call(world, _provider(world, url=url), url)

    assert response.status_code == 200
    assert world.authorizations[0]["resource"] == SERVER
    assert [form["resource"] for form in world.requested("/token")] == [SERVER]


@pytest.mark.asyncio
async def test_metadata_is_looked_up_at_endpoint_then_parent_then_root(world: OAuthWorld) -> None:
    world.publish(at="", issuer="https://wrong.example", resource="https://resource.example")
    world.publish(at="/api", resource=IDENTITY)
    world.add_server()

    assert (await _call(world, _provider(world))).status_code == 200

    well_known = "/.well-known/oauth-protected-resource"
    assert world.metadata_paths()[:2] == [f"{well_known}/api/mcp", f"{well_known}/api"]
    assert well_known not in world.metadata_paths()
    assert world.authorizations[0]["resource"] == IDENTITY


@pytest.mark.asyncio
@pytest.mark.parametrize("required", [False, True])
async def test_space_proxy_and_mcp_oauth_are_independent(
    monkeypatch: pytest.MonkeyPatch,
    world: OAuthWorld,
    memory_keyring: MemoryKeyring,
    required: bool,
) -> None:
    endpoint = "https://demo.hf.space/mcp"
    url = endpoint + ("?auth=required" if required else "")
    metadata = "https://demo.hf.space/custom-metadata"
    world.resources[metadata] = {"resource": endpoint, "authorization_servers": [ISSUER]}
    world.add_server()
    challenge = f'Bearer resource_metadata="{metadata}", scope="gist"'
    calls: list[tuple[str, str | None]] = []

    def mcp(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == url
        assert request.headers["X-HF-Authorization"] == "Bearer proxy"
        payload = json.loads(request.content)
        method = payload["method"]
        auth = request.headers.get("Authorization")
        name = payload.get("params", {}).get("name", method)
        calls.append((name, auth))
        if (required or name == "write") and auth != "Bearer access-1":
            return httpx.Response(401, headers={"WWW-Authenticate": challenge})
        result: dict[str, Any] = {"resultType": "complete"}
        if method == "server/discover":
            result.update(supportedVersions=[LATEST_PROTOCOL_VERSION], capabilities={"tools": {}})
        elif method == "tools/list":
            tools = [{"name": t, "inputSchema": {"type": "object"}} for t in ("read", "write")]
            result.update(tools=tools, ttlMs=60000, cacheScope="private")
        else:
            result["content"] = []
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result})

    monkeypatch.setattr(
        "fast_agent.mcp.client_gateway._SafeAsyncHTTPTransport",
        lambda **_kwargs: httpx.MockTransport(mcp),
    )
    config = MCPServerSettings(
        url=url, headers={"X-HF-Authorization": "Bearer proxy"}, disallow_private_networks=True
    )
    async with asyncio.timeout(10), MCPConnectionManager(ServerRegistry()) as manager:
        connection = await manager.get_server(
            "sample",
            server_config=config,
            callback_runtime=MCPClientCallbackRuntime(server_name="sample", server_config=config),
            oauth_event_handler=world.on_event,
        )
        assert connection.client is not None
        client = connection.client
        await client.list_tools()
        await client.call_tool("read")
        assert connection.oauth_succeeded is required
        if not required:
            assert all(auth is None for _, auth in calls)
            assert memory_keyring.reads == 0
            with suppress_interactive_oauth(), pytest.raises(AuthorizationRequiredError):
                await client.call_tool("write")
            assert not world.authorizations
            assert not connection.oauth_succeeded
        else:
            assert calls[-1] == ("read", "Bearer access-1")
        calls.clear()
        await client.call_tool("write")
        assert calls == ([("write", None)] if not required else []) + [("write", "Bearer access-1")]
        assert connection.oauth_succeeded
        await client.call_tool("write")
        assert calls[-2:] == [("write", "Bearer access-1")] * 2
        assert not manager.should_retry_server_with_oauth("sample", RuntimeError("unrelated"))
    assert [login["scope"] for login in world.authorizations] == ["gist"]
    assert all("X-HF-Authorization" not in r.headers for r in world.requests)


@pytest.mark.asyncio
async def test_metadata_url_in_the_challenge_comes_first(world: OAuthWorld) -> None:
    world.publish(at="/custom", scopes_supported=["read", "admin"])
    world.publish(issuer="https://wrong.example")
    world.add_server()
    metadata_url = next(url for url in world.resources if url.endswith("/custom"))
    world.challenge = f'Bearer resource_metadata="{metadata_url}", scope="read"'

    assert (await _call(world, _provider(world))).status_code == 200
    assert world.authorizations[0]["scope"] == "read"


@pytest.mark.asyncio
@pytest.mark.parametrize("published_at", [None, "/api/mcp", "/api", ""])
async def test_server_url_query_is_sent_only_to_the_mcp_server(
    world: OAuthWorld, memory_keyring: MemoryKeyring, published_at: str | None
) -> None:
    if published_at is None:
        world.add_server("https://resource.example")
    else:
        world.publish(at=published_at)
        world.add_server()
    _store_previous_credentials(memory_keyring)  # Importing them also runs discovery.
    url = f"{SERVER}?key=testkey"

    response = await _call(world, _provider(world, url=url, persist="keyring"), url)

    assert response.status_code == 200
    to_server, derived = [], []
    for request in world.requests:
        (to_server if request.url.path == "/api/mcp" else derived).append(request)
    assert {str(request.url) for request in to_server} == {url}
    assert "testkey" not in repr([(request.url, request.content) for request in derived])
    assert "testkey" not in repr(world.authorizations)


@pytest.mark.asyncio
async def test_metadata_url_in_the_challenge_keeps_its_own_query(world: OAuthWorld) -> None:
    world.publish(at="/custom?tenant=1")
    world.add_server()
    metadata_url = next(iter(world.resources))
    world.challenge = f'Bearer resource_metadata="{metadata_url}"'
    url = f"{SERVER}?key=testkey"

    assert (await _call(world, _provider(world, url=url), url)).status_code == 200
    assert metadata_url in [str(request.url) for request in world.requests]
    assert world.authorizations[0]["resource"] == SERVER


@pytest.mark.asyncio
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("size", [10, 5_000_000])
async def test_oversized_metadata_is_ignored(compressed: bool, size: int) -> None:
    metadata = {"authorization_servers": [ISSUER], "padding": "x" * size}
    body = json.dumps(metadata).encode()
    if compressed:
        body = gzip.compress(body)
    sent = 0

    async def stream() -> AsyncIterator[bytes]:
        nonlocal sent
        for start in range(0, len(body), 64 * 1024):
            chunk = body[start : start + 64 * 1024]
            sent += len(chunk)
            yield chunk

    def respond(_request: httpx.Request) -> httpx.Response:
        headers = {"Content-Encoding": "gzip"} if compressed else {}
        return httpx.Response(200, headers=headers, content=stream())

    steps = oauth_client._EndpointOAuthSteps(
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond))
    )
    result = await steps._fetch_resource_metadata(f"{SERVER}/metadata")

    assert result == (metadata if size == 10 else None)
    assert sent <= 320 * 1024


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource",
    [
        "https://resource.example/ap",
        "https://resource.example/other/mcp",
        "https://other.example/api/mcp",
    ],
)
async def test_metadata_for_another_resource_is_rejected(world: OAuthWorld, resource: str) -> None:
    world.publish(resource=resource)
    world.add_server()

    with pytest.raises(OAuthError, match="different resource"):
        await _call(world, _provider(world))
    assert world.authorizations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["https://10.0.0.1/prm", "http://auth.example/prm"])
async def test_unsafe_metadata_url_is_not_requested(world: OAuthWorld, url: str) -> None:
    world.challenge = f'Bearer resource_metadata="{url}"'

    with pytest.raises(OAuthError, match="Refusing"):
        await _call(world, _provider(world))
    assert all(str(request.url) != url for request in world.requests)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "registration",
    [
        {"client_id": "unusable", "token_endpoint_auth_method": "private_key_jwt"},
        {"client_id": "unusable", "token_endpoint_auth_method": "client_secret_basic"},
    ],
)
async def test_registration_the_client_cannot_use_fails_before_login(
    world: OAuthWorld, registration: dict[str, Any]
) -> None:
    world.publish()
    world.add_server()
    world.registration = registration

    with pytest.raises(OAuthError, match="The client was registered"):
        await _call(world, _provider(world, client_metadata_url=None))
    assert world.authorizations == []


@pytest.mark.asyncio
async def test_refused_registration_asks_for_pre_registration(world: OAuthWorld) -> None:
    world.publish()
    world.add_server()
    world.registration_status = 404

    with pytest.raises(PreRegistrationRequiredError):
        await _call(world, _provider(world))


@pytest.mark.asyncio
async def test_authorization_server_metadata_must_name_its_issuer(world: OAuthWorld) -> None:
    world.publish()
    world.add_server(issuer=ISSUER)
    world.servers[f"{ISSUER}/.well-known/oauth-authorization-server"]["issuer"] = (
        "https://evil.example"
    )

    with pytest.raises(OAuthError, match="different issuer"):
        await _call(world, _provider(world))
    assert world.authorizations == []


@pytest.mark.asyncio
@pytest.mark.parametrize("supports_document", [True, False])
async def test_metadata_document_is_preferred_to_registration(
    world: OAuthWorld, supports_document: bool
) -> None:
    world.publish()
    world.add_server(client_id_metadata_document_supported=supports_document)
    document = "https://client.example/client.json"

    await _call(world, _provider(world, client_metadata_url=document))

    client_id = world.authorizations[0]["client_id"]
    assert client_id == (document if supports_document else "dynamic")
    assert len(world.requested("/register")) == (0 if supports_document else 1)
    assert world.requested("/token")[0]["client_id"] == client_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("environment", "client_id"),
    [(None, "https://fast-agent.ai/oauth/client-v3.json"), ("", "dynamic"), ("   ", "dynamic")],
)
async def test_environment_can_disable_the_default_metadata_document(
    world: OAuthWorld,
    monkeypatch: pytest.MonkeyPatch,
    environment: str | None,
    client_id: str,
) -> None:
    monkeypatch.delenv("FAST_AGENT_OAUTH_CLIENT_METADATA_URL", raising=False)
    if environment is not None:
        monkeypatch.setenv("FAST_AGENT_OAUTH_CLIENT_METADATA_URL", environment)
    world.publish()
    world.add_server(client_id_metadata_document_supported=True)

    await _call(world, _provider(world))
    assert world.authorizations[0]["client_id"] == client_id


@pytest.mark.asyncio
async def test_login_uses_a_fallback_port_if_the_configured_one_is_taken(
    world: OAuthWorld,
) -> None:
    world.publish()
    world.add_server()
    with socket.socket() as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        port = blocker.getsockname()[1]
        response = await _call(world, _provider(world, redirect_port=port))

    assert response.status_code == 200
    assert urlsplit(world.authorizations[0]["redirect_uri"]).port != port


@pytest.mark.asyncio
async def test_registration_lists_fallback_redirect_ports(world: OAuthWorld) -> None:
    world.publish()
    world.add_server()

    await _call(world, _provider(world))

    redirect_uris: Any = world.requested("/register")[0]["redirect_uris"]
    assert world.authorizations[0]["redirect_uri"] == redirect_uris[0]
    assert "http://127.0.0.1:3030/callback" in redirect_uris
    assert all(uri.startswith("http://127.0.0.1:") for uri in redirect_uris)
    assert all(urlsplit(uri).port for uri in redirect_uris)


@pytest.mark.asyncio
async def test_configured_scope_overrides_the_servers(world: OAuthWorld) -> None:
    world.publish(scopes_supported=["read", "admin"])
    world.add_server()

    await _call(world, _provider(world, scope=["read", "write"]))
    assert world.authorizations[0]["scope"] == "read write"


@pytest.mark.asyncio
async def test_missing_scope_starts_a_step_up_login(world: OAuthWorld) -> None:
    world.publish(scopes_supported=["read"])
    world.add_server()
    provider = _provider(world)
    await _call(world, provider)
    world.required_scope = "write"

    assert (await _call(world, provider)).status_code == 200
    assert [set(login["scope"].split()) for login in world.authorizations] == [
        {"read"},
        {"read", "write"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tamper",
    [
        lambda params: {**params, "state": "forged"},
        lambda params: {**params, "iss": "https://evil.example"},
    ],
    ids=["state", "issuer"],
)
async def test_forged_callback_is_not_exchanged(
    world: OAuthWorld, tamper: Callable[[dict[str, str]], dict[str, str]]
) -> None:
    world.publish()
    world.add_server()
    world.callback = tamper

    with pytest.raises(AuthorizationFailedError):
        await _call(world, _provider(world))
    assert world.requested("/token") == []


@pytest.mark.asyncio
async def test_denied_login_reports_the_denial(world: OAuthWorld) -> None:
    world.publish()
    world.add_server()
    world.callback = lambda params: {"error": "access_denied", "state": params["state"]}

    with pytest.raises(OAuthCallbackRejectedError, match="denied"):
        await _call(world, _provider(world))


@pytest.mark.asyncio
async def test_aborted_login_raises_the_cancellation(world: OAuthWorld) -> None:
    world.publish()
    world.add_server()
    abort_event = threading.Event()
    events: list[str] = []

    async def abort(event: OAuthEvent) -> None:
        events.append(event.event_type)
        if event.event_type == "wait_start":
            abort_event.set()

    with pytest.raises(OAuthFlowCancelledError, match="cancelled"):
        await _call(world, _provider(world, abort_event=abort_event, event_handler=abort))
    assert events == ["authorization_url", "wait_start", "oauth_error", "wait_end"]


@pytest.mark.asyncio
async def test_suppressed_login_still_sends_and_refreshes_tokens(world: OAuthWorld) -> None:
    world.publish()
    world.add_server()
    provider = _provider(world)

    with suppress_interactive_oauth(), pytest.raises(AuthorizationRequiredError):
        await _call(world, provider)
    assert world.authorizations == []

    await _call(world, provider)
    world.valid_tokens.clear()
    with suppress_interactive_oauth():
        response = await _call(world, provider)
        assert response.json() == {"token": "access-2"}

        world.valid_tokens.clear()
        world.valid_refresh_tokens.clear()
        with pytest.raises(AuthorizationRequiredError):
            await _call(world, provider)
    assert len(world.authorizations) == 1

    # The next foreground request may ask the user again.
    assert (await _call(world, provider)).status_code == 200
    assert len(world.authorizations) == 2


@pytest.mark.asyncio
async def test_concurrent_requests_share_one_login(world: OAuthWorld) -> None:
    world.publish()
    world.add_server()
    provider = _provider(world)

    responses = await asyncio.gather(*(_call(world, provider) for _ in range(3)))
    assert [response.status_code for response in responses] == [200] * 3
    assert len(world.authorizations) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("access_token_padding", [0, 2000])
async def test_tokens_persist_in_the_keyring_and_survive_rotation(
    world: OAuthWorld, memory_keyring: MemoryKeyring, access_token_padding: int
) -> None:
    world.publish(description="x" * access_token_padding)
    world.add_server()
    world.registration = {"client_id": "dynamic", "extra": "x" * access_token_padding}
    await _call(world, _provider(world, persist="keyring"))

    assert set(memory_keyring.values) == {f"oauth:tokens:{IDENTITY}", "oauth:index"}
    assert len(memory_keyring.values[f"oauth:tokens:{IDENTITY}"]) <= 1280

    # A new process refreshes with the stored client, and stores the rotated token.
    world.valid_tokens.clear()
    world.requests.clear()
    restarted = _provider(world, persist="keyring")
    assert (await _call(world, restarted)).json() == {"token": "access-2"}
    refresh = world.requested("/token")[0]
    assert (refresh["refresh_token"], refresh["client_id"]) == ("refresh-1", "dynamic")

    # The first refresh token no longer works, so this needs the rotated one.
    world.valid_tokens.clear()
    sibling = f"{SERVER}?tenant=1"  # The same OAuth resource shares the credential.
    response = await _call(world, _provider(world, persist="keyring", url=sibling), sibling)
    assert response.json() == {"token": "access-3"}
    assert len(world.authorizations) == 1


@pytest.mark.asyncio
async def test_keyring_is_not_read_for_every_request(
    world: OAuthWorld, memory_keyring: MemoryKeyring
) -> None:
    world.publish()
    world.add_server()
    provider = _provider(world, persist="keyring")
    await _call(world, provider)
    reads = memory_keyring.reads

    await _call(world, provider)
    assert memory_keyring.reads == reads


@pytest.mark.asyncio
async def test_running_client_uses_tokens_refreshed_by_another_process(
    world: OAuthWorld, memory_keyring: MemoryKeyring
) -> None:
    world.publish()
    world.add_server()
    first, second = (_provider(world, persist="keyring") for _ in range(2))
    await _call(world, first)
    await _call(world, second)
    world.valid_tokens.clear()
    await _call(world, first)

    # `second` holds the used refresh token in memory, and must not send it.
    assert (await _call(world, second)).json() == {"token": "access-2"}
    assert len(world.authorizations) == 1


@pytest.mark.asyncio
async def test_unwritable_keyring_keeps_tokens_in_memory(
    world: OAuthWorld, memory_keyring: MemoryKeyring
) -> None:
    world.publish()
    world.add_server()
    memory_keyring.writable = False
    provider = _provider(world, persist="keyring")

    assert (await _call(world, provider)).status_code == 200
    world.valid_tokens.clear()
    assert (await _call(world, provider)).json() == {"token": "access-2"}
    assert memory_keyring.values == {}
    assert len(world.authorizations) == 1


def _store_previous_credentials(
    backend: MemoryKeyring,
    *,
    bound_issuer: str | None = ISSUER,
    bound_client_id: str | None = "client",
    client_issuer: str | None = ISSUER,
    **client: Any,
) -> None:
    token = {
        "access_token": "previous",
        "refresh_token": "previous-refresh",
        "expires_in": 3600,
        "bound_issuer": bound_issuer,
        "bound_client_id": bound_client_id,
    }
    info = {"client_id": "client", "issuer": client_issuer, **client}
    backend.values[f"oauth:tokens:{IDENTITY}"] = json.dumps(token)
    backend.values[f"oauth:client_info:{IDENTITY}"] = json.dumps(info)


@pytest.mark.asyncio
async def test_previous_credentials_are_kept_while_their_access_token_works(
    world: OAuthWorld, memory_keyring: MemoryKeyring
) -> None:
    world.publish()
    world.add_server()
    world.valid_tokens.add("previous")
    _store_previous_credentials(memory_keyring, bound_issuer=None, client_issuer=None)

    response = await _call(world, _provider(world, persist="keyring"))
    assert response.json() == {"token": "previous"}
    assert world.authorizations == []
    # The old copies are gone, including any client secret.
    assert "previous-refresh" not in repr(memory_keyring.values)
    assert f"oauth:client_info:{IDENTITY}" not in memory_keyring.values


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("credentials", "refreshes"),
    [
        ({}, True),
        ({"client_secret": "s", "token_endpoint_auth_method": "client_secret_post"}, True),
        ({"bound_issuer": "https://other.example"}, False),
        ({"client_issuer": "https://other.example"}, False),
        ({"bound_client_id": "other"}, False),
        ({"bound_issuer": None, "bound_client_id": None}, False),
    ],
)
async def test_previous_refresh_token_is_sent_only_to_its_issuer_and_client(
    world: OAuthWorld,
    memory_keyring: MemoryKeyring,
    credentials: dict[str, Any],
    refreshes: bool,
) -> None:
    world.publish()
    world.add_server()
    world.valid_refresh_tokens.add("previous-refresh")
    _store_previous_credentials(memory_keyring, **credentials)

    assert (await _call(world, _provider(world, persist="keyring"))).status_code == 200

    form = world.requested("/token")[0]
    if refreshes:
        assert (form["refresh_token"], form["client_id"]) == ("previous-refresh", "client")
        assert form.get("client_secret") == credentials.get("client_secret")
        assert world.authorizations == []
    else:
        assert form["grant_type"] == "authorization_code"
        assert form["client_id"] == "dynamic"
        assert "previous" not in repr([r.content for r in world.requests])


@pytest.mark.asyncio
@pytest.mark.parametrize("slash_on", ["bound_issuer", "client_issuer"])
@pytest.mark.parametrize(("path", "same_issuer"), [("", True), ("/org", False)])
async def test_trailing_slash_distinguishes_issuers_that_have_a_path(
    world: OAuthWorld,
    memory_keyring: MemoryKeyring,
    slash_on: str,
    path: str,
    same_issuer: bool,
) -> None:
    issuer = f"{ISSUER}{path}"
    world.publish(issuer=issuer)
    world.add_server(
        issuer, token_endpoint=f"{ISSUER}/token", registration_endpoint=f"{ISSUER}/register"
    )
    metadata = world.servers.pop(f"{issuer}/.well-known/oauth-authorization-server")
    world.servers[f"{ISSUER}/.well-known/oauth-authorization-server{path}"] = metadata
    world.valid_tokens.add("previous")
    world.valid_refresh_tokens.add("previous-refresh")
    issuers = {"bound_issuer": issuer, "client_issuer": issuer, slash_on: f"{issuer}/"}
    _store_previous_credentials(memory_keyring, **issuers)
    provider = _provider(world, persist="keyring")

    response = await _call(world, provider)
    assert response.json() == {"token": "previous" if same_issuer else "access-1"}
    world.valid_tokens.clear()
    await _call(world, provider)

    form = world.requested("/token")[0]
    assert form["grant_type"] == ("refresh_token" if same_issuer else "authorization_code")
    assert form["client_id"] == ("client" if same_issuer else "dynamic")


@pytest.mark.asyncio
async def test_refused_previous_refresh_token_starts_a_login(
    world: OAuthWorld, memory_keyring: MemoryKeyring
) -> None:
    world.publish()
    world.add_server()
    _store_previous_credentials(memory_keyring)

    assert (await _call(world, _provider(world, persist="keyring"))).status_code == 200
    grants = [form["grant_type"] for form in world.requested("/token")]
    assert grants == ["refresh_token", "authorization_code"]


@pytest.mark.asyncio
async def test_trace_and_diagnostics_exclude_credentials(
    world: OAuthWorld,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAST_AGENT_TRACE_MCP_OAUTH", "1")
    diagnostics: list[Event] = []
    monkeypatch.setattr(oauth_client.logger, "_emit_event", diagnostics.append)
    world.publish()
    world.add_server()
    url = f"{SERVER}?key=trace-query#trace-fragment"
    world.callback = lambda params: {**params, "code": "trace-code", "state": "trace-state"}

    with pytest.raises(AuthorizationFailedError):
        await _call(world, _provider(world, url=url), url)

    stderr = capsys.readouterr().err
    assert f"GET {ISSUER}/.well-known/oauth-authorization-server" in stderr
    assert f"POST {SERVER} status=401" in stderr
    assert any(item.type == "error" for item in diagnostics)
    secrets = ("trace-query", "trace-fragment", "trace-code", "trace-state")
    for secret in (*secrets, world.authorizations[0]["state"]):
        assert secret not in stderr
        assert secret not in repr(diagnostics)


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_raises", [False, True])
async def test_oauth_callback_errors_do_not_expose_sensitive_urls(
    prompt_raises: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    authorization_url = "https://auth.example/authorize?state=authorization-secret"
    callback_url = "http://127.0.0.1:3030/callback?code=callback-secret"
    diagnostics: list[Event] = []
    monkeypatch.setattr(oauth_client.logger, "_emit_event", diagnostics.append)

    async def unavailable(_context: oauth_client._OAuthCallbackContext) -> None:
        raise OSError(f"Callback listener failed for {callback_url}")

    monkeypatch.setattr(oauth_client, "_capture_local_oauth_callback", unavailable)
    errors: list[str] = []

    async def event_handler(event: oauth_client.OAuthEvent) -> None:
        if event.event_type == "oauth_error":
            assert event.message is not None
            errors.append(event.message)

    requests: list[OAuthCallbackPromptRequest] = []

    async def prompt(request: OAuthCallbackPromptRequest) -> str:
        requests.append(request)
        if prompt_raises:
            raise RuntimeError(f"Prompt failed for {authorization_url}")
        # Error descriptions are decoded query values and can contain other secrets.
        query = urlencode({"error": "access_denied", "error_description": callback_url})
        return f"http://127.0.0.1:3030/callback?{query}"

    context = oauth_client._OAuthCallbackContext(
        event_handler=event_handler,
        server_name="test",
        emit_console_output=False,
        abort_event=None,
        selected_redirect_port=3030,
        redirect_path="/callback",
        allow_paste_fallback=True,
        authorization_url=authorization_url,
    )
    expected_error = "Failed to read callback" if prompt_raises else "Invalid OAuth callback"
    with (
        use_live_oauth_callback_prompt(prompt),
        pytest.raises(OAuthCallbackRejectedError, match=expected_error) as captured,
    ):
        await oauth_client._handle_oauth_callback(context)

    assert len(requests) == 1
    assert requests[0].authorization_url == authorization_url
    assert "callback-secret" not in requests[0].reason
    assert len(errors) == 2
    exception_text = "\n".join(str(error) for error in walk_exception_chain(captured.value))
    for secret in ("authorization-secret", "callback-secret"):
        assert secret not in exception_text
        assert secret not in repr(errors)
        assert secret not in repr(diagnostics)


@pytest.mark.asyncio
async def test_device_preference_without_an_endpoint_keeps_browser_login(
    world: OAuthWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAST_AGENT_MCP_DEVICE_CODE", "1")
    world.publish()
    world.add_server()
    assert (await _call(world, _provider(world))).is_success
    assert len(world.authorizations) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "registration"),
    [
        ("approved", "dynamic"),
        ("approved", "cimd_only"),
        ("approved", "explicit_cimd"),
        ("approved", "cimd_disabled"),
        ("access_denied", "explicit_cimd"),
        ("access_denied", "dynamic"),
        ("expired_token", "dynamic"),
        ("cancelled", "dynamic"),
    ],
)
async def test_device_login(
    world: OAuthWorld, monkeypatch: pytest.MonkeyPatch, outcome: str, registration: str
) -> None:
    from fast_agent.mcp import oauth_device

    origin = "https://resource.example"
    world.publish(issuer=origin)
    monkeypatch.delenv("FAST_AGENT_OAUTH_CLIENT_METADATA_URL", raising=False)
    document = None
    expected_id = "dynamic"
    if registration == "cimd_only":
        expected_id = "https://fast-agent.ai/oauth/client-v3.json"
    elif registration == "explicit_cimd":
        document = expected_id = "https://client.example/oauth/native.json"
    elif registration == "cimd_disabled":
        monkeypatch.setenv("FAST_AGENT_OAUTH_CLIENT_METADATA_URL", "")
    world.add_server(
        issuer=origin,
        device_authorization_endpoint=origin + "/device",
        client_id_metadata_document_supported=registration != "dynamic",
        registration_endpoint=None if registration == "cimd_only" else origin + "/register",
    )
    world.challenge = 'Bearer scope="gist"'
    monkeypatch.delenv("FAST_AGENT_MCP_DEVICE_CODE", raising=False)
    responses = iter(["authorization_pending", "slow_down", outcome])
    sleeps: list[int] = []
    real_sleep = asyncio.sleep

    async def sleep(seconds: int) -> None:
        sleeps.append(seconds)
        await real_sleep(0.01)

    monkeypatch.setattr(oauth_device, "sleep", sleep)
    handle = world.handle

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/device":
            world.requests.append(request)
            return httpx.Response(
                200,
                json={
                    "user_code": "BCDF-GHJK",
                    "device_code": "private-device-token",
                    "verification_uri": origin + "/verify",
                    "verification_uri_complete": origin + "/verify/one-time",
                    "expires_in": 300,
                    "interval": 2,
                },
            )
        if request.url.path == "/token":
            world.requests.append(request)
            error = next(responses)
            if error != "approved":
                return httpx.Response(400, json={"error": error})
            world.valid_tokens.add("approved")
            return httpx.Response(200, json={"access_token": "approved", "token_type": "Bearer"})
        return handle(request)

    monkeypatch.setattr(world, "handle", respond)
    events: list[OAuthEvent] = []
    prompts: list[OAuthCallbackPromptRequest] = []
    dismissed = asyncio.Event()

    async def on_event(event: OAuthEvent) -> None:
        events.append(event)

    async def prompt(req: OAuthCallbackPromptRequest) -> None:
        prompts.append(req)
        try:
            if outcome != "cancelled":
                await asyncio.Event().wait()
        finally:
            dismissed.set()

    provider = _provider(world, event_handler=on_event, client_metadata_url=document)
    with use_live_oauth_callback_prompt(prompt):
        if outcome == "approved":
            assert (await _call(world, provider)).is_success
            assert (await _call(world, provider)).is_success
        else:
            expected = {
                "cancelled": OAuthFlowCancelledError,
                "expired_token": oauth_client.OAuthCallbackTimeoutError,
                "access_denied": AuthorizationFailedError,
            }
            with pytest.raises(expected[outcome]):
                await _call(world, provider)
    assert dismissed.is_set()
    assert len(prompts) == 1
    assert prompts[0].device_user_code == "BCDF-GHJK"
    assert prompts[0].authorization_url == origin + "/verify/one-time"
    assert "private-device-token" not in repr((events, prompts))
    assert [e.event_type for e in events if e.event_type.startswith("wait")] == [
        "wait_start",
        "wait_end",
    ]
    assert bool(world.requested("/register")) == (expected_id == "dynamic")
    assert world.requested("/device") == [
        {"client_id": expected_id, "resource": SERVER, "scope": "gist"}
    ]
    if outcome == "cancelled":
        assert not world.requested("/token")
    else:
        assert sleeps == [2, 2, 7]
        assert all(
            form["device_code"] == "private-device-token" and form["client_id"] == expected_id
            for form in world.requested("/token")
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    [
        "cross_origin",
        "client_identity",
        "opt_out",
        "env_override",
        ("/register", 400, "invalid_client_metadata"),
        ("/register", 400, "invalid_request"),
        ("/register", 401, None),
        ("/register", 403, None),
        ("/register", 422, None),
        ("/register", 503, None),
        ("/device", 503, None),
        ("/device", None, None),
        "not_public",
        "unsupported_grant",
        "url_only",
    ],
)
async def test_device_incompatibility_keeps_the_browser_flow(
    world: OAuthWorld,
    monkeypatch: pytest.MonkeyPatch,
    reason: str | tuple[str, int | None, str | None],
) -> None:
    origin = "https://resource.example"
    world.publish(issuer=origin)
    metadata: dict[str, Any] = {"device_authorization_endpoint": origin + "/device"}
    config: dict[str, Any] = {}
    if reason == "cross_origin":
        metadata["device_authorization_endpoint"] = "https://wrong.example/device"
    if reason == "client_identity":
        config["client_metadata_url"] = "https://client.example/id.json"
    if reason == "opt_out":
        config["device_code"] = False
    if reason == "env_override":
        monkeypatch.setenv("FAST_AGENT_MCP_DEVICE_CODE", "0")
    if reason == "not_public":
        world.registration["client_secret"] = "example"
        metadata["token_endpoint_auth_methods_supported"] = ["client_secret_basic"]
    if reason == "unsupported_grant":
        metadata["grant_types_supported"] = ["authorization_code"]
    world.add_server(issuer=origin, **metadata)
    if isinstance(reason, tuple):
        endpoint, status, error = reason
        handle = world.handle

        def reject_device(request: httpx.Request) -> httpx.Response:
            if request.url.path != endpoint or (
                endpoint == "/register" and b"device_code" not in request.content
            ):
                return handle(request)
            world.requests.append(request)
            if status is None:
                raise httpx.ReadTimeout("Device endpoint timed out")
            return httpx.Response(status, json={"error": error} if error else None)

        monkeypatch.setattr(world, "handle", reject_device)

    async def on_event(event: OAuthEvent) -> None:
        if event.event_type == "authorization_url":
            world.authorizations.append({"url": event.url or ""})

    async def approve(req: OAuthCallbackPromptRequest) -> str:
        assert req.device_user_code is None
        params = dict(parse_qsl(urlsplit(req.authorization_url or "").query))
        return f"{req.redirect_uri}?code=code&state={params['state']}"

    if reason == "url_only":
        response = await _call(world, _provider(world))
    else:
        with use_live_oauth_callback_prompt(approve):
            response = await _call(world, _provider(world, event_handler=on_event, **config))
    assert response.is_success
    assert len(world.authorizations) == 1
    assert len(world.requested("/register")) == (2 if isinstance(reason, tuple) else 1)
    assert len(world.requested("/device")) == int(
        isinstance(reason, tuple) and reason[0] == "/device"
    )


@pytest.mark.asyncio
async def test_device_setup_denial_does_not_start_browser_login(
    world: OAuthWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = "https://resource.example"
    world.publish(issuer=origin)
    world.add_server(issuer=origin, device_authorization_endpoint=origin + "/device")
    handle = world.handle

    def deny(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/device":
            return httpx.Response(403, json={"error": "access_denied"})
        return handle(request)

    async def unexpected_prompt(req: OAuthCallbackPromptRequest) -> None:
        pytest.fail("A denied grant should not prompt again")

    monkeypatch.setattr(world, "handle", deny)

    async def on_event(event: OAuthEvent) -> None:
        assert event.event_type != "authorization_url"

    with use_live_oauth_callback_prompt(unexpected_prompt), pytest.raises(AuthorizationFailedError):
        await _call(world, _provider(world, event_handler=on_event))
    assert len(world.requested("/register")) == 1
    assert not world.requested("/token")


@pytest.mark.asyncio
@pytest.mark.parametrize("offers_registration", [False, True])
async def test_cimd_device_rejection_falls_back_to_pkce_with_the_same_document(
    world: OAuthWorld, monkeypatch: pytest.MonkeyPatch, offers_registration: bool
) -> None:
    origin = "https://resource.example"
    document = "https://client.example/authorization-code-only.json"
    world.publish(issuer=origin)
    world.add_server(
        issuer=origin,
        client_id_metadata_document_supported=True,
        device_authorization_endpoint=origin + "/device",
        registration_endpoint=origin + "/register" if offers_registration else None,
    )
    handle = world.handle

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/device":
            world.requests.append(request)
            return httpx.Response(400, json={"error": "unauthorized_client"})
        return handle(request)

    async def approve(req: OAuthCallbackPromptRequest) -> str:
        assert req.device_user_code is None
        params = dict(parse_qsl(urlsplit(req.authorization_url or "").query))
        assert params["client_id"] == document
        assert params["code_challenge_method"] == "S256"
        return f"{req.redirect_uri}?code=code&state={params['state']}"

    async def on_event(event: OAuthEvent) -> None:
        if event.event_type == "authorization_url":
            world.authorizations.append({"url": event.url or ""})

    monkeypatch.setattr(world, "handle", respond)
    with use_live_oauth_callback_prompt(approve):
        provider = _provider(world, client_metadata_url=document, event_handler=on_event)
        assert (await _call(world, provider)).is_success
    assert len(world.authorizations) == 1
    assert [r["client_id"] for r in world.requested("/device")] == [document]
    assert [r["client_id"] for r in world.requested("/token")] == [document]
    assert not world.requested("/register")
