"""fast-agent logs in to a real MCP server over each HTTP transport."""

from __future__ import annotations

import asyncio
import contextlib
import socket
from typing import TYPE_CHECKING, Literal
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit

import httpx2
import pytest
import uvicorn
from mcp.client.oauth import AuthorizationFailedError, AuthorizationRequiredError
from mcp.server.mcpserver import MCPServer
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route

from fast_agent.config import MCPServerAuthSettings, MCPServerSettings
from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
from fast_agent.mcp.client_gateway import MCPClientHooks, open_request_scoped_client
from fast_agent.mcp.oauth_client import suppress_interactive_oauth

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from starlette.requests import Request
    from starlette.types import ASGIApp, Receive, Scope, Send

    from fast_agent.mcp.client_connection import MCPClientConnection
    from fast_agent.mcp.oauth_client import OAuthEvent


class _BearerGate:
    """Reject requests to the MCP endpoints without the issued token."""

    def __init__(self, app: ASGIApp, revoked: asyncio.Event) -> None:
        self.app = app
        self.revoked = revoked

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            if self.revoked.is_set() or headers.get(b"authorization") != b"Bearer issued":
                response = Response(status_code=401, headers={"WWW-Authenticate": "Bearer"})
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


@contextlib.asynccontextmanager
async def _protected_server(
    transport: Literal["http", "sse"], revoked: asyncio.Event | None = None
) -> AsyncGenerator[str]:
    listener = socket.create_server(("127.0.0.1", 0))
    origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
    path = "/mcp" if transport == "http" else "/sse"

    async def resource_metadata(_request: Request) -> Response:
        return JSONResponse({"resource": origin + path, "authorization_servers": [origin]})

    async def server_metadata(_request: Request) -> Response:
        return JSONResponse(
            {
                "issuer": origin,
                "authorization_endpoint": f"{origin}/authorize",
                "token_endpoint": f"{origin}/token",
                "registration_endpoint": f"{origin}/register",
            }
        )

    async def register(_request: Request) -> Response:
        return JSONResponse({"client_id": "dynamic"}, status_code=201)

    async def token(request: Request) -> Response:
        form = parse_qs((await request.body()).decode())
        assert form["code"] == ["code"]
        return JSONResponse({"access_token": "issued", "token_type": "Bearer"})

    server = MCPServer("protected")

    @server.tool()
    def whoami() -> str:
        return "signed in"

    mcp_app = server.streamable_http_app() if transport == "http" else server.sse_app()

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncGenerator[None]:
        async with mcp_app.router.lifespan_context(mcp_app):
            yield

    app = Starlette(
        routes=[
            Route(f"/.well-known/oauth-protected-resource{path}", resource_metadata),
            Route("/.well-known/oauth-authorization-server", server_metadata),
            Route("/register", register, methods=["POST"]),
            Route("/token", token, methods=["POST"]),
            Mount("/", _BearerGate(mcp_app, revoked or asyncio.Event())),
        ],
        lifespan=lifespan,
    )
    uvicorn_server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    task = asyncio.create_task(uvicorn_server.serve(sockets=[listener]))
    try:
        while not uvicorn_server.started:
            await asyncio.sleep(0.01)
        yield origin + path
    finally:
        uvicorn_server.should_exit = True
        uvicorn_server.force_exit = True
        await task


class _Browser:
    """Answer each authorization link through the callback listener."""

    def __init__(self, *, approve: bool = True) -> None:
        self.approve = approve
        self.logins: list[dict[str, str]] = []

    async def __call__(self, event: OAuthEvent) -> None:
        if event.event_type == "authorization_url":
            assert event.url is not None
            self.logins.append(dict(parse_qsl(urlsplit(event.url).query)))
        elif event.event_type == "wait_start":
            login = self.logins[-1]
            result = {"code": "code"} if self.approve else {"error": "access_denied"}
            query = urlencode({**result, "state": login["state"]})
            async with httpx2.AsyncClient(trust_env=False) as client:
                await client.get(f"{login['redirect_uri']}?{query}")


def _connect(
    transport: Literal["http", "sse"], url: str, browser: _Browser
) -> contextlib.AbstractAsyncContextManager[MCPClientConnection]:
    config = MCPServerSettings(
        name="protected",
        transport=transport,
        url=url,
        auth=MCPServerAuthSettings(persist="memory", redirect_port=0),
    )
    return open_request_scoped_client(
        server_name="protected",
        config=config,
        callback_runtime=MCPClientCallbackRuntime(server_name="protected", server_config=config),
        trigger_oauth=True,
        hooks=MCPClientHooks(oauth_event_handler=browser),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "sse"])
async def test_login_through_the_transport(transport: Literal["http", "sse"]) -> None:
    browser = _Browser()
    async with asyncio.timeout(20), _protected_server(transport) as url:
        async with _connect(transport, url, browser) as connection:
            assert [tool.name for tool in (await connection.list_tools()).tools] == ["whoami"]
    assert [login["resource"] for login in browser.logins] == [url]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "sse"])
async def test_denied_login_reaches_the_caller(transport: Literal["http", "sse"]) -> None:
    browser = _Browser(approve=False)
    async with asyncio.timeout(20), _protected_server(transport) as url:
        with pytest.raises(AuthorizationFailedError, match="denied"):
            async with _connect(transport, url, browser) as connection:
                await connection.list_tools()
    assert len(browser.logins) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "sse"])
async def test_background_request_on_an_open_connection_does_not_prompt(
    transport: Literal["http", "sse"],
) -> None:
    browser = _Browser()
    revoked = asyncio.Event()
    async with asyncio.timeout(20), _protected_server(transport, revoked) as url:
        async with _connect(transport, url, browser) as connection:
            await connection.list_tools()
            revoked.set()
            with suppress_interactive_oauth(), pytest.raises(AuthorizationRequiredError):
                await connection.list_tools(cache_mode="refresh")
            revoked.clear()
    assert len(browser.logins) == 1
