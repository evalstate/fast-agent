import gzip
import json
import sys
from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path

import anyio
import httpx2
import pytest
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.shared.message import SessionMessage
from mcp_types import LATEST_PROTOCOL_VERSION, JSONRPCError, JSONRPCRequest, JSONRPCResponse

from fast_agent.config import MCPServerAuthSettings, MCPServerSettings
from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
from fast_agent.mcp.client_gateway import (
    MCPClientHooks,
    _http_diagnostic_hooks,
    _prepare_headers_and_auth,
    is_http_auth_challenge,
    open_request_scoped_client,
    resolve_oauth_mode,
)
from fast_agent.mcp.gen_client import gen_client
from fast_agent.mcp.mcp_connection_manager import MCPConnectionManager
from fast_agent.mcp.transport_tracking import TransportChannelMetrics
from fast_agent.mcp_server_registry import ServerRegistry


@pytest.mark.parametrize(
    "config",
    [
        MCPServerSettings(url="https://example.com/mcp", headers={"aUtHoRiZaTiOn": "Bearer user"}),
        MCPServerSettings(url="https://example.com/mcp", headers={"X-HF-Authorization": "custom"}),
        MCPServerSettings(url="https://demo.hf.space/mcp", auth=MCPServerAuthSettings(oauth=False)),
        MCPServerSettings(
            url="https://demo.hf.space/mcp", auth=MCPServerAuthSettings(forward="huggingface")
        ),
    ],
)
def test_auto_oauth_does_not_override_other_credentials_or_opt_out(
    config: MCPServerSettings,
) -> None:
    assert resolve_oauth_mode(config, trigger_oauth=None) == "disabled"


@pytest.mark.asyncio
async def test_auto_oauth_requires_a_bearer_challenge_at_the_configured_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://demo.hf.space/mcp"
    config = MCPServerSettings(url=url, headers={"X-HF-Authorization": "Bearer proxy"})
    assert resolve_oauth_mode(config, trigger_oauth=False) == "disabled"
    requests: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        challenge = {"WWW-Authenticate": "Bearer"}
        if request.url.host != "demo.hf.space":
            assert "X-HF-Authorization" not in request.headers
            assert "Authorization" not in request.headers
            return httpx2.Response(401, headers=challenge)
        if len(requests) == 1:
            return httpx2.Response(401, headers={"WWW-Authenticate": "Basic"})
        return httpx2.Response(403, headers=challenge)

    def unexpected_oauth(*args, **kwargs):
        pytest.fail("Unexpected OAuth login")

    monkeypatch.setattr("fast_agent.mcp.client_gateway.build_oauth_provider", unexpected_oauth)
    auth = _prepare_headers_and_auth(config, oauth_mode="auto", trigger_oauth=False)
    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(respond), auth=auth.oauth_provider, headers=auth.headers
    ) as client:
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "write"}}
        for target in (url, url, "https://other.example/mcp"):
            await client.post(target, json=body)
    assert len(requests) == 3


def test_auth_challenge_classifier_walks_exception_groups_and_causes() -> None:
    request = httpx2.Request("POST", "https://example.com/mcp")
    challenge = httpx2.HTTPStatusError(
        "opaque SDK failure",
        request=request,
        response=httpx2.Response(401, request=request),
    )
    wrapper = RuntimeError("client startup failed")
    wrapper.__cause__ = ExceptionGroup("transport cleanup", [ValueError("closed"), challenge])

    assert is_http_auth_challenge(wrapper)
    assert not is_http_auth_challenge(RuntimeError("request failed"))
    assert is_http_auth_challenge(
        RuntimeError("request failed"),
        response_challenged=True,
    )


@pytest.mark.asyncio
async def test_http_primitive_tag_survives_input_round_and_409_stops_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = "io.modelcontextprotocol/primitiveTag"
    tag = "rev:1.A_~+/=-"
    requests: list[httpx2.Request] = []

    def server(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        payload = json.loads(request.content)
        reply = {"jsonrpc": "2.0", "id": payload["id"]}
        if payload["method"] == "server/discover":
            reply["result"] = {
                "supportedVersions": [LATEST_PROTOCOL_VERSION],
                "capabilities": {"tools": {}},
                "resultType": "complete",
            }
        elif "requestState" not in payload["params"]:
            reply["result"] = {
                "resultType": "input_required",
                "requestState": "continue",
                "_meta": {"io.modelcontextprotocol/stale": True},
            }
        else:
            reply["error"] = {"code": -32030, "message": "Definition changed"}
            return httpx2.Response(409, json=reply)
        return httpx2.Response(200, json=reply)

    monkeypatch.setattr(
        "fast_agent.mcp.client_gateway.httpx2.AsyncClient",
        partial(httpx2.AsyncClient, transport=httpx2.MockTransport(server)),
    )
    config = MCPServerSettings(
        url="https://example.com/mcp",
        headers={"mcp-primitive-tag": "must-not-be-a-default"},
    )
    with anyio.fail_after(5):
        async with open_request_scoped_client(
            server_name="docs",
            config=config,
            callback_runtime=MCPClientCallbackRuntime(server_name="docs", server_config=config),
        ) as connection:
            with pytest.raises(MCPError, match="Definition changed") as exc:
                await connection.call_tool("pinned", meta={key: tag})
            assert exc.value.code == -32030
            with pytest.raises(MCPError) as exc:
                await connection.call_tool("unpinned", arguments={"_meta": {key: "not-a-pin"}})
            assert exc.value.code == -32030

    headers = [r.headers.get_list("Mcp-Primitive-Tag") for r in requests]
    assert headers == [[], [tag], [tag], [], []]
    first, resumed = [json.loads(r.content)["params"] for r in requests[1:3]]
    assert first["_meta"][key] == resumed["_meta"][key] == tag
    assert resumed["requestState"] == "continue"


@pytest.mark.asyncio
async def test_http_diagnostic_hooks_track_post_get_and_resumption() -> None:
    metrics = TransportChannelMetrics()
    hooks = _http_diagnostic_hooks(
        "docs",
        MCPClientHooks(transport_metrics=metrics),
    )
    assert hooks is not None

    async def server(request: httpx2.Request) -> httpx2.Response:
        if request.content == b"not-json":
            return httpx2.Response(400, request=request)
        if request.method == "POST":
            payload = json.loads(request.content)
            assert isinstance(payload, dict)
            content_type = (
                "text/event-stream; charset=utf-8"
                if payload["method"] in {"tools/call", "subscriptions/listen"}
                else "application/json; charset=utf-8"
            )
            return httpx2.Response(
                200,
                headers={"content-type": content_type},
                json={"jsonrpc": "2.0", "id": payload["id"], "result": {}}
                if payload["method"] == "tools/list"
                else None,
                request=request,
            )
        return httpx2.Response(
            405,
            request=request,
        )

    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(server),
        event_hooks=hooks,
    ) as client:
        await client.post(
            "https://example.com/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": {},
            },
        )
        await client.post(
            "https://example.com/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "generate_image", "arguments": {}},
            },
        )
        await client.post(
            "https://example.com/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": "listen-1",
                "method": "subscriptions/listen",
                "params": {"notifications": {"toolsListChanged": True}},
            },
        )
        await client.get(
            "https://example.com/mcp",
            headers={"Accept": "text/event-stream", "Last-Event-ID": "event-7"},
        )
        await client.post(
            "https://example.com/mcp",
            headers={"Accept": "application/json"},
            content=b"not-json",
        )

    snapshot = metrics.snapshot()
    assert snapshot.post_json is not None
    assert snapshot.post_json.request_count == 1
    assert snapshot.post_json.response_count == 1
    assert snapshot.post_json.state == "error"
    assert snapshot.post_json.last_error == "HTTP 400"
    assert snapshot.post_sse is not None
    assert snapshot.post_sse.request_count == 1
    assert snapshot.listen is not None
    assert snapshot.listen.request_count == 1
    assert snapshot.get is not None
    assert snapshot.get.last_status_code == 405
    assert snapshot.resumption is not None
    assert snapshot.resumption.request_count == 1
    assert snapshot.resumption.last_message_summary == "event-7"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "response_count"),
    [
        (200, b'{"jsonrpc":"2.0","id":1,"result":{"tools":[]}}', 1),
        (200, b'{"jsonrpc":"2.0","id":1,"error":{"code":-32601,"message":"unknown"}}', 1),
        (200, b'{"jsonrpc":"2.0","id":null,"error":{"code":-32602,"message":"invalid"}}', 1),
        (200, b'{"jsonrpc":"2.0","id":9,"error":{"code":-32602,"message":"invalid"}}', 1),
        (400, b'{"jsonrpc":"2.0","id":null,"error":{"code":-32602,"message":"invalid"}}', 1),
        (401, b'{"error":"unauthorized"}', 0),
        (502, b"", 0),
        (200, b"{", 0),
        (200, b'{"jsonrpc":"2.0","id":9,"result":{}}', 0),
        (200, b'{"jsonrpc":"2.0","method":"notifications/message"}', 0),
        (202, b'{"jsonrpc":"2.0","id":1,"result":{}}', 0),
        (204, b"", 0),
    ],
)
async def test_http_post_counts_only_real_jsonrpc_replies_after_read(
    status: int,
    body: bytes,
    response_count: int,
) -> None:
    metrics = TransportChannelMetrics()
    hooks = _http_diagnostic_hooks("docs", MCPClientHooks(transport_metrics=metrics))
    assert hooks is not None
    started = False

    class ResponseStream(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal started
            started = True
            encoded = gzip.compress(body)
            yield encoded[:7]
            yield encoded[7:]

    async def server(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status,
            headers={"content-type": "application/json; charset=utf-8", "content-encoding": "gzip"},
            stream=ResponseStream(),
        )

    async with (
        httpx2.AsyncClient(
            transport=httpx2.MockTransport(server),
            event_hooks=hooks,
        ) as client,
        client.stream(
            "POST",
            "https://example.com/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        ) as response,
    ):
        assert not started
        before = metrics.snapshot().post_json
        assert before is not None
        assert (before.request_count, before.response_count) == (1, 0)

        assert await response.aread() == body
        assert await response.aread() == body  # Re-reading the cached bytes isn't a new reply.

    snapshot = metrics.snapshot()
    assert snapshot.post_json is not None
    assert (snapshot.post_json.request_count, snapshot.post_json.response_count) == (
        1,
        response_count,
    )
    assert snapshot.post is not None
    assert snapshot.post.response_count == response_count
    assert snapshot.post_json.last_error == (f"HTTP {status}" if status >= 400 else None)


@pytest.mark.asyncio
async def test_http_diagnostics_preserves_read_errors() -> None:
    metrics = TransportChannelMetrics()
    hooks = _http_diagnostic_hooks("docs", MCPClientHooks(transport_metrics=metrics))
    assert hooks is not None

    class TruncatedStream(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'{"jsonrpc":"2.0","id":1,"result":'
            raise httpx2.ReadError("connection dropped")

    async def server(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, headers={"content-type": "application/json"}, stream=TruncatedStream()
        )

    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(server), event_hooks=hooks
    ) as client:
        with pytest.raises(httpx2.ReadError, match="connection dropped"):
            await client.post(
                "https://example.com/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )

    channel = metrics.snapshot().post_json
    assert channel is not None
    assert (channel.request_count, channel.response_count) == (1, 0)


@pytest.mark.asyncio
async def test_http_diagnostics_counts_wire_replies_not_sdk_generated_errors() -> None:
    metrics = TransportChannelMetrics()
    hooks = _http_diagnostic_hooks("docs", MCPClientHooks(transport_metrics=metrics))
    assert hooks is not None

    class WireReply(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'{"jsonrpc":"2.0","id":1,"result":{"tools":[]}}'

    async def server(request: httpx2.Request) -> httpx2.Response:
        if json.loads(request.content)["id"] == 1:
            return httpx2.Response(
                200, headers={"content-type": "application/json"}, stream=WireReply()
            )
        return httpx2.Response(202)

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(server), event_hooks=hooks) as client,
        streamable_http_client("https://example.com/mcp", http_client=client) as (
            incoming,
            outgoing,
        ),
    ):
        with anyio.fail_after(2):
            await outgoing.send(
                SessionMessage(JSONRPCRequest(jsonrpc="2.0", id=1, method="tools/list"))
            )
            reply = await incoming.receive()
            assert isinstance(reply, SessionMessage)
            assert isinstance(reply.message, JSONRPCResponse)
            assert reply.message.result == {"tools": []}
            await outgoing.send(
                SessionMessage(JSONRPCRequest(jsonrpc="2.0", id=2, method="tools/list"))
            )
            error = await incoming.receive()
            assert isinstance(error, SessionMessage)
            assert isinstance(error.message, JSONRPCError)
            assert error.message.id == 2

    channel = metrics.snapshot().post_json
    assert channel is not None
    assert (channel.request_count, channel.response_count) == (2, 1)


@pytest.mark.asyncio
async def test_http_diagnostics_does_not_drain_sse() -> None:
    metrics = TransportChannelMetrics()
    hooks = _http_diagnostic_hooks("docs", MCPClientHooks(transport_metrics=metrics))
    assert hooks is not None
    started = False

    class EventStream(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal started
            started = True
            yield b'data: {"jsonrpc":"2.0","id":1,"result":{}}\n\n'
            pytest.fail("The caller stopped after the first event")

    async def server(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, stream=EventStream()
        )

    async with (
        httpx2.AsyncClient(
            transport=httpx2.MockTransport(server),
            event_hooks=hooks,
        ) as client,
        client.stream(
            "POST",
            "https://example.com/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call"},
        ) as response,
    ):
        assert not started
        async for event in httpx2.EventSource(response):
            assert json.loads(event.data)["result"] == {}
            break
        else:
            pytest.fail("Expected an SSE event")

    channel = metrics.snapshot().post_sse
    assert channel is not None
    assert channel.request_count == 1


@pytest.mark.asyncio
async def test_http_discover_400_is_discovery_not_post_error() -> None:
    metrics = TransportChannelMetrics()
    hooks = _http_diagnostic_hooks(
        "docs",
        MCPClientHooks(transport_metrics=metrics),
    )
    assert hooks is not None

    async def server(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, request=request)

    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(server),
        event_hooks=hooks,
    ) as client:
        await client.post(
            "https://example.com/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "server/discover",
                "params": {},
            },
        )

    snapshot = metrics.snapshot()
    assert snapshot.discovery is not None
    assert snapshot.discovery.state == "failed"
    assert snapshot.discovery.status_code == 400
    assert snapshot.discovery.detail == "HTTP 400"
    assert snapshot.post_json is not None
    assert snapshot.post_json.request_count == 1
    assert snapshot.post_json.state != "error"
    assert snapshot.post_json.last_error is None


@pytest.mark.asyncio
async def test_http_diagnostic_hooks_classify_only_final_redirect_response() -> None:
    metrics = TransportChannelMetrics()
    hooks = _http_diagnostic_hooks(
        "docs",
        MCPClientHooks(transport_metrics=metrics),
    )
    assert hooks is not None

    async def server(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/mcp":
            return httpx2.Response(
                307,
                headers={"location": "/tools"},
                request=request,
            )
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            request=request,
        )

    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(server),
        event_hooks=hooks,
        follow_redirects=True,
    ) as client:
        await client.post(
            "https://example.com/mcp",
            headers={"Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "generate_image", "arguments": {}},
            },
        )

    snapshot = metrics.snapshot()
    assert snapshot.post_json is None
    assert snapshot.post_sse is not None
    assert snapshot.post_sse.request_count == 1


@pytest.mark.asyncio
async def test_request_startup_is_plain_first_and_escalates_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MCPServerSettings(
        name="demo",
        transport="http",
        url="https://example.com/mcp",
    )
    callbacks = MCPClientCallbackRuntime(server_name="demo", server_config=config)
    attempts: list[bool] = []
    oauth_failure = RuntimeError("OAuth startup failed")

    class _Connection:
        def __init__(self, oauth_active: bool, hooks: MCPClientHooks) -> None:
            self.oauth_active = oauth_active
            self.hooks = hooks

        async def __aenter__(self):
            attempts.append(self.oauth_active)
            if not self.oauth_active:
                handler = self.hooks.http_response_handler
                assert handler is not None
                await handler(
                    httpx2.Response(
                        401,
                        request=httpx2.Request("POST", config.url or ""),
                    )
                )
                raise RuntimeError("opaque SDK failure")
            raise oauth_failure

        async def __aexit__(self, exc_type, exc, traceback) -> None:
            raise AssertionError("A failed startup must not be exited twice")

    def _create_client_connection(*, oauth_active, hooks, **kwargs):
        del kwargs
        return _Connection(oauth_active, hooks)

    monkeypatch.setattr(
        "fast_agent.mcp.client_gateway.create_client_connection",
        _create_client_connection,
    )

    with pytest.raises(RuntimeError) as raised:
        async with open_request_scoped_client(
            server_name="demo",
            config=config,
            callback_runtime=callbacks,
        ):
            raise AssertionError("startup did not fail")

    assert raised.value is oauth_failure
    assert attempts == [False, True]


@pytest.mark.asyncio
async def test_request_startup_does_not_replace_explicit_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MCPServerSettings(
        name="demo",
        transport="http",
        url="https://example.com/mcp",
        headers={"Authorization": "Bearer user-token"},
    )
    callbacks = MCPClientCallbackRuntime(server_name="demo", server_config=config)
    attempts: list[bool] = []

    class _Connection:
        async def __aenter__(self):
            attempts.append(False)
            raise RuntimeError("401 Unauthorized")

        async def __aexit__(self, exc_type, exc, traceback) -> None:
            raise AssertionError("A failed startup must not be exited")

    def _create_client_connection(**kwargs):
        assert kwargs["oauth_active"] is False
        return _Connection()

    monkeypatch.setattr(
        "fast_agent.mcp.client_gateway.create_client_connection",
        _create_client_connection,
    )

    with pytest.raises(RuntimeError, match="401 Unauthorized"):
        async with open_request_scoped_client(
            server_name="demo",
            config=config,
            callback_runtime=callbacks,
        ):
            raise AssertionError("startup did not fail")

    assert attempts == [False]


@pytest.mark.asyncio
async def test_gen_client_uses_real_stdio_simulator() -> None:
    server = (
        Path(__file__).parents[3]
        / "integration"
        / "server_instructions"
        / "server_without_instructions.py"
    )
    config = MCPServerSettings(
        name="simulator",
        transport="stdio",
        command=sys.executable,
        args=[str(server)],
    )
    registry = ServerRegistry()
    registry.register_central("simulator", config)

    async with gen_client("simulator", server_registry=registry) as client:
        result = await client.list_tools()

    assert {tool.name for tool in result.tools} >= {"echo", "ping"}
    assert registry.get_server_capabilities("simulator") is not None


@pytest.mark.asyncio
async def test_gen_client_uses_attachment_local_config_without_publishing_capabilities() -> None:
    server = (
        Path(__file__).parents[3]
        / "integration"
        / "server_instructions"
        / "server_without_instructions.py"
    )
    registry = ServerRegistry()
    registry.register_central(
        "simulator",
        MCPServerSettings(
            transport="stdio",
            command="missing-registry-command",
        ),
    )
    override = MCPServerSettings(
        transport="stdio",
        command=sys.executable,
        args=[str(server)],
    )

    async with gen_client(
        "simulator",
        server_registry=registry,
        server_config=override,
        publish_capabilities=False,
    ) as client:
        result = await client.list_tools()

    assert {tool.name for tool in result.tools} >= {"echo", "ping"}
    stored = registry.get_server_config("simulator")
    assert stored is not None
    assert stored.command == "missing-registry-command"
    assert registry.get_server_capabilities("simulator") is None


@pytest.mark.asyncio
async def test_connection_manager_uses_attachment_local_config() -> None:
    server = (
        Path(__file__).parents[3]
        / "integration"
        / "server_instructions"
        / "server_without_instructions.py"
    )
    registry = ServerRegistry()
    registry.register_central(
        "simulator",
        MCPServerSettings(transport="stdio", command="missing-registry-command"),
    )
    override = MCPServerSettings(
        transport="stdio",
        command=sys.executable,
        args=[str(server)],
    )
    callbacks = MCPClientCallbackRuntime(
        server_name="simulator",
        server_config=override,
    )

    async with MCPConnectionManager(registry) as manager:
        connection = await manager.get_server(
            "simulator",
            server_config=override,
            callback_runtime=callbacks,
        )
        assert connection.client is not None
        result = await connection.client.list_tools()

    assert {tool.name for tool in result.tools} >= {"echo", "ping"}
    stored = registry.get_server_config("simulator")
    assert stored is not None
    assert stored.command == "missing-registry-command"


def test_mcp_error_message_mentioning_401_is_not_treated_as_http_auth_challenge() -> None:
    from mcp.shared.exceptions import MCPError

    from fast_agent.mcp.client_gateway import is_http_auth_challenge

    rpc_error = MCPError(
        -32603, "Upstream API returned 401 Unauthorized (WWW-Authenticate: Bearer)"
    )
    assert is_http_auth_challenge(rpc_error) is False
    assert is_http_auth_challenge(RuntimeError("HTTP error: 401 Unauthorized")) is True
