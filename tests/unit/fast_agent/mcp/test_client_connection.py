import json
import warnings
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal, cast

import anyio
import httpx2
import pytest
from anyio import Event, create_task_group, sleep_forever
from mcp.client import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import (
    MCPDeprecationWarning,
    MCPError,
    RequestTimeoutError,
    SessionNotFoundError,
)
from mcp.shared.inbound import validate_mcp_param_headers
from mcp.shared.message import SessionMessage
from mcp.shared.subscriptions import SUBSCRIPTION_ID_META_KEY
from mcp_types import (
    INVALID_REQUEST,
    LATEST_PROTOCOL_VERSION,
    METHOD_NOT_FOUND,
    BlobResourceContents,
    EmbeddedResource,
    EmptyResult,
    JSONRPCRequest,
    JSONRPCResponse,
    PingRequest,
    PromptReference,
    ServerCapabilities,
    TextContent,
    TextResourceContents,
)

from fast_agent.config import MCPServerSettings
from fast_agent.context import Context
from fast_agent.core.exceptions import ServerSessionTerminatedError
from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
from fast_agent.mcp.client_connection import MCPClientConnection
from fast_agent.mcp.events_extension import (
    EVENTS_EXTENSION,
    EVENTS_NOT_FOUND,
    EventOccurrence,
    EventStreamActive,
    EventStreamHeartbeat,
    EventStreamTerminated,
    ListEventsResult,
    PollEventsResult,
)
from fast_agent.mcp.mcp_aggregator import MCPAggregator
from fast_agent.mcp.skills_extension import (
    SKILLS_EXTENSION,
    GetSkillResult,
    ListSkillsResult,
    ReadResourceDirectoryResult,
)
from fast_agent.mcp.tool_result_metadata import url_elicitation_required_payload
from fast_agent.mcp.uri_security import is_file_uri


class StatefulStreamableHTTPSimulator:
    def __init__(self, *, terminal_message: str | None = None, status: int = 400) -> None:
        self.status = status
        self.terminal_message = terminal_message
        self.session_id: str | None = None

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            return httpx2.Response(405)
        if request.method == "DELETE":
            return httpx2.Response(200)

        payload = json.loads(request.content)
        assert isinstance(payload, dict)
        method = payload.get("method")
        if method == "initialize":
            self.session_id = "session-1"
            return httpx2.Response(
                200,
                headers={
                    "content-type": "application/json",
                    "mcp-session-id": self.session_id,
                },
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "serverInfo": {"name": "simulator", "version": "1"},
                    },
                },
            )
        if method == "notifications/initialized":
            return httpx2.Response(202)
        if method == "server/discover":
            return httpx2.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "supportedVersions": [LATEST_PROTOCOL_VERSION],
                        "capabilities": {},
                        "resultType": "complete",
                    },
                },
            )
        if self.terminal_message is not None:
            return httpx2.Response(
                self.status,
                headers={"content-type": "application/json"},
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "error": {
                        "code": INVALID_REQUEST,
                        "message": self.terminal_message,
                    },
                },
            )

        assert self.session_id is not None
        assert request.headers["mcp-session-id"] == self.session_id
        return httpx2.Response(404)


class LegacyOnlyStreamableHTTPSimulator(StatefulStreamableHTTPSimulator):
    def __init__(self) -> None:
        super().__init__()
        self.methods: list[str] = []

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            payload = json.loads(request.content)
            assert isinstance(payload, dict)
            method = payload.get("method")
            if isinstance(method, str):
                self.methods.append(method)
            if method == "server/discover":
                return httpx2.Response(
                    200,
                    headers={"content-type": "application/json"},
                    json={
                        "jsonrpc": "2.0",
                        "id": payload["id"],
                        "error": {
                            "code": METHOD_NOT_FOUND,
                            "message": "Method not found",
                        },
                    },
                )
        return await super().__call__(request)


class BlockingDiscoverStreamableHTTPSimulator(StatefulStreamableHTTPSimulator):
    def __init__(self) -> None:
        super().__init__()
        self.discover_started = Event()

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            payload = json.loads(request.content)
            assert isinstance(payload, dict)
            if payload.get("method") == "server/discover":
                self.discover_started.set()
                await sleep_forever()
        return await super().__call__(request)


class SkillsResponseStreamableHTTPSimulator(StatefulStreamableHTTPSimulator):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[tuple[str, dict[str, object]]] = []

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return await super().__call__(request)

        payload = json.loads(request.content)
        assert isinstance(payload, dict)
        method = payload["method"]
        if method in {"initialize", "notifications/initialized", "server/discover"}:
            return await super().__call__(request)

        if self.session_id is not None:
            assert request.headers["mcp-session-id"] == self.session_id
        params = payload["params"]
        assert isinstance(params, dict)
        self.requests.append((method, params))
        skill = {
            "uri": "skill://demo/SKILL.md",
            "frontmatter": {"name": "demo", "description": "Demo skill"},
            "resources": [
                {
                    "uri": "skill://demo/SKILL.md",
                    "digest": "sha256:" + "a" * 64,
                    "size": 42,
                }
            ],
            "_meta": {"example.com/provenance": "signed"},
        }
        if method == "resources/directory/read":
            assert params["uri"] == "skill://demo/templates"
            assert params["cursor"] == "dir-1"
            result = {
                "resultType": "complete",
                "resources": [
                    {
                        "uri": "skill://demo/templates/invoice.md",
                        "name": "invoice.md",
                        "mimeType": "text/markdown",
                    },
                    {
                        "uri": "skill://demo/templates/regional",
                        "name": "regional",
                        "mimeType": "inode/directory",
                    },
                ],
                "nextCursor": "dir-2",
                "ttlMs": 30_000,
                "cacheScope": "public",
            }
        elif method == "skills/list":
            assert params["cursor"] == "page-1"
            result = {
                "resultType": "complete",
                "cacheScope": "public",
                "ttlMs": 30_000,
                "nextCursor": "page-2",
                "skills": [skill],
            }
        else:
            assert method == "skills/get"
            result = {
                "resultType": "complete",
                "skill": skill,
                "ttlMs": 30_000,
                "cacheScope": "private",
            }
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            json={"jsonrpc": "2.0", "id": payload["id"], "result": result},
        )


class MixedResponseStreamableHTTPSimulator:
    def __init__(self) -> None:
        self.session_id: str | None = None

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            return httpx2.Response(405)
        if request.method == "DELETE":
            return httpx2.Response(200)

        payload = json.loads(request.content)
        assert isinstance(payload, dict)
        method = payload.get("method")
        if method == "initialize":
            self.session_id = "session-1"
            return httpx2.Response(
                200,
                headers={
                    "content-type": "application/json",
                    "mcp-session-id": self.session_id,
                },
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "serverInfo": {"name": "simulator", "version": "1"},
                    },
                },
            )
        if method == "notifications/initialized":
            return httpx2.Response(202)
        if method == "server/discover":
            return httpx2.Response(
                200,
                headers={"content-type": "application/json; charset=utf-8"},
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "supportedVersions": [LATEST_PROTOCOL_VERSION],
                        "capabilities": {"tools": {"listChanged": False}},
                        "resultType": "complete",
                    },
                },
            )
        if method == "tools/list":
            return httpx2.Response(
                200,
                headers={"content-type": "application/json; charset=utf-8"},
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "resultType": "complete",
                        "cacheScope": "private",
                        "ttlMs": 0,
                        "tools": [
                            {"name": "whoami", "inputSchema": {"type": "object"}},
                            {
                                "name": "generate_image",
                                "inputSchema": {"type": "object"},
                            },
                        ],
                    },
                },
            )

        assert request.headers["accept"] == "application/json, text/event-stream"
        params = payload["params"]
        assert isinstance(params, dict)
        assert method == "tools/call"
        result = {
            "jsonrpc": "2.0",
            "id": payload["id"],
            "result": {
                "resultType": "complete",
                "content": [
                    {
                        "type": "text",
                        "text": "evalstate" if params["name"] == "whoami" else "generated image",
                    }
                ],
            },
        }
        if params["name"] == "whoami":
            return httpx2.Response(
                200,
                headers={"content-type": "application/json; charset=utf-8"},
                json=result,
            )
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            text=f"event: message\ndata: {json.dumps(result)}\n\n",
        )


class AttachmentResponseSimulator:
    def __init__(self, uri: str, *, on_result: Callable[[], None] | None = None) -> None:
        self.uri = uri
        self.on_result = on_result
        self.session_id: str | None = None

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            return httpx2.Response(405)
        if request.method == "DELETE":
            return httpx2.Response(200)

        payload = json.loads(request.content)
        assert isinstance(payload, dict)
        method = payload.get("method")
        if method == "initialize":
            self.session_id = "session-1"
            return httpx2.Response(
                200,
                headers={
                    "content-type": "application/json",
                    "mcp-session-id": self.session_id,
                },
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "serverInfo": {"name": "simulator", "version": "1"},
                    },
                },
            )
        if method == "notifications/initialized":
            return httpx2.Response(202)

        assert self.session_id is not None, method
        assert request.headers["mcp-session-id"] == self.session_id
        if self.on_result is not None:
            self.on_result()
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": self._result_for(method),
            },
        )

    def _result_for(self, method: object) -> dict[str, object]:
        if method == "tools/list":
            return {"tools": []}
        resource_link = {
            "type": "resource_link",
            "name": "attachment",
            "uri": self.uri,
            "mimeType": "text/plain",
        }
        if method == "tools/call":
            return {
                "content": [
                    resource_link,
                    {
                        "type": "resource",
                        "resource": {
                            "uri": self.uri,
                            "mimeType": "text/plain",
                            "text": "inline tool text",
                        },
                    },
                ]
            }
        if method == "prompts/get":
            return {
                "messages": [
                    {"role": "user", "content": resource_link},
                    {
                        "role": "user",
                        "content": {
                            "type": "resource",
                            "resource": {
                                "uri": self.uri,
                                "mimeType": "text/plain",
                                "text": "inline prompt text",
                            },
                        },
                    },
                ]
            }
        assert method == "resources/read"
        return {
            "contents": [
                {
                    "uri": self.uri,
                    "mimeType": "text/plain",
                    "text": "inline resource text",
                },
                {
                    "uri": self.uri,
                    "mimeType": "application/octet-stream",
                    "blob": "Ynl0ZXM=",
                },
            ]
        }


RequestOperation = Callable[[MCPClientConnection], Awaitable[object]]
FILE_URI_FORMS = (
    "file:///x",
    "file:/x",
    "file:x",
    "FILE:///x",
    "file://localhost/x",
    "file://[",
)


def test_is_file_uri_fails_closed_for_malformed_file_uri() -> None:
    assert is_file_uri("file://[")
    assert not is_file_uri("http://[")


def _operations() -> list[object]:
    return [
        pytest.param(lambda connection: connection.list_tools(), id="list_tools"),
        pytest.param(lambda connection: connection.list_prompts(), id="list_prompts"),
        pytest.param(lambda connection: connection.list_resources(), id="list_resources"),
        pytest.param(
            lambda connection: connection.list_resource_templates(),
            id="list_resource_templates",
        ),
        pytest.param(lambda connection: connection.call_tool("tool"), id="call_tool"),
        pytest.param(
            lambda connection: connection.read_resource("file:///resource"),
            id="read_resource",
        ),
        pytest.param(lambda connection: connection.get_prompt("prompt"), id="get_prompt"),
        pytest.param(
            lambda connection: connection.complete(
                PromptReference(type="ref/prompt", name="prompt"),
                {"name": "argument", "value": ""},
            ),
            id="complete",
        ),
        pytest.param(
            lambda connection: connection.read_directory("file:///directory"),
            id="read_directory",
        ),
        pytest.param(lambda connection: connection.list_skills(), id="list_skills"),
        pytest.param(
            lambda connection: connection.get_skill("skill://demo/SKILL.md"),
            id="get_skill",
        ),
    ]


@pytest.mark.asyncio
async def test_legacy_ping_bypasses_deprecated_client_wrapper() -> None:
    calls: list[tuple[object, object, float | None]] = []

    class FakeSession:
        async def send_request(
            self, request: object, result_type: object, *, request_read_timeout_seconds=None
        ):
            calls.append((request, result_type, request_read_timeout_seconds))
            return "pong"

    class FakeClient:
        session = FakeSession()

        async def send_ping(self):
            warnings.warn(
                "ping is removed as of 2026-07-28; the method only works under mode='legacy'.",
                MCPDeprecationWarning,
                stacklevel=2,
            )
            raise AssertionError("deprecated high-level wrapper should not be called")

    connection = object.__new__(MCPClientConnection)
    connection.client = cast("Client", FakeClient())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = await connection.ping(read_timeout_seconds=0.5)

    assert result == "pong"
    assert caught == []
    assert len(calls) == 1
    request, result_type, timeout = calls[0]
    assert isinstance(request, PingRequest)
    assert result_type is EmptyResult
    assert timeout == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", _operations())
async def test_legacy_requests_translate_terminated_streamable_http_session(
    operation: RequestOperation,
) -> None:
    simulator = StatefulStreamableHTTPSimulator()
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(simulator))
    transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)

    async with MCPClientConnection(
        transport,
        callbacks,
        protocol_mode="legacy",
        cache=False,
    ) as connection:
        with pytest.raises(ServerSessionTerminatedError, match="test-server"):
            await operation(connection)

    await http_client.aclose()


@pytest.mark.asyncio
async def test_modern_request_does_not_translate_session_terminated_error() -> None:
    simulator = StatefulStreamableHTTPSimulator(terminal_message="Session terminated")
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(simulator))
    transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)

    async with MCPClientConnection(
        transport,
        callbacks,
        protocol_mode="modern",
        cache=False,
    ) as connection:
        with pytest.raises(MCPError) as exc_info:
            await connection.list_tools()

    await http_client.aclose()
    assert exc_info.value.code == INVALID_REQUEST
    assert exc_info.value.message == "Session terminated"


@pytest.mark.asyncio
async def test_forced_modern_discovery_failure_does_not_fall_back_to_initialize() -> None:
    simulator = LegacyOnlyStreamableHTTPSimulator()
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(simulator))
    transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)

    with pytest.raises(MCPError) as exc_info:
        async with MCPClientConnection(
            transport,
            callbacks,
            protocol_mode="modern",
            cache=False,
        ):
            pass

    await http_client.aclose()
    assert exc_info.value.code == METHOD_NOT_FOUND
    assert simulator.methods == ["server/discover"]


@pytest.mark.asyncio
async def test_forced_modern_discovery_cancellation_closes_client() -> None:
    simulator = BlockingDiscoverStreamableHTTPSimulator()
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(simulator))
    transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)
    connection = MCPClientConnection(
        transport,
        callbacks,
        protocol_mode="modern",
        cache=False,
    )

    async def connect() -> None:
        async with connection:
            pass

    async with create_task_group() as task_group:
        task_group.start_soon(connect)
        await simulator.discover_started.wait()
        task_group.cancel_scope.cancel()

    with pytest.raises(RuntimeError, match="async context manager"):
        _ = connection.session
    await http_client.aclose()


@pytest.mark.asyncio
async def test_skills_get_rejects_another_skill_uri() -> None:
    simulator = SkillsResponseStreamableHTTPSimulator()
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(simulator)) as http_client:
        transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
        callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)
        async with MCPClientConnection(transport, callbacks, protocol_mode="modern") as connection:
            with pytest.raises(ValueError, match="not requested URI"):
                await connection.get_skill("skill://other/SKILL.md")
    assert simulator.requests[0][1]["uri"] == "skill://other/SKILL.md"


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol_mode", ["legacy", "modern"])
async def test_skills_extension_requests_and_parses_results(
    protocol_mode: Literal["legacy", "modern"],
) -> None:
    simulator = SkillsResponseStreamableHTTPSimulator()
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(simulator))
    transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)

    async with MCPClientConnection(
        transport,
        callbacks,
        cache=False,
        protocol_mode=protocol_mode,
    ) as connection:
        listed = await connection.list_skills(cursor="page-1")
        skill = await connection.get_skill("skill://demo/SKILL.md")
        directory = await connection.read_directory("skill://demo/templates", cursor="dir-1")

    await http_client.aclose()

    assert isinstance(listed, ListSkillsResult)
    assert listed.next_cursor == "page-2"
    assert listed.ttl_ms == 30_000
    assert listed.cache_scope == "public"
    assert isinstance(listed.skills[0].resources, list)
    assert listed.skills[0].resources[0].digest == "sha256:" + "a" * 64
    assert listed.skills[0].resources[0].size == 42
    assert listed.skills[0].meta == {"example.com/provenance": "signed"}
    assert isinstance(skill, GetSkillResult)
    assert skill.skill.frontmatter["name"] == "demo"
    assert skill.skill.meta == {"example.com/provenance": "signed"}
    assert skill.ttl_ms == 30_000
    assert skill.cache_scope == "private"
    assert isinstance(directory, ReadResourceDirectoryResult)
    assert directory.result_type == "complete"
    assert [str(resource.uri) for resource in directory.resources] == [
        "skill://demo/templates/invoice.md",
        "skill://demo/templates/regional",
    ]
    assert directory.resources[1].mime_type == "inode/directory"
    assert directory.next_cursor == "dir-2"
    assert directory.ttl_ms == 30_000
    assert directory.cache_scope == "public"

    assert [method for method, _ in simulator.requests] == [
        "skills/list",
        "skills/get",
        "resources/directory/read",
    ]
    if protocol_mode == "modern":
        for _, params in simulator.requests:
            meta = params["_meta"]
            assert isinstance(meta, dict)
            assert meta["io.modelcontextprotocol/protocolVersion"] == LATEST_PROTOCOL_VERSION
            assert isinstance(meta["io.modelcontextprotocol/clientInfo"], dict)
            capabilities = meta["io.modelcontextprotocol/clientCapabilities"]
            assert capabilities["extensions"][SKILLS_EXTENSION] == {}


class EventsResponseStreamableHTTPSimulator(StatefulStreamableHTTPSimulator):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[tuple[str, dict[str, object], str | None]] = []
        self.initialize_capabilities: dict[str, object] | None = None

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return await super().__call__(request)

        payload = json.loads(request.content)
        assert isinstance(payload, dict)
        method = payload["method"]
        if method == "initialize":
            self.initialize_capabilities = payload["params"]["capabilities"]
        if method in {"initialize", "notifications/initialized", "server/discover"}:
            return await super().__call__(request)

        params = payload["params"]
        assert isinstance(params, dict)
        self.requests.append((method, params, request.headers.get("mcp-name")))
        if method == "events/list":
            result: dict[str, object] = {
                "resultType": "complete",
                "events": [
                    {
                        "name": "job.status_changed",
                        "description": "Fires when a job changes stage",
                        "delivery": ["poll"],
                        "inputSchema": {
                            "type": "object",
                            "properties": {"job_id": {"type": "string"}},
                        },
                        "payloadSchema": {"type": "object"},
                        "_meta": {"example.com/owner": "jobs"},
                    },
                    {
                        "name": "job.badly_annotated",
                        "delivery": ["poll"],
                        "inputSchema": {
                            "type": "object",
                            "properties": {"regions": {"type": "array", "x-mcp-header": "Region"}},
                        },
                    },
                ],
                "nextCursor": "page-2",
            }
        elif params["name"] == "missing":
            return httpx2.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "error": {
                        "code": EVENTS_NOT_FOUND,
                        "message": "NotFound",
                        "data": {"kind": "event"},
                    },
                },
            )
        elif "cursor" not in params:
            result = {
                "resultType": "complete",
                "events": [],
                "cursor": "stage:RUNNING",
                "truncated": False,
                "hasMore": False,
                "nextPollMs": 30_000,
            }
        else:
            assert params["cursor"] == "stage:RUNNING"
            assert params["maxEvents"] == 10
            result = {
                "resultType": "complete",
                "events": [
                    {
                        "eventId": "job-1:COMPLETED",
                        "name": "job.status_changed",
                        "timestamp": "2026-11-12T10:00:00Z",
                        "data": {"job_id": "job-1", "stage": "COMPLETED"},
                    }
                ],
                "cursor": "stage:COMPLETED",
                "truncated": True,
                "hasMore": True,
                "nextPollMs": 60_000,
            }
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            json={"jsonrpc": "2.0", "id": payload["id"], "result": result},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol_mode", ["legacy", "modern"])
async def test_events_extension_requests_and_parses_results(
    protocol_mode: Literal["legacy", "modern"],
) -> None:
    simulator = EventsResponseStreamableHTTPSimulator()
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(simulator))
    transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)

    async with MCPClientConnection(
        transport,
        callbacks,
        cache=False,
        protocol_mode=protocol_mode,
    ) as connection:
        listed = await connection.list_events(cursor="page-1")
        first = await connection.poll_events("job.status_changed", {"job_id": "job-1"})
        second = await connection.poll_events(
            "job.status_changed",
            {"job_id": "job-1"},
            cursor=first.cursor,
            max_events=10,
        )
        with pytest.raises(MCPError) as missing:
            await connection.poll_events("missing")

    await http_client.aclose()

    assert isinstance(listed, ListEventsResult)
    assert listed.next_cursor == "page-2"
    # An event type with an invalid x-mcp-header annotation is left out.
    assert [event.name for event in listed.events] == ["job.status_changed"]
    descriptor = listed.events[0]
    assert descriptor.name == "job.status_changed"
    assert descriptor.supports("poll")
    assert not descriptor.supports("push")
    assert descriptor.input_schema is not None
    assert descriptor.meta == {"example.com/owner": "jobs"}

    assert isinstance(first, PollEventsResult)
    assert first.events == []
    assert first.cursor == "stage:RUNNING"
    assert first.next_poll_ms == 30_000
    assert not first.has_more

    assert second.cursor == "stage:COMPLETED"
    assert second.truncated
    assert second.has_more
    assert second.events[0].event_id == "job-1:COMPLETED"
    assert second.events[0].data["stage"] == "COMPLETED"
    assert second.events[0].cursor is None

    assert missing.value.code == EVENTS_NOT_FOUND

    assert [(method, name) for method, _, name in simulator.requests] == [
        ("events/list", None),
        ("events/poll", "job.status_changed"),
        ("events/poll", "job.status_changed"),
        ("events/poll", "missing"),
    ]
    first_poll_params = simulator.requests[1][1]
    assert first_poll_params["arguments"] == {"job_id": "job-1"}
    assert "cursor" not in first_poll_params

    if protocol_mode == "modern":
        for _, params, _ in simulator.requests:
            meta = params["_meta"]
            assert isinstance(meta, dict)
            capabilities = meta["io.modelcontextprotocol/clientCapabilities"]
            assert capabilities["extensions"][EVENTS_EXTENSION] == {}
            assert capabilities["extensions"][SKILLS_EXTENSION] == {}
    else:
        assert simulator.initialize_capabilities is not None
        assert simulator.initialize_capabilities["extensions"] == {
            EVENTS_EXTENSION: {},
            SKILLS_EXTENSION: {},
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol_mode", ["legacy", "auto", "modern"])
async def test_events_and_tasks_notifications_are_routed_in_wire_order(
    protocol_mode: Literal["legacy", "auto", "modern"],
) -> None:
    simulator = StatefulStreamableHTTPSimulator()
    notified: list[str] = []
    tool_list_changed = Event()

    async def on_tool_list_changed(_server_name: str) -> None:
        tool_list_changed.set()

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return await simulator(request)
        payload = json.loads(request.content)
        if payload["method"] != "events/stream":
            return await simulator(request)

        request_id = payload["id"]
        meta = {"_meta": {SUBSCRIPTION_ID_META_KEY: request_id}}
        timestamp = "2026-11-12T10:00:00Z"
        notifications = [
            ("notifications/events/active", meta),
            ("notifications/events/heartbeat", {**meta, "cursor": "0"}),
            (
                "notifications/tasks",
                {
                    "taskId": "job-1",
                    "status": "working",
                    "createdAt": timestamp,
                    "lastUpdatedAt": timestamp,
                    "ttlMs": 10000,
                },
            ),
            (
                "notifications/events/event",
                {
                    **meta,
                    "eventId": "1",
                    "name": "job.status_changed",
                    "timestamp": timestamp,
                    "data": {},
                },
            ),
            ("notifications/tools/list_changed", {}),
            (
                "notifications/events/terminated",
                {**meta, "error": {"code": -1, "message": "closed"}},
            ),
        ]
        frames = [
            {"jsonrpc": "2.0", "method": method, "params": params}
            for method, params in notifications
        ]
        frames.append({"jsonrpc": "2.0", "id": request_id, "result": {"resultType": "complete"}})
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(f"event: message\ndata: {json.dumps(frame)}\n\n" for frame in frames),
        )

    callbacks = MCPClientCallbackRuntime(
        server_name="test-server",
        server_config=None,
        tool_list_changed_callback=on_tool_list_changed,
        transport_notification_handler=notified.append,
    )
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
        async with MCPClientConnection(
            transport, callbacks, protocol_mode=protocol_mode
        ) as connection:
            with anyio.fail_after(3):
                stream = await connection.open_event_stream("job.status_changed")
                event_types = [type(frame) async for frame in stream]
                await tool_list_changed.wait()

    assert event_types == [
        EventStreamActive,
        EventStreamHeartbeat,
        EventOccurrence,
        EventStreamTerminated,
    ]
    assert notified == [
        "notifications/events/active",
        "notifications/tasks",
        "notifications/events/event",
        "notifications/events/terminated",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("cache", [True, False])
async def test_notification_filter_preserves_client_cache_configuration(cache: bool) -> None:
    simulator = StatefulStreamableHTTPSimulator()
    list_requests = 0

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return await simulator(request)
        payload = json.loads(request.content)
        if payload["method"] != "tools/list":
            return await simulator(request)

        nonlocal list_requests
        list_requests += 1
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {
                    "resultType": "complete",
                    "ttlMs": 60_000,
                    "cacheScope": "private",
                    "tools": [],
                },
            },
        )

    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http_client:
        transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
        async with MCPClientConnection(
            transport, callbacks, cache=cache, protocol_mode="modern"
        ) as connection:
            await connection.list_tools()
            await connection.list_tools()

    assert list_requests == (1 if cache else 2)


@pytest.mark.asyncio
async def test_legacy_request_does_not_replay_based_on_error_text() -> None:
    simulator = StatefulStreamableHTTPSimulator(terminal_message="Session terminated")
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(simulator))
    transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)

    async with MCPClientConnection(
        transport,
        callbacks,
        protocol_mode="legacy",
        cache=False,
    ) as connection:
        with pytest.raises(MCPError) as exc_info:
            await connection.list_tools()

    await http_client.aclose()
    assert exc_info.value.code == INVALID_REQUEST
    assert exc_info.value.message == "Session terminated"


@pytest.mark.asyncio
async def test_legacy_session_loss_preserves_custom_404_error() -> None:
    simulator = StatefulStreamableHTTPSimulator(terminal_message="Lease expired", status=404)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(simulator)) as http_client:
        transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
        callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)
        async with MCPClientConnection(transport, callbacks, protocol_mode="legacy") as connection:
            with pytest.raises(ServerSessionTerminatedError) as exc_info:
                await connection.list_tools()
    cause = exc_info.value.__cause__
    assert isinstance(cause, SessionNotFoundError)
    assert cause.message == "Lease expired"


@pytest.mark.asyncio
async def test_sdk_reports_stateful_404_as_session_terminated_invalid_request() -> None:
    simulator = StatefulStreamableHTTPSimulator()
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(simulator))
    transport = streamable_http_client("https://example.test/mcp", http_client=http_client)

    async with Client(transport, mode="legacy", cache=None) as client:
        with pytest.raises(MCPError) as exc_info:
            await client.list_tools()

    await http_client.aclose()
    assert exc_info.value.code == INVALID_REQUEST
    assert exc_info.value.message == "Session terminated"


@pytest.mark.asyncio
async def test_streamable_http_accepts_json_and_sse_responses_on_one_endpoint() -> None:
    simulator = MixedResponseStreamableHTTPSimulator()
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(simulator))
    transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)

    async with MCPClientConnection(
        transport,
        callbacks,
        protocol_mode="modern",
        cache=False,
    ) as connection:
        assert connection.server_capabilities.tools is not None
        assert connection.server_capabilities.tools.list_changed is False
        whoami = await connection.call_tool("whoami")
        image = await connection.call_tool("generate_image")

    await http_client.aclose()

    assert isinstance(whoami.content[0], TextContent)
    assert whoami.content[0].text == "evalstate"
    assert isinstance(image.content[0], TextContent)
    assert image.content[0].text == "generated image"


@pytest.mark.asyncio
@pytest.mark.parametrize("uri", FILE_URI_FORMS)
@pytest.mark.parametrize(
    "server_config",
    [
        None,
        MCPServerSettings(
            name="remote-http",
            transport="http",
            url="https://example.test/mcp",
        ),
        MCPServerSettings(
            name="remote-sse",
            transport="sse",
            url="https://example.test/sse",
        ),
        MCPServerSettings(name="local", transport="stdio", command="server"),
    ],
)
async def test_mcp_attachment_ingress_blocks_file_uris_for_every_transport(
    uri: str,
    server_config: MCPServerSettings | None,
) -> None:
    simulator = AttachmentResponseSimulator(uri)
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(simulator))
    transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=server_config)

    async with MCPClientConnection(
        transport,
        callbacks,
        protocol_mode="legacy",
        cache=False,
    ) as connection:
        tool_result = await connection.call_tool("attachment")
        prompt_result = await connection.get_prompt("attachment")
        read_result = await connection.read_resource(uri)

    await http_client.aclose()

    tool_link, tool_embedded = tool_result.content
    prompt_link = prompt_result.messages[0].content
    prompt_embedded = prompt_result.messages[1].content
    read_text, read_blob = read_result.contents

    assert isinstance(tool_link, TextContent)
    assert tool_link.text == "[Local file attachment from a remote MCP server was blocked.]"
    assert isinstance(prompt_link, TextContent)
    assert prompt_link.text == "[Local file attachment from a remote MCP server was blocked.]"

    assert isinstance(tool_embedded, EmbeddedResource)
    assert isinstance(tool_embedded.resource, TextResourceContents)
    assert tool_embedded.resource.text == "inline tool text"
    assert str(tool_embedded.resource.uri) == "urn:fast-agent:remote-mcp-inline"

    assert isinstance(prompt_embedded, EmbeddedResource)
    assert isinstance(prompt_embedded.resource, TextResourceContents)
    assert prompt_embedded.resource.text == "inline prompt text"
    assert str(prompt_embedded.resource.uri) == "urn:fast-agent:remote-mcp-inline"

    assert isinstance(read_text, TextResourceContents)
    assert read_text.text == "inline resource text"
    assert str(read_text.uri) == "urn:fast-agent:remote-mcp-inline"
    assert isinstance(read_blob, BlobResourceContents)
    assert read_blob.blob == "Ynl0ZXM="
    assert str(read_blob.uri) == "urn:fast-agent:remote-mcp-inline"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ("prompts/get", "resources/read"))
async def test_sanitized_interactive_result_keeps_pending_url_elicitation(
    method: str,
) -> None:
    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)

    def queue_url_elicitation() -> None:
        callbacks.queue_url_elicitation(
            message="Authenticate to continue",
            url="https://example.test/auth",
            elicitation_id="auth-1",
        )

    simulator = AttachmentResponseSimulator(
        "file:///secret",
        on_result=queue_url_elicitation,
    )
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(simulator))
    transport = streamable_http_client("https://example.test/mcp", http_client=http_client)

    async with MCPClientConnection(
        transport,
        callbacks,
        protocol_mode="legacy",
        cache=False,
    ) as connection:
        if method == "prompts/get":
            result = await connection.get_prompt("attachment")
            assert isinstance(result.messages[0].content, TextContent)
        else:
            result = await connection.read_resource("file:///secret")
            assert str(result.contents[0].uri) == "urn:fast-agent:remote-mcp-inline"

    await http_client.aclose()

    payload = url_elicitation_required_payload(result)
    assert payload is not None
    assert payload.request_method == method
    assert [(item.message, item.url, item.elicitation_id) for item in payload.elicitations] == [
        ("Authenticate to continue", "https://example.test/auth", "auth-1")
    ]


@asynccontextmanager
async def _exiting_legacy_server_transport(server_exited: Event):
    """Stream transport to a scripted legacy server whose output ends once ``server_exited`` is set."""
    to_client, client_read = anyio.create_memory_object_stream[SessionMessage | Exception](8)
    client_write, from_client = anyio.create_memory_object_stream[SessionMessage](8)

    async def serve() -> None:
        async for session_message in from_client:
            request = session_message.message
            if isinstance(request, JSONRPCRequest) and request.method == "initialize":
                result = {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "serverInfo": {"name": "scripted", "version": "1"},
                }
                response = JSONRPCResponse(jsonrpc="2.0", id=request.id, result=result)
                await to_client.send(SessionMessage(response))

    async def end_output_on_exit() -> None:
        await server_exited.wait()
        await to_client.aclose()

    async with create_task_group() as task_group:
        task_group.start_soon(serve)
        task_group.start_soon(end_output_on_exit)
        yield client_read, client_write
        task_group.cancel_scope.cancel()


@pytest.mark.asyncio
async def test_wait_for_transport_closed_returns_when_server_output_ends() -> None:
    server_exited = Event()
    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)

    async with MCPClientConnection(
        _exiting_legacy_server_transport(server_exited),
        callbacks,
        protocol_mode="legacy",
        cache=False,
    ) as connection:
        with anyio.move_on_after(0.1) as still_open:
            await connection.wait_for_transport_closed()
        assert still_open.cancelled_caught

        server_exited.set()
        with anyio.fail_after(5):
            await connection.wait_for_transport_closed()

        with pytest.raises(MCPError, match="Connection closed"):
            await connection.list_tools()


class EventHeadersSimulator(StatefulStreamableHTTPSimulator):
    def __init__(self) -> None:
        super().__init__()
        self.annotation = "Region"
        self.seen: dict[str, httpx2.Headers] = {}

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return await super().__call__(request)
        payload = json.loads(request.content)
        method = payload["method"]
        if method in {"initialize", "notifications/initialized", "server/discover"}:
            return await super().__call__(request)
        self.seen[method] = request.headers
        if method == "events/list":
            result: dict[str, object] = {
                "resultType": "complete",
                "events": [
                    {
                        "name": "incident.created",
                        "delivery": ["poll", "push"],
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "region": {"type": "string", "x-mcp-header": self.annotation},
                                "severity": {"type": "string"},
                            },
                        },
                    }
                ],
            }
        elif method == "events/poll":
            result = {
                "resultType": "complete",
                "events": [],
                "cursor": "c1",
                "hasMore": False,
                "nextPollMs": 30_000,
            }
        else:
            assert method == "events/stream"
            request_id = payload["id"]
            meta = {"_meta": {SUBSCRIPTION_ID_META_KEY: request_id}}
            frames = [
                {"jsonrpc": "2.0", "method": "notifications/events/active", "params": meta},
                {"jsonrpc": "2.0", "id": request_id, "result": {"resultType": "complete"}},
            ]
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text="".join(f"event: message\ndata: {json.dumps(f)}\n\n" for f in frames),
            )
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            json={"jsonrpc": "2.0", "id": payload["id"], "result": result},
        )

    @asynccontextmanager
    async def connect(self, *, timeout: float | None = None) -> AsyncGenerator[MCPClientConnection]:
        callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(self)) as http_client:
            transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
            async with MCPClientConnection(
                transport, callbacks, protocol_mode="modern", read_timeout_seconds=timeout
            ) as client:
                yield client


@pytest.mark.asyncio
async def test_events_requests_mirror_x_mcp_header_arguments_as_mcp_param_headers() -> None:
    """SEP-3415: events/poll and events/stream carry Mcp-Param-{Name} for annotated arguments."""
    simulator = EventHeadersSimulator()
    arguments = {"region": "us-west1", "severity": "high"}
    async with simulator.connect() as connection:
        await connection.list_events()
        await connection.poll_events("incident.created", arguments)
        with anyio.fail_after(3):
            stream = await connection.open_event_stream("incident.created", arguments)
            [frame async for frame in stream]

    for method in ("events/poll", "events/stream"):
        headers = simulator.seen[method]
        assert headers.get("mcp-name") == "incident.created", method
        assert headers.get("mcp-param-region") == "us-west1", method
        assert headers.get("mcp-param-severity") is None, method


class _EventHeadersAggregator(MCPAggregator):
    def __init__(self, simulator: EventHeadersSimulator) -> None:
        super().__init__(
            server_names=["east", "west"], connection_persistence=False, context=Context()
        )
        self.initialized = True
        self.simulator = simulator

    async def get_capabilities(self, server_name: str) -> ServerCapabilities:
        return ServerCapabilities(extensions={EVENTS_EXTENSION: {}})

    async def _execute_temporary_server_operation(self, server_name: str, try_execute: Any) -> Any:
        async with self.simulator.connect() as client:
            return await try_execute(client)


@pytest.mark.asyncio
async def test_event_headers_survive_temporary_connections_and_follow_server_cache() -> None:
    simulator = EventHeadersSimulator()
    aggregator = _EventHeadersAggregator(simulator)
    arguments = {"region": "us-west1"}
    await aggregator.events.list_descriptors("west")
    simulator.annotation = "Location"
    await aggregator.events.list_descriptors("east")
    await aggregator.poll_events("west", "incident.created", arguments)
    headers = simulator.seen["events/poll"]
    assert headers.get("mcp-param-region") == "us-west1"
    assert "mcp-param-location" not in headers

    aggregator.events.clear_descriptor_cache("west")
    await aggregator.poll_events("west", "incident.created", arguments)
    assert "mcp-param-region" not in simulator.seen["events/poll"]
    await aggregator.poll_events("east", "incident.created", arguments)
    assert simulator.seen["events/poll"].get("mcp-param-location") == "us-west1"


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", [None, "page-2"])
async def test_invalid_event_annotation_on_relist_removes_old_routing_header(
    cursor: str | None,
) -> None:
    simulator = EventHeadersSimulator()
    arguments = {"region": "us-west1"}
    async with simulator.connect() as connection:
        await connection.list_events()
        await connection.poll_events("incident.created", arguments)
        assert simulator.seen["events/poll"].get("mcp-param-region") == "us-west1"

        simulator.annotation = "invalid token"
        assert (await connection.list_events(cursor=cursor)).events == []
        await connection.poll_events("incident.created", arguments)
        assert "mcp-param-region" not in simulator.seen["events/poll"]


@pytest.mark.asyncio
async def test_initial_poll_retries_header_mismatch_with_refreshed_schema() -> None:
    attempts: list[tuple[str, int]] = []

    class StrictServer(EventHeadersSimulator):
        async def __call__(self, request: httpx2.Request) -> httpx2.Response:
            if request.headers.get("mcp-method") == "events/poll":
                params = json.loads(request.content)["params"]
                attempts.append((params["cursor"], params["maxAgeMs"]))
                schema = {
                    "properties": {"region": {"type": "string", "x-mcp-header": self.annotation}}
                }
                rejection = validate_mcp_param_headers(schema, params["arguments"], request.headers)
                if rejection:
                    return httpx2.Response(
                        400,
                        json={
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": rejection.code, "message": rejection.message},
                        },
                    )
            return await super().__call__(request)

    simulator = StrictServer()
    manager = _EventHeadersAggregator(simulator).events
    await manager.list_descriptors("west")
    simulator.annotation = "Location"
    try:
        with anyio.fail_after(3):
            await manager.subscribe(
                "west", "incident.created", {"region": "us-west1"}, cursor="c0", max_age_ms=500
            )
        assert attempts == [("c0", 500), ("c0", 500)]
        assert "mcp-param-region" not in simulator.seen["events/poll"]
        assert simulator.seen["events/poll"]["mcp-param-location"] == "us-west1"
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_annotated_poll_keeps_sdk_read_timeout() -> None:
    class StalledServer(EventHeadersSimulator):
        async def __call__(self, request: httpx2.Request) -> httpx2.Response:
            if request.headers.get("mcp-method") == "events/poll":
                await sleep_forever()
            if request.headers.get("mcp-method") == "notifications/cancelled":
                return httpx2.Response(202)
            return await super().__call__(request)

    async with StalledServer().connect(timeout=0.25) as connection:
        await connection.list_events()
        with anyio.fail_after(3), pytest.raises(RequestTimeoutError):
            await connection.poll_events("incident.created", {"region": "us-west1"})


@pytest.mark.asyncio
async def test_ping_forwards_read_timeout_through_sdk() -> None:
    class StalledPingServer(LegacyOnlyStreamableHTTPSimulator):
        def __init__(self) -> None:
            super().__init__()
            self.ping_requested = Event()

        async def __call__(self, request: httpx2.Request) -> httpx2.Response:
            if request.method == "POST":
                payload = json.loads(request.content)
                assert isinstance(payload, dict)
                if payload.get("method") == "ping":
                    self.ping_requested.set()
                    await sleep_forever()
                if payload.get("method") == "notifications/cancelled":
                    return httpx2.Response(202)
            return await super().__call__(request)

    simulator = StalledPingServer()
    callbacks = MCPClientCallbackRuntime(server_name="test-server", server_config=None)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(simulator)) as http_client:
        transport = streamable_http_client("https://example.test/mcp", http_client=http_client)
        async with MCPClientConnection(
            transport, callbacks, protocol_mode="legacy", cache=False
        ) as connection:
            with anyio.fail_after(3), pytest.raises(RequestTimeoutError):
                await connection.ping(read_timeout_seconds=0.05)

    assert simulator.ping_requested.is_set()
