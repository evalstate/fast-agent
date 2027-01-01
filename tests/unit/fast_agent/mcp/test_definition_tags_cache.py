from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast
from unittest.mock import AsyncMock

import pytest
from mcp.shared.exceptions import MCPError
from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    ServerCapabilities,
    TextContent,
    Tool,
)

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import MCPServerAuthSettings, MCPServerSettings
from fast_agent.context import Context
from fast_agent.core.exceptions import ServerSessionTerminatedError
from fast_agent.llm.fastagent_llm import _mcp_metadata_var
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.mcp.auth.context import request_bearer_token
from fast_agent.mcp.definition_tags import (
    DEFINITION_TAG_MISMATCH,
    META_PRIMITIVE_TAG_KEY,
    META_STALE_KEY,
    PreparedToolTagContext,
    extract_primitive_tag,
    is_stale_result,
    merge_call_meta,
)
from fast_agent.mcp.mcp_aggregator import MCPAggregator
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.tool_permission_handler import ToolPermissionResult
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from fast_agent.mcp.mcp_connection_manager import MCPConnectionManager


# ---------------------------------------------------------------------------
# Pure helper tests (definition_tags.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tag", ["x", "A0._~:+/=-", "a" * 256])
def test_primitive_tag_is_opaque(tag: str) -> None:
    assert extract_primitive_tag({"io.modelcontextprotocol/primitiveTag": tag}) == tag


@pytest.mark.parametrize("tag", [None, 42, "", "a" * 257, "a b", "naïve", "tag\n"])
def test_malformed_primitive_tag_is_ignored(tag: object) -> None:
    assert extract_primitive_tag({META_PRIMITIVE_TAG_KEY: tag}) is None


def test_only_boolean_true_marks_a_stale_result() -> None:
    assert is_stale_result({"io.modelcontextprotocol/stale": True})
    assert not is_stale_result(None)
    assert not is_stale_result({})
    for value in (False, 1, "true"):
        assert not is_stale_result({META_STALE_KEY: value})


def test_only_prepared_tag_is_sent_without_mutating_base_meta() -> None:
    session = {"io.modelcontextprotocol/session": {"sessionId": "s1"}}
    base = {**session, META_PRIMITIVE_TAG_KEY: "unrelated"}
    tagged = PreparedToolTagContext(server_name="demo", tool_name="echo", primitive_tag="P1")
    untagged = PreparedToolTagContext(server_name="demo", tool_name="echo")

    assert merge_call_meta(base, tagged) == {**session, META_PRIMITIVE_TAG_KEY: "P1"}
    assert merge_call_meta(base, untagged) == session
    assert merge_call_meta(base, None) == session
    assert base == {**session, META_PRIMITIVE_TAG_KEY: "unrelated"}
    assert merge_call_meta(None, None) is None


# ---------------------------------------------------------------------------
# Fake session / connection manager for MCPAggregator tests
# ---------------------------------------------------------------------------


def _make_tool(name: str, *, primitive_tag: str | None = None, desc: str = "tool") -> Tool:
    meta = {META_PRIMITIVE_TAG_KEY: primitive_tag} if primitive_tag is not None else None
    return Tool(
        name=name,
        description=desc,
        input_schema={"type": "object", "properties": {}},
        meta=meta,
    )


class _FakeSession:
    def __init__(
        self,
        *,
        list_responses: list[ListToolsResult | Exception],
        call_responses: list[CallToolResult | Exception] | None = None,
    ) -> None:
        self.connection_token = object()
        self._list_responses = list(list_responses)
        self._call_responses = list(call_responses or [])
        self.list_calls: list[dict[str, Any]] = []
        self.call_calls: list[dict[str, Any]] = []

    async def list_tools(self, **kwargs: Any) -> ListToolsResult:
        self.list_calls.append(dict(kwargs))
        if len(self._list_responses) > 1:
            item = self._list_responses.pop(0)
        else:
            item = self._list_responses[0]
        if isinstance(item, Exception):
            raise item
        return item

    async def list_prompts(self, **kwargs: Any) -> Any:
        del kwargs
        return SimpleNamespace(prompts=[])

    async def list_resources(self, **kwargs: Any) -> Any:
        del kwargs
        return SimpleNamespace(resources=[])

    async def call_tool(self, **kwargs: Any) -> CallToolResult:
        self.call_calls.append(dict(kwargs))
        if len(self._call_responses) > 1:
            item = self._call_responses.pop(0)
        elif self._call_responses:
            item = self._call_responses[0]
        else:
            return CallToolResult(content=[TextContent(type="text", text="ok")])
        if isinstance(item, Exception):
            raise item
        return item


class _FakeConnectionManager:
    def __init__(self, sessions: dict[str, _FakeSession]) -> None:
        self.running_servers = {
            name: SimpleNamespace(client=session, is_healthy=lambda: True)
            for name, session in sessions.items()
        }

    async def get_server(
        self,
        server_name: str,
        *,
        server_config: MCPServerSettings | None = None,
        callback_runtime: Any,
    ) -> SimpleNamespace:
        del server_config, callback_runtime
        return self.running_servers[server_name]

    async def disconnect_server(self, server_name: str) -> None:
        self.running_servers.pop(server_name, None)

    def should_retry_server_with_oauth(self, server_name: str, exc: Exception) -> bool:
        del server_name, exc
        return False


async def _attach_fake_aggregator(
    sessions: dict[str, _FakeSession],
) -> MCPAggregator:
    registry = ServerRegistry()
    for name in sessions:
        registry.registry[name] = MCPServerSettings(name=name, transport="stdio", command="echo")
        registry.set_server_capabilities(name, ServerCapabilities(tools={}))  # type: ignore[arg-type]
    context = Context(server_registry=registry)
    agg = MCPAggregator(
        server_names=list(sessions.keys()),
        connection_persistence=True,
        context=context,
    )
    agg._persistent_connection_manager = cast(
        "MCPConnectionManager", _FakeConnectionManager(sessions)
    )
    agg.initialized = True
    for name in sessions:
        await _discover_and_commit(agg, name)
    return agg


async def _discover_and_commit(agg: MCPAggregator, name: str) -> None:
    config = agg._server_config(name)
    assert config is not None
    agg._servers.begin(name, config)
    discovery = await agg._discover_server_attachment(name)
    await agg._commit_server_attachment(name, discovery)


# ---------------------------------------------------------------------------
# MCPAggregator tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_aggregator_captures_tags_metadata_and_default_modes() -> None:
    tagged_session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("alpha", primitive_tag="sha256:p_alpha")],
                ttl_ms=60_000,
                cache_scope="private",
            ),
            ListToolsResult(
                tools=[_make_tool("alpha")],
                ttl_ms=5_000,
            ),
        ],
    )
    untagged_session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("beta")],
                ttl_ms=30_000,
            )
        ]
    )

    agg = await _attach_fake_aggregator({"tagged": tagged_session, "untagged": untagged_session})
    states = {s.server_name: s for s in agg.get_tool_cache_states()}

    assert states["tagged"].mode == "ttl"
    assert states["tagged"].mode_explicit is False
    assert states["tagged"].tool_tags == {"alpha": "sha256:p_alpha"}
    assert states["tagged"].ttl_ms == 60_000
    assert states["tagged"].cache_scope == "private"
    assert states["tagged"].tool_count == 1

    assert states["untagged"].mode == "ttl"
    assert states["untagged"].tool_tags == {}

    # A formerly tagged tool can become untagged on refresh.
    res = await agg.refresh_tool_cache("tagged")
    assert len(res) == 1 and res[0].ok is True
    updated = {s.server_name: s for s in agg.get_tool_cache_states()}["tagged"]
    assert updated.tool_tags == {}
    assert updated.refreshes == 1


@pytest.mark.asyncio
async def test_prepared_tag_bound_at_advertisement_survives_background_refresh() -> None:
    session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("search", primitive_tag="sha256:P1")],
                ttl_ms=60_000,
            ),
            ListToolsResult(
                tools=[_make_tool("search", primitive_tag="sha256:P2")],
                ttl_ms=60_000,
            ),
        ],
        call_responses=[CallToolResult(content=[TextContent(type="text", text="done")])],
    )
    agg = await _attach_fake_aggregator({"demo": session})

    # Advertisement snapshot captures P1
    await agg.list_tools()
    prepared_snapshot = agg.snapshot_prepared_tool_tags()
    prepared_p1 = prepared_snapshot["demo__search"]
    assert prepared_p1.primitive_tag == "sha256:P1"

    # Background refresh installs P2 in the aggregator
    refresh = await agg.refresh_tool_cache("demo")
    assert refresh[0].ok
    assert agg.get_tool_cache_states()[0].tool_tags["search"] == "sha256:P2"

    # The original call still sends P1, preserving the request metadata.
    extra_meta = {"io.modelcontextprotocol/session": {"sessionId": "abc"}}
    token = _mcp_metadata_var.set(extra_meta)
    try:
        result = await agg.call_tool("demo__search", {"q": "hi"}, prepared_tags=prepared_p1)
    finally:
        _mcp_metadata_var.reset(token)

    assert not result.is_error
    assert len(session.call_calls) == 1
    sent_meta = session.call_calls[0]["meta"]
    assert sent_meta == {
        "io.modelcontextprotocol/session": {"sessionId": "abc"},
        "io.modelcontextprotocol/primitiveTag": "sha256:P1",
    }
    # No mutation of _mcp_metadata_var dict
    assert extra_meta == {"io.modelcontextprotocol/session": {"sessionId": "abc"}}
    assert agg.get_tool_cache_states()[0].tagged_calls == 1


@pytest.mark.asyncio
async def test_direct_host_call_does_not_infer_tag_from_cache() -> None:
    session = _FakeSession(
        list_responses=[ListToolsResult(tools=[_make_tool("run", primitive_tag="P1")])]
    )
    agg = await _attach_fake_aggregator({"demo": session})

    result = await agg.call_tool("demo__run", {})

    assert not result.is_error
    assert len(session.call_calls) == 1
    assert META_PRIMITIVE_TAG_KEY not in (session.call_calls[0].get("meta") or {})
    assert agg.get_tool_cache_states()[0].tagged_calls == 0


@pytest.mark.asyncio
async def test_definition_tag_mismatch_refreshes_without_error_data_or_replay() -> None:
    session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("run", primitive_tag="sha256:P1")],
                ttl_ms=60_000,
            ),
            ListToolsResult(
                tools=[_make_tool("run", primitive_tag="sha256:P2", desc="updated")],
                ttl_ms=60_000,
            ),
        ],
        call_responses=[MCPError(-32030, "Definition tag mismatch")],
    )
    agg = await _attach_fake_aggregator({"demo": session})

    prepared = agg.snapshot_prepared_tool_tags()["demo__run"]
    result = await agg.call_tool("demo__run", {"x": 1}, prepared_tags=prepared)

    assert len(session.call_calls) == 1
    assert session.call_calls[0]["meta"] == {META_PRIMITIVE_TAG_KEY: "sha256:P1"}
    assert len(session.list_calls) == 2
    assert session.list_calls[-1].get("cache_mode") == "refresh"
    assert result.is_error is True
    assert isinstance(result.content[0], TextContent)
    assert "refreshed" in result.content[0].text.lower()
    state = agg.get_tool_cache_states()[0]
    assert state.stale_rejections == 1
    assert state.refreshes == 1
    assert state.tool_tags["run"] == "sha256:P2"


@pytest.mark.asyncio
async def test_accepted_stale_call_preserves_original_result_when_refresh_fails() -> None:
    original_result = CallToolResult(
        is_error=False,
        content=[TextContent(type="text", text="exact-payload")],
        meta={META_STALE_KEY: True, "custom": "keep"},
    )
    session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("ping", primitive_tag="sha256:P1")],
                ttl_ms=60_000,
            ),
            RuntimeError("refresh boom"),
        ],
        call_responses=[original_result],
    )
    agg = await _attach_fake_aggregator({"demo": session})

    prepared = agg.snapshot_prepared_tool_tags()["demo__ping"]
    returned = await agg.call_tool("demo__ping", {}, prepared_tags=prepared)

    assert len(session.call_calls) == 1
    assert returned is original_result
    assert returned.meta == {META_STALE_KEY: True, "custom": "keep"}
    assert len(session.list_calls) == 2
    assert session.list_calls[-1].get("cache_mode") == "refresh"
    state = agg.get_tool_cache_states()[0]
    assert state.stale_signals == 1
    assert state.invalidated


@pytest.mark.asyncio
@pytest.mark.parametrize("rejected", [False, True], ids=["accepted-stale", "mismatch"])
async def test_late_response_for_old_tag_does_not_refresh_newer_catalog(rejected: bool) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class SlowCall(_FakeSession):
        async def call_tool(self, **kwargs: Any) -> CallToolResult:
            started.set()
            await release.wait()
            return await super().call_tool(**kwargs)

    session = SlowCall(
        list_responses=[
            ListToolsResult(tools=[_make_tool("run", primitive_tag=tag)], ttl_ms=60_000)
            for tag in ("P1", "P2")
        ],
        call_responses=[
            MCPError(DEFINITION_TAG_MISMATCH, "Definition tag mismatch")
            if rejected
            else CallToolResult(content=[], meta={META_STALE_KEY: True})
        ],
    )
    agg = await _attach_fake_aggregator({"demo": session})
    prepared = agg.snapshot_prepared_tool_tags()["demo__run"]

    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        call = tasks.create_task(agg.call_tool("demo__run", {}, prepared_tags=prepared))
        await started.wait()
        assert (await agg.refresh_tool_cache("demo"))[0].ok
        release.set()

    assert call.result().is_error is rejected
    assert [request["meta"] for request in session.call_calls] == [{META_PRIMITIVE_TAG_KEY: "P1"}]
    _, current = await agg.list_tools_with_prepared_tags()
    assert current["demo__run"].primitive_tag == "P2"
    assert len(session.list_calls) == 2


@pytest.mark.asyncio
async def test_cache_modes_optimistic_ttl_and_bypass() -> None:
    session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("op", primitive_tag="sha256:P1")],
                ttl_ms=5_000,
            ),
            ListToolsResult(
                tools=[_make_tool("op", primitive_tag="sha256:P2")],
                ttl_ms=5_000,
            ),
            ListToolsResult(
                tools=[_make_tool("op", primitive_tag="sha256:P3")],
                ttl_ms=5_000,
            ),
        ],
        call_responses=[CallToolResult(content=[TextContent(type="text", text="ok")])],
    )
    agg = await _attach_fake_aggregator({"demo": session})
    assert len(session.list_calls) == 1
    await agg.set_tool_cache_mode("optimistic", "demo")
    state = agg.get_tool_cache_states()[0]
    assert state.mode == "optimistic"

    # Even optimistic mode may not extend a server's explicit lifetime.
    state.fetched_at = time.monotonic() - 10.0
    await agg.list_tools()
    assert len(session.list_calls) == 2
    assert session.list_calls[-1]["cache_mode"] == "refresh"
    assert agg.get_tool_cache_states()[0].tool_tags == {"op": "sha256:P2"}

    await agg.set_tool_cache_mode("ttl", "demo")
    await agg.list_tools()
    assert len(session.list_calls) == 2

    # Switch to bypass mode: every list_tools uses cache_mode="bypass", and calls STILL send tags
    await agg.set_tool_cache_mode("bypass", "demo")
    _, prepared = await agg.list_tools_with_prepared_tags()
    assert len(session.list_calls) == 3
    assert session.list_calls[-1].get("cache_mode") == "bypass"
    await agg.call_tool("demo__op", {}, prepared_tags=prepared["demo__op"])
    assert session.call_calls[-1]["meta"] == {META_PRIMITIVE_TAG_KEY: "sha256:P3"}

    # Switching OUT of bypass triggers cache_mode="refresh"
    await agg.set_tool_cache_mode("optimistic", "demo")
    assert len(session.list_calls) == 4
    assert session.list_calls[-1].get("cache_mode") == "refresh"


@pytest.mark.asyncio
async def test_detach_reattach_during_blocked_refresh_does_not_overwrite_replacement() -> None:
    """MUST FIX #2: generation fence blocks stale in-flight refresh from overwriting new attachment."""
    gate = asyncio.Event()
    started = asyncio.Event()

    class _BlockingSession(_FakeSession):
        async def list_tools(self, **kwargs: Any) -> ListToolsResult:
            if len(self.list_calls) == 1:
                self.list_calls.append(dict(kwargs))
                started.set()
                await gate.wait()
                return ListToolsResult(
                    tools=[_make_tool("old_tool", primitive_tag="sha256:P_OLD")],
                )
            return await super().list_tools(**kwargs)

    old_session = _BlockingSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("old_tool", primitive_tag="sha256:P1")],
            )
        ]
    )
    agg = await _attach_fake_aggregator({"demo": old_session})

    # Kick off refresh on generation 1 and wait until it is blocked in list_tools
    refresh_task = asyncio.create_task(agg._refresh_server_tools("demo", cache_mode="refresh"))
    await started.wait()

    # Detach and reattach "demo" with a replacement session (generation 2)
    await agg.detach_server("demo")
    new_session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("new_tool", primitive_tag="sha256:P_NEW")],
            )
        ]
    )
    cast("Any", agg._persistent_connection_manager).running_servers["demo"] = SimpleNamespace(
        client=new_session, is_healthy=lambda: True
    )
    await _discover_and_commit(agg, "demo")

    # Release the stale refresh from generation 1
    gate.set()
    refresh_result = await refresh_task
    assert refresh_result.ok is False

    # Replacement attachment catalog is intact
    state = agg.get_tool_cache_states()[0]
    assert state.tool_tags == {"new_tool": "sha256:P_NEW"}
    assert "demo__new_tool" in agg._namespaced_tool_map
    assert "demo__old_tool" not in agg._namespaced_tool_map


@pytest.mark.asyncio
async def test_detach_reattach_during_permission_approval_rejects_call() -> None:
    """MUST FIX #2: attachment generation change during permission wait rejects call safely."""
    session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("op", primitive_tag="sha256:P1")],
            ),
            ListToolsResult(
                tools=[_make_tool("op", primitive_tag="sha256:P2")],
            ),
        ]
    )
    agg = await _attach_fake_aggregator({"demo": session})

    class _ReattachingPermissionHandler:
        async def check_permission(
            self,
            tool_name: str,
            server_name: str,
            arguments: dict[str, Any] | None = None,
            tool_use_id: str | None = None,
        ) -> ToolPermissionResult:
            del tool_name, server_name, arguments, tool_use_id
            # Reattach while permission is pending -> bumps attachment_id
            await _discover_and_commit(agg, "demo")
            return ToolPermissionResult.allow()

    agg.set_permission_handler(cast("Any", _ReattachingPermissionHandler()))
    prepared = agg.snapshot_prepared_tool_tags()["demo__op"]
    result = await agg.call_tool("demo__op", {}, prepared_tags=prepared)

    assert result.is_error is True
    assert len(session.call_calls) == 0


@pytest.mark.asyncio
async def test_partial_listing_cannot_be_reused() -> None:
    partial_session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("p1", primitive_tag="sha256:P1")],
                next_cursor="cursor-2",
            )
        ]
    )
    agg_partial = await _attach_fake_aggregator({"partial": partial_session})
    assert agg_partial.get_tool_cache_states()[0].mode == "ttl"
    assert agg_partial.get_tool_cache_states()[0].is_partial is True

    # Partial pages must not start a new local TTL from an older SDK cache hit.
    with agg_partial.model_catalog_turn():
        await agg_partial.list_tools()
        await agg_partial.list_tools()
    assert [call["cache_mode"] for call in partial_session.list_calls] == ["refresh"] * 3


@pytest.mark.asyncio
async def test_bypass_fails_closed_until_successful_refresh() -> None:
    # Bypass mode propagates fetch failure and set_tool_cache_mode retains bypass on failed leave
    bypass_session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("b1", primitive_tag="sha256:P1")],
            ),
            RuntimeError("wire down"),
        ]
    )
    agg_bypass = await _attach_fake_aggregator({"b": bypass_session})
    await agg_bypass.set_tool_cache_mode("bypass", "b")
    with pytest.raises(RuntimeError, match="bypass mode"):
        await agg_bypass.list_tools()

    with pytest.raises(RuntimeError, match="leaving bypass mode"):
        await agg_bypass.set_tool_cache_mode("optimistic", "b")
    assert agg_bypass.get_tool_cache_states()[0].mode == "bypass"


@pytest.mark.asyncio
async def test_session_terminated_retry_preserves_definition_tag_mismatch() -> None:
    session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("op", primitive_tag="sha256:P1")],
            ),
            ListToolsResult(
                tools=[_make_tool("op", primitive_tag="sha256:P2")],
            ),
        ],
        call_responses=[
            ServerSessionTerminatedError("session expired"),
            MCPError(DEFINITION_TAG_MISMATCH, "Definition tag mismatch after reconnect"),
        ],
    )
    agg = await _attach_fake_aggregator({"demo": session})
    assert agg.context is not None and agg.context.server_registry is not None
    agg.context.server_registry.registry["demo"].reconnect_on_disconnect = True

    async def _reconnect_server(server_name: str, **kwargs: Any) -> SimpleNamespace:
        del server_name, kwargs
        return SimpleNamespace(
            client=session,
            negotiation=None,
            protocol_era="modern",
            supported_versions=(),
            _callback_runtime=SimpleNamespace(mark_subscription_ready=lambda: None),
        )

    cast("Any", agg._persistent_connection_manager).reconnect_server = _reconnect_server

    prepared = agg.snapshot_prepared_tool_tags()["demo__op"]
    result = await agg.call_tool("demo__op", {}, prepared_tags=prepared)
    assert [call["meta"][META_PRIMITIVE_TAG_KEY] for call in session.call_calls] == [
        "sha256:P1",
        "sha256:P1",
    ]
    assert result.is_error is True
    assert isinstance(result.content[0], TextContent)
    assert "refreshed" in result.content[0].text.lower()
    assert agg.get_tool_cache_states()[0].stale_rejections == 1
    assert agg.get_tool_cache_states()[0].tool_tags == {"op": "sha256:P2"}


@pytest.mark.asyncio
async def test_caller_supplied_tools_discovers_missing_tool_on_execution() -> None:
    session = _FakeSession(
        list_responses=[
            ListToolsResult(tools=[_make_tool("initial")]),
            ListToolsResult(tools=[_make_tool("ping")]),
        ],
    )
    agg = await _attach_fake_aggregator({"demo": session})
    await agg.set_tool_cache_mode("ttl", "demo")
    agent = McpAgent(config=AgentConfig("test"), context=agg.context)
    agent._aggregator = agg
    seen_tool_names: list[set[str]] = []

    class _InspectingLLM(PassthroughLLM):
        async def _apply_prompt_provider_specific(
            self,
            multipart_messages: list[PromptMessageExtended],
            request_params: Any = None,
            tools: list[Tool] | None = None,
            is_template: bool = False,
        ) -> PromptMessageExtended:
            del multipart_messages, request_params, is_template
            seen_tool_names.append({tool.name for tool in tools or []})
            if len(seen_tool_names) == 1:
                return PromptMessageExtended(
                    role="assistant",
                    tool_calls={
                        "ping": CallToolRequest(params=CallToolRequestParams(name="demo__ping")),
                    },
                    stop_reason=LlmStopReason.TOOL_USE,
                )
            return PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="done")],
                stop_reason=LlmStopReason.END_TURN,
            )

    agent._llm = _InspectingLLM()
    reply = await agent._generate_tool_turn_impl(
        [PromptMessageExtended(role="user", content=[TextContent(type="text", text="ping")])],
        tools=[_make_tool("demo__ping")],
    )

    assert reply.first_text() == "done"
    # Fixed tools never performed a model-side list: execution must still discover ping.
    assert "demo__ping" in seen_tool_names[0]
    assert "demo__ping" in seen_tool_names[1]
    assert len(session.list_calls) == 2
    assert session.list_calls[1].get("cache_mode") == "refresh"
    assert [call["name"] for call in session.call_calls] == ["ping"]


@pytest.mark.asyncio
@pytest.mark.parametrize("modern", [False, True], ids=["legacy", "subscription"])
async def test_model_joins_notification_refresh_without_mutating_snapshot(modern: bool) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class SlowRefresh(_FakeSession):
        async def list_tools(self, **kwargs: Any) -> ListToolsResult:
            if self.list_calls:
                started.set()
                await release.wait()
            return await super().list_tools(**kwargs)

    session = SlowRefresh(
        list_responses=[
            ListToolsResult(tools=[_make_tool("first", primitive_tag="v1")]),
            ListToolsResult(tools=[_make_tool("second", primitive_tag="v2")]),
        ]
    )
    agg = await _attach_fake_aggregator({"demo": session})
    agg.display = AsyncMock()
    with agg.model_catalog_turn():
        _, tags = await agg.list_tools_with_prepared_tags()
        assert tags["demo__first"].primitive_tag == "v1"
        assert len(session.list_calls) == 1

        # The next model step starts after invalidation but before the new list arrives.
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            if modern:
                tasks.create_task(agg.refresh_subscription_state("demo"))
            else:
                tasks.create_task(agg._handle_tool_list_changed("demo"))
            await started.wait()
            asyncio.get_running_loop().call_soon(release.set)
            _, changed = await agg.list_tools_with_prepared_tags()
        assert changed["demo__second"].primitive_tag == "v2"
        assert tags["demo__first"].primitive_tag == "v1"
        assert tags["demo__first"].attachment_id is not None
        assert changed["demo__second"].attachment_id == tags["demo__first"].attachment_id
        assert len(session.list_calls) == 2


@pytest.mark.asyncio
async def test_forwarded_catalog_and_tags_are_local_to_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forwarded = _FakeSession(list_responses=[ListToolsResult(tools=[])])
    public = _FakeSession(list_responses=[ListToolsResult(tools=[_make_tool("public")])])
    agg = await _attach_fake_aggregator({"private": forwarded, "common": public})
    config = agg._server_config("private")
    assert config is not None
    config.auth = MCPServerAuthSettings(forward="huggingface")
    await agg.refresh_tool_cache("private")

    async def list_private(**kwargs: Any) -> ListToolsResult:
        assert kwargs["cache_mode"] == "bypass"
        principal = request_bearer_token.get()
        return ListToolsResult(tools=[_make_tool(f"{principal}_only", primitive_tag=principal)])

    # Exercise the catalog independently of transport selection.
    monkeypatch.setattr(agg, "_should_use_request_scoped_connection", lambda _server: False)
    monkeypatch.setattr(forwarded, "list_tools", list_private)
    barrier = asyncio.Barrier(2)

    async def prepare(principal: str) -> None:
        request_bearer_token.set(principal)  # isolated by gather's child task
        with agg.model_catalog_turn():
            await agg.list_tools()
            await barrier.wait()
            result, tags = await agg.list_tools_with_prepared_tags(refresh=False)
            name = f"private__{principal}_only"
            assert {tool.name for tool in result.tools} == {name, "common__public"}
            assert tags[name].primitive_tag == principal
            assert agg.tool_catalog().namespaced_tool(name) is not None

    await asyncio.gather(prepare("alice"), prepare("bob"))
    result, tags = await agg.list_tools_with_prepared_tags(refresh=False)
    assert [tool.name for tool in result.tools] == ["common__public"]
    assert not tags


@pytest.mark.asyncio
async def test_replacement_during_listing_does_not_inherit_old_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = _FakeSession(list_responses=[ListToolsResult(tools=[_make_tool("old")])])
    new = _FakeSession(list_responses=[ListToolsResult(tools=[_make_tool("new")])])
    agg = await _attach_fake_aggregator({"demo": old})
    manager = cast("_FakeConnectionManager", agg._persistent_connection_manager)

    async def replace_client(**kwargs: Any) -> ListToolsResult:
        manager.running_servers["demo"] = SimpleNamespace(client=new, is_healthy=lambda: True)
        return ListToolsResult(tools=[_make_tool("old")])

    monkeypatch.setattr(old, "list_tools", replace_client)
    await agg.refresh_tool_cache("demo")
    assert (await agg.list_tools()).tools[0].name == "demo__new"
    assert len(new.list_calls) == 1


@pytest.mark.asyncio
async def test_temporary_clients_do_not_share_connection_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = ServerRegistry()
    registry.registry["demo"] = MCPServerSettings(name="demo", transport="stdio", command="echo")
    agg = MCPAggregator(
        server_names=["demo"],
        connection_persistence=False,
        context=Context(server_registry=registry),
    )
    agg.initialized = True
    names = iter(("first", "second"))

    @asynccontextmanager
    async def temporary_client(*args: Any, **kwargs: Any):
        async def list_tools(**kwargs: Any) -> ListToolsResult:
            return ListToolsResult(tools=[_make_tool(next(names))])

        yield SimpleNamespace(
            connection_token=object(),
            server_capabilities=ServerCapabilities.model_validate({"tools": {}}),
            list_tools=list_tools,
        )

    monkeypatch.setattr("fast_agent.mcp.mcp_aggregator.gen_client", temporary_client)
    await agg.attach_server(server_name="demo")
    assert (await agg.list_tools()).tools[0].name == "demo__second"


@pytest.mark.asyncio
@pytest.mark.parametrize("modern", [False, True], ids=["legacy", "subscription"])
async def test_failed_notification_queued_behind_manual_refresh_stays_invalid(modern: bool) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class SlowManualRefresh(_FakeSession):
        async def list_tools(self, **kwargs: Any) -> ListToolsResult:
            result = await super().list_tools(**kwargs)
            if len(self.list_calls) == 2:
                started.set()
                await release.wait()
            return result

    client = SlowManualRefresh(
        list_responses=[
            ListToolsResult(tools=[_make_tool("initial")]),
            ListToolsResult(tools=[_make_tool("obsolete")]),
            RuntimeError("notification fetch failed"),
            ListToolsResult(tools=[_make_tool("current")]),
        ]
    )
    agg = await _attach_fake_aggregator({"demo": client})
    agg.display = AsyncMock()
    async with asyncio.timeout(5):
        manual = asyncio.create_task(agg.refresh_tool_cache("demo"))
        await started.wait()
        # The notification invalidates synchronously before waiting for the lock.
        asyncio.get_running_loop().call_soon(release.set)
        if modern:
            with pytest.raises(RuntimeError, match="notification fetch failed"):
                await agg.refresh_subscription_state("demo")
        else:
            await agg._handle_tool_list_changed("demo")
        assert (await manual)[0].ok

    assert (await agg.list_tools()).tools[0].name == "demo__current"
    assert (await agg.list_tools()).tools[0].name == "demo__current"
    assert len(client.list_calls) == 4


@pytest.mark.asyncio
async def test_connection_negotiation_invalidates_catalog() -> None:
    session = _FakeSession(
        list_responses=[
            ListToolsResult(tools=[_make_tool("before")]),
            ListToolsResult(tools=[_make_tool("after_negotiation")]),
        ]
    )
    agg = await _attach_fake_aggregator({"demo": session})
    with agg.model_catalog_turn():
        assert (await agg.list_tools()).tools[0].name == "demo__before"
        assert len(session.list_calls) == 1
        await agg._record_connection_negotiation(
            "demo", cast("Any", SimpleNamespace(negotiation="adopt"))
        )
        assert (await agg.list_tools()).tools[0].name == "demo__after_negotiation"
        assert len(session.list_calls) == 2


@pytest.mark.asyncio
async def test_failed_subscription_refresh_invalidates_catalog() -> None:
    session = _FakeSession(
        list_responses=[
            ListToolsResult(tools=[_make_tool("before")], ttl_ms=60_000),
            RuntimeError("transient failure"),
            ListToolsResult(tools=[_make_tool("after")], ttl_ms=60_000),
        ]
    )
    agg = await _attach_fake_aggregator({"demo": session})
    with agg.model_catalog_turn():
        await agg.list_tools()
        with pytest.raises(RuntimeError, match="transient failure"):
            await agg.refresh_subscription_state("demo")
        assert (await agg.list_tools()).tools[0].name == "demo__after"


@pytest.mark.asyncio
async def test_expired_ttl_refreshes_even_mid_turn_with_the_same_tag() -> None:
    session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("ping", primitive_tag="opaque")],
                ttl_ms=60_000,
            )
        ]
    )
    agg = await _attach_fake_aggregator({"demo": session})
    with agg.model_catalog_turn():
        await agg.list_tools()
        original = agg.get_tool_cache_states()[0]
        assert original.fetched_at is not None
        received_at = original.fetched_at
        await agg.list_tools()
        assert agg.get_tool_cache_states()[0].fetched_at == received_at
        original.fetched_at -= 61
        await agg.list_tools()
        await agg.list_tools()
        assert len(session.list_calls) == 2
        assert session.list_calls[-1]["cache_mode"] == "refresh"
        current = agg.get_tool_cache_states()[0]
        assert current.expires_at is not None and current.expires_at > time.monotonic()


@pytest.mark.asyncio
async def test_agents_as_tools_agent_exposes_child_tools_on_initial_and_followup_turns() -> None:
    """Round 3 #1: AgentsAsToolsAgent includes child tools on initial AND follow-up turns."""
    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.agents.workflow.agents_as_tools_agent import AgentsAsToolsAgent

    session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("ping", primitive_tag="sha256:P1")],
                ttl_ms=60_000,
            )
        ],
        call_responses=[CallToolResult(content=[TextContent(type="text", text="pong")])],
    )
    agg = await _attach_fake_aggregator({"demo": session})

    child = LlmAgent(config=AgentConfig("kid", instruction="Helper child"))
    parent = AgentsAsToolsAgent(
        config=AgentConfig("parent"),
        agents=[child],
        context=agg.context,
    )
    parent._aggregator = agg

    seen_tool_names_per_turn: list[set[str]] = []

    class _InspectingLLM(PassthroughLLM):
        async def _apply_prompt_provider_specific(
            self,
            multipart_messages: list[PromptMessageExtended],
            request_params: Any = None,
            tools: list[Tool] | None = None,
            is_template: bool = False,
        ) -> PromptMessageExtended:
            del multipart_messages, request_params, is_template
            names = {t.name for t in (tools or [])}
            seen_tool_names_per_turn.append(names)
            if len(seen_tool_names_per_turn) == 1:
                return PromptMessageExtended(
                    role="assistant",
                    content=[TextContent(type="text", text="pinging")],
                    tool_calls={
                        "tc-1": CallToolRequest(
                            params=CallToolRequestParams(name="demo__ping", arguments={})
                        )
                    },
                    stop_reason=LlmStopReason.TOOL_USE,
                )
            return PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="all done")],
                stop_reason=LlmStopReason.END_TURN,
            )

    parent._llm = _InspectingLLM()
    reply = await parent.generate("hi")
    assert reply.first_text() == "all done"
    assert len(seen_tool_names_per_turn) == 2
    assert "agent__kid" in seen_tool_names_per_turn[0]
    assert "agent__kid" in seen_tool_names_per_turn[1]
    assert session.call_calls[0]["meta"] == {META_PRIMITIVE_TAG_KEY: "sha256:P1"}


@pytest.mark.asyncio
async def test_attachment_swap_inside_on_tool_start_aborts_before_send() -> None:
    """Round 3 #3: swapping attachment inside on_tool_start returns error with 0 wire calls."""
    old_session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("op", primitive_tag="sha256:P1")],
            )
        ]
    )
    new_session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("op", primitive_tag="sha256:P2")],
            )
        ]
    )
    agg = await _attach_fake_aggregator({"demo": old_session})

    class _SwappingToolHandler:
        async def on_tool_start(
            self,
            tool_name: str,
            server_name: str,
            arguments: dict[str, Any] | None = None,
            tool_use_id: str | None = None,
        ) -> str:
            del tool_name, server_name, arguments, tool_use_id
            await agg.detach_server("demo")
            cast("Any", agg._persistent_connection_manager).running_servers["demo"] = (
                SimpleNamespace(client=new_session, is_healthy=lambda: True)
            )
            await _discover_and_commit(agg, "demo")
            return "tc-swap"

        async def on_tool_progress(
            self,
            tool_call_id: str,
            progress: float,
            total: float | None = None,
            message: str | None = None,
        ) -> None:
            del tool_call_id, progress, total, message

        async def on_tool_complete(
            self,
            tool_call_id: str,
            success: bool,
            content: Any = None,
            error: str | None = None,
        ) -> None:
            del tool_call_id, success, content, error

        async def on_tool_permission_denied(
            self,
            tool_name: str,
            server_name: str,
            tool_use_id: str | None,
            error: str | None = None,
        ) -> None:
            del tool_name, server_name, tool_use_id, error

        async def get_tool_call_id_for_tool_use(self, tool_use_id: str) -> str | None:
            del tool_use_id
            return None

    agg.set_tool_execution_handler(cast("Any", _SwappingToolHandler()))
    prepared = agg.snapshot_prepared_tool_tags()["demo__op"]
    result = await agg.call_tool("demo__op", {}, prepared_tags=prepared)

    assert result.is_error is True
    assert len(old_session.call_calls) == 0
    assert len(new_session.call_calls) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["turn", "connection"])
async def test_zero_ttl_reuse_honors_mid_turn_refresh_and_invalidation(
    policy: Literal["turn", "connection"],
) -> None:
    names = ["attached"]
    if policy == "turn":
        names.append("configured")
    names.extend(["initial", "manual", "notified", "reconnected"])
    session = _FakeSession(
        list_responses=[ListToolsResult(tools=[_make_tool(name)], ttl_ms=0) for name in names]
    )
    agg = await _attach_fake_aggregator({"demo": session})
    config = agg._server_config("demo")
    assert config is not None
    config.zero_ttl_policy = policy
    await agg.refresh_tool_cache("demo")

    async def current() -> str:
        return (await agg.list_tools()).tools[0].name

    with agg.model_catalog_turn():
        assert await current() == "demo__initial"
        assert await current() == "demo__initial"
        await agg.refresh_tool_cache("demo")
        assert await current() == "demo__manual"
        await agg.refresh_subscription_state("demo")
        assert await current() == "demo__notified"
        await agg._record_connection_negotiation(
            "demo", cast("Any", SimpleNamespace(negotiation="adopt"))
        )
        assert await current() == "demo__reconnected"
        assert len(session.list_calls) == len(names)


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["turn", "connection"])
@pytest.mark.parametrize("reason", ["partial", "forward", "bypass"])
async def test_zero_ttl_reuse_excludes_incomplete_forwarded_and_bypassed_catalogs(
    policy: Literal["turn", "connection"],
    reason: str,
) -> None:
    session = _FakeSession(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("first")],
                ttl_ms=0,
                next_cursor="next" if reason == "partial" else None,
            )
        ]
    )
    agg = await _attach_fake_aggregator({"demo": session})
    config = agg._server_config("demo")
    assert config is not None
    config.zero_ttl_policy = policy
    if reason == "bypass":
        await agg.set_tool_cache_mode("bypass", "demo")
    if reason == "forward":
        config.auth = MCPServerAuthSettings(forward="huggingface")
    await agg.refresh_tool_cache("demo")
    session.list_calls.clear()
    with agg.model_catalog_turn():
        await agg.list_tools()
        await agg.list_tools()
        assert len(session.list_calls) == 2
        assert agg.get_tool_cache_states()[0].policy_label == "every step"
