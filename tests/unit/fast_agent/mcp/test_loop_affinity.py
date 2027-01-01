"""Tests for MCP event-loop affinity guards and non-refreshing cached tool reads."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from mcp_types import Tool

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.workflow.agents_as_tools_agent import AgentsAsToolsAgent
from fast_agent.config import MCPServerSettings
from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
from fast_agent.mcp.definition_tags import ServerToolCacheState
from fast_agent.mcp.mcp_aggregator import MCPAggregator, NamespacedTool
from fast_agent.mcp.mcp_connection_manager import MCPConnectionManager
from fast_agent.tools.tool_surface import resolve_tool_surface
from fast_agent.utils.async_utils import run_coroutine, run_in_thread
from tests.support.mcp_lifecycle import seed_attachment

if TYPE_CHECKING:
    from fast_agent.interfaces import FastAgentLLMProtocol
    from fast_agent.mcp_server_registry import ServerRegistry


def _run_on_foreign_loop(coro_factory):
    return run_in_thread(lambda: run_coroutine(coro_factory()))


@pytest.mark.asyncio
async def test_connection_manager_rejects_cross_loop_lifecycle_calls() -> None:
    manager = MCPConnectionManager(cast("ServerRegistry", object()))
    await manager.__aenter__()
    try:
        callbacks = MCPClientCallbackRuntime(
            server_name="demo",
            server_config=MCPServerSettings(name="demo"),
        )
        with pytest.raises(RuntimeError, match="different event loop"):
            await _run_on_foreign_loop(
                lambda: manager.get_server("demo", callback_runtime=callbacks)
            )
        with pytest.raises(RuntimeError, match="different event loop"):
            await _run_on_foreign_loop(
                lambda: manager.launch_server("demo", callback_runtime=callbacks)
            )
        with pytest.raises(RuntimeError, match="different event loop"):
            await _run_on_foreign_loop(lambda: manager.disconnect_server("demo"))
        with pytest.raises(RuntimeError, match="different event loop"):
            await _run_on_foreign_loop(lambda: manager.disconnect_all())
        with pytest.raises(RuntimeError, match="different event loop"):
            await _run_on_foreign_loop(lambda: manager.__aexit__(None, None, None))
    finally:
        await manager.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_connection_manager_clears_owner_loop_when_aexit_raises() -> None:
    manager = MCPConnectionManager(cast("ServerRegistry", object()))

    async def fail_inside_context() -> None:
        async with manager:
            raise ValueError("boom")

    with pytest.raises(ExceptionGroup):
        await fail_inside_context()

    assert manager._owner_loop is None

    async def reenter_on_new_loop() -> None:
        async with manager:
            pass

    await _run_on_foreign_loop(reenter_on_new_loop)


@pytest.mark.asyncio
async def test_aggregator_rejects_cross_loop_calls() -> None:
    aggregator = MCPAggregator(server_names=[], connection_persistence=False)
    await aggregator.load_servers()

    with pytest.raises(RuntimeError, match="different event loop"):
        await _run_on_foreign_loop(lambda: aggregator.list_tools_with_prepared_tags())
    with pytest.raises(RuntimeError, match="different event loop"):
        await _run_on_foreign_loop(
            lambda: aggregator._execute_on_server(
                server_name="demo",
                operation_type="tools/list",
                operation_name="",
                method_name="list_tools",
            )
        )
    with pytest.raises(RuntimeError, match="different event loop"):
        await _run_on_foreign_loop(lambda: aggregator.attach_server(server_name="demo"))
    with pytest.raises(RuntimeError, match="different event loop"):
        await _run_on_foreign_loop(lambda: aggregator.detach_server("demo"))
    with pytest.raises(RuntimeError, match="different event loop"):
        await _run_on_foreign_loop(lambda: aggregator.close())

    await aggregator.close()


@pytest.mark.asyncio
async def test_aggregator_cached_list_tools_skips_load_and_refresh() -> None:
    aggregator = MCPAggregator(server_names=["demo"], connection_persistence=False)
    load_calls = 0
    refresh_calls = 0

    async def fail_load(*, force_connect: bool = False) -> None:
        nonlocal load_calls
        load_calls += 1
        raise AssertionError("load_servers must not run on refresh=False")

    async def fail_refresh(*args, **kwargs):
        nonlocal refresh_calls
        refresh_calls += 1
        raise AssertionError("_refresh_server_tools must not run on refresh=False")

    aggregator.load_servers = fail_load  # type: ignore[method-assign]
    aggregator._refresh_server_tools = fail_refresh  # type: ignore[method-assign]

    # Cold aggregator: no load_servers call, returns empty list.
    cold_result, _ = await aggregator.list_tools_with_prepared_tags(refresh=False)
    assert cold_result.tools == []
    assert load_calls == 0

    # Attached bypass/partial server (even with initialized=False): returns cached tools without refresh.
    tool = Tool(name="hf_jobs", description="Run jobs", input_schema={"type": "object"})
    seed_attachment(aggregator, "demo")
    aggregator._server_cache_states["demo"] = ServerToolCacheState(
        server_name="demo",
        mode="bypass",
        is_partial=True,
    )
    aggregator._namespaced_tool_map["demo__hf_jobs"] = NamespacedTool(
        tool=tool,
        server_name="demo",
        namespaced_tool_name="demo__hf_jobs",
    )

    cached_result, _ = await aggregator.list_tools_with_prepared_tags(refresh=False)
    assert [item.name for item in cached_result.tools] == ["demo__hf_jobs"]
    assert load_calls == 0
    assert refresh_calls == 0


@pytest.mark.asyncio
async def test_agents_as_tools_cached_tool_surface_matches_live_child_tools() -> None:
    child = McpAgent(config=AgentConfig(name="helper", instruction="Help with tasks"))
    parent = AgentsAsToolsAgent(
        config=AgentConfig(name="coordinator", instruction="Coordinate"),
        agents=[child],
    )
    parent._aggregator.initialized = True

    live_surface = await resolve_tool_surface(parent, refresh=True)
    cached_surface = await resolve_tool_surface(parent, refresh=False)

    assert [st.tool.name for st in cached_surface.tools] == [
        st.tool.name for st in live_surface.tools
    ]
    assert any("helper" in st.tool.name for st in cached_surface.tools)


@pytest.mark.asyncio
async def test_warm_prompt_cache_uses_cached_tools_without_mcp_refresh() -> None:
    from mcp_types import TextContent

    from fast_agent.llm.provider_types import Provider
    from fast_agent.llm.usage_tracking import (
        CompletionTokenUsage,
        PromptTokenUsage,
        TurnUsage,
        UsageSchema,
    )
    from fast_agent.types import PromptMessageExtended, RequestParams

    agent = McpAgent(config=AgentConfig(name="warmer_agent", servers=["demo"]))
    refresh_calls = 0

    async def fail_refresh(*args, **kwargs):
        nonlocal refresh_calls
        refresh_calls += 1
        raise AssertionError("warm_prompt_cache must not refresh MCP tools")

    agent._aggregator._refresh_server_tools = fail_refresh  # type: ignore[method-assign]
    tool = Tool(name="hf_jobs", description="Run jobs", input_schema={"type": "object"})
    seed_attachment(agent._aggregator, "demo")
    agent._aggregator._server_cache_states["demo"] = ServerToolCacheState(
        server_name="demo",
        mode="bypass",
        is_partial=True,
    )
    agent._aggregator._namespaced_tool_map["demo__hf_jobs"] = NamespacedTool(
        tool=tool,
        server_name="demo",
        namespaced_tool_name="demo__hf_jobs",
    )

    seen_tools: list[str] = []

    class _WarmLlm:
        provider = Provider.ANTHROPIC

        def get_request_params(self, params: RequestParams | None = None) -> RequestParams:
            return params or RequestParams()

        async def warm_cache(
            self,
            messages: list[PromptMessageExtended],
            request_params: RequestParams | None = None,
            tools: list[Tool] | None = None,
        ) -> TurnUsage:
            seen_tools.extend(item.name for item in (tools or []))
            return TurnUsage(
                provider=Provider.ANTHROPIC,
                usage_schema=UsageSchema.OPENAI_CHAT,
                model="test-model",
                prompt=PromptTokenUsage(total=100, cache_read=100),
                completion=CompletionTokenUsage(total=0),
            )

    agent._llm = cast("FastAgentLLMProtocol", _WarmLlm())
    agent._message_history = [
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="hi")]),
        PromptMessageExtended(role="assistant", content=[TextContent(type="text", text="hello")]),
    ]

    await agent.warm_prompt_cache()

    assert refresh_calls == 0
    assert seen_tools == ["demo__hf_jobs"]
