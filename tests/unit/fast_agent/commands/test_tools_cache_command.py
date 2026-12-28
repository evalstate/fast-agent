from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
from rich.text import Text

from fast_agent.commands.context import (
    CommandContext,
    NonInteractiveCommandIOBase,
    StaticAgentProvider,
)
from fast_agent.commands.handlers.mcp_runtime import handle_mcp_list
from fast_agent.commands.handlers.tools import (
    ToolsCacheQuery,
    handle_list_tools,
    parse_tools_query,
    render_tool_cache_refresh,
    render_tool_cache_status,
)
from fast_agent.commands.harness import execute_harness_command
from fast_agent.commands.payload_routes import dispatch_standard_command_payload
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.mcp.definition_tags import (
    ServerToolCacheMode,
    ServerToolCacheState,
    ToolCacheRefreshResult,
)
from fast_agent.ui.prompt.parser import parse_special_input

if TYPE_CHECKING:
    from fast_agent.interfaces import AgentProtocol


def test_parse_tools_cache_queries() -> None:
    assert parse_tools_query("cache") == ToolsCacheQuery(subaction="status")
    assert parse_tools_query("cache status") == ToolsCacheQuery(subaction="status")
    assert parse_tools_query("cache refresh") == ToolsCacheQuery(subaction="refresh")
    assert parse_tools_query("cache refresh github") == ToolsCacheQuery(
        subaction="refresh", server_name="github"
    )
    assert parse_tools_query("cache mode bypass") == ToolsCacheQuery(
        subaction="mode", mode="bypass", server_name=None
    )
    assert parse_tools_query("cache mode ttl github") == ToolsCacheQuery(
        subaction="mode", mode="ttl", server_name="github"
    )

    for invalid in (
        "cache bogus",
        "cache status extra",
        "cache refresh a b",
        "cache mode",
        "cache mode invalid",
        "cache mode ttl a b",
    ):
        with pytest.raises(ValueError):
            parse_tools_query(invalid)


def test_render_tool_cache_status_and_refresh() -> None:
    now = 1000.0
    states = [
        ServerToolCacheState(
            server_name="github",
            mode="optimistic",
            mode_explicit=True,
            tool_tags={"search": "sha256:1111222233334444"},
            ttl_ms=60_000,
            cache_scope="session",
            fetched_at=now - 2.5,
            tool_count=2,
            tagged_calls=4,
            stale_rejections=1,
            stale_signals=2,
            refreshes=3,
            model_reuses=5,
            last_decision="Reused catalog within TTL",
        )
    ]
    status_text = render_tool_cache_status(states, now=now)
    assert isinstance(status_text, Text)
    plain = status_text.plain
    assert "github" in plain
    assert "mode: optimistic (manual)" in plain
    assert "tool tags: 1/2" in plain
    assert "policy: TTL" in plain
    assert "age: 2.5s" in plain
    assert "60000ms (expires in 57.5s)" in plain
    assert "model reuses: 5" in plain
    assert "last model decision: Reused catalog within TTL" in plain
    assert "60000ms (expired)" in render_tool_cache_status(states, now=now + 60).plain
    assert "session" in plain
    assert "tagged calls=4" in plain
    assert "rejections=1" in plain
    assert "stale signals=2" in plain
    assert "refreshes=3" in plain

    refresh_text = render_tool_cache_refresh(
        [
            ToolCacheRefreshResult(
                server_name="github",
                ok=True,
                tool_count=5,
            ),
            ToolCacheRefreshResult(
                server_name="docs",
                ok=True,
                tool_count=1,
            ),
            ToolCacheRefreshResult(
                server_name="broken",
                ok=False,
                tool_count=0,
                error="timeout",
            ),
        ]
    ).plain
    assert "github: refreshed (5 tools)" in refresh_text
    assert "docs: refreshed (1 tool)" in refresh_text
    assert "broken: error (timeout)" in refresh_text


def test_render_tool_cache_status_distinguishes_zero_ttl_from_an_expired_timer() -> None:
    state = ServerToolCacheState(server_name="demo", ttl_ms=0, fetched_at=1000.0)
    report = render_tool_cache_status([state], now=1001.0).plain
    assert "policy: per connection" in report
    assert "ttlMs: 0ms" in report
    assert "expired" not in report


class _StubAggregator:
    def __init__(self, states: list[ServerToolCacheState]) -> None:
        self._states = {s.server_name: s for s in states}
        self._persisted = set(self._states)

    def get_tool_cache_states(self) -> list[ServerToolCacheState]:
        return list(self._states.values())

    async def set_tool_cache_mode(
        self,
        mode: ServerToolCacheMode,
        server_name: str | None = None,
    ) -> list[ServerToolCacheState]:
        targets = [server_name] if server_name else list(self._states.keys())
        updated = []
        for name in targets:
            if name not in self._states:
                raise ValueError(f"MCP server '{name}' is not attached.")
            self._states[name].mode = mode
            self._states[name].mode_explicit = True
            updated.append(self._states[name])
        return updated

    async def refresh_tool_cache(
        self,
        server_name: str | None = None,
    ) -> list[ToolCacheRefreshResult]:
        targets = [server_name] if server_name else list(self._states.keys())
        results = []
        for name in targets:
            if name not in self._states:
                raise ValueError(f"MCP server '{name}' is not attached.")
            results.append(
                ToolCacheRefreshResult(
                    server_name=name,
                    ok=True,
                    tool_count=self._states[name].tool_count,
                )
            )
        return results

    async def clear_tool_cache(
        self,
        server_name: str | None = None,
    ) -> list[str]:
        targets = [server_name] if server_name else list(self._states.keys())
        cleared: list[str] = []
        for name in targets:
            if name not in self._states:
                raise ValueError(f"MCP server '{name}' is not attached.")
            if name in self._persisted:
                self._persisted.remove(name)
                cleared.append(name)
        return cleared


class _StubAgent:
    name = "main"
    context = None

    def __init__(self, aggregator: _StubAggregator) -> None:
        self._aggregator = aggregator
        self.agent_registry: dict[str, Any] = {}

    @property
    def aggregator(self) -> _StubAggregator:
        return self._aggregator

    async def list_tools(self) -> Any:
        raise NotImplementedError


class _DummyIO(NonInteractiveCommandIOBase):
    async def emit(self, message: Any) -> None:
        del message


class _StubMcpManager:
    def __init__(self, attached: list[str], agent: _StubAgent) -> None:
        self._attached = attached
        self._agent_obj = agent

    def _agent(self, agent_name: str) -> _StubAgent:
        del agent_name
        return self._agent_obj

    async def attach_mcp_server(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def detach_mcp_server(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def list_attached_mcp_servers(self, agent_name: str) -> list[str]:
        del agent_name
        return list(self._attached)

    async def list_configured_detached_mcp_servers(self, agent_name: str) -> list[str]:
        del agent_name
        return []


@pytest.mark.asyncio
async def test_handle_list_tools_cache_actions_and_mcp_list_hint() -> None:
    state = ServerToolCacheState(
        server_name="github",
        tool_tags={"search": "v1"},
        tool_count=3,
    )
    agg = _StubAggregator([state])
    agent = _StubAgent(agg)
    ctx = CommandContext(
        agent_provider=StaticAgentProvider({"main": cast("AgentProtocol", agent)}),
        current_agent_name="main",
        io=_DummyIO(),
    )

    status_outcome = await handle_list_tools(ctx, agent_name="main", argument="cache status")
    assert "tool tags: 1/3" in str(status_outcome.messages[0].text)

    mode_outcome = await handle_list_tools(
        ctx, agent_name="main", argument="cache mode bypass github"
    )
    assert "bypass" in str(mode_outcome.messages[0].text)
    assert state.mode == "bypass"

    refresh_outcome = await handle_list_tools(
        ctx, agent_name="main", argument="cache refresh github"
    )
    assert "github: refreshed (3 tools)" in str(refresh_outcome.messages[0].text)

    manager = _StubMcpManager(["github"], agent)
    mcp_outcome = await handle_mcp_list(ctx, manager=manager, agent_name="main")
    texts = [str(m.text) for m in mcp_outcome.messages]
    assert any("Use /tools cache to inspect or refresh tool list caches." in t for t in texts)

    state.tool_tags.clear()
    mcp_outcome_untagged = await handle_mcp_list(ctx, manager=manager, agent_name="main")
    texts_untagged = [str(m.text) for m in mcp_outcome_untagged.messages]
    assert not any("/tools cache" in t for t in texts_untagged)


@pytest.mark.asyncio
async def test_execute_harness_command_tools_cache_status() -> None:
    state = ServerToolCacheState(
        server_name="github",
        tool_count=2,
    )
    agg = _StubAggregator([state])
    agent = _StubAgent(agg)

    rendered = await execute_harness_command(cast("Any", agent), "/tools cache status")
    assert "github" in rendered
    assert "mode: ttl" in rendered
    assert "tool tags: 0/2" in rendered

    mcp_rendered = await execute_harness_command(cast("Any", agent), "/mcp cache")
    assert mcp_rendered.split("\n\n", 1)[1] == rendered.split("\n\n", 1)[1]
    assert "/tools cache refresh|clear|mode" in mcp_rendered
    with pytest.raises(AgentConfigError, match="Invalid /mcp cache arguments"):
        await execute_harness_command(cast("Any", agent), "/mcp cache clear github extra")

    await execute_harness_command(cast("Any", agent), "/mcp cache mode bypass github")
    assert state.mode == "bypass"
    refreshed = await execute_harness_command(cast("Any", agent), "/mcp cache refresh github")
    assert "github: refreshed (2 tools)" in refreshed

    cleared_rendered = await execute_harness_command(cast("Any", agent), "/mcp cache clear github")
    assert "Cleared persisted tool cache for: github." in cleared_rendered
    assert "Active catalog unchanged." in cleared_rendered
    repeated = await execute_harness_command(cast("Any", agent), "/mcp cache clear github")
    assert "No persisted tool cache entries to clear." in repeated
    assert "Cleared" not in repeated


def test_parse_tools_cache_clear() -> None:
    assert parse_tools_query("cache clear") == ToolsCacheQuery(subaction="clear")
    assert parse_tools_query("cache clear github") == ToolsCacheQuery(
        subaction="clear",
        server_name="github",
    )


def test_render_tool_cache_status_shows_hydrated_last_event() -> None:
    state = ServerToolCacheState(
        server_name="demo",
        last_event="hydrated",
    )
    rendered = render_tool_cache_status([state]).plain
    assert "last: hydrated" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["mcp", "tools"])
async def test_cache_aliases_preserve_quoted_target_and_reject_empty_target(command: str) -> None:
    target = ServerToolCacheState(server_name="Docs Team")
    other = ServerToolCacheState(server_name="other")
    agent = cast("Any", _StubAgent(_StubAggregator([target, other])))
    with pytest.raises(AgentConfigError):
        await execute_harness_command(agent, f'/{command} cache clear ""')
    result = await execute_harness_command(agent, f'/{command} cache clear "Docs Team"')
    assert "Cleared persisted tool cache for: Docs Team." in result
    remaining = await execute_harness_command(agent, f"/{command} cache clear")
    assert "Cleared persisted tool cache for: other." in remaining


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["mcp", "tools"])
async def test_standard_cache_dispatch_changes_only_requested_server(command: str) -> None:
    target = ServerToolCacheState(server_name="Docs Team")
    other = ServerToolCacheState(server_name="other")
    agent = _StubAgent(_StubAggregator([target, other]))
    provider = StaticAgentProvider({"main": cast("AgentProtocol", agent)})
    ctx = CommandContext(agent_provider=provider, current_agent_name="main", io=_DummyIO())
    payload = parse_special_input(f'/{command} cache mode bypass "Docs Team"')
    assert not isinstance(payload, str)
    outcome = await dispatch_standard_command_payload(
        payload, context=ctx, prompt_provider=provider, current_agent="main"
    )
    assert outcome and outcome.handled
    assert target.mode == "bypass" and other.mode == "ttl"
