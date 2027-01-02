"""F4 reflects local runtime state, including during a turn."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from fast_agent.mcp.aggregator_status import ServerStatus
from fast_agent.ptc.store import SandboxStore
from fast_agent.ui.live.background_monitor import idle_cache_and_wake_status_pump
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_inspector_lines

if TYPE_CHECKING:
    from mcp_types import CallToolResult


class _LocalStatuses:
    def __init__(self, *statuses: ServerStatus) -> None:
        self.statuses = {status.server_name: status for status in statuses}
        self.sampled = asyncio.Event()

    def cached_server_status(self) -> dict[str, ServerStatus]:
        self.sampled.set()
        return self.statuses.copy()


@pytest.mark.asyncio
async def test_f4_uses_current_agent_status_and_sandbox_store() -> None:
    sandbox = SandboxStore()
    await sandbox.functions()["store"](key="table", value="does not render")
    for i in range(10):
        await sandbox.functions()["store"](key=f"saved-{i}", value=i)
    local = _LocalStatuses(
        ServerStatus(
            server_name="search",
            transport="http",
            is_connected=False,
            tools_count=13,
            call_counts={"tools/call": 2, "tools/list": 1, "ping": 3},
        ),
        ServerStatus(server_name="docs", transport="stdio"),
    )
    provider = SimpleNamespace(
        agents={
            "first": SimpleNamespace(ptc_enabled=True, ptc_store=sandbox, aggregator=local),
            "second": SimpleNamespace(ptc_enabled=False),
        }
    )
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.sync_world_from_provider(provider, "first")

    lines = render_inspector_lines(store, cols=42, tab="mcp", no_color=True)
    content = "\n".join(line.plain for line in lines)
    assert "search · disconnected · http" in content
    assert "13 tools · 2 tool calls · 6 ops" in content
    assert "docs · on-demand · stdio" in content
    assert "tools unknown · 0 tool calls · 0 ops" in content
    assert "ptc: enabled · stored(): table" in content
    assert "saved-9" in content
    assert "does not render" not in content

    local.statuses.pop("search")
    sandbox.clear()
    reducer.sync_world_from_provider(provider, "first")
    assert set(store.world.mcp_servers) == {"docs"}
    assert store.world.ptc_enabled
    assert store.world.sandbox_stored_keys == []

    await sandbox.functions()["store"](key="first-only", value=1)
    reducer.sync_world_from_provider(provider, "first")
    reducer.set_active_agent("second")
    assert not store.world.mcp_servers
    assert not store.world.ptc_enabled
    assert not store.world.sandbox_stored_keys

    reducer.sync_world_from_provider(provider, "first")
    reducer.sync_world_from_provider(provider, "missing")
    assert not store.world.mcp_servers
    assert not store.world.ptc_enabled
    assert not store.world.sandbox_stored_keys


@pytest.mark.asyncio
async def test_f4_refreshes_without_waiting_for_turn_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HC_TERMINAL_ID", raising=False)
    server = ServerStatus(server_name="source", transport="http", is_connected=True, tools_count=5)
    local = _LocalStatuses(server)
    sandbox = SandboxStore()
    agent = SimpleNamespace(aggregator=local, ptc_enabled=True, ptc_store=sandbox)
    provider = SimpleNamespace(agents={"agent": agent})
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.sync_world_from_provider(provider, "agent")
    turn = reducer.begin_turn("find data", agent_name="agent")
    store.inspector_open = True
    store.inspector_tab = "mcp"
    local.sampled.clear()

    pump = asyncio.create_task(
        idle_cache_and_wake_status_pump(
            prompt_provider=provider,
            reducer=reducer,
            get_agent_name=lambda: "agent",
            is_idle=lambda: False,
        )
    )
    refreshed = asyncio.Event()
    unsubscribe = store.subscribe(lambda _version: refreshed.set())
    try:
        await asyncio.wait_for(local.sampled.wait(), timeout=2)
        assert not refreshed.is_set()  # An unchanged snapshot is not a redraw.
        server.call_counts = {"tools/call": 1, "tools/list": 1}
        server.is_connected = False
        await sandbox.functions()["store"](key="checkpoint", value=[1, 2])
        await asyncio.wait_for(refreshed.wait(), timeout=2)
        assert store.active_turn is turn
        assert store.world.mcp_servers["source"].tool_call_count == 1
        assert store.world.mcp_servers["source"].operation_count == 2
        assert store.world.mcp_servers["source"].state == "disconnected"
        assert store.world.sandbox_stored_keys == ["checkpoint"]
        lines = render_inspector_lines(store, cols=42, tab="mcp", no_color=True)
        assert "5 tools · 1 tool call · 2 ops" in "\n".join(line.plain for line in lines)
        store.inspector_open = False
        refreshed.clear()
        server.is_connected = True
        await asyncio.wait_for(refreshed.wait(), timeout=3)
        assert store.world.mcp_servers["source"].state == "connected"
    finally:
        unsubscribe()
        pump.cancel()
        with suppress(asyncio.CancelledError):
            await pump


@pytest.mark.asyncio
async def test_f4_shows_redacted_helper_activity_even_when_keys_do_not_change() -> None:

    from fast_agent.config import ProgrammaticToolCallingSettings
    from fast_agent.ptc import ProgrammaticToolRuntime

    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    runtime.model_tools([])
    agent = SimpleNamespace(ptc_enabled=True, ptc_store=runtime.store)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.set_active_agent("first")

    async def no_tools(*_args: object) -> CallToolResult:
        pytest.fail("inspecting a helper must not call tools")

    def view(width: int) -> str:
        lines = render_inspector_lines(store, cols=width, tab="mcp", no_color=True)
        assert all(line.cell_len <= width for line in lines)
        return "\n".join(line.plain for line in lines)

    source = 'def label(n: int, prefix="not for display"):\n    return prefix + str(n)'
    save = f'await store("helper", {source!r})'
    load = 'exec(await load("helper"))\nlabel(7)'
    try:
        result = await runtime.execute({"code": save}, no_tools, model_name="first-model")
        assert not result.is_error and reducer.sync_mcp_and_ptc(agent)
        text = view(96)
        assert "stored(): helper" in text and "Helpers · 1" in text
        assert "label(n: int, prefix=…)" in text and "not checked" in text
        assert "first-model" in text and "/helpers" in text
        assert "not for display" not in repr(store.world.sandbox_helpers) + text
        assert "return prefix" not in repr(store.world.sandbox_helpers) + text
        assert not reducer.sync_mcp_and_ptc(agent)
        result = await runtime.execute({"input": load}, no_tools, model_name="second-model")
        assert not result.is_error and reducer.sync_mcp_and_ptc(agent)
        assert "1 reload" in view(96)
        assert "/helpers" in view(32)
        assert not reducer.sync_mcp_and_ptc(agent)
        runtime.store.restore(runtime.store.to_state())
        assert reducer.sync_mcp_and_ptc(agent)
        assert "restored · source only" in view(96)
        reducer.set_active_agent("second")
        assert "Helpers" not in view(96)
        assert not store.world.sandbox_helpers
    finally:
        await runtime.close()
