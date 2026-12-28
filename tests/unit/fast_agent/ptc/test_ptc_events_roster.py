"""PTC integration tests for the built-in ``events`` tool and ``<fastagent:tool-sources>``."""

from __future__ import annotations

import pytest
from mcp_types import ServerCapabilities, TextContent, Tool
from rich.console import Console

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.mcp.common import get_resource_name, get_server_name
from fast_agent.mcp.events_extension import (
    EVENTS_EXTENSION,
    EventDescriptor,
    ListEventsResult,
    PollEventsResult,
)
from fast_agent.mcp.mcp_aggregator import MCPAggregator, NamespacedTool
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.ptc.catalog import build_roster
from fast_agent.ptc.vocabulary import PTC_BUILTIN_ORDER
from fast_agent.tools.events_tool import EVENTS_TOOL_NAME
from fast_agent.ui import console

pytest.importorskip("pydantic_monty")


def _events_capabilities() -> ServerCapabilities:
    return ServerCapabilities(extensions={EVENTS_EXTENSION: {}})


def _tools(server: str, count: int) -> list[Tool]:
    return [
        Tool(
            name=f"{server}__op_{index}",
            description="x" * 5_000,
            input_schema={"type": "object"},
        )
        for index in range(count)
    ]


def _install_mcp_tools(aggregator: MCPAggregator, tools: list[Tool]) -> None:
    discovered = [
        NamespacedTool(
            tool=tool.model_copy(update={"name": get_resource_name(tool.name)}),
            server_name=get_server_name(tool.name),
            namespaced_tool_name=tool.name,
        )
        for tool in tools
    ]
    aggregator._namespaced_tool_map = {tool.namespaced_tool_name: tool for tool in discovered}
    aggregator._server_to_tool_map = {}
    for tool in discovered:
        aggregator._server_to_tool_map.setdefault(tool.server_name, []).append(tool)


def test_events_in_ptc_builtin_order_right_after_process() -> None:
    assert "events" in PTC_BUILTIN_ORDER
    assert PTC_BUILTIN_ORDER.index("events") == PTC_BUILTIN_ORDER.index("process") + 1


def test_build_roster_annotates_events_sources_only() -> None:
    roster = build_roster(
        sources={
            "jobs_run": "jobs",
            "jobs_cancel": "jobs",
            "plain_get": "plain",
        },
        deferred={"jobs_run", "jobs_cancel", "plain_get"},
        unavailable={"offline_ev": "no functions loaded", "offline_plain": "no functions loaded"},
        events_sources={"jobs", "offline_ev", "upfront_only_ev"},
    )
    rendered = roster.render()
    assert (
        '- jobs: 2 functions (supports events — use events(action="list", server="jobs"))'
        in rendered
    )
    assert "- plain: 1 function\n" in rendered
    assert (
        '- offline_ev: 0 functions (no functions loaded; supports events — use events(action="list", server="offline_ev"))'
        in rendered
    )
    assert "- offline_plain: 0 functions (no functions loaded)" in rendered
    assert (
        '- upfront_only_ev: 0 functions (supports events — use events(action="list", server="upfront_only_ev"))'
        in rendered
    )


@pytest.mark.asyncio
async def test_mcp_agent_exposes_events_tool_and_annotates_ptc_roster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("fast_agent.ptc.runtime.PTC_SEARCH_EXTRA_BYTE_THRESHOLD", 10_000)

    agent = McpAgent(
        AgentConfig(name="ev-agent", servers=["jobs", "plain"], shell=True),
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(search="on")),
            ptc_enabled=True,
        ),
    )
    try:
        # Mark initialized with cached tools and capabilities; no network probes should occur.
        agent._aggregator.initialized = True
        _install_mcp_tools(agent._aggregator, [*_tools("jobs", 3), *_tools("plain", 2)])

        # Without cached events capabilities, events tool is NOT exposed.
        assert agent.events_capable_servers() == frozenset()
        await agent.list_tools()
        ptc = agent._ptc.runtime()
        assert ptc is not None
        assert EVENTS_TOOL_NAME not in ptc.catalog.functions
        assert "supports events" not in ptc.catalog.roster.render()

        # Once cached capabilities declare MCP Events on 'jobs', events tool + roster hint appear.
        agent._aggregator._capabilities_cache["jobs"] = _events_capabilities()
        assert agent.events_capable_servers() == frozenset({"jobs"})

        await agent.list_tools()
        assert EVENTS_TOOL_NAME in ptc.catalog.functions
        assert EVENTS_TOOL_NAME not in ptc.catalog.deferred
        upfront_names = [fn.python_name for fn in ptc.catalog.upfront]
        assert upfront_names.index("events") == upfront_names.index("process") + 1

        roster_text = ptc.catalog.roster.render()
        assert (
            '- jobs: 3 functions (supports events — use events(action="list", server="jobs"))'
            in roster_text
        )
        assert "- plain: 2 functions\n" in roster_text

        # Direct dispatch via call_tool("events", ...) works cleanly.
        res = await agent.call_tool(EVENTS_TOOL_NAME, {"action": "status"})
        assert not res.is_error
        assert res.structured_content == {"subscriptions": [], "wake_paused": False}
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_events_lifecycle_uses_compact_ptc_display(monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = Console(width=96)
    monkeypatch.setattr(console, "console", terminal)

    async def list_events(server_name: str, cursor: str | None = None) -> ListEventsResult:
        return ListEventsResult(
            events=[
                EventDescriptor(
                    name="job.completed",
                    delivery=["poll"],
                    input_schema={"type": "object", "required": ["job_id"]},
                ),
                EventDescriptor(name="system.heartbeat", delivery=["poll"]),
                EventDescriptor(name="alerts.push", delivery=["webhook"]),
                EventDescriptor(name="another.event", delivery=["poll"]),
            ]
        )

    async def poll_events(
        server_name: str,
        name: str,
        arguments: dict[str, object] | None = None,
        *,
        cursor: str | None = None,
        max_age_ms: int | None = None,
    ) -> PollEventsResult:
        del server_name, name, arguments, cursor, max_age_ms
        return PollEventsResult(events=[], cursor="start", next_poll_ms=60_000)

    agent = McpAgent(
        AgentConfig(name="ev-agent", servers=["jobs"]),
        connection_persistence=False,
        context=Context(config=Settings(), ptc_enabled=True),
    )
    try:
        agent._aggregator.initialized = True
        agent._aggregator._capabilities_cache["jobs"] = _events_capabilities()
        monkeypatch.setattr(agent._aggregator, "list_events", list_events)
        monkeypatch.setattr(agent._aggregator, "poll_events", poll_events)
        await agent.list_tools()

        code = (
            "listed = await events(action='list')\n"
            "sub = await events(action='subscribe', server='jobs', name='system.heartbeat')\n"
            "status = await events(action='status')\n"
            "removed = await events(action='unsubscribe', id=sub['id'])\n"
            "[len(listed['events']), status['subscriptions'][0]['id'] == sub['id'],"
            " removed['unsubscribed']]"
        )
        with terminal.capture() as capture:
            result = await agent.call_tool(PTC_TOOL_NAME, {"code": code}, "call_parent")
        output = capture.get()

        assert not result.is_error, result.content
        assert any(
            isinstance(block, TextContent) and block.text.endswith("[4, true, true]")
            for block in result.content
        ), result.content
        assert "events · Found 4 events" in output
        assert "jobs/job.completed (poll) · requires job_id" in output
        assert "jobs/system.heartbeat (poll)" in output
        assert "jobs/alerts.push (webhook)" in output
        assert "+1 more" in output
        assert "another.event" not in output
        assert "events · Subscribed to jobs/system.heartbeat" in output
        assert "· wakes on arrival" in output
        assert "events · 1 subscription" in output
        assert "╰─ jobs/system.heartbeat · active · " in output
        assert "events · Unsubscribed " in output
        assert "   in:" not in output and "   out:" not in output
        assert "tool (PTC) events" not in output
    finally:
        await agent.shutdown()
