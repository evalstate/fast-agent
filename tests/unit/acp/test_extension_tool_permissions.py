"""Built-in MCP extension tools must respect the agent permission handler."""

from typing import Any

import pytest
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.context import Context
from fast_agent.mcp.tool_permission_handler import ToolPermissionResult


class RecordingPermissionHandler:
    def __init__(self, *, allowed: bool) -> None:
        self.allowed = allowed
        self.calls: list[tuple[str, str]] = []

    async def check_permission(
        self,
        tool_name: str,
        server_name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
    ) -> ToolPermissionResult:
        del arguments, tool_use_id
        self.calls.append((server_name, tool_name))
        return ToolPermissionResult(allowed=self.allowed)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("events", {"action": "status"}),
        ("tasks", {"action": "list"}),
        ("read_mcp_skill", {"server": "demo", "action": "list_skills"}),
    ],
)
async def test_denied_mcp_extension_tools_do_not_run(
    tool_name: str, arguments: dict[str, Any]
) -> None:
    agent = McpAgent(AgentConfig(name="ext-gated", servers=[]), context=Context())
    handler = RecordingPermissionHandler(allowed=False)
    agent.aggregator.set_permission_handler(handler)
    agent.aggregator.events_capable_servers = lambda: frozenset({"demo"})
    agent.aggregator.tasks_capable_servers = lambda: frozenset({"demo"})
    agent.aggregator.skills_capable_servers = lambda: frozenset({"demo"})

    result = await agent.call_tool(tool_name, arguments, f"use-{tool_name}")

    assert handler.calls == [("mcp", tool_name)]
    assert result.is_error
    assert isinstance(result.content[0], TextContent)
    assert "declined permission" in result.content[0].text


@pytest.mark.asyncio
async def test_allowed_mcp_extension_tool_runs_normally() -> None:
    agent = McpAgent(AgentConfig(name="ext-allowed", servers=[]), context=Context())
    handler = RecordingPermissionHandler(allowed=True)
    agent.aggregator.set_permission_handler(handler)
    agent.aggregator.events_capable_servers = lambda: frozenset({"demo"})

    result = await agent.call_tool("events", {"action": "status"}, "use-events")

    assert handler.calls == [("mcp", "events")]
    assert not result.is_error
