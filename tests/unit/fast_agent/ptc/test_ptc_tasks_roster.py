from __future__ import annotations

from fast_agent.mcp.tasks_manager import mcp_task_call_mode, use_mcp_task_call_mode
from fast_agent.ptc.catalog import ToolRoute
from fast_agent.tools.tasks_tool import TASKS_TOOL_NAME, build_tasks_tool


def test_ptc_route_and_task_call_mode_contextvar() -> None:
    tool = build_tasks_tool()
    route = ToolRoute.from_tool(tool)
    assert tool.name == TASKS_TOOL_NAME
    assert route.name == TASKS_TOOL_NAME
    assert route.origin == "builtin"

    assert mcp_task_call_mode.get() == "detach_on_timeout"
    with use_mcp_task_call_mode("wait_until_terminal"):
        assert mcp_task_call_mode.get() == "wait_until_terminal"
    assert mcp_task_call_mode.get() == "detach_on_timeout"
