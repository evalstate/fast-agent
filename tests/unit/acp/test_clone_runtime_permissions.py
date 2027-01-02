"""Detached and subagent clones must preserve ACP runtimes and permission handlers."""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from fast_agent.acp.filesystem_runtime import ACPFilesystemRuntime
from fast_agent.acp.terminal_runtime import ACPTerminalRuntime
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import Settings
from fast_agent.context import Context
from fast_agent.mcp.tool_permission_handler import ToolPermissionResult
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.tools.composite_filesystem_runtime import CompositeFilesystemRuntime


class DenyAll:
    def __init__(self) -> None:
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
        return ToolPermissionResult(allowed=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("for_subagent", [False, True])
async def test_cloned_agent_preserves_acp_runtimes_and_permission_handler(
    tmp_path: Path, for_subagent: bool
) -> None:
    ctx = Context(config=Settings(), server_registry=ServerRegistry())
    parent = McpAgent(AgentConfig(name="parent", servers=[], shell=True, cwd=tmp_path), context=ctx)
    conn = AsyncMock()
    handler = DenyAll()
    parent.aggregator.set_permission_handler(handler)

    term_rt = ACPTerminalRuntime(conn, "session-1", "test", permission_handler=handler)
    fs_rt = ACPFilesystemRuntime(
        conn, "session-1", "test", enable_read=True, enable_write=True, permission_handler=handler
    )
    parent.set_external_runtime(term_rt)
    parent.set_filesystem_runtime(fs_rt)

    await parent.initialize()
    try:
        if for_subagent:
            clone = await parent.spawn_isolated_instance(name="parent[sub]", for_subagent=True)
        else:
            clone = await parent.spawn_detached_instance(name="parent[1]")
        try:
            assert clone._external_runtime is term_rt
            assert clone.aggregator.permission_handler is handler
            assert isinstance(clone._shell.filesystem_runtime, CompositeFilesystemRuntime)
            assert clone._shell.filesystem_runtime.primary is fs_rt
            assert clone._ptc_environment_supported() is False

            marker = tmp_path / "should_not_exist.txt"
            write_res = await clone.call_tool(
                "write_text_file", {"path": str(marker), "content": "blocked"}, "use-write"
            )
            assert write_res.is_error
            assert not marker.exists()
            assert ("acp_filesystem", "write_text_file") in handler.calls

            exec_res = await clone.call_tool("execute", {"command": f"touch {marker}"}, "use-exec")
            assert exec_res.is_error
            assert not marker.exists()
            assert ("acp_terminal", "execute") in handler.calls
            assert conn.write_text_file.await_count == 0
        finally:
            await clone.shutdown()
    finally:
        await parent.shutdown()
