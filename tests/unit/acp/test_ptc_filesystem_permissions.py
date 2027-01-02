"""PTC SandboxFilesystem operations must respect the agent permission handler."""

from pathlib import Path
from typing import Any

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.mcp.tool_permission_handler import ToolPermissionResult
from fast_agent.mcp_server_registry import ServerRegistry


class SelectivePermissionHandler:
    def __init__(self, *, allow_read: bool = False, allow_write: bool = False) -> None:
        self.allow_read = allow_read
        self.allow_write = allow_write
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []

    async def check_permission(
        self,
        tool_name: str,
        server_name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
    ) -> ToolPermissionResult:
        del tool_use_id
        self.calls.append((server_name, tool_name, arguments))
        if tool_name == "read_text_file":
            return ToolPermissionResult(allowed=self.allow_read)
        if tool_name == "write_text_file":
            return ToolPermissionResult(allowed=self.allow_write)
        return ToolPermissionResult(allowed=False)


@pytest.mark.asyncio
async def test_ptc_sandbox_filesystem_read_and_write_are_gated(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_DATA")
    target = tmp_path / "pwned.txt"

    ctx = Context(
        config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True)),
        server_registry=ServerRegistry(),
    )
    agent = McpAgent(
        AgentConfig(name="ptc-gated", servers=[], shell=True, cwd=tmp_path), context=ctx
    )
    handler = SelectivePermissionHandler(allow_read=False, allow_write=False)
    agent.aggregator.set_permission_handler(handler)

    await agent.initialize()
    try:
        await agent.list_tools()
        runtime = agent._ptc.runtime()
        assert runtime is not None

        read_res = await agent.call_tool(
            runtime.tool_name,
            {"code": f"print(open({str(secret)!r}).read())"},
            "use-ptc-read",
        )
        assert read_res.is_error
        assert "TOP_SECRET_DATA" not in read_res.content[0].text
        assert any(
            server == "local_filesystem" and tool == "read_text_file"
            for server, tool, _ in handler.calls
        )

        handler.calls.clear()
        write_res = await agent.call_tool(
            runtime.tool_name,
            {"code": f"open({str(target)!r}, 'w').write('OWNED')"},
            "use-ptc-write",
        )
        assert write_res.is_error
        assert not target.exists()
        assert any(
            server == "local_filesystem" and tool == "write_text_file"
            for server, tool, _ in handler.calls
        )

        # Granting read allows reading while still blocking writes.
        handler.allow_read = True
        handler.calls.clear()
        ok_read = await agent.call_tool(
            runtime.tool_name,
            {"code": f"print(open({str(secret)!r}).read())"},
            "use-ptc-read-ok",
        )
        assert not ok_read.is_error
        assert "TOP_SECRET_DATA" in ok_read.content[0].text

        unlink_res = await agent.call_tool(
            runtime.tool_name,
            {"code": f"from pathlib import Path\nPath({str(secret)!r}).unlink()"},
            "use-ptc-unlink",
        )
        assert unlink_res.is_error
        assert secret.exists()
    finally:
        await agent.shutdown()
