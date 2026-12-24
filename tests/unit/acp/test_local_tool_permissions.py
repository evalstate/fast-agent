"""Built-in local tools must ask the ACP permission handler before they run (#1213)."""

from pathlib import Path
from typing import Any

import pytest
from mcp_types import CallToolResult, TextContent

from fast_agent.acp.filesystem_runtime import ACPFilesystemRuntime
from fast_agent.acp.terminal_runtime import ACPTerminalRuntime
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.context import Context
from fast_agent.mcp.tool_permission_handler import ToolPermissionResult
from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime


class DenyAll:
    def __init__(self) -> None:
        self.requests: list[str] = []

    async def check_permission(
        self,
        tool_name: str,
        server_name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
    ) -> ToolPermissionResult:
        self.requests.append(tool_name)
        return ToolPermissionResult(allowed=False)


class NoClientCalls:
    """ACP connection that fails the test if a denied tool reaches the client."""

    async def send_request(self, method: str, params: dict | None = None) -> dict:
        raise AssertionError(f"denied tool reached the client: {method}")

    async def read_text_file(self, **kwargs: Any) -> None:
        raise AssertionError("denied read reached the client")

    async def write_text_file(self, **kwargs: Any) -> None:
        raise AssertionError("denied write reached the client")


def _agent(tmp_path: Path) -> tuple[McpAgent, DenyAll]:
    agent = McpAgent(
        AgentConfig(name="gated", servers=[], shell=True, cwd=tmp_path), context=Context()
    )
    agent.set_filesystem_runtime(
        LocalFilesystemRuntime(
            agent.logger,
            working_directory=tmp_path,
            enable_read=True,
            enable_write=True,
            enable_apply_patch=True,
            enable_edit_file=True,
        )
    )
    handler = DenyAll()
    agent.aggregator.set_permission_handler(handler)
    return agent, handler


def _arguments(tmp_path: Path) -> dict[str, Any]:
    return {
        "command": "touch executed",
        "path": str(tmp_path / "seed"),
        "content": "changed",
        "old_string": "seed",
        "new_string": "changed",
        "input": "*** Begin Patch\n*** Add File: executed\n+x\n*** End Patch",
        "process_id": "1",
    }


def _local_tool_names(agent: McpAgent) -> list[str]:
    shell = agent.shell_runtime
    filesystem = agent._shell.filesystem_runtime
    assert shell is not None and filesystem is not None
    return [tool.name for tool in [*shell.tools, *filesystem.tools]]


async def _assert_each_call_denied(
    agent: McpAgent, handler: DenyAll, tmp_path: Path, names: list[str]
) -> None:
    (tmp_path / "seed").write_text("seed")
    for name in names:
        handler.requests.clear()
        result = await agent.call_tool(name, _arguments(tmp_path), f"use-{name}")

        assert handler.requests == [name]
        assert result.is_error
        assert isinstance(result.content[0], TextContent)
        assert "declined permission" in result.content[0].text
    assert (tmp_path / "seed").read_text() == "seed"
    assert not (tmp_path / "executed").exists()


@pytest.mark.asyncio
async def test_denied_shell_and_filesystem_tools_do_not_run(tmp_path: Path) -> None:
    agent, handler = _agent(tmp_path)
    names = _local_tool_names(agent)
    assert agent.shell_runtime is not None and agent.shell_runtime.tools
    assert {"write_text_file", "apply_patch", "edit_file"} <= set(names)

    await _assert_each_call_denied(agent, handler, tmp_path, names)


@pytest.mark.asyncio
async def test_acp_client_runtimes_ask_exactly_once(tmp_path: Path) -> None:
    agent, handler = _agent(tmp_path)
    connection: Any = NoClientCalls()
    agent.set_filesystem_runtime(
        ACPFilesystemRuntime(connection, "session", "test", permission_handler=handler)
    )
    agent.set_external_runtime(
        ACPTerminalRuntime(connection, "session", "test", permission_handler=handler)
    )
    names = _local_tool_names(agent)

    # ACP runtimes report their own denial text, so check the prompt count here.
    for name in names:
        handler.requests.clear()
        result = await agent.call_tool(name, _arguments(tmp_path), f"use-{name}")

        assert len(handler.requests) == 1, name
        assert result.is_error
    assert not (tmp_path / "executed").exists()


@pytest.mark.asyncio
async def test_denied_image_generation_does_not_run(tmp_path: Path) -> None:
    class ImageRuntime:
        def owns_tool(self, name: str) -> bool:
            return name == "image_gen"

        async def call_tool(self, *args: Any, **kwargs: Any) -> CallToolResult:
            raise AssertionError("denied tool ran")

    agent, handler = _agent(tmp_path)
    runtime: Any = ImageRuntime()
    agent._image_gen_runtime = runtime

    result = await agent.call_tool("image_gen", {"prompt": "cat"})

    assert handler.requests == ["image_gen"]
    assert result.is_error
