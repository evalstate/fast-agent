"""Built-in local tools must ask the ACP permission handler before they run (#1213)."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from acp.schema import AllowedOutcome, RequestPermissionResponse
from mcp_types import CallToolResult, TextContent

from fast_agent.acp.filesystem_runtime import ACPFilesystemRuntime
from fast_agent.acp.terminal_runtime import ACPTerminalRuntime
from fast_agent.acp.tool_permission_adapter import ACPToolPermissionAdapter
from fast_agent.acp.tool_progress import ACPToolProgressManager
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.context import Context
from fast_agent.mcp.tool_permission_handler import ToolPermissionResult
from fast_agent.tools.composite_filesystem_runtime import CompositeFilesystemRuntime
from fast_agent.tools.execution_environment import ShellEnvironmentWithFilesystem, ShellRuntimeInfo
from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime
from fast_agent.tools.local_shell_executor import LocalEnvironment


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
    names = [tool.name for tool in (await agent.list_tools()).tools]
    assert agent.shell_runtime is not None and agent.shell_runtime.tools
    assert {tool.name for tool in agent.shell_runtime.tools} <= set(names)
    assert {"write_text_file", "apply_patch", "edit_file"} <= set(names)

    await _assert_each_call_denied(agent, handler, tmp_path, names)


@pytest.mark.asyncio
@pytest.mark.parametrize("client_checks_permission", [True, False])
async def test_acp_client_runtimes_ask_exactly_once(
    tmp_path: Path, client_checks_permission: bool
) -> None:
    agent, handler = _agent(tmp_path)
    connection = AsyncMock()
    client_handler = handler if client_checks_permission else None
    agent.set_filesystem_runtime(
        ACPFilesystemRuntime(connection, "session", "test", permission_handler=client_handler)
    )
    agent.set_external_runtime(
        ACPTerminalRuntime(connection, "session", "test", permission_handler=client_handler)
    )
    names = [tool.name for tool in (await agent.list_tools()).tools]

    assert {"execute", "read_text_file", "write_text_file", "edit_file"} <= set(names)

    # ACP runtimes report their own denial text, so check the prompt count here.
    for name in names:
        handler.requests.clear()
        result = await agent.call_tool(name, _arguments(tmp_path), f"use-{name}")

        assert handler.requests == [name]
        assert result.is_error
    assert not connection.mock_calls
    assert not (tmp_path / "executed").exists()


@pytest.mark.asyncio
async def test_nested_acp_filesystem_asks_once_on_allow(tmp_path: Path) -> None:
    agent, _ = _agent(tmp_path)
    handler = AsyncMock()
    handler.check_permission.return_value = ToolPermissionResult.allow()
    agent.aggregator.set_permission_handler(handler)
    connection = AsyncMock()
    connection.read_text_file.return_value = SimpleNamespace(content="client")
    client = ACPFilesystemRuntime(connection, "session", "test", permission_handler=handler)
    local = agent._shell.filesystem_runtime
    assert local is not None
    agent.set_filesystem_runtime(
        CompositeFilesystemRuntime(CompositeFilesystemRuntime(client, local), local)
    )

    result = await agent.call_tool("read_text_file", {"path": "seed"}, "read")

    assert not result.is_error
    connection.read_text_file.assert_awaited_once()
    handler.check_permission.assert_awaited_once()


@pytest.mark.asyncio
async def test_read_only_delegation_hides_write_but_preserves_native_edit(tmp_path: Path) -> None:
    agent, _ = _agent(tmp_path)
    permission = AsyncMock()
    permission.check_permission.return_value = ToolPermissionResult.allow()
    agent.aggregator.set_permission_handler(permission)
    connection = AsyncMock()
    runtime = ACPFilesystemRuntime(
        connection, "session", "test", enable_write=False, permission_handler=permission
    )
    agent.bind_session_working_directory(tmp_path)
    agent.set_filesystem_runtime(runtime)
    try:
        tool_names = {tool.name for tool in (await agent.list_tools()).tools}
        assert {"read_text_file", "edit_file", "apply_patch"} <= tool_names
        assert "write_text_file" not in tool_names

        result = await agent.call_tool("write_text_file", {"path": "out", "content": "blocked"})
        assert result.is_error
        assert isinstance(result.content[0], TextContent)
        assert "unsupported filesystem tool" in result.content[0].text
        assert not (tmp_path / "out").exists()
        permission.check_permission.assert_not_awaited()

        edit = await agent.call_tool("edit_file", {"path": "out", "new_string": "allowed"})
        assert not edit.is_error
        assert (tmp_path / "out").read_text() == "allowed"
        permission.check_permission.assert_awaited_once()
        connection.write_text_file.assert_not_awaited()
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_approved_write_stays_on_selected_filesystem(tmp_path: Path) -> None:
    agent, _ = _agent(tmp_path)
    fallback = agent._shell.filesystem_runtime
    assert fallback is not None
    primary = LocalFilesystemRuntime(agent.logger, tmp_path / "other", enable_write=False)
    agent.set_filesystem_runtime(CompositeFilesystemRuntime(primary, fallback))

    def approve(**kwargs: Any) -> ToolPermissionResult:
        primary.set_enabled_tools(enable_read=True, enable_write=True, enable_apply_patch=False)
        return ToolPermissionResult.allow()

    handler = AsyncMock()
    handler.check_permission.side_effect = approve
    agent.aggregator.set_permission_handler(handler)

    arguments = {"path": "seed", "content": "approved"}
    result = await agent.call_tool("write_text_file", arguments, "write")

    assert not result.is_error
    assert (tmp_path / "seed").read_text() == "approved"
    handler.check_permission.assert_awaited_once_with(
        tool_name="write_text_file",
        server_name="local_filesystem",
        arguments=arguments,
        tool_use_id="write",
    )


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


@pytest.mark.asyncio
async def test_denial_finishes_the_streamed_local_tool_call(tmp_path: Path) -> None:
    agent, _ = _agent(tmp_path)
    client = AsyncMock()
    client.request_permission.return_value = RequestPermissionResponse(
        outcome=AllowedOutcome(outcome="selected", option_id="reject_once")
    )
    progress = ACPToolProgressManager(client, "session")
    agent.aggregator.set_tool_execution_handler(progress)
    agent.aggregator.set_permission_handler(
        ACPToolPermissionAdapter(client, "session", cwd=tmp_path, tool_handler=progress)
    )
    progress.handle_tool_stream_event(
        "start", {"tool_name": "write_text_file", "tool_use_id": "write"}
    )
    args = {"path": "seed", "content": "not approved"}

    result = await agent.call_tool("write_text_file", args, "write")

    assert result.is_error and not (tmp_path / "seed").exists()
    client.request_permission.assert_awaited_once()
    request = client.request_permission.await_args.kwargs["tool_call"]
    assert request.raw_input == args
    updates = [call.kwargs["update"] for call in client.session_update.await_args_list]
    assert updates[0].tool_call_id == request.tool_call_id == updates[-1].tool_call_id
    assert updates[-1].status == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["bash", "read_text_file"])
async def test_host_and_environment_have_separate_permission_keys(
    tmp_path: Path, name: str
) -> None:
    host, _ = _agent(tmp_path)
    local = McpAgent(
        AgentConfig(name="local", servers=[], shell=True),
        context=Context(),
        shell_environment=LocalEnvironment(logger=host.logger, working_directory=tmp_path),
    )
    environment = Mock(spec=ShellEnvironmentWithFilesystem)
    environment.cwd = "/workspace"
    environment.runtime_info.return_value = ShellRuntimeInfo(name="bash", kind="remote")
    remote = McpAgent(
        AgentConfig(name="remote", servers=[], shell=True),
        context=Context(),
        shell_environment=environment,
    )
    handler = AsyncMock()
    handler.check_permission.return_value = ToolPermissionResult(allowed=False)
    for agent in (host, local, remote):
        agent.aggregator.set_permission_handler(handler)
        result = await agent.call_tool(name, _arguments(tmp_path))
        assert result.is_error

    host_key, local_key, remote_key = [
        call.kwargs["server_name"] for call in handler.check_permission.await_args_list
    ]
    assert host_key == local_key != remote_key


@pytest.mark.asyncio
async def test_denied_local_function_tool_does_not_run() -> None:
    ran: list[str] = []

    def local_action(value: str) -> str:
        ran.append(value)
        return f"ran:{value}"

    agent = McpAgent(
        AgentConfig(name="gated-fn", servers=[]),
        context=Context(),
        tools=[local_action],
    )
    handler = DenyAll()
    agent.aggregator.set_permission_handler(handler)

    result = await agent.call_tool("local_action", {"value": "blocked"}, "use-local-action")

    assert handler.requests == ["local_action"]
    assert result.is_error
    assert isinstance(result.content[0], TextContent)
    assert "declined permission" in result.content[0].text
    assert ran == []
