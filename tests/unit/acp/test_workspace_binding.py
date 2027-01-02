from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from mcp_types import TextContent

from fast_agent.acp.acp_context import ACPContext
from fast_agent.acp.filesystem_runtime import ACPFilesystemRuntime
from fast_agent.acp.server.agent_acp_server import AgentACPServer
from fast_agent.acp.terminal_runtime import ACPTerminalRuntime
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import Settings, ShellSettings
from fast_agent.context import Context
from fast_agent.core.agent_app import AgentApp
from fast_agent.core.fastagent import AgentInstance
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.tool_permission_handler import ToolPermissionResult
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.tools.execution_environment import ShellEnvironmentWithFilesystem, ShellRuntimeInfo
from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime
from fast_agent.tools.local_shell_executor import LocalEnvironment


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_environment", [False, True])
async def test_workspace_binding_applies_to_native_shell_and_files(
    tmp_path: Path, explicit_environment: bool
) -> None:
    launch = tmp_path / "launch"
    session = tmp_path / "session"
    launch.mkdir()
    session.mkdir()
    (session / "marker.txt").write_text("session contents")
    (launch / "marker.txt").write_text("launch contents")
    host_cwd = Path.cwd()
    agent = McpAgent(
        AgentConfig(name="workspace", servers=[], shell=True),
        context=Context(),
        shell_environment=(
            LocalEnvironment(logger=get_logger(__name__), working_directory=launch)
            if explicit_environment
            else None
        ),
    )
    permission = AsyncMock()
    permission.check_permission.side_effect = [
        ToolPermissionResult.allow(),
        ToolPermissionResult(allowed=False),
        ToolPermissionResult.allow(),
    ]
    agent.aggregator.set_permission_handler(permission)
    agent.bind_session_working_directory(session)
    try:
        read = await agent.call_tool("read_text_file", {"path": "marker.txt"})
        denied = await agent.call_tool("write_text_file", {"path": "marker.txt", "content": "oops"})
        shell = await agent.call_tool("bash", {"command": "pwd" if os.name != "nt" else "cd"})
    finally:
        await agent.shutdown()

    assert not read.is_error and isinstance(read.content[0], TextContent)
    assert read.content[0].text == "session contents"
    assert denied.is_error
    assert not shell.is_error and isinstance(shell.content[0], TextContent)
    assert str(session) in shell.content[0].text
    read_args, write_args, shell_args = [
        call.kwargs["arguments"] for call in permission.check_permission.await_args_list
    ]
    assert read_args["path"] == write_args["path"] == str(session / "marker.txt")
    assert shell_args["cwd"] == str(session)
    assert (session / "marker.txt").read_text() == "session contents"
    assert (launch / "marker.txt").read_text() == "launch contents"
    assert Path.cwd() == host_cwd


@pytest.mark.asyncio
async def test_native_execute_cwd_override_and_shell_semantics(tmp_path: Path) -> None:
    session = tmp_path / "session"
    configured = session / "configured"
    explicit = session / "explicit"
    absolute = tmp_path / "outside"
    for path in (configured, explicit, absolute):
        path.mkdir(parents=True)
        (path / "cwd.txt").write_text(path.name)
    agent = McpAgent(
        AgentConfig(name="workspace", servers=[], shell=True, cwd=Path("configured")),
        context=Context(
            config=Settings(shell_execution=ShellSettings(tool_profile="native", show_bash=False))
        ),
    )
    agent.bind_session_working_directory(session)
    permission = AsyncMock()
    permission.check_permission.return_value = ToolPermissionResult.allow()
    agent.aggregator.set_permission_handler(permission)
    command = "cat cwd.txt" if os.name != "nt" else "type cwd.txt"
    try:
        for cwd, expected in [
            (None, configured),
            ("explicit", explicit),
            (str(absolute), absolute),
        ]:
            arguments = {"command": command}
            if cwd is not None:
                arguments["cwd"] = cwd
            result = await agent.call_tool("execute", arguments)
            assert not result.is_error and isinstance(result.content[0], TextContent)
            assert expected.name in result.content[0].text
            assert permission.check_permission.await_args.kwargs["arguments"] == {
                "command": command,
                "cwd": str(expected),
            }
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_native_patch_move_and_edit_retain_session_base(tmp_path: Path) -> None:
    (tmp_path / "source").write_text("first\n")
    agent = McpAgent(AgentConfig(name="workspace", servers=[]), context=Context())
    agent.set_filesystem_runtime(
        LocalFilesystemRuntime(agent.logger, enable_apply_patch=True, enable_edit_file=True)
    )
    agent.bind_session_working_directory(tmp_path)
    permission = AsyncMock()
    permission.check_permission.return_value = ToolPermissionResult.allow()
    agent.aggregator.set_permission_handler(permission)
    patch = (
        "*** Begin Patch\n*** Update File: source\n*** Move to: destination\n"
        "@@\n-first\n+second\n*** End Patch"
    )
    try:
        result = await agent.call_tool("apply_patch", {"input": patch})
        assert not result.is_error
        assert not (tmp_path / "source").exists()
        assert permission.check_permission.await_args.kwargs["arguments"] == {
            "input": patch,
            "cwd": str(tmp_path),
            "paths": [str(tmp_path / "source"), str(tmp_path / "destination")],
        }
        result = await agent.call_tool(
            "edit_file", {"path": "destination", "old_string": "second", "new_string": "third"}
        )
        assert not result.is_error
        assert permission.check_permission.await_args.kwargs["arguments"]["path"] == str(
            tmp_path / "destination"
        )
    finally:
        await agent.shutdown()

    assert (tmp_path / "destination").read_text() == "third\n"


@pytest.mark.asyncio
async def test_replacement_uses_the_session_directory(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    (session / "marker").write_text("session")
    (tmp_path / "marker").write_text("launch")

    def build_instance() -> AgentInstance:
        agent = McpAgent(
            AgentConfig(name="main", servers=[], shell=True),
            context=Context(),
            shell_environment=LocalEnvironment(
                logger=get_logger(__name__), working_directory=tmp_path
            ),
        )
        return AgentInstance(
            app=AgentApp({"main": agent}, no_home_mode=True),
            agents={"main": agent},
            registry_version=0,
        )

    async def create_instance() -> AgentInstance:
        return build_instance()

    async def dispose_instance(instance: AgentInstance) -> None:
        for agent in instance.agents.values():
            await agent.shutdown()

    bootstrap = build_instance()
    server = AgentACPServer(
        bootstrap_instance=bootstrap,
        create_instance=create_instance,
        dispose_instance=dispose_instance,
        permissions_enabled=False,
    )
    await server.initialize(protocol_version=1)
    response = await server.new_session(cwd=str(session))
    state = server._session_state[response.session_id]
    replacement = await server._replace_instance_for_session(state, dispose_error_name="test")
    try:
        agent = replacement.instance.agents["main"]
        assert isinstance(agent, McpAgent)
        result = await agent.call_tool("read_text_file", {"path": "marker"})
        assert not result.is_error and isinstance(result.content[0], TextContent)
        assert result.content[0].text == "session"
    finally:
        await dispose_instance(replacement.instance)
        await dispose_instance(bootstrap)


@pytest.mark.asyncio
async def test_detached_clone_uses_session_permissions_and_client_runtimes(tmp_path: Path) -> None:
    (tmp_path / "buffer").write_text("disk")
    client = AsyncMock()
    client.read_text_file.return_value.content = "unsaved"
    permission = AsyncMock()
    permission.check_permission.side_effect = [
        ToolPermissionResult.allow(),
        ToolPermissionResult(allowed=False),
    ]
    acp = ACPContext(client, "A", session_cwd=str(tmp_path))
    files = ACPFilesystemRuntime(
        client, "A", "test", session_cwd=str(tmp_path), permission_handler=permission
    )
    terminal = ACPTerminalRuntime(
        client, "A", "test", session_cwd=str(tmp_path), permission_handler=permission
    )
    acp.set_filesystem_runtime(files)
    acp.set_terminal_runtime(terminal)
    config = Settings()
    agent = McpAgent(
        AgentConfig(name="main", servers=[], shell=True),
        context=Context(config=config, acp=acp, server_registry=ServerRegistry(config=config)),
    )
    agent.bind_session_working_directory(tmp_path)
    agent.aggregator.set_permission_handler(permission)
    agent.set_external_runtime(terminal)
    agent.set_filesystem_runtime(files)
    try:
        clone = await agent.spawn_detached_instance()
        try:
            read = await clone.call_tool("read_text_file", {"path": "buffer"})
            assert not read.is_error and isinstance(read.content[0], TextContent)
            assert read.content[0].text == "unsaved"
            assert client.read_text_file.await_args.kwargs["session_id"] == "A"
            denied = await clone.call_tool(terminal.tool.name, {"command": "pwd"})
            assert denied.is_error
            assert permission.check_permission.await_count == 2
            assert permission.check_permission.await_args.kwargs["arguments"]["cwd"] == str(
                tmp_path
            )
            client.create_terminal.assert_not_called()
        finally:
            await clone.shutdown()
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_native_remote_files_keep_backend_paths(tmp_path: Path) -> None:
    backend = Mock(spec=ShellEnvironmentWithFilesystem)
    backend.cwd = "/remote"
    backend.runtime_info.return_value = ShellRuntimeInfo(name="bash", kind="remote")
    backend.read_text.return_value = "remote"
    agent = McpAgent(
        AgentConfig(name="workspace", servers=[], shell=True),
        context=Context(),
        shell_environment=backend,
    )
    permission = AsyncMock()
    permission.check_permission.return_value = ToolPermissionResult.allow()
    agent.aggregator.set_permission_handler(permission)
    agent.bind_session_working_directory(tmp_path)
    try:
        result = await agent.call_tool("read_text_file", {"path": "relative.txt"})
    finally:
        await agent.shutdown()

    assert not result.is_error
    assert not agent.uses_local_execution_environment
    backend.read_text.assert_awaited_once_with("relative.txt")
    assert permission.check_permission.await_args.kwargs["arguments"]["path"] == "relative.txt"
