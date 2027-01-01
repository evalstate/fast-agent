from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, cast

import pytest
from acp.schema import McpServerStdio

from fast_agent.acp.server.agent_acp_server import AgentACPServer
from fast_agent.acp.server.models import ACPSessionState, SessionMCPServerState
from fast_agent.acp.server.session_runtime import ACPSessionMcpRuntime
from fast_agent.config import MCPServerSettings
from fast_agent.core.agent_app import AgentApp
from fast_agent.core.fastagent import AgentInstance
from fast_agent.mcp.mcp_aggregator import MCPAttachResult, MCPDetachResult
from fast_agent.mcp.server_lifecycle import ServerInventory, ServerPhase

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.mcp.mcp_aggregator import MCPAttachOptions
    from fast_agent.mcp.runtime import McpRuntime


class _Agent:
    instruction = ""
    acp_commands: ClassVar[dict[str, object]] = {}

    def __init__(self, name: str) -> None:
        self.name = name
        self.config = SimpleNamespace(default=False)


class _VisibleAgentNamesOnlyApp(AgentApp):
    def __init__(self, agents: dict[str, "AgentProtocol"], visible_names: list[str]) -> None:
        super().__init__(agents)
        self._visible_names = visible_names

    def visible_agent_names(self, *, force_include: str | None = None) -> list[str]:
        names = list(self._visible_names)
        if force_include and force_include in self._agents and force_include not in names:
            names.insert(0, force_include)
        return names


class _ShellRuntimeStub:
    def __init__(
        self,
        *,
        timeout_seconds: int = 42,
        output_byte_limit: int = 1234,
        prefer_local_shell: bool = False,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.output_byte_limit = output_byte_limit
        self.prefer_local_shell = prefer_local_shell


class _ShellAgent(_Agent):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._runtime = _ShellRuntimeStub()
        self.injected_runtime = None
        self.context = None
        self.llm = None
        self.usage_accumulator = None

    @property
    def shell_runtime_enabled(self) -> bool:
        return True

    @property
    def shell_runtime(self) -> _ShellRuntimeStub:
        return self._runtime

    def set_external_runtime(self, runtime) -> None:
        self.injected_runtime = runtime


def _build_instance(label: str, *, mcp_runtime: McpRuntime | None = None) -> AgentInstance:
    agent = cast("AgentProtocol", _Agent(f"{label}-main"))
    return AgentInstance(
        app=AgentApp({"main": agent}, mcp_runtime=mcp_runtime),
        agents={"main": agent},
        registry_version=0,
    )


class _Runtime:
    def __init__(self, *, attached: tuple[str, ...] = ()) -> None:
        self.attached = set(attached)
        self.attempts: list[tuple[str, str, MCPServerSettings | None, MCPAttachOptions | None]] = []
        self.detached: list[tuple[str, str]] = []

    async def inventory(self, agent_name: str) -> ServerInventory:
        assert agent_name == "main"
        return ServerInventory.from_names(attached=sorted(self.attached))

    async def attach(
        self,
        agent_name: str,
        server_key: str,
        config: MCPServerSettings | None = None,
        options: MCPAttachOptions | None = None,
    ) -> MCPAttachResult:
        self.attempts.append((agent_name, server_key, config, options))
        already_attached = server_key in self.attached
        self.attached.add(server_key)
        return MCPAttachResult(
            server_name=server_key,
            transport="stdio",
            attached=True,
            already_attached=already_attached,
            tools_added=[],
            prompts_added=[],
            warnings=[],
        )

    async def detach(self, agent_name: str, server_key: str) -> MCPDetachResult:
        self.detached.append((agent_name, server_key))
        was_attached = server_key in self.attached
        self.attached.discard(server_key)
        return MCPDetachResult(
            server_name=server_key, detached=was_attached, tools_removed=[], prompts_removed=[]
        )


def _build_session_server(
    primary_instance: AgentInstance,
    created_instances: list[AgentInstance],
    *,
    use_client_tools: bool = False,
) -> AgentACPServer:
    async def create_instance() -> AgentInstance:
        assert created_instances, "Test did not supply enough instances"
        return created_instances.pop(0)

    async def dispose_instance(_instance: AgentInstance) -> None:
        return None

    return AgentACPServer(
        bootstrap_instance=primary_instance,
        create_instance=create_instance,
        dispose_instance=dispose_instance,
        server_name="test",
        permissions_enabled=False,
        use_client_tools=use_client_tools,
    )


def test_build_session_modes_uses_visible_agent_names() -> None:
    main = cast("AgentProtocol", _Agent("main"))
    helper = cast("AgentProtocol", _Agent("helper"))
    app = _VisibleAgentNamesOnlyApp({"main": main, "helper": helper}, ["main"])
    instance = AgentInstance(app=app, agents={"main": main, "helper": helper}, registry_version=0)
    server = _build_session_server(instance, [])

    modes = server._session_runtime.build_session_modes(instance)

    assert [mode.id for mode in modes.available_modes] == ["main"]


@pytest.mark.asyncio
async def test_finalize_session_schedules_available_commands_after_restored_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    main = cast("AgentProtocol", _Agent("main"))
    restored = cast("AgentProtocol", _Agent("restored"))
    instance = AgentInstance(
        app=AgentApp({"main": main, "restored": restored}),
        agents={"main": main, "restored": restored},
        registry_version=0,
    )
    server = _build_session_server(instance, [])
    server._connection = cast("Any", object())
    session_state = ACPSessionState(
        session_id="session-1",
        instance=instance,
        current_agent_name="restored",
    )
    scheduled_agents: list[str | None] = []

    async def fake_send_available_commands_update(_session_id: str) -> None:
        return None

    def fake_create_background_task(awaitable: Any, *, name: str) -> None:
        del name
        slash_handler = session_state.slash_handler
        assert slash_handler is not None
        scheduled_agents.append(slash_handler.current_agent_name)
        awaitable.close()

    monkeypatch.setattr(
        server, "_send_available_commands_update", fake_send_available_commands_update
    )
    monkeypatch.setattr(
        server._session_runtime, "_create_background_task", fake_create_background_task
    )

    modes = await server._session_runtime._finalize_session_instance_state(
        session_state,
        instance,
        session_cwd=str(tmp_path),
        prompt_context={},
    )

    assert modes.current_mode_id == "restored"
    assert scheduled_agents == ["restored"]


@pytest.mark.asyncio
async def test_initialize_session_state_applies_session_mcp_overlay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    primary_instance = _build_instance("primary")
    session_instance = _build_instance("session")
    server = _build_session_server(primary_instance, [session_instance])

    attach_calls: list[tuple[AgentInstance, list[str]]] = []

    async def fake_apply_session_mcp_overlay(
        session_state: ACPSessionState,
        instance: AgentInstance,
        *,
        force_reconnect_targets: set[tuple[str, str]] | None = None,
    ) -> None:
        del force_reconnect_targets
        attach_calls.append((instance, sorted(session_state.session_mcp_servers)))

    monkeypatch.setattr(
        server._session_runtime,
        "_apply_session_mcp_overlay",
        fake_apply_session_mcp_overlay,
    )

    initialization = await server._initialize_session_state(
        "session-1",
        cwd=str(tmp_path),
        mcp_servers=[
            McpServerStdio(
                name="session-tools",
                command="/bin/echo",
                args=["hello"],
                env=[],
            )
        ],
    )
    session_state = initialization.session_state

    assert session_state.instance is session_instance
    assert server.sessions["session-1"] is session_instance
    assert list(session_state.session_mcp_servers) == ["session-tools"]
    assert session_state.session_mcp_servers["session-tools"].server_config is not None
    assert attach_calls == [(session_instance, ["session-tools"])]


@pytest.mark.asyncio
async def test_replace_instance_for_session_reapplies_session_mcp_overlay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    primary_instance = _build_instance("primary")
    first_session_instance = _build_instance("session-initial")
    refreshed_session_instance = _build_instance("session-refreshed")
    server = _build_session_server(
        primary_instance,
        [first_session_instance, refreshed_session_instance],
    )

    attach_calls: list[tuple[AgentInstance, list[str]]] = []

    async def fake_apply_session_mcp_overlay(
        session_state: ACPSessionState,
        instance: AgentInstance,
        *,
        force_reconnect_targets: set[tuple[str, str]] | None = None,
    ) -> None:
        del force_reconnect_targets
        attach_calls.append((instance, sorted(session_state.session_mcp_servers)))

    monkeypatch.setattr(
        server._session_runtime,
        "_apply_session_mcp_overlay",
        fake_apply_session_mcp_overlay,
    )

    initialization = await server._initialize_session_state(
        "session-1",
        cwd=str(tmp_path),
        mcp_servers=[
            McpServerStdio(
                name="session-tools",
                command="/bin/echo",
                args=["hello"],
                env=[],
            )
        ],
    )
    session_state = initialization.session_state

    assert session_state.instance is first_session_instance

    replaced = await server._replace_instance_for_session(
        session_state,
        dispose_error_name="test_dispose_error",
        await_refresh_session_state=True,
    )

    assert replaced is refreshed_session_instance
    assert session_state.instance is refreshed_session_instance
    assert server.sessions["session-1"] is refreshed_session_instance
    assert attach_calls == [
        (first_session_instance, ["session-tools"]),
        (refreshed_session_instance, ["session-tools"]),
    ]


@pytest.mark.asyncio
async def test_initialize_session_state_detaches_removed_session_mcp_servers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    primary_instance = _build_instance("primary")
    runtime = _Runtime(attached=("remove-tools",))
    session_instance = _build_instance("session", mcp_runtime=runtime)
    server = _build_session_server(primary_instance, [session_instance])

    apply_calls: list[tuple[AgentInstance, list[str]]] = []

    async def fake_apply_session_mcp_overlay(
        session_state: ACPSessionState,
        instance: AgentInstance,
        *,
        force_reconnect_targets: set[tuple[str, str]] | None = None,
    ) -> None:
        del force_reconnect_targets
        apply_calls.append((instance, sorted(session_state.session_mcp_servers)))

    monkeypatch.setattr(
        server._session_runtime,
        "_apply_session_mcp_overlay",
        fake_apply_session_mcp_overlay,
    )
    monkeypatch.setattr(
        server._session_runtime,
        "_mcp_capable_agents",
        lambda instance: [("main", cast("AgentProtocol", instance.agents["main"]))],
    )

    initialization = await server._initialize_session_state(
        "session-1",
        cwd=str(tmp_path),
        mcp_servers=[
            McpServerStdio(
                name="keep-tools",
                command="/bin/echo",
                args=["keep"],
                env=[],
            ),
            McpServerStdio(
                name="remove-tools",
                command="/bin/echo",
                args=["remove"],
                env=[],
            ),
        ],
    )
    session_state = initialization.session_state

    session_state.agent_mcp_servers = {
        "main": {
            "agent-only": SessionMCPServerState(
                server_name="agent-only",
                server_config=MCPServerSettings(
                    name="agent-only",
                    transport="stdio",
                    command="echo",
                ),
                attached=True,
            )
        }
    }

    initialization = await server._initialize_session_state(
        "session-1",
        cwd=str(tmp_path),
        mcp_servers=[
            McpServerStdio(
                name="keep-tools",
                command="/bin/echo",
                args=["keep"],
                env=[],
            )
        ],
    )
    session_state = initialization.session_state

    assert session_state.session_mcp_servers.keys() == {"keep-tools"}
    assert session_state.agent_mcp_servers == {
        "main": {
            "agent-only": SessionMCPServerState(
                server_name="agent-only",
                server_config=MCPServerSettings(
                    name="agent-only",
                    transport="stdio",
                    command="echo",
                ),
                attached=True,
            )
        }
    }
    assert runtime.detached == [("main", "remove-tools")]
    assert apply_calls == [
        (session_instance, ["keep-tools", "remove-tools"]),
        (session_instance, ["keep-tools"]),
    ]


@pytest.mark.asyncio
async def test_initialize_session_state_reconnects_same_name_when_config_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    primary_instance = _build_instance("primary")
    session_instance = _build_instance("session")
    server = _build_session_server(primary_instance, [session_instance])

    apply_calls: list[tuple[AgentInstance, set[tuple[str, str]]]] = []

    async def fake_apply_session_mcp_overlay(
        session_state: ACPSessionState,
        instance: AgentInstance,
        *,
        force_reconnect_targets: set[tuple[str, str]] | None = None,
    ) -> None:
        del session_state
        apply_calls.append((instance, force_reconnect_targets or set()))

    monkeypatch.setattr(
        server._session_runtime,
        "_apply_session_mcp_overlay",
        fake_apply_session_mcp_overlay,
    )
    monkeypatch.setattr(
        server._session_runtime,
        "_mcp_capable_agents",
        lambda instance: [("main", cast("AgentProtocol", instance.agents["main"]))],
    )

    await server._initialize_session_state(
        "session-1",
        cwd=str(tmp_path),
        mcp_servers=[
            McpServerStdio(
                name="session-tools",
                command="/bin/echo",
                args=["hello"],
                env=[],
            )
        ],
    )

    await server._initialize_session_state(
        "session-1",
        cwd=str(tmp_path),
        mcp_servers=[
            McpServerStdio(
                name="session-tools",
                command="/bin/echo",
                args=["updated"],
                env=[],
            )
        ],
    )

    assert apply_calls == [
        (session_instance, set()),
        (session_instance, {("main", "session-tools")}),
    ]


@pytest.mark.asyncio
async def test_session_runtime_retains_definition_across_detach_and_instance_replacement() -> None:
    original = _Runtime(attached=("client-key",))
    replacement = _Runtime(attached=("replacement-only",))
    config = MCPServerSettings(name="Client Tools", transport="stdio", command="echo")
    session = ACPSessionState(
        session_id="session-1",
        instance=_build_instance("initial", mcp_runtime=original),
        session_mcp_servers={"client-key": SessionMCPServerState("client-key", config)},
    )
    runtime = ACPSessionMcpRuntime(session)

    live = (await runtime.inventory("main")).resolve("client-key")
    assert live is not None and live.phase is ServerPhase.ATTACHED
    assert (await runtime.detach("main", "client-key")).detached
    detached = (await runtime.inventory("main")).resolve("Client Tools")
    assert detached is not None and detached.phase is ServerPhase.DETACHED

    session.instance = _build_instance("replacement", mcp_runtime=replacement)
    inventory = await runtime.inventory("main")
    assert [row.key for row in inventory.attached] == ["replacement-only"]
    assert [row.key for row in inventory.attachable] == ["client-key"]
    assert (await runtime.attach("main", "client-key")).attached
    assert replacement.attempts == [("main", "client-key", config, None)]
    assert not original.attempts
    assert (await runtime.detach("main", "client-key")).detached
    assert replacement.detached == [("main", "client-key")]


@pytest.mark.asyncio
async def test_session_runtime_uses_agent_override_and_reconnects_on_config_change() -> None:
    backend = _Runtime(attached=("client-key",))
    original = MCPServerSettings(name="Client Tools", transport="stdio", command="echo")
    override = original.model_copy(update={"name": "New Tools", "args": ["new"]})
    state = ACPSessionState(
        session_id="session-1",
        instance=_build_instance("initial", mcp_runtime=backend),
        session_mcp_servers={"client-key": SessionMCPServerState("client-key", original)},
    )
    runtime = ACPSessionMcpRuntime(state)

    await runtime.attach("main", "client-key", override)
    attempt = backend.attempts[-1]
    assert attempt[:3] == ("main", "client-key", override)
    assert attempt[3] is not None and attempt[3].force_reconnect
    await runtime.detach("main", "client-key")
    assert (await runtime.inventory("main")).resolve("New Tools") is not None
    await runtime.attach("main", "client-key")
    assert backend.attempts[-1] == ("main", "client-key", override, None)


@pytest.mark.asyncio
async def test_initialize_session_state_injects_terminal_runtime_via_public_shell_runtime_surface(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    shell_agent = _ShellAgent("main")
    agent = cast("AgentProtocol", shell_agent)
    instance = AgentInstance(
        app=AgentApp({"main": agent}),
        agents={"main": agent},
        registry_version=0,
    )
    server = _build_session_server(instance, [instance], use_client_tools=True)
    server._connection = cast("Any", object())
    server._client_supports_terminal = True

    async def fake_send_available_commands_update(_session_id: str) -> None:
        return None

    async def fake_apply_session_mcp_overlay(*_args, **_kwargs) -> None:
        return None

    monkeypatch.setattr(
        server, "_send_available_commands_update", fake_send_available_commands_update
    )
    monkeypatch.setattr(
        server._session_runtime, "_apply_session_mcp_overlay", fake_apply_session_mcp_overlay
    )

    initialization = await server._initialize_session_state(
        "session-1",
        cwd=str(tmp_path),
        mcp_servers=[],
    )
    session_state = initialization.session_state

    assert session_state.terminal_runtime is not None
    assert shell_agent.injected_runtime is session_state.terminal_runtime
    assert session_state.terminal_runtime.timeout_seconds == 42


@pytest.mark.asyncio
async def test_initialize_session_state_skips_terminal_runtime_when_local_shell_preferred(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    shell_agent = _ShellAgent("main")
    shell_agent._runtime = _ShellRuntimeStub(prefer_local_shell=True)
    agent = cast("AgentProtocol", shell_agent)
    instance = AgentInstance(
        app=AgentApp({"main": agent}),
        agents={"main": agent},
        registry_version=0,
    )
    server = _build_session_server(instance, [instance], use_client_tools=True)
    server._connection = cast("Any", object())
    server._client_supports_terminal = True

    async def fake_send_available_commands_update(_session_id: str) -> None:
        return None

    async def fake_apply_session_mcp_overlay(*_args, **_kwargs) -> None:
        return None

    monkeypatch.setattr(
        server, "_send_available_commands_update", fake_send_available_commands_update
    )
    monkeypatch.setattr(
        server._session_runtime, "_apply_session_mcp_overlay", fake_apply_session_mcp_overlay
    )

    initialization = await server._initialize_session_state(
        "session-1",
        cwd=str(tmp_path),
        mcp_servers=[],
    )
    session_state = initialization.session_state

    assert session_state.terminal_runtime is None
    assert shell_agent.injected_runtime is None


@pytest.mark.asyncio
async def test_acp_shell_mode_defaults_to_native_tools_and_keeps_ptc_enabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import os

    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.config import ProgrammaticToolCallingSettings, Settings, ShellSettings
    from fast_agent.context import Context
    from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime

    settings = Settings(
        shell_execution=ShellSettings(write_text_file_mode="apply_patch"),
        ptc=ProgrammaticToolCallingSettings(enabled=True),
    )
    context = Context(config=settings)
    agent = McpAgent(
        config=AgentConfig(name="main", servers=[], shell=True, cwd=tmp_path),
        context=context,
        connection_persistence=False,
    )
    async with agent:
        instance = AgentInstance(
            app=AgentApp({"main": agent}),
            agents={"main": agent},
            registry_version=0,
        )
        server = _build_session_server(instance, [instance])
        server._connection = cast("Any", object())
        server._client_supports_terminal = True
        server._client_supports_fs_read = True
        server._client_supports_fs_write = True

        async def fake_send_available_commands_update(_session_id: str) -> None:
            return None

        async def fake_apply_session_mcp_overlay(*_args, **_kwargs) -> None:
            return None

        monkeypatch.setattr(
            server, "_send_available_commands_update", fake_send_available_commands_update
        )
        monkeypatch.setattr(
            server._session_runtime,
            "_apply_session_mcp_overlay",
            fake_apply_session_mcp_overlay,
        )

        initialization = await server._initialize_session_state(
            "session-native",
            cwd=str(tmp_path),
            mcp_servers=[],
        )
        session_state = initialization.session_state

        assert session_state.terminal_runtime is None
        assert session_state.filesystem_runtime is None
        assert agent._external_runtime is None
        assert type(agent._filesystem_runtime) is LocalFilesystemRuntime

        tool_names = {tool.name for tool in (await agent.list_tools()).tools}
        if os.name == "posix":
            assert agent._ptc_environment_supported() is True
            assert "exec_sandbox" in tool_names
        else:
            assert "apply_patch" in tool_names
            assert "write_text_file" not in tool_names


@pytest.mark.asyncio
async def test_acp_shell_mode_native_default_preserves_write_text_file_mode_without_ptc(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.config import ProgrammaticToolCallingSettings, Settings, ShellSettings
    from fast_agent.context import Context
    from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime

    settings = Settings(
        shell_execution=ShellSettings(write_text_file_mode="apply_patch"),
        ptc=ProgrammaticToolCallingSettings(enabled=False),
    )
    agent = McpAgent(
        config=AgentConfig(name="main", servers=[], shell=True, cwd=tmp_path),
        context=Context(config=settings),
        connection_persistence=False,
    )
    async with agent:
        instance = AgentInstance(
            app=AgentApp({"main": agent}),
            agents={"main": agent},
            registry_version=0,
        )
        server = _build_session_server(instance, [instance])
        server._connection = cast("Any", object())
        server._client_supports_terminal = True
        server._client_supports_fs_read = True
        server._client_supports_fs_write = True

        async def fake_send_available_commands_update(_session_id: str) -> None:
            return None

        async def fake_apply_session_mcp_overlay(*_args, **_kwargs) -> None:
            return None

        monkeypatch.setattr(
            server, "_send_available_commands_update", fake_send_available_commands_update
        )
        monkeypatch.setattr(
            server._session_runtime,
            "_apply_session_mcp_overlay",
            fake_apply_session_mcp_overlay,
        )

        initialization = await server._initialize_session_state(
            "session-native-direct",
            cwd=str(tmp_path),
            mcp_servers=[],
        )
        session_state = initialization.session_state

        assert session_state.terminal_runtime is None
        assert session_state.filesystem_runtime is None
        assert type(agent._filesystem_runtime) is LocalFilesystemRuntime

        tool_names = {tool.name for tool in (await agent.list_tools()).tools}
        assert "apply_patch" in tool_names
        assert "read_text_file" in tool_names
        assert "write_text_file" not in tool_names


@pytest.mark.asyncio
async def test_acp_shell_mode_opt_in_client_tools_delegates_terminal_and_filesystem(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from fast_agent.acp.filesystem_runtime import ACPFilesystemRuntime
    from fast_agent.acp.terminal_runtime import ACPTerminalRuntime
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.config import Settings, ShellSettings
    from fast_agent.context import Context
    from fast_agent.tools.composite_filesystem_runtime import CompositeFilesystemRuntime

    settings = Settings(
        shell_execution=ShellSettings(write_text_file_mode="apply_patch"),
    )
    context = Context(config=settings)
    agent = McpAgent(
        config=AgentConfig(name="main", servers=[], shell=True, cwd=tmp_path),
        context=context,
        connection_persistence=False,
    )
    async with agent:
        instance = AgentInstance(
            app=AgentApp({"main": agent}),
            agents={"main": agent},
            registry_version=0,
        )
        server = _build_session_server(instance, [instance], use_client_tools=True)
        server._connection = cast("Any", object())
        server._client_supports_terminal = True
        server._client_supports_fs_read = True
        server._client_supports_fs_write = True

        async def fake_send_available_commands_update(_session_id: str) -> None:
            return None

        async def fake_apply_session_mcp_overlay(*_args, **_kwargs) -> None:
            return None

        monkeypatch.setattr(
            server, "_send_available_commands_update", fake_send_available_commands_update
        )
        monkeypatch.setattr(
            server._session_runtime,
            "_apply_session_mcp_overlay",
            fake_apply_session_mcp_overlay,
        )

        initialization = await server._initialize_session_state(
            "session-client-tools",
            cwd=str(tmp_path),
            mcp_servers=[],
        )
        session_state = initialization.session_state

        assert isinstance(session_state.terminal_runtime, ACPTerminalRuntime)
        assert isinstance(session_state.filesystem_runtime, ACPFilesystemRuntime)
        assert agent._external_runtime is session_state.terminal_runtime
        assert isinstance(agent._filesystem_runtime, CompositeFilesystemRuntime)
        assert agent._filesystem_runtime.primary is session_state.filesystem_runtime
        assert agent._ptc_environment_supported() is False
