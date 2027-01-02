from __future__ import annotations

import argparse
import asyncio
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import pytest

from fast_agent.acp.acp_context import ACPContext
from fast_agent.agents.agent_types import AgentConfig, AgentType
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import Settings
from fast_agent.context import Context
from fast_agent.core.agent_app import AgentApp, AgentRefreshResult
from fast_agent.core.fastagent import (
    AgentInstance,
    FastAgent,
    ManagedRunState,
    RunRuntime,
    RunSettings,
)
from fast_agent.core.server_runtime import ServerRuntimeContext, run_mcp_server
from fast_agent.mcp.mcp_aggregator import MCPAttachResult
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.session.context import attach_session_manager
from fast_agent.session.session_manager import ResumeSessionAgentsResult, SessionManager
from fast_agent.tools.execution_environment import (
    ShellExecution,
    ShellExecutionCallbacks,
    ShellExecutionOptions,
    ShellExecutionRequest,
    ShellExecutionResult,
    ShellRuntimeInfo,
)
from tests.support.mcp_lifecycle import seed_attachment

if TYPE_CHECKING:
    from pathlib import Path

    from acp.agent.connection import AgentSideConnection

    from fast_agent.config import MCPServerSettings
    from fast_agent.core.fastagent import RuntimeCallbacks
    from fast_agent.interfaces import AgentProtocol, FastAgentLLMProtocol, LLMFactoryProtocol
    from fast_agent.mcp.mcp_aggregator import MCPAttachOptions
    from fast_agent.mcp.server.harness_app_server import HarnessMCPAppRuntimeOptions


class _Agent:
    def __init__(self, name: str, *, default: bool = True, instruction: str = "") -> None:
        self.name = name
        self.config = AgentConfig(
            name=name,
            default=default,
            description=None,
        )
        self.instruction = instruction

    def set_instruction(self, instruction: str) -> None:
        self.instruction = instruction

    async def shutdown(self) -> None:
        pass


def _unused_llm_factory(agent: AgentProtocol, **kwargs: object) -> FastAgentLLMProtocol:
    del agent, kwargs
    raise AssertionError("LLM factory should not be called by this test")


def _unused_model_factory(model: str | None = None) -> LLMFactoryProtocol:
    del model
    return _unused_llm_factory


class _FakeShellEnvironment:
    async def open(self) -> None:
        return None

    @property
    def cwd(self) -> str:
        return "."

    def runtime_info(self) -> ShellRuntimeInfo:
        return ShellRuntimeInfo(name="test")

    async def execute(
        self,
        request: ShellExecutionRequest,
        *,
        callbacks: ShellExecutionCallbacks | None = None,
    ) -> ShellExecution:
        del request, callbacks
        return ShellExecution(
            result=ShellExecutionResult(stdout="", stderr="", exit_code=0),
            options=ShellExecutionOptions(),
        )

    async def close(self) -> None:
        return None


def _run_runtime(
    *,
    global_prompt_context: dict[str, str] | None = None,
    is_acp_server_mode: bool = True,
    resume_requested: bool = False,
    resume_session_id: str | None = None,
    target_agent_name: str | None = None,
) -> RunRuntime:
    return RunRuntime(
        model_factory_func=_unused_model_factory,
        global_prompt_context=global_prompt_context,
        is_acp_server_mode=is_acp_server_mode,
        no_home_mode=False,
        managed_instances=[],
        instance_lock=asyncio.Lock(),
        shell_environment=_FakeShellEnvironment(),
        resume_requested=resume_requested,
        resume_session_id=resume_session_id,
        target_agent_name=target_agent_name,
    )


def _resume_result(tmp_path: Path, *, active_agent: str | None = None) -> ResumeSessionAgentsResult:
    manager = SessionManager(home_override=tmp_path, respect_env_override=False)
    session = manager.create_session_with_id("session-1")
    return ResumeSessionAgentsResult(
        session=session,
        loaded={},
        missing_agents=[],
        active_agent=active_agent,
    )


@pytest.mark.asyncio
async def test_main_returns_false_when_args_lacks_server_flag() -> None:
    agent = FastAgent("TestAgent", parse_cli_args=False)
    agent.args = argparse.Namespace(transport="stdio")

    assert await agent.main() is False


@pytest.mark.parametrize(
    ("argv", "expected_server"),
    [
        (["agent.py", "--transport", "http"], True),
        (["agent.py"], False),
    ],
)
def test_constructor_cli_server_mode_is_transport_driven(
    argv: list[str],
    expected_server: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", argv)
    agent = FastAgent("TestAgent", parse_cli_args=False)
    parser = FastAgent._constructor_arg_parser()
    agent.args, _unknown = parser.parse_known_args()

    agent._normalize_constructor_cli_server_flags()

    assert agent.args.server is expected_server


def test_resolve_server_instance_scope_defaults_acp_to_connection() -> None:
    assert (
        FastAgent._resolve_server_instance_scope(
            transport="acp",
            instance_scope=None,
        )
        == "connection"
    )


def test_resolve_server_instance_scope_rejects_explicit_shared_for_acp() -> None:
    with pytest.raises(ValueError, match="ACP is always connection-scoped"):
        FastAgent._resolve_server_instance_scope(
            transport="acp",
            instance_scope="shared",
        )


def test_resolve_server_instance_scope_rejects_explicit_request_for_acp() -> None:
    with pytest.raises(ValueError, match="ACP is always connection-scoped"):
        FastAgent._resolve_server_instance_scope(
            transport="acp",
            instance_scope="request",
        )


@pytest.mark.asyncio
async def test_run_mcp_server_forwards_instance_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_options: HarnessMCPAppRuntimeOptions | None = None

    async def fake_run_harness_mcp_app_server(**kwargs: object) -> None:
        nonlocal captured_options
        captured_options = cast("HarnessMCPAppRuntimeOptions", kwargs["options"])

    monkeypatch.setattr(
        "fast_agent.mcp.server.harness_app_server.run_harness_mcp_app_server",
        fake_run_harness_mcp_app_server,
    )

    context = ServerRuntimeContext(
        app_name="TestAgent",
        args=argparse.Namespace(
            agent=None,
            host="127.0.0.1",
            instance_scope="request",
            port=8000,
            server_description=None,
            server_name=None,
            tool_description=None,
            transport="http",
        ),
        config=None,
        skills_directory_override=None,
        state=cast(
            "ManagedRunState",
            SimpleNamespace(
                primary_instance=AgentInstance(
                    AgentApp({"agent": cast("AgentProtocol", _Agent("agent"))}),
                    {"agent": cast("AgentProtocol", _Agent("agent"))},
                ),
                runtime=SimpleNamespace(shell_environment=None),
            ),
        ),
        callbacks=cast(
            "RuntimeCallbacks",
            SimpleNamespace(instance_factory=lambda: object()),
        ),
        settings=cast("RunSettings", SimpleNamespace()),
        acp_server_factory=lambda: object,
    )

    await run_mcp_server(context)

    assert captured_options is not None
    assert captured_options.instance_scope == "request"


def test_resume_request_uses_app_default_for_missing_cli_placeholder() -> None:
    fast = FastAgent("TestAgent", parse_cli_args=False)
    agent = cast("AgentProtocol", _Agent("card_default"))
    app = AgentApp({"card_default": agent})

    request = fast._session_restore_request(
        app,
        _run_runtime(
            resume_requested=True,
            resume_session_id="session-1",
            target_agent_name="agent",
        ),
    )

    assert request.fallback_agent_name == "card_default"


@pytest.mark.asyncio
async def test_finalize_resume_preserves_restored_prompt_after_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fast = FastAgent("TestAgent", parse_cli_args=False)
    agent = cast("AgentProtocol", _Agent("main", instruction="Template {{workspaceRoot}}"))
    app = AgentApp({"main": agent})
    instance = AgentInstance(app, {"main": agent})
    runtime = _run_runtime(
        global_prompt_context={"workspaceRoot": "/current"},
        is_acp_server_mode=False,
        resume_requested=True,
        resume_session_id="session-1",
        target_agent_name=None,
    )

    async def fake_apply_instruction_context(
        target_instance: AgentInstance,
        context: dict[str, str],
    ) -> None:
        assert target_instance is instance
        assert context == {"workspaceRoot": "/current"}
        agent.set_instruction("Template /current")

    async def fake_restore_requested_session(
        agents: dict[str, AgentProtocol],
        request,
    ) -> ResumeSessionAgentsResult:
        assert agents["main"].instruction == "Template /current"
        assert request.fallback_agent_name == "main"
        agents["main"].set_instruction("Stored session prompt")
        return _resume_result(tmp_path, active_agent="main")

    monkeypatch.setattr(fast, "_apply_instruction_context", fake_apply_instruction_context)
    monkeypatch.setattr(
        "fast_agent.core.managed_runtime.restore_requested_session",
        fake_restore_requested_session,
    )
    monkeypatch.setattr(
        "fast_agent.core.managed_runtime.validate_final_provider_state",
        lambda agents: None,
    )

    result = await fast._finalize_initial_agent_instance(runtime, instance)

    assert result.active_agent == "main"
    assert agent.instruction == "Stored session prompt"


@pytest.mark.asyncio
async def test_refresh_finalizes_full_rebuild_before_session_hydration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fast = FastAgent("TestAgent", parse_cli_args=False)
    old_agent = cast("AgentProtocol", _Agent("main"))
    new_agent = cast("AgentProtocol", _Agent("main"))
    wrapper = AgentApp({"main": old_agent})
    state = ManagedRunState(
        runtime=_run_runtime(global_prompt_context={"workspaceRoot": "/current"}),
        primary_instance=AgentInstance(wrapper, {"main": old_agent}),
        wrapper=wrapper,
        active_agents={"main": old_agent},
    )
    fast._agent_registry_version = 1
    calls: list[str] = []

    async def fake_instantiate(runtime: RunRuntime, app_override: AgentApp | None = None):
        del runtime, app_override
        calls.append("instantiate")
        return AgentInstance(wrapper, {"main": new_agent}, registry_version=1)

    async def fake_finalize(agents: dict[str, AgentProtocol], runtime: RunRuntime) -> None:
        del runtime
        assert agents == {"main": new_agent}
        calls.append("finalize")

    async def fake_refresh_result(
        agents: dict[str, AgentProtocol],
        updated_agents: dict[str, AgentProtocol] | None = None,
    ) -> AgentRefreshResult:
        assert agents == {"main": new_agent}
        assert updated_agents is None
        calls.append("hydrate")
        return AgentRefreshResult(changed=True)

    async def fake_dispose(runtime: RunRuntime, instance: AgentInstance) -> None:
        del runtime, instance
        calls.append("dispose")

    monkeypatch.setattr(fast, "_instantiate_agent_instance", fake_instantiate)
    monkeypatch.setattr(fast, "_finalize_updated_agents", fake_finalize)
    monkeypatch.setattr(fast, "_refresh_result_from_session_restore", fake_refresh_result)
    monkeypatch.setattr(fast, "_dispose_agent_instance", fake_dispose)
    monkeypatch.setattr(fast, "_sync_agent_card_mcp_servers", lambda: None)

    await fast._refresh_shared_instance(state)

    assert calls == ["instantiate", "finalize", "hydrate", "dispose"]


@pytest.mark.asyncio
async def test_refresh_finalizes_partial_rebuild_before_session_hydration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fast = FastAgent("TestAgent", parse_cli_args=False)
    changed_agent = cast("AgentProtocol", _Agent("changed"))
    unchanged_agent = cast("AgentProtocol", _Agent("unchanged"))
    rebuilt_agent = cast("AgentProtocol", _Agent("changed"))
    wrapper = AgentApp({"changed": changed_agent, "unchanged": unchanged_agent})
    state = ManagedRunState(
        runtime=_run_runtime(global_prompt_context={"workspaceRoot": "/current"}),
        primary_instance=AgentInstance(
            wrapper,
            {"changed": changed_agent, "unchanged": unchanged_agent},
        ),
        wrapper=wrapper,
        active_agents={"changed": changed_agent, "unchanged": unchanged_agent},
    )
    fast._agent_registry_version = 1
    fast._agent_card_last_changed.add("changed")
    calls: list[str] = []

    async def fake_rebuild(
        active_agents: dict[str, AgentProtocol],
        impacted: set[str],
        model_factory_func,
    ) -> None:
        del model_factory_func
        assert impacted == {"changed"}
        active_agents["changed"] = rebuilt_agent
        calls.append("rebuild")

    async def fake_finalize(agents: dict[str, AgentProtocol], runtime: RunRuntime) -> None:
        del runtime
        assert agents == {"changed": rebuilt_agent}
        calls.append("finalize")

    async def fake_refresh_result(
        agents: dict[str, AgentProtocol],
        updated_agents: dict[str, AgentProtocol] | None = None,
    ) -> AgentRefreshResult:
        assert agents == {"changed": rebuilt_agent, "unchanged": unchanged_agent}
        assert updated_agents == {"changed": rebuilt_agent}
        calls.append("hydrate")
        return AgentRefreshResult(changed=True)

    monkeypatch.setattr(fast, "_rebuild_impacted_agents", fake_rebuild)
    monkeypatch.setattr(fast, "_finalize_updated_agents", fake_finalize)
    monkeypatch.setattr(fast, "_refresh_result_from_session_restore", fake_refresh_result)
    monkeypatch.setattr(fast, "_sync_agent_card_mcp_servers", lambda: None)

    await fast._refresh_shared_instance(state)

    assert calls == ["rebuild", "finalize", "hydrate"]


@pytest.mark.asyncio
async def test_runtime_instance_mcp_management_is_isolated_from_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = Settings()
    monkeypatch.setattr(FastAgent, "_load_instance_settings", lambda self: config)
    monkeypatch.setattr("fast_agent.core.managed_runtime.config.get_settings", lambda: config)
    fast = FastAgent("TestAgent", parse_cli_args=False)
    monkeypatch.setattr(fast.app, "_context", Context(config=config))
    runtime = _run_runtime()
    primary_agent = McpAgent(
        AgentConfig("main", servers=["primary-docs"]), context=Context(config=config)
    )
    session_agent = McpAgent(
        AgentConfig("main", servers=["session-docs"]), context=Context(config=config)
    )
    agents = iter((primary_agent, session_agent))

    async def fake_create_agents(*args: object, **kwargs: object) -> dict[str, AgentProtocol]:
        return {"main": next(agents)}

    async def fake_attach(
        *,
        server_name: str,
        server_config: MCPServerSettings | None = None,
        options: MCPAttachOptions | None = None,
    ) -> MCPAttachResult:
        seed_attachment(session_agent.aggregator, server_name, server_config)
        return MCPAttachResult(server_name, "stdio", True, False, [], [], [])

    monkeypatch.setattr(
        "fast_agent.core.managed_runtime.create_agents_in_dependency_order", fake_create_agents
    )
    monkeypatch.setattr(session_agent, "attach_mcp_server", fake_attach)
    primary = await fast._instantiate_agent_instance(runtime)
    state = ManagedRunState(runtime, primary, primary.app, primary.agents)
    settings = RunSettings(
        quiet_mode=True,
        cli_model_override=None,
        no_home_mode=False,
        server_mode=True,
        transport="acp",
        is_acp_server_mode=True,
        reload_enabled=False,
    )

    instance = await fast._build_runtime_callbacks(state, settings).create_instance()

    assert await primary.app.list_configured_detached_mcp_servers("main") == ["primary-docs"]
    assert await instance.app.list_configured_detached_mcp_servers("main") == ["session-docs"]
    assert (await instance.app.attach_mcp_server("main", "runtime-demo")).attached
    assert await instance.app.list_attached_mcp_servers("main") == ["runtime-demo"]
    assert await primary.app.list_attached_mcp_servers("main") == []


@pytest.mark.asyncio
async def test_acp_instances_and_clones_persist_each_turn_to_their_own_workspace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = Settings(session_history=True)
    monkeypatch.setattr(FastAgent, "_load_instance_settings", lambda self: settings)
    monkeypatch.setattr("fast_agent.core.managed_runtime.config.get_settings", lambda: settings)
    fast = FastAgent("TestAgent", parse_cli_args=False)
    root = Context(
        config=settings,
        server_registry=ServerRegistry(config=settings),
        runtime_mcp_server_names={"other": ("static-server",)},
    )
    monkeypatch.setattr(fast.app, "_context", root)
    fast.agents = {
        "main": {
            "type": AgentType.BASIC,
            "config": AgentConfig("main", model="passthrough"),
        },
    }
    run_settings = RunSettings(
        quiet_mode=True,
        cli_model_override="passthrough",
        no_home_mode=False,
        server_mode=True,
        transport="acp",
        is_acp_server_mode=True,
        reload_enabled=False,
    )
    runtime = fast._create_run_runtime(run_settings)
    bootstrap = await fast._initialize_managed_run_state(runtime)
    callbacks = fast._build_runtime_callbacks(bootstrap, run_settings)
    instance_a, instance_b = await asyncio.gather(
        callbacks.create_instance(), callbacks.create_instance()
    )
    agent_a, agent_b = instance_a.agents["main"], instance_b.agents["main"]
    assert isinstance(agent_a, McpAgent) and isinstance(agent_b, McpAgent)
    assert agent_a.context is not None and agent_b.context is not None
    assert agent_a.context is not agent_b.context
    assert agent_a.context.acp is None and agent_b.context.acp is None
    assert agent_a.context.session_manager is None and agent_b.context.session_manager is None
    assert agent_a.context.config is root.config is agent_b.context.config
    assert agent_a.aggregator.context is agent_a.context
    assert agent_b.aggregator.context is agent_b.context
    assert agent_a.context.server_registry is not root.server_registry
    assert agent_b.context.server_registry is not root.server_registry
    assert agent_a.context.server_registry is not agent_b.context.server_registry
    assert bootstrap.active_agents["main"].context is root
    agent_a.context.runtime_mcp_server_names["other"] = ("session-server",)
    assert root.runtime_mcp_server_names["other"] == ("static-server",)
    assert agent_b.context.runtime_mcp_server_names["other"] == ("static-server",)

    connection = AsyncMock()
    managers = []
    instances = (instance_a, instance_b)
    try:
        for label, instance in zip(("a", "b"), instances, strict=True):
            cwd = tmp_path / label
            cwd.mkdir()
            manager = SessionManager(
                cwd=cwd, home_override=cwd / ".fast-agent", retain_multiple=True
            )
            managers.append(manager)
            attach_session_manager(instance, manager)
            context = instance.agents["main"].context
            assert context is not None
            context.acp = ACPContext(
                cast("AgentSideConnection", connection), label, session_cwd=str(cwd)
            )

        assert root.acp is None and root.session_manager is None
        assert agent_a._shell_environment is not None and agent_b._shell_environment is not None
        assert agent_a._shell_environment is not agent_b._shell_environment
        assert agent_a._shell_environment is not runtime.shell_environment
        assert agent_b._shell_environment is not runtime.shell_environment
        clone = await agent_a.spawn_detached_instance()
        try:
            assert clone.context is agent_a.context
            assert clone.aggregator.context is agent_a.context
            assert clone._shell_environment is agent_a._shell_environment
        finally:
            await clone.shutdown()

        await asyncio.gather(agent_a.generate("only from A"), agent_b.generate("only from B"))

        for label, manager in zip(("a", "b"), managers, strict=True):
            session = manager.get_owned_session(label)
            assert session is not None
            assert session.snapshot.continuation.cwd == str(tmp_path / label)
            if session.journal is not None:
                from fast_agent.session.journal.application import read_messages

                history = str(read_messages(session.directory, "main"))
            else:
                history_file = session.snapshot.continuation.agents["main"].history_file
                assert history_file is not None
                history = (session.directory / history_file).read_text()
            assert f"only from {label.upper()}" in history
            assert f"only from {'A' if label == 'b' else 'B'}" not in history
        assert {
            note.kwargs["session_id"] for note in connection.session_update.await_args_list
        } == {"a", "b"}
    finally:
        for instance in (*instances, bootstrap.primary_instance):
            await callbacks.dispose_instance(instance)
        for manager in managers:
            manager.close()


@pytest.mark.asyncio
async def test_load_card_tools_attaches_to_registry_before_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fast = FastAgent("TestAgent", parse_cli_args=False)
    fast.args = argparse.Namespace(card_tools=["tool-cards"], agent="main")
    fast.agents = {
        "main": {
            "type": AgentType.BASIC.value,
            "config": AgentConfig(name="main", default=True),
        },
        "tool": {
            "type": AgentType.BASIC.value,
            "tool_only": True,
            "config": AgentConfig(name="tool"),
        },
    }
    main_agent = cast("AgentProtocol", _Agent("main"))
    wrapper = AgentApp({"main": main_agent})
    state = ManagedRunState(
        runtime=RunRuntime(
            model_factory_func=_unused_model_factory,
            global_prompt_context=None,
            is_acp_server_mode=False,
            no_home_mode=False,
            managed_instances=[],
            instance_lock=asyncio.Lock(),
            shell_environment=_FakeShellEnvironment(),
        ),
        primary_instance=AgentInstance(wrapper, {"main": main_agent}),
        wrapper=wrapper,
        active_agents={"main": main_agent},
    )

    monkeypatch.setattr(fast, "load_agents", lambda _source: ["tool"])
    refreshed_child_agents: list[str] | None = None

    async def refresh() -> AgentRefreshResult:
        nonlocal refreshed_child_agents
        refreshed_child_agents = list(fast.agents["main"].get("child_agents") or [])
        state.active_agents["tool"] = cast("AgentProtocol", _Agent("tool"))
        return AgentRefreshResult(changed=True)

    await fast._apply_card_tool_cli_option(state, refresh)

    assert refreshed_child_agents == ["tool"]


@pytest.mark.asyncio
async def test_start_server_preserves_existing_optional_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fast = FastAgent("TestAgent", parse_cli_args=False)
    original_args = argparse.Namespace(
        quiet=False,
        model=None,
        agent="main",
        reload=False,
        watch=False,
        card_tools=None,
    )
    fast.args = original_args
    captured_args: list[argparse.Namespace] = []

    @asynccontextmanager
    async def fake_run():
        captured_args.append(argparse.Namespace(**vars(fast.args)))
        yield None

    monkeypatch.setattr(fast, "run", fake_run)

    await fast.start_server(transport="http")

    assert fast.args is original_args
    assert captured_args
    assert captured_args[0].model is None
    assert captured_args[0].host == "127.0.0.1"
    assert captured_args[0].agent == "main"
    assert captured_args[0].reload is False
    assert captured_args[0].watch is False
    assert captured_args[0].card_tools is None
