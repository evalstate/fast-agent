"""Ownership boundaries for global, local and nested session bindings."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from fast_agent import context
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.subagent_tool import _create_child_session
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.config import Settings
from fast_agent.core.harness import HarnessSessions
from fast_agent.hooks.hook_context import HookContext
from fast_agent.hooks.session_history import save_session_history
from fast_agent.mcp.prompt import Prompt
from fast_agent.session import (
    SessionChildLinkSnapshot,
    SessionManager,
    get_active_session_manager,
    set_session_manager,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(params=["no-home", "history-off"])
def disabled(request: pytest.FixtureRequest) -> Settings:
    settings = Settings(session_history=request.param != "history-off")
    settings._fast_agent_no_home = request.param == "no-home"
    return settings


@pytest.mark.asyncio
async def test_disabled_global_context_releases_previous_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: Settings
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(context, "_global_context", None)
    monkeypatch.setattr(context, "configure_otel", AsyncMock())
    monkeypatch.setattr(context, "configure_logger", AsyncMock())
    monkeypatch.setattr(context.LoggingConfig, "shutdown", AsyncMock())
    original = await context.initialize_context(Settings(), store_globally=True)
    manager = original.session_manager
    assert manager is not None
    session = manager.create_session()
    replacement = await context.initialize_context(disabled, store_globally=True)
    assert replacement.session_manager is None
    assert not manager.is_session_owned(session.directory)
    with pytest.raises(RuntimeError, match="No active session manager"):
        get_active_session_manager()

    # A legacy registration during the disabled context must not survive teardown.
    set_session_manager(manager)
    await context.cleanup_context()
    with pytest.raises(RuntimeError, match="No active session manager"):
        get_active_session_manager()


@pytest.mark.asyncio
async def test_disabled_agent_never_borrows_a_global_session_or_initializes_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: Settings
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(context, "_global_context", None)
    manager = SessionManager(cwd=tmp_path)
    set_session_manager(manager)
    parent = manager.create_session()
    agent = ToolAgent(AgentConfig("worker"), context=context.Context(config=disabled))
    message = Prompt.user("private")
    await save_session_history(
        HookContext(
            runner=SimpleNamespace(iteration=1, request_params=None),
            agent=agent,
            message=message,
            message_history_override=[message],
            hook_type="after_turn_complete",
        )
    )
    assert context.get_initialized_context() is None
    assert parent.load_snapshot().is_empty
    child = _create_child_session(agent, alias_slug="task", label="Task", task_preview="private")
    assert child is None
    assert not manager.list_child_sessions(parent)
    assert manager.owns_session(parent)


def test_disabled_workflow_does_not_resolve_a_global_trajectory_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disabled: Settings
) -> None:
    from fast_agent.agents.workflow.agents_as_tools_agent import AgentsAsToolsAgent
    from fast_agent.mcp_server_registry import ServerRegistry

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(context, "_global_context", None)
    manager = SessionManager(cwd=tmp_path)
    set_session_manager(manager)
    workflow = AgentsAsToolsAgent(
        AgentConfig("parent"),
        agents=[],
        context=context.Context(config=disabled, server_registry=ServerRegistry(config=disabled)),
    )

    assert workflow._resolve_trajectory_session("child") is None
    assert context.get_initialized_context() is None
    assert manager.current_session is None


@pytest.mark.asyncio
async def test_harness_close_releases_nested_handle_not_same_id_root(tmp_path: Path) -> None:
    manager = SessionManager(cwd=tmp_path)
    probe = SessionManager(cwd=tmp_path)
    try:
        parent = manager.create_session_with_id("shared")
        child = manager.create_child_session(
            parent,
            SessionChildLinkSnapshot(parent_session_id=parent.session_id, parent_agent_name="main"),
            session_id=parent.session_id,
        )
        child.set_title("Keep child")
        sessions = HarnessSessions(
            create_instance=AsyncMock(return_value=SimpleNamespace(agents={})),
            dispose_instance=AsyncMock(),
            create_persisted_session=AsyncMock(return_value=(manager, child)),
        )
        await sessions.create(child.session_id)
        await sessions.close(child.session_id)
        assert child.directory.is_dir()
        assert not probe.is_session_owned(child.directory)
        assert probe.is_session_owned(parent.directory)
    finally:
        manager.close()
        probe.close()
