from __future__ import annotations

import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.context import Context
from fast_agent.core.exit_status import ExitStatus, exit_status
from fast_agent.hooks.hook_context import HookContext
from fast_agent.hooks.session_history import _session_history_context, save_session_history
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

if TYPE_CHECKING:
    from fast_agent.session.identity import SessionSaveIdentity


class _Session:
    def __init__(
        self,
        session_id: str,
        metadata: dict[str, object],
        *,
        manager: _Manager | None = None,
    ) -> None:
        from datetime import datetime, timezone

        from fast_agent.session.session_manager import HandleState
        from fast_agent.session.snapshot import (
            SessionContinuationSnapshot,
            SessionMetadataSnapshot,
            SessionSnapshot,
        )

        now = datetime(2024, 1, 1, tzinfo=timezone.utc)
        meta = dict(metadata)
        cwd = meta.pop("cwd", None)
        title = meta.pop("title", None)
        self.manager = manager
        self.state = HandleState.OPEN
        self.snapshot = SessionSnapshot(
            session_id=session_id,
            created_at=now,
            last_activity=now,
            continuation=SessionContinuationSnapshot(cwd=cwd if isinstance(cwd, str) else None),
            metadata=SessionMetadataSnapshot(
                title=title if isinstance(title, str) else None,
                extras=cast("Any", meta),
            ),
        )

    @property
    def session_id(self) -> str:
        return self.snapshot.session_id

    def patch_snapshot(self, fn: Any) -> Any:
        fn(self.snapshot)
        return self.snapshot


class _Manager:
    def __init__(self, label: str) -> None:
        self.label = label
        self.workspace_dir = Path.cwd().resolve()
        self.retain_multiple = False
        self.current_session: _Session | None = None
        self.saved_agents: list[object] = []
        self.saved_identities: list[SessionSaveIdentity | None] = []
        self.saved_resolved_prompts: list[dict[str, str] | None] = []
        self.saved_checkpoints: list[bool] = []

    def set_current_session(self, session: _Session) -> None:
        self.current_session = session

    def create_session(
        self,
        *,
        metadata: dict[str, object] | None = None,
    ) -> _Session:
        self.current_session = _Session("session-auto", metadata or {}, manager=self)
        return self.current_session

    def create_session_with_id(
        self,
        session_id: str,
        metadata: dict[str, object] | None = None,
    ) -> _Session:
        self.current_session = _Session(session_id, metadata or {}, manager=self)
        return self.current_session

    def acquire_session_for_id(
        self,
        session_id: str,
        *,
        metadata: dict[str, object] | None = None,
        activate: bool = True,
    ) -> tuple[_Session, bool]:
        session = _Session(session_id, metadata or {}, manager=self)
        if activate:
            self.current_session = session
        return session, True

    async def save_current_session(
        self,
        agent: object,
        filename: str | None = None,
        *,
        agent_registry=None,
        identity: SessionSaveIdentity | None = None,
        resolved_prompts: dict[str, str] | None = None,
        checkpoint: bool = False,
    ) -> str | None:
        del filename, agent_registry
        self.saved_agents.append(agent)
        self.saved_identities.append(identity)
        self.saved_resolved_prompts.append(resolved_prompts)
        self.saved_checkpoints.append(checkpoint)
        return "history.json"


class _Agent:
    def __init__(
        self,
        *,
        acp_context: object,
        history: list[PromptMessageExtended],
        session_manager: _Manager | None = None,
        use_history: bool = True,
    ) -> None:
        self.name = "main"
        self.config = AgentConfig(
            name=self.name,
            tool_only=False,
            model="passthrough",
            use_history=use_history,
        )
        self.context = Context.model_construct(
            acp=acp_context,
            session_manager=session_manager,
        )
        self.message_history = history
        self.usage_accumulator = None
        self.llm = None
        self.agent_registry = None

    def load_message_history(self, messages: list[PromptMessageExtended] | None) -> None:
        self.message_history = messages or []

    def get_agent(self, name: str):
        del name
        return None


@pytest.mark.skipif(os.name == "nt", reason="POSIX permits deleting the process cwd")
def test_non_acp_session_context_uses_manager_workspace_when_process_cwd_is_deleted(
    tmp_path: Path,
) -> None:
    previous_cwd = Path.cwd()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manager = _Manager("workspace")
    manager.workspace_dir = workspace.resolve()
    history = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello")],
        )
    ]
    agent = _Agent(acp_context=None, history=history, session_manager=manager)
    ctx = HookContext(
        runner=SimpleNamespace(iteration=1, request_params=None),
        agent=agent,
        message=history[-1],
        hook_type="after_tool_loop_iteration",
    )

    try:
        os.chdir(workspace)
        shutil.rmtree(workspace)
        workspace.mkdir()

        session_context = _session_history_context(ctx)

        assert session_context.session_cwd == manager.workspace_dir
        assert session_context.session_manager is manager
    finally:
        os.chdir(previous_cwd)


@pytest.mark.asyncio
async def test_save_session_history_uses_app_store_for_app_scoped_acp_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    workspace_manager = _Manager("workspace")
    workspace_manager.workspace_dir = workspace.resolve()
    app_manager = _Manager("app")
    session_info_updates: list[dict[str, object]] = []

    def fail_get_session_manager(**_kwargs: object) -> object:
        raise AssertionError("session history should use the manager from agent context")

    async def fake_send_session_info_update(**kwargs: object) -> None:
        session_info_updates.append(dict(kwargs))

    monkeypatch.setattr(
        "fast_agent.hooks.session_history.get_current_context",
        fail_get_session_manager,
    )
    monkeypatch.setattr(
        "fast_agent.hooks.session_history.get_session_manager",
        fail_get_session_manager,
    )

    acp_context = SimpleNamespace(
        session_id="s-1",
        session_cwd=str(workspace.resolve()),
        session_store_scope="app",
        session_store_cwd=None,
        resolved_instructions_snapshot=lambda: {"main": "Resolved ACP prompt"},
        send_session_info_update=fake_send_session_info_update,
    )
    history = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello")],
        )
    ]
    agent = _Agent(
        acp_context=acp_context,
        history=history,
        session_manager=app_manager,
    )
    ctx = HookContext(
        runner=SimpleNamespace(iteration=1, request_params=None),
        agent=agent,
        message=agent.message_history[-1],
        hook_type="after_turn_complete",
    )

    await save_session_history(ctx)

    assert workspace_manager.current_session is None
    current_session = app_manager.current_session
    assert current_session is not None
    assert current_session.snapshot.continuation.cwd == str(workspace.resolve())
    assert len(app_manager.saved_identities) == 1
    identity = app_manager.saved_identities[0]
    assert identity is not None
    assert identity.session_store_scope == "app"
    assert identity.session_cwd == workspace.resolve()
    assert app_manager.saved_resolved_prompts == [{"main": "Resolved ACP prompt"}]
    saved_agent = cast("Any", app_manager.saved_agents[0])
    assert saved_agent.name == "main"
    assert saved_agent.message_history == history
    assert saved_agent.list_attached_mcp_servers() == []
    assert saved_agent.agent_backed_tools == {}
    with pytest.raises(AttributeError):
        object.__getattribute__(saved_agent, "unknown_session_history_proxy_attribute")
    assert session_info_updates == [{"updated_at": "2024-01-01T00:00:00+00:00"}]
    # Turn boundaries save at full fidelity; tool-loop iterations checkpoint.
    assert app_manager.saved_checkpoints == [False]

    await save_session_history(
        HookContext(
            runner=SimpleNamespace(iteration=2, request_params=None),
            agent=agent,
            message=agent.message_history[-1],
            hook_type="after_tool_loop_iteration",
        )
    )

    assert app_manager.saved_checkpoints == [False, True]

    # A missing ACP binding must not silently write to the app store.
    agent.context.session_manager = None
    await save_session_history(ctx)
    assert app_manager.saved_checkpoints == [False, True]


@pytest.mark.asyncio
async def test_save_session_history_skips_agents_with_use_history_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _Manager("workspace")
    monkeypatch.setattr(
        "fast_agent.hooks.session_history.get_current_context",
        lambda: SimpleNamespace(config=SimpleNamespace(session_history=True)),
    )

    history = [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="stateless answer")],
        )
    ]
    agent = _Agent(
        acp_context=None,
        history=history,
        session_manager=manager,
        use_history=False,
    )
    ctx = HookContext(
        runner=SimpleNamespace(iteration=1, request_params=None),
        agent=agent,
        message=agent.message_history[-1],
        hook_type="after_turn_complete",
    )

    await save_session_history(ctx)

    assert manager.saved_agents == []


@pytest.mark.asyncio
async def test_save_session_history_skips_request_use_history_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _Manager("workspace")
    monkeypatch.setattr(
        "fast_agent.hooks.session_history.get_current_context",
        lambda: SimpleNamespace(config=SimpleNamespace(session_history=True)),
    )

    history = [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="one-shot answer")],
        )
    ]
    agent = _Agent(acp_context=None, history=history, session_manager=manager)
    ctx = HookContext(
        runner=SimpleNamespace(iteration=1, request_params=RequestParams(use_history=False)),
        agent=agent,
        message=agent.message_history[-1],
        hook_type="after_turn_complete",
    )

    await save_session_history(ctx)

    assert manager.saved_agents == []


@pytest.mark.asyncio
async def test_failed_turn_boundary_save_is_shown_but_failed_checkpoint_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shown: list[str] = []

    class _FailingManager(_Manager):
        def create_session(self, *, metadata: dict[str, object] | None = None) -> _Session:
            self.current_session = _Session("s-1", metadata or {}, manager=self)
            return self.current_session

        async def save_current_session(self, *args: object, **kwargs: object) -> str:
            raise RuntimeError("checkpoint is busy")

    monkeypatch.setattr(
        "fast_agent.hooks.session_history.get_current_context",
        lambda: SimpleNamespace(config=SimpleNamespace(session_history=True)),
    )
    monkeypatch.setattr(
        "fast_agent.hooks.hook_messages.show_hook_message",
        lambda _target, message, **_kwargs: shown.append(str(message)),
    )
    history = [PromptMessageExtended(role="user", content=[TextContent(type="text", text="hi")])]
    agent = _Agent(acp_context=None, history=history, session_manager=_FailingManager("app"))

    status = ExitStatus("auto")
    token = exit_status.set(status)
    try:
        for hook_type in ("after_tool_loop_iteration", "after_turn_complete"):
            await save_session_history(
                HookContext(
                    runner=SimpleNamespace(iteration=1, request_params=None),
                    agent=agent,
                    message=history[-1],
                    hook_type=hook_type,
                )
            )
            if hook_type == "after_tool_loop_iteration":
                assert not status.blockers
    finally:
        exit_status.reset(token)

    assert "session.save" in status.blockers

    assert shown == ["session not saved: checkpoint is busy"]


@pytest.mark.asyncio
async def test_m7_skipped_save_returns_early_without_reporting_resume_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M7: When save_current_session returns None (skipped/invalidated), hook returns early."""
    from fast_agent.integrations import herdr_session as hs

    class _SkippedManager(_Manager):
        def create_session(self, *, metadata: dict[str, object] | None = None) -> _Session:
            self.current_session = _Session("old-deleted", metadata or {}, manager=self)
            return self.current_session

        async def save_current_session(self, *args: object, **kwargs: object) -> str | None:
            del args, kwargs
            return None

    reported: list[str] = []
    shown: list[str] = []
    acp_updates: list[dict[str, object]] = []

    class _RecordingAcp:
        session_id = "acp-old"
        session_cwd = None
        session_store_scope = "workspace"
        session_store_cwd = None

        def resolved_instructions_snapshot(self) -> dict[str, str]:
            return {}

        async def send_session_info_update(
            self,
            *,
            title: str | None | object = None,
            updated_at: str | None | object = None,
        ) -> None:
            acp_updates.append({"title": title, "updated_at": updated_at})

    monkeypatch.setattr(
        "fast_agent.hooks.session_history.get_current_context",
        lambda: SimpleNamespace(config=SimpleNamespace(session_history=True)),
    )
    monkeypatch.setattr(hs, "program_resume_configured", lambda: True)
    monkeypatch.setattr(hs, "report_program_resume_session", reported.append)
    monkeypatch.setattr(hs, "session_reporting_enabled", lambda: False)
    monkeypatch.setattr(
        "fast_agent.hooks.hook_messages.show_hook_message",
        lambda _target, message, **_kwargs: shown.append(str(message)),
    )

    history = [PromptMessageExtended(role="user", content=[TextContent(type="text", text="hi")])]
    agent = _Agent(acp_context=None, history=history, session_manager=_SkippedManager("app"))
    await save_session_history(
        HookContext(
            runner=SimpleNamespace(iteration=1, request_params=None),
            agent=agent,
            message=history[-1],
            hook_type="after_turn_complete",
        )
    )
    assert reported == []
    assert shown == []

    acp_agent = _Agent(
        acp_context=_RecordingAcp(),
        history=history,
        session_manager=_SkippedManager("app"),
    )
    await save_session_history(
        HookContext(
            runner=SimpleNamespace(iteration=1, request_params=None),
            agent=acp_agent,
            message=history[-1],
            hook_type="after_turn_complete",
        )
    )
    assert acp_updates == []
