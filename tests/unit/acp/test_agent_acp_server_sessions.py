from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, cast
from unittest.mock import AsyncMock

import pytest
from acp import PROTOCOL_VERSION
from acp.agent.router import build_agent_router
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    SessionModeState,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    UserMessageChunk,
)
from mcp_types import (
    Annotations,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    TextContent,
)

from fast_agent.acp.server.agent_acp_server import ACPSessionState, AgentACPServer
from fast_agent.acp.server.models import SessionStateInitialization
from fast_agent.acp.server.session_store import ACPServerSessionStore, SessionStoreHost
from fast_agent.constants import MCP_EVENTS_BLOCK_META
from fast_agent.core.agent_app import AgentApp
from fast_agent.core.agent_instance_factory import CallableAgentInstanceFactory
from fast_agent.core.fastagent import AgentInstance
from fast_agent.session import (
    SessionAgentSnapshot,
    SessionBusyError,
    SessionContinuationSnapshot,
    SessionHydrationResult,
    SessionHydrationWarning,
    SessionManager,
    SessionMetadataSnapshot,
    SessionSnapshot,
    StoredSession,
)
from fast_agent.types import PromptMessageExtended
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from acp import Client

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.mcp.message_roles import MessageRole
    from fast_agent.session import Session


class _Agent:
    instruction = ""
    usage_accumulator = None
    acp_commands: ClassVar[dict[str, object]] = {}

    def __init__(self) -> None:
        self.config = SimpleNamespace(default=False)
        self.context = SimpleNamespace(session_manager=None)
        self.message_history: list[object] = []

    def set_instruction(self, instruction: str) -> None:
        self.instruction = instruction

    def clear(self, *, clear_prompts: bool = False) -> None:
        self.message_history.clear()


def _build_instance(agent_names: list[str]) -> AgentInstance:
    agents = {name: cast("AgentProtocol", _Agent()) for name in agent_names}
    return AgentInstance(
        app=AgentApp(agents),
        agents=agents,
        registry_version=0,
    )


def _build_server(
    instance: AgentInstance,
    *,
    created_instance: AgentInstance | None = None,
) -> AgentACPServer:
    async def create_instance() -> AgentInstance:
        return created_instance or instance

    async def dispose_instance(_instance: AgentInstance) -> None:
        return None

    return AgentACPServer(
        bootstrap_instance=instance,
        create_instance=create_instance,
        dispose_instance=dispose_instance,
        server_name="test",
        permissions_enabled=False,
    )


def _prompt_message(role: MessageRole, text: str) -> PromptMessageExtended:
    return PromptMessageExtended(
        role=role,
        content=[TextContent(type="text", text=text)],
        stop_reason=LlmStopReason.END_TURN,
    )


@pytest.mark.asyncio
async def test_initialize_does_not_advertise_mcp_servers_without_mcp_agents() -> None:
    server = _build_server(_build_instance(["main"]))

    response = await server.initialize(protocol_version=1)

    assert response.agent_capabilities is not None
    mcp_capabilities = response.agent_capabilities.mcp_capabilities
    assert mcp_capabilities is not None
    assert mcp_capabilities.http is False
    assert mcp_capabilities.sse is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [
        {"protocolVersion": 0},
        {"protocolVersion": PROTOCOL_VERSION},
        {"protocolVersion": 2, "info": {"name": "editor", "version": "1"}, "capabilities": {}},
    ],
)
async def test_initialize_reports_supported_protocol_version(params: dict[str, Any]) -> None:
    server = _build_server(_build_instance(["main"]))
    router = build_agent_router(server, use_unstable_protocol=True)

    response = await router("initialize", params, is_notification=False)

    assert response.protocol_version == PROTOCOL_VERSION
    assert response.agent_info is not None
    assert response.agent_capabilities is not None


def test_build_history_updates_maps_supported_message_roles() -> None:
    store = ACPServerSessionStore(cast("SessionStoreHost", SimpleNamespace()))
    ignored = SimpleNamespace(
        role="system",
        content=[TextContent(type="text", text="ignored")],
    )

    updates = store.build_history_updates(
        [
            _prompt_message("user", "hello"),
            _prompt_message("assistant", "hi"),
            cast("PromptMessageExtended", ignored),
        ]
    )

    user, assistant = updates
    assert isinstance(user, UserMessageChunk) and isinstance(user.content, TextContentBlock)
    assert isinstance(assistant, AgentMessageChunk) and isinstance(
        assistant.content, TextContentBlock
    )
    assert user.content.text == "hello"
    assert assistant.content.text == "hi"


def test_history_replay_closes_calls_interrupted_before_a_result_was_saved() -> None:
    store = ACPServerSessionStore(cast("SessionStoreHost", SimpleNamespace()))
    call = CallToolRequest(method="tools/call", params=CallToolRequestParams(name="read_text_file"))
    request = PromptMessageExtended(role="assistant", tool_calls={"reused": call})
    updates = store.build_history_updates([request, request])
    starts = [item.tool_call_id for item in updates if isinstance(item, ToolCallStart)]
    results = [item for item in updates if isinstance(item, ToolCallProgress)]
    assert len(set(starts)) == 2
    assert [item.tool_call_id for item in results] == starts
    assert [item.status for item in results] == ["failed", "failed"]


def test_history_projection_correlates_reused_provider_ids_without_exposing_context() -> None:
    store = ACPServerSessionStore(cast("SessionStoreHost", SimpleNamespace()))
    internal = TextContent(
        type="text", text="private context", annotations=Annotations(audience=["assistant"])
    )
    generated = TextContent(
        type="text", text="private events", meta={MCP_EVENTS_BLOCK_META: {"task": "secret"}}
    )
    call = CallToolRequest(
        method="tools/call",
        params=CallToolRequestParams(name="read_text_file", arguments={"token": "secret"}),
    )
    history = [
        PromptMessageExtended(role="user", is_template=True, content=[internal]),
        PromptMessageExtended(role="user", content=[generated]),
        _prompt_message("user", "read two files"),
        PromptMessageExtended(role="assistant", tool_calls={"same-id": call}),
        PromptMessageExtended(
            role="user",
            content=[internal],
            tool_results={
                "same-id": CallToolResult(
                    content=[TextContent(type="text", text="file content"), internal, generated],
                    structured_content={"token": "secret"},
                ),
                "orphan": CallToolResult(content=[TextContent(type="text", text="orphan result")]),
            },
        ),
        PromptMessageExtended(role="assistant", tool_calls={"same-id": call}),
        PromptMessageExtended(
            role="user",
            tool_results={
                "same-id": CallToolResult(
                    content=[TextContent(type="text", text="not found")], is_error=True
                ),
            },
        ),
        _prompt_message("assistant", "all done"),
    ]

    updates = store.build_history_updates(history)
    user, first, first_result, second, second_result, reply = updates
    assert isinstance(user, UserMessageChunk)
    assert isinstance(reply, AgentMessageChunk)
    assert isinstance(first, ToolCallStart) and isinstance(second, ToolCallStart)
    assert isinstance(first_result, ToolCallProgress)
    assert isinstance(second_result, ToolCallProgress)
    assert first.tool_call_id == first_result.tool_call_id != second.tool_call_id
    assert second.tool_call_id == second_result.tool_call_id
    assert first_result.status == "completed"
    assert second_result.status == "failed"
    assert updates == store.build_history_updates(history)
    serialized = str([update.model_dump(exclude_none=True) for update in updates])
    assert "file content" in serialized
    assert "not found" in serialized
    assert all(text not in serialized for text in ("secret", "private", "orphan result"))


def test_extract_session_cwd_trims_metadata_value() -> None:
    assert ACPServerSessionStore.extract_session_cwd({"cwd": "  /workspace  "}) == "/workspace"
    assert ACPServerSessionStore.extract_session_cwd({"cwd": "  "}) is None


def test_legacy_session_cwd_trims_string_workspace_dir(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manager = SimpleNamespace(
        workspace_dir=f"  {workspace}  ",
        base_dir=tmp_path / ".fast-agent" / "sessions",
    )

    assert ACPServerSessionStore.legacy_session_cwd(manager) == str(workspace.resolve())


def _hydration_result(
    *,
    session: object,
    session_id: str,
    active_agent: str | None,
    loaded_agents: dict[str, Path] | None = None,
    restored_prompts: dict[str, str] | None = None,
    prompts: dict[str, str] | None = None,
) -> SessionHydrationResult:
    now = datetime.now()
    snapshot_agents = {
        agent_name: SessionAgentSnapshot(resolved_prompt=prompt)
        for agent_name, prompt in (prompts or {}).items()
    }
    return SessionHydrationResult(
        session=cast("Any", session),
        snapshot=SessionSnapshot(
            session_id=session_id,
            created_at=now,
            last_activity=now,
            continuation=SessionContinuationSnapshot(agents=snapshot_agents),
        ),
        loaded_agents=loaded_agents or {},
        restored_prompts=restored_prompts or {},
        skipped_agents=[],
        missing_history_files=[],
        active_agent=active_agent,
    )


@dataclass(frozen=True, slots=True)
class _LabeledStoredSession(StoredSession):
    label: str | None = None


def _stored_session(
    name: str,
    *,
    last_activity: datetime | None = None,
    cwd: str | None = None,
    title: str | None = None,
    label: str | None = None,
    **extras: Any,
) -> _LabeledStoredSession:
    now = datetime(2026, 1, 1, 12, 0, 0)
    snapshot = SessionSnapshot(
        session_id=name,
        created_at=now,
        last_activity=last_activity or now,
        metadata=SessionMetadataSnapshot(title=title, extras=extras),
        continuation=SessionContinuationSnapshot(cwd=cwd),
    )
    return _LabeledStoredSession(
        directory=Path("/workspace/.fast-agent/sessions") / name,
        snapshot=snapshot,
        label=label,
    )


def _persisted(
    label: str | None = None,
    *,
    last_activity: datetime | None = None,
    **metadata: Any,
) -> _LabeledStoredSession:
    """A persisted session as returned by a session manager lookup."""
    return _stored_session("s-1", last_activity=last_activity, label=label, **metadata)


class _SessionStore:
    """Fake session manager that serves (at most) one persisted session named ``s-1``."""

    def __init__(
        self,
        workspace: Path = Path("/workspace"),
        *,
        session: Any = None,
        sessions: list[StoredSession] | None = None,
        base_dir: Path | None = None,
    ) -> None:
        self.workspace_dir = workspace
        self.base_dir = base_dir or workspace / ".fast-agent" / "sessions"
        self.session = session
        self.sessions = sessions or []

    def resolve_session_name(self, name: str) -> str:
        return name

    def read_session(self, name: str) -> Any:
        assert name == "s-1"
        return self.session

    def load_session(self, name: str) -> Any:
        return self.read_session(name)

    def list_sessions(self) -> list[StoredSession]:
        return self.sessions


@dataclass
class _LoadHarness:
    """Patch session-state setup, session-manager lookup, and hydration for load_session."""

    server: AgentACPServer
    session_state: ACPSessionState
    request_store: Any
    app_store: Any = None
    expected_cwd: str | None = None
    active_agent: str = "main"
    hydration: dict[str, Any] = field(default_factory=dict)
    manager_calls: list[tuple[Any, Any, bool]] = field(default_factory=list)
    hydrate_calls: list[tuple[Any, str | None]] = field(default_factory=list)

    @property
    def hydrated_labels(self) -> list[str]:
        return [session.label for session, _ in self.hydrate_calls]

    def install(self, monkeypatch: pytest.MonkeyPatch) -> _LoadHarness:
        harness = self

        async def initialize_session_state(
            session_id: str, *, cwd: str, mcp_servers: list[Any]
        ) -> SessionStateInitialization:
            del session_id, mcp_servers
            if harness.expected_cwd is not None:
                assert cwd == harness.expected_cwd
            return SessionStateInitialization(
                harness.session_state,
                SessionModeState(available_modes=[], current_mode_id="main"),
                False,
            )

        def get_session_manager(
            *, cwd: Any = None, home_override: Any = None, respect_env_override: bool = True
        ) -> Any:
            harness.manager_calls.append((cwd, home_override, respect_env_override))
            if cwd is None and harness.app_store is not None:
                return harness.app_store
            return harness.request_store

        class _Hydrator:
            def hydrate_session(
                self, *, session: Any, agents: Any, fallback_agent_name: str | None
            ) -> SessionHydrationResult:
                del agents
                harness.hydrate_calls.append((session, fallback_agent_name))
                return _hydration_result(
                    session=session,
                    session_id="s-1",
                    active_agent=harness.active_agent,
                    **harness.hydration,
                )

        monkeypatch.setattr(self.server, "_initialize_session_state", initialize_session_state)
        monkeypatch.setattr(self.server, "_get_session_manager", get_session_manager)
        monkeypatch.setattr("fast_agent.acp.server.session_store.SessionHydrator", _Hydrator)
        return self


def _load_harness(
    *,
    state_agents: list[str] | None = None,
    state: dict[str, Any] | None = None,
    **kwargs: Any,
) -> _LoadHarness:
    primary_instance = _build_instance(["main"])
    instance = _build_instance(state_agents) if state_agents else primary_instance
    session_state = ACPSessionState(session_id="s-1", instance=instance, **(state or {}))
    return _LoadHarness(
        server=_build_server(primary_instance), session_state=session_state, **kwargs
    )


@pytest.mark.asyncio
async def test_load_session_falls_back_when_primary_agent_was_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _load_harness(
        state_agents=["renamed"],
        request_store=_SessionStore(session=_persisted()),
        active_agent="renamed",
    )
    await harness.server.initialize(protocol_version=1)
    harness.install(monkeypatch)

    response = await harness.server.load_session(cwd="/workspace", session_id="s-1", mcp_servers=[])

    assert response is not None
    assert response.modes is not None
    assert [fallback for _, fallback in harness.hydrate_calls] == ["renamed"]
    assert harness.session_state.current_agent_name == "renamed"
    assert response.modes.current_mode_id == "renamed"


@pytest.mark.asyncio
async def test_new_session_recomputes_primary_agent_for_new_instances(tmp_path: Path) -> None:
    primary_instance = _build_instance(["main"])
    refreshed_instance = _build_instance(["renamed"])
    server = _build_server(primary_instance, created_instance=refreshed_instance)
    await server.initialize(protocol_version=1)

    response = await server.new_session(
        cwd=str(tmp_path.resolve()),
        mcp_servers=[],
    )

    assert response.modes is not None
    assert response.modes.current_mode_id == "renamed"
    assert server.primary_agent_name == "renamed"
    session_state = server._session_state[response.session_id]
    assert session_state.current_agent_name == "renamed"


@pytest.mark.asyncio
async def test_initialize_session_state_reports_state_ownership_atomically(tmp_path: Path) -> None:
    server = _build_server(_build_instance(["main"]))

    first = await server._initialize_session_state(
        "s-1",
        cwd=str(tmp_path),
        mcp_servers=[],
    )
    second = await server._initialize_session_state(
        "s-1",
        cwd=str(tmp_path),
        mcp_servers=[],
    )

    assert first.created is True
    assert second.created is False
    assert first.session_state is second.session_state


@pytest.mark.asyncio
async def test_initialize_session_state_rolls_back_newly_published_state_on_setup_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server = _build_server(_build_instance(["main"]))

    async def fail_overlay(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise RuntimeError("MCP setup failed")

    monkeypatch.setattr(server._session_runtime, "_apply_session_mcp_overlay", fail_overlay)

    with pytest.raises(RuntimeError, match="MCP setup failed"):
        await server._initialize_session_state("s-1", cwd=str(tmp_path), mcp_servers=[])

    assert "s-1" not in server._session_state
    assert "s-1" not in server.sessions


@pytest.mark.asyncio
async def test_initialize_session_state_keeps_reused_state_when_setup_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server = _build_server(_build_instance(["main"]))
    first = await server._initialize_session_state("s-1", cwd=str(tmp_path), mcp_servers=[])

    async def fail_overlay(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise RuntimeError("MCP setup failed")

    monkeypatch.setattr(server._session_runtime, "_apply_session_mcp_overlay", fail_overlay)

    with pytest.raises(RuntimeError, match="MCP setup failed"):
        await server._initialize_session_state("s-1", cwd=str(tmp_path), mcp_servers=[])

    assert server._session_state["s-1"] is first.session_state
    assert server.sessions["s-1"] is first.session_state.instance


@pytest.mark.asyncio
async def test_initialize_session_state_serializes_setup_before_reuse(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    server = _build_server(_build_instance(["main"]))
    setup_started = asyncio.Event()
    allow_setup = asyncio.Event()

    async def block_overlay(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        setup_started.set()
        await allow_setup.wait()

    monkeypatch.setattr(server._session_runtime, "_apply_session_mcp_overlay", block_overlay)

    first_task = asyncio.create_task(
        server._initialize_session_state("s-1", cwd=str(tmp_path), mcp_servers=[])
    )
    await setup_started.wait()
    second_task = asyncio.create_task(
        server._initialize_session_state("s-1", cwd=str(tmp_path), mcp_servers=[])
    )
    await asyncio.sleep(0)
    assert not second_task.done()

    allow_setup.set()
    first, second = await asyncio.gather(first_task, second_task)

    assert first.created is True
    assert second.created is False


@pytest.mark.asyncio
async def test_load_and_resume_do_not_interrupt_a_live_session_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _load_harness(request_store=_SessionStore(session=_persisted()))
    server = harness.server
    await server.initialize(protocol_version=1)
    harness.install(monkeypatch)
    replay_started = asyncio.Event()
    allow_replay = asyncio.Event()

    async def block_replay(*args: Any, **kwargs: Any) -> None:
        replay_started.set()
        await allow_replay.wait()

    monkeypatch.setattr(server._session_store, "hydrate_session_state", block_replay)
    load = asyncio.create_task(server.load_session(cwd="/workspace", session_id="s-1"))
    try:
        await asyncio.wait_for(replay_started.wait(), timeout=2)
        with pytest.raises(RequestError) as exc_info:
            await server.resume_session(cwd="/workspace", session_id="s-1")
        assert exc_info.value.code == -31900
        assert exc_info.value.data == {
            "sessionId": "s-1",
            "reason": "Session has another request in progress",
        }
    finally:
        allow_replay.set()
        await load


@pytest.mark.asyncio
async def test_load_session_does_not_rollback_state_reused_by_another_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _load_harness(request_store=_SessionStore(session=_persisted()))
    await harness.server.initialize(protocol_version=1)
    harness.install(monkeypatch)
    server, session_state = harness.server, harness.session_state
    instance = session_state.instance
    server._session_state["s-1"] = session_state
    server.sessions["s-1"] = instance

    async def hydration_failure(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise RuntimeError("hydration failed")

    rollback_calls: list[str] = []

    async def rollback(session_id: str) -> None:
        rollback_calls.append(session_id)

    monkeypatch.setattr(server, "_rollback_session_initialization", rollback)
    monkeypatch.setattr(server._session_store, "hydrate_session_state", hydration_failure)

    with pytest.raises(RuntimeError, match="hydration failed"):
        await server.load_session(cwd="/workspace", session_id="s-1", mcp_servers=[])

    assert rollback_calls == []
    assert server._session_state["s-1"] is session_state
    assert server.sessions["s-1"] is instance


@pytest.mark.asyncio
async def test_load_session_uses_request_cwd_for_session_manager(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    harness = _load_harness(
        request_store=_SessionStore(workspace, session=_persisted(cwd=str(workspace.resolve()))),
        expected_cwd=str(workspace.resolve()),
    )
    await harness.server.initialize(protocol_version=1)
    harness.install(monkeypatch)

    response = await harness.server.load_session(
        cwd=str(workspace), session_id="s-1", mcp_servers=[]
    )

    assert response is not None
    assert harness.manager_calls == [
        (workspace.resolve(), None, True),
        (None, None, True),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("restored_prompts", "expected_instruction"),
    [
        pytest.param(
            {"main": "Persisted session prompt"},
            "Persisted session prompt",
            id="applies-restored-prompt",
        ),
        pytest.param(None, "Current runtime prompt", id="keeps-prompt-when-not-restored"),
    ],
)
async def test_load_session_caches_prompt_only_when_hydrator_restored_it(
    monkeypatch: pytest.MonkeyPatch,
    restored_prompts: dict[str, str] | None,
    expected_instruction: str,
) -> None:
    harness = _load_harness(
        request_store=_SessionStore(session=_persisted()),
        state={"resolved_instructions": {"main": "Current runtime prompt"}},
        hydration={
            "restored_prompts": restored_prompts,
            "prompts": {"main": "Persisted session prompt"},
        },
    )
    await harness.server.initialize(protocol_version=1)
    harness.install(monkeypatch)

    response = await harness.server.load_session(cwd="/workspace", session_id="s-1", mcp_servers=[])

    assert response is not None
    assert harness.session_state.resolved_instructions["main"] == expected_instruction


def _patch_session_managers(
    monkeypatch: pytest.MonkeyPatch, server: AgentACPServer, request_store: Any, app_store: Any
) -> list[tuple[Any, Any, bool]]:
    """Serve ``request_store`` for cwd-scoped lookups and ``app_store`` otherwise."""
    calls: list[tuple[Any, Any, bool]] = []

    def get_session_manager(
        *, cwd: Any = None, home_override: Any = None, respect_env_override: bool = True
    ) -> Any:
        calls.append((cwd, home_override, respect_env_override))
        return request_store if cwd is not None else app_store

    monkeypatch.setattr(server, "_get_session_manager", get_session_manager)
    return calls


@pytest.mark.asyncio
async def test_list_sessions_keeps_legacy_sessions_when_cwd_matches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)
    workspace = tmp_path / "workspace"
    sessions: list[StoredSession] = [
        _stored_session("legacy"),
        _stored_session("explicit", cwd=str(workspace.resolve())),
        _stored_session("other", cwd=str((tmp_path / "other").resolve())),
    ]

    class _LegacyManager:
        """No workspace_dir: the legacy workspace is derived from base_dir."""

        base_dir = workspace / ".fast-agent" / "sessions"

        def list_sessions(self) -> list[StoredSession]:
            return sessions

    manager = _LegacyManager()
    _patch_session_managers(monkeypatch, server, manager, manager)

    response = await server.list_sessions(cwd=str(workspace))

    assert [session.session_id for session in response.sessions] == ["legacy", "explicit"]
    assert [session.cwd for session in response.sessions] == [
        str(workspace.resolve()),
        str(workspace.resolve()),
    ]


@pytest.mark.asyncio
async def test_list_sessions_uses_manager_workspace_for_legacy_sessions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)
    workspace = tmp_path / "workspace"
    manager = _SessionStore(
        workspace,
        base_dir=tmp_path / "custom-env" / "sessions",
        sessions=[
            _stored_session("legacy"),
            _stored_session("other", cwd=str((tmp_path / "other").resolve())),
        ],
    )
    _patch_session_managers(monkeypatch, server, manager, manager)

    response = await server.list_sessions(cwd=str(workspace))

    assert [session.session_id for session in response.sessions] == ["legacy"]
    assert [session.cwd for session in response.sessions] == [str(workspace.resolve())]


@pytest.mark.asyncio
async def test_list_sessions_uses_request_cwd_for_session_manager(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manager = _SessionStore(workspace, sessions=[_stored_session("workspace-session")])
    manager_calls = _patch_session_managers(monkeypatch, server, manager, manager)

    response = await server.list_sessions(cwd=str(workspace))

    assert [session.session_id for session in response.sessions] == ["workspace-session"]
    assert manager_calls == [
        (workspace.resolve(), None, True),
        (None, None, True),
    ]


@pytest.mark.asyncio
async def test_load_session_prefers_workspace_duplicate_session_across_stores(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    def store(label: str, last_activity: datetime, **metadata: Any) -> _SessionStore:
        session = _persisted(label, last_activity=last_activity, **metadata)
        return _SessionStore(workspace, session=session, base_dir=workspace / f"{label}-sessions")

    harness = _load_harness(
        request_store=store(
            "workspace", datetime(2024, 1, 1, 10, 0, 0), cwd=str(workspace.resolve())
        ),
        app_store=store("app", datetime(2024, 1, 1, 11, 0, 0)),
        expected_cwd=str(workspace.resolve()),
    )
    await harness.server.initialize(protocol_version=1)
    harness.install(monkeypatch)

    response = await harness.server.load_session(
        cwd=str(workspace), session_id="s-1", mcp_servers=[]
    )

    assert response is not None
    assert harness.hydrated_labels == ["workspace"]


@pytest.mark.asyncio
async def test_load_session_marks_selected_manager_session_current(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    now = datetime.now()
    candidate_session = _stored_session(
        "s-1",
        last_activity=now,
        cwd=str(workspace.resolve()),
        label="candidate",
    )
    loaded_session = _stored_session(
        "s-1",
        last_activity=now,
        cwd=str(workspace.resolve()),
        label="loaded",
    )

    class _CurrentSessionStore(_SessionStore):
        current_session: Any = None

        def load_session(self, name: str) -> Any:
            assert name == "s-1"
            self.current_session = loaded_session
            return loaded_session

    manager = _CurrentSessionStore(workspace, session=candidate_session)
    harness = _load_harness(request_store=manager)
    await harness.server.initialize(protocol_version=1)
    harness.install(monkeypatch)

    response = await harness.server.load_session(
        cwd=str(workspace.resolve()), session_id="s-1", mcp_servers=[]
    )

    assert response is not None
    assert manager.current_session is loaded_session
    assert harness.hydrated_labels == ["loaded"]


@pytest.mark.asyncio
async def test_list_sessions_prefers_workspace_duplicate_session_across_stores(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    cwd = str(workspace.resolve())
    workspace_session = _stored_session(
        "s-1", last_activity=datetime(2024, 1, 1, 10, 0, 0), cwd=cwd, title="Workspace copy"
    )
    app_session = _stored_session(
        "s-1", last_activity=datetime(2024, 1, 1, 11, 0, 0), cwd=cwd, title="App copy"
    )

    def store(label: str, session: StoredSession) -> _SessionStore:
        return _SessionStore(
            workspace, base_dir=workspace / f"{label}-sessions", sessions=[session]
        )

    _patch_session_managers(
        monkeypatch, server, store("workspace", workspace_session), store("app", app_session)
    )

    response = await server.list_sessions(cwd=str(workspace))

    assert len(response.sessions) == 1
    assert response.sessions[0].session_id == "s-1"
    assert response.sessions[0].title == "Workspace copy"
    assert response.sessions[0].updated_at == workspace_session.snapshot.last_activity.isoformat()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workspace_hit",
    [
        pytest.param(False, id="workspace-store-misses"),
        pytest.param(True, id="workspace-duplicate-cwd-mismatches"),
    ],
)
async def test_load_session_falls_back_to_app_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    workspace_hit: bool,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    other_workspace = tmp_path / "other"
    other_workspace.mkdir()
    workspace_session = _persisted(cwd=str(other_workspace.resolve())) if workspace_hit else None
    app_cwd = str(workspace.resolve()) if workspace_hit else None
    harness = _load_harness(
        request_store=_SessionStore(workspace, session=workspace_session),
        app_store=_SessionStore(tmp_path / "server", session=_persisted("app", cwd=app_cwd)),
        expected_cwd=str(workspace.resolve()),
    )
    await harness.server.initialize(protocol_version=1)
    harness.install(monkeypatch)

    response = await harness.server.load_session(
        cwd=str(workspace), session_id="s-1", mcp_servers=[]
    )

    assert response is not None
    assert harness.hydrated_labels == ["app"]
    assert harness.session_state.session_store_scope == "app"
    assert harness.session_state.session_store_cwd is None


@pytest.mark.asyncio
async def test_load_session_rejects_noncanonical_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary_instance = _build_instance(["main"])
    server = _build_server(primary_instance)
    await server.initialize(protocol_version=1)
    requested_ids: list[str] = []

    class _Manager:
        workspace_dir = Path("/workspace")
        base_dir = workspace_dir / ".fast-agent" / "sessions"

        def resolve_session_name(self, name: str) -> str:
            requested_ids.append(name)
            return "s-1"

        def read_session(self, name: str) -> Any:
            assert name == "1"
            return None

    def fake_get_session_manager(
        *,
        cwd: Any = None,
        home_override: Any = None,
        respect_env_override: bool = True,
    ) -> Any:
        del cwd, home_override, respect_env_override
        return _Manager()

    monkeypatch.setattr(server, "_get_session_manager", fake_get_session_manager)

    with pytest.raises(RequestError, match="Resource not found") as exc_info:
        await server.load_session(
            cwd="/workspace",
            session_id="1",
            mcp_servers=[],
        )

    assert exc_info.value.data == {"sessionId": "1"}
    assert requested_ids == []


@pytest.mark.asyncio
async def test_list_sessions_rejects_relative_cwd() -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)

    with pytest.raises(RequestError) as exc_info:
        await server.list_sessions(cwd="relative/path")

    assert exc_info.value.code == -32602


@pytest.mark.asyncio
async def test_list_sessions_rejects_invalid_cursor() -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)

    with pytest.raises(RequestError) as exc_info:
        await server.list_sessions(cursor="not-a-valid-cursor")

    assert exc_info.value.code == -32602


@pytest.mark.asyncio
async def test_list_sessions_rejects_boolean_cursor_offset() -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)
    payload = json.dumps({"version": 1, "offset": True}, separators=(",", ":")).encode("utf-8")
    cursor = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")

    with pytest.raises(RequestError) as exc_info:
        await server.list_sessions(cursor=cursor)

    assert exc_info.value.code == -32602


@pytest.mark.asyncio
async def test_set_session_mode_reports_unknown_session() -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)

    with pytest.raises(RequestError) as exc_info:
        await server.set_session_mode(session_id="missing", mode_id="main")

    assert exc_info.value.code == -32002
    assert exc_info.value.data == {"sessionId": "missing"}


@pytest.mark.asyncio
async def test_set_session_mode_rejects_unknown_mode_as_invalid_params() -> None:
    instance = _build_instance(["main", "review"])
    server = _build_server(instance)
    await server.initialize(protocol_version=1)
    server.sessions["session-1"] = instance
    server._session_state["session-1"] = ACPSessionState(
        session_id="session-1",
        instance=instance,
    )

    with pytest.raises(RequestError) as exc_info:
        await server.set_session_mode(session_id="session-1", mode_id="missing")

    assert exc_info.value.code == -32602
    assert exc_info.value.data == {
        "sessionId": "session-1",
        "modeId": "missing",
        "availableModes": ["main", "review"],
        "reason": "invalid mode id",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["busy", "missing", "unreadable", "cancel"])
async def test_failed_reload_keeps_the_live_agent_and_slash_state(
    failure: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    old = _build_instance(["main"])
    old_agent = old.agents["main"]
    old_agent.message_history.append(_prompt_message("user", "keep this transcript"))
    candidate = _build_instance(["candidate-only", "main"])
    server = _build_server(old)
    updates = AsyncMock()
    server._connection = cast("Client", SimpleNamespace(session_update=updates))
    server._reload_callback = AsyncMock(return_value=True)
    dispose = AsyncMock()
    server._instance_factory = CallableAgentInstanceFactory(
        AsyncMock(return_value=candidate), dispose
    )
    live = ACPSessionState(session_id="s-1", instance=old, session_cwd=str(tmp_path))
    if failure == "missing":
        live.persisted_session = cast("Session", _persisted())
    server._session_state["s-1"] = live
    server.sessions["s-1"] = old
    await server._session_runtime._finalize_session_instance_state(
        live, old, session_cwd=str(tmp_path), prompt_context={}, send_available_commands=False
    )
    slash_handler = live.slash_handler
    acp_context = live.acp_context
    assert slash_handler is not None and acp_context is not None
    instructions = live.resolved_instructions
    hydrate_started = asyncio.Event()

    class _Manager(_SessionStore):
        def load_session(self, name: str) -> Any:
            if failure == "busy":
                raise SessionBusyError(name, None)
            return None if failure == "missing" else super().load_session(name)

    class _Hydrator:
        async def hydrate_session(self, *, session: Any, **_: Any) -> SessionHydrationResult:
            hydrate_started.set()
            if failure == "cancel":
                await asyncio.Future()
            result = _hydration_result(session=session, session_id="s-1", active_agent="main")
            result.warnings.append(
                SessionHydrationWarning(
                    code="history-load-failed", message="bad transcript", agent_name="main"
                )
            )
            return result

    monkeypatch.setattr(server, "_get_session_manager", lambda **_: _Manager(session=_persisted()))
    monkeypatch.setattr("fast_agent.acp.server.session_store.SessionHydrator", _Hydrator)

    if failure == "cancel":
        manager = SessionManager(
            cwd=tmp_path, home_override=tmp_path / "home", surface="acp", retain_multiple=True
        )
        manager.release_session(manager.create_session_with_id("s-1"))
        live.attach_session_manager(manager)
        request = asyncio.create_task(server._slash_runtime.reload_agent_cards_for_session("s-1"))
        try:
            await asyncio.wait_for(hydrate_started.wait(), timeout=2)
            assert server.sessions["s-1"] is old
            assert live.slash_handler is slash_handler
            assert manager.owns_session("s-1")
            with pytest.raises(RuntimeError, match="another session operation is active"):
                await server._slash_runtime.reload_agent_cards_for_session("s-1")
        finally:
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            assert not manager.owns_session("s-1")
            manager.close()
    else:
        with pytest.raises(RequestError) as exc_info:
            await server._slash_runtime.reload_agent_cards_for_session("s-1")
        assert (
            exc_info.value.code
            == {"busy": -31900, "missing": -32002, "unreadable": -32603}[failure]
        )

    assert server.sessions["s-1"] is old
    assert server._session_state["s-1"] is live
    assert live.instance is old
    assert live.slash_handler is slash_handler
    assert live.acp_context is acp_context
    assert live.resolved_instructions is instructions
    assert server.primary_agent_name == "main"
    updates.assert_not_awaited()
    assert old_agent.message_history[0].first_text() == "keep this transcript"
    dispose.assert_awaited_once_with(candidate)
    await server.initialize(protocol_version=1)
    await server.prompt("s-1", [TextContentBlock(text="/help")])
    assert any(
        isinstance(call.kwargs["update"], AgentMessageChunk) for call in updates.await_args_list
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_checkpoint", [False, True])
async def test_reload_copies_unsaved_transcript_without_reusing_live_objects(
    empty_checkpoint: bool, tmp_path: Path
) -> None:
    old = _build_instance(["main"])
    message = _prompt_message("user", "not yet saved")
    old.agents["main"].message_history.append(message)
    server = _build_server(old, created_instance=_build_instance(["main"]))
    server._reload_callback = AsyncMock(return_value=True)
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / "home", surface="acp", retain_multiple=True
    )
    live = ACPSessionState(session_id="s-1", instance=old, session_cwd=str(tmp_path))
    live.attach_session_manager(manager)
    server._session_state["s-1"] = live
    server.sessions["s-1"] = old

    try:
        if empty_checkpoint:
            manager.create_session_with_id("s-1")
        assert await server._slash_runtime.reload_agent_cards_for_session("s-1")
        [copied] = server.sessions["s-1"].agents["main"].message_history
        assert copied == message
        assert copied is not message
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_reload_agent_cards_rehydrates_persisted_session_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    primary_instance = _build_instance(["main"])
    refreshed_instance = _build_instance(["main", "other"])
    server = _build_server(primary_instance, created_instance=refreshed_instance)
    session_state = ACPSessionState(
        session_id="s-1",
        instance=primary_instance,
        session_store_scope="workspace",
        session_store_cwd=str(tmp_path.resolve()),
    )
    server._session_state["s-1"] = session_state
    server.sessions["s-1"] = primary_instance

    async def fake_reload_callback() -> bool:
        return True

    manager = _SessionStore(tmp_path, session=_persisted("loaded"))

    class _Hydrator:
        def hydrate_session(
            self,
            *,
            session: Any,
            agents: Any,
            fallback_agent_name: str | None,
        ) -> SessionHydrationResult:
            del fallback_agent_name
            assert session.label == "loaded"
            agent = agents["main"]
            assert isinstance(agent, _Agent)
            agent.message_history = ["persisted transcript"]
            agent.set_instruction("Persisted session prompt")
            return _hydration_result(
                session=session,
                session_id="s-1",
                active_agent="main",
                loaded_agents={"main": tmp_path / "history_main.json"},
                restored_prompts={"main": "Persisted session prompt"},
                prompts={"main": "Persisted session prompt"},
            )

    monkeypatch.setattr(server, "_reload_callback", fake_reload_callback)
    monkeypatch.setattr(server, "_get_session_manager", lambda *, cwd=None: manager)
    monkeypatch.setattr("fast_agent.acp.server.session_store.SessionHydrator", _Hydrator)

    changed = await server._slash_runtime.reload_agent_cards_for_session("s-1")

    assert changed is True
    assert session_state.instance is primary_instance
    replacement = server._session_state["s-1"]
    assert replacement.instance is refreshed_instance
    assert replacement.current_agent_name == "main"
    assert replacement.resolved_instructions["main"] == "Persisted session prompt"
    refreshed_agent = replacement.instance.agents["main"]
    assert isinstance(refreshed_agent, _Agent)
    assert refreshed_agent.instruction == "Persisted session prompt"
    assert refreshed_agent.message_history == ["persisted transcript"]


@pytest.mark.asyncio
async def test_load_session_rejects_relative_cwd() -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)

    with pytest.raises(RequestError) as exc_info:
        await server.load_session(
            cwd="relative/path",
            session_id="s-1",
            mcp_servers=[],
        )

    assert exc_info.value.code == -32602


@pytest.mark.asyncio
async def test_sdk_positional_session_arguments_are_forwarded() -> None:
    from unittest.mock import AsyncMock, patch

    from acp.schema import ListSessionsResponse, LoadSessionResponse, ResumeSessionResponse

    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)
    with patch.object(
        server._session_store,
        "list_sessions",
        AsyncMock(return_value=ListSessionsResponse(sessions=[])),
    ) as list_sessions:
        await server.list_sessions("/workspace", "next")
        list_sessions.assert_awaited_once_with(cwd="/workspace", cursor="next")

    with patch.object(
        server._session_store, "load_session", AsyncMock(return_value=LoadSessionResponse())
    ) as load_session:
        await server.load_session("/workspace", "saved", [], ["/extra"])
        load_session.assert_awaited_once_with(cwd="/workspace", session_id="saved", mcp_servers=[])

    with patch.object(
        server._session_store, "resume_session", AsyncMock(return_value=ResumeSessionResponse())
    ) as resume_session:
        await server.resume_session("saved", "/workspace", ["/extra"], [])
        resume_session.assert_awaited_once_with(
            cwd="/workspace", session_id="saved", mcp_servers=[]
        )


@pytest.mark.asyncio
async def test_unadvertised_sdk_methods_return_method_not_found() -> None:
    server = _build_server(_build_instance(["main"]))
    for request in (
        server.set_config_option("model", "saved", "test"),
        server.fork_session("saved", "/workspace"),
        server.close_session("saved"),
        server.ext_method("example.com/unknown", {}),
    ):
        with pytest.raises(RequestError) as exc_info:
            await request
        assert exc_info.value.code == -32601
    await server.ext_notification("example.com/unknown", {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("session/delete", {"sessionId": "unknown"}),
        ("providers/list", {}),
        ("quota/status", {}),
        ("logout", {}),
    ],
)
async def test_unadvertised_requests_return_method_not_found(
    method: str, params: dict[str, str]
) -> None:
    server = _build_server(_build_instance(["main"]))
    router = build_agent_router(server, use_unstable_protocol=True)

    with pytest.raises(RequestError) as error:
        await router(method, params, is_notification=False)

    assert error.value.code == -32601


_PRE_INITIALIZE_CALLS: dict[str, Callable[[AgentACPServer], Awaitable[object]]] = {
    "session/new": lambda server: server.new_session(cwd="/tmp", mcp_servers=[]),
    "session/load": lambda server: server.load_session(cwd="/tmp", session_id="s-1"),
    "session/resume": lambda server: server.resume_session(cwd="/tmp", session_id="s-1"),
    "session/list": lambda server: server.list_sessions(),
    "session/set_mode": lambda server: server.set_session_mode(session_id="s-1", mode_id="main"),
    "session/prompt": lambda server: server.prompt(prompt=[], session_id="s-1"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("method", _PRE_INITIALIZE_CALLS)
async def test_session_methods_are_rejected_before_initialize(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    server = _build_server(_build_instance(["main"]))

    async def fail_if_called(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("session state must not be set up before initialize")

    monkeypatch.setattr(server, "_initialize_session_state", fail_if_called)

    with pytest.raises(RequestError) as exc_info:
        await _PRE_INITIALIZE_CALLS[method](server)

    assert exc_info.value.code == -32600
    assert exc_info.value.data == {
        "details": f"ACP connection must be initialized before {method!r}"
    }


@pytest.mark.asyncio
async def test_new_connection_requires_initialize_again() -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)
    await server.list_sessions()

    server.on_connect(cast("Any", object()))

    with pytest.raises(RequestError) as exc_info:
        await server.list_sessions()
    assert exc_info.value.code == -32600


@pytest.mark.asyncio
async def test_failed_initialize_keeps_session_methods_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _build_server(_build_instance(["main"]))

    def fail_response(**kwargs: Any) -> None:
        raise RuntimeError("cannot construct initialize response")

    with monkeypatch.context() as patch:
        patch.setattr("fast_agent.acp.server.agent_acp_server.InitializeResponse", fail_response)
        with pytest.raises(RuntimeError, match="cannot construct initialize response"):
            await server.initialize(protocol_version=1)

    with pytest.raises(RequestError) as exc_info:
        await server.list_sessions()
    assert exc_info.value.code == -32600
