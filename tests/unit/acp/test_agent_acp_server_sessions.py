from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass, field
from datetime import datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, cast
from unittest.mock import AsyncMock, Mock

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
from fast_agent.acp.session_address import wire_id
from fast_agent.constants import MCP_EVENTS_BLOCK_META
from fast_agent.core.agent_app import AgentApp
from fast_agent.core.agent_instance_factory import CallableAgentInstanceFactory
from fast_agent.core.fastagent import AgentInstance
from fast_agent.session import (
    SessionAgentSnapshot,
    SessionContinuationSnapshot,
    SessionHydrationResult,
    SessionHydrationWarning,
    SessionManager,
    SessionSnapshot,
)
from fast_agent.types import PromptMessageExtended
from fast_agent.types.llm_stop_reason import LlmStopReason
from tests.support.journal import scripted_agent

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from pathlib import Path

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


def _build_instance(agent_names: list[str], *, no_home: bool = False) -> AgentInstance:
    agents = {name: cast("AgentProtocol", _Agent()) for name in agent_names}
    return AgentInstance(
        app=AgentApp(agents, no_home_mode=no_home),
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


@pytest.fixture
def session_manager(tmp_path: Path) -> Iterator[SessionManager]:
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / "home", surface="acp", retain_multiple=True
    )
    try:
        yield manager
    finally:
        manager.close()


def _hydration_result(
    *,
    session: Session,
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
        session=session,
        snapshot=SessionSnapshot(
            session_id=session.session_id,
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


@dataclass
class _LoadHarness:
    """Exercise v9 routing and leasing without real agent setup or hydration."""

    server: AgentACPServer
    session_state: ACPSessionState
    manager: SessionManager
    active_agent: str = "main"
    hydration: dict[str, Any] = field(default_factory=dict)
    manager_calls: list[Path | None] = field(default_factory=list)
    hydrate_calls: list[tuple[Session, str | None]] = field(default_factory=list)

    @property
    def address(self) -> str:
        return self.session_state.session_id

    @property
    def cwd(self) -> str:
        return str(self.manager.workspace_dir)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def initialize_session_state(
            session_id: str, *, cwd: str, mcp_servers: list[Any]
        ) -> SessionStateInitialization:
            assert session_id == self.address
            assert cwd == self.cwd
            return SessionStateInitialization(
                self.session_state,
                SessionModeState(available_modes=[], current_mode_id="main"),
                False,
            )

        def get_session_manager(*, cwd: Path | None = None) -> SessionManager:
            self.manager_calls.append(cwd)
            assert cwd == self.manager.workspace_dir
            return self.manager

        harness = self

        class _Hydrator:
            def hydrate_session(
                self, *, session: Session, agents: Any, fallback_agent_name: str | None
            ) -> SessionHydrationResult:
                harness.hydrate_calls.append((session, fallback_agent_name))
                return _hydration_result(
                    session=session,
                    active_agent=harness.active_agent,
                    **harness.hydration,
                )

        monkeypatch.setattr(self.server, "_initialize_session_state", initialize_session_state)
        monkeypatch.setattr(self.server, "_get_session_manager", get_session_manager)
        monkeypatch.setattr("fast_agent.acp.server.session_store.SessionHydrator", _Hydrator)


def _load_harness(
    manager: SessionManager,
    *,
    state_agents: list[str] | None = None,
    state: dict[str, Any] | None = None,
    **kwargs: Any,
) -> _LoadHarness:
    primary_instance = _build_instance(["main"])
    instance = _build_instance(state_agents) if state_agents else primary_instance
    saved = manager.create_session_with_id("s-1")
    address = wire_id(manager, saved)
    manager.release_session(saved)
    session_state = ACPSessionState(session_id=address, instance=instance, **(state or {}))
    return _LoadHarness(
        server=_build_server(primary_instance),
        session_state=session_state,
        manager=manager,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_load_session_falls_back_when_primary_agent_was_removed(
    monkeypatch: pytest.MonkeyPatch,
    session_manager: SessionManager,
) -> None:
    harness = _load_harness(
        session_manager,
        state_agents=["renamed"],
        active_agent="renamed",
    )
    await harness.server.initialize(protocol_version=1)
    harness.install(monkeypatch)

    response = await harness.server.load_session(
        cwd=harness.cwd, session_id=harness.address, mcp_servers=[]
    )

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
    session_manager: SessionManager,
) -> None:
    harness = _load_harness(session_manager)
    server = harness.server
    await server.initialize(protocol_version=1)
    harness.install(monkeypatch)
    replay_started = asyncio.Event()
    allow_replay = asyncio.Event()

    async def block_replay(*args: Any, **kwargs: Any) -> None:
        replay_started.set()
        await allow_replay.wait()

    monkeypatch.setattr(server._session_store, "hydrate_session_state", block_replay)
    load = asyncio.create_task(server.load_session(cwd=harness.cwd, session_id=harness.address))
    try:
        await asyncio.wait_for(replay_started.wait(), timeout=2)
        with pytest.raises(RequestError) as exc_info:
            await server.resume_session(cwd=harness.cwd, session_id=harness.address)
        assert exc_info.value.code == -31900
        assert exc_info.value.data == {
            "sessionId": harness.address,
            "reason": "Session has another request in progress",
        }
    finally:
        allow_replay.set()
        await load


@pytest.mark.asyncio
async def test_load_session_does_not_rollback_state_reused_by_another_request(
    monkeypatch: pytest.MonkeyPatch,
    session_manager: SessionManager,
) -> None:
    harness = _load_harness(session_manager)
    await harness.server.initialize(protocol_version=1)
    harness.install(monkeypatch)
    server, session_state = harness.server, harness.session_state
    instance = session_state.instance
    stored = session_manager.read_session("s-1")
    assert stored is not None and stored.instance is not None
    owned = session_manager.load_session(
        stored.session_id, activate=False, expected_instance=stored.instance
    )
    assert owned is not None
    session_state.persisted_session = owned
    session_state.attach_session_manager(session_manager)
    server._session_state[harness.address] = session_state
    server.sessions[harness.address] = instance

    async def hydration_failure(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise RuntimeError("hydration failed")

    rollback_calls: list[str] = []

    async def rollback(session_id: str) -> None:
        rollback_calls.append(session_id)

    monkeypatch.setattr(server, "_rollback_session_initialization", rollback)
    monkeypatch.setattr(server._session_store, "hydrate_session_state", hydration_failure)

    with pytest.raises(RuntimeError, match="hydration failed"):
        await server.load_session(cwd=harness.cwd, session_id=harness.address, mcp_servers=[])

    assert rollback_calls == []
    assert server._session_state[harness.address] is session_state
    assert server.sessions[harness.address] is instance
    assert session_state.persisted_session is owned
    assert session_manager.owns_session(owned)


@pytest.mark.asyncio
async def test_load_session_leases_the_exact_handle_without_activating_it(
    monkeypatch: pytest.MonkeyPatch,
    session_manager: SessionManager,
) -> None:
    harness = _load_harness(session_manager)
    current = session_manager.create_session()
    await harness.server.initialize(protocol_version=1)
    harness.install(monkeypatch)

    response = await harness.server.load_session(
        cwd=harness.cwd, session_id=harness.address, mcp_servers=[]
    )

    assert response is not None
    assert harness.manager_calls == [session_manager.workspace_dir]
    [(loaded, _)] = harness.hydrate_calls
    assert wire_id(session_manager, loaded) == harness.address
    assert session_manager.get_owned_session(loaded.session_id) is loaded
    assert harness.session_state.persisted_session is loaded
    assert session_manager.current_session is current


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
    session_manager: SessionManager,
    restored_prompts: dict[str, str] | None,
    expected_instruction: str,
) -> None:
    harness = _load_harness(
        session_manager,
        state={"resolved_instructions": {"main": "Current runtime prompt"}},
        hydration={
            "restored_prompts": restored_prompts,
            "prompts": {"main": "Persisted session prompt"},
        },
    )
    await harness.server.initialize(protocol_version=1)
    harness.install(monkeypatch)

    response = await harness.server.load_session(
        cwd=harness.cwd, session_id=harness.address, mcp_servers=[]
    )

    assert response is not None
    assert harness.session_state.resolved_instructions["main"] == expected_instruction


@pytest.mark.asyncio
async def test_list_sessions_uses_store_workspace_not_continuation_cwd(
    monkeypatch: pytest.MonkeyPatch,
    session_manager: SessionManager,
    tmp_path: Path,
) -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)
    lookup = Mock()

    def get_session_manager(*, cwd: Path | None = None) -> SessionManager:
        lookup(cwd)
        return session_manager

    monkeypatch.setattr(server, "_get_session_manager", get_session_manager)
    saved = session_manager.create_session()
    saved.set_title("Workspace journal")
    saved.patch_snapshot(
        lambda snapshot: setattr(snapshot.continuation, "cwd", str(tmp_path / "other"))
    )
    session_manager.create_session()  # Empty journals aren't listed.

    response = await server.list_sessions(cwd=str(tmp_path))

    [listed] = response.sessions
    assert listed.session_id == wire_id(session_manager, saved)
    assert listed.cwd == str(tmp_path)
    assert listed.title == "Workspace journal"
    lookup.assert_called_once_with(tmp_path)


@pytest.mark.asyncio
async def test_list_sessions_keeps_same_local_id_in_distinct_known_stores(
    monkeypatch: pytest.MonkeyPatch,
    session_manager: SessionManager,
    tmp_path: Path,
) -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)
    other_workspace = tmp_path / "other"
    other_workspace.mkdir()
    other_manager = SessionManager(cwd=other_workspace, home_override=tmp_path / "other-home")
    try:
        workspace_copy = session_manager.create_session_with_id("s-1")
        workspace_copy.set_title("Workspace journal")
        other_copy = other_manager.create_session_with_id("s-1")
        other_copy.set_title("Other journal")
        monkeypatch.setattr(
            server,
            "_get_session_manager",
            lambda *, cwd=None: other_manager if cwd is None else session_manager,
        )
        server._session_managers[("workspace", str(tmp_path))] = session_manager
        server._session_managers[("other", str(other_workspace))] = other_manager

        all_sessions = await server.list_sessions()
        assert {(item.session_id, item.cwd, item.title) for item in all_sessions.sessions} == {
            (wire_id(session_manager, workspace_copy), str(tmp_path), "Workspace journal"),
            (wire_id(other_manager, other_copy), str(other_workspace), "Other journal"),
        }
        scoped = await server.list_sessions(cwd=str(tmp_path))
        assert [item.session_id for item in scoped.sessions] == [
            wire_id(session_manager, workspace_copy)
        ]
    finally:
        other_manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace_hit", [False, True], ids=["missing", "same-local-id"])
async def test_load_session_never_falls_back_to_another_store(
    monkeypatch: pytest.MonkeyPatch,
    session_manager: SessionManager,
    tmp_path: Path,
    workspace_hit: bool,
) -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)
    foreign = SessionManager(cwd=tmp_path, home_override=tmp_path / "foreign-home")
    try:
        saved = foreign.create_session_with_id("s-1")
        address = wire_id(foreign, saved)
        if workspace_hit:
            session_manager.create_session_with_id(saved.session_id)

        calls: list[Path | None] = []

        def get_session_manager(*, cwd: Path | None = None) -> SessionManager:
            calls.append(cwd)
            return foreign if cwd is None else session_manager

        monkeypatch.setattr(server, "_get_session_manager", get_session_manager)
        with pytest.raises(RequestError, match="Resource not found") as exc_info:
            await server.load_session(cwd=str(tmp_path), session_id=address)

        assert exc_info.value.data == {"sessionId": address}
        assert calls == [tmp_path]
        assert not server.sessions
    finally:
        foreign.close()


@pytest.mark.asyncio
async def test_load_session_rejects_bare_local_identifier_without_lookup(
    monkeypatch: pytest.MonkeyPatch,
    session_manager: SessionManager,
) -> None:
    server = _build_server(_build_instance(["main"]))
    await server.initialize(protocol_version=1)
    saved = session_manager.create_session_with_id("s-1")
    monkeypatch.setattr(server, "_get_session_manager", lambda *, cwd: session_manager)

    def unexpected_lookup(name: str) -> None:
        pytest.fail(f"Unpinned ACP address reached session lookup: {name}")

    monkeypatch.setattr(session_manager, "read_session", unexpected_lookup)
    monkeypatch.setattr(session_manager, "resolve_session_name", unexpected_lookup)

    with pytest.raises(RequestError, match="Resource not found") as exc_info:
        await server.load_session(
            cwd=str(session_manager.workspace_dir), session_id=saved.session_id
        )

    data = exc_info.value.data
    assert data is not None
    assert data["sessionId"] == saved.session_id
    assert "session migrate --apply" in data["reason"]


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
    failure: str, monkeypatch: pytest.MonkeyPatch, session_manager: SessionManager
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

    manager = session_manager
    saved = manager.create_session_with_id("s-1")
    address = wire_id(manager, saved)
    cwd = str(manager.workspace_dir)
    live = ACPSessionState(
        session_id=address, instance=old, session_cwd=cwd, persisted_session=saved
    )
    live.attach_session_manager(manager)
    server._session_state[address] = live
    server.sessions[address] = old
    await server._session_runtime._finalize_session_instance_state(
        live, old, session_cwd=cwd, prompt_context={}, send_available_commands=False
    )
    slash_handler = live.slash_handler
    acp_context = live.acp_context
    assert slash_handler is not None and acp_context is not None
    instructions = live.resolved_instructions
    hydrate_started = asyncio.Event()

    class _Hydrator:
        async def hydrate_session(self, *, session: Session, **_: Any) -> SessionHydrationResult:
            assert wire_id(manager, session) == address
            hydrate_started.set()
            if failure == "cancel":
                await asyncio.Future()
            assert failure == "unreadable"
            result = _hydration_result(session=session, active_agent="main")
            result.warnings.append(
                SessionHydrationWarning(
                    code="history-load-failed", message="bad transcript", agent_name="main"
                )
            )
            return result

    monkeypatch.setattr("fast_agent.acp.server.session_store.SessionHydrator", _Hydrator)
    if failure != "unreadable":
        manager.release_session(saved)
    if failure == "missing":
        assert manager.delete_session(saved.session_id)

    if failure == "cancel":
        request = asyncio.create_task(server._slash_runtime.reload_agent_cards_for_session(address))
        try:
            await asyncio.wait_for(hydrate_started.wait(), timeout=2)
            assert server.sessions[address] is old
            assert live.slash_handler is slash_handler
            leased = manager.get_owned_session(saved.session_id)
            assert leased is not None and leased is not saved
            assert wire_id(manager, leased) == address
            with pytest.raises(RuntimeError, match="another session operation is active"):
                await server._slash_runtime.reload_agent_cards_for_session(address)
        finally:
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            assert not manager.owns_session(saved.session_id)
    else:
        blocking_manager = None
        try:
            if failure == "busy":
                blocking_manager = SessionManager(
                    cwd=manager.workspace_dir, home_override=manager.home_dir, surface="acp"
                )
                blocking_handle = blocking_manager.load_session(saved.session_id)
                assert blocking_handle is not None
                assert wire_id(blocking_manager, blocking_handle) == address
            with pytest.raises(RequestError) as exc_info:
                await server._slash_runtime.reload_agent_cards_for_session(address)
            assert (
                exc_info.value.code
                == {"busy": -31900, "missing": -32002, "unreadable": -32603}[failure]
            )
        finally:
            if blocking_manager is not None:
                blocking_manager.close()

    assert server.sessions[address] is old
    assert server._session_state[address] is live
    assert live.instance is old
    assert live.persisted_session is saved
    assert live.slash_handler is slash_handler
    assert live.acp_context is acp_context
    assert live.resolved_instructions is instructions
    assert server.primary_agent_name == "main"
    updates.assert_not_awaited()
    assert old_agent.message_history[0].first_text() == "keep this transcript"
    dispose.assert_awaited_once_with(candidate)
    await server.initialize(protocol_version=1)
    if failure == "unreadable":
        assert manager.owns_session(saved)
        await server.prompt(address, [TextContentBlock(text="/help")])
        assert any(
            isinstance(call.kwargs["update"], AgentMessageChunk) for call in updates.await_args_list
        )
    else:
        with pytest.raises(RequestError, match="Resource not found"):
            await server.prompt(address, [TextContentBlock(text="/help")])


@pytest.mark.asyncio
@pytest.mark.parametrize("no_home", [False, True], ids=["empty-journal", "no-home"])
async def test_reload_copies_unsaved_transcript_without_reusing_live_objects(
    no_home: bool, session_manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _build_instance(["main"], no_home=no_home)
    message = _prompt_message("user", "not yet saved")
    old.agents["main"].message_history.append(message)
    server = _build_server(old)
    server._instance_factory = CallableAgentInstanceFactory(
        AsyncMock(side_effect=[old, _build_instance(["main"], no_home=no_home)]), AsyncMock()
    )
    server._reload_callback = AsyncMock(return_value=True)
    monkeypatch.setattr(server, "_get_session_manager", lambda *, cwd: session_manager)
    await server.initialize(protocol_version=1)
    response = await server.new_session(cwd=str(session_manager.workspace_dir))
    address = response.session_id
    live = server._session_state[address]
    assert (live.persisted_session is None) is no_home

    assert await server._slash_runtime.reload_agent_cards_for_session(address)

    replacement = server._session_state[address]
    [copied] = replacement.instance.agents["main"].message_history
    assert copied == message
    assert copied is not message
    assert replacement.persisted_session is live.persisted_session


@pytest.mark.asyncio
async def test_reload_agent_cards_rehydrates_persisted_session_state(
    monkeypatch: pytest.MonkeyPatch,
    session_manager: SessionManager,
) -> None:
    primary_instance = _build_instance(["main"])
    primary_instance.agents["main"].message_history.append(
        _prompt_message("user", "stale transcript")
    )
    async with (
        scripted_agent(name="main", enabled=False) as (writer, _),
        scripted_agent(name="main", enabled=False) as (refreshed_agent, _),
    ):
        agents: dict[str, AgentProtocol] = {"main": refreshed_agent}
        refreshed_instance = AgentInstance(app=AgentApp(agents), agents=agents, registry_version=0)
        server = _build_server(primary_instance)
        server._instance_factory = CallableAgentInstanceFactory(
            AsyncMock(side_effect=[primary_instance, refreshed_instance]), AsyncMock()
        )
        server._reload_callback = AsyncMock(return_value=True)
        monkeypatch.setattr(server, "_get_session_manager", lambda *, cwd: session_manager)
        await server.initialize(protocol_version=1)

        response = await server.new_session(cwd=str(session_manager.workspace_dir))
        address = response.session_id
        session_state = server._session_state[address]
        saved = session_state.persisted_session
        assert saved is not None
        writer.load_message_history([_prompt_message("user", "persisted transcript")])
        await saved.save_history(writer, resolved_prompts={"main": "Persisted session prompt"})

        assert await server._slash_runtime.reload_agent_cards_for_session(address)

        assert session_state.instance is primary_instance
        replacement = server._session_state[address]
        assert replacement.instance is refreshed_instance
        assert replacement.persisted_session is saved
        assert replacement.current_agent_name == "main"
        assert replacement.resolved_instructions["main"] == "Persisted session prompt"
        assert refreshed_agent.instruction == "Persisted session prompt"
        assert [message.first_text() for message in refreshed_agent.message_history] == [
            "persisted transcript"
        ]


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
