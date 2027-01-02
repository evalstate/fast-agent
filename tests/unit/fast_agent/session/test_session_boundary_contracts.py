"""Targeted boundary regression contracts for Phase-1 session storage (WP-0.3).

Covers INV-1, INV-3, INV-10, P0-3..P0-6, P1-3, P1-5, P1-6, and P1-7 without importing
the legacy compatibility info type so these contracts remain valid across
WP-1, WP-2, and WP-3.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp_types import TextContent

import fast_agent.integrations.herdr_session as herdr_session_mod
import fast_agent.ui.live.command_io as live_command_io_mod
import fast_agent.ui.live.controller as live_controller_mod
from fast_agent.acp.slash.handlers.session import handle_session
from fast_agent.acp.slash_commands import SlashCommandHandler
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.subagent_tool import _create_child_session
from fast_agent.commands.context import CommandContext, StaticAgentProvider
from fast_agent.commands.handlers.sessions import handle_clear_sessions
from fast_agent.commands.session_runtime import SessionManagerCommandRuntime
from fast_agent.commands.session_summaries import build_session_list_summary
from fast_agent.config import Settings
from fast_agent.context import Context, initialize_context
from fast_agent.core.fastagent import AgentInstance
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import save_json
from fast_agent.mcp.types import McpAgentProtocol
from fast_agent.session import (
    NonResumableSessionError,
    Session,
    SessionAgentSnapshot,
    SessionBusyError,
    SessionClosedError,
    SessionContinuationSnapshot,
    SessionExecutionSnapshot,
    SessionHydrator,
    SessionManager,
    SessionMetadataSnapshot,
    SessionRequestSettingsSnapshot,
    SessionSnapshot,
    SessionTraceExporter,
    StoredSession,
    display_session_name,
    format_session_entries,
    get_active_session_manager,
    load_session_snapshot,
    reset_session_manager,
    set_session_manager,
)
from fast_agent.session.identity import SessionSaveContext, resolve_session_for_save
from fast_agent.session.snapshot import SessionTerminalAttachmentSnapshot
from fast_agent.session.trace_export_errors import (
    InvalidSessionExportTargetError,
    SessionExportReadError,
)
from fast_agent.session.trace_export_models import ExportRequest
from fast_agent.session.trajectory import (
    TrajectoryRecord,
    new_trajectory_id,
    save_trajectory_record,
)
from fast_agent.ui.live.command_io import LiveCommandIO, LiveSlashOutcome
from fast_agent.ui.live.controller import LiveSessionController
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.workbench_app import WorkbenchApp

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session.format import SessionVersion


# ---------------------------------------------------------------------------
# Phase-1-safe inspection helpers (zero legacy info imports)
# ---------------------------------------------------------------------------


def _session_id(obj: Session | StoredSession | SessionSnapshot | Any) -> str:
    assert obj is not None
    return str(obj.session_id)


def _read_snapshot(manager: SessionManager, session_id: str) -> SessionSnapshot | None:
    stored = manager.read_session(session_id)
    return stored.snapshot if stored is not None else None


def _session_snapshot(session: Session | StoredSession) -> SessionSnapshot:
    return session.snapshot


async def _close_cleanly(_manager: SessionManager, session: Session) -> None:
    await session.close_cleanly()


def _abort_or_release(_manager: SessionManager, session: Session) -> None:
    session.abort()


def _owns_session(manager: SessionManager, session: Session | StoredSession | str) -> bool:
    return manager.owns_session(session)


def _make_manager(
    tmp_path: Path,
    *,
    env_name: str = ".fast-agent",
    retain_multiple: bool = False,
    session_format: SessionVersion | None = None,
) -> SessionManager:
    return SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / env_name,
        retain_multiple=retain_multiple,
        session_format=session_format,
    )


class _SimpleHistoryAgent:
    """Minimal agent stub accepted by Session.save_history."""

    def __init__(self, name: str = "main", messages: list[PromptMessageExtended] | None = None):
        self.name = name
        self.instruction = "test prompt"
        self.config = AgentConfig(name=name, instruction="test prompt")
        self.message_history: list[PromptMessageExtended] = list(
            messages
            if messages is not None
            else [
                Prompt.user("hello"),
                Prompt.assistant("world"),
            ]
        )
        self.usage_accumulator = None
        self.llm = None
        self.context: Context | None = None

    def load_message_history(self, messages: list[PromptMessageExtended]) -> None:
        self.message_history = list(messages)

    def clear(self, *, clear_prompts: bool = False) -> None:
        del clear_prompts
        self.message_history = []


class _NonDecoratorPromptAgent:
    """Non-LlmDecorator AgentProtocol stub with model-rebuild prompt clobber."""

    def __init__(self, name: str = "custom") -> None:
        self.name = name
        self._instruction = "initial prompt"
        self.config = AgentConfig(
            name=name,
            instruction=self._instruction,
            default_request_params=RequestParams(system_prompt=self._instruction),
        )
        self.llm: Any = SimpleNamespace(
            default_request_params=RequestParams(system_prompt=self._instruction),
            model_name="passthrough",
            resolved_model=None,
            provider=SimpleNamespace(config_name="generic"),
            reasoning_effort=None,
            text_verbosity=None,
            structured_output_mode=None,
        )
        self.message_history: list[PromptMessageExtended] = []
        self.usage_accumulator = None
        self.context: Context | None = None
        self.model_restored_to: str | None = None

    @property
    def instruction(self) -> str:
        return self._instruction

    def set_instruction(self, instruction: str) -> None:
        # Unlike LlmDecorator.set_instruction, a plain AgentProtocol stub only updates
        # its own instruction and does not touch default_request_params.system_prompt.
        self._instruction = instruction

    def set_model(self, model: str | None) -> None:
        self.model_restored_to = model
        # Simulate template re-render during model attach clobbering instruction.
        self._instruction = "template rebuilt by model"

    def load_message_history(self, messages: list[PromptMessageExtended]) -> None:
        self.message_history = list(messages)

    def clear(self, *, clear_prompts: bool = False) -> None:
        del clear_prompts
        self.message_history = []


class _NoopCommandIO:
    async def emit(self, message: Any) -> None:
        del message

    async def prompt_text(
        self,
        prompt: str,
        *,
        default: str | None = None,
        allow_empty: bool = True,
    ) -> str | None:
        del prompt, allow_empty
        return default

    async def prompt_selection(
        self,
        prompt: str,
        *,
        options: Any,
        allow_cancel: bool = False,
        default: str | None = None,
    ) -> str | None:
        del prompt, options, allow_cancel
        return default

    async def prompt_argument(
        self,
        arg_name: str,
        *,
        description: str | None = None,
        required: bool = True,
    ) -> str | None:
        del arg_name, description, required
        return None

    async def display_history_turn(
        self,
        agent_name: str,
        turn: list[PromptMessageExtended],
        *,
        turn_index: int | None = None,
        total_turns: int | None = None,
    ) -> None:
        del agent_name, turn, turn_index, total_turns

    async def display_history_overview(
        self,
        agent_name: str,
        history: list[PromptMessageExtended],
        usage: Any | None = None,
    ) -> None:
        del agent_name, history, usage

    async def display_usage_report(self, agents: dict[str, Any]) -> None:
        del agents

    async def display_system_prompt(
        self,
        agent_name: str,
        system_prompt: str,
        *,
        server_count: int = 0,
    ) -> None:
        del agent_name, system_prompt, server_count


# ---------------------------------------------------------------------------
# INV-1: UTC Snapshot Normalization & Local Display Formatting
# ---------------------------------------------------------------------------


def test_inv1_new_snapshot_has_aware_utc_timestamps(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    session = manager.create_session()
    try:
        snapshot = _session_snapshot(session)
        assert snapshot.created_at.tzinfo == timezone.utc
        assert snapshot.last_activity.tzinfo == timezone.utc
    finally:
        _abort_or_release(manager, session)


def test_inv1_legacy_naive_session_json_normalizes_to_aware_utc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset unavailable on this platform")

    old_tz = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    try:
        payload = {
            "schema_version": 8,
            "session_id": "2612110930-AbCd12",
            "created_at": "2026-12-11T09:30:00",
            "last_activity": "2026-12-11T09:45:00",
        }
        # 2026-12-11 is in EST (UTC-5), so 09:30 local == 14:30 UTC and 09:45 local == 14:45 UTC.
        expected_created = datetime(2026, 12, 11, 14, 30, 0, tzinfo=timezone.utc)
        expected_last = datetime(2026, 12, 11, 14, 45, 0, tzinfo=timezone.utc)

        snapshot = load_session_snapshot(payload)

        assert snapshot.created_at.tzinfo == timezone.utc
        assert snapshot.last_activity.tzinfo == timezone.utc
        assert snapshot.created_at == expected_created
        assert snapshot.last_activity == expected_last
    finally:
        if old_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old_tz
        time.tzset()


@pytest.mark.asyncio
async def test_inv1_find_interrupted_terminal_session_mixed_timestamps(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path, session_format=8)
    agent = _SimpleHistoryAgent()

    s1 = manager.create_session()
    await s1.save_history(cast("AgentProtocol", agent))
    s1_id = _session_id(s1)
    await _close_cleanly(manager, s1)

    s2 = manager.create_session()
    await s2.save_history(cast("AgentProtocol", agent))
    s2_id = _session_id(s2)
    await _close_cleanly(manager, s2)

    # Session 1 has a strictly newer aware UTC terminal_attachment.updated_at.
    snap1 = _read_snapshot(manager, s1_id)
    assert snap1 is not None
    snap1.execution.terminal_attachment = SessionTerminalAttachmentSnapshot(
        terminal_id="term-mixed",
        active=True,
        updated_at=datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc),
    )
    (manager.base_dir / s1_id / "session.json").write_text(
        snap1.model_dump_json(indent=2),
        encoding="utf-8",
    )

    # Session 2 has updated_at=None (falls back to last_activity) with older naive ISO timestamps.
    snap2 = _read_snapshot(manager, s2_id)
    assert snap2 is not None
    snap2.execution.terminal_attachment = SessionTerminalAttachmentSnapshot(
        terminal_id="term-mixed",
        active=True,
        updated_at=None,
    )
    raw2 = json.loads(snap2.model_dump_json())
    raw2["created_at"] = "2026-12-10T10:00:00"
    raw2["last_activity"] = "2026-12-10T10:00:00"
    (manager.base_dir / s2_id / "session.json").write_text(
        json.dumps(raw2, indent=2),
        encoding="utf-8",
    )

    found = manager.find_interrupted_terminal_session("term-mixed")
    assert found is not None
    assert _session_id(found) == s1_id


@pytest.mark.asyncio
async def test_inv1_format_session_entries_renders_local_wall_clock_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset unavailable on this platform")

    old_tz = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    try:
        manager = _make_manager(tmp_path, session_format=8)
        session = manager.create_session()
        await session.save_history(cast("AgentProtocol", _SimpleHistoryAgent()))
        sid = _session_id(session)
        await _close_cleanly(manager, session)

        # Persist an explicit UTC timestamp: 15:30 UTC == 10:30 EST (UTC-5 in December).
        session_json = manager.base_dir / sid / "session.json"
        raw = json.loads(session_json.read_text(encoding="utf-8"))
        raw["created_at"] = "2026-12-11T15:30:00+00:00"
        raw["last_activity"] = "2026-12-11T15:30:00+00:00"
        session_json.write_text(json.dumps(raw, indent=2), encoding="utf-8")

        listed = manager.list_sessions(include_empty=False)
        assert len(listed) == 1

        compact = format_session_entries(listed, None, mode="compact")
        verbose = format_session_entries(listed, None, mode="verbose")

        assert any("10:30" in line for line in compact), compact
        assert not any("15:30" in line for line in compact), compact
        assert any("2026-12-11 10:30" in line for line in verbose), verbose
        assert not any("15:30" in line for line in verbose), verbose
    finally:
        if old_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old_tz
        time.tzset()


# ---------------------------------------------------------------------------
# P1-3: Ordinal Index Parity When Empty Startup Sessions Exist
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_3_ordinal_index_parity_with_empty_startup_session(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path, session_format=8)

    # Session A: persisted history.
    session_a = manager.create_session()
    await session_a.save_history(cast("AgentProtocol", _SimpleHistoryAgent()))
    id_a = _session_id(session_a)
    await _close_cleanly(manager, session_a)

    # Session B: newer empty startup session (no history, no title, not pinned).
    session_b = manager.create_session()
    id_b = _session_id(session_b)
    await _close_cleanly(manager, session_b)

    # Guarantee B sorts newer than A in raw directory listing.
    now = datetime.now(timezone.utc)
    for sid, ts in ((id_a, now - timedelta(minutes=5)), (id_b, now)):
        p = manager.base_dir / sid / "session.json"
        raw = json.loads(p.read_text(encoding="utf-8"))
        raw["created_at"] = ts.isoformat()
        raw["last_activity"] = ts.isoformat()
        p.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    summary = build_session_list_summary(manager=manager)
    assert len(summary.entry_summaries) == 1
    assert summary.entry_summaries[0].index == 1
    assert summary.entry_summaries[0].display_name == display_session_name(id_a)

    # Ordinal "1" must resolve to session A, NOT the hidden empty session B.
    assert manager.resolve_session_name("1") == id_a

    # /session delete 1 must delete session A, NOT session B.
    ctx = CommandContext(
        agent_provider=StaticAgentProvider({}),
        current_agent_name="main",
        io=cast("Any", _NoopCommandIO()),
        session_manager=manager,
    )
    await handle_clear_sessions(ctx, target="1")
    assert not (manager.base_dir / id_a).exists()
    assert (manager.base_dir / id_b).exists()


# ---------------------------------------------------------------------------
# P1-5: SessionHydrator Fidelity Contracts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_5_hydrator_preserves_resolved_prompt_and_syncs_system_prompt(
    tmp_path: Path,
) -> None:
    manager = _make_manager(tmp_path, session_format=8)
    seeded = manager.create_session()
    sid = _session_id(seeded)
    session_dir = seeded.directory
    await _close_cleanly(manager, seeded)

    history_file = "history_custom.json"
    save_json(
        [
            PromptMessageExtended(role="user", content=[TextContent(type="text", text="hi")]),
            PromptMessageExtended(
                role="assistant", content=[TextContent(type="text", text="hello")]
            ),
        ],
        str(session_dir / history_file),
    )

    now = datetime.now(timezone.utc)
    snapshot = SessionSnapshot(
        session_id=sid,
        created_at=now,
        last_activity=now,
        continuation=SessionContinuationSnapshot(
            active_agent="custom",
            agents={
                "custom": SessionAgentSnapshot(
                    history_file=history_file,
                    resolved_prompt="saved resolved prompt",
                    model="passthrough",
                    request_settings=SessionRequestSettingsSnapshot(temperature=0.25),
                )
            },
        ),
    )
    (session_dir / "session.json").write_text(
        snapshot.model_dump_json(indent=2),
        encoding="utf-8",
    )

    loaded = manager.load_session(sid)
    assert loaded is not None
    agent = _NonDecoratorPromptAgent("custom")
    try:
        result = await SessionHydrator().hydrate_session(
            session=loaded,
            agents={"custom": cast("AgentProtocol", agent)},
            fallback_agent_name="custom",
        )
        assert result.restored_prompts["custom"] == "saved resolved prompt"
        assert agent.model_restored_to == "passthrough"
        assert agent.instruction == "saved resolved prompt"
        assert agent.config.default_request_params is not None
        assert agent.config.default_request_params.system_prompt == "saved resolved prompt"
        assert agent.config.default_request_params.temperature == 0.25
        assert agent.llm.default_request_params.system_prompt == "saved resolved prompt"
    finally:
        await _close_cleanly(manager, loaded)


class _StrictTaskAggregator:
    """Aggregator stub that asserts .tasks is not accessed when has_tracked_tasks() is False."""

    def __init__(self, *, has_tasks: bool) -> None:
        self._has_tasks = has_tasks
        self.reset_called = False
        self._task_mgr = SimpleNamespace(reset=self._do_reset)

    def _do_reset(self) -> None:
        self.reset_called = True

    def has_tracked_tasks(self) -> bool:
        return self._has_tasks

    @property
    def tasks(self) -> Any:
        if not self._has_tasks:
            raise AssertionError("must not lazily allocate McpTaskManager")
        return self._task_mgr

    def attached_server_configs(self) -> dict[str, Any]:
        return {}

    def list_active_event_subscriptions(self) -> list[Any]:
        return []


class _NonEventResettableMcpStub:
    """McpAgentProtocol stub intentionally lacking reset_events."""

    def __init__(self, name: str, *, has_tasks: bool) -> None:
        self.name = name
        self.config = AgentConfig(name=name, instruction="mcp stub")
        self._aggregator = _StrictTaskAggregator(has_tasks=has_tasks)
        self.message_history: list[PromptMessageExtended] = []
        self.usage_accumulator = None
        self.llm = None
        self._context: Context | None = None
        self._instruction = "mcp stub"
        self._instruction_context: dict[str, str] = {}
        self._skill_manifests: list[Any] = []
        self._skill_registry: Any = None
        self._display: Any = SimpleNamespace()

    @property
    def aggregator(self) -> Any:
        return self._aggregator

    @property
    def instruction(self) -> str:
        return self._instruction

    @property
    def instruction_template(self) -> str:
        return self._instruction

    @property
    def instruction_context(self) -> dict[str, str]:
        return self._instruction_context

    def set_instruction(self, instruction: str) -> None:
        self._instruction = instruction

    def set_instruction_context(self, context: dict[str, str]) -> None:
        self._instruction_context = dict(context)

    @property
    def context(self) -> Context | None:
        return self._context

    @property
    def display(self) -> Any:
        return self._display

    @property
    def skill_manifests(self) -> list[Any]:
        return self._skill_manifests

    @property
    def skill_read_access(self) -> Any:
        return None

    def set_skill_manifests(self, manifests: Any) -> None:
        self._skill_manifests = list(manifests)

    @property
    def skill_registry(self) -> Any:
        return self._skill_registry

    @skill_registry.setter
    def skill_registry(self, value: Any) -> None:
        self._skill_registry = value

    def list_attached_mcp_servers(self) -> list[str]:
        return []

    async def attach_mcp_server(
        self,
        *,
        server_name: str,
        server_config: Any = None,
        options: Any = None,
    ) -> Any:
        del server_name, server_config, options
        return None

    async def detach_mcp_server(self, server_name: str) -> Any:
        del server_name
        return None

    def load_message_history(self, messages: list[PromptMessageExtended]) -> None:
        self.message_history = list(messages)

    def clear(self, *, clear_prompts: bool = False) -> None:
        del clear_prompts
        self.message_history = []

    async def generate(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return None

    async def generate_structured(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return None

    async def send(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return ""

    async def apply_prompt(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return ""

    async def initialize(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    @property
    def initialized(self) -> bool:
        return True

    @property
    def agent_type(self) -> Any:
        return "basic"

    @property
    def shell_runtime(self) -> Any:
        return None

    @property
    def shell_runtime_enabled(self) -> bool:
        return False

    @property
    def shell_access_modes(self) -> tuple[str, ...]:
        return ()

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return ""

    async def agent_card(self) -> Any:
        return None

    async def attach_llm(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return None

    def set_model(self, model: str | None) -> None:
        del model

    async def get_prompt(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return None

    async def get_resource(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return None

    async def list_mcp_tools(self) -> list[Any]:
        return []

    async def list_prompts(self) -> dict[str, Any]:
        return {}

    async def list_resources(self) -> dict[str, Any]:
        return {}

    async def list_tools(self) -> Any:
        return None

    def pop_last_message(self) -> PromptMessageExtended | None:
        return self.message_history.pop() if self.message_history else None

    async def run_tools(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return None

    async def show_assistant_message(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    async def structured(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return None, None

    async def structured_schema(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return None, None

    async def with_resource(self, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return ""


@pytest.mark.asyncio
async def test_p1_5_hydrator_does_not_lazily_allocate_tasks_when_no_tracked_tasks(
    tmp_path: Path,
) -> None:
    stub = _NonEventResettableMcpStub("mcp_agent", has_tasks=False)
    assert isinstance(stub, McpAgentProtocol)
    assert not hasattr(stub, "reset_events")

    manager = _make_manager(tmp_path)
    seeded = manager.create_session()
    sid = _session_id(seeded)
    await _close_cleanly(manager, seeded)

    loaded = manager.load_session(sid)
    assert loaded is not None
    try:
        await SessionHydrator().hydrate_session(
            session=loaded,
            agents={"mcp_agent": cast("AgentProtocol", stub)},
            fallback_agent_name="mcp_agent",
        )
    finally:
        await _close_cleanly(manager, loaded)


@pytest.mark.asyncio
async def test_p1_5_hydrator_resets_tracked_tasks_on_non_event_resettable_mcp_agent(
    tmp_path: Path,
) -> None:
    stub = _NonEventResettableMcpStub("mcp_agent", has_tasks=True)
    assert isinstance(stub, McpAgentProtocol)
    assert not hasattr(stub, "reset_events")

    manager = _make_manager(tmp_path)
    seeded = manager.create_session()
    sid = _session_id(seeded)
    await _close_cleanly(manager, seeded)

    loaded = manager.load_session(sid)
    assert loaded is not None
    try:
        await SessionHydrator().hydrate_session(
            session=loaded,
            agents={"mcp_agent": cast("AgentProtocol", stub)},
            fallback_agent_name="mcp_agent",
        )
        assert stub.aggregator.reset_called is True
    finally:
        await _close_cleanly(manager, loaded)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "corrupt_payload",
    [
        "{not valid json",
        json.dumps({"schema_version": 999, "session_id": "bad"}),
    ],
)
async def test_p1_5_hydrator_corrupt_session_json_fails_closed(
    tmp_path: Path,
    corrupt_payload: str,
) -> None:
    manager = _make_manager(tmp_path)
    seeded = manager.create_session()
    sid = _session_id(seeded)
    session_dir = seeded.directory
    await _close_cleanly(manager, seeded)

    # Corrupt session.json on disk with no live handle held.
    (session_dir / "session.json").write_text(corrupt_payload, encoding="utf-8")

    # Loading or reading a corrupt session must fail closed (return None or raise)
    # and never hydrate via a synthesized resumable=True fallback.
    try:
        loaded = manager.load_session(sid)
    except (ValueError, json.JSONDecodeError, NonResumableSessionError):
        loaded = None

    if loaded is not None:
        try:
            agent = _SimpleHistoryAgent("main")
            with pytest.raises((ValueError, json.JSONDecodeError, NonResumableSessionError)):
                await SessionHydrator().hydrate_session(
                    session=loaded,
                    agents={"main": cast("AgentProtocol", agent)},
                    fallback_agent_name="main",
                )
        finally:
            await _close_cleanly(manager, loaded)

    read_session = getattr(manager, "read_session", None)
    if callable(read_session):
        try:
            stored = read_session(sid)
        except (ValueError, json.JSONDecodeError, NonResumableSessionError):
            stored = None
        if stored is not None:
            agent = _SimpleHistoryAgent("main")
            with pytest.raises((ValueError, json.JSONDecodeError, NonResumableSessionError)):
                await SessionHydrator().hydrate_session(
                    session=stored,
                    agents={"main": cast("AgentProtocol", agent)},
                    fallback_agent_name="main",
                )


# ---------------------------------------------------------------------------
# P0-3, P0-4, P0-5, P1-6: ACP, SessionRuntime & Context Isolation Contracts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_3_acp_resolve_session_for_save_retains_owner_lease_across_turns(
    tmp_path: Path,
) -> None:
    acp_id = "acp-retained-1"
    seed_mgr = _make_manager(tmp_path, retain_multiple=True)
    seed_session = seed_mgr.create_session_with_id(acp_id)
    await seed_session.save_history(cast("AgentProtocol", _SimpleHistoryAgent()))
    await _close_cleanly(seed_mgr, seed_session)

    # Fresh manager sees the existing ACP session on disk (unloaded).
    mgr1 = _make_manager(tmp_path, retain_multiple=True)
    mgr2 = _make_manager(tmp_path, retain_multiple=True)
    try:
        identity = resolve_session_for_save(
            current_session=None,
            get_manager=lambda _cwd: mgr1,
            context=SessionSaveContext(
                acp_session_id=acp_id,
                session_cwd=tmp_path,
                session_store_scope="workspace",
                session_store_cwd=tmp_path,
            ),
            seed_metadata=None,
        )
        await identity.session.save_history(cast("AgentProtocol", _SimpleHistoryAgent()))

        assert _owns_session(mgr1, identity.session) is True
        with pytest.raises(SessionBusyError):
            mgr2.load_session(acp_id)
    finally:
        mgr1.close()
        mgr2.close()


@pytest.mark.asyncio
async def test_p0_4_session_runtime_replace_existing_replaces_owned_session(
    tmp_path: Path,
) -> None:
    acp_id = "acp-replace-owned"
    manager = _make_manager(tmp_path, retain_multiple=True, session_format=8)
    try:
        original = manager.create_session_with_id(acp_id)
        original.set_title("Old Title")
        await original.save_history(cast("AgentProtocol", _SimpleHistoryAgent("main")))
        assert (original.directory / "history_main.json").exists()
        assert _owns_session(manager, original) is True

        runtime = SessionManagerCommandRuntime(explicit_manager=manager)
        replaced = runtime.create_session(
            session_name=None,
            session_id=acp_id,
            replace_existing=True,
        )
        assert not (replaced.directory / "history_main.json").exists()
        snap = _session_snapshot(replaced)
        assert snap.metadata.title != "Old Title"
        assert _owns_session(manager, replaced) is True
    finally:
        manager.close()


async def _setup_two_acp_sessions_with_handler(
    manager: SessionManager,
) -> SlashCommandHandler:
    s1 = manager.create_session_with_id("acp-1")
    await s1.save_history(
        cast(
            "AgentProtocol",
            _SimpleHistoryAgent("main", [Prompt.user("from-1"), Prompt.assistant("ack-1")]),
        )
    )
    s2 = manager.create_session_with_id("acp-2")
    await s2.save_history(
        cast(
            "AgentProtocol",
            _SimpleHistoryAgent("main", [Prompt.user("from-2"), Prompt.assistant("ack-2")]),
        )
    )
    # Ensure shared manager.current_session points to acp-2 while handler targets acp-1.
    assert _session_id(manager.current_session) == "acp-2"

    agent = _SimpleHistoryAgent("main")
    agent.context = Context()
    agent.context.session_manager = manager
    instance = AgentInstance(
        app=cast("Any", StaticAgentProvider({"main": cast("AgentProtocol", agent)})),
        agents={"main": cast("AgentProtocol", agent)},
        registry_version=0,
    )
    return SlashCommandHandler(
        session_id="acp-1",
        instance=instance,
        primary_agent_name="main",
    )


@pytest.mark.asyncio
async def test_p0_5_acp_slash_pin_targets_explicit_acp_session_id(
    tmp_path: Path,
) -> None:
    manager = _make_manager(tmp_path, retain_multiple=True)
    try:
        handler = await _setup_two_acp_sessions_with_handler(manager)

        await handle_session(handler, "pin Pinned Title")
        snap1 = _read_snapshot(manager, "acp-1")
        snap2 = _read_snapshot(manager, "acp-2")
        assert snap1 is not None and snap1.metadata.pinned is True
        assert snap1.metadata.title == "Pinned Title"
        assert snap2 is not None and snap2.metadata.pinned is False
        assert manager.current_session is not None
        assert _session_id(manager.current_session) == "acp-2"

        await handle_session(handler, "unpin")
        snap1 = _read_snapshot(manager, "acp-1")
        snap2 = _read_snapshot(manager, "acp-2")
        assert snap1 is not None and snap1.metadata.pinned is False
        assert snap2 is not None and snap2.metadata.pinned is False
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_p0_5_acp_slash_fork_targets_explicit_acp_session_id_or_rejects_safely(
    tmp_path: Path,
) -> None:
    manager = _make_manager(tmp_path, retain_multiple=True)
    try:
        handler = await _setup_two_acp_sessions_with_handler(manager)

        before_ids = {_session_id(entry) for entry in manager.list_sessions()}
        before_snap1 = _read_snapshot(manager, "acp-1")
        before_snap2 = _read_snapshot(manager, "acp-2")
        assert before_snap1 is not None
        assert before_snap2 is not None

        response = await handle_session(handler, "fork Forked From 1")

        after_ids = {_session_id(entry) for entry in manager.list_sessions()}
        new_ids = after_ids - before_ids
        after_snap1 = _read_snapshot(manager, "acp-1")
        after_snap2 = _read_snapshot(manager, "acp-2")

        # Shared manager.current_session and acp-2 must never be mutated by acp-1's /session fork.
        assert manager.current_session is not None
        assert _session_id(manager.current_session) == "acp-2"
        assert after_snap2 == before_snap2

        if not new_ids:
            # (a) Safe explicit rejection in multi-session ACP: no new session, acp-1 untouched.
            assert after_snap1 == before_snap1
            assert response.strip()
        else:
            # (b) Scoped fork from acp-1 (never acp-2) without mutating shared current_session.
            assert len(new_ids) == 1
            fork_snap = _read_snapshot(manager, next(iter(new_ids)))
            assert fork_snap is not None
            assert fork_snap.continuation.lineage.forked_from == "acp-1"
    finally:
        manager.close()


def test_p0_5_subagent_tool_links_child_to_explicit_acp_session_id(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path, retain_multiple=True)
    try:
        s1 = manager.create_session_with_id("acp-1")
        s2 = manager.create_session_with_id("acp-2")
        assert _session_id(manager.current_session) == "acp-2"

        ctx = Context()
        ctx.session_manager = manager
        ctx.acp = cast("Any", SimpleNamespace(session_id="acp-1"))
        parent_agent = SimpleNamespace(name="parent", context=ctx)

        child = _create_child_session(
            cast("Any", parent_agent),
            alias_slug="worker",
            label="Worker",
            task_preview="do work",
        )
        assert child is not None
        assert child.directory.is_relative_to(s1.directory / "children")
        assert not child.directory.is_relative_to(s2.directory / "children")
        child_snap = _session_snapshot(child)
        assert child_snap.execution.child_link is not None
        assert child_snap.execution.child_link.parent_session_id == "acp-1"
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_p1_6_initialize_context_store_globally_false_preserves_global_manager(
    tmp_path: Path,
) -> None:
    global_mgr = _make_manager(tmp_path, env_name=".global-home")
    live = global_mgr.create_session()
    set_session_manager(global_mgr)
    try:
        other_settings = Settings(home=str(tmp_path / ".other-home"), session_history=True)
        local_ctx = await initialize_context(other_settings, store_globally=False)
        try:
            assert get_active_session_manager() is global_mgr
            assert _owns_session(global_mgr, live) is True
        finally:
            if (
                local_ctx.session_manager is not None
                and local_ctx.session_manager is not global_mgr
            ):
                local_ctx.session_manager.close()
    finally:
        reset_session_manager()
        global_mgr.close()


# ---------------------------------------------------------------------------
# INV-10: WorkbenchApp Idle Slash TurnOwner Serialization & execute_turn Parity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inv10_workbench_idle_session_slash_acquires_turn_owner() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sent: list[object] = []
    slash_started = asyncio.Event()
    release_slash = asyncio.Event()
    saw_turn_active: list[bool] = []

    async def fake_send(payload: object, _agent: str) -> None:
        sent.append(payload)

    app = WorkbenchApp(send_func=fake_send, reducer=reducer, store=store, default_agent="dev")

    async def fake_invoke_slash(*args: Any, **kwargs: Any) -> LiveSlashOutcome:
        del args, kwargs
        saw_turn_active.append(app.is_turn_active)
        slash_started.set()
        await release_slash.wait()
        return LiveSlashOutcome(handled=True)

    app.controller._invoke_slash_command = fake_invoke_slash  # type: ignore[method-assign]

    async with app.run_test(size=(100, 30)) as pilot:
        app._submit_text_direct("/session new")
        await asyncio.wait_for(slash_started.wait(), timeout=2.0)

        # TurnOwner must be held during the idle /session command so wakes cannot interleave.
        assert saw_turn_active == [True]
        assert app.is_turn_active is True

        app.dispatch_wake_payload("concurrent wake")
        await pilot.pause(0.1)
        assert sent == [], "Concurrent wake must not interleave mid-/session command"

        release_slash.set()
        await pilot.pause(0.2)
        assert sent == ["concurrent wake"]


@pytest.mark.asyncio
async def test_inv10_controller_execute_turn_requeue_text_parity() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sent: list[object] = []

    async def fake_send(payload: object, _agent: str) -> None:
        sent.append(payload)

    controller = LiveSessionController(
        store=store,
        reducer=reducer,
        send_func=fake_send,
        current_agent="dev",
    )

    async def fake_invoke(*args: Any, **kwargs: Any) -> LiveSlashOutcome:
        del args, kwargs
        return LiveSlashOutcome(handled=True, requeue_text="requeued prompt")

    controller._invoke_slash_command = fake_invoke  # type: ignore[method-assign]
    io = LiveCommandIO(live_mode="fullscreen", store=store, reducer=reducer, agent_name="dev")

    await controller.execute_turn("/custom", command_io=io)

    queued_texts = [item.text for item in store.queued_inputs]
    assert "requeued prompt" in sent or "requeued prompt" in queued_texts


@pytest.mark.asyncio
async def test_inv10_controller_execute_turn_should_exit_signals_view_exit() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    exit_requested = False

    class _ViewStub:
        def request_exit(self) -> None:
            nonlocal exit_requested
            exit_requested = True

        def set_plugin_keymap(self, keymap: Any) -> None:
            del keymap

    controller = LiveSessionController(
        store=store,
        reducer=reducer,
        current_agent="dev",
    )
    controller.attach_view(cast("Any", _ViewStub()))

    async def fake_invoke(*args: Any, **kwargs: Any) -> LiveSlashOutcome:
        del args, kwargs
        return LiveSlashOutcome(handled=True, should_exit=True)

    controller._invoke_slash_command = fake_invoke  # type: ignore[method-assign]
    io = LiveCommandIO(live_mode="fullscreen", store=store, reducer=reducer, agent_name="dev")

    rc = await controller.execute_turn("/exit", command_io=io)
    assert rc == 0
    assert exit_requested is True


@pytest.mark.asyncio
async def test_inv10_controller_execute_turn_leading_file_mention_not_misrouted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "notes.md").write_text("hello notes\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    sent: list[object] = []
    slash_invoked: list[str] = []

    async def fake_send(payload: object, _agent: str) -> None:
        sent.append(payload)

    controller = LiveSessionController(
        store=store,
        reducer=reducer,
        send_func=fake_send,
        current_agent="dev",
    )

    async def fail_if_slash(raw_cmd: str, *args: Any, **kwargs: Any) -> LiveSlashOutcome:
        del args, kwargs
        slash_invoked.append(raw_cmd)
        return LiveSlashOutcome(handled=True)

    controller._invoke_slash_command = fail_if_slash  # type: ignore[method-assign]
    io = LiveCommandIO(live_mode="fullscreen", store=store, reducer=reducer, agent_name="dev")

    await controller.execute_turn("#notes.md explain this", command_io=io)

    assert slash_invoked == [], f"Leading #file mention misrouted to slash: {slash_invoked}"
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_inv10_live_session_mutations_emit_report_current_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _make_manager(tmp_path)
    agent = _SimpleHistoryAgent("dev")
    provider = StaticAgentProvider({"dev": cast("AgentProtocol", agent)})
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    io = LiveCommandIO(live_mode="fullscreen", store=store, reducer=reducer, agent_name="dev")

    reported: list[tuple[Any, str | None]] = []

    def spy_report_current_session(
        mgr: Any,
        *,
        agent: Any = None,
        agent_lookup: Any = None,
    ) -> None:
        del agent, agent_lookup
        cur = getattr(mgr, "current_session", None)
        reported.append((mgr, _session_id(cur) if cur is not None else None))

    monkeypatch.setattr(herdr_session_mod, "report_current_session", spy_report_current_session)
    for mod in (live_command_io_mod, live_controller_mod):
        if hasattr(mod, "report_current_session"):
            monkeypatch.setattr(mod, "report_current_session", spy_report_current_session)

    controller = LiveSessionController(
        store=store,
        reducer=reducer,
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        session_manager=manager,
    )

    try:
        await controller.execute_turn("/session new", command_io=io)
        assert manager.current_session is not None
        new_sid = _session_id(manager.current_session)
        assert len(reported) >= 1, "Live /session new must invoke report_current_session()"
        assert reported[-1] == (manager, new_sid)

        count_after_new = len(reported)
        await controller.execute_turn("/session title Live Title", command_io=io)
        assert len(reported) > count_after_new, (
            "Live /session title must invoke report_current_session()"
        )
        assert _session_snapshot(manager.current_session).metadata.title == "Live Title"

        count_after_title = len(reported)
        await controller.execute_turn("/session pin on", command_io=io)
        assert len(reported) > count_after_title, (
            "Live /session pin must invoke report_current_session()"
        )
        assert _session_snapshot(manager.current_session).metadata.pinned is True
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# P1-7 / INV-3: Trace Exporter Path Containment, Corrupt Trajectory Guard &
# Closed Handle Trajectory Refusal
# ---------------------------------------------------------------------------


def test_p1_7_trace_exporter_refuses_history_file_outside_session_dir(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path, session_format=8)
    session = manager.create_session()
    sid = _session_id(session)
    _abort_or_release(manager, session)

    outside_history = tmp_path / "outside.json"
    save_json(
        [
            Prompt.user("secret"),
            Prompt.assistant("leaked"),
        ],
        str(outside_history),
    )

    rel_escape = os.path.relpath(outside_history, session.directory)
    assert rel_escape.startswith("..")

    now = datetime.now(timezone.utc)
    snapshot = SessionSnapshot(
        session_id=sid,
        created_at=now,
        last_activity=now,
        metadata=SessionMetadataSnapshot(title="escape-test"),
        continuation=SessionContinuationSnapshot(
            active_agent="main",
            agents={"main": SessionAgentSnapshot(history_file=rel_escape)},
        ),
        execution=SessionExecutionSnapshot(),
    )
    (session.directory / "session.json").write_text(
        snapshot.model_dump_json(indent=2),
        encoding="utf-8",
    )

    exporter = SessionTraceExporter(session_manager=manager)
    with pytest.raises((SessionExportReadError, InvalidSessionExportTargetError)):
        exporter.export(
            ExportRequest(
                target=sid,
                agent_name="main",
                format="codex",
                output_path=tmp_path / "out.jsonl",
            )
        )


@pytest.mark.asyncio
async def test_p1_7_trace_exporter_tolerates_corrupt_trajectory_json(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path, session_format=8)
    session = manager.create_session()
    await session.save_history(cast("AgentProtocol", _SimpleHistoryAgent("main")))
    sid = _session_id(session)
    await _close_cleanly(manager, session)

    trajectories_dir = session.directory / "trajectories"
    trajectories_dir.mkdir(parents=True, exist_ok=True)
    (trajectories_dir / "bad.json").write_text("{corrupt json", encoding="utf-8")

    output_path = tmp_path / "exported_atif.json"
    exporter = SessionTraceExporter(session_manager=manager)
    result = exporter.export(
        ExportRequest(target=sid, agent_name="main", format="atif", output_path=output_path)
    )

    assert result.output_path == output_path.resolve()
    exported_payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert exported_payload["steps"]


@pytest.mark.asyncio
async def test_inv3_save_trajectory_record_refuses_deleted_or_closed_session(
    tmp_path: Path,
) -> None:
    manager = _make_manager(tmp_path)
    session = manager.create_session()
    sid = _session_id(session)
    session_dir = session.directory

    # Close and delete the session directory.
    await _close_cleanly(manager, session)
    assert manager.delete_session(sid) is True
    assert not session_dir.exists()

    record = TrajectoryRecord(
        trajectory_id=new_trajectory_id(),
        session_id=sid,
        parent_agent_name="parent",
        agent_name="child[1]",
        template_agent_name="child",
        tool_name="agent__child",
        parent_tool_call_id="call_1",
        use_history=False,
        started_at="2026-12-11T12:00:00Z",
        completed_at="2026-12-11T12:00:01Z",
        tool_input_schema=None,
        tool_arguments=None,
        effective_tool_arguments=None,
        rendered_child_input=None,
        messages=[Prompt.user("hi"), Prompt.assistant("bye")],
    )

    with pytest.raises(SessionClosedError):
        await session.save_trajectory_record(record)
    with pytest.raises(SessionClosedError):
        await save_trajectory_record(session, record)

    assert not (session_dir / "trajectories").exists()
    assert not session_dir.exists()


# ---------------------------------------------------------------------------
# WP-3 Review Findings 1-5, 7-10, 12 Regression Tests
# ---------------------------------------------------------------------------


def test_p0_1_delete_session_refuses_store_infra_symlinks_and_non_sessions(
    tmp_path: Path,
) -> None:
    manager = _make_manager(tmp_path)
    try:
        # Ensure .locks and .staging exist.
        s = manager.create_session()
        sid = _session_id(s)
        manager.release_session(sid)
        locks_dir = manager.base_dir / ".locks"
        staging_dir = manager.base_dir / ".staging"
        locks_dir.mkdir(exist_ok=True)
        staging_dir.mkdir(exist_ok=True)
        locks_marker = locks_dir / "keep.txt"
        staging_marker = staging_dir / "keep.txt"
        locks_marker.write_text("keep", encoding="utf-8")
        staging_marker.write_text("keep", encoding="utf-8")

        # Outside directory with a file, linked via symlink inside base_dir.
        outside_dir = tmp_path / "outside-target"
        outside_dir.mkdir()
        outside_file = outside_dir / "secret.txt"
        outside_file.write_text("do not delete", encoding="utf-8")
        (outside_dir / "session.json").write_text("{}", encoding="utf-8")
        symlink_dir = manager.base_dir / "evil-link"
        symlink_dir.symlink_to(outside_dir, target_is_directory=True)

        # Plain directory without session.json.
        plain_dir = manager.base_dir / "plain-folder"
        plain_dir.mkdir()
        plain_file = plain_dir / "notes.txt"
        plain_file.write_text("keep me", encoding="utf-8")

        assert manager.delete_session(".locks") is False
        assert manager.delete_session_result(".locks").status == "invalid"
        assert locks_marker.exists()

        assert manager.delete_session(".staging") is False
        assert manager.delete_session_result(".staging").status == "invalid"
        assert staging_marker.exists()

        assert manager.delete_session("evil-link") is False
        assert manager.delete_session_result("evil-link").status == "invalid"
        assert outside_file.exists()
        assert symlink_dir.is_symlink()

        assert manager.delete_session("plain-folder") is False
        assert manager.delete_session_result("plain-folder").status == "invalid"
        assert plain_file.exists()

        # Legitimate unowned session still deletes cleanly.
        assert manager.delete_session(sid) is True
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_p0_2_acp_scoped_resume_and_non_activating_load(tmp_path: Path) -> None:
    # Only v8 supports importing another session's history into a running ACP tab.
    manager = _make_manager(tmp_path, retain_multiple=True, session_format=8)
    try:
        # Seed an unowned persisted session s-saved on disk.
        saved = manager.create_session_with_id("s-saved")
        await saved.save_history(
            cast(
                "AgentProtocol",
                _SimpleHistoryAgent("main", [Prompt.user("saved-q"), Prompt.assistant("saved-a")]),
            )
        )
        await _close_cleanly(manager, saved)
        assert not manager.owns_session("s-saved")

        # Create two ACP sessions; acp-2 is empty and currently active on shared manager.
        s1 = manager.create_session_with_id("acp-1")
        s2 = manager.create_session_with_id("acp-2")
        assert _session_id(manager.current_session) == "acp-2"

        # Non-activating load of s1 must not flip manager.current_session.
        loaded_s1 = manager.load_session("acp-1", activate=False)
        assert loaded_s1 is s1
        assert _session_id(manager.current_session) == "acp-2"

        agent1 = _SimpleHistoryAgent("main", [])
        agent1.context = Context()
        agent1.context.session_manager = manager
        instance1 = AgentInstance(
            app=cast("Any", StaticAgentProvider({"main": cast("AgentProtocol", agent1)})),
            agents={"main": cast("AgentProtocol", agent1)},
            registry_version=0,
        )
        handler1 = SlashCommandHandler(
            session_id="acp-1",
            instance=instance1,
            primary_agent_name="main",
        )

        # acp-1 resumes unowned s-saved: hydrates agent1, keeps acp-2 intact & current,
        # and does NOT retain an owner lease on s-saved.
        response = await handle_session(handler1, "resume s-saved")
        assert "Resumed session:" in response
        assert len(agent1.message_history) == 2
        assert _session_id(manager.current_session) == "acp-2"
        assert manager.owns_session("acp-2")
        assert s2.directory.exists()
        assert not manager.owns_session("s-saved")
        assert not manager.is_session_owned("s-saved")

        # acp-1 trying to resume active sibling acp-2 must fail cleanly with busy error.
        busy_response = await handle_session(handler1, "resume acp-2")
        assert "active" in busy_response.lower() or "busy" in busy_response.lower()
        assert _session_id(manager.current_session) == "acp-2"
        assert manager.owns_session("acp-2")
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_p0_3_explicit_acp_session_id_never_falls_through_to_current_or_first(
    tmp_path: Path,
) -> None:
    manager = _make_manager(tmp_path, retain_multiple=True)
    try:
        # acp-2 is persisted and is manager.current_session; acp-1 is brand new (unpersisted).
        s2 = manager.create_session_with_id("acp-2")
        await s2.save_history(
            cast(
                "AgentProtocol",
                _SimpleHistoryAgent("main", [Prompt.user("from-2"), Prompt.assistant("ack-2")]),
            )
        )
        before_snap2 = _read_snapshot(manager, "acp-2")
        assert before_snap2 is not None
        assert _session_id(manager.current_session) == "acp-2"

        agent1 = _SimpleHistoryAgent("main", [])
        agent1.context = Context()
        agent1.context.session_manager = manager
        instance1 = AgentInstance(
            app=cast("Any", StaticAgentProvider({"main": cast("AgentProtocol", agent1)})),
            agents={"main": cast("AgentProtocol", agent1)},
            registry_version=0,
        )
        handler1 = SlashCommandHandler(
            session_id="acp-1",
            instance=instance1,
            primary_agent_name="main",
        )

        # unpin on unpersisted acp-1 must warn and never touch acp-2.
        unpin_resp = await handle_session(handler1, "unpin")
        assert "not found" in unpin_resp.lower() or "not yet saved" in unpin_resp.lower()
        assert _read_snapshot(manager, "acp-2") == before_snap2
        assert _session_id(manager.current_session) == "acp-2"

        # fork on unpersisted acp-1 must warn and never fork acp-2.
        before_ids = {_session_id(entry) for entry in manager.list_sessions()}
        fork_resp = await handle_session(handler1, "fork Should Not Fork 2")
        assert "no persisted session" in fork_resp.lower()
        assert {_session_id(entry) for entry in manager.list_sessions()} == before_ids
        assert _read_snapshot(manager, "acp-2") == before_snap2
        assert _session_id(manager.current_session) == "acp-2"

        # pin on unpersisted acp-1 creates ONLY acp-1 and pins it, never touching acp-2.
        pin_resp = await handle_session(handler1, "pin Brand New Pin")
        assert "Pinned session: Brand New Pin" in pin_resp
        snap1 = _read_snapshot(manager, "acp-1")
        snap2 = _read_snapshot(manager, "acp-2")
        assert snap1 is not None and snap1.metadata.pinned is True
        assert snap1.metadata.title == "Brand New Pin"
        assert snap2 == before_snap2
        assert _session_id(manager.current_session) == "acp-2"
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_p1_4_replace_existing_checks_deletion_and_preserves_history_on_busy_child(
    tmp_path: Path,
) -> None:
    manager = _make_manager(tmp_path, retain_multiple=True)
    try:
        s1 = manager.create_session_with_id("acp-1")
        initial_history = [Prompt.user("keep me"), Prompt.assistant("kept")]
        agent1 = _SimpleHistoryAgent("main", list(initial_history))
        agent1.context = Context()
        agent1.context.session_manager = manager
        agent1.context.acp = cast("Any", SimpleNamespace(session_id="acp-1"))
        await s1.save_history(cast("AgentProtocol", agent1))

        # Spawn an active owned child session under acp-1 so deleting acp-1 must fail.
        child = _create_child_session(
            cast("Any", agent1),
            alias_slug="worker",
            label="Worker",
            task_preview="busy child",
        )
        assert child is not None

        instance1 = AgentInstance(
            app=cast("Any", StaticAgentProvider({"main": cast("AgentProtocol", agent1)})),
            agents={"main": cast("AgentProtocol", agent1)},
            registry_version=0,
        )
        handler1 = SlashCommandHandler(
            session_id="acp-1",
            instance=instance1,
            primary_agent_name="main",
        )

        response = await handle_session(handler1, "new Fresh Title")
        assert "active" in response.lower() or "error" in response.lower()
        # Live agent history must NOT have been cleared.
        assert len(agent1.message_history) == 2
        # Original session + history on disk must still be intact.
        snap1 = _read_snapshot(manager, "acp-1")
        assert snap1 is not None
        assert "main" in snap1.continuation.agents
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_p1_5_acp_teardown_releases_dynamically_acquired_lease(tmp_path: Path) -> None:
    from fast_agent.acp.server.agent_acp_server import AgentACPServer
    from fast_agent.acp.server.models import ACPSessionState

    manager = _make_manager(tmp_path, retain_multiple=True)
    other_manager = _make_manager(tmp_path)
    try:
        acp_id = "acp-dynamic-lease"
        ctx = Context()
        ctx.session_manager = manager
        ctx.acp = cast("Any", SimpleNamespace(session_id=acp_id))
        parent_agent = SimpleNamespace(name="parent", context=ctx)

        # Dynamically acquire acp_id via _create_child_session while persisted_session stays None.
        child = _create_child_session(
            cast("Any", parent_agent),
            alias_slug="worker",
            label="Worker",
            task_preview="child work",
        )
        assert child is not None
        await _close_cleanly(manager, child)
        assert manager.owns_session(acp_id)

        instance = AgentInstance(
            app=cast("Any", StaticAgentProvider({})),
            agents={},
            registry_version=0,
        )
        state = ACPSessionState(
            session_id=acp_id,
            instance=instance,
            persisted_session=None,
            session_manager=manager,
        )

        server = object.__new__(AgentACPServer)
        await AgentACPServer._cleanup_session_state(server, acp_id, state)

        assert not manager.owns_session(acp_id)
        # Second SessionManager must immediately be able to load acp_id.
        loaded = other_manager.load_session(acp_id)
        assert loaded is not None
        assert _session_id(loaded) == acp_id
    finally:
        other_manager.close()
        manager.close()


def test_p1_7_cross_loop_close_cleanly_waits_for_metadata_and_pointer_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    manager = _make_manager(tmp_path)
    try:
        session = manager.create_session()
        sid = _session_id(session)

        entered_commit = threading.Event()
        release_commit = threading.Event()
        commit_finished = threading.Event()
        original_commit = session._commit_clean_close_metadata

        def _slow_commit() -> tuple[str | None, str | None]:
            entered_commit.set()
            assert release_commit.wait(timeout=5.0)
            res = original_commit()
            commit_finished.set()
            return res

        monkeypatch.setattr(session, "_commit_clean_close_metadata", _slow_commit)

        loop1_errors: list[BaseException] = []
        loop2_errors: list[BaseException] = []
        loop2_saw_commit_finished: list[bool] = []
        loop2_saw_closed: list[bool] = []

        def _run_loop1() -> None:
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(session.close_cleanly())
            except BaseException as exc:
                loop1_errors.append(exc)
            finally:
                loop.close()

        def _run_loop2() -> None:
            assert entered_commit.wait(timeout=5.0)
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(session.close_cleanly())
                loop2_saw_commit_finished.append(commit_finished.is_set())
                loop2_saw_closed.append(not manager.is_session_owned(sid))
            except BaseException as exc:
                loop2_errors.append(exc)
            finally:
                loop.close()

        t1 = threading.Thread(target=_run_loop1)
        t2 = threading.Thread(target=_run_loop2)
        t1.start()
        t2.start()

        assert entered_commit.wait(timeout=5.0)
        # Give loop 2 time to enter close_cleanly and block on _close_done_event.
        time.sleep(0.15)
        assert t2.is_alive(), "Loop 2 returned before Loop 1 finished clean-close metadata commit!"
        release_commit.set()

        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert not loop1_errors
        assert not loop2_errors
        assert loop2_saw_commit_finished == [True]
        assert loop2_saw_closed == [True]
    finally:
        manager.close()


def test_p1_8_fork_session_rejects_escaping_and_symlinked_files(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path, session_format=8)
    try:
        outside_file = tmp_path / "outside.json"
        outside_file.write_text('{"secret": true}', encoding="utf-8")

        # Case 1: Snapshot history_file traverses outside source_dir.
        s1 = manager.create_session()
        s1_id = _session_id(s1)
        s1.patch_snapshot(
            lambda snap: snap.continuation.agents.__setitem__(
                "main",
                SessionAgentSnapshot(history_file="../outside.json"),
            )
        )
        manager.release_session(s1_id)

        with pytest.raises(ValueError, match="traverse"):
            manager.fork_session(s1_id)

        staging_root = manager.base_dir / ".staging"
        assert not staging_root.exists() or list(staging_root.iterdir()) == []

        # Case 2: Symlinked history file inside source_dir pointing outside.
        s2 = manager.create_session()
        s2_id = _session_id(s2)
        (s2.directory / "history_main.json").symlink_to(outside_file)
        s2.patch_snapshot(
            lambda snap: snap.continuation.agents.__setitem__(
                "main",
                SessionAgentSnapshot(history_file="history_main.json"),
            )
        )
        manager.release_session(s2_id)

        with pytest.raises(ValueError, match="symlink"):
            manager.fork_session(s2_id)

        assert not staging_root.exists() or list(staging_root.iterdir()) == []

        # Case 3: Symlinked PTC store file pointing outside.
        s3 = manager.create_session()
        s3_id = _session_id(s3)
        (s3.directory / "ptc.json").symlink_to(outside_file)
        s3.patch_snapshot(
            lambda snap: snap.continuation.agents.__setitem__(
                "main",
                SessionAgentSnapshot(ptc_store_file="ptc.json"),
            )
        )
        manager.release_session(s3_id)

        with pytest.raises(ValueError, match="symlink"):
            manager.fork_session(s3_id)

        assert not staging_root.exists() or list(staging_root.iterdir()) == []
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_p1_9_p1_10_atif_export_skips_symlinks_and_malformed_trajectories(
    tmp_path: Path,
) -> None:
    manager = _make_manager(tmp_path, session_format=8)
    try:
        session = manager.create_session()
        await session.save_history(cast("AgentProtocol", _SimpleHistoryAgent("main")))
        sid = _session_id(session)
        await _close_cleanly(manager, session)

        trajectories_dir = session.directory / "trajectories"
        trajectories_dir.mkdir(parents=True, exist_ok=True)

        # Valid JSON trajectory with malformed messages (P1-10).
        (trajectories_dir / "01_malformed.json").write_text(
            json.dumps(
                {
                    "trajectory_id": "traj-bad",
                    "session_id": sid,
                    "parent_agent_name": "main",
                    "agent_name": "worker-bad",
                    "messages": [{"role": "not-a-valid-role", "content": 12345}],
                }
            ),
            encoding="utf-8",
        )

        # Valid second trajectory alongside malformed one.
        valid_messages = [
            Prompt.user("subtask").model_dump(mode="json"),
            Prompt.assistant("subresult").model_dump(mode="json"),
        ]
        (trajectories_dir / "02_valid.json").write_text(
            json.dumps(
                {
                    "trajectory_id": "traj-good",
                    "session_id": sid,
                    "parent_agent_name": "main",
                    "agent_name": "worker-good",
                    "messages": valid_messages,
                }
            ),
            encoding="utf-8",
        )

        # Symlinked trajectory pointing outside session_dir (P1-9).
        outside_traj = tmp_path / "outside_traj.json"
        outside_traj.write_text(
            json.dumps(
                {
                    "trajectory_id": "traj-evil",
                    "session_id": sid,
                    "parent_agent_name": "main",
                    "agent_name": "worker-evil",
                    "messages": valid_messages,
                }
            ),
            encoding="utf-8",
        )
        (trajectories_dir / "03_evil.json").symlink_to(outside_traj)

        # Symlinked child directory pointing outside session_dir (P1-9).
        outside_child = tmp_path / "outside_child"
        outside_child.mkdir()
        children_dir = session.directory / "children"
        children_dir.mkdir(parents=True, exist_ok=True)
        (children_dir / "evil-child").symlink_to(outside_child, target_is_directory=True)

        output_path = tmp_path / "exported_atif_guard.json"
        exporter = SessionTraceExporter(session_manager=manager)
        result = exporter.export(
            ExportRequest(target=sid, agent_name="main", format="atif", output_path=output_path)
        )
        assert result.output_path == output_path.resolve()
        exported = json.loads(output_path.read_text(encoding="utf-8"))
        assert exported["steps"]
        sub_ids = [sub["trajectory_id"] for sub in exported.get("subagent_trajectories", [])]
        assert "traj-good" in sub_ids
        assert "traj-bad" not in sub_ids
        assert "traj-evil" not in sub_ids
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_p2_12_acp_session_list_highlights_explicit_session_id(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path, retain_multiple=True)
    try:
        handler = await _setup_two_acp_sessions_with_handler(manager)
        # manager.current_session is acp-2, while handler.session_id is acp-1.
        assert _session_id(manager.current_session) == "acp-2"
        list_markdown = await handle_session(handler, "list")
        lines = list_markdown.splitlines()
        acp1_lines = [line for line in lines if "acp-1" in line]
        acp2_lines = [line for line in lines if "acp-2" in line]
        assert acp1_lines and any(
            "current" in line.lower() or "▶" in line or "*" in line for line in acp1_lines
        )
        assert acp2_lines and not any(
            "▶" in line or "(current)" in line.lower() for line in acp2_lines
        )
    finally:
        manager.close()
