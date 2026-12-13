"""Phase 2 Host Integration parity & behavior tests for StreamSession and WorkbenchApp."""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from a2a.types import AgentCard, AgentInterface, AgentProvider, AgentSkill
from mcp_types import Tool

from fast_agent.a2a.config import A2AAgentConfig
from fast_agent.a2a.remote_agent import A2ARemoteAgent
from fast_agent.agents.agent_types import AgentConfig, AgentType
from fast_agent.tools.tool_surface import (
    ProgrammaticSurface,
    SurfaceTool,
    ToolExposure,
    ToolSurface,
)
from fast_agent.ui.live.a2a_sheet import A2AAgentSheet
from fast_agent.ui.live.command_io import (
    LiveCommandIO,
    build_live_tool_capability_sheet,
    dispatch_live_slash_command,
)
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.model_picker_sheet import ModelPickerOutcome, ModelPickerSheet
from fast_agent.ui.live.picker_sheets import ToolCapabilitySheet
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.stream_session import (
    KeyEvent,
    StreamSession,
    TerminalInputParser,
    TextEvent,
)
from fast_agent.ui.live.widgets import LiveComposer
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.prompt.completion_adapter import (
    CompletionAdapter,
    CompletionCandidate,
    completion_frame,
)

if TYPE_CHECKING:
    from pathlib import Path


# ---------------------------------------------------------------------------
# Shared test doubles
# ---------------------------------------------------------------------------


def _make_sample_surface() -> ToolSurface:
    return ToolSurface(
        tools=(
            SurfaceTool(
                tool=Tool(name="exec_sandbox", description="Execute Python", input_schema={}),
                exposure=ToolExposure.MODEL,
                context_tokens=900,
                direct_reason="code tool",
            ),
            SurfaceTool(
                tool=Tool(name="hf__old_fn", description="Legacy helper", input_schema={}),
                exposure=ToolExposure.PROGRAMMATIC,
                python_name="old_fn",
                source="hf",
                stub="async def old_fn() -> str: ...",
                deferred=True,
                stub_tokens=80,
                context_tokens=0,
            ),
            SurfaceTool(
                tool=Tool(name="hf__new_fn", description="Updated helper", input_schema={}),
                exposure=ToolExposure.PROGRAMMATIC,
                python_name="new_fn",
                source="hf",
                stub="async def new_fn(query: str) -> str: ...",
                deferred=True,
                stub_tokens=95,
                context_tokens=0,
            ),
            SurfaceTool(
                tool=Tool(
                    name="hf__list_files", description="List repository files", input_schema={}
                ),
                exposure=ToolExposure.PROGRAMMATIC,
                python_name="list_files",
                source="hf",
                stub="async def list_files(repo: str) -> list[str]: ...",
                deferred=True,
                stub_tokens=110,
                context_tokens=0,
            ),
        ),
        programmatic=ProgrammaticSurface(
            tool_name="exec_sandbox",
            vocabulary=1,
            tool_format="json",
            instructions="",
            type_check=False,
            max_duration_seconds=30,
            max_memory_mb=256,
            search_active=True,
        ),
    )


class _FakeToolAgent:
    """Minimal agent stub exposing a deterministic ToolSurface."""

    def __init__(self, name: str, surface: ToolSurface | None) -> None:
        self.name = name
        self._surface = surface
        self.llm = SimpleNamespace(
            provider=SimpleNamespace(config_name="anthropic"), model_name="claude-sonnet-4-5"
        )
        self.aggregator = None

    async def resolve_tool_surface(self) -> ToolSurface:
        if self._surface is None:
            return ToolSurface(tools=())
        return self._surface


class _FakeProvider:
    def __init__(self, agents: dict[str, Any]) -> None:
        self._agents = dict(agents)

    def _agent(self, name: str) -> Any:
        return self._agents[name]

    def registered_agents(self) -> dict[str, Any]:
        return self._agents

    def visible_agent_names(self, *, force_include: str | None = None) -> list[str]:
        return list(self._agents.keys())


def _make_remote_a2a_agent(name: str = "researcher") -> A2ARemoteAgent:
    agent = A2ARemoteAgent(
        config=AgentConfig(name=name, agent_type=AgentType.A2A, use_history=True),
        a2a_config=A2AAgentConfig(url=f"https://agents.example.com/{name}", transport="JSONRPC"),
    )
    agent.context_id = "ctx_8f2100001234"
    agent.current_task_id = "tsk_19a000005678"
    agent.last_task_state = "TASK_STATE_WORKING"
    agent.last_event_kind = "status-update"
    agent.task_states = {"tsk_done_1": "TASK_STATE_COMPLETED"}
    agent.remote_card = AgentCard(
        name=f"Remote {name.title()}",
        description="Remote A2A specialist.",
        version="1.0",
        capabilities={},
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        provider=AgentProvider(organization="Example", url="https://agents.example.com"),
        skills=[AgentSkill(id="research", name="Research", description="Search", tags=["web"])],
        supported_interfaces=[
            AgentInterface(
                protocol_binding="JSONRPC",
                protocol_version="0.3",
                url=f"https://agents.example.com/{name}",
            )
        ],
    )
    return agent


def _make_stream_session(
    tmp_path: Path,
    *,
    prompt_provider: Any = None,
    immediate_slash_handler: Any = None,
    submit_turn: Any = None,
) -> StreamSession:
    store = SessionActivityStore()
    store.world.agent_name = "dev"
    reducer = ActivityReducer(store)
    out = io.StringIO()
    renderer = PrimaryStreamRenderer(stream=out, cols=100, rows=30, no_color=True)
    adapter = CompletionAdapter(cwd=tmp_path)
    adapter.path_index.refresh_sync()
    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=submit_turn,
        renderer=renderer,
        output_stream=out,
        completion_adapter=adapter,
        immediate_slash_handler=immediate_slash_handler,
        prompt_provider=prompt_provider,
        no_color=True,
    )
    session._running = True
    return session


def _make_workbench_app(
    tmp_path: Path,
    *,
    prompt_provider: Any = None,
    default_agent: str = "dev",
    available_agents: list[str] | None = None,
    send_func: Any = None,
) -> WorkbenchApp:
    store = SessionActivityStore()
    store.world.agent_name = default_agent
    reducer = ActivityReducer(store)
    adapter = CompletionAdapter(cwd=tmp_path)
    adapter.path_index.refresh_sync()
    return WorkbenchApp(
        store=store,
        reducer=reducer,
        prompt_provider=prompt_provider,
        default_agent=default_agent,
        available_agents=available_agents or [default_agent],
        completion_adapter=adapter,
        send_func=send_func,
    )


async def _wait_for_stream_sheet(session: StreamSession, *, timeout: float = 2.0) -> Any:
    deadline = asyncio.get_running_loop().time() + timeout
    while session._active_sheet is None and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
    assert session._active_sheet is not None, "Expected StreamSession sheet to open"
    return session._active_sheet.sheet


async def _wait_for_workbench_sheet(app: WorkbenchApp, *, timeout: float = 2.0) -> Any:
    deadline = asyncio.get_running_loop().time() + timeout
    while app._open_sheet() is None and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
    widget = app._open_sheet()
    assert widget is not None, "Expected WorkbenchApp sheet to open"
    return getattr(widget, "host", widget)


# ---------------------------------------------------------------------------
# 1. Alt+T non-destructive mid-draft staging + undo (Stream & Workbench)
# ---------------------------------------------------------------------------


def test_terminal_parser_decodes_alt_t_and_alt_detail_scroll_keys() -> None:
    parser = TerminalInputParser()
    assert parser.feed(b"\x1bt") == [KeyEvent("alt_t")]
    assert parser.feed(b"\x1b[116;3u") == [KeyEvent("alt_t")]
    assert parser.feed(b"\x1b[1;3A") == [KeyEvent("alt_up")]
    assert parser.feed(b"\x1b[1;3B") == [KeyEvent("alt_down")]
    assert parser.feed(b"\x1b[5;3~") == [KeyEvent("alt_pageup")]
    assert parser.feed(b"\x1b[6;3~") == [KeyEvent("alt_pagedown")]


@pytest.mark.asyncio
async def test_alt_t_non_destructive_staging_and_undo_stream_and_workbench(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    surface = _make_sample_surface()
    provider = _FakeProvider({"dev": _FakeToolAgent("dev", surface)})

    async def _fake_resolve(agent: Any) -> ToolSurface:
        return await agent.resolve_tool_surface()

    monkeypatch.setattr("fast_agent.tools.tool_surface.resolve_tool_surface", _fake_resolve)

    initial_draft = "check repo with ^tool:old_fn"

    # --- Stream ---
    session = _make_stream_session(tmp_path, prompt_provider=provider)
    await session.handle_event(TextEvent(initial_draft))
    assert session.buffer == initial_draft

    await session.handle_event(KeyEvent("alt_t"))
    sheet = await _wait_for_stream_sheet(session)
    assert isinstance(sheet, ToolCapabilitySheet)
    assert "old_fn" in sheet._staged

    # Find old_fn (pre-checked -> Space to uncheck) and new_fn (Space to check), then Enter.
    # Rows in searchable tab: group header (hf), then entries in order: old_fn, new_fn, list_files.
    # Cursor starts on first leaf (old_fn).
    await session.handle_event(KeyEvent("space"))  # uncheck old_fn
    await session.handle_event(KeyEvent("down"))  # move to new_fn
    await session.handle_event(KeyEvent("space"))  # check new_fn
    await session.handle_event(KeyEvent("enter"))
    await asyncio.sleep(0.05)

    assert session._active_sheet is None
    assert session.buffer == "check repo with ^tool:new_fn"

    # Undo via Ctrl+Z restores the pre-staging draft cleanly.
    await session.handle_event(KeyEvent("ctrl_z"))
    assert session.buffer == initial_draft

    # --- Workbench ---
    app = _make_workbench_app(tmp_path, prompt_provider=provider)
    async with app.run_test(size=(100, 30)) as pilot:
        comp = app.query_one("#live-composer", LiveComposer)
        comp.focus_input()
        comp.apply_external_edit(initial_draft, len(initial_draft))
        await pilot.pause()

        await pilot.press("alt+t")
        host = await _wait_for_workbench_sheet(app)
        assert isinstance(host.sheet, ToolCapabilitySheet)
        assert "old_fn" in host.sheet._staged

        await pilot.press("space")  # uncheck old_fn
        await pilot.press("down")  # move to new_fn
        await pilot.press("space")  # check new_fn
        await pilot.press("enter")
        await pilot.pause()

        assert app._open_sheet() is None
        assert comp.text == "check repo with ^tool:new_fn"

        # Undo via Ctrl+Z restores previous draft in Workbench LiveComposer too.
        await pilot.press("ctrl+z")
        await pilot.pause()
        assert comp.text == initial_draft


@pytest.mark.asyncio
async def test_alt_t_no_stageable_tools_shows_calm_toast_both_hosts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_surface = ToolSurface(tools=())
    provider = _FakeProvider({"dev": _FakeToolAgent("dev", empty_surface)})

    async def _fake_resolve(agent: Any) -> ToolSurface:
        return await agent.resolve_tool_surface()

    monkeypatch.setattr("fast_agent.tools.tool_surface.resolve_tool_surface", _fake_resolve)

    # Stream
    session = _make_stream_session(tmp_path, prompt_provider=provider)
    await session.handle_event(KeyEvent("alt_t"))
    await asyncio.sleep(0.05)
    assert session._active_sheet is None
    assert session.renderer._status_toast == "no stageable tools on current agent"

    # Workbench
    app = _make_workbench_app(tmp_path, prompt_provider=provider)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.press("alt+t")
        await pilot.pause()
        assert app._open_sheet() is None
        assert app._toast_text == "no stageable tools on current agent"


# ---------------------------------------------------------------------------
# 2. Partial ^tool:list_ + Alt+T replacement & completion escalation
# ---------------------------------------------------------------------------


def test_tool_completion_frame_shows_alt_t_browse_when_more_than_four_candidates() -> None:
    cands = [
        CompletionCandidate(
            text=f"^tool:list_item_{i}",
            display=f"list_item_{i}",
            start=0,
            end=6,
            meta="hf · searchable",
            kind="mention",
        )
        for i in range(6)
    ]
    from fast_agent.ui.sheet_hints import format_hints_plain

    frame = completion_frame(cands, selected_idx=0, cols=100)
    assert "alt+t browse" in format_hints_plain(frame.hints)


@pytest.mark.asyncio
async def test_alt_t_replaces_partial_tool_mention_stream_and_workbench(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    surface = _make_sample_surface()
    provider = _FakeProvider({"dev": _FakeToolAgent("dev", surface)})

    async def _fake_resolve(agent: Any) -> ToolSurface:
        return await agent.resolve_tool_surface()

    monkeypatch.setattr("fast_agent.tools.tool_surface.resolve_tool_surface", _fake_resolve)

    draft_with_partial = "use ^tool:list_"

    # --- Stream ---
    session = _make_stream_session(tmp_path, prompt_provider=provider)
    await session.handle_event(TextEvent(draft_with_partial))
    await session.handle_event(KeyEvent("alt_t"))
    sheet = await _wait_for_stream_sheet(session)
    assert isinstance(sheet, ToolCapabilitySheet)
    assert sheet._query == "list_"

    await session.handle_event(KeyEvent("enter"))
    await asyncio.sleep(0.05)
    assert session.buffer == "use ^tool:list_files"
    assert "^tool:list_ " not in session.buffer

    # --- Workbench ---
    app = _make_workbench_app(tmp_path, prompt_provider=provider)
    async with app.run_test(size=(100, 30)) as pilot:
        comp = app.query_one("#live-composer", LiveComposer)
        comp.focus_input()
        comp.apply_external_edit(draft_with_partial, len(draft_with_partial))
        await pilot.pause()

        await pilot.press("alt+t")
        host = await _wait_for_workbench_sheet(app)
        assert isinstance(host.sheet, ToolCapabilitySheet)
        assert host.sheet._query == "list_"

        await pilot.press("enter")
        await pilot.pause()
        assert comp.text == "use ^tool:list_files"
        assert "^tool:list_ " not in comp.text


# ---------------------------------------------------------------------------
# 3. /model switch -> ModelPickerSheet & Mid-Turn Pick-Now/Defer-Later
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_model_switch_opens_sheet_idle_and_queues_mid_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SessionActivityStore()
    store.world.agent_name = "dev"
    store.world.model = "anthropic.claude-sonnet-4-5"
    reducer = ActivityReducer(store)

    opened_sheets: list[Any] = []

    async def _fake_run_sheet(sheet: Any) -> Any:
        opened_sheets.append(sheet)
        assert isinstance(sheet, ModelPickerSheet)
        return ModelPickerOutcome(
            provider="openai",
            selected_model="gpt-5",
            resolved_model="openai.gpt-5",
        )

    io_adapter = LiveCommandIO(
        store=store,
        reducer=reducer,
        run_sheet_callback=_fake_run_sheet,
        agent_name="dev",
    )

    # Idle prompt_model_selection uses ModelPickerSheet without prematurely recording recents.
    selected = await io_adapter.prompt_model_selection(
        initial_provider="anthropic",
        default_model="anthropic.claude-sonnet-4-5",
    )
    assert selected == "openai.gpt-5"
    assert len(opened_sheets) == 1
    assert "openai.gpt-5" not in store.recent_models

    # Mid-turn /model switch (no args): opens ModelPickerSheet immediately and returns requeue_text!
    provider = _FakeProvider({"dev": _FakeToolAgent("dev", _make_sample_surface())})
    outcome = await dispatch_live_slash_command(
        "/model switch",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io_adapter,
        store=store,
        reducer=reducer,
        is_turn_active=True,
        is_turn_active_fn=lambda: True,
    )
    assert outcome.handled is True
    assert len(opened_sheets) == 2
    assert outcome.requeue_text == "/model switch openai.gpt-5"
    assert any("queued" in m.plain_text() for m in io_adapter.emitted_messages)


# ---------------------------------------------------------------------------
# 4. /a2a -> A2AAgentSheet & /a2a list|status
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a2a_bare_opens_sheet_and_subcommands_delegate() -> None:
    store = SessionActivityStore()
    store.world.agent_name = "dev"
    reducer = ActivityReducer(store)
    remote = _make_remote_a2a_agent("researcher")
    provider = _FakeProvider({"dev": _FakeToolAgent("dev", None), "researcher": remote})

    opened: list[Any] = []

    async def _fake_run_sheet(sheet: Any) -> Any:
        opened.append(sheet)
        assert isinstance(sheet, A2AAgentSheet)
        step = sheet.handle(KeyEvent("enter"))
        assert step.done is True
        return step.result

    io_adapter = LiveCommandIO(
        store=store,
        reducer=reducer,
        run_sheet_callback=_fake_run_sheet,
        agent_name="dev",
    )

    # Bare /a2a opens A2AAgentSheet and Enter switches to researcher.
    outcome = await dispatch_live_slash_command(
        "/a2a",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev", "researcher"],
        io=io_adapter,
        store=store,
        reducer=reducer,
        is_turn_active=False,
    )
    assert outcome.handled is True
    assert outcome.switch_agent == "researcher"
    assert len(opened) == 1

    # /a2a list opens A2AAgentSheet in browse mode (no text dump).
    io_adapter.emitted_messages.clear()
    list_outcome = await dispatch_live_slash_command(
        "/a2a list",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev", "researcher"],
        io=io_adapter,
        store=store,
        reducer=reducer,
        is_turn_active=False,
    )
    assert list_outcome.handled is True
    assert list_outcome.switch_agent == "researcher"
    assert len(opened) == 2

    # /a2a status researcher opens A2AAgentSheet in browse mode focused on researcher.
    io_adapter.emitted_messages.clear()
    status_outcome = await dispatch_live_slash_command(
        "/a2a status researcher",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev", "researcher"],
        io=io_adapter,
        store=store,
        reducer=reducer,
        is_turn_active=False,
    )
    assert status_outcome.handled is True
    assert status_outcome.switch_agent == "researcher"
    assert len(opened) == 3

    # Non-sheet-host fallback still emits markdown listing via commands/handlers/a2a.py.
    plain_io = LiveCommandIO(store=store, reducer=reducer, agent_name="dev")
    fallback_outcome = await dispatch_live_slash_command(
        "/a2a list",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev", "researcher"],
        io=plain_io,
        store=store,
        reducer=reducer,
        is_turn_active=False,
    )
    assert fallback_outcome.handled is True
    fallback_text = "\n".join(m.plain_text() for m in plain_io.emitted_messages)
    assert "researcher" in fallback_text


# ---------------------------------------------------------------------------
# 5. Unified Mid-Turn Slash Policy Parity (Stream & Workbench)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_cmd", "expected_mode"),
    [
        ("/minimal", "immediate_disclosure"),
        ("/tools", "immediate_sheet"),
        ("/clear", "queued"),
        ("/model switch gpt-5", "queued"),
        ("!ls", "queued"),
    ],
)
async def test_mid_turn_slash_policy_parity_stream_and_workbench(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_cmd: str,
    expected_mode: str,
) -> None:
    surface = _make_sample_surface()
    provider = _FakeProvider({"dev": _FakeToolAgent("dev", surface)})

    async def _fake_resolve(agent: Any) -> ToolSurface:
        return await agent.resolve_tool_surface()

    monkeypatch.setattr("fast_agent.tools.tool_surface.resolve_tool_surface", _fake_resolve)

    # --- Stream ---
    stream_immediate_cmds: list[str] = []
    stream_release = asyncio.Event()
    stream_started = asyncio.Event()

    async def _slow_stream_turn(_prompt: str) -> int:
        stream_started.set()
        await stream_release.wait()
        return 0

    stream_sheet_opened = asyncio.Event()

    async def _stream_immediate_slash(cmd: str) -> None:
        stream_immediate_cmds.append(cmd)
        if cmd == "/minimal":
            session.renderer.disclosure = "minimal"
        elif cmd == "/tools":
            sheet = await build_live_tool_capability_sheet(
                provider, "dev", store=session.store, intent="explore"
            )
            assert sheet is not None
            stream_sheet_opened.set()
            await session.run_sheet(sheet)

    session = _make_stream_session(
        tmp_path,
        prompt_provider=provider,
        submit_turn=_slow_stream_turn,
        immediate_slash_handler=_stream_immediate_slash,
    )
    session._start_turn("busy turn")
    await asyncio.wait_for(stream_started.wait(), timeout=2.0)

    try:
        session.set_buffer(raw_cmd)
        await session.handle_event(KeyEvent("enter"))
        await asyncio.sleep(0.05)

        if expected_mode == "immediate_disclosure":
            assert session.renderer.disclosure == "minimal"
            assert not session.store.queued_inputs
        elif expected_mode == "immediate_sheet":
            await asyncio.wait_for(stream_sheet_opened.wait(), timeout=2.0)
            assert session._active_sheet is not None
            assert isinstance(session._active_sheet.sheet, ToolCapabilitySheet)
            assert not session.store.queued_inputs
            await session.handle_event(KeyEvent("escape"))
        else:
            assert [q.text for q in session.store.queued_inputs] == [raw_cmd]
    finally:
        stream_release.set()
        if session._active_turn_task is not None:
            await session._active_turn_task

    # --- Workbench ---
    wb_release = asyncio.Event()
    wb_started = asyncio.Event()

    async def _slow_wb_send(_agent: Any, _msg: str) -> str:
        wb_started.set()
        await wb_release.wait()
        return "done"

    app = _make_workbench_app(
        tmp_path,
        prompt_provider=provider,
        send_func=_slow_wb_send,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        app._enqueue_or_run("busy turn")
        await asyncio.wait_for(wb_started.wait(), timeout=2.0)

        try:
            app._submit_text_direct(raw_cmd)
            await pilot.pause()

            if expected_mode == "immediate_disclosure":
                assert app.disclosure == "minimal"
                assert not app.store.queued_inputs
            elif expected_mode == "immediate_sheet":
                host = await _wait_for_workbench_sheet(app)
                assert isinstance(host.sheet, ToolCapabilitySheet)
                assert not app.store.queued_inputs
                await pilot.press("escape")
                await pilot.pause()
            else:
                assert [q.text for q in app.store.queued_inputs] == [raw_cmd]
        finally:
            wb_release.set()
            await pilot.pause()


# ---------------------------------------------------------------------------
# 6. Phase 2 host-parity regression tests (Stream keys, caret forwarding,
#    Alt+T draft race, mid-turn commit-time transition, slash policy, A2A)
# ---------------------------------------------------------------------------


def test_stream_parser_decodes_ctrl_g_and_ctrl_n_and_view_forwards_caret(
    tmp_path: Path,
) -> None:
    from fast_agent.ui.live.controller import LiveFrontendView

    parser = TerminalInputParser()
    assert parser.feed(b"\x07") == [KeyEvent("ctrl_g")]
    assert parser.feed(b"\x0e") == [KeyEvent("ctrl_n")]
    assert parser.feed(b"\x1b[103;5u") == [KeyEvent("ctrl_g")]
    assert parser.feed(b"\x1b[110;5u") == [KeyEvent("ctrl_n")]

    session = _make_stream_session(tmp_path)
    assert isinstance(session, LiveFrontendView)

    session.set_buffer_with_caret("hello ^tool:find world", 16)
    assert session.get_buffer() == "hello ^tool:find world"
    assert session.get_caret() == 16
    assert session.buffer == "hello ^tool:find world"
    assert session.get_caret() == 16


@pytest.mark.asyncio
async def test_alt_t_live_draft_race_and_single_flight_stream_and_workbench(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    surface = _make_sample_surface()
    provider = _FakeProvider({"dev": _FakeToolAgent("dev", surface)})

    async def _fake_resolve(agent: Any, *, refresh: bool = True) -> ToolSurface:
        del refresh
        return await agent.resolve_tool_surface()

    monkeypatch.setattr("fast_agent.tools.tool_surface.resolve_tool_surface", _fake_resolve)

    # --- Stream ---
    session = _make_stream_session(tmp_path, prompt_provider=provider)
    session.set_buffer("old draft ^tool:fi", caret=len("old draft ^tool:fi"))
    await session.handle_event(KeyEvent("alt_t"))
    await _wait_for_stream_sheet(session)

    # Concurrent Alt+T while sheet is open must be ignored (single-flight)
    first_sheet = session._active_sheet
    await session.handle_event(KeyEvent("alt_t"))
    assert session._active_sheet is first_sheet

    # Mutate live composer draft while sheet is open
    session.set_buffer("new live draft", caret=len("new live draft"))

    # Accept staging in the open sheet
    await session.handle_event(KeyEvent("enter"))
    await asyncio.sleep(0.05)

    assert session._active_sheet is None
    assert "new live draft" in session.buffer
    assert "old draft" not in session.buffer
    assert "^tool:list_files" in session.buffer

    # --- Workbench ---
    app = _make_workbench_app(tmp_path, prompt_provider=provider)
    async with app.run_test(size=(100, 30)) as pilot:
        comp = app.query_one("#live-composer", LiveComposer)
        comp.set_text("old wb draft ^tool:fi")
        await pilot.pause()

        app.action_stage_tools()
        host = await _wait_for_workbench_sheet(app)
        # Concurrent call while open must be ignored
        app.action_stage_tools()
        open_widget = app._open_sheet()
        assert open_widget is not None and getattr(open_widget, "host", None) is host

        # Mutate live composer draft while sheet is open
        comp.set_text("fresh wb draft")
        await pilot.pause()

        await pilot.press("enter")
        await pilot.pause()

        assert "fresh wb draft" in comp.text
        assert "old wb draft" not in comp.text
        assert "^tool:list_files" in comp.text


@pytest.mark.asyncio
async def test_tool_sheet_prefers_cached_surface_and_reports_refresh_failure_and_disabled_plugins() -> (
    None
):
    from mcp_types import ListToolsResult

    from fast_agent.command_actions.runtime import PluginToolsState
    from fast_agent.mcp.definition_tags import ToolCacheRefreshResult
    from fast_agent.ui.live.command_io import (
        tool_sheet_has_disabled_plugin_tools,
        tool_sheet_has_stageable_tools,
    )
    from fast_agent.ui.tool_capabilities import build_tool_capability_model

    surface = _make_sample_surface()
    calls: list[str] = []

    class _FakeAggregator:
        async def refresh_tool_cache(self, server_name: str) -> list[ToolCacheRefreshResult]:
            calls.append(f"refresh:{server_name}")
            return [
                ToolCacheRefreshResult(
                    server_name=server_name,
                    ok=False,
                    old_list_tag="v1",
                    new_list_tag=None,
                    tool_count=0,
                    error="upstream timeout",
                )
            ]

    class _CachedAgent:
        name = "dev"
        aggregator = _FakeAggregator()

        async def cached_tool_surface(self) -> ToolSurface:
            calls.append("cached")
            return surface

        async def tool_surface(self) -> ToolSurface:
            calls.append("wire")
            return surface

        async def list_tools(self) -> ListToolsResult:
            calls.append("list_tools")
            return ListToolsResult(tools=[t.tool for t in surface.tools])

    provider = _FakeProvider({"dev": _CachedAgent()})
    store = SessionActivityStore()
    sheet = await build_live_tool_capability_sheet(provider, "dev", store=store, intent="stage")
    assert sheet is not None
    assert calls == ["cached"]
    assert tool_sheet_has_stageable_tools(sheet) is True

    refresh_cb = getattr(sheet, "_on_refresh_mcp_cache", None)
    assert callable(refresh_cb)
    ok, refreshed_model, msg = await refresh_cb("git")
    assert ok is False
    assert refreshed_model is None
    assert "upstream timeout" in msg

    # Disabled plugin tools detection when no stageable tools exist
    disabled_model = build_tool_capability_model(
        None,
        ToolSurface(tools=()),
        plugin_states=(
            PluginToolsState(
                plugin_name="demo",
                enabled=False,
                tool_names=("demo_tool",),
                config_path=None,
            ),
        ),
    )
    disabled_sheet = ToolCapabilitySheet(disabled_model, intent="stage")
    assert tool_sheet_has_stageable_tools(disabled_sheet) is False
    assert tool_sheet_has_disabled_plugin_tools(disabled_sheet) is True


@pytest.mark.asyncio
async def test_mid_turn_model_switch_commit_time_transition_runs_immediately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.commands.results import CommandOutcome

    store = SessionActivityStore()
    store.world.agent_name = "dev"
    store.world.model = "anthropic.claude-sonnet-4-5"
    reducer = ActivityReducer(store)

    turn_active = True
    switched_payloads: list[str] = []

    async def _fake_run_sheet(sheet: Any) -> Any:
        nonlocal turn_active
        assert isinstance(sheet, ModelPickerSheet)
        # Turn finishes while the user is browsing the picker!
        turn_active = False
        return ModelPickerOutcome(
            provider="openai",
            selected_model="gpt-5",
            resolved_model="openai.gpt-5",
        )

    async def _fake_dispatch_standard(payload: Any, **_kwargs: Any) -> CommandOutcome:
        switched_payloads.append(str(getattr(payload, "value", "")))
        out = CommandOutcome()
        out.add_message(f"Switched model to {payload.value}.", channel="info")
        return out

    monkeypatch.setattr(
        "fast_agent.commands.payload_routes.dispatch_standard_command_payload",
        _fake_dispatch_standard,
    )

    io_adapter = LiveCommandIO(
        store=store,
        reducer=reducer,
        run_sheet_callback=_fake_run_sheet,
        agent_name="dev",
    )
    provider = _FakeProvider({"dev": _FakeToolAgent("dev", _make_sample_surface())})
    outcome = await dispatch_live_slash_command(
        "/model switch",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io_adapter,
        store=store,
        reducer=reducer,
        is_turn_active=True,
        is_turn_active_fn=lambda: turn_active,
    )

    assert outcome.handled is True
    assert outcome.requeue_text is None
    assert switched_payloads == ["openai.gpt-5"]
    assert not store.queued_inputs
    assert store.recent_models == ["openai.gpt-5"]


@pytest.mark.asyncio
async def test_mid_turn_slash_policy_tightening_and_models_alias() -> None:
    from fast_agent.ui.live.slash_policy import classify_live_slash_input

    assert classify_live_slash_input("/model", is_turn_active=True) == "DEFER"
    assert classify_live_slash_input("/model status", is_turn_active=True) == "DEFER"
    assert classify_live_slash_input("/model switch", is_turn_active=True) == "IMMEDIATE"
    assert classify_live_slash_input("/model switch gpt-5", is_turn_active=True) == "DEFER"
    assert classify_live_slash_input("/model reasoning high", is_turn_active=True) == "DEFER"
    assert classify_live_slash_input("/model verbosity low", is_turn_active=True) == "DEFER"
    assert classify_live_slash_input("/model fast on", is_turn_active=True) == "DEFER"
    assert classify_live_slash_input("/models", is_turn_active=True) == "IMMEDIATE"
    assert classify_live_slash_input("/models doctor", is_turn_active=True) == "DEFER"

    # Bare /models routes directly to ModelPickerSheet
    store = SessionActivityStore()
    store.world.agent_name = "dev"
    opened_sheets: list[Any] = []

    async def _fake_run_sheet(sheet: Any) -> Any:
        opened_sheets.append(sheet)
        assert isinstance(sheet, ModelPickerSheet)
        return ModelPickerOutcome(
            provider="openai",
            selected_model="gpt-5",
            resolved_model="openai.gpt-5",
        )

    io_adapter = LiveCommandIO(store=store, run_sheet_callback=_fake_run_sheet, agent_name="dev")
    provider = _FakeProvider({"dev": _FakeToolAgent("dev", _make_sample_surface())})
    outcome = await dispatch_live_slash_command(
        "/models",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=io_adapter,
        store=store,
        is_turn_active=True,
        is_turn_active_fn=lambda: True,
    )
    assert outcome.handled is True
    assert len(opened_sheets) == 1
    assert outcome.requeue_text == "/model switch openai.gpt-5"


@pytest.mark.asyncio
async def test_mid_turn_a2a_enter_queues_agent_switch_and_respects_visibility() -> None:
    from fast_agent.ui.live.a2a_sheet import A2ASheetResult

    visible_remote = _make_remote_a2a_agent("remote_helper")
    hidden_remote = _make_remote_a2a_agent("tool_only_remote")
    registry_applied = 0

    class _VisibilityProvider(_FakeProvider):
        def visible_agent_names(self, *, force_include: str | None = None) -> list[str]:
            names = ["dev", "remote_helper"]
            if force_include and force_include not in names:
                names.append(force_include)
            return names

        def _apply_agent_registry(self) -> None:
            nonlocal registry_applied
            registry_applied += 1

    provider = _VisibilityProvider(
        {
            "dev": _FakeToolAgent("dev", _make_sample_surface()),
            "remote_helper": visible_remote,
            "tool_only_remote": hidden_remote,
        }
    )

    store = SessionActivityStore()
    seen_summary_names: list[list[str]] = []

    async def _drive_a2a(sheet: Any) -> Any:
        assert isinstance(sheet, A2AAgentSheet)
        seen_summary_names.append([s.name for s in sheet._summaries])
        return A2ASheetResult(action="switch_agent", agent_name="remote_helper")

    io_adapter = LiveCommandIO(store=store, run_sheet_callback=_drive_a2a, agent_name="dev")
    outcome = await dispatch_live_slash_command(
        "/a2a",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev", "remote_helper"],
        io=io_adapter,
        store=store,
        is_turn_active=True,
        is_turn_active_fn=lambda: True,
    )

    assert outcome.handled is True
    assert outcome.switch_agent is None
    assert outcome.requeue_text == "@remote_helper"
    assert seen_summary_names == [["remote_helper"]]
    assert any(
        "Queued switch to @remote_helper" in m.plain_text() for m in io_adapter.emitted_messages
    )

    # Verify _build_register_agent_fn calls _apply_agent_registry
    from fast_agent.ui.live.command_io import _build_register_agent_fn

    agents_map = dict(provider._agents)
    avail = ["dev", "remote_helper"]
    meta: dict[str, Any] = {}
    reg = _build_register_agent_fn(provider, agents_map, avail, meta)
    assert reg is not None
    reg("new_a2a", _make_remote_a2a_agent("new_a2a"))
    assert registry_applied == 1
