"""Contract & behavior tests for SheetHost, unified CompletionAdapter, and live /tools, /events, /mcp sheets."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from mcp_types import ServerCapabilities, Tool, ToolsCapability

from fast_agent.commands.handlers.tools import ToolPickerIO
from fast_agent.mcp.aggregator_status import ServerStatus
from fast_agent.mcp.events_extension import EventDescriptor
from fast_agent.mcp.events_subscriptions import EventSubscription
from fast_agent.ptc.catalog import PtcCatalog
from fast_agent.ptc.search import ToolSearchResult, run_tool_search
from fast_agent.tools.tool_surface import (
    ProgrammaticSurface,
    SurfaceTool,
    ToolExposure,
    ToolSurface,
)
from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import LifecycleNoticeItem, SessionActivityStore, ToolRowItem
from fast_agent.ui.live.picker_sheets import (
    EventsPickerSheet,
    McpServerSheet,
    ToolCapabilitySheet,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_item_parts
from fast_agent.ui.live.sheet_host import (
    KeyEvent,
    SheetHost,
    SheetStep,
    TextEvent,
    TextSheet,
    layout_frame,
    make_selection_sheet,
)
from fast_agent.ui.live.stream_renderer import render_text_ansi16
from fast_agent.ui.live.stream_session import PasteEvent, StreamSession
from fast_agent.ui.live.styles import resolve_glyph_set
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.prompt.completion_adapter import (
    CompletionAdapter,
    CompletionQuery,
    completion_frame,
)
from fast_agent.ui.tool_capabilities import ToolStagingResult, build_tool_capability_model


def _sample_surface() -> ToolSurface:
    def _fn(name: str, *, source: str, tokens: int, deferred: bool = True) -> SurfaceTool:
        return SurfaceTool(
            tool=Tool(name=f"{source}__{name}", description=f"{name} docs", input_schema={}),
            exposure=ToolExposure.PROGRAMMATIC,
            context_tokens=0 if deferred else tokens,
            python_name=name,
            stub=f"async def {name}(*, limit: int = 10) -> dict[str, Any]: ...",
            deferred=deferred,
            stub_tokens=tokens,
            source=source,
        )

    return ToolSurface(
        tools=(
            SurfaceTool(
                tool=Tool(
                    name="exec_sandbox", description="Run Python in sandbox", input_schema={}
                ),
                exposure=ToolExposure.MODEL,
                context_tokens=50,
            ),
            _fn("read_file", source="local", tokens=40, deferred=False),
            _fn("list_orders", source="orders", tokens=150),
            _fn("create_issue", source="github", tokens=200),
            _fn("list_issues", source="github", tokens=210),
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


class _FakeEventsManager:
    def __init__(self, initial: list[EventSubscription]) -> None:
        self._subs = list(initial)
        self.polled: list[str] = []

    def subscriptions(self) -> list[EventSubscription]:
        return list(self._subs)

    def can_push(self, server_name: str) -> bool:
        return server_name == "jobs"

    async def subscribe(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, object] | None = None,
        *,
        wake: bool = False,
        once: bool = False,
        min_poll_ms: int | None = None,
        origin: Any = "user",
    ) -> EventSubscription:
        del origin
        args = dict(arguments or {})
        for idx, existing in enumerate(self._subs):
            if (
                existing.server_name == server_name
                and existing.name == name
                and existing.arguments == args
            ):
                updated = EventSubscription(
                    server_name=server_name,
                    name=name,
                    arguments=args,
                    status="active",
                    delivered=existing.delivered,
                    wake=wake,
                    once=once,
                    min_poll_ms=min_poll_ms,
                )
                self._subs[idx] = updated
                return updated
        created = EventSubscription(
            server_name=server_name,
            name=name,
            arguments=args,
            status="active",
            delivered=0,
            wake=wake,
            once=once,
            min_poll_ms=min_poll_ms,
        )
        self._subs.append(created)
        return created

    async def unsubscribe(self, key: str) -> bool:
        before = len(self._subs)
        self._subs = [s for s in self._subs if s.key != key]
        return len(self._subs) < before

    def poll_now(self, key: str) -> bool:
        self.polled.append(key)
        return True


def test_lifecycle_notice_wraps_without_horizontal_clipping_at_40_72_120_cols() -> None:
    """Long notices/errors wrap cleanly with 2-cell hanging indent and zero horizontal clipping."""
    msg = (
        "MCP transport connection failed for https://mcp.internal.example.test/sse "
        "after 15.0s timeout: tokenaudience mismatch on oauth callback endpoint"
    )
    notice = LifecycleNoticeItem(item_id="n-1", turn_id=None, kind="error", message=msg)
    for cols in (40, 72, 120):
        parts = render_item_parts(notice, cols=cols, detail="calm")
        plain_lines = [ln for p in parts for ln in p.text.plain.splitlines()]
        assert len(plain_lines) >= (2 if cols <= 72 else 1)
        for idx, ln in enumerate(plain_lines):
            assert len(ln) <= cols
            if idx > 0:
                assert ln.startswith("  ")
        rejoined = " ".join(ln.strip() for ln in plain_lines)
        assert "tokenaudience mismatch on oauth callback endpoint" in rejoined
        assert "…" not in rejoined


def test_honest_fold_indicators_and_strict_ansi16_across_sheets() -> None:
    """Leaf picker/completion rows never render ▸/▾; foldable MCP server headers do; zero 24-bit RGB SGR."""
    g = resolve_glyph_set("unicode")

    # 1. Selection & ToolCapability sheets have honest folds -> zero ▸ or ▾ on flat leaf rows
    sel_sheet = make_selection_sheet("Choose option", ["alpha", "beta", "gamma"])
    tool_model = build_tool_capability_model(None, _sample_surface(), discovered={"create_issue"})
    tool_sheet = ToolCapabilitySheet(tool_model, intent="stage")
    comp_adapter = CompletionAdapter(agents=["main", "reviewer"])
    cands, _ = comp_adapter.query(CompletionQuery(text_before_cursor="/m", inserted=True))
    comp_f = completion_frame(cands, 0)

    for frame in (sel_sheet.frame(), comp_f):
        for cols in (40, 72, 120):
            rendered = layout_frame(frame, cols, max_rows=10, glyphs=g, no_color=False)
            for ln, _ in rendered:
                assert g.expand_closed not in ln.plain
                assert g.expand_open not in ln.plain
                ansi = render_text_ansi16(ln, no_color=False)
                assert "38;2;" not in ansi
                assert "48;2;" not in ansi

    tool_frame = tool_sheet.frame()
    assert all(row.folded is None for row in tool_frame.rows if row.depth > 0)
    for cols in (40, 72, 120):
        rendered = layout_frame(tool_frame, cols, max_rows=10, glyphs=g, no_color=False)
        for ln, _ in rendered:
            ansi = render_text_ansi16(ln, no_color=False)
            assert "38;2;" not in ansi
            assert "48;2;" not in ansi

    # 2. McpServerSheet is a flat list (zero ▸/▾ on any row) while still showing server error text
    statuses = {
        "github": ServerStatus(
            server_name="github",
            transport="http",
            is_connected=True,
            implementation_name="github-mcp",
            implementation_version="1.4.0",
            protocol_version="2025-11-25",
            server_capabilities=ServerCapabilities(tools=ToolsCapability()),
        ),
        "broken": ServerStatus(
            server_name="broken",
            transport="stdio",
            is_connected=False,
            error_message="connection refused on port 8912",
        ),
    }
    mcp_sheet = McpServerSheet(statuses)
    mcp_lines = [
        ln.plain
        for ln, _ in layout_frame(mcp_sheet.frame(), 72, max_rows=14, glyphs=g, no_color=False)
    ]
    assert any("github" in ln for ln in mcp_lines)
    assert any("broken" in ln for ln in mcp_lines)
    assert any("connection refused" in ln for ln in mcp_lines)
    assert all(g.expand_closed not in ln and g.expand_open not in ln for ln in mcp_lines)


@pytest.mark.asyncio
async def test_sheet_host_cancels_inflight_effect_on_close() -> None:
    """Closing a SheetHost immediately cancels any in-flight async SheetStep.effect."""
    effect_started = asyncio.Event()
    effect_cancelled = asyncio.Event()

    class _SlowEffectSheet:
        def frame(self):
            return make_selection_sheet("Slow", ["run"]).frame()

        def handle(self, event):
            if isinstance(event, KeyEvent) and event.name == "space":

                async def _work() -> None:
                    effect_started.set()
                    try:
                        await asyncio.sleep(30)
                    except asyncio.CancelledError:
                        effect_cancelled.set()
                        raise

                return SheetStep(effect=_work)
            if isinstance(event, KeyEvent) and event.name == "escape":
                return SheetStep(done=True, result=None)
            return SheetStep()

    host = SheetHost(_SlowEffectSheet(), on_redraw=lambda: None)
    host.handle_event(KeyEvent("space"))
    await asyncio.wait_for(effect_started.wait(), timeout=1.0)
    host.handle_event(KeyEvent("escape"))
    await asyncio.wait_for(effect_cancelled.wait(), timeout=1.0)
    assert host.future.done() and host.future.result() is None


@pytest.mark.asyncio
async def test_completion_adapter_muscle_memory_subcommands_ghost_hints_and_paste_guard() -> None:
    """CompletionAdapter preserves /co -> /copy, completes /mcp subcommands, shows /connect ghost hints, and guards paste."""
    from fast_agent.ui.live.command_io import LIVE_EXTRA_COMMANDS

    adapter = CompletionAdapter(agents=["alpha", "beta"], live_extra_commands=LIVE_EXTRA_COMMANDS)

    commands, _ = adapter.query(CompletionQuery(text_before_cursor="/", requested=True))
    visible = {candidate.text.strip() for candidate in commands}
    assert {"/view", "/compact"} <= visible
    assert visible.isdisjoint({"/none", "/minimal", "/calm", "/detail"})
    modes, _ = adapter.query(CompletionQuery(text_before_cursor="/view ", requested=True))
    assert [mode.text.strip() for mode in modes] == ["clean", "compact", "standard", "detailed"]
    compact, _ = adapter.query(CompletionQuery(text_before_cursor="/compact ", requested=True))
    assert {option.text.strip() for option in compact} == {"preview", "prompt"}

    # 1. /co<Tab> completes "/copy " ahead of "/connect" & "/compact"; /con<Tab> completes "/connect "
    cands_co, _ = adapter.query(CompletionQuery(text_before_cursor="/co", requested=True))
    assert cands_co[0].text == "/copy "
    assert completion_frame(cands_co, None).cursor == -1
    buf_co, _ = CompletionAdapter.apply_candidate("/co", 3, cands_co, None)
    # LCP of /copy, /connect, /compact is "/co" (same length as "/co"), so Tab accepts index 0 -> "/copy "!
    assert buf_co == "/copy "

    cands_con, _ = adapter.query(CompletionQuery(text_before_cursor="/con", requested=True))
    assert cands_con[0].text == "/connect "
    buf_con, _ = CompletionAdapter.apply_candidate("/con", 4, cands_con, 0)
    assert buf_con == "/connect "

    # 2. /mcp subcommands + /connect ghost hint & flags
    mcp_cands, _ = adapter.query(CompletionQuery(text_before_cursor="/mcp ", inserted=True))
    mcp_labels = [c.display for c in mcp_cands]
    assert "connect" in mcp_labels and "reconnect" in mcp_labels

    _, ghost = adapter.query(CompletionQuery(text_before_cursor="/connect ", inserted=True))
    assert ghost is not None and "url|npx|uvx" in ghost

    _, ghost_flags = adapter.query(
        CompletionQuery(text_before_cursor="/connect https://x.test/mcp ", inserted=True)
    )
    assert ghost_flags is not None and "--oauth" in ghost_flags

    flag_cands, _ = adapter.query(
        CompletionQuery(text_before_cursor="/connect https://x.test/mcp --o", inserted=True)
    )
    assert any(c.display == "--oauth" for c in flag_cands)

    # 3. PasteEvent in StreamSession suppresses completion menu pop-open
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=lambda _t: asyncio.sleep(0, result=0),
        cols=72,
        rows=24,
        no_color=True,
    )
    await session.handle_event(PasteEvent("/m"))
    assert session.buffer == "/m"
    assert session._build_overlay_lines() is None  # Suppressed on paste!

    # Typing normally docks completion menu ABOVE ❯ while keeping status bar BELOW ❯
    session.set_buffer("")
    await session.handle_event(TextEvent("/"))
    await session.handle_event(TextEvent("m"))
    overlay = session._build_overlay_lines()
    status = session._build_status_and_menu_lines()
    assert overlay is not None and any("/mcp" in ln for ln, _ in overlay)
    assert (
        status and any("?" in ln for ln, _ in status) and all("NRM" not in ln for ln, _ in status)
    )


def test_tool_search_child_shows_text_and_discovers_only_returned_signatures() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store=store, reducer=reducer)
    cell = reducer.start_sandbox_cell("cell", code='await search_tools(query="issue")')
    result = ToolSearchResult(
        text=(
            "# search_tools: showing 4 of 4 matches\n"
            "# Already shown in this run: edit_issue\n\n"
            "# source: github\n"
            "async def create_issue(*, title: str) -> dict:\n"
            '    """Example:\n    async def example() -> None:\n    """\n'
            "    ...\n\n"
            "# Additional matches (search exact name for full stub):\n"
            "async def list_issues() -> list\n"
            "async def close_issue(...) -> ..."
        ),
        status="4 matches",
        top_match="edit_issue",
        already_shown=1,
    )

    display.show_tool_search({"query": "issue"}, result, tool_call_id="cell::ptc-1")

    (child,) = cell.calls
    assert child.state == "completed"
    assert child.result_summary == "search_tools: showing 4 of 4 matches"
    assert child.full_result == result.text
    assert store.discovered_tools == {"create_issue", "list_issues"}


@pytest.mark.parametrize("offset", [0, 1000])
def test_tool_search_no_matches_or_empty_page_does_not_discover_query(offset: int) -> None:
    store = SessionActivityStore()
    display = LiveDisplay(store=store, reducer=ActivityReducer(store))
    query = "missing\nasync def not_a_hit() -> None:\n..."
    result = run_tool_search(PtcCatalog(), query=query, offset=offset)

    display.show_tool_search({"query": query, "offset": offset}, result)

    assert store.active_turn is not None
    row = store.active_turn.items[-1]
    assert isinstance(row, ToolRowItem)
    assert row.result_text == result.text
    assert not store.discovered_tools


def test_tool_search_accepts_legacy_string_definitions() -> None:
    store = SessionActivityStore()
    display = LiveDisplay(store=store, reducer=ActivityReducer(store))
    display.show_tool_search({}, "def sync_tool(): ...\nasync def async_tool(): ...")
    assert store.discovered_tools == {"sync_tool", "async_tool"}


@pytest.mark.asyncio
async def test_tool_search_provenance_and_live_tools_select_without_tui_warning() -> None:
    """Search records discovery and /tools select attaches ^tool: via LiveCommandIO."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store=store, reducer=reducer)

    # 1. PTC search_tools result records Python function names into store.discovered_tools
    result = ToolSearchResult(
        text=(
            "# search_tools: showing 1 of 1 match\n\n# source: github\n"
            "async def create_issue(*, title: str) -> dict:\n    ..."
        ),
        status="1 match",
        top_match="create_issue",
    )
    display.show_tool_search({"query": "issue"}, result, name="agent", tool_call_id="call-search-1")
    assert store.active_turn is not None
    row = store.active_turn.items[-1]
    assert isinstance(row, ToolRowItem)
    assert row.result_summary == "search_tools: showing 1 of 1 match"
    assert row.result_text == result.text
    assert "create_issue" in store.discovered_tools

    # 2. Returning a definition doesn't imply it was called or is still in context.
    surface = _sample_surface()
    model = build_tool_capability_model(None, surface, discovered=store.discovered_tools)
    sheet = ToolCapabilitySheet(model, intent="stage")
    f0 = sheet.frame()
    assert f0.detail is not None  # Stage mode shows detail stub by default
    sheet.handle(TextEvent("create_issue"))
    detail = sheet.frame().detail
    assert detail is not None
    assert any("Discovered" in line.plain for line in detail.lines)
    assert any("Not in context" in line.plain for line in detail.lines)
    sheet.handle(KeyEvent("escape"))

    # Toggle detail off & back on with `?`
    sheet.handle(TextEvent("?"))
    assert sheet.frame().detail is None
    sheet.handle(TextEvent("?"))
    assert sheet.frame().detail is not None

    # Filter to `orders`, toggle with Space, accept with Enter
    for ch in "orders":
        sheet.handle(TextEvent(ch))
    sheet.handle(KeyEvent("space"))
    step = sheet.handle(KeyEvent("enter"))
    assert step is not None and step.done is True
    assert isinstance(step.result, ToolStagingResult)
    assert step.result.added == ("list_orders",)

    # 3. LiveCommandIO implements ToolPickerIO and stages ^tool:list_orders via ToolCapabilitySheet!
    class _AgentWithSurface:
        name = "agent"

        async def list_tools(self):
            from mcp_types import ListToolsResult

            return ListToolsResult(tools=[t.tool for t in surface.tools])

    class _Provider:
        def _agent(self, _name: str):
            return _AgentWithSurface()

        def visible_agent_names(self):
            return ["agent"]

    async def _drive_sheet(active_sheet: Any) -> Any:
        assert isinstance(active_sheet, ToolCapabilitySheet)
        for ch in "orders":
            active_sheet.handle(TextEvent(ch))
        active_sheet.handle(KeyEvent("space"))
        done_step = active_sheet.handle(KeyEvent("enter"))
        assert done_step is not None and done_step.done
        return done_step.result

    io = LiveCommandIO(store=store, run_sheet_callback=_drive_sheet, agent_name="agent")
    assert isinstance(io, ToolPickerIO)
    picked = await io.pick_tools(surface)
    assert picked == ("list_orders",)

    # Bare /connect with prompt_text_callback opens TextSheet prompt when no target given
    prompted_titles: list[str] = []

    async def _prompt_text(title: str, default: str | None, allow_empty: bool) -> str | None:
        del default, allow_empty
        prompted_titles.append(title)
        return None  # Cancel cleanly

    io_connect = LiveCommandIO(store=store, prompt_text_callback=_prompt_text, agent_name="agent")
    res_connect = await dispatch_live_slash_command(
        "/connect",
        prompt_provider=_Provider(),
        current_agent="agent",
        available_agents=["agent"],
        io=io_connect,
        store=store,
        reducer=reducer,
    )
    assert res_connect.handled is True
    assert prompted_titles and "Connect MCP server" in prompted_titles[0]


@pytest.mark.asyncio
async def test_events_picker_sheet_shares_controller_and_prefills_required_args() -> None:
    """EventsPickerSheet toggles wake, polls, unsubscribes, and prefills required-arg subscriptions."""
    descriptors = {
        "jobs": [
            EventDescriptor(
                name="job.status_changed",
                description="Job stage transition",
                delivery=["poll"],
                input_schema={
                    "type": "object",
                    "properties": {"job_id": {"type": "string"}},
                    "required": ["job_id"],
                },
            ),
            EventDescriptor(
                name="job.heartbeat",
                description="Worker heartbeat",
                delivery=["poll"],
            ),
        ]
    }
    initial_sub = EventSubscription(
        server_name="jobs",
        name="job.heartbeat",
        arguments={},
        status="active",
        delivered=2,
        wake=True,
    )
    mgr = _FakeEventsManager([initial_sub])
    sheet = EventsPickerSheet(manager=mgr, descriptors_by_server=descriptors)

    # Poll (`p`) and toggle wake (`w`) on active subscription
    sheet.handle(TextEvent("p"))
    assert mgr.polled == [initial_sub.key]
    step_w = sheet.handle(TextEvent("w"))
    assert step_w is not None and step_w.effect is not None
    await step_w.effect()
    assert mgr.subscriptions()[0].wake is False

    from fast_agent.ui.sheet_hints import format_hints_plain

    # Real SheetFrame.tabs with count badges (not fake '[group]' in summary) and truthful hints
    f_sub = sheet.frame()
    assert [(t.label, t.badge) for t in f_sub.tabs] == [("subscribed", "1"), ("jobs", "2")]
    assert f_sub.active_tab == 0
    assert "[" not in f_sub.summary
    sub_hints = format_hints_plain(f_sub.hints)
    assert "w wake" in sub_hints and "p poll" in sub_hints
    assert "enter close" in sub_hints and "esc close" in sub_hints
    assert "ctrl+c" not in sub_hints and "tab" not in sub_hints.lower()

    # Smart-Space: Space types into a non-empty filter query mid-word; w/p drop while filtering; ←/→ still switch tabs
    sheet.handle(TextEvent("job"))
    sheet.handle(TextEvent(" "))
    sheet.handle(TextEvent("heart"))
    assert sheet.frame().query == "job heart"
    filt_hints = format_hints_plain(sheet.frame().hints)
    assert "w wake" not in filt_hints and "p poll" not in filt_hints
    assert "esc clear" in filt_hints
    sheet.handle(KeyEvent("right"))
    assert sheet.frame().active_tab == 1
    sheet.handle(KeyEvent("escape"))
    assert sheet.frame().query == ""

    # On server tab, w/p are dropped and Enter advertises `enter prefill` for required-arg event
    jobs_hints = format_hints_plain(sheet.frame().hints)
    assert "w wake" not in jobs_hints and "p poll" not in jobs_hints
    assert "enter prefill" in jobs_hints

    # Effect errors set status_kind == "error"
    sheet.on_effect_error(RuntimeError("boom"))
    assert sheet.frame().status_kind == "error"

    # Enter prefills `/events subscribe ...` on `job.status_changed`
    step_enter = sheet.handle(KeyEvent("enter"))
    assert step_enter is not None and step_enter.done is True
    assert step_enter.result is not None
    assert step_enter.result.buffer_prefill == "/events subscribe jobs job.status_changed job_id="


@pytest.mark.asyncio
async def test_workbench_composer_docked_completion_menu_and_text_sheet() -> None:
    """WorkbenchApp mounts unified completion menu in #composer-hint and runs TextSheet via run_sheet."""
    store = SessionActivityStore()
    app = WorkbenchApp(
        store=store,
        default_agent="agent",
        available_agents=["agent", "reviewer"],
        allow_mode_switch=True,
    )
    async with app.run_test(size=(80, 26)) as pilot:
        await pilot.pause()
        await pilot.press("/", "c", "o")
        await pilot.pause()
        hint = app.query_one("#composer-hint")
        assert hint.display is True

        from fast_agent.ui.live.widgets import LiveComposer

        # Tab accepts top candidate ("/copy ")
        await pilot.press("tab")
        await pilot.pause()
        comp = app.query_one("#live-composer", LiveComposer)
        assert comp.text == "/copy "

        # Run a TextSheet inside WorkbenchApp: composer & keybar hide while docked sheet is open, then restore!
        sheet_task = asyncio.create_task(
            app.run_sheet(TextSheet("Server URL", default="https://mcp.test/sse"))
        )
        await pilot.pause()
        assert app.query_one("#live-composer").display is False
        assert app.query_one("#keybar").display is False
        await pilot.press("enter")
        await pilot.pause()
        val = await asyncio.wait_for(sheet_task, timeout=1.0)
        assert val == "https://mcp.test/sse"
        assert app.query_one("#live-composer").display is True
        assert app.query_one("#keybar").display is True


@pytest.mark.asyncio
async def test_gate1_regressions_handoff_guard_alt_keys_windowing_and_honest_widgets() -> None:
    """Verify P0-1 Ctrl+O handoff guard, P1-3 Alt+key parser, P1-5 multiline Up/Down, P1-18 TextSheet windowing, and P1-20 honest widget arrows."""
    import io

    from fast_agent.ui.live.model import ReasoningItem, SandboxCellItem, ToolRowItem
    from fast_agent.ui.live.stream_session import TerminalInputParser
    from fast_agent.ui.live.widgets import ReasoningWidget, SandboxCellWidget, ToolRowWidget

    # 1. P1-3: ESC+printable emits alt_<char>, never a synthetic bare escape!
    parser = TerminalInputParser()
    evs = parser.feed(b"\x1bb\x1b[5~\x1b[6~")
    assert evs == [KeyEvent("alt_b"), KeyEvent("pageup"), KeyEvent("pagedown")]

    # 2. P0-1: Handed-off active turn must NOT flush raw output/OSC-133 behind Textual alt screen!
    out_buf = io.StringIO()
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    gate = asyncio.Event()
    started = asyncio.Event()

    async def _slow_turn(_txt: str) -> int:
        reducer.begin_turn("hi", agent_name="agent")
        reducer.append_prose("streaming answer", agent_name="agent")
        started.set()
        await gate.wait()
        reducer.end_turn(exit_code=0)
        return 0

    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=_slow_turn,
        output_stream=out_buf,
        allow_mode_switch=True,
        cols=72,
        rows=24,
        no_color=True,
    )
    session.set_buffer("hi")
    await session.handle_event(KeyEvent("enter"))
    await asyncio.wait_for(started.wait(), timeout=1.0)

    # Press Ctrl+O mid-turn -> hands off task and marks _handed_off_to_workbench = True
    await session.handle_event(KeyEvent("ctrl_o"))
    assert session.handoff_turn_task is not None
    snapshot_before_finish = out_buf.getvalue()

    # Complete the handed-off turn while Workbench owns the screen -> zero new bytes written to stream stdout!
    gate.set()
    await asyncio.wait_for(session.handoff_turn_task, timeout=1.0)
    assert out_buf.getvalue() == snapshot_before_finish

    # 3. P1-5: Multiline Up/Down moves cursor vertically between lines before popping history/queue
    session2 = StreamSession(store, output_stream=io.StringIO(), cols=72, rows=24, no_color=True)
    session2._history.append("older entry")
    session2.set_buffer("line one\nline two")
    assert session2.cursor == len("line one\nline two")
    await session2.handle_event(KeyEvent("up"))
    assert session2.buffer == "line one\nline two"
    assert session2.cursor <= len("line one")
    await session2.handle_event(KeyEvent("down"))
    assert session2.cursor > len("line one")

    # 4. P1-18: TextSheet horizontal windowing keeps CARET_SENTINEL visible on 40-col / 72-col widths!
    from fast_agent.ui.live.sheet_host import CARET_SENTINEL

    long_url = "https://mcp.internal.example.org/v1/workspaces/production/servers/analytics-sse?token=abcdef123456"
    ts = TextSheet("Connect MCP URL", default=long_url)
    for w in (40, 72):
        lines = layout_frame(ts.frame(), cols=w, max_rows=10, no_color=True)
        caret_lines = [ln.plain for ln, has_c in lines if has_c]
        assert len(caret_lines) == 1
        assert CARET_SENTINEL in caret_lines[0]
        assert len(caret_lines[0].replace(CARET_SENTINEL, "")) <= w

    # 5. P1-20: Empty ToolRowWidget, ReasoningWidget, and SandboxCellWidget never render fake ▸/▾ arrows!
    empty_tool = ToolRowWidget(
        ToolRowItem(
            item_id="t1",
            turn_id="turn-1",
            tool_use_id="u1",
            tool_name="ping",
            verb="call",
            state="completed",
        )
    )
    assert "▸" not in empty_tool._render_header().plain
    assert "▾" not in empty_tool._render_header().plain

    nonempty_tool = ToolRowWidget(
        ToolRowItem(
            item_id="t2",
            turn_id="turn-1",
            tool_use_id="u2",
            tool_name="ping",
            verb="call",
            state="completed",
            result_text="pong",
        )
    )
    assert "▸" in nonempty_tool._render_header().plain

    empty_thought = ReasoningWidget(
        ReasoningItem(item_id="r1", turn_id="turn-1", text="", duration_s=1.2, streaming=False)
    )
    assert "▸" not in empty_thought._render_header().plain

    empty_sbx = SandboxCellWidget(
        SandboxCellItem(item_id="s1", turn_id="turn-1", cell_number=1, code="", state="completed")
    )
    assert "▸" not in empty_sbx._render_header().plain


def test_workbench_hangup_preserves_redirected_stderr_and_handles_late_stdout() -> None:
    import os
    import subprocess
    import sys
    import textwrap

    if sys.platform == "win32":
        pytest.skip("POSIX PTY test")

    code = textwrap.dedent(
        """
        import asyncio, sys
        from fast_agent.ui.live.model import SessionActivityStore
        from fast_agent.ui.live.workbench_app import WorkbenchApp

        app = WorkbenchApp(store=SessionActivityStore(), default_agent="agent")
        assert asyncio.run(app.run_async()) == "terminal_hangup"
        # No bytes pending during driver.close(); CPython flushes this at exit.
        sys.stdout.write("late output")
        print("diagnostics still work", file=sys.stderr)
        """
    )
    master, slave = os.openpty()
    os.close(master)
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=slave,
            stderr=subprocess.PIPE,
            start_new_session=True,
            timeout=15,
        )
    finally:
        os.close(slave)
    assert result.returncode == 0, result.stderr
    assert b"diagnostics still work" in result.stderr


@pytest.mark.asyncio
async def test_pty_hangup_and_eof_exit_cleanly_without_cpu_spin() -> None:
    """WorkbenchApp and StreamSession must exit promptly on stdin EOF or closed PTY master without spinning CPU."""
    import os
    import subprocess
    import sys
    import textwrap

    if sys.platform == "win32":
        pytest.skip("POSIX PTY test")

    # 1. Exact PID-977096 class reproducer: WorkbenchApp.run_async() with /dev/null stdin & no timer!
    devnull_code = textwrap.dedent(
        """
        import asyncio
        from fast_agent.ui.live.model import SessionActivityStore
        from fast_agent.ui.live.workbench_app import WorkbenchApp

        async def _go():
            app = WorkbenchApp(store=SessionActivityStore(), default_agent="agent")
            res = await app.run_async()
            assert res == "terminal_hangup", f"unexpected {res!r}"

        asyncio.run(_go())
        """
    )
    proc1 = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        devnull_code,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        _, err1 = await asyncio.wait_for(proc1.communicate(), timeout=15.0)
    finally:
        if proc1.returncode is None:
            proc1.kill()
            await proc1.wait()
    assert proc1.returncode == 0, err1.decode("utf-8", errors="replace")

    # 2. Real PTY master close while WorkbenchApp is mounted in alt-screen (even with SIGHUP masked!)
    wb_pty_code = textwrap.dedent(
        """
        import asyncio, signal
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        from fast_agent.ui.live.model import SessionActivityStore
        from fast_agent.ui.live.workbench_app import WorkbenchApp

        async def _go():
            app = WorkbenchApp(store=SessionActivityStore(), default_agent="agent")
            res = await app.run_async()
            assert res == "terminal_hangup", f"unexpected {res!r}"

        asyncio.run(_go())
        """
    )
    master_wb, slave_wb = os.openpty()
    proc_wb = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        wb_pty_code,
        stdin=slave_wb,
        stdout=slave_wb,
        stderr=slave_wb,
        start_new_session=True,
    )
    os.close(slave_wb)
    try:
        os.set_blocking(master_wb, False)
        ready_buf = bytearray()
        for _ in range(240):
            await asyncio.sleep(0.05)
            try:
                ready_buf.extend(os.read(master_wb, 4096))
            except BlockingIOError:
                pass
            if b"[?1049h" in ready_buf:
                break
        assert b"[?1049h" in ready_buf
    finally:
        os.close(master_wb)
    try:
        rc_wb = await asyncio.wait_for(proc_wb.wait(), timeout=15.0)
    finally:
        if proc_wb.returncode is None:
            proc_wb.kill()
            await proc_wb.wait()
    assert rc_wb == 0

    # 3. Real PTY master close while StreamSession has an active turn running!
    stream_pty_code = textwrap.dedent(
        """
        import asyncio, signal
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        from fast_agent.ui.live.model import SessionActivityStore
        from fast_agent.ui.live.stream_session import StreamSession

        async def _go():
            never = asyncio.Event()
            sess = StreamSession(
                SessionActivityStore(),
                submit_turn=lambda _t: never.wait(),
                input_fd=0,
            )
            sess._start_turn("long job")
            print("STREAM_READY", flush=True)
            res = await sess.run()
            assert res == "terminal_hangup", f"unexpected {res!r}"

        asyncio.run(_go())
        """
    )
    master_st, slave_st = os.openpty()
    proc_st = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        stream_pty_code,
        stdin=slave_st,
        stdout=slave_st,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    os.close(slave_st)
    try:
        os.set_blocking(master_st, False)
        st_buf = bytearray()
        for _ in range(240):
            await asyncio.sleep(0.05)
            try:
                st_buf.extend(os.read(master_st, 4096))
            except BlockingIOError:
                pass
            if b"STREAM_READY" in st_buf:
                break
        assert b"STREAM_READY" in st_buf
    finally:
        os.close(master_st)
    try:
        _, err_st = await asyncio.wait_for(proc_st.communicate(), timeout=15.0)
    finally:
        if proc_st.returncode is None:
            proc_st.kill()
            await proc_st.wait()
    assert proc_st.returncode == 0, err_st.decode("utf-8", errors="replace")


@pytest.mark.asyncio
async def test_stream_session_focus_in_mode_2048_and_pty_size_drift() -> None:
    """StreamSession reconciles Mode 2048 in-band resize, FocusIn, and TIOCSWINSZ drift."""
    import fcntl
    import io
    import os
    import struct
    import sys
    import termios

    from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
    from fast_agent.ui.live.stream_session import (
        FOCUS_EVENTS_ON,
        IN_BAND_RESIZE_ON,
        TERMINAL_CLEANUP_SEQ,
        TerminalInputParser,
    )

    parser = TerminalInputParser()
    parsed = parser.feed(b"\x1b[I\x1b[O\x1b[48;31;94;558;752thi")
    assert parsed == [
        KeyEvent("focus_in"),
        KeyEvent("focus_out"),
        KeyEvent("resize:94x31"),
        TextEvent("hi"),
    ]
    assert FOCUS_EVENTS_ON == "\x1b[?1004h"
    assert IN_BAND_RESIZE_ON == "\x1b[?2048h"
    assert "\x1b[?1004l" in TERMINAL_CLEANUP_SEQ
    assert "\x1b[?2048l" in TERMINAL_CLEANUP_SEQ

    # 1. Headless Mode 2048 resize updates renderer cols BEFORE building overlay/tail lines.
    store = SessionActivityStore()
    out = io.StringIO()
    renderer = PrimaryStreamRenderer(out, cols=44, rows=16)
    sess = StreamSession(store, renderer=renderer, output_stream=out, input_queue=asyncio.Queue())
    sess._buffer = "/"
    sess._cursor = 1
    sess._redraw(force=True)
    # At 44 cols, 70 chars wraps across 2 physical tail rows (+ menu + status);
    # verify overlay lines re-layout to 112 cols immediately on Mode 2048 resize!
    assert renderer._last_elicitation_lines is not None
    narrow_menu_top = renderer._last_elicitation_lines[0][0]
    await sess.handle_event(KeyEvent("resize:112x34"))
    assert (renderer.cols, renderer.rows) == (112, 34)
    assert renderer._last_elicitation_lines is not None
    wide_menu_top = renderer._last_elicitation_lines[0][0]
    assert len(wide_menu_top) > len(narrow_menu_top)

    # 2. Real PTY: TIOCSWINSZ size change without SIGWINCH is reconciled on FocusIn / keystroke.
    if sys.platform == "win32":
        return
    master_fd, slave_fd = os.openpty()
    try:
        fcntl.ioctl(master_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 64, 0, 0))
        pty_out = io.StringIO()
        pty_renderer = PrimaryStreamRenderer(pty_out, cols=64, rows=24)
        pty_sess = StreamSession(
            store,
            renderer=pty_renderer,
            output_stream=pty_out,
            input_fd=slave_fd,
        )
        # Simulate herdr viewer switch updating PTY size to 108x36 before FocusIn arrives.
        fcntl.ioctl(master_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 36, 108, 0, 0))
        await pty_sess.handle_event(KeyEvent("focus_in"))
        assert (pty_renderer.cols, pty_renderer.rows) == (108, 36)

        # Simulate another viewer switch updating PTY size to 86x28 right as user starts typing.
        fcntl.ioctl(master_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 28, 86, 0, 0))
        await pty_sess.handle_event(TextEvent("a"))
        assert (pty_renderer.cols, pty_renderer.rows) == (86, 28)
        assert pty_sess._buffer == "a"
    finally:
        os.close(slave_fd)
        os.close(master_fd)


@pytest.mark.asyncio
async def test_workbench_driver_resizes_on_sigwinch_even_with_mode_2048_and_stale_env() -> None:
    """_HangupSafeLinuxDriver honors TIOCSWINSZ + SIGWINCH even when Mode 2048 is active."""
    import os
    import subprocess
    import sys
    import textwrap
    from contextlib import suppress

    if sys.platform == "win32":
        pytest.skip("POSIX PTY test")

    probe_code = textwrap.dedent(
        """
        import asyncio, fcntl, os, signal, struct, sys, termios
        os.environ["COLUMNS"] = "42"
        os.environ["LINES"] = "13"
        from fast_agent.ui.live.model import SessionActivityStore
        from fast_agent.ui.live.workbench_app import WorkbenchApp

        async def _main():
            fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
            app = WorkbenchApp(store=SessionActivityStore())
            async def _drive():
                for _ in range(40):
                    await asyncio.sleep(0.05)
                    if app.is_mounted and getattr(app, "_driver", None) is not None:
                        break
                drv = app._driver
                assert drv._get_terminal_size() == (80, 24), drv._get_terminal_size()
                # Simulate ghostty_vt / herdr negotiating DEC Mode 2048, then resizing via TIOCSWINSZ+SIGWINCH only!
                drv._in_band_window_resize = True
                fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", 35, 106, 0, 0))
                os.kill(os.getpid(), signal.SIGWINCH)
                for _ in range(40):
                    await asyncio.sleep(0.05)
                    if (app.size.width, app.size.height) == (106, 35):
                        break
                assert (app.size.width, app.size.height) == (106, 35), app.size
                app._request_exit(None)

            asyncio.create_task(_drive())
            await app.run_async()

        asyncio.run(_main())
        """
    )
    master_fd, slave_fd = os.openpty()
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        probe_code,
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    os.close(slave_fd)
    try:
        os.set_blocking(master_fd, False)
        while proc.returncode is None:
            try:
                while os.read(master_fd, 8192):
                    pass
            except BlockingIOError:
                pass
            except OSError:
                break
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.05)
            except TimeoutError:
                pass
        assert proc.stderr is not None
        err = (await proc.stderr.read()).decode("utf-8", errors="replace")
    finally:
        with suppress(OSError):
            os.close(master_fd)
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    assert proc.returncode == 0, err


@pytest.mark.asyncio
async def test_live_image_probe_guard_mcp_stdout_wall_pageup_and_thin_scrollbar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify passive TGP probe guard, APC ack filtering, 1-line calm stdout cap, PgUp/PgDn, and 1-col scrollbar."""
    import io
    import sys

    from textual.containers import VerticalScroll
    from textual_image import _terminal as ti_terminal

    from fast_agent.ui.live.model import (
        AssistantProseItem,
        SandboxCellItem,
        SandboxChildCall,
        TurnRecord,
    )
    from fast_agent.ui.live.renderers import render_item_parts
    from fast_agent.ui.live.stream_session import TerminalInputParser
    from fast_agent.ui.live.widgets import ChromeStatic, PayloadStatic, SandboxCellWidget
    from fast_agent.ui.live.workbench_app import WorkbenchApp
    from fast_agent.ui.terminal_images.probe import (
        mark_live_stdin_owner,
        prepare_terminal_image_probe,
    )

    # 1. Kitty APC acks never leak into TerminalInputParser text stream.
    parser = TerminalInputParser()
    assert parser.feed(b"\x1b_Gi=1924911210;OK\x1b\\hello") == [TextEvent("hello")]

    # 2. Passive probe when live stdin is owned never writes queries to sys.__stdout__ and detects herdr Kitty TGP.
    fake_stdout = io.StringIO()
    fake_stdout.isatty = lambda: True  # type: ignore[attr-defined]
    fake_stdin = io.StringIO()
    fake_stdin.isatty = lambda: True  # type: ignore[attr-defined]
    prev_result = getattr(ti_terminal.probe_terminal, "_result", None)
    if hasattr(ti_terminal.probe_terminal, "_result"):
        delattr(ti_terminal.probe_terminal, "_result")
    monkeypatch.setattr(sys, "__stdout__", fake_stdout)
    monkeypatch.setattr(sys, "__stdin__", fake_stdin)
    monkeypatch.setenv("HERDR_ENV", "1")
    mark_live_stdin_owner(1)
    try:
        prepare_terminal_image_probe()
        caps = getattr(ti_terminal.probe_terminal, "_result", None)
        assert caps is not None
        assert caps.tgp is True
        assert fake_stdout.getvalue() == ""
    finally:
        mark_live_stdin_owner(-1)
        if prev_result is not None:
            ti_terminal.probe_terminal.__dict__["_result"] = prev_result
        elif hasattr(ti_terminal.probe_terminal, "_result"):
            delattr(ti_terminal.probe_terminal, "_result")

    # 3. Single-line 6,000-char MCP schema stdout stays 1-line truncated in calm mode (both stream & screen),
    #    caps cleanly in global detail mode, and expands fully on explicit user click.
    huge_one_line = "[{'space': {'id': 'FLUX.1', 'schema': '" + ("x" * 6000) + "'}}]\n"
    cell = SandboxCellItem(
        item_id="sbx-huge",
        turn_id="t1",
        cell_number=1,
        code="s = await hf_space_tools()\nprint(s)\n",
        state="completed",
        duration_s=0.33,
        stdout_text=huge_one_line,
        calls=[
            SandboxChildCall(
                call_id="c1",
                tool_name="hf_space_tools",
                server_name="huggingface_co",
                verb="call",
                subject="huggingface_co.hf_space_tools",
                state="completed",
                result_summary='{"space":{"kind":"space","id":"cpuai/Z-Image-Turbo","extra":"'
                + ("z" * 90)
                + '"}}',
            )
        ],
    )
    calm_parts = render_item_parts(cell, cols=80, detail="calm")
    calm_joined = "\n".join(p.text.plain for p in calm_parts)
    assert "▾✓ huggingface_co.hf_space_tools" in calm_joined
    assert len(calm_joined.splitlines()) <= 8

    detail_parts = render_item_parts(cell, cols=80, detail="detail")
    detail_joined = "\n".join(p.text.plain for p in detail_parts)
    assert "3,643 chars omitted · /copy for full stdout" in detail_joined
    stdout_copy = [
        p.copy_artifact
        for p in detail_parts
        if p.copy_artifact and p.copy_artifact.kind == "output"
    ]
    assert stdout_copy and len(stdout_copy[0].content) > 6000

    # 4. WorkbenchApp: 1-col thin scrollbar, calm 1-line stdout widget, and PgUp/PgDn while composer is focused!
    store = SessionActivityStore()
    t1 = TurnRecord(turn_id="t1", turn_number=1, items=[cell])
    filler_turns = [
        TurnRecord(
            turn_id=f"fill-{idx}",
            turn_number=idx + 2,
            items=[
                AssistantProseItem(
                    item_id=f"p-{idx}",
                    turn_id=f"fill-{idx}",
                    markdown_text=f"Paragraph {idx}\nLine two of {idx}\nLine three of {idx}",
                    streaming=False,
                )
            ],
        )
        for idx in range(18)
    ]
    store.turns.extend([t1, *filler_turns])

    app = WorkbenchApp(store=store, default_agent="agent")
    app.disclosure = "calm"
    async with app.run_test(size=(90, 24)) as pilot:
        await pilot.pause()
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        assert scroll.styles.scrollbar_size_vertical == 1

        sbx_widget = app.query_one(SandboxCellWidget)
        assert sbx_widget.query_one("#sbx-stdout", PayloadStatic).display is False
        lbl_plain = str(sbx_widget.query_one("#sbx-stdout-lbl", ChromeStatic).render())
        assert "stdout" in lbl_plain and len(lbl_plain.splitlines()) == 1

        # Composer input holds focus; PageUp & Shift+PageUp must scroll transcript up!
        assert app.focused is not None and app.focused.id == "composer-input"
        assert scroll.max_scroll_y > 0
        bottom_y = scroll.scroll_y
        assert bottom_y > 0

        await pilot.press("pageup")
        await pilot.pause()
        after_pgup = scroll.scroll_y
        assert after_pgup < bottom_y
        assert app._sticky_bottom is False

        await pilot.press("shift+pageup")
        await pilot.pause()
        assert scroll.scroll_y <= after_pgup

        await pilot.press("ctrl+end")
        await pilot.pause()
        assert scroll.scroll_y == scroll.max_scroll_y
        assert app._sticky_bottom is True
