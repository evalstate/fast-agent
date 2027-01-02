"""Exercise the F4 inspector through both host input and layout paths."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from textual.containers import VerticalScroll

from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageAccumulator,
    UsageSchema,
)
from fast_agent.ptc.helper_history import HelperCell
from fast_agent.ptc.helper_syntax import parse_cell
from fast_agent.ptc.store import SandboxStore
from fast_agent.ui.live.command_io import LiveCommandIO
from fast_agent.ui.live.controller import LiveSessionController
from fast_agent.ui.live.model import (
    BackgroundTaskSnapshot,
    QueuedInputMessage,
    RequestInferenceMetrics,
    SessionActivityStore,
    TurnRecord,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.runner import _record_turn_usage_hops
from fast_agent.ui.live.sheet_host import KeyEvent
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.widgets import InspectorPanel
from fast_agent.ui.live.workbench_app import WorkbenchApp

from .test_stream_renderer import RecordingStream, VirtualVT

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def task_store() -> SessionActivityStore:
    store = SessionActivityStore()
    for i in range(72):
        key = f"job-{i:02}"
        store.world.background_tasks[key] = BackgroundTaskSnapshot(
            task_id=key,
            kind="shell_process",
            label=f"background work {i:02}",
            progress_text="resolving dependencies",
        )
    return store


@pytest.mark.asyncio
@pytest.mark.parametrize(("cols", "rows"), [(34, 16), (68, 24), (160, 40)])
async def test_workbench_inspector_pins_controls_while_scrolling_full_task_list(
    task_store: SessionActivityStore, cols: int, rows: int
) -> None:
    app = WorkbenchApp(store=task_store, default_agent="dev")
    async with app.run_test(size=(cols, rows)) as pilot:
        inspector = app.query_one(InspectorPanel)
        body = inspector.query_one("#inspector-scroll", VerticalScroll)
        transcript = app.query_one("#transcript-scroll", VerticalScroll)

        def screen() -> str:
            return "\n".join(strip.text for strip in app.screen._compositor.render_strips())

        task_store.queued_inputs.append(QueuedInputMessage("q1", "user", None, "draft followup"))
        await pilot.press("f4", "3")
        await pilot.pause()
        assert task_store.inspector_tab == "tasks"
        assert not app.query_one("#queued-bar").display
        assert "job-00" in screen()
        assert "job-71" not in screen()
        assert "F4/Esc" in screen()
        tab_row = screen().splitlines()[inspector.query_one("#inspector-tabs").region.y]
        assert "[3" in tab_row and "4" in tab_row
        assert inspector.region.height >= rows * 0.65
        assert body.size.width >= (cols - 4 if cols < 120 else 95)
        assert body.max_scroll_y > 0

        old_transcript_y = transcript.scroll_y
        await pilot.press("pagedown")
        await pilot.pause()
        assert body.scroll_y > 0
        assert "F4/Esc" in screen()
        assert "[3" in screen()
        await pilot.press("end")
        await pilot.pause()
        assert "job-71" in screen()
        assert "job-00" not in screen()
        assert transcript.scroll_y == old_transcript_y

        await pilot.press("4", "3")
        await pilot.pause()
        assert "job-00" in screen()
        assert body.scroll_y == 0

        if cols >= 120:
            await pilot.resize_terminal(34, 16)
            await pilot.pause()
            assert inspector.has_class("inspector-drawer")
            assert "job-00" in screen()
            assert "F4/Esc" in screen()
            await pilot.press("end")
            await pilot.pause()
            assert "job-71" in screen()

        await pilot.press("escape", "f4")
        await pilot.pause()
        assert inspector.display
        assert task_store.inspector_tab == "tasks"
        await pilot.press("2")
        assert task_store.inspector_tab == "cost"
        await pilot.press("5", "1")
        await pilot.pause()
        assert task_store.inspector_tab == "inference"
        assert app.query_one("#queued-bar").display


@pytest.mark.asyncio
@pytest.mark.parametrize(("cols", "rows"), [(26, 13), (104, 30)])
async def test_stream_inspector_pages_mutable_tail_and_keeps_all_tabs_available(
    task_store: SessionActivityStore, cols: int, rows: int
) -> None:
    terminal = VirtualVT(cols, rows)
    output = RecordingStream(terminal)
    session = StreamSession(
        task_store,
        input_queue=asyncio.Queue(),
        output_stream=output,
        cols=cols,
        rows=rows,
        no_color=True,
        allow_mode_switch=True,
        prompt_mark_fn=lambda _: None,
    )
    send = session._dispatch_input_chunk

    def screen() -> str:
        return "\n".join(terminal.lines[-terminal.rows :])

    await send(b"draft")
    await send(b"\x1bOS3")  # F4 and 3 in the same input chunk
    assert task_store.inspector_tab == "tasks"
    assert session.buffer == "draft"
    assert "job-00" in screen()
    assert "job-71" not in screen()
    assert "[3" in screen()
    assert "F4/Esc" in screen()

    await send(b"\x1b[6~")  # Page Down
    assert "job-00" not in screen()
    assert "F4/Esc" in screen()
    assert "[3" in screen()
    await send(b"\x1b[F")  # End
    assert "job-71" in screen()
    assert "F4/Esc" in screen()

    terminal.resize(36, 13)
    await session.handle_event(KeyEvent("resize:36x13"))
    assert "[3" in screen()
    assert "F4/Esc" in screen()
    await send(b"\x1b[H")  # Home
    assert "job-00" in screen()
    assert "job-71" not in screen()

    for key, tab in [(b"4", "agents"), (b"2", "cost"), (b"5", "mcp"), (b"1", "inference")]:
        await send(key)
        assert task_store.inspector_tab == tab
    await send(b"23\x1b[F")  # Burst of tab keys followed by End in one frame.
    assert task_store.inspector_tab == "tasks"
    assert "job-71" in screen()
    assert session.buffer == "draft"
    await send(b"\x1bOS")  # F4
    assert not task_store.inspector_open
    assert "job-" not in screen()
    await send(b"2")
    assert session.buffer == "draft2"
    await send(b"\x1bOS\x0f")  # reopen and hand off with Ctrl+O
    assert task_store.inspector_tab == "tasks"
    assert session._exit_reason == "switch_to_workbench"


@pytest.fixture
def stream_inspector_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[StreamSession, SessionActivityStore, VirtualVT]:
    monkeypatch.chdir(tmp_path)
    store = SessionActivityStore()
    terminal = VirtualVT(90, 34)
    session = StreamSession(
        store,
        reducer=ActivityReducer(store),
        input_queue=asyncio.Queue(),
        output_stream=RecordingStream(terminal),
        cols=90,
        rows=34,
        no_color=True,
        initial_history=["previous prompt"],
        prompt_mark_fn=lambda _: None,
    )
    return session, store, terminal


@pytest.mark.asyncio
@pytest.mark.parametrize("draft", [b"fix issue 2", b"items[0]", b"issue #12345"])
@pytest.mark.parametrize("chunk_size", [1, 2, 40])
async def test_stream_typing_releases_inspector_shortcuts(
    stream_inspector_host: tuple[StreamSession, SessionActivityStore, VirtualVT],
    draft: bytes,
    chunk_size: int,
) -> None:
    session, store, terminal = stream_inspector_host
    send = session._dispatch_input_chunk
    await send(b"\x1bOS")
    for offset in range(0, len(draft), chunk_size):
        await send(draft[offset : offset + chunk_size])

    assert session.buffer == draft.decode()
    assert store.inspector_open and store.inspector_tab == "inference"
    screen = "\n".join(terminal.lines[-terminal.rows :])
    assert session.buffer in screen
    assert "Composer focused" in screen


@pytest.mark.asyncio
async def test_stream_paste_and_edit_restore_composer_navigation(
    stream_inspector_host: tuple[StreamSession, SessionActivityStore, VirtualVT],
) -> None:
    session, store, _ = stream_inspector_host
    send = session._dispatch_input_chunk
    await send(b"\x1bOS")
    for chunk in (b"\x1b[20", b"0~[23]", b"\x1b[2", b"01~", b"4"):
        await send(chunk)
    assert session.buffer == "[23]4"
    assert store.inspector_tab == "inference"

    await send(b"\x1b[A")  # Up: recall history, not inspector scroll.
    assert session.buffer == "previous prompt"
    await send(b"\x1b[B")  # Down: restore draft.
    await send(b"\x1b[H5\x1b[F1")  # Home, insert, End, append.
    assert session.buffer == "5[23]41"

    await send(b"\x1bOS\x1bOS2")  # Explicit close/reopen focuses inspector despite draft.
    assert store.inspector_tab == "cost"
    assert session.buffer == "5[23]41"
    await send(b"\x7f")  # Backspace alone must transfer focus, even without typing.
    await send(b"2")
    assert session.buffer == "5[23]42"
    assert store.inspector_open


@pytest.mark.asyncio
async def test_stream_open_inspector_does_not_override_completions(
    stream_inspector_host: tuple[StreamSession, SessionActivityStore, VirtualVT],
) -> None:
    session, store, terminal = stream_inspector_host
    send = session._dispatch_input_chunk

    def screen() -> str:
        return "\n".join(terminal.lines[-terminal.rows :])

    await send(b"/m\x1bOS")
    assert "/model" in screen()
    await send(b"\x1b")
    # Expire the input parser's bare Escape ambiguity without a timer.
    await session._dispatch_input_events(session._parser.flush_pending_escape())
    assert store.inspector_open
    assert "/model" not in screen()
    assert session.buffer == "/m"
    await send(b"2")  # Dismissing completions alone doesn't steal inspector focus.
    assert store.inspector_tab == "cost"
    assert session.buffer == "/m"

    await send(b"\x7fm\x1bOS\x1bOS")  # Regenerate candidates, then explicitly focus inspector.
    await send(b"\x1b[B\x1b[B\x1b[A\r")  # Down twice, Up, accept first candidate.
    assert session.buffer == "/mcp "
    assert store.inspector_open


@pytest.mark.asyncio
async def test_stream_reentry_with_open_inspector_keeps_in_progress_draft(
    stream_inspector_host: tuple[StreamSession, SessionActivityStore, VirtualVT],
) -> None:
    _, store, terminal = stream_inspector_host
    store.inspector_open = True  # View state carried over from Workbench.
    session = StreamSession(
        store,
        input_queue=asyncio.Queue(),
        output_stream=RecordingStream(terminal),
        cols=90,
        rows=34,
        no_color=True,
        prompt_mark_fn=lambda _: None,
    )
    session.set_buffer("in progress ")
    await session._dispatch_input_chunk(b"2")
    assert session.buffer == "in progress 2"
    assert store.inspector_open and store.inspector_tab == "inference"


@pytest.mark.asyncio
async def test_stream_slash_inspector_toggles_visibility_once_and_updates_focus(
    stream_inspector_host: tuple[StreamSession, SessionActivityStore, VirtualVT],
) -> None:
    session, store, _ = stream_inspector_host
    assert session.reducer is not None
    controller = LiveSessionController(store=store, reducer=session.reducer)
    controller.attach_view(session)
    io = LiveCommandIO(live_mode="scrollback", store=store, reducer=session.reducer)

    session.set_buffer("draft")
    await controller.dispatch_slash("/inspector", command_io=io)
    assert store.inspector_open
    await session._dispatch_input_chunk(b"2")
    assert store.inspector_tab == "cost"
    assert session.buffer == "draft"

    await controller.dispatch_slash("/inspector", command_io=io)
    assert not store.inspector_open
    await session._dispatch_input_chunk(b"2")
    assert session.buffer == "draft2"


@pytest.mark.asyncio
async def test_stream_tasks_tab_replaces_the_queue_rail_without_consuming_it() -> None:
    store = SessionActivityStore()
    store.queued_inputs.append(QueuedInputMessage("q1", "user", None, "draft followup"))
    terminal = VirtualVT(90, 36)
    session = StreamSession(
        store,
        input_queue=asyncio.Queue(),
        output_stream=RecordingStream(terminal),
        cols=90,
        rows=36,
        no_color=True,
        prompt_mark_fn=lambda _: None,
    )
    for keys in (b"\x1bOS3", b"1", b"3", b"\x1bOS"):
        await session._dispatch_input_chunk(keys)
        screen = "\n".join(terminal.lines[-terminal.rows :])
        assert screen.count("draft followup") == 1
    assert len(store.queued_inputs) == 1


@pytest.mark.asyncio
async def test_inference_history_fills_viewport_and_navigates_without_editing_draft() -> None:
    store = SessionActivityStore()
    for number, count in [(1, 46), (2, 0), (3, 3)]:
        turn = TurnRecord(f"t{number}", number, ended_at=1.0)
        turn.hops = [
            RequestInferenceMetrics(
                i, turn.turn_id, "dev", input_tokens=1000 + i, output_tokens=100 + i
            )
            for i in range(1, count + 1)
        ]
        store.append_turn(turn)
    terminal = VirtualVT(90, 34)
    session = StreamSession(
        store,
        input_queue=asyncio.Queue(),
        output_stream=RecordingStream(terminal),
        cols=90,
        rows=34,
        no_color=True,
        prompt_mark_fn=lambda _: None,
    )
    send = session._dispatch_input_chunk

    def screen() -> str:
        return "\n".join(terminal.lines[-terminal.rows :])

    await send(b"draft")
    await send(b"\x1bOS")
    assert screen().index("Turn 3") < screen().index("Turn 1")
    assert "Turn 2" not in screen()
    assert "146" in screen() and "137" in screen()
    assert "[ older" in screen()
    await send(b"\x1b[6~")
    assert "Turn 3" not in screen()
    await send(b"[")
    assert "Turn 1 · history" in screen()
    await send(b"]")
    assert "Turn 3" in screen()
    await send(b"2")
    assert "[2 Cost]" in screen()
    await send(b"1[")
    assert "Turn 1 · history" in screen()
    await send(b"\x1b[H")
    assert "Turn 3" in screen()
    assert session.buffer == "draft"


@pytest.mark.asyncio
async def test_both_hosts_refresh_native_helpers_without_stored_keys(
    stream_inspector_host: tuple[StreamSession, SessionActivityStore, VirtualVT],
) -> None:
    session, store, terminal = stream_inspector_host
    reducer = session.reducer
    assert reducer is not None
    sandbox = SandboxStore()
    agent = SimpleNamespace(ptc_enabled=True, ptc_store=sandbox)
    for n, model in enumerate(("original", "editor"), 1):
        source = f'@persist\ndef run(n, token="secret"):\n    return n * {n}'
        (declaration,) = parse_cell(source).declarations
        sandbox.helpers.native_saved(
            HelperCell(n, model),
            name=declaration.name,
            signature=declaration.signature,
            source=source,
            revision=str(n) * 64,
        )
    assert reducer.sync_mcp_and_ptc(agent)
    await session._dispatch_input_chunk(b"\x1bOS5")
    stream = "\n".join(terminal.lines[-terminal.rows :])
    assert "Helpers · 1" in stream and "unavailable" not in stream
    assert "callable" in stream and "calls 0" in stream
    sandbox.helpers.native_entries(HelperCell(3), "run", "2" * 64, 3, cell_ok=True)
    assert reducer.sync_mcp_and_ptc(agent)
    assert "/helpers for source, log, diff & export" in stream
    assert "editor · edited from original @1111111111" in stream
    assert "secret" not in stream + repr(store.world.sandbox_helpers)
    sandbox.helpers.native_status({"run": "stale: dependency changed"})
    assert reducer.sync_mcp_and_ptc(agent)

    app = WorkbenchApp(store=store, default_agent=store.world.agent_name)
    async with app.run_test(size=(68, 30)) as pilot:

        def screen() -> str:
            return "\n".join(strip.text for strip in app.screen._compositor.render_strips())

        await pilot.pause()
        stale_screen = screen()
        assert "Helpers · 1 (0 callable, 1 unavailable)" in stale_screen
        assert "stale: dependency changed" in stale_screen
        assert "calls 3" in stale_screen and "1 later cell" in stale_screen
        sandbox.helpers.native_status({"run": "blocked: tool missing"})
        assert reducer.sync_mcp_and_ptc(agent)
        await pilot.pause()
        blocked_screen = screen()
        assert "Helpers · 1 (0 callable, 1 unavailable)" in blocked_screen
        assert "blocked: tool missing" in blocked_screen and "stale" not in blocked_screen
        assert "calls —" not in blocked_screen
        assert "secret" not in screen() and "return n" not in screen()
        sandbox.helpers.clear_native()
        assert reducer.sync_mcp_and_ptc(agent)
        await pilot.pause()
        assert "Helpers" not in screen()


@pytest.mark.asyncio
async def test_cost_uses_bundled_prices_in_both_hosts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # No plugins, local overrides or downloaded catalog.
    monkeypatch.setenv("HOME", str(tmp_path))
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("test")
    usage = UsageAccumulator()
    for model in ("gpt-6.3-astra", "unknown-test-model"):
        usage.add_turn(
            TurnUsage(
                provider=Provider.CODEX_RESPONSES,
                usage_schema=UsageSchema.OPENAI_RESPONSES,
                model=model,
                prompt=PromptTokenUsage(total=5000),
                completion=CompletionTokenUsage(total=100),
            )
        )
    _record_turn_usage_hops(
        reducer, SimpleNamespace(usage_accumulator=usage), agent_name="agent", start_offset=0
    )
    reducer.end_turn()

    terminal = VirtualVT(90, 30)
    session = StreamSession(
        store,
        input_queue=asyncio.Queue(),
        output_stream=RecordingStream(terminal),
        cols=90,
        rows=30,
        no_color=True,
        prompt_mark_fn=lambda _: None,
    )
    await session._dispatch_input_chunk(b"\x1bOS")
    await session._dispatch_input_chunk(b"2")
    stream = "\n".join(terminal.lines[-terminal.rows :])
    assert "1 unpriced" in stream
    assert "≥≈$" in stream

    app = WorkbenchApp(store=store, default_agent="agent")
    async with app.run_test(size=(130, 36)) as pilot:
        await pilot.pause()

        def screen() -> str:
            return "\n".join(strip.text for strip in app.screen._compositor.render_strips())

        assert "[2 Cost]" in screen()
        assert "≥≈$" in screen()
        await pilot.press("1")
        assert "[1 Inference]" in screen()
        assert "unpriced" in screen()
        assert "≈$" in screen()
