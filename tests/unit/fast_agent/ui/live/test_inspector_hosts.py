"""Exercise the F4 inspector through both host input and layout paths."""

from __future__ import annotations

import asyncio

import pytest
from textual.containers import VerticalScroll

from fast_agent.ui.live.model import (
    BackgroundTaskSnapshot,
    QueuedInputMessage,
    SessionActivityStore,
)
from fast_agent.ui.live.sheet_host import KeyEvent
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.widgets import InspectorPanel
from fast_agent.ui.live.workbench_app import WorkbenchApp

from .test_stream_renderer import RecordingStream, VirtualVT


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
        await pilot.press("2", "1")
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

    for key, tab in [(b"4", "agents"), (b"2", "mcp"), (b"1", "inference")]:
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
