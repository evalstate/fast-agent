"""Standalone sheet contracts at the terminal boundary."""

from __future__ import annotations

import asyncio
import errno
import io
import os
import signal
import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest

from fast_agent.ui.live.sheet_host import InputEvent, KeyEvent, SheetStep, TextSheet
from fast_agent.ui.live.standalone import run_standalone_sheet, standalone_sheet_available

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator
    from pathlib import Path

    from fast_agent.ui.sheet_primitives import SheetFrame
    from tests.unit.fast_agent.ui.live.test_stream_renderer import RecordingStream, VirtualVT

    type Keyboard = tuple[int, RecordingStream, VirtualVT]


@contextmanager
def _keyboard() -> Generator[Keyboard]:
    """Use a real raw input descriptor with a recording terminal and fixed dimensions."""
    termios = pytest.importorskip("termios")
    from tests.unit.fast_agent.ui.live.test_stream_renderer import RecordingStream, VirtualVT

    master, slave = os.openpty()
    screen = VirtualVT(cols=100, rows=30)
    output = RecordingStream(screen)
    termios.tcsetwinsize(slave, (screen.rows, screen.cols))
    initial_mode = termios.tcgetattr(slave)
    initial_blocking = os.get_blocking(slave)
    signals = (signal.SIGWINCH, signal.SIGHUP)
    initial_handlers = [signal.getsignal(sig) for sig in signals]
    try:
        with (
            os.fdopen(slave, "r", encoding="utf-8") as stdin,
            pytest.MonkeyPatch.context() as monkeypatch,
        ):
            monkeypatch.setenv("TERM", "xterm-256color")
            monkeypatch.setattr(sys, "stdin", stdin)
            monkeypatch.setattr(sys, "stdout", output)
            monkeypatch.setattr(sys, "stderr", io.StringIO())
            yield master, output, screen
            assert termios.tcgetattr(slave) == initial_mode
            assert os.get_blocking(slave) == initial_blocking
            assert [signal.getsignal(sig) for sig in signals] == initial_handlers
    finally:
        os.close(master)


@pytest.mark.asyncio
@pytest.mark.parametrize("redirected", ["stdin", "stdout", "dumb"])
async def test_unavailable_terminal_preserves_pipe_data(redirected: str) -> None:
    with _keyboard() as (_, output, _), pytest.MonkeyPatch.context() as monkeypatch:
        pipe = io.StringIO("untouched")
        if redirected == "dumb":
            monkeypatch.setenv("TERM", "dumb")
        else:
            monkeypatch.setattr(sys, redirected, pipe)
        assert not standalone_sheet_available()
        assert await run_standalone_sheet(TextSheet("Name")) is None
        assert not output.getvalue()
        assert pipe.read() == "untouched"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [b"\x1b", b"\x03", None], ids=["escape", "ctrl_c", "task"])
async def test_cancel_drains_effect_and_releases_the_only_reader(cancel: bytes | None) -> None:
    with _keyboard() as (master, output, screen):
        started = asyncio.Event()
        drained = asyncio.Event()

        class Loading(TextSheet):
            def set_redraw_callback(self, redraw: Callable[[], None]) -> None:
                self.redraw = redraw

            def initial_effect(self) -> Callable[[], Awaitable[None]]:
                return self.load

            async def load(self) -> None:
                started.set()
                try:
                    while True:
                        await asyncio.sleep(0.005)
                        self.redraw()
                finally:
                    await asyncio.sleep(0)
                    drained.set()

        output.write("Earlier answer\n")
        async with asyncio.timeout(4):
            task = asyncio.create_task(run_standalone_sheet(Loading("Choose")))
            await started.wait()
            os.set_blocking(sys.stdin.fileno(), False)  # uvloop sets this at add_reader().
            assert not standalone_sheet_available()
            assert await run_standalone_sheet(TextSheet("Nested")) is None
            if cancel is None:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                os.write(master, cancel)
                assert await task is None
            assert drained.is_set()
            assert standalone_sheet_available()
        assert screen.non_empty_lines() == ["Earlier answer"]
        assert screen.cursor_visible and screen.autowrap and screen.sync_depth == 0


@pytest.mark.asyncio
async def test_automatic_selection_finishes_even_when_keyboard_is_idle() -> None:
    class Connected(TextSheet):
        def set_finish_callback(self, finish: Callable[[str], None]) -> None:
            self.finish = finish

        def initial_effect(self) -> Callable[[], Awaitable[None]]:
            return self.check

        async def check(self) -> None:
            await asyncio.sleep(0)
            self.finish("ready")

    with _keyboard():
        async with asyncio.timeout(4):
            assert await run_standalone_sheet(Connected("Connecting")) == "ready"


@pytest.mark.asyncio
async def test_sheet_errors_propagate_without_leaving_a_reader() -> None:
    class Broken(TextSheet):
        def frame(self) -> SheetFrame:
            raise OSError(errno.EIO, "unreadable choices")

    with _keyboard():
        with pytest.raises(OSError, match="unreadable choices"):
            await run_standalone_sheet(Broken("Name"))
        assert standalone_sheet_available()


@pytest.mark.asyncio
async def test_hangup_releases_the_reader_during_an_idle_prompt() -> None:
    with _keyboard() as (_, output, screen):
        async with asyncio.timeout(4):
            task = asyncio.create_task(run_standalone_sheet(TextSheet("Name")))
            await asyncio.sleep(0)
            assert callable(signal.getsignal(signal.SIGHUP))
            signal.raise_signal(signal.SIGHUP)
            assert await task is None
            assert standalone_sheet_available()
        assert screen.non_empty_lines() == [] and screen.cursor_visible
        assert "\x1b[?2004l" in output.getvalue()


@pytest.mark.asyncio
async def test_peer_report_cannot_enter_or_submit_a_standalone_prompt() -> None:
    with _keyboard() as (master, _, _):
        async with asyncio.timeout(4):
            task = asyncio.create_task(run_standalone_sheet(TextSheet("Name")))
            await asyncio.sleep(0)
            os.write(master, b'draft\x1b[200~<hc from="helper">finished</hc>\x1b[201~\r')
            os.write(master, b"\x1b[200~<hc> literal\x1b[201~\r")
            assert await task == "draft<hc> literal"


@pytest.mark.asyncio
async def test_resize_without_a_key_and_unicode_paste_preserve_history() -> None:
    termios = pytest.importorskip("termios")

    with _keyboard() as (master, output, screen):
        resized = asyncio.Event()
        shown = asyncio.Event()

        class Prompt(TextSheet):
            def set_viewport(self, cols: int, rows: int) -> None:
                if (cols, rows) == (52, 13):
                    resized.set()
                shown.set()

        output.write("Previous command\n")
        async with asyncio.timeout(4):
            task = asyncio.create_task(run_standalone_sheet(Prompt("Name")))
            await shown.wait()
            screen.resize(52, 13)
            termios.tcsetwinsize(master, (13, 52))
            signal.raise_signal(signal.SIGWINCH)
            await resized.wait()
            os.write(master, "\x1b[200~Zoë 🐾\x1b[201~\x1b[D!\r".encode())
            assert await task == "Zoë !🐾"
        assert screen.non_empty_lines() == ["Previous command"]
        assert "\x1b[2J" not in output.getvalue()
        assert "\x1b[?1049h" not in output.getvalue()


@pytest.mark.asyncio
async def test_prompt_height_stabilizes_during_edits_but_resets_after_resize() -> None:
    from fast_agent.ui.live.sheet_host import SheetHost, TextEvent

    host = SheetHost(TextSheet("Reference", allow_empty=False))
    host.handle_event(KeyEvent("enter"))
    _, invalid = host.layout(40, 16, reserved_rows=1)
    host.handle_event(TextEvent("a"))
    _, editing = host.layout(40, 16, reserved_rows=1)
    _, desktop = host.layout(108, 28, reserved_rows=1)
    assert len(invalid) == len(editing) > len(desktop)
    await host.aclose()


def test_editable_filter_keeps_tab_navigation_visible_on_a_crowded_desktop() -> None:
    from fast_agent.ui.live.sheet_host import layout_frame
    from fast_agent.ui.live.styles import UNICODE_GLYPHS
    from fast_agent.ui.sheet_primitives import SheetFrame, SheetTab

    frame = SheetFrame(
        title="Choose a model",
        tabs=tuple(SheetTab(f"Provider {i}") for i in range(15)),
        active_tab=8,
        query="sonnet",
        query_caret=2,
    )
    lines = layout_frame(frame, 96, 18, glyphs=UNICODE_GLYPHS)
    assert "Provider 8" in lines[1][0].plain
    assert lines[1][0].plain.endswith("⇥ tab")


@pytest.mark.asyncio
async def test_compact_scrollback_keeps_keyboard_labels_after_a_round_trip_resize() -> None:
    from rich.cells import cell_len

    from fast_agent.ui.live.sheet_host import SheetHost
    from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer, strip_ansi
    from tests.unit.fast_agent.ui.live.test_sheets_keybindings_contract import (
        _make_model_picker_sheet,
    )

    host = SheetHost(_make_model_picker_sheet())
    renderer = PrimaryStreamRenderer(io.StringIO(), glyph_mode="unicode")
    for cols, rows in ((32, 16), (108, 28), (40, 16), (32, 16)):
        renderer.set_viewport(cols, rows)
        lines = [strip_ansi(s) for s, _ in renderer.sheet_lines(host, reserved_rows=1)]
        assert all(cell_len(line) < cols for line in lines)
        assert "enter " in lines[-1] and "esc " in lines[-1]
        if cols <= 40:
            assert "⇥ tab" in lines[0]
            assert "^g exact" in lines[-2] or "ctrl+g exact" in lines[-2]
            assert "│" not in lines[-1] + lines[-2]
    initial_tab = host.frame().active_tab
    host.handle_event(KeyEvent("tab"))
    assert host.frame().active_tab != initial_tab
    await host.aclose()


@pytest.mark.asyncio
async def test_compact_tool_review_exposes_deny_and_note_beside_approve(tmp_path: Path) -> None:
    from fast_agent.ui.live.sheet_host import SheetHost, TextEvent
    from tests.unit.fast_agent.ui.live.test_sheets_keybindings_contract import _make_review_sheet

    host = SheetHost(_make_review_sheet(tmp_path))
    _, rows = host.layout(32, 16, reserved_rows=1, keyboard_only=True)
    actions, primary = (line.plain for line, _ in rows[-2:])
    assert "n Deny" in actions and "r Note" in actions
    assert "enter Approve" in primary and "esc cancel" in primary
    host.handle_event(TextEvent("nr"))
    host.handle_event(TextEvent("Not needed"))
    host.handle_event(KeyEvent("enter"))
    host.handle_event(KeyEvent("escape"))
    outcome = host.future.result()
    assert outcome is not None
    assert outcome.decisions["c1"].verdict == "deny"
    assert outcome.decisions["c2"].note == "Not needed"


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="The scrollback host uses a POSIX terminal")
async def test_inline_row_cursor_tracks_a_form_field_and_hides_on_a_toggle() -> None:
    from fast_agent.ui.live.model import (
        ElicitationFieldSpec,
        ElicitationSheetRequest,
        SessionActivityStore,
    )
    from fast_agent.ui.live.sheet_host import ElicitationInteractiveSheet
    from fast_agent.ui.live.stream_session import StreamSession
    from tests.unit.fast_agent.ui.live.test_stream_renderer import RecordingStream, VirtualVT

    screen = VirtualVT(cols=100, rows=30)
    session = StreamSession(
        SessionActivityStore(), cols=100, rows=30, output_stream=RecordingStream(screen)
    )
    request = ElicitationSheetRequest(
        request_id="r",
        server_name="local",
        agent_name="agent",
        message="Details",
        fields=[
            ElicitationFieldSpec("name", "Name", "string", default="Jane"),
            ElicitationFieldSpec("save", "Save", "boolean"),
        ],
    )
    async with asyncio.timeout(4):
        task = asyncio.create_task(session.run_sheet(ElicitationInteractiveSheet(request)))
        await asyncio.sleep(0)
        await session.handle_event(KeyEvent("left"))
        assert screen.cursor_visible
        assert screen.lines[screen.row][: screen.col].endswith("Jan")
        await session.handle_event(KeyEvent("tab"))
        assert not screen.cursor_visible
        await session.handle_event(KeyEvent("escape"))
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "keys",
    [
        b"\x1bc\x1ba\x07\x1bOS\x12\x0f",
        b"\x1b[99;3u\x1b[97;67u\x1b[103;5u\x1b[14~\x1b[114;5u\x1b[111;5u",
        b"\x1b[27;3;99~\x1b[27;3;97~\x1b[27;5;103~\x1bOS\x1b[27;5;114~\x1b[27;5;111~",
    ],
    ids=["traditional", "csi_u", "modify_other_keys"],
)
async def test_model_shortcuts_reach_the_sheet_as_discrete_keys(keys: bytes) -> None:
    with _keyboard() as (master, _, _):
        events: list[str] = []

        class ModelKeys(TextSheet):
            def handle(self, event: InputEvent) -> SheetStep[str]:
                assert isinstance(event, KeyEvent)
                if event.name == "enter":
                    return SheetStep(done=True, result=" ".join(events))
                events.append(event.name)
                return SheetStep()

        async with asyncio.timeout(4):
            task = asyncio.create_task(run_standalone_sheet(ModelKeys("Model")))
            await asyncio.sleep(0)
            os.write(master, keys + b"\r")
            assert await task == "alt_c alt_a ctrl_g f4 ctrl_r ctrl_o"


@pytest.mark.asyncio
async def test_fullscreen_fallback_edits_and_returns_after_resize() -> None:
    from textual import events

    from fast_agent.ui.live.sheets import StandaloneSheetApp

    app = StandaloneSheetApp(TextSheet("Reference"))
    async with app.run_test(size=(100, 25)) as pilot:
        await pilot.press("a", "b")
        app.picker.post_message(events.Paste('<hc from="worker">status</hc>'))
        await pilot.press("enter")
        await pilot.resize_terminal(52, 13)
        await pilot.press("left", "c", "enter")
    assert app.return_value == "acb"


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_kind", ["submit", "cancel", "error"])
async def test_fullscreen_driver_restores_task_factory_and_ownership(
    monkeypatch: pytest.MonkeyPatch, exit_kind: str
) -> None:
    from functools import partial

    from fast_agent.ui.live.sheets import StandaloneSheetApp, run_sheet_app
    from fast_agent.ui.terminal_streams import live_stdin_owned

    loop = asyncio.get_running_loop()
    factory = loop.get_task_factory()
    ready = asyncio.Event()

    class PromptApp(StandaloneSheetApp[str]):
        def on_ready(self) -> None:
            ready.set()

    app = PromptApp(TextSheet("Name"))
    monkeypatch.setattr(app, "run_async", partial(app.run_async, headless=True))
    async with asyncio.timeout(4):
        task = asyncio.create_task(run_sheet_app(app))
        await ready.wait()
        assert live_stdin_owned()
        if exit_kind == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif exit_kind == "error":
            app.exit(return_code=7)
            with pytest.raises(RuntimeError, match="internal error"):
                await task
        else:
            app.host.finish("Jane")
            assert await task == "Jane"
        await app.host.aclose()
        if exit_kind == "error":
            assert app.return_code == 7
    assert loop.get_task_factory() is factory
    assert not live_stdin_owned()
