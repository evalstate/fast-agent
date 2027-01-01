"""View-mode contracts across the fullscreen UI and the stream terminal."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from textual.containers import VerticalScroll

from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.widgets import MinimalRollupWidget, ToolRowWidget
from fast_agent.ui.live.workbench_app import WorkbenchApp

from .test_stream_renderer import RecordingStream, VirtualVT

if TYPE_CHECKING:
    from textual.pilot import Pilot

_FORWARD = ("Compact", "Standard", "Detailed", "Clean")
_BACKWARD = ("Detailed", "Standard", "Compact", "Clean")


def _screen(app: WorkbenchApp) -> str:
    """Read the composited viewport, excluding mounted but clipped/hidden text."""
    return "\n".join(strip.text for strip in app.screen._compositor.render_strips())


async def _keys(pilot: Pilot, *keys: str) -> None:
    await pilot.press(*keys)
    await pilot.pause()


def _tool_turn(reducer: ActivityReducer, tag: str) -> None:
    reducer.begin_turn(f"Prompt {tag}")
    reducer.start_tool_call("inspect", {"query": tag}, tool_use_id=tag, server_name="sample")
    reducer.finish_tool_call(tag, result_text=f"Payload {tag}")
    reducer.append_prose(f"Answer {tag}")
    reducer.end_turn()


def _sandbox_turn(
    reducer: ActivityReducer, tag: str, *, paragraphs: int = 0, tool_name: str | None = None
) -> None:
    reducer.begin_turn(f"Prompt {tag}")
    if tool_name:
        reducer.start_tool_call(tool_name, tool_use_id=f"tool-{tag}", server_name="sample")
        reducer.finish_tool_call(f"tool-{tag}", result_text=f"Payload {tag}")
    reducer.start_sandbox_cell(tag, code=f"print('Script {tag}')")
    reducer.finish_sandbox_cell(
        tag,
        result_text=(
            f"Script completed in 0.1s (0 calls)\nOutput:\nStdout {tag}\nResult:\nReturned {tag}"
        ),
    )
    lines = [f"Answer {tag}"]
    lines.extend(f"Paragraph {tag} {i} follows." for i in range(paragraphs))
    lines.append(f"End {tag}")
    reducer.append_prose("\n\n".join(lines))


@pytest.mark.asyncio
async def test_fitting_tool_turn_bidirectional_cycle() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    _tool_turn(reducer, "short")
    app = WorkbenchApp(store=store, reducer=reducer)

    async with app.run_test(size=(100, 26)) as pilot:
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        await pilot.pause()
        assert "Answer short" in _screen(app) and "1 tool" not in _screen(app)
        composer = app.focused

        for key, modes in (("f3", _FORWARD), ("shift+f3", _BACKWARD)):
            for mode in modes:
                await _keys(pilot, key)
                frame = _screen(app)
                assert f"View Mode: {mode}" in frame
                assert "Prompt short" in frame and "Answer short" in frame
                assert "sample.inspect" in frame
                assert ("Payload short" in frame) == (mode == "Detailed")
                assert ("1 tool" in frame) == (mode != "Clean")
                assert scroll.max_scroll_y == 0
                assert app.focused is composer


@pytest.mark.asyncio
async def test_multi_turn_cycle_at_live_middle_and_top() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for tag in ("first", "middle", "latest"):
        # Keep the active card visible at the live end while sealed history
        # still provides several pages to navigate.
        _sandbox_turn(reducer, tag, paragraphs=5 if tag == "latest" else 14)
        if tag != "latest":
            reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)
    async with app.run_test(size=(100, 28)) as pilot:
        scroll = app.query_one("#transcript-scroll", VerticalScroll)
        for position in ("ctrl+end", "pageup", "ctrl+home"):
            await _keys(pilot, position)
            for key, modes in (("f3", _FORWARD), ("shift+f3", _BACKWARD)):
                for mode in modes:
                    await _keys(pilot, key)
                    frame = _screen(app)
                    assert f"View Mode: {mode}" in frame
                    assert scroll.max_scroll_y > 0
                    show_code = mode in ("Standard", "Detailed")
                    if position == "ctrl+end":
                        assert scroll.scroll_y == scroll.max_scroll_y
                        assert "End latest" in frame and "Prompt latest" in frame
                        assert ("Script latest" in frame) == show_code
                        assert ("Stdout latest" in frame) == (mode == "Detailed")
                    elif position == "pageup":
                        # Switching modes need not preserve an exact screen row as
                        # preceding cards grow, but it must not jump to the ends.
                        assert 0 < scroll.scroll_y < scroll.max_scroll_y
                        assert "Paragraph middle" in frame
                    else:
                        assert scroll.scroll_y == 0 and "Prompt first" in frame
                        assert "Answer first" in frame
                        assert ("Script first" in frame) == show_code
                        assert ("Stdout first" in frame) == (mode == "Detailed")
                        assert "Returned first" in frame


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [50, 160])
async def test_offscreen_tool_headers_reflow_after_view_cycle(width: int) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    name_tail = "abcdefghij" * 12
    first_title = "sample.probe_0_"
    for index in range(5):
        tag = f"probe_{index}"
        _sandbox_turn(reducer, tag, paragraphs=15, tool_name=f"{tag}_{name_tail}")
        reducer.end_turn()

    app = WorkbenchApp(store=store, reducer=reducer)

    async def shown_title(pilot: Pilot) -> str:
        # _keys flushes layout; also drain Resize/Show events that layout may have queued.
        await pilot.pause()
        # Keep the actual rendered truncation marker but ignore scrollbar cells.
        frame = _screen(app)
        assert first_title in frame
        return first_title + frame.partition(first_title)[2].split()[0]

    async with app.run_test(size=(width, 26)) as pilot:
        await _keys(pilot, "f3", "f3", "pageup", "pagedown", "ctrl+home")
        before = await shown_title(pilot)
        if width == 50:
            assert before.endswith(("…", "..."))
        else:
            assert before == first_title + name_tail

        await _keys(pilot, "ctrl+end", "up")
        assert first_title not in _screen(app)
        await _keys(pilot, "shift+f3", "f3", "ctrl+home")
        assert await shown_title(pilot) == before


@pytest.mark.asyncio
async def test_sealed_manual_expansion_between_compact_and_clean() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    _tool_turn(reducer, "retained")
    app = WorkbenchApp(store=store, reducer=reducer)

    async with app.run_test(size=(100, 26)) as pilot:
        await _keys(pilot, "f3", "shift+up", "up")
        assert isinstance(app.focused, MinimalRollupWidget)
        await _keys(pilot, "enter", "down", "right")
        card = app.query_one(ToolRowWidget)
        assert app.focused is card
        assert "Payload retained" in _screen(app)
        assert "1 tool" in _screen(app)

        for key, receipt_visible in (("shift+f3", False), ("f3", True)):
            await _keys(pilot, key)
            frame = _screen(app)
            assert app.focused is card
            assert "Payload retained" in frame
            assert "Answer retained" in frame
            assert ("1 tool" in frame) == receipt_visible

        # The focused card remains interactive, rather than only appearing open.
        await _keys(pilot, "left")
        assert "Payload retained" not in _screen(app)


@pytest.mark.asyncio
async def test_explicit_fold_survives_resize_and_repeated_view_keys() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    _tool_turn(reducer, "folded")
    app = WorkbenchApp(store=store, reducer=reducer)

    async with app.run_test(size=(100, 26)) as pilot:
        await _keys(pilot, "f3", "f3", "shift+up", "up", "right")
        card = app.query_one(ToolRowWidget)
        assert app.focused is card and "Payload folded" in _screen(app)
        await _keys(pilot, "f3")
        assert app.focused is card and "Payload folded" in _screen(app)
        await _keys(pilot, "left")
        assert "Payload folded" not in _screen(app)

        await pilot.resize_terminal(44, 18)
        await _keys(pilot, *("f3",) * 8, *("shift+f3",) * 9)
        frame = _screen(app)
        assert app.size.width == 44
        assert "View Mode: Standard" in frame
        assert "Prompt folded" in frame and "Answer folded" in frame
        assert "Payload folded" not in frame
        assert "sample.inspect" in frame

        await _keys(pilot, "f3")
        assert "View Mode: Detailed" in _screen(app)
        assert "Payload folded" not in _screen(app)

        # A manual fold overrides the automatic Detailed preview but isn't permanent.
        if app.focused is not card:
            await _keys(pilot, "shift+up", "up")
        assert app.focused is card
        await _keys(pilot, "right")
        assert "Payload folded" in _screen(app)


@pytest.mark.asyncio
async def test_stream_cycle_redraws_live_script_without_rewriting_scrollback() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    _sandbox_turn(reducer, "sealed")
    reducer.end_turn()
    reducer.begin_turn("Prompt active")
    reducer.start_sandbox_cell("active", code="print('Script active')")

    terminal = VirtualVT(cols=100, rows=28)
    output = RecordingStream(terminal)
    input_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    session = StreamSession(
        store,
        output_stream=output,
        input_queue=input_queue,
        prompt_mark_fn=lambda _mark: None,
        cols=100,
        rows=28,
    )

    async def current_frame(marker: str) -> str:
        # Wait for the emulated terminal to receive the new visible mode, not for
        # a timing guess or an internal flag that might change before the redraw.
        async with asyncio.timeout(3):
            while marker not in (frame := "\n".join(terminal.non_empty_lines())):
                await asyncio.sleep(0.005)
        return frame

    running = asyncio.create_task(session.run())
    try:
        initial = await current_frame("Prompt active")
        committed, _, _ = initial.partition("Prompt active")
        assert "Answer sealed" in committed and "Returned sealed" in committed

        # xterm F3 and both xterm/Kitty encodings of Shift+F3.
        key_sequences = (b"\x1bOR",) * 4 + (b"\x1b[1;2R", b"\x1b[13;2~") * 2
        for key, mode in zip(key_sequences, _FORWARD + _BACKWARD, strict=True):
            await input_queue.put(key)
            frame = await current_frame(f"View Mode: {mode}")
            assert frame.startswith(committed)
            assert frame.count("Answer sealed") == 1
            assert "Prompt active" in frame
            assert ("Script active" in frame) == (mode in ("Standard", "Detailed"))
            assert "Script sealed" not in frame and "Stdout sealed" not in frame
    finally:
        await input_queue.put(None)
        await asyncio.wait_for(running, timeout=3)
