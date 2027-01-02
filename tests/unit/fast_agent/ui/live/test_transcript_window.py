"""Viewport contracts for budgeted fullscreen transcript history."""

import pytest

from fast_agent.ui.live.model import SandboxChildCall, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.widgets import (
    AssistantProseWidget,
    SandboxCellWidget,
    SandboxChildWidget,
    TranscriptTurnContainer,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp

pytestmark = pytest.mark.asyncio


def _turn(reducer: ActivityReducer, tag: str, *, calls: int = 0, lines: int = 20) -> None:
    reducer.begin_turn(f"Prompt {tag}")
    if calls:
        cell = reducer.start_sandbox_cell(tag, code="print(1)")
        reducer.finish_sandbox_cell(tag, result_text="ok")
        cell.calls = [
            SandboxChildCall(f"{tag}-{i}", "read", state="completed", full_result="ok")
            for i in range(calls)
        ]
    reducer.append_prose("\n".join(f"Answer {tag} line {i}" for i in range(lines)))
    reducer.end_turn()


def _row(app: WorkbenchApp, text: str) -> int:
    lines = [strip.text for strip in app.screen._compositor.render_strips()]
    for y, line in enumerate(lines):
        if text in line:
            return y
    pytest.fail(f"{text!r} not visible:\n" + "\n".join(lines))


@pytest.mark.parametrize("switch", [False, True])
async def test_resume_paints_the_latest_answer_before_backfilling_older_turns(switch: bool) -> None:
    reducer = ActivityReducer(SessionActivityStore())
    frames: list[tuple[int, int]] = []

    def load_history() -> None:
        reducer.clear_transcript()
        for i in range(20):
            _turn(reducer, str(i), lines=8)

    class PaintProbe(WorkbenchApp):
        def on_mount(self) -> None:
            def observe(_: object) -> None:
                for y, strip in enumerate(self.screen._compositor.render_strips()):
                    if "Answer 19 line 7" in strip.text:
                        frames.append((len(self.query(TranscriptTurnContainer)), y))
                        break

            self.screen.screen_layout_refresh_signal.subscribe(self, observe, immediate=True)

    if not switch:
        load_history()
    else:
        _turn(reducer, "old", lines=80)
    app = PaintProbe(store=reducer.store, reducer=reducer)
    async with app.run_test(size=(90, 26)) as pilot:
        if switch:
            app.action_scroll_transcript_top()
            await pilot.pause()
            load_history()
        await pilot.pause()
        assert frames and frames[0][0] < 20
        assert frames[-1] == (20, frames[0][1])
        assert [w.turn for w in app.query(TranscriptTurnContainer)] == reducer.store.turns


async def test_stream_sync_before_repaint_does_not_undo_a_scroll() -> None:
    reducer = ActivityReducer(SessionActivityStore())
    _turn(reducer, "reading", lines=100)
    reducer.begin_turn("current")
    reducer.append_prose("Streaming")
    app = WorkbenchApp(store=reducer.store, reducer=reducer)
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        app.action_scroll_transcript_lines(-35)
        await pilot.pause()
        before = _row(app, "Answer reading line 50")

        app.action_scroll_transcript_lines(-3)
        # A streaming update can arrive before the new scroll position paints.
        reducer.append_prose(" more")
        app.sync_from_store()
        await pilot.pause()
        assert _row(app, "Answer reading line 50") == before + 3


async def test_batched_oversized_tail_does_not_displace_reader() -> None:
    reducer = ActivityReducer(SessionActivityStore())
    for tag in ("reading", "middle", "recent"):
        _turn(reducer, tag)
    app = WorkbenchApp(store=reducer.store, reducer=reducer)
    app._dom_window_nodes = 24
    async with app.run_test(size=(90, 26)) as pilot:
        app.action_scroll_transcript_top()
        await pilot.pause()
        before = _row(app, "Answer reading line 4")

        # No intervening frame: the intermediate turn was never mounted, and
        # the final turn's code blocks alone exceed the page budget.
        _turn(reducer, "intermediate")
        reducer.begin_turn("Show examples")
        reducer.append_prose("Example\n```python\nprint(1)\n```\n" * 12 + "Latest answer")
        reducer.end_turn()
        await pilot.pause()
        assert _row(app, "Answer reading line 4") == before

        await pilot.press("end")
        await pilot.pause()
        _row(app, "Latest answer")


async def test_detailed_opens_visible_tools_without_building_all_folded_history() -> None:
    reducer = ActivityReducer(SessionActivityStore())
    for i in range(6):
        _turn(reducer, str(i), calls=32)
    _turn(reducer, "followup", lines=1)
    app = WorkbenchApp(store=reducer.store, reducer=reducer)
    # Fits all six folded turns but not even one full Detailed call tree.
    app._dom_window_nodes = 80
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()
        _row(app, "Answer 5 line 19")
        assert not app.query(SandboxChildWidget)

        await pilot.press("shift+f3")
        await pilot.pause()
        assert app.disclosure == "detail"
        _row(app, "Answer 5 line 19")
        cells = list(app.query(SandboxCellWidget))
        assert len(cells[-1].query(SandboxChildWidget)) == 32
        assert len(app.query(SandboxChildWidget)) <= 2 * 32
        assert len(cells) == 6
        assert not cells[0].query(SandboxChildWidget)
        cells[0].toggle_expanded()
        await pilot.pause()
        app.sync_from_store()
        await pilot.pause()
        assert len(cells[0].query(SandboxChildWidget)) == 32
        assert not cells[1].query(SandboxChildWidget)
        cells[0].fold()
        await pilot.pause()
        assert not cells[0].query(SandboxChildWidget)


@pytest.mark.parametrize("change", ["live", "prepend"])
async def test_detailed_keeps_an_open_child_when_the_page_grows(change: str) -> None:
    reducer = ActivityReducer(SessionActivityStore())
    for i in range(5):
        _turn(reducer, str(i), calls=32)
    if change == "live":
        reducer.begin_turn("Working")
    app = WorkbenchApp(store=reducer.store, reducer=reducer)
    app._dom_window_turns = 3
    app._dom_window_nodes = 130
    app.disclosure = "detail"
    async with app.run_test(size=(90, 26)) as pilot:
        app.action_scroll_transcript_top()
        await pilot.pause()
        child = app.query_one(SandboxChildWidget)
        child.focus()
        await pilot.press("enter")
        await pilot.pause()
        assert child.expanded and app.focused is child
        scroll = app.query_one("#transcript-scroll")
        scroll.scroll_to(
            y=scroll.scroll_y + child.region.y - scroll.content_region.y, animate=False
        )
        await pilot.pause()
        before = child.region.y

        # The parent opened automatically in Detailed, but this result was
        # opened explicitly. Neither end of the transcript can take it away.
        if change == "prepend":
            app.action_load_earlier_turns()
        else:
            cell = reducer.start_sandbox_cell("new", code="print(42)")
            reducer.finish_sandbox_cell("new", result_text="ok")
            cell.calls = [
                SandboxChildCall(f"new-{i}", "read", state="completed", full_result="ok")
                for i in range(32)
            ]
        await pilot.pause()
        assert child.is_attached and child.expanded and app.focused is child
        assert app.screen.can_view_partial(child)
        assert child.region.y == before


@pytest.mark.parametrize("via", ["keys", "scrollbar"])
async def test_clean_does_not_prepend_history_under_a_reader_in_detailed(via: str) -> None:
    reducer = ActivityReducer(SessionActivityStore())
    for i in range(4):
        _turn(reducer, str(i), calls=16)
    _turn(reducer, "reading")
    _turn(reducer, "latest")
    app = WorkbenchApp(store=reducer.store, reducer=reducer)
    app.disclosure = "detail"
    app._dom_window_nodes = 48
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        # Read the penultimate answer, regardless of how much history fit
        # above it. Earlier scripts will shrink by more than a screen.
        reading = list(app.query(AssistantProseWidget))[-2]
        scroll = app.query_one("#transcript-scroll")
        delta = reading.region.y - scroll.content_region.y + 2
        if via == "keys":
            app.action_scroll_transcript_lines(delta)
        else:
            scroll.scroll_to(y=scroll.scroll_y + delta, animate=False)
        await pilot.pause()
        before = _row(app, "Answer reading line 4")

        await pilot.press("f3")
        await pilot.pause()
        assert app.disclosure == "none"
        assert _row(app, "Answer reading line 4") == before
        await pilot.press("shift+f3")
        assert _row(app, "Answer reading line 4") == before


@pytest.mark.parametrize("sync_during_prepend", [False, True])
async def test_prepend_keeps_the_prompt_in_place_and_does_not_raise_the_live_limit(
    sync_during_prepend: bool,
) -> None:
    reducer = ActivityReducer(SessionActivityStore())
    for i in range(7):
        _turn(reducer, str(i), calls=10)
    app = WorkbenchApp(store=reducer.store, reducer=reducer)
    app._dom_window_turns = 3
    app.disclosure = "detail"
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        app.action_scroll_transcript_top()
        await pilot.pause()
        before = _row(app, "Prompt 4")
        if sync_during_prepend:
            scroll = app.query_one("#transcript-scroll")
            synced = False

            def on_layout(_: object) -> None:
                nonlocal synced
                if not synced and scroll.scroll_y > 0:
                    synced = True
                    app.sync_from_store()

            # Interrupt after the first position correction, before its repaint.
            app.screen.screen_layout_refresh_signal.subscribe(app, on_layout, immediate=True)
            app.action_load_earlier_turns()
            await pilot.pause()
            assert synced
        else:
            await pilot.click("#earlier-turns-banner")
        await pilot.pause()
        assert len(app.query(TranscriptTurnContainer)) == 7
        assert _row(app, "Prompt 4") == before

        await pilot.press("end")
        await pilot.pause()
        _row(app, "Answer 6 line 19")
        assert len(app.query(TranscriptTurnContainer)) == 3


@pytest.mark.parametrize("via", ["end", "scroll", "scrollbar"])
async def test_scrollback_stays_bounded_and_returns_live_without_another_update(via: str) -> None:
    reducer = ActivityReducer(SessionActivityStore())
    for tag in ("reading", "middle", "recent"):
        _turn(reducer, tag)
    app = WorkbenchApp(store=reducer.store, reducer=reducer)
    app._dom_window_turns = 3
    async with app.run_test(size=(90, 26)) as pilot:
        app.action_scroll_transcript_top()
        await pilot.pause()
        before = _row(app, "Answer reading line 4")

        peak = 0
        for i in range(12):
            _turn(reducer, str(i))
            await pilot.pause()
            peak = max(peak, len(app.query(TranscriptTurnContainer)))
        assert _row(app, "Answer reading line 4") == before
        assert peak == 3
        assert app.query_one("#live-badge").display

        if via == "end":
            await pilot.press("end")
        elif via == "scroll":
            app.action_scroll_transcript_lines(1_000)
        else:
            scroll = app.query_one("#transcript-scroll")
            scroll.scroll_to(y=scroll.max_scroll_y, animate=False)
        await pilot.pause()
        _row(app, "Answer 11 line 19")
        assert not app.query_one("#live-badge").display
        assert len(app.query(TranscriptTurnContainer)) <= 3
