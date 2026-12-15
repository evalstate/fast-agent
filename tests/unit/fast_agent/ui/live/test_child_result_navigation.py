"""Live fullscreen navigation of retained PTC tool results."""

import pytest

from fast_agent.ui.live.model import (
    SandboxCellItem,
    SandboxChildCall,
    SessionActivityStore,
    TurnRecord,
)
from fast_agent.ui.live.styles import resolve_glyph_set
from fast_agent.ui.live.widgets import (
    ChromeStatic,
    LiveComposer,
    MinimalRollupWidget,
    PayloadStatic,
    SandboxCellWidget,
    SandboxChildWidget,
    SandboxStdoutWidget,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp


def _app(*results: str) -> WorkbenchApp:
    cell = SandboxCellItem(
        item_id="sandbox",
        turn_id="t1",
        cell_number=1,
        state="completed",
        code="print('parent')",
        stdout_text="parent",
        return_text="parent result",
        calls=[
            SandboxChildCall(
                call_id=f"child-{i}",
                tool_name="fetch",
                server_name="docs",
                subject=f"docs.fetch {i + 1}",
                state="completed",
                full_result=result,
            )
            for i, result in enumerate(results)
        ],
    )
    store = SessionActivityStore()
    store.turns = [TurnRecord(turn_id="t1", turn_number=1, agent_name="dev", items=[cell])]
    return WorkbenchApp(store=store)


@pytest.mark.asyncio
async def test_child_keyboard_inspection_and_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    copied: list[str] = []
    monkeypatch.setattr(
        "fast_agent.ui.live.workbench_app.copy_text_pure", lambda s: copied.append(s) or True
    )
    large = "line\n" * 2100 + "tail"
    app = _app("first", large)
    app.disclosure = "calm"
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        assert not cell.query(SandboxChildWidget)
        cell.focus()
        await pilot.press("right")
        first, second = cell.query(SandboxChildWidget)
        assert not cell.query_one("#sbx-calls").display
        assert app.focused is cell
        assert not first.expanded and not second.expanded
        await pilot.press("right", "enter")
        assert app.focused is first
        assert not cell.has_class("nav-dimmed")
        assert str(first.query_one(PayloadStatic).render()) == "first"
        assert not second.query(PayloadStatic)
        await pilot.press("c", "down", "tab")
        assert app.focused is first
        await pilot.press("shift+tab", "space")
        assert app.focused is second
        assert first.expanded and second.expanded
        body = str(second.query_one(PayloadStatic).render())
        assert "c copy full result" in body and body.endswith("tail")
        clipped_header = str(second.query_one(ChromeStatic).render())
        assert "#2 docs.fetch 2 · c copy full result" in clipped_header
        assert len(body) < len(large)
        await pilot.press("c", "left")
        assert app.focused is second
        assert first.expanded and not second.expanded
        await pilot.press("left")
        assert app.focused is cell
        await pilot.press("c", "o", "r")
        assert copied == ["first", large, cell.item.code, "parent", "parent result"]
        assert not app.query_one(LiveComposer).text


@pytest.mark.asyncio
async def test_mouse_targets_individual_calls_and_parent() -> None:
    app = _app("", "failed", "third")
    app.disclosure = "detail"
    g = resolve_glyph_set()
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        cell.item.calls[1].state = "failed"
        cell.item.calls[1].result_summary = "failed"
        app.sync_from_store()
        await pilot.pause()
        empty, failed, third = cell.query(SandboxChildWidget)
        stdout = cell.query_one(SandboxStdoutWidget)
        assert app._list_expandable_widgets() == [cell, failed, third, stdout]
        assert not empty.focusable
        assert g.expand_closed not in str(empty.query_one(ChromeStatic).render())
        header = failed.query_one(ChromeStatic)
        text = str(header.render())
        assert "#2 docs.fetch 2" in text and g.fail in text and g.expand_closed in text
        assert "failed" in text
        await pilot.click(header)
        assert app.focused is failed
        assert "failed" not in str(header.render())
        assert g.expand_open in str(header.render())
        assert failed.expanded and not third.expanded
        await pilot.click(failed.query_one(PayloadStatic), offset=(6, 0))
        assert failed.expanded
        await pilot.click(third.query_one(ChromeStatic))
        assert app.focused is third and failed.expanded and third.expanded
        await pilot.click(header)
        assert not failed.expanded and third.expanded
        await pilot.click("#sbx-header")
        assert app.focused is cell
        assert app._list_expandable_widgets() == [cell]
        assert not cell.query(SandboxChildWidget)


@pytest.mark.asyncio
async def test_navigation_through_long_group_and_disclosure_changes() -> None:
    app = _app(*(str(i) for i in range(13)))
    async with app.run_test(size=(100, 36)) as pilot:
        await pilot.pause()
        group = app.query_one(MinimalRollupWidget)
        cell = app.query_one(SandboxCellWidget)
        assert not cell.display and not cell.query(SandboxChildWidget)
        group.focus()
        await pilot.press("right", "down", "right", "end")
        assert isinstance(app.focused, SandboxStdoutWidget)
        await pilot.press("up", "right")
        last = app.focused
        assert isinstance(last, SandboxChildWidget) and last.expanded
        assert str(last.query_one(PayloadStatic).render()) == "12"
        group.toggle_expanded()
        await pilot.pause()
        assert app.focused is group
        assert app._list_expandable_widgets() == [group]
        assert not cell.query(SandboxChildWidget)
        await pilot.press("f3", "f3")
        assert app.disclosure == "detail"
        cell.focus()
        await pilot.press("right", "space")
        assert app.focused is cell.query_one(SandboxChildWidget)
        await pilot.press("f3")
        assert app.disclosure == "minimal"
        group = app.query_one(MinimalRollupWidget)
        assert app.focused is group
        assert app._list_expandable_widgets() == [group]
        assert not cell.query(SandboxChildWidget)


@pytest.mark.asyncio
async def test_live_sync_keeps_open_sibling_and_removes_stale_targets() -> None:
    app = _app("one", "")
    app.disclosure = "detail"
    async with app.run_test(size=(96, 32)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        first, second = cell.query(SandboxChildWidget)
        first.focus()
        await pilot.press("right")
        cell.item.state = "executing"
        running = cell.item.calls[1]
        running.state = "running"
        running.progress_current = 3
        running.progress_total = 8
        running.progress_message = "Fetching"
        app.sync_from_store()
        await pilot.pause()
        assert "3/8 · Fetching" in str(second.query_one(ChromeStatic).render())
        assert app.focused is first and first.expanded
        running.state = "completed"
        running.full_result = "two"
        cell.item.calls[0].full_result = "new"
        app.sync_from_store()
        await pilot.pause()
        assert app.focused is first and first.expanded
        assert str(first.query_one(PayloadStatic).render()) == "new"
        await pilot.press("down", "right")
        assert app.focused is second and second.expanded
        cell.item.calls[1].full_result = ""
        app.sync_from_store()
        await pilot.pause()
        assert app.focused is cell and first.expanded
        assert app._list_expandable_widgets() == [cell, first]
        await pilot.press("down")
        cell.item.calls[0].full_result = ""
        app.sync_from_store()
        await pilot.pause()
        assert app.focused is cell
        assert not cell.query(SandboxChildWidget)
        assert cell.query_one("#sbx-calls").display
        assert app._list_expandable_widgets() == [cell]


@pytest.mark.asyncio
async def test_short_transcript_uses_blank_space_for_result_that_fits() -> None:
    app = _app("\n".join(f"line {i}" for i in range(13)))
    app.disclosure = "detail"
    async with app.run_test(size=(104, 31)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        cell.focus()
        await pilot.press("down", "enter")
        await pilot.pause()
        child = cell.query_one(SandboxChildWidget)
        viewport = app.query_one("#transcript-scroll").scrollable_content_region
        assert child.expanded and child.region in viewport


@pytest.mark.asyncio
@pytest.mark.parametrize("mouse", [True, False])
async def test_open_long_child_keeps_header_and_start_visible(mouse: bool) -> None:
    app = _app("hello\n" * 2100 + "tail", "   ")
    app.disclosure = "detail"
    async with app.run_test(size=(85, 29)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        first, blank = cell.query(SandboxChildWidget)
        header = first.query_one(ChromeStatic)
        if mouse:
            await pilot.click(header)
        else:
            cell.focus()
            await pilot.press("right", "enter")
        await pilot.pause()
        viewport = app.query_one("#transcript-scroll").scrollable_content_region
        assert first.expanded and header.region in viewport
        assert first.query_one(PayloadStatic).region.y < viewport.bottom
        assert "c copy full result" in str(header.render())
        assert not blank.focusable


@pytest.mark.asyncio
async def test_metadata_replay_has_no_chevrons_or_call_limit() -> None:
    app = _app("old")
    app.disclosure = "detail"
    async with app.run_test(size=(85, 29)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        cell.query_one(SandboxChildWidget).focus()
        await pilot.pause()
        cell.item.calls = [
            SandboxChildCall(call_id=str(i), tool_name="replay", state="completed")
            for i in range(13)
        ]
        app.sync_from_store()
        await pilot.pause()
        assert app.focused is cell
        assert app._list_expandable_widgets() == [cell, cell.query_one(SandboxStdoutWidget)]
        summary = cell.query_one("#sbx-calls", ChromeStatic)
        text = str(summary.render())
        assert "#13 replay" in text and "more calls" not in text
        assert resolve_glyph_set().expand_closed not in text


@pytest.mark.asyncio
async def test_same_frame_disclosure_churn_during_reverse_completions() -> None:
    app = _app("", "", "", "")
    app.disclosure = "detail"
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        for number, call in reversed(list(enumerate(cell.item.calls, 1))):
            call.full_result = f"answer {number}"
            app.sync_from_store()
            # Register, prune and remount the rows before Textual processes Mount.
            app.set_disclosure("minimal")
            app.set_disclosure("detail")
        await pilot.pause()
        rows = list(cell.query(SandboxChildWidget))
        assert [row.call.full_result for row in rows] == [f"answer {i}" for i in range(1, 5)]
        assert app._list_expandable_widgets() == [cell, *rows, cell.query_one(SandboxStdoutWidget)]
        for _ in range(3):
            rows[0].toggle_expanded()
        await pilot.pause()
        assert len(rows[0].query(PayloadStatic)) == 1
        assert str(rows[0].query_one(PayloadStatic).render()) == "answer 1"


@pytest.mark.asyncio
async def test_large_automatic_batch_is_bounded_but_all_calls_remain_inspectable() -> None:
    app = _app(*(str(i) for i in range(150)))
    app.disclosure = "detail"
    async with app.run_test(size=(90, 26)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        rows = list(cell.query(SandboxChildWidget))
        assert 0 < len(rows) < 150
        assert not any(row.query(PayloadStatic) for row in rows)
        more = cell.query_one("#sbx-calls", ChromeStatic)
        assert f"{150 - len(rows)} more calls" in str(more.render())
        assert len(app.store.copyable_artifacts()) == 153
        cell.focus()
        await pilot.press("enter")
        assert not more.display
        all_rows = list(cell.query(SandboxChildWidget))
        assert len(all_rows) == 150 and all_rows[0] is rows[0]
        last = all_rows[-1]
        last.focus()
        await pilot.press("enter")
        assert str(last.query_one(PayloadStatic).render()) == "149"
