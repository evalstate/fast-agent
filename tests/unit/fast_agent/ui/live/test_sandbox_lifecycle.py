"""Behavioral regression tests for SandboxCellWidget body lifecycle."""

from __future__ import annotations

import gc
import weakref

import pytest

from fast_agent.ui.live.model import SandboxCellItem, SessionActivityStore, TurnRecord
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.widgets import SandboxCellWidget, SandboxStdoutWidget
from fast_agent.ui.live.workbench_app import WorkbenchApp


def _body_widget_refs(cell: SandboxCellWidget) -> tuple[weakref.ref[object], weakref.ref[object]]:
    """Collect weakrefs via direct child lookup so Textual query caches don't pin them."""
    return (
        weakref.ref(cell.get_child_by_id("sbx-code")),
        weakref.ref(cell.get_child_by_id("sbx-result")),
    )


@pytest.mark.asyncio
async def test_executing_collapsed_cell_tick_after_set_disclosure_calm() -> None:
    """Ticking right after expanding a collapsed executing cell must not raise NoMatches."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("Run check")
    reducer.start_sandbox_cell("sbx-1", code="await fetch()")
    reducer.start_sandbox_child_call("call-1", "fetch", {"id": 1}, server_name="docs")

    app = WorkbenchApp(store=store, reducer=reducer)
    app.disclosure = "minimal"
    async with app.run_test(size=(100, 32)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        assert cell.is_mounted
        assert len(cell.children) == 1

        # Expand to calm and tick synchronously before mount messages settle.
        app.set_disclosure("calm")
        app._on_tick()
        await pilot.pause()

        assert cell.query_one("#sbx-stdout-lbl") is not None


@pytest.mark.asyncio
async def test_detail_fold_then_immediate_toggle_stdout_reveals_stdout() -> None:
    """Folding a tall detail cell then toggling stdout before yielding must reveal stdout."""
    item = SandboxCellItem(
        item_id="cell-long",
        turn_id="t1",
        cell_number=1,
        state="completed",
        code="\n".join(f"line_{i} = {i}" for i in range(50)),
        stdout_text="\n".join(f"stdout line {i}" for i in range(90)),
    )
    store = SessionActivityStore()
    store.turns = [TurnRecord(turn_id="t1", turn_number=1, items=[item])]

    app = WorkbenchApp(store=store)
    app.disclosure = "detail"
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        scroll = app.query_one("#transcript-scroll")
        cell.focus()
        scroll.scroll_home(animate=False)
        await pilot.pause()
        assert scroll.scroll_y == 0
        assert not app.screen.can_view_entire(cell.query_one("#sbx-stdout-lbl"))

        # Fold and immediately reopen stdout before yielding to the event loop.
        cell.fold()
        cell.toggle_stdout()
        await pilot.pause()
        await pilot.pause()

        stdout = cell.query_one(SandboxStdoutWidget)
        assert stdout.body.display
        assert scroll.scroll_y > 0
        assert app.screen.can_view_entire(stdout.label)
        assert app.screen.can_view_partial(stdout.body)


@pytest.mark.asyncio
async def test_folding_body_releases_code_and_result_widgets_for_gc() -> None:
    """Folding a cell body must let old code/result widgets be GC'd while cell stays mounted."""
    item = SandboxCellItem(
        item_id="cell-gc",
        turn_id="t1",
        cell_number=1,
        state="completed",
        code="x = 42\nprint(x)",
        stdout_text="42",
        return_text="42",
    )
    store = SessionActivityStore()
    store.turns = [TurnRecord(turn_id="t1", turn_number=1, items=[item])]

    app = WorkbenchApp(store=store)
    app.disclosure = "detail"
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        code_ref, result_ref = _body_widget_refs(cell)
        assert code_ref() is not None
        assert result_ref() is not None

        cell.fold()
        await pilot.pause()
        await pilot.pause()
        gc.collect()

        assert cell.is_mounted and cell.is_attached
        assert cell.get_child_by_id("sbx-header") is not None
        assert len(cell.children) == 1
        assert code_ref() is None
        assert result_ref() is None
