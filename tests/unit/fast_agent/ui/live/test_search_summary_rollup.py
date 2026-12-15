"""Search summaries retain their identity next to actual calls and ordinary exploration."""

import pytest

from fast_agent.ptc.search import ToolSearchResult, ToolSearchSourceResult
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import SessionActivityStore, ToolRowItem
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import render_item_parts
from fast_agent.ui.live.rollup import render_minimal_machinery_rollup, render_step_rows


def test_search_rollup_keeps_call_order_and_distinguishes_search_from_execution() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    cell = reducer.start_sandbox_cell("s", "run()")
    display.show_tool_search(
        {"query": "issue"},
        ToolSearchResult("async def github__get_issue(): ...", "1 of 2 matches"),
    )
    reducer.start_sandbox_child_call("fetch", "get_issue", server_name="github")
    reducer.finish_sandbox_child_call("fetch", result_text="Issue 42")
    display.show_tool_search({"query": "moon"}, ToolSearchResult("Try again", "no matches"))
    reducer.finish_sandbox_cell("s", result_text="")

    rows = render_minimal_machinery_rollup([cell], cols=72, interactive=True)
    first, execution, last = [row.plain for row in rows]
    assert "issue" in first and "1 of 2 matches" in first
    assert "github.get_issue" in execution
    assert "moon" in last and "no matches" in last
    assert "async def" not in first and "Try again" not in last


@pytest.mark.asyncio
async def test_calm_repeated_searches_fold_only_in_fullscreen() -> None:
    from fast_agent.ui.live.widgets import ChromeStatic, SandboxCellWidget
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    reducer.begin_turn("discover")
    cell = reducer.start_sandbox_cell("s", "run()")
    display.show_tool_search({"query": "alpha"}, ToolSearchResult("first", "2 matches"))
    display.show_tool_search({"query": "beta"}, ToolSearchResult("second", "no matches"))
    reducer.finish_sandbox_cell("s", result_text="")

    reducer.end_turn()
    app = WorkbenchApp(store=store)
    app.disclosure = "calm"
    async with app.run_test(size=(80, 25)) as pilot:
        await pilot.pause()
        widget = app.query_one(SandboxCellWidget)
        folded = str(widget.query_one("#sbx-calls", ChromeStatic).render())
        assert "last:" in folded and "beta" in folded
        assert folded.count("no matches") == 1 and "2 matches" not in folded
        assert "second" not in folded

    parts = render_item_parts(cell, cols=64, detail="calm", show_chevron=False)
    first, second = [p.text.plain for p in parts if "tool search" in p.text.plain]
    assert "#1" in first and "alpha" in first and "2 matches" in first
    assert "#2" in second and "beta" in second and "no matches" in second


def test_standalone_search_opens_source_breakdown_without_changing_payload() -> None:
    store = SessionActivityStore()
    display = LiveDisplay(store, ActivityReducer(store))
    result = ToolSearchResult(
        "async def docs__find(): ...",
        "1 match",
        sources=(ToolSearchSourceResult("docs", 1, 1, "docs__find"),),
    )
    display.show_tool_search({"query": "guide"}, result)
    (row,) = store.all_items()
    assert isinstance(row, ToolRowItem)
    (closed,) = render_step_rows(row, cols=52)
    assert "guide" in closed.plain and "1 match" in closed.plain
    _, source = render_step_rows(row, cols=52, open_=True)
    assert "docs" in source.plain and "find" in source.plain
    assert store.copyable_artifacts()[0].content == result.text
