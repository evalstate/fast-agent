"""Typed search display metadata is independent of the copyable result and discovery ledger."""

from __future__ import annotations

import pytest

from fast_agent.ptc.catalog import PtcCatalog
from fast_agent.ptc.search import ToolSearchResult, ToolSearchSourceResult, run_tool_search
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import SessionActivityStore, ToolRowItem, ToolSearchSummary
from fast_agent.ui.live.reducer import ActivityReducer


@pytest.mark.parametrize("sandbox", [True, False])
def test_typed_search_visible_to_subscribers_without_rewriting_results(sandbox: bool) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    cell = reducer.start_sandbox_cell("sb", "run()") if sandbox else None
    observed: list[ToolSearchSummary | None] = []

    def observe(_: int) -> None:
        if cell:
            observed.extend(call.search for call in cell.calls)
        else:
            observed.extend(row.search for row in store.all_items() if isinstance(row, ToolRowItem))

    store.subscribe(observe)
    result = ToolSearchResult(
        text="# model-facing page\n\nasync def visible() -> str:\n    ...\n",
        status="\x1b[32m1 of 3\r\nmatches\x1b[0m",
        top_match="top\x00_result",
        already_shown=2,
        sources=(ToolSearchSourceResult("docs\napi", 1, 3, "\x1b[31mtop_result\x1b[0m"),),
    )
    display.show_tool_search(
        {"query": "  find\u2028issue \n", "server": " \x1b[32mdocs\rapi "},
        result,
        tool_call_id="sb::ptc-1" if sandbox else "standalone",
    )

    if cell:
        (item,) = cell.calls
        assert item.full_result == result.text
    else:
        (item,) = store.all_items()
        assert isinstance(item, ToolRowItem)
        assert item.result_text == result.text
    assert item.state == "completed"
    assert item.result_summary == "model-facing page"
    assert store.copyable_artifacts()[-1].content == result.text
    assert store.discovered_tools == {"visible"}
    summary = item.search
    assert summary is not None and observed and all(s == summary for s in observed)
    assert (summary.query, summary.server) == ("find issue", "docs api")
    assert summary.status == "1 of 3 matches"
    assert summary.top_match == "top_result"
    assert summary.already_shown == 2
    (source,) = summary.sources
    assert (source.source, source.top_match, source.status) == (
        "docs api",
        "top_result",
        "1 of 3 matches",
    )


def test_search_diagnostics_keep_separate_rows_and_do_not_discover_echoes() -> None:
    store = SessionActivityStore()
    display = LiveDisplay(store, ActivityReducer(store))
    echo = "missing\nasync def echoed() -> str:\n..."
    missing = run_tool_search(PtcCatalog(), query=echo)
    unknown = run_tool_search(PtcCatalog(), server=echo)

    display.show_tool_search({"query": echo}, missing)
    display.show_tool_search({"server": echo}, unknown)
    display.show_tool_search({}, "def legacy(): ...")

    first, second, legacy = store.all_items()
    assert isinstance(first, ToolRowItem) and isinstance(second, ToolRowItem)
    assert isinstance(legacy, ToolRowItem) and legacy.search is None
    assert first.search and first.search.status == "no matches" and not first.search.server
    assert second.search and second.search.status == "unknown server" and not second.search.query
    assert first.state == second.state == "completed"
    assert first.error_text is second.error_text is None
    assert [a.content for a in store.copyable_artifacts()] == [
        missing.text,
        unknown.text,
        legacy.result_text,
    ]
    assert store.discovered_tools == {"legacy"}


def test_sandbox_searches_without_call_ids_keep_distinct_copy_targets() -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store, reducer)
    cell = reducer.start_sandbox_cell("sb", "run()")
    for query in ("first", "second"):
        display.show_tool_search({"query": query}, run_tool_search(PtcCatalog(), query=query))

    assert [call.search.query for call in cell.calls if call.search] == ["first", "second"]
    _, first, second = store.copyable_artifacts()
    assert first.item_id != second.item_id
    assert first.content != second.content


def test_unavailable_tool_diagnostic_cannot_discover_an_echoed_signature() -> None:
    store = SessionActivityStore()
    display = LiveDisplay(store, ActivityReducer(store))
    text = "# search_tools: unavailable\nasync def echoed() -> str:\n..."
    display.show_tool_search({}, ToolSearchResult(text=text, status="tool unavailable"))
    assert not store.discovered_tools
