"""Typed tool search chrome never becomes part of the selectable PTC result."""

from dataclasses import replace

import pytest
from rich.cells import cell_len

from fast_agent.ptc.search import ToolSearchSourceResult
from fast_agent.ui.live.model import (
    SandboxCellItem,
    SandboxChildBatch,
    SandboxChildCall,
    SessionActivityStore,
    ToolSearchSummary,
    TurnRecord,
)
from fast_agent.ui.live.search_display import search_heading, search_sources
from fast_agent.ui.live.styles import resolve_glyph_set
from fast_agent.ui.live.widgets import (
    ChromeStatic,
    PayloadStatic,
    SandboxCellWidget,
    SandboxChildWidget,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp

_SEARCH = ToolSearchSummary(
    query="find pages",
    server="docs",
    status="2 of 7 matches",
    top_match="docs__find_pages",
    already_shown=1,
    sources=(ToolSearchSourceResult("docs", 2, 7, "docs__find_pages"),),
)
_RAW = "# search_tools: showing 2 of 7 matches\nasync def docs__find_pages(q: str): ..."


@pytest.mark.parametrize(
    ("query", "server", "status", "target"),
    [
        ("", "", "3 sources", "tool search · browse sources"),
        ("", "repo", "9 functions", "@repo"),
        ("missing", "", "no matches", "missing"),
        ("find", "bogus", "unknown server", "@bogus"),
    ],
)
def test_browsing_and_misses_have_no_match_rows(
    query: str, server: str, status: str, target: str
) -> None:
    search = ToolSearchSummary(query, server, status, None, 0, ())
    heading = search_heading(search, cols=72).plain
    assert target in heading and status in heading
    assert "already shown" not in heading
    assert not search_sources(search, cols=72)


def test_search_chrome_preserves_outcome_and_bounds_sources() -> None:
    sources = tuple(ToolSearchSourceResult(f"s{i}", 1, 2, f"s{i}__lookup") for i in range(7))
    search = replace(_SEARCH, query="検索" * 80, sources=sources, status="7 of 14 matches")
    heading = search_heading(search, cols=68, no_color=True)
    assert "検索" in heading.plain and "@docs" in heading.plain
    assert "7 of 14 matches · 1 already shown" in heading.plain
    assert heading.cell_len <= 68
    assert "7 of 14 matches · 1 prior" in search_heading(search, cols=42).plain
    rows = search_sources(search, cols=36, no_color=True)
    assert len(rows) == 5
    assert rows[0].plain == f"s0 · 1 of 2 matches {resolve_glyph_set().arrow_right} lookup"
    assert rows[-1].plain == "3 more sources"
    assert all(row.cell_len <= 36 for row in rows)
    fallback = search_sources(replace(_SEARCH, sources=()), cols=36)
    assert len(fallback) == 1 and fallback[0].plain.endswith("docs__find_pages")


@pytest.mark.asyncio
async def test_search_chrome_follows_cell_disclosure_but_payload_opens_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copied: list[str] = []
    monkeypatch.setattr(
        "fast_agent.ui.live.workbench_app.copy_text_pure", lambda s: copied.append(s) or True
    )
    call = SandboxChildCall(
        "search",
        "search_tools",
        state="completed",
        result_summary=_RAW.splitlines()[0],
        full_result=_RAW,
        search=_SEARCH,
    )
    sibling = SandboxChildCall("fetch", "fetch", state="completed", full_result="page")
    item = SandboxCellItem(
        item_id="sandbox",
        turn_id="t1",
        cell_number=1,
        state="completed",
        calls=[call, sibling],
        batches=[SandboxChildBatch(0, [call]), SandboxChildBatch(1, [sibling])],
    )
    store = SessionActivityStore()
    store.turns = [TurnRecord(turn_id="t1", turn_number=1, agent_name="dev", items=[item])]
    app = WorkbenchApp(store=store)
    app.disclosure = "calm"
    async with app.run_test(size=(96, 32)) as pilot:
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        calm = str(cell.query_one("#sbx-calls", ChromeStatic).render())
        assert len(calm.splitlines()) == 2
        assert "find pages" in calm and "2 of 7 matches" in calm
        assert "# search_tools:" not in calm and "find_pages" not in calm
        cell.focus()
        await pilot.press("right")
        first, second = cell.query(SandboxChildWidget)
        header = first.query_one(ChromeStatic)
        label, source = str(header.render()).splitlines()
        assert "#1 tool search" in label and "find pages" in label and "@docs" in label
        assert "1 already shown" in label and "# search_tools:" not in label
        assert "docs · 2 of 7 matches" in source and source.endswith(" find_pages")
        assert header.size.height == 2 and not header.ALLOW_SELECT
        assert not first.query(PayloadStatic) and not first.expanded
        await pilot.click(header, offset=(6, 1))
        await pilot.pause()
        assert app.focused is first and first.expanded and not second.expanded
        body = first.query_one(PayloadStatic)
        assert body.display and str(body.render()) == _RAW
        await pilot.press("c", "down", "enter")
        assert copied == [_RAW]
        assert app.focused is second and first.expanded and second.expanded

        # Search metadata can change independently of the retained text.
        call.search = replace(_SEARCH, query="資料" * 100, already_shown=0)
        app.sync_from_store()
        await pilot.pause()
        assert "資料" in str(header.render()) and "already shown" not in str(header.render())
        await pilot.resize_terminal(56, 32)
        await pilot.pause()
        lines = str(header.render()).splitlines()
        assert "2 of 7 matches" in lines[0]
        assert all(cell_len(line) <= header.size.width for line in lines)
        assert str(body.render()) == _RAW and second.expanded

        # An untyped result with identical raw text still uses the generic summary.
        call.search = None
        first.toggle_expanded()
        app.sync_from_store()
        await pilot.pause()
        assert "# search_tools:" in str(header.render())
        assert header.size.height == 1 and second.expanded
