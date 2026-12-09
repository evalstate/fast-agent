"""Contract and behavior tests for SheetFrame v2, responsive layout_frame, and SheetHost."""

from __future__ import annotations

import asyncio

import pytest
from rich.cells import cell_len
from rich.text import Text
from textual import events

from fast_agent.ui.live import sheet_host
from fast_agent.ui.live.model import ElicitationFieldSpec, ElicitationSheetRequest
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    ElicitationInteractiveSheet,
    InputEvent,
    KeyEvent,
    PasteEvent,
    SheetDetail,
    SheetFrame,
    SheetHost,
    SheetRow,
    SheetStep,
    SheetTab,
    TextEvent,
    layout_frame,
)
from fast_agent.ui.live.sheets import WorkbenchSheetWidget, textual_key_to_input_event
from fast_agent.ui.live.styles import UNICODE_GLYPHS


def _plain_lines(lines: list[tuple[Text, bool]]) -> list[str]:
    return [ln.plain.replace(CARET_SENTINEL, "") for ln, _ in lines]


def _make_detail_frame(
    *,
    num_rows: int = 8,
    cursor: int = 3,
    detail_lines: int = 20,
    scroll: int = 0,
    tabs: tuple[SheetTab, ...] = (),
    active_tab: int = 0,
    echo: str | None = None,
    status: str = "",
    hints: str = "↑↓ move · Enter select · Esc close",
) -> SheetFrame:
    rows = tuple(
        SheetRow(
            key=f"tool_{i}",
            label=f"tool_{i}",
            meta=f"Long description for tool_{i} that should truncate before trail",
            trail=f"+{100 + i * 20}",
            trail_slot="muted",
        )
        for i in range(num_rows)
    )
    detail = SheetDetail(
        title="^tool:list_repo_files",
        meta="github · 140 tok",
        lines=tuple(
            Text(f"detail line {i:02d}: async def fn_{i}(path: str) -> list[str]")
            for i in range(detail_lines)
        ),
        scroll=scroll,
    )
    return SheetFrame(
        title="tools · stage",
        summary="2 staged · +280 tok",
        rows=rows,
        cursor=cursor,
        query="repo",
        tabs=tabs,
        active_tab=active_tab,
        detail=detail,
        echo=echo,
        echo_label="→",
        status=status,
        hints=hints,
        tall=True,
    )


def test_split_pane_120_cols_divider_width_scroll_and_trail() -> None:
    frame = _make_detail_frame(num_rows=8, cursor=2, detail_lines=20, scroll=0)
    lines = layout_frame(frame, cols=120, max_rows=18, glyphs=UNICODE_GLYPHS)
    plains = _plain_lines(lines)

    assert len(plains) <= 18
    for pl in plains:
        assert cell_len(pl) <= 119, f"line exceeded cols-1: {pl!r}"

    # Split body rows must all share the exact same vertical gutter column
    split_rows = [pl for pl in plains if " │ " in pl]
    assert len(split_rows) >= 6
    gutter_cols = {cell_len(pl.split(" │ ", 1)[0]) for pl in split_rows}
    assert len(gutter_cols) == 1

    # Right-aligned row.trail must survive even when meta is long, with 1-cell breathing pad
    left_panes = [pl.split(" │ ", 1)[0] for pl in split_rows]
    assert any(lp.endswith("+140 ") for lp in left_panes)

    # Overflow indicator appears at bottom of detail pane
    right_panes = [pl.split(" │ ", 1)[1] for pl in split_rows]
    assert any("⋯ ↓" in rp and "Alt+↑↓" in rp for rp in right_panes)
    assert any("detail line 00:" in rp for rp in right_panes)

    # Scrolling down advances visible detail lines and clamping past end hides overflow indicator
    scrolled_frame = _make_detail_frame(num_rows=8, cursor=2, detail_lines=20, scroll=5)
    scrolled_plains = _plain_lines(
        layout_frame(scrolled_frame, cols=120, max_rows=18, glyphs=UNICODE_GLYPHS)
    )
    scrolled_right = [pl.split(" │ ", 1)[1] for pl in scrolled_plains if " │ " in pl]
    assert any("detail line 05:" in rp for rp in scrolled_right)
    assert not any("detail line 00:" in rp for rp in scrolled_right)

    end_frame = _make_detail_frame(num_rows=8, cursor=2, detail_lines=20, scroll=999)
    end_plains = _plain_lines(layout_frame(end_frame, cols=120, max_rows=18, glyphs=UNICODE_GLYPHS))
    end_right = [pl.split(" │ ", 1)[1] for pl in end_plains if " │ " in pl]
    assert any("detail line 19:" in rp for rp in end_right)
    assert not any("Alt+↑↓" in rp for rp in end_right)


def test_narrow_72_col_stacked_drawer_and_40_col_resilience() -> None:
    frame = _make_detail_frame(num_rows=10, cursor=5, detail_lines=16, scroll=0)

    # 72 cols: stacked drawer, no split divider, cursor ±1 visible, drawer rule & overflow present
    lines_72 = layout_frame(frame, cols=72, max_rows=18, glyphs=UNICODE_GLYPHS)
    plains_72 = _plain_lines(lines_72)
    assert len(plains_72) <= 18
    for pl in plains_72:
        assert cell_len(pl) <= 71, f"72-col line overflow: {pl!r}"
        assert " │ " not in pl

    joined_72 = "\n".join(plains_72)
    # Cursor (tool_5) and neighbours (tool_4, tool_6) remain visible
    assert "tool_4" in joined_72
    assert "tool_5" in joined_72
    assert "tool_6" in joined_72
    # Compact drawer rule with title and meta
    assert any("── ^tool:list_repo_files ── github · 140 tok" in pl for pl in plains_72)
    # Detail content + overflow indicator
    assert "detail line 00:" in joined_72
    assert "⋯ ↓" in joined_72

    # 40 cols: ultra-narrow resilience with tabs, echo, detail, status, hints
    narrow_frame = _make_detail_frame(
        num_rows=6,
        cursor=2,
        detail_lines=10,
        tabs=tuple(SheetTab(label=f"tab{i}", badge=str(i)) for i in range(6)),
        active_tab=3,
        echo="/tools stage ^tool:very_long_tool_name_one ^tool:very_long_tool_name_two",
        status="Ready to stage",
    )
    lines_40 = layout_frame(narrow_frame, cols=40, max_rows=16, glyphs=UNICODE_GLYPHS)
    plains_40 = _plain_lines(lines_40)
    assert len(plains_40) <= 16
    for pl in plains_40:
        assert cell_len(pl) <= 39, f"40-col line overflow: {pl!r}"
    assert any("[tab3 3]" in pl for pl in plains_40)
    assert any("very_long_tool_name_two" in pl for pl in plains_40)


def test_tabs_active_windowing_and_left_elided_echo_ordering() -> None:
    many_tabs = tuple(
        SheetTab(label=f"provider_{i}", key=f"p{i}", badge=str(i * 3)) for i in range(10)
    )
    long_echo = "^tool:alpha ^tool:beta ^tool:gamma ^tool:delta ^tool:final_latest_token"
    frame = SheetFrame(
        title="models",
        rows=(SheetRow(key="m1", label="claude-sonnet"),),
        cursor=0,
        query="",
        tabs=many_tabs,
        active_tab=5,
        echo=long_echo,
        echo_label="→",
        status="3 models matched",
        hints="Tab switch · Enter select",
    )

    lines = layout_frame(frame, cols=64, max_rows=14, glyphs=UNICODE_GLYPHS)
    plains = _plain_lines(lines)
    for pl in plains:
        assert cell_len(pl) <= 63

    # Active tab [provider_5 15] is guaranteed visible with elision markers on both sides
    tab_rows = [pl for pl in plains if "[provider_5 15]" in pl]
    assert len(tab_rows) == 1
    assert "⋯" in tab_rows[0]

    # Echo line appears ABOVE status and hints, left-elided so tail stays visible
    echo_idx = next(i for i, pl in enumerate(plains) if "final_latest_token" in pl)
    status_idx = next(i for i, pl in enumerate(plains) if "3 models matched" in pl)
    hints_idx = next(i for i, pl in enumerate(plains) if "Tab switch" in pl)
    assert echo_idx < status_idx < hints_idx
    assert plains[echo_idx].lstrip().startswith("→ ⋯")

    # Wide layout with few tabs puts tabs inline right-aligned on the query line
    few_tabs = (SheetTab(label="all", badge="12"), SheetTab(label="staged", badge="2"))
    wide_frame = SheetFrame(
        title="tools",
        rows=(SheetRow(key="a", label="alpha"),),
        query="alp",
        tabs=few_tabs,
        active_tab=1,
    )
    wide_plains = _plain_lines(
        layout_frame(wide_frame, cols=110, max_rows=10, glyphs=UNICODE_GLYPHS)
    )
    filter_lines = [pl for pl in wide_plains if "filter: alp" in pl]
    assert len(filter_lines) == 1
    assert "[staged 2]" in filter_lines[0]


def test_sheet_host_splits_multi_char_text_event_and_stops_on_done() -> None:
    seen: list[InputEvent] = []

    class _RecorderSheet:
        def __init__(self, finish_on: str | None = None) -> None:
            self._finish_on = finish_on

        def frame(self) -> SheetFrame:
            return SheetFrame(title="rec", rows=(SheetRow(key="a", label="a"),))

        def handle(self, event: InputEvent) -> SheetStep[str] | None:
            seen.append(event)
            if isinstance(event, TextEvent) and event.text == self._finish_on:
                return SheetStep(done=True, result="stopped")
            return SheetStep()

    async def _run() -> None:
        redraws = 0

        def _redraw() -> None:
            nonlocal redraws
            redraws += 1

        host = SheetHost(_RecorderSheet(), on_redraw=_redraw)
        assert host.handle_event(TextEvent("repo ")) is True
        assert seen == [
            TextEvent("r"),
            TextEvent("e"),
            TextEvent("p"),
            TextEvent("o"),
            TextEvent(" "),
        ]
        assert redraws == 1

        # PasteEvent must remain intact (not split)
        seen.clear()
        assert host.handle_event(PasteEvent("multi word")) is True
        assert seen == [PasteEvent("multi word")]

        # Early stop when a character triggers done=True
        seen.clear()
        host2 = SheetHost(_RecorderSheet(finish_on=" "), on_redraw=_redraw)
        assert host2.handle_event(TextEvent("ab cd")) is True
        assert seen == [TextEvent("a"), TextEvent("b"), TextEvent(" ")]
        assert host2.closed is True
        assert host2.future.result() == "stopped"

    asyncio.run(_run())


def test_elicitation_bounds_hint_only_shown_when_raw_empty() -> None:
    req = ElicitationSheetRequest(
        request_id="req-1",
        server_name="demo",
        agent_name="agent",
        message="Enter limit",
        mode="form",
        fields=[
            ElicitationFieldSpec(
                name="limit",
                title="Limit",
                kind="integer",
                maximum=100,
            ),
        ],
    )
    sheet = ElicitationInteractiveSheet(req)

    # Empty raw value -> bounds hint IS shown
    row_empty = sheet.frame().rows[0]
    assert "(max=100)" in row_empty.meta

    # Typing a value hides the bounds hint (regression test for operator-precedence bug)
    sheet.handle(TextEvent("42"))
    row_filled = sheet.frame().rows[0]
    assert "42" in row_filled.meta
    assert "max=100" not in row_filled.meta


def test_textual_key_mapping_and_dead_shim_removal() -> None:
    assert textual_key_to_input_event(events.Key("ctrl+space", None)) == KeyEvent("ctrl_space")
    assert textual_key_to_input_event(events.Key("ctrl+@", None)) == KeyEvent("ctrl_space")
    assert textual_key_to_input_event(events.Key("ctrl_at", None)) == KeyEvent("ctrl_space")
    assert textual_key_to_input_event(events.Key("alt+up", None)) == KeyEvent("alt_up")
    assert textual_key_to_input_event(events.Key("alt+down", None)) == KeyEvent("alt_down")
    assert textual_key_to_input_event(events.Key("alt+enter", None)) == KeyEvent("alt_enter")

    assert not hasattr(sheet_host, "_LAZY_TEXTUAL_EXPORTS")
    removed_name = "WorkbenchSheetWidget"
    with pytest.raises(AttributeError):
        _ = getattr(sheet_host, removed_name)
    assert not hasattr(WorkbenchSheetWidget, "_refresh_sheet")


def test_wrap_meta_physical_windowing_keeps_cursor_visible_and_strict_row_budget() -> None:
    # Astra #6a: 9 wrapping rows, cursor=4, detail pane, cols=110, max_rows=12 -> cursor row 4 MUST be visible
    wrap_rows = tuple(
        SheetRow(
            key=f"item_{i}",
            label=f"item_{i}",
            meta=(
                f"Detailed wrapped notice for item_{i} explaining the full reason "
                "why this entry spans multiple physical lines in the left pane"
            ),
            wrap_meta=True,
        )
        for i in range(9)
    )
    frame = SheetFrame(
        title="notices",
        rows=wrap_rows,
        cursor=4,
        query="",
        detail=SheetDetail(
            title="item_4",
            meta="notice · 2 lines",
            lines=(Text("detail body line 0"), Text("detail body line 1")),
        ),
        hints="↑↓ move · Enter select · Esc close",
    )
    lines = layout_frame(frame, cols=110, max_rows=12, glyphs=UNICODE_GLYPHS)
    plains = _plain_lines(lines)
    assert len(plains) <= 12
    for pl in plains:
        assert cell_len(pl) <= 109
    left_panes = [pl.split(" │ ", 1)[0] for pl in plains if " │ " in pl]
    assert any("item_4" in lp for lp in left_panes), f"cursor row 4 hidden: {left_panes!r}"

    # Astra #6b: cols=72, max_rows=5 with all chrome set -> len(lines) <= 5 and selected row visible
    tight_frame = _make_detail_frame(
        num_rows=6,
        cursor=3,
        tabs=(SheetTab(label="all", badge="6"), SheetTab(label="staged", badge="2")),
        active_tab=0,
        echo="/tools stage ^tool:list_repo_files",
        status="2 tools staged",
        hints="↑↓ move · Tab tab · Enter apply · Esc",
    )
    tight_lines = layout_frame(tight_frame, cols=72, max_rows=5, glyphs=UNICODE_GLYPHS)
    tight_plains = _plain_lines(tight_lines)
    assert len(tight_plains) <= 5, f"exceeded max_rows=5: {tight_plains!r}"
    for pl in tight_plains:
        assert cell_len(pl) <= 71
    assert any("tool_3" in pl for pl in tight_plains), f"selected row hidden: {tight_plains!r}"


def test_echo_left_elision_preserves_vs16_emoji_tail_and_snaps_whitespace() -> None:
    # Astra #7: VS16 emoji sequences must not cause undercounting that drops "FINAL"
    emoji_frame = SheetFrame(
        title="echo",
        rows=(SheetRow(key="a", label="alpha"),),
        cursor=0,
        echo=("❤️" * 30) + "FINAL",
        echo_label="→",
    )
    lines = layout_frame(emoji_frame, cols=40, max_rows=8, glyphs=UNICODE_GLYPHS)
    plains = _plain_lines(lines)
    for pl in plains:
        assert cell_len(pl) <= 39, f"line overflowed cols-1: {pl!r}"
    echo_lines = [pl for pl in plains if "→" in pl]
    assert len(echo_lines) == 1
    assert echo_lines[0].endswith("FINAL"), f"tail lost in echo: {echo_lines[0]!r}"
    assert "⋯" in echo_lines[0]

    # Opus #10: snap past nearby whitespace so words aren't clipped mid-token
    snap_frame = SheetFrame(
        title="echo",
        rows=(SheetRow(key="a", label="alpha"),),
        cursor=0,
        echo="investigate the error regression using ^tool:get_repo_file",
        echo_label="→",
    )
    snap_plains = _plain_lines(layout_frame(snap_frame, cols=48, max_rows=8, glyphs=UNICODE_GLYPHS))
    snap_echo = next(pl for pl in snap_plains if "→" in pl)
    assert "⋯ regression using ^tool:get_repo_file" in snap_echo


def test_hints_priority_shedding_detail_meta_and_ultra_narrow_drawer_auto_shed() -> None:
    # Opus #1: at 72 cols, middle hint segments shed whole so Enter & Esc stay intact
    rich_hints = (
        "↑↓ move · Alt+↑↓ scroll · ? pane · ←→ tier · Space stage ^tool: · Enter apply · Esc"
    )
    frame_72 = _make_detail_frame(num_rows=6, cursor=2, hints=rich_hints)
    plains_72 = _plain_lines(layout_frame(frame_72, cols=72, max_rows=16, glyphs=UNICODE_GLYPHS))
    hint_line = plains_72[-1]
    assert cell_len(hint_line) <= 71
    assert "Enter apply" in hint_line
    assert "Esc" in hint_line
    assert "Enter ap…" not in hint_line

    # Opus #3: at cols=40, stacked detail drawer auto-sheds so multiple list rows render
    frame_40 = _make_detail_frame(num_rows=6, cursor=2, detail_lines=10, hints=rich_hints)
    plains_40 = _plain_lines(layout_frame(frame_40, cols=40, max_rows=14, glyphs=UNICODE_GLYPHS))
    assert len(plains_40) <= 14
    for pl in plains_40:
        assert cell_len(pl) <= 39
    visible_tool_rows = [pl for pl in plains_40 if "tool_" in pl]
    assert len(visible_tool_rows) >= 4, f"expected multiple list rows at 40 cols: {plains_40!r}"
    assert not any("detail line 00:" in pl for pl in plains_40)

    # Opus #4: detail.meta sheds whole " · " segments rather than slicing "+140 tok" into "+14…"
    meta_frame = SheetFrame(
        title="tools",
        rows=(SheetRow(key="t1", label="list_repo_files"),),
        cursor=0,
        detail=SheetDetail(
            title="^tool:list_repo_files_in_workspace",
            meta="hf · +140 tok",
            lines=(Text("body line 0"), Text("body line 1")),
        ),
    )
    plains_meta = _plain_lines(
        layout_frame(meta_frame, cols=50, max_rows=14, glyphs=UNICODE_GLYPHS)
    )
    drawer_hdr = next(pl for pl in plains_meta if "^tool:list_repo_files_in_workspace" in pl)
    assert "hf" in drawer_hdr
    assert "+14…" not in drawer_hdr
    assert "+140" not in drawer_hdr


def test_visual_alignment_col0_meta_tab_separators_and_detail_scroll_indicator() -> None:
    # Opus #6 & #8: parent (depth=0) and child (depth=1, marked) align meta to same col 0; tabs use " · "
    rows = (
        SheetRow(key="grp", label="github", folded=False, meta="mcp · 2 fn"),
        SheetRow(key="c1", label="list_files", depth=1, marked=True, meta="List repo files"),
    )
    tabs = (SheetTab(label="all", badge="12"), SheetTab(label="staged", badge="2"))
    frame = SheetFrame(
        title="tools",
        rows=rows,
        cursor=0,
        tabs=tabs,
        active_tab=1,
    )
    plains = _plain_lines(layout_frame(frame, cols=80, max_rows=10, glyphs=UNICODE_GLYPHS))
    tab_line = next(pl for pl in plains if "[staged 2]" in pl)
    assert "all 12 · [staged 2]" in tab_line

    grp_line = next(pl for pl in plains if "github" in pl)
    child_line = next(pl for pl in plains if "list_files" in pl)
    assert grp_line.index("mcp · 2 fn") == child_line.index("List repo files")

    # Opus #5: scrolled detail indicator shows ↑scroll · ↓remaining more
    scrolled = _make_detail_frame(num_rows=6, cursor=1, detail_lines=20, scroll=5)
    scrolled_plains = _plain_lines(
        layout_frame(scrolled, cols=120, max_rows=16, glyphs=UNICODE_GLYPHS)
    )
    scrolled_right = [pl.split(" │ ", 1)[1] for pl in scrolled_plains if " │ " in pl]
    assert any("⋯ ↑5 · ↓" in rp and "more" in rp for rp in scrolled_right)
