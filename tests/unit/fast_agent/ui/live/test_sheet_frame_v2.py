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
    SheetHint,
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
    hints: tuple[SheetHint, ...] = (
        SheetHint("↑↓", "move", 3),
        SheetHint("enter", "select", 5),
        SheetHint("esc", "close", 5),
    ),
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

    # Overflow indicator appears at bottom of detail pane with shift+↑↓
    right_panes = [pl.split(" │ ", 1)[1] for pl in split_rows]
    assert any("⋯ ↓" in rp and "shift+↑↓" in rp for rp in right_panes)
    assert not any("Alt+↑↓" in rp for rp in right_panes)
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
    assert not any("shift+↑↓" in rp for rp in end_right)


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
    assert any("tab3 3" in pl for pl in plains_40)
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
        hints=(SheetHint("enter", "select", 5), SheetHint("esc", "close", 5)),
    )

    lines = layout_frame(frame, cols=64, max_rows=14, glyphs=UNICODE_GLYPHS)
    plains = _plain_lines(lines)
    for pl in plains:
        assert cell_len(pl) <= 63

    # Active tab provider_5 15 is guaranteed visible with elision markers on both sides
    tab_rows = [pl for pl in plains if "provider_5 15" in pl]
    assert len(tab_rows) == 1
    assert "⋯" in tab_rows[0]

    # Echo line appears ABOVE status and hints, left-elided so tail stays visible
    echo_idx = next(i for i, pl in enumerate(plains) if "final_latest_token" in pl)
    status_idx = next(i for i, pl in enumerate(plains) if "3 models matched" in pl)
    hints_idx = next(i for i, pl in enumerate(plains) if "enter select" in pl)
    assert echo_idx < status_idx < hints_idx
    assert plains[echo_idx].lstrip().startswith("→ ⋯")

    # Wide layout STILL puts tabs on their own row directly under header (never inline on filter)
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
    header_idx = next(i for i, pl in enumerate(wide_plains) if "tools" in pl)
    tab_idx = next(i for i, pl in enumerate(wide_plains) if "staged 2" in pl)
    filter_idx = next(i for i, pl in enumerate(wide_plains) if "filter: alp" in pl)
    assert header_idx + 1 == tab_idx
    assert tab_idx + 1 == filter_idx
    assert "staged 2" not in wide_plains[filter_idx]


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
        hints=(
            SheetHint("↑↓", "move", 3),
            SheetHint("enter", "select", 5),
            SheetHint("esc", "close", 5),
        ),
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
        hints=(
            SheetHint("↑↓", "move", 3),
            SheetHint("enter", "apply", 5),
            SheetHint("esc", "close", 5),
        ),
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
    # Opus #1: at 72 cols, middle hint segments shed whole so enter & esc stay intact
    rich_hints = (
        SheetHint("↑↓", "move", 3),
        SheetHint("shift+↑↓", "scroll", 1),
        SheetHint("?", "detail", 2),
        SheetHint("space", "stage ^tool:", 4),
        SheetHint("enter", "apply", 5),
        SheetHint("esc", "close", 5),
    )
    frame_72 = _make_detail_frame(num_rows=6, cursor=2, hints=rich_hints)
    plains_72 = _plain_lines(layout_frame(frame_72, cols=72, max_rows=16, glyphs=UNICODE_GLYPHS))
    hint_line = plains_72[-1]
    assert cell_len(hint_line) <= 71
    assert "enter apply" in hint_line
    assert "esc close" in hint_line
    assert "enter ap…" not in hint_line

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
    tab_line = next(pl for pl in plains if "staged 2" in pl)
    assert "all 12   staged 2" in tab_line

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


def test_normalize_sheet_key_and_key_event_canonicalization() -> None:
    from fast_agent.ui.live.sheet_host import KeyEvent, normalize_sheet_key
    from fast_agent.ui.live.sheets import normalize_sheet_key as sheets_normalize_key

    assert sheets_normalize_key is normalize_sheet_key

    assert normalize_sheet_key("page_up") == "pageup"
    assert normalize_sheet_key("page_down") == "pagedown"
    assert normalize_sheet_key("alt_page_up") == "alt_pageup"
    assert normalize_sheet_key("alt_page_down") == "alt_pagedown"
    assert normalize_sheet_key("alt+page_up") == "alt_pageup"
    assert normalize_sheet_key("backtab") == "shift_tab"
    assert normalize_sheet_key("shift+tab") == "shift_tab"
    assert normalize_sheet_key("return") == "enter"
    assert normalize_sheet_key("ctrl+@") == "ctrl_space"
    assert normalize_sheet_key("ctrl_at") == "ctrl_space"
    assert normalize_sheet_key("Y") == "Y"
    assert normalize_sheet_key("+") == "+"

    assert KeyEvent("page_up").name == "pageup"
    assert KeyEvent("page_down").name == "pagedown"
    assert KeyEvent("alt_page_up").name == "alt_pageup"
    assert KeyEvent("backtab").name == "shift_tab"
    assert KeyEvent("return").name == "enter"


def test_filter_list_nav_and_cross_sheet_ctrl_p_ctrl_n_parity() -> None:
    from fast_agent.ui.live.composer_sheets import HistorySearchSheet, QueueSheet
    from fast_agent.ui.live.model import QueuedInputMessage
    from fast_agent.ui.live.sheet_host import (
        FilterListNav,
        KeyEvent,
        ListItem,
        ListSheet,
    )

    nav = FilterListNav(page_step=4)
    assert nav.append_query("foo bar")
    assert nav.focus == "filter"
    nav.detail_scroll = 3
    assert nav.handle_nav_key("ctrl_n", 10)
    assert nav.cursor == 1
    assert nav.detail_scroll == 0
    assert nav.focus == "list"
    assert nav.handle_nav_key("page_down", 10)
    assert nav.cursor == 5
    assert nav.handle_nav_key("page_up", 10)
    assert nav.cursor == 1
    assert nav.handle_nav_key("end", 10)
    assert nav.cursor == 9
    assert nav.handle_nav_key("home", 10)
    assert nav.cursor == 0

    handled, mutated = nav.handle_filter_key("backspace")
    assert handled and mutated
    assert nav.query == "foo ba"
    assert nav.focus == "filter"
    handled, mutated = nav.handle_filter_key("ctrl_w", allow_ctrl_w=True)
    assert handled and mutated
    assert nav.query == "foo "
    handled, mutated = nav.handle_filter_key("ctrl_u")
    assert handled and mutated
    assert nav.query == ""
    assert nav.focus == "list"

    # ListSheet supports ctrl_n / ctrl_p and page_down / page_up
    ls = ListSheet("pick", [ListItem(key=str(i), label=f"item {i}", value=i) for i in range(10)])
    ls.handle(KeyEvent("ctrl_n"))
    assert ls.frame().cursor == 1
    ls.handle(KeyEvent("ctrl_p"))
    assert ls.frame().cursor == 0
    ls.handle(KeyEvent("page_down"))
    assert ls.frame().cursor == 6

    # HistorySearchSheet supports ctrl_n / ctrl_p
    hs = HistorySearchSheet(["first cmd", "second cmd", "third cmd"])
    assert hs.frame().cursor == 0
    hs.handle(KeyEvent("ctrl_n"))
    assert hs.frame().cursor == 1
    hs.handle(KeyEvent("ctrl_p"))
    assert hs.frame().cursor == 0

    # QueueSheet supports ctrl_n / ctrl_p
    queued = [
        QueuedInputMessage(queue_id="q1", text="one", source="user", sender=None),
        QueuedInputMessage(queue_id="q2", text="two", source="user", sender=None),
        QueuedInputMessage(queue_id="q3", text="three", source="user", sender=None),
    ]
    qs = QueueSheet(queued)
    assert qs.frame().cursor == 0
    qs.handle(KeyEvent("ctrl_n"))
    assert qs.frame().cursor == 1
    qs.handle(KeyEvent("ctrl_p"))
    assert qs.frame().cursor == 0


def test_tool_capability_sheet_stable_height_wrapped_description_and_monotonic_cache_age() -> None:
    import time

    from fast_agent.mcp.definition_tags import ServerToolCacheState
    from fast_agent.ui.live.picker_sheets import ToolCapabilitySheet
    from fast_agent.ui.tool_capabilities import ToolCapabilityModel, ToolEntry, ToolGroup

    long_desc = (
        "Run a Python script in a sandbox: a restricted Python 3.14 interpreter "
        "(Monty), separate from the machine's Python with bounded output."
    )
    sent_entry = ToolEntry(
        tier="sent",
        name="exec_sandbox",
        python_name="exec_sandbox",
        source="code tool",
        description=long_desc,
        stub="def exec_sandbox(code*)",
        stub_tokens=3700,
        context_tokens=3700,
        seen=True,
        deferred=False,
        discovered=False,
        in_draft=False,
    )
    mcp_entries = tuple(
        ToolEntry(
            tier="searchable",
            name=f"hf_tool_{i:02d}",
            python_name=f"huggingface_co__hf_tool_{i:02d}",
            source="huggingface_co",
            description=f"Searchable HuggingFace helper {i}",
            stub=f"def huggingface_co__hf_tool_{i:02d}(q: str) -> dict",
            stub_tokens=320,
            context_tokens=0,
            seen=False,
            deferred=True,
            discovered=False,
            in_draft=False,
        )
        for i in range(25)
    )
    cache_state = ServerToolCacheState(
        server_name="huggingface_co",
        mode="ttl",
        fetched_at=time.monotonic() - 12.0,
    )
    model = ToolCapabilityModel(
        groups=(
            ToolGroup(key="sent to model", kind="sent", entries=(sent_entry,)),
            ToolGroup(
                key="huggingface_co",
                kind="mcp",
                entries=mcp_entries,
                cache=cache_state,
            ),
        ),
        surface_tokens=3700,
        searchable_tokens=8000,
        code_tool="exec_sandbox",
    )

    sheet = ToolCapabilitySheet(model)
    max_rows = 24

    # 1. Monotonic fetched_at renders as seconds ('catalog 12s'), never wall-clock hours ('498998h')
    f_all = sheet.frame()
    hf_hdr = next(r for r in f_all.rows if r.label == "huggingface_co")
    assert "catalog " in hf_hdr.meta
    assert "h" not in hf_hdr.meta

    # 2. Long description wraps cleanly across multiple lines in the detail pane
    assert f_all.detail is not None
    detail_plain = "\n".join(ln.plain for ln in f_all.detail.lines)
    assert "Monty" in detail_plain
    assert "bounded output" in detail_plain

    # 3. Height stays rock-solid across [all] -> [sent 1] -> [searchable] -> filter=0 -> ? toggle
    for cols in (120, 72):
        heights: list[int] = []
        probe = ToolCapabilitySheet(model)
        heights.append(len(layout_frame(probe.frame(), cols, max_rows)))
        # Switch to [sent 1] (only 1 item!)
        probe.handle(KeyEvent("right"))
        lines_sent = layout_frame(probe.frame(), cols, max_rows, glyphs=UNICODE_GLYPHS)
        heights.append(len(lines_sent))
        if cols >= 96:
            # Split gutter extends cleanly across the entire middle area
            split_rows = [ln.plain for ln, _ in lines_sent if " │ " in ln.plain]
            assert len(split_rows) >= max_rows - 4
        # Filter down to zero matches
        probe.handle(TextEvent("zzzz_no_match"))
        heights.append(len(layout_frame(probe.frame(), cols, max_rows)))
        # Clear filter and toggle detail pane off and back on
        probe.handle(KeyEvent("ctrl_u"))
        probe.handle(TextEvent("?"))
        heights.append(len(layout_frame(probe.frame(), cols, max_rows)))
        probe.handle(TextEvent("?"))
        heights.append(len(layout_frame(probe.frame(), cols, max_rows)))
        assert set(heights) == {max_rows}, f"Height jumped at {cols} cols: {heights}"


def test_interactive_sheets_and_completions_never_shrink_or_jump() -> None:
    from fast_agent.human_input.tool_review_prompt import ToolReviewItem, ToolReviewRequest
    from fast_agent.plugins.models import PluginToolCall
    from fast_agent.ui.live.a2a_sheet import A2AAgentSheet
    from fast_agent.ui.live.composer_sheets import HistorySearchSheet, QueueSheet
    from fast_agent.ui.live.model import QueuedInputMessage
    from fast_agent.ui.live.review_sheet import ToolReviewSheet
    from fast_agent.ui.live.sheet_host import ListItem, ListSheet, TextSheet
    from fast_agent.ui.prompt.completion_adapter import CompletionCandidate, completion_frame

    # 1. HistorySearchSheet: filtering from 5 entries -> 1 -> 0 -> preview toggle stays fixed height
    hs = HistorySearchSheet([f"prompt {i}" for i in range(5)])
    h_heights = [len(layout_frame(hs.frame(), 100, 18))]
    hs.handle(TextEvent("prompt 3"))
    h_heights.append(len(layout_frame(hs.frame(), 100, 18)))
    hs.handle(TextEvent("zzz"))
    h_heights.append(len(layout_frame(hs.frame(), 100, 18)))
    hs.handle(KeyEvent("ctrl_u"))
    hs.handle(TextEvent("?"))
    h_heights.append(len(layout_frame(hs.frame(), 100, 18)))
    assert len(set(h_heights)) == 1 and h_heights[0] == 18

    # 2. QueueSheet: deleting items down to empty stays fixed height
    qs = QueueSheet(
        [
            QueuedInputMessage(queue_id="1", text="first", source="user", sender=None),
            QueuedInputMessage(queue_id="2", text="second", source="user", sender=None),
        ]
    )
    q_h0 = len(layout_frame(qs.frame(), 100, 18))
    qs.handle(TextEvent("d"))
    q_h1 = len(layout_frame(qs.frame(), 100, 18))
    assert q_h0 == q_h1 == 18

    # 3. A2ASheet: browse <-> connect sub-view stays fixed height
    a2a = A2AAgentSheet([])
    a_h0 = len(layout_frame(a2a.frame(), 100, 18))
    a2a.handle(TextEvent("n"))
    a_h1 = len(layout_frame(a2a.frame(), 100, 18))
    assert a_h0 == a_h1 == 18

    # 4. ListSheet: compact bounded height for 6 items, zero shrink when filtering down to 1 or 0
    ls = ListSheet(
        "choose option",
        [
            ListItem(key=str(i), label=f"option_{i}", value=i, preview=(Text("detail"),))
            for i in range(6)
        ],
    )
    l_h0 = len(layout_frame(ls.frame(), 90, 18))
    assert l_h0 < 18  # stays compact rather than filling full 18 rows
    ls.handle(TextEvent("option_2"))
    l_h1 = len(layout_frame(ls.frame(), 90, 18))
    ls.handle(TextEvent("zzz"))
    l_h2 = len(layout_frame(ls.frame(), 90, 18))
    assert l_h0 == l_h1 == l_h2

    # 5. TextSheet: no blank padding row above hints when status is empty; error row adds 1 line
    ts = TextSheet("rename session", allow_empty=False)
    t_lines0 = layout_frame(ts.frame(), 80, 18)
    assert len(t_lines0) == 3
    assert all(ln.plain.strip() for ln, _ in t_lines0)
    ts.handle(KeyEvent("enter"))  # triggers "Value cannot be empty." status
    t_lines1 = layout_frame(ts.frame(), 80, 18)
    assert len(t_lines1) == 4

    # 6. ToolReviewSheet: switching calls and entering 'r' note mode keeps stable height
    req = ToolReviewRequest(
        plugin_name="guard",
        agent_name="dev",
        items=(
            ToolReviewItem(
                call=PluginToolCall(id="c1", name="shell", arguments={"command": "echo hi"}),
                reason="shell access",
            ),
            ToolReviewItem(
                call=PluginToolCall(
                    id="c2",
                    name="shell",
                    arguments={"command": "line1\nline2\nline3\nline4\nline5"},
                ),
                reason="multi-line shell",
            ),
        ),
    )
    rs = ToolReviewSheet(req)
    r_h0 = len(layout_frame(rs.frame(), 110, 26))
    rs.handle(KeyEvent("down"))
    r_h1 = len(layout_frame(rs.frame(), 110, 26))
    rs.handle(TextEvent("r"))
    r_h2 = len(layout_frame(rs.frame(), 110, 26))
    rs.handle(KeyEvent("escape"))
    r_h3 = len(layout_frame(rs.frame(), 110, 26))
    assert r_h0 == r_h1 == r_h2 == r_h3

    # 7. Inline completion menu: min_rows floor prevents shrinking as candidates narrow 6 -> 1
    six_cands = [
        CompletionCandidate(text=f"/cmd{i}", display=f"/cmd{i}", meta="", start=0, end=5)
        for i in range(6)
    ]
    one_cand = [CompletionCandidate(text="/cmd0", display="/cmd0", meta="", start=0, end=5)]
    c_frame_6 = completion_frame(six_cands, selected_idx=0, min_rows=7)
    c_lines_6 = layout_frame(c_frame_6, 80, max_rows=7)
    c_frame_1 = completion_frame(one_cand, selected_idx=0, min_rows=len(c_lines_6))
    assert c_frame_1 is not None
    c_lines_1 = layout_frame(c_frame_1, 80, max_rows=7)
    assert len(c_lines_6) == len(c_lines_1)


def test_tab_strip_anatomy_styling_badges_and_cue_shedding() -> None:
    from fast_agent.ui.live.styles import ASCII_GLYPHS, resolve_style

    tabs = (
        SheetTab(label="all", key="all", badge="12"),
        SheetTab(label="staged", key="staged", badge="2", badge_slot="state.ok_tick"),
        SheetTab(label="github", key="github", badge="5"),
    )
    frame = SheetFrame(
        title="tools",
        rows=(SheetRow(key="a", label="alpha"),),
        query="",
        tabs=tabs,
        active_tab=1,
    )

    # 1. Fixed anatomy: header -> tabs (2-space indent) -> filter at both wide and mid widths
    for cols in (120, 72):
        lines = layout_frame(frame, cols=cols, max_rows=10, glyphs=UNICODE_GLYPHS, no_color=False)
        plains = _plain_lines(lines)
        assert "tools" in plains[0]
        assert plains[1].startswith("  all 12   staged 2   github 5")
        assert plains[1].rstrip().endswith("⇥ tab")
        assert plains[2].startswith("  filter:")

    # 2. Color active tab uses tab.active ("bold cyan underline") with NO brackets;
    #    badge uses badge_slot ("state.ok_tick" = green) and is NOT underlined.
    color_lines = layout_frame(frame, cols=100, max_rows=10, glyphs=UNICODE_GLYPHS, no_color=False)
    tab_text = color_lines[1][0]
    assert "[" not in tab_text.plain and "]" not in tab_text.plain

    active_style = resolve_style("tab.active", no_color=False)
    muted_style = resolve_style("muted", no_color=False)
    ok_style = resolve_style("state.ok_tick", no_color=False)

    spans_by_slice = {tab_text.plain[s.start : s.end]: s.style for s in tab_text.spans}
    assert spans_by_slice.get("staged") == active_style
    assert spans_by_slice.get("all") == muted_style
    assert spans_by_slice.get(" 2") == ok_style
    assert not ok_style.underline
    assert spans_by_slice.get("⇥ tab") == muted_style

    # 3. no_color fallback: active tab is [label] bold, badge still after space in badge_slot
    nc_lines = layout_frame(frame, cols=100, max_rows=10, glyphs=UNICODE_GLYPHS, no_color=True)
    nc_tab_text = nc_lines[1][0]
    assert "all 12   [staged] 2   github 5" in nc_tab_text.plain
    nc_spans = {nc_tab_text.plain[s.start : s.end]: s.style for s in nc_tab_text.spans}
    assert nc_spans.get("[staged]") == resolve_style("strong", no_color=True)

    # 4. ASCII cue is "tab" (no ⇥)
    ascii_lines = layout_frame(frame, cols=100, max_rows=10, glyphs=ASCII_GLYPHS, no_color=False)
    ascii_tab_plain = ascii_lines[1][0].plain
    assert ascii_tab_plain.rstrip().endswith("tab")
    assert "⇥" not in ascii_tab_plain

    # 5. Tab cue sheds FIRST before tabs window/elide
    # "  all 12   staged 2   github 5" is 30 cells; at cols=36 (safe_cols=35, avail=33),
    # tabs (28) fit without cue (28 + 2 + 5 = 35 > 33), so cue drops and all tabs stay!
    tight_lines = layout_frame(frame, cols=36, max_rows=10, glyphs=UNICODE_GLYPHS, no_color=False)
    tight_tab_plain = tight_lines[1][0].plain
    assert "all 12   staged 2   github 5" in tight_tab_plain
    assert "⇥ tab" not in tight_tab_plain
    assert "⋯" not in tight_tab_plain


def test_structured_hints_rendering_priority_shedding_and_constructors() -> None:
    from fast_agent.ui.live.styles import ASCII_GLYPHS, resolve_style
    from fast_agent.ui.sheet_hints import (
        action_hint,
        detail_hint,
        enter_hint,
        esc_hint,
        esc_step_hint,
        move_hint,
        scroll_hint,
        space_hint,
    )
    from fast_agent.ui.sheet_primitives import SheetHint

    # Verify shared constructors produce canonical lowercase notation and truthful esc steps
    assert esc_step_hint(has_query=True) == SheetHint("esc", "clear", 5)
    assert esc_step_hint(in_subview=True) == SheetHint("esc", "back", 5)
    assert esc_step_hint(blocking=True) == SheetHint("esc", "cancel", 5)
    assert esc_step_hint() == SheetHint("esc", "close", 5)

    hints = (
        move_hint(),
        enter_hint("apply"),
        space_hint("toggle"),
        action_hint("r", "refresh"),
        detail_hint(),
        scroll_hint(),
        esc_hint("close"),
    )
    frame = SheetFrame(
        title="tools",
        rows=(SheetRow(key="a", label="alpha"),),
        hints=hints,
    )

    # Wide: all hints present in original order; key in text style, verb in muted style
    wide_lines = layout_frame(frame, cols=110, max_rows=8, glyphs=UNICODE_GLYPHS, no_color=False)
    hint_text = wide_lines[-1][0]
    assert (
        hint_text.plain
        == "  ↑↓ move · enter apply · space toggle · r refresh · ? detail · shift+↑↓ scroll · esc close"
    )
    text_s = resolve_style("text", no_color=False)
    muted_s = resolve_style("muted", no_color=False)
    spans = {hint_text.plain[s.start : s.end]: s.style for s in hint_text.spans}
    assert spans.get("enter") == text_s
    assert spans.get(" apply") == muted_s
    assert spans.get("esc") == text_s
    assert spans.get(" close") == muted_s

    # Narrow: lowest-priority items (scroll, r refresh, then ? detail) shed first;
    # anchors (enter apply, esc close) survive and remaining order is preserved.
    mid_lines = layout_frame(frame, cols=56, max_rows=8, glyphs=UNICODE_GLYPHS, no_color=False)
    mid_plain = mid_lines[-1][0].plain
    assert cell_len(mid_plain) <= 55
    assert "enter apply" in mid_plain
    assert "esc close" in mid_plain
    assert "shift+↑↓ scroll" not in mid_plain
    assert mid_plain.index("enter apply") < mid_plain.index("esc close")

    narrow_lines = layout_frame(frame, cols=32, max_rows=8, glyphs=UNICODE_GLYPHS, no_color=False)
    narrow_plain = narrow_lines[-1][0].plain
    assert cell_len(narrow_plain) <= 31
    assert "enter apply" in narrow_plain
    assert "esc close" in narrow_plain
    assert "r refresh" not in narrow_plain
    assert "? detail" not in narrow_plain

    # ASCII mode emits no · / ↑ / ↓ / … / → / ⇥ from shared chrome
    ascii_frame = SheetFrame(
        title="tools",
        summary="2 staged · 1 error",
        rows=tuple(
            SheetRow(key=f"r{i}", label=f"item_{i}", meta="long description " * 4)
            for i in range(10)
        ),
        cursor=3,
        query="",
        tabs=(SheetTab(label="all", badge="10"), SheetTab(label="staged", badge="2")),
        active_tab=1,
        detail=SheetDetail(
            title="detail",
            meta="a · b",
            lines=tuple(Text(f"line {i}") for i in range(12)),
            scroll=0,
        ),
        echo="very_long_echo_" * 6,
        echo_label="→",
        hints=hints,
    )
    ascii_plains = _plain_lines(
        layout_frame(ascii_frame, cols=80, max_rows=14, glyphs=ASCII_GLYPHS, no_color=False)
    )
    joined_ascii = "\n".join(ascii_plains)
    for forbidden in ("·", "↑", "↓", "…", "→", "⇥", "⋯"):
        assert forbidden not in joined_ascii, f"ASCII chrome leaked {forbidden!r}:\n{joined_ascii}"


def test_step_tab_index_wrapping_and_key_normalization() -> None:
    from fast_agent.ui.live.sheet_host import step_tab_index

    # Forward wrap with tab / right
    assert step_tab_index(0, 3, KeyEvent("tab")) == 1
    assert step_tab_index(2, 3, KeyEvent("tab")) == 0
    assert step_tab_index(2, 3, KeyEvent("right")) == 0
    assert step_tab_index(1, 3, "right") == 2

    # Backward wrap with shift_tab / backtab / left
    assert step_tab_index(0, 3, KeyEvent("shift_tab")) == 2
    assert step_tab_index(0, 3, KeyEvent("backtab")) == 2
    assert step_tab_index(0, 3, "backtab") == 2
    assert step_tab_index(0, 3, KeyEvent("left")) == 2
    assert step_tab_index(2, 3, "left") == 1

    # Non-tab events and empty tab counts return None
    assert step_tab_index(0, 3, KeyEvent("up")) is None
    assert step_tab_index(0, 3, KeyEvent("enter")) is None
    assert step_tab_index(0, 3, TextEvent("a")) is None
    assert step_tab_index(0, 3, PasteEvent("tab")) is None
    assert step_tab_index(0, 0, KeyEvent("tab")) is None


def _completion_highlight(line: Text) -> str:
    from rich.console import Console

    return "".join(
        segment.text
        for segment in line.render(Console())
        if segment.style and segment.style.reverse
    )


def test_completion_highlight_fits_longest_formatted_row_across_scroll_positions() -> None:
    from fast_agent.ui.prompt.completion_adapter import CompletionCandidate, completion_frame

    labels = ("/one", "/two", "/three", "/long-command-name", "/界", "/six", "/seven", "/eight")
    candidates = [
        CompletionCandidate(
            text=label,
            display=label,
            meta="詳細 for this command" if label == "/界" else "",
            badge="[docs]" if label == "/界" else "",
            start=0,
            end=1,
        )
        for label in labels
    ]
    cols = 200
    full_height = len(candidates) + 1
    unselected = layout_frame(
        completion_frame(candidates, cols=cols), cols, full_height, glyphs=UNICODE_GLYPHS
    )
    longest = max(_plain_lines(unselected)[:-1], key=cell_len).rstrip()
    assert "/界" in longest and "[docs]" in longest and longest.endswith("詳細 for this command")
    assert cell_len(longest) > len(longest)

    for max_rows in (full_height, 4):
        for index in (0, 4, len(candidates) - 1):
            frame = completion_frame(candidates, index, cols=cols)
            lines = layout_frame(frame, cols, max_rows, glyphs=UNICODE_GLYPHS)
            (highlight,) = [fill for line, _ in lines if (fill := _completion_highlight(line))]
            assert highlight.lstrip().startswith(labels[index])
            if max_rows == 4 and index != 4:
                assert not any("詳細 for this command" in line.plain for line, _ in lines)
            assert cell_len(highlight) == cell_len(longest) + 2
            if max_rows == full_height and index == 4:
                assert highlight == longest + "  "


def test_completion_highlight_is_clamped_to_narrow_terminal() -> None:
    from fast_agent.ui.prompt.completion_adapter import CompletionCandidate, completion_frame

    label = "/" + "界" * 30
    candidate = CompletionCandidate(text=label, display=label, meta="", start=0, end=1)
    cols = 32
    frame = completion_frame([candidate], 0, cols=cols)
    lines = layout_frame(frame, cols, 4, glyphs=UNICODE_GLYPHS)

    row, hints = [line for line, _ in lines]
    assert row.plain.startswith("  /界")
    assert "…" in row.plain
    assert cell_len(_completion_highlight(row)) == cols - 1
    assert all(cell_len(line.plain) < cols for line, _ in lines)
    assert hints.plain == "  enter/tab accept · esc close"
    assert not _completion_highlight(hints)


def test_completion_hints_can_be_wider_than_the_highlight() -> None:
    from fast_agent.ui.prompt.completion_adapter import CompletionCandidate, completion_frame

    candidate = CompletionCandidate(text="/go", display="/go", meta="", start=0, end=1)
    frame = completion_frame([candidate], 0, cols=200, context_label="commands in workspace")
    lines = layout_frame(frame, 200, 4, glyphs=UNICODE_GLYPHS)

    row, hints = [line for line, _ in lines]
    assert _completion_highlight(row) == "  /go  "
    assert hints.plain == "  commands in workspace · ↑↓ select · enter/tab accept · esc close"
    assert not _completion_highlight(hints)
