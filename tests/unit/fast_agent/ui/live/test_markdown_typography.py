"""Contract tests for ANSI-16 markdown typography upgrades in `fast_agent.ui.live.markdown`."""

from __future__ import annotations

import pytest
from rich.cells import cell_len
from rich.style import Style

from fast_agent.ui.live.markdown import (
    PROSE_MAX_COLS,
    _render_markdown_prose_text,
    _render_markdown_table,
)
from fast_agent.ui.live.stream_renderer import render_text_ansi16
from fast_agent.ui.live.styles import resolve_style


def _as_style(style: str | Style) -> Style:
    return Style.parse(style) if isinstance(style, str) else style


@pytest.mark.parametrize(
    ("term", "expected_bullet", "expected_bar", "expected_task_done", "expected_task_todo"),
    [
        ("xterm-256color", "• ", "▎ ", "✓ ", "☐ "),
        ("dumb", "* ", "| ", "[x] ", "[ ] "),
    ],
)
def test_hanging_indents_for_lists_tasks_and_blockquotes(
    monkeypatch: pytest.MonkeyPatch,
    term: str,
    expected_bullet: str,
    expected_bar: str,
    expected_task_done: str,
    expected_task_todo: str,
) -> None:
    monkeypatch.setenv("TERM", term)
    md = (
        "- First unordered item with **bold words** and [a link](https://example.com/docs) that wraps nicely\n"
        "10. Multi-digit ordered item that wraps cleanly under the item body text\n"
        "- [x] Completed task item that wraps cleanly under the checkbox label\n"
        "- [ ] Pending task item that wraps cleanly under the checkbox label\n"
        "> Quoted prose with **emphasis** that should carry the left bar across every wrapped line\n"
        ">> Nested quote that carries a double bar across every wrapped line too"
    )
    rendered = _render_markdown_prose_text(md, cols=36, no_color=False)
    lines = rendered.plain.splitlines()

    def _find_line(prefix: str) -> int:
        for i, ln in enumerate(lines):
            if ln.startswith(prefix):
                return i
        raise AssertionError(f"Prefix {prefix!r} not found in {lines!r}")

    # Unordered list item
    ul_i = _find_line(expected_bullet + "First unordered")
    assert ul_i + 1 < len(lines)
    assert lines[ul_i + 1].startswith(" " * cell_len(expected_bullet))
    assert not lines[ul_i + 1].startswith(" " * (cell_len(expected_bullet) + 1))

    # Ordered list item ("10. " -> 4 spaces hanging indent)
    ol_i = _find_line("10. Multi-digit")
    assert ol_i + 1 < len(lines)
    assert lines[ol_i + 1].startswith(" " * 4)
    assert not lines[ol_i + 1].startswith(" " * 5)

    # Checked task item
    done_i = _find_line(expected_task_done + "Completed")
    assert done_i + 1 < len(lines)
    assert lines[done_i + 1].startswith(" " * cell_len(expected_task_done))

    # Unchecked task item
    todo_i = _find_line(expected_task_todo + "Pending")
    assert todo_i + 1 < len(lines)
    assert lines[todo_i + 1].startswith(" " * cell_len(expected_task_todo))

    # Single-depth blockquote: every wrapped line carries the bar prefix
    bq_i = _find_line(expected_bar + "Quoted prose")
    assert bq_i + 1 < len(lines)
    assert lines[bq_i + 1].startswith(expected_bar)

    # Double-depth blockquote: every wrapped line carries the double bar prefix
    nested_bar = (expected_bar[0] * 2) + " "
    bq2_i = _find_line(nested_bar + "Nested quote")
    assert bq2_i + 1 < len(lines)
    assert lines[bq2_i + 1].startswith(nested_bar)

    # Inline formatting and OSC-8 links survive wrapping with strict ANSI-16 only
    ansi = render_text_ansi16(rendered)
    assert "38;2;" not in ansi
    assert "48;2;" not in ansi
    assert "https://example.com/docs\x1b\\" in ansi


def test_hanging_indents_narrow_terminal_clamp_and_streaming_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    md = (
        "    - Deeply indented item with **unclosed bold tail\n"
        "> Quoted line with `unclosed code tail"
    )
    # Very narrow cols=8 must clamp wrap width to >= 12 without crashing or 1-char columns
    rendered = _render_markdown_prose_text(md, cols=8, no_color=False, streaming=True)
    lines = rendered.plain.splitlines()
    assert len(lines) >= 2
    assert all(len(ln.strip()) > 1 for ln in lines)
    assert any(ln.startswith("      ") for ln in lines)
    assert any(ln.startswith("▎ ") and "code tail" in ln for ln in lines)
    assert "`unclosed" in rendered.plain


@pytest.mark.parametrize(
    ("term", "expected_cycle", "expected_done", "expected_todo"),
    [
        ("xterm-256color", ("• ", "◦ ", "▪ ", "• "), "✓ ", "☐ "),
        ("dumb", ("* ", "- ", ". ", "* "), "[x] ", "[ ] "),
    ],
)
def test_nested_bullet_hierarchy_and_task_boxes_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    term: str,
    expected_cycle: tuple[str, str, str, str],
    expected_done: str,
    expected_todo: str,
) -> None:
    monkeypatch.setenv("TERM", term)
    md = (
        "- Level zero\n"
        "  - Level one\n"
        "    - Level two\n"
        "      - Level three wraps back\n"
        "\t- Tab indented level one\n"
        "  - [x] Nested done task\n"
        "    - [ ] Deeper pending task"
    )
    lines = _render_markdown_prose_text(md, cols=80, no_color=False).plain.splitlines()
    assert lines[0] == f"{expected_cycle[0]}Level zero"
    assert lines[1] == f"  {expected_cycle[1]}Level one"
    assert lines[2] == f"    {expected_cycle[2]}Level two"
    assert lines[3] == f"      {expected_cycle[3]}Level three wraps back"
    assert lines[4] == f"\t{expected_cycle[1]}Tab indented level one"
    assert lines[5] == f"  {expected_done}Nested done task"
    assert lines[6] == f"    {expected_todo}Deeper pending task"


def test_heading_ansi16_hierarchy_and_no_color(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    cases = [
        ("# Title One", Style.parse("bold underline")),
        ("## Title Two", Style.parse("bold cyan")),
        ("### Title Three", Style.parse("bold")),
        ("#### Title Four", Style.parse("bold dim")),
        ("##### Title Five", Style.parse("bold dim")),
        ("###### Title Six", Style.parse("bold dim")),
    ]
    for md, expected_style in cases:
        rendered = _render_markdown_prose_text(md, cols=80, no_color=False)
        assert rendered.spans, f"Expected styled span for {md!r}"
        assert rendered.spans[0].style == expected_style
        ansi = render_text_ansi16(rendered)
        assert "38;2;" not in ansi
        assert "48;2;" not in ansi

        plain_no_color = _render_markdown_prose_text(md, cols=80, no_color=True)
        assert plain_no_color.spans == []


def test_heading_top_breathing_room_without_doubling_blank_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")

    # Heading at start of document: no leading blank line
    assert _render_markdown_prose_text("# Start", cols=80).plain == "Start"

    # Heading immediately after non-empty line: inserts one extra newline
    md_tight = "Preceding paragraph\n## Section"
    assert _render_markdown_prose_text(md_tight, cols=80).plain == "Preceding paragraph\n\nSection"

    # Heading already preceded by a blank line: does NOT double the blank line
    md_spaced = "Preceding paragraph\n\n## Section"
    assert _render_markdown_prose_text(md_spaced, cols=80).plain == "Preceding paragraph\n\nSection"

    # Non-heading `#hashtag` does not get breathing room
    md_hash = "Preceding paragraph\n#hashtag"
    assert _render_markdown_prose_text(md_hash, cols=80).plain == "Preceding paragraph\n#hashtag"


@pytest.mark.parametrize(
    ("term", "hr_char"),
    [
        ("xterm-256color", "─"),
        ("dumb", "-"),
    ],
)
def test_full_width_dim_hr_rules(
    monkeypatch: pytest.MonkeyPatch,
    term: str,
    hr_char: str,
) -> None:
    monkeypatch.setenv("TERM", term)
    expected_border = resolve_style("structure", no_color=False)

    for cols, expected_len in (
        (160, 98),
        (120, 98),
        (100, 98),
        (80, 78),
        (40, 38),
        (18, 16),
        (17, 16),
        (12, 12),
    ):
        rendered = _render_markdown_prose_text("---", cols=cols, no_color=False)
        assert rendered.plain == hr_char * expected_len
        assert len(rendered.plain) <= min(cols, PROSE_MAX_COLS)
        assert rendered.spans and rendered.spans[0].style == expected_border


@pytest.mark.parametrize(
    ("tag", "color", "u_glyph", "a_glyph", "label"),
    [
        ("NOTE", "cyan", "ℹ", "i", "Note"),
        ("tip", "green", "✓", "+", "Tip"),
        ("Important", "magenta", "◆", "*", "Important"),
        ("WARNING", "yellow", "!", "!", "Warning"),
        ("caution", "red", "✕", "x", "Caution"),
    ],
)
@pytest.mark.parametrize("term", ["xterm-256color", "dumb"])
def test_github_callout_admonitions_styles_and_reset(
    monkeypatch: pytest.MonkeyPatch,
    tag: str,
    color: str,
    u_glyph: str,
    a_glyph: str,
    label: str,
    term: str,
) -> None:
    monkeypatch.setenv("TERM", term)
    ascii_mode = term == "dumb"
    bar = "| " if ascii_mode else "▎ "
    glyph = a_glyph if ascii_mode else u_glyph

    md = f"> [!{tag}]\n> First callout line\n> Second callout line\n\n> Plain quote after reset"
    rendered = _render_markdown_prose_text(md, cols=80, no_color=False)
    lines = rendered.plain.splitlines()
    assert lines[0] == f"{bar}{glyph} {label}"
    assert lines[1] == f"{bar}First callout line"
    assert lines[2] == f"{bar}Second callout line"
    assert lines[3] == ""
    assert lines[4] == f"{bar}Plain quote after reset"

    expected_bar_s = Style.parse(color)
    expected_hdr_s = Style.parse(f"bold {color}")
    expected_default_bar_s = resolve_style("structure", no_color=False)

    # Verify bar and header styles on line 0, tinted bar on lines 1-2, default bar on line 4
    def _style_at(offset: int) -> Style | None:
        for sp in rendered.spans:
            if sp.start <= offset < sp.end:
                return _as_style(sp.style)
        return None

    line0_start = 0
    line1_start = len(lines[0]) + 1
    line2_start = line1_start + len(lines[1]) + 1
    line4_start = line2_start + len(lines[2]) + 2
    assert _style_at(line0_start) == expected_bar_s
    assert _style_at(line0_start + len(bar)) == expected_hdr_s
    assert _style_at(line1_start) == expected_bar_s
    assert _style_at(line2_start) == expected_bar_s
    assert _style_at(line4_start) == expected_default_bar_s

    ansi = render_text_ansi16(rendered)
    assert "38;2;" not in ansi
    assert "48;2;" not in ansi

    no_color_rendered = _render_markdown_prose_text(md, cols=80, no_color=True)
    assert no_color_rendered.plain == rendered.plain
    assert all(
        _as_style(sp.style).color is None and _as_style(sp.style).bgcolor is None
        for sp in no_color_rendered.spans
    )
    # Callout header/bar line itself has no spans when no_color=True
    assert not any(sp.start < len(lines[0]) for sp in no_color_rendered.spans)


def test_github_callout_inline_trailing_text_emits_header_then_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    md = "> [!WARNING] Watch out for **sharp edges** ahead!"
    rendered = _render_markdown_prose_text(md, cols=80, no_color=False)
    lines = rendered.plain.splitlines()
    assert lines == [
        "▎ ! Warning",
        "▎ Watch out for sharp edges ahead!",
    ]
    bar_s = Style.parse("yellow")
    line1_start = len(lines[0]) + 1
    assert any(sp.start == line1_start and sp.style == bar_s for sp in rendered.spans)


@pytest.mark.parametrize("term", ["xterm-256color", "dumb"])
def test_completed_task_items_dim_body_while_unchecked_stay_normal(
    monkeypatch: pytest.MonkeyPatch,
    term: str,
) -> None:
    monkeypatch.setenv("TERM", term)
    md = "- [x] Finished lowercase task\n- [X] Finished uppercase task\n- [ ] Still pending task"
    rendered = _render_markdown_prose_text(md, cols=80, no_color=False)
    ok_s = resolve_style("state.ok_tick", no_color=False)
    muted_s = resolve_style("muted", no_color=False)

    plain = rendered.plain
    lower_body_pos = plain.index("Finished lowercase task")
    upper_body_pos = plain.index("Finished uppercase task")
    todo_body_pos = plain.index("Still pending task")

    def _styles_at(offset: int) -> list[Style]:
        return [_as_style(sp.style) for sp in rendered.spans if sp.start <= offset < sp.end]

    # Markers for checked tasks use ok_s; body uses muted_s
    assert ok_s in _styles_at(0)
    assert muted_s in _styles_at(lower_body_pos)
    assert muted_s in _styles_at(upper_body_pos)
    # Unchecked task body has no dim base style
    assert muted_s not in _styles_at(todo_body_pos)

    ansi = render_text_ansi16(rendered)
    assert "38;2;" not in ansi
    assert "48;2;" not in ansi

    no_color_rendered = _render_markdown_prose_text(md, cols=80, no_color=True)
    assert all(
        _as_style(sp.style).color is None and _as_style(sp.style).bgcolor is None
        for sp in no_color_rendered.spans
    )


def test_ordered_list_markers_right_align_multi_digit_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    md = "\n".join(
        [
            "8. Eighth item",
            "9. Ninth item with enough text to wrap onto a hanging continuation line",
            "  - Nested bullet inside item nine",
            "10. Tenth item with enough text to wrap onto a hanging continuation line",
            "",
            "Paragraph breaking the run.",
            "1. Short list first",
            "2. Short list second",
        ]
    )
    rendered = _render_markdown_prose_text(md, cols=44, no_color=False)
    lines = rendered.plain.splitlines()

    assert lines[0] == " 8. Eighth item"
    # 9. and 10. both start their text at column 4 and hang at column 4
    i9 = next(i for i, ln in enumerate(lines) if ln.startswith(" 9. Ninth"))
    assert lines[i9 + 1].startswith("    ")
    assert not lines[i9 + 1].startswith("     ")
    i10 = next(i for i, ln in enumerate(lines) if ln.startswith("10. Tenth"))
    assert lines[i10 + 1].startswith("    ")
    assert not lines[i10 + 1].startswith("     ")

    # Separate single-digit list does not get padded to 3 chars
    assert "1. Short list first" in lines
    assert "2. Short list second" in lines


def test_prose_max_cols_caps_wide_prose_but_preserves_wide_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    assert PROSE_MAX_COLS == 100

    long_para = " ".join(["architecture"] * 12)  # > 150 chars
    long_bullet = "- " + " ".join(["implementation"] * 10)
    long_quote = "> " + " ".join(["documentation"] * 10)
    wide_table = (
        "| ColumnAlpha | ColumnBeta | ColumnGamma | ColumnDelta |\n"
        "| --- | --- | --- | --- |\n"
        "| " + "A" * 28 + " | " + "B" * 28 + " | " + "C" * 28 + " | " + "D" * 28 + " |"
    )

    # Wide pane (140 cols): prose, list, quote wrap to <= PROSE_MAX_COLS
    prose_rendered = _render_markdown_prose_text(
        f"{long_para}\n{long_bullet}\n{long_quote}",
        cols=140,
        no_color=False,
    )
    prose_lines = prose_rendered.plain.splitlines()
    assert len(prose_lines) >= 6
    assert all(cell_len(ln) <= PROSE_MAX_COLS for ln in prose_lines)

    # Normal pane (80 cols): plain prose paragraph is not hard-wrapped
    normal_para = _render_markdown_prose_text(long_para, cols=80, no_color=False)
    assert "\n" not in normal_para.plain

    # Wide table still uses full 140 cols (> PROSE_MAX_COLS)
    table_rendered = _render_markdown_prose_text(wide_table, cols=140, no_color=False)
    table_lines = table_rendered.plain.splitlines()
    assert max(cell_len(ln) for ln in table_lines) > PROSE_MAX_COLS
    assert max(cell_len(ln) for ln in table_lines) <= 140


def test_kbd_keycap_rendering_styles_escaping_and_no_color(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    md = "Press <kbd>Ctrl</kbd>+<KBD>C</KBD> or `<kbd>Esc</kbd>` (not <kbd></kbd> or \\<kbd>X</kbd>)."
    rendered = _render_markdown_prose_text(md, cols=100, no_color=False)
    assert rendered.plain == "Press [Ctrl]+[C] or <kbd>Esc</kbd> (not <kbd></kbd> or <kbd>X</kbd>)."

    muted_s = resolve_style("muted", no_color=False)
    strong_s = resolve_style("strong", no_color=False)

    ctrl_open = rendered.plain.index("[Ctrl]")

    def _style_at(offset: int) -> Style | None:
        for sp in rendered.spans:
            if sp.start <= offset < sp.end:
                return _as_style(sp.style)
        return None

    assert _style_at(ctrl_open) == muted_s
    assert _style_at(ctrl_open + 1) == strong_s
    assert _style_at(ctrl_open + 5) == muted_s

    ansi = render_text_ansi16(rendered)
    assert "38;2;" not in ansi
    assert "48;2;" not in ansi

    no_color_rendered = _render_markdown_prose_text(md, cols=100, no_color=True)
    assert no_color_rendered.plain == rendered.plain
    assert no_color_rendered.spans == []


@pytest.mark.parametrize(
    ("ascii_mode", "row_div_ch", "row_cross"),
    [
        (False, "┄", "┄┼┄"),
        (True, "-", "-+-"),
    ],
)
def test_table_subtle_row_dividers_only_on_multiline_wrapped_tables(
    ascii_mode: bool,
    row_div_ch: str,
    row_cross: str,
) -> None:
    border_s = resolve_style("structure", no_color=False)

    # Compact single-line table: zero inter-row dividers
    compact = _render_markdown_table(
        ["Key", "Val"],
        ["left", "left"],
        [["a", "1"], ["b", "2"], ["c", "3"]],
        cols=60,
        no_color=False,
        ascii_mode=ascii_mode,
    )
    compact_lines = compact.plain.splitlines()
    # Header + header sep + 3 single-line body rows = 5 lines total
    assert len(compact_lines) == 5

    # Wrapped multi-line table: emits subtle divider between body rows only
    wrapped = _render_markdown_table(
        ["Key", "Description"],
        ["left", "left"],
        [
            ["one", "A long description that wraps across multiple lines in a narrow table"],
            ["two", "Short second row"],
            ["three", "Third row"],
        ],
        cols=34,
        no_color=False,
        ascii_mode=ascii_mode,
    )
    wrapped_lines = wrapped.plain.splitlines()
    # Header sep is line 1; body row dividers appear between row 0->1 and row 1->2 (2 dividers)
    body_dividers = [
        ln
        for ln in wrapped_lines[2:]
        if row_cross in ln and set(ln.replace(row_cross, "")) == {row_div_ch}
    ]
    assert len(body_dividers) == 2
    assert not (
        row_cross in wrapped_lines[-1]
        and set(wrapped_lines[-1].replace(row_cross, "")) == {row_div_ch}
    )

    # Verify divider is styled with border_s and strict ANSI-16
    first_div_offset = wrapped.plain.index(body_dividers[0])
    assert any(
        sp.start <= first_div_offset < sp.end and sp.style == border_s for sp in wrapped.spans
    )
    ansi = render_text_ansi16(wrapped)
    assert "38;2;" not in ansi
    assert "48;2;" not in ansi

    # no_color=True strips all color spans while keeping divider characters
    wrapped_nc = _render_markdown_table(
        ["Key", "Description"],
        ["left", "left"],
        [
            ["one", "A long description that wraps across multiple lines in a narrow table"],
            ["two", "Short second row"],
        ],
        cols=34,
        no_color=True,
        ascii_mode=ascii_mode,
    )
    assert all(
        _as_style(sp.style).color is None and _as_style(sp.style).bgcolor is None
        for sp in wrapped_nc.spans
    )
