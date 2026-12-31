"""Shared one-line chrome for typed tool searches in the fullscreen transcript."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text

from fast_agent.ui.live.styles import resolve_glyph_set, resolve_style, truncate_text_cells
from fast_agent.utils.count_display import format_count

if TYPE_CHECKING:
    from fast_agent.ui.live.model import ToolSearchSummary

_MAX_SOURCES = 4


def search_heading(search: ToolSearchSummary, *, cols: int, no_color: bool = False) -> Text:
    """Budget the query and scope around the outcome, not the other way around."""
    muted = resolve_style("muted", no_color=no_color)
    heading = Text.assemble(("tool search", resolve_style("strong", no_color=no_color)))
    outcome = Text.assemble((" · ", muted), search.status)
    room = cols - heading.cell_len - outcome.cell_len
    if search.already_shown:
        repeated = f" · {search.already_shown} already shown"
        if room < len(repeated) + 6:
            repeated = f" · {search.already_shown} prior"
        outcome.append(repeated, style=muted)
        room -= len(repeated)

    if search.query and room >= 4:
        query = Text(search.query, style=resolve_style("syntax.string", no_color=no_color))
        scope = Text()
        if search.server and room >= 10:
            scope = truncate_text_cells(
                Text(f" @{search.server}"), max(room // 2, room - query.cell_len - 3)
            )
        heading.append(" “")
        heading.append_text(truncate_text_cells(query, room - scope.cell_len - 3))
        heading.append("”")
        heading.append_text(scope)
    elif not search.query and room >= 3:
        target = f" @{search.server}" if search.server else " · browse sources"
        heading.append_text(truncate_text_cells(Text(target), room))
    heading.append_text(outcome)
    return truncate_text_cells(heading, cols)


def search_sources(search: ToolSearchSummary, *, cols: int, no_color: bool = False) -> list[Text]:
    """Only list reported matches; browsing and unsuccessful searches need no rows."""
    muted = resolve_style("muted", no_color=no_color)
    match_style = resolve_style("syntax.type", no_color=no_color)
    arrow = resolve_glyph_set().arrow_right
    rows: list[Text] = []
    for source in search.sources[:_MAX_SOURCES]:
        match = source.top_match.removeprefix(f"{source.source}__")
        count = Text(f" · {source.status}", style=muted)
        tail = Text(f" {arrow} {match}", style=match_style) if match else Text()
        room = cols - count.cell_len
        # Keep a long server identifier from pushing both count and match off screen.
        name_cols = max(1, room // 2, room - tail.cell_len)
        row = truncate_text_cells(Text(source.source), name_cols)
        row.append_text(count)
        row.append_text(tail)
        rows.append(truncate_text_cells(row, cols))
    remaining = len(search.sources) - _MAX_SOURCES
    if remaining > 0:
        more = Text(format_count(remaining, "more source"), style=muted)
        rows.append(truncate_text_cells(more, cols))
    if not search.sources and search.top_match:
        top = Text(f"{arrow} {search.top_match}", style=match_style)
        rows.append(truncate_text_cells(top, cols))
    return rows
