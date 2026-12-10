"""Unified, malleable bottom-sheet engine for `--live` (`stream` tail and `screen` dock).

All interactive list, tree, text-prompt, and domain picker sheets produce a pure ``SheetFrame``.
``layout_frame`` is the single layout function rendering ``SheetFrame`` at any terminal width
(40 / 72 / 120+ cols) using strict ANSI-16 styles, inverse-row selection cursors, and honest
``▸`` / ``▾`` fold indicators exclusively on genuinely expandable containers.
"""

from __future__ import annotations

import asyncio
import time
import unicodedata
import webbrowser
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeVar

from rich.cells import cell_len
from rich.text import Text

from fast_agent.human_input.elicitation_validation import (
    FieldVerdict,
    validate_field,
)
from fast_agent.mcp.oauth_callback_parse import parse_safe_http_url
from fast_agent.ui.live.markdown import _wrap_cell_text
from fast_agent.ui.live.model import (
    ElicitationFieldSpec,
    ElicitationResponsePayload,
    ElicitationSheetRequest,
)
from fast_agent.ui.live.styles import (
    GlyphSet,
    make_link_style,
    resolve_glyph_set,
    resolve_style,
    truncate_text_cells,
)
from fast_agent.ui.sheet_primitives import SheetDetail, SheetFrame, SheetRow, SheetTab

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from fast_agent.ui.live.model import CopyArtifact

CARET_SENTINEL = "\ufffe"


@dataclass(frozen=True, slots=True)
class KeyEvent:
    name: str


@dataclass(frozen=True, slots=True)
class TextEvent:
    text: str


@dataclass(frozen=True, slots=True)
class PasteEvent:
    text: str


type InputEvent = KeyEvent | TextEvent | PasteEvent

T_co = TypeVar("T_co", covariant=True)
T = TypeVar("T")


# SheetRow and SheetFrame are imported from fast_agent.ui.sheet_primitives and re-exported here.


@dataclass(frozen=True, slots=True)
class SheetStep(Generic[T_co]):
    """Outcome of processing one ``InputEvent`` on an ``InteractiveSheet``."""

    done: bool = False
    result: T_co | None = None
    receipt: str | None = None
    effect: Callable[[], Awaitable[None]] | None = None


class InteractiveSheet(Protocol[T_co]):
    """Protocol implemented by every interactive bottom sheet."""

    def frame(self) -> SheetFrame: ...

    def handle(self, event: InputEvent) -> SheetStep[T_co] | None: ...


def _wrap_plain_with_indent(
    text: str,
    *,
    width: int,
    first_prefix: str,
    rest_prefix: str,
) -> list[str]:
    """Wrap ``text`` to ``width`` terminal cells with ``first_prefix`` and ``rest_prefix``."""
    out: list[str] = []
    paragraphs = text.splitlines() or [text]
    for p_idx, para in enumerate(paragraphs):
        lead = first_prefix if p_idx == 0 else rest_prefix
        lead_w = cell_len(lead)
        first_w = max(8, width - lead_w)
        wrapped_first = _wrap_cell_text(Text(para), first_w)
        if not wrapped_first:
            out.append(lead.rstrip())
            continue
        out.append(f"{lead}{wrapped_first[0].plain}")
        if len(wrapped_first) > 1:
            rest_lead_w = cell_len(rest_prefix)
            rest_w = max(8, width - rest_lead_w)
            used_chars = len(wrapped_first[0].plain)
            tail = para[used_chars:].lstrip()
            for sub in _wrap_cell_text(Text(tail), rest_w) if tail else []:
                out.append(f"{rest_prefix}{sub.plain}")
    return out or [first_prefix.rstrip()]


def _build_sheet_header_rule(
    title: str,
    summary: str,
    *,
    cols: int,
    glyphs: GlyphSet,
    no_color: bool,
) -> Text:
    edge_s = resolve_style("code.edge", no_color=no_color)
    strong_s = resolve_style("strong", no_color=no_color)
    muted_s = resolve_style("muted", no_color=no_color)
    rule_unit = glyphs.turn_rule[0] if glyphs.turn_rule else "─"

    line = Text()
    line.append(f"{rule_unit * 3} ", style=edge_s)
    line.append(title, style=strong_s)
    line.append(" ", style=edge_s)

    used = cell_len(line.plain)
    right_part = f" {summary}" if summary else ""
    right_cells = cell_len(right_part)
    if right_part and used + right_cells + 3 <= cols:
        fill = max(2, cols - used - right_cells)
        line.append(rule_unit * fill, style=edge_s)
        line.append(right_part, style=muted_s)
    else:
        fill = max(2, cols - used)
        line.append(rule_unit * fill, style=edge_s)
    return truncate_text_cells(line, max(1, cols))


def _row_prefix_width(row: SheetRow, *, glyphs: GlyphSet) -> int:
    """Measure a row's leading indent + glyph prefix width from column 0."""
    w = 2 * max(0, row.depth)
    inline_leaf_state = row.folded is None and row.marked is None and bool(row.state_glyph)
    if row.folded is True:
        w += cell_len(f"{glyphs.expand_closed} ")
    elif row.folded is False:
        w += cell_len(f"{glyphs.expand_open} ")
    elif inline_leaf_state:
        w += cell_len(f"{row.state_glyph} ")
    else:
        w += 2
    if row.marked is True:
        w += cell_len(f"{glyphs.done_dot} ")
    elif row.marked is False:
        w += cell_len(f"{glyphs.idle} ")
    if row.state_glyph and not inline_leaf_state:
        w += cell_len(f"{row.state_glyph} ")
    return w


def _format_sheet_row(
    row: SheetRow,
    *,
    selected: bool,
    meta_col: int,
    cols: int,
    glyphs: GlyphSet,
    no_color: bool,
    right_pad: int = 0,
) -> Text:
    safe_cols = max(4, cols)
    content_cols = max(4, safe_cols - max(0, right_pad))
    cursor_s = resolve_style("row.cursor", no_color=no_color)
    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("muted" if row.dim else "text", no_color=no_color)

    line = Text()
    indent = "  " * max(0, row.depth)
    if indent:
        line.append(indent, style=cursor_s if selected else muted_s)

    # Honest fold indicator: ONLY when row.folded is explicitly bool
    inline_leaf_state = row.folded is None and row.marked is None and bool(row.state_glyph)
    if row.folded is True:
        line.append(f"{glyphs.expand_closed} ", style=cursor_s if selected else muted_s)
    elif row.folded is False:
        line.append(f"{glyphs.expand_open} ", style=cursor_s if selected else muted_s)
    elif inline_leaf_state:
        st_s = cursor_s if selected else resolve_style(row.state_slot, no_color=no_color)
        line.append(f"{row.state_glyph} ", style=st_s)
    else:
        lead = f"{glyphs.menu_cursor} " if (selected and no_color) else "  "
        line.append(lead, style=cursor_s if selected else text_s)

    if row.marked is True:
        mark_s = cursor_s if selected else resolve_style("role.user_strong", no_color=no_color)
        line.append(f"{glyphs.done_dot} ", style=mark_s)
    elif row.marked is False:
        line.append(f"{glyphs.idle} ", style=cursor_s if selected else muted_s)

    if row.state_glyph and not inline_leaf_state:
        st_s = cursor_s if selected else resolve_style(row.state_slot, no_color=no_color)
        line.append(f"{row.state_glyph} ", style=st_s)

    line.append(row.label, style=cursor_s if selected else text_s)
    if row.badge or row.meta:
        cur_col = cell_len(line.plain)
        pad_spaces = max(2, meta_col - cur_col)
        line.append(" " * pad_spaces, style=cursor_s if selected else text_s)

    if row.badge:
        b_s = cursor_s if selected else resolve_style(row.badge_slot, no_color=no_color)
        line.append(f"{row.badge}  ", style=b_s)

    trail = row.trail
    trail_w = cell_len(trail) if trail else 0
    show_trail = bool(trail) and content_cols >= trail_w + 6
    if show_trail and cols < 48 and not selected and row.trail_slot == "muted":
        show_trail = False
    left_limit = (content_cols - trail_w - 2) if show_trail else content_cols

    has_caret = False
    if row.meta:
        cur_len = cell_len(line.plain)
        rem = left_limit - cur_len
        if rem >= 4:
            meta_style = cursor_s if selected else resolve_style(row.meta_slot, no_color=no_color)
            if CARET_SENTINEL in row.meta:
                has_caret = True
                before, _, after = row.meta.partition(CARET_SENTINEL)
                if cell_len(before) + cell_len(after) <= rem:
                    if before:
                        line.append(before, style=meta_style)
                    line.append(CARET_SENTINEL)
                    if after:
                        line.append(after, style=meta_style)
                else:
                    vis_before = _left_elide_cells(before, max(1, rem - 1), glyphs.elision)
                    after_budget = max(0, rem - cell_len(vis_before))
                    vis_after = (
                        truncate_text_cells(Text(after), after_budget).plain
                        if after and after_budget > 0
                        else ""
                    )
                    if vis_before:
                        line.append(vis_before, style=meta_style)
                    line.append(CARET_SENTINEL)
                    if vis_after:
                        line.append(vis_after, style=meta_style)
            else:
                if row.elide_meta_left:
                    meta_trimmed = _left_elide_cells(row.meta, rem, glyphs.elision)
                else:
                    meta_trimmed = truncate_text_cells(Text(row.meta), rem).plain
                line.append(meta_trimmed, style=meta_style)

    caret_extra = 1 if has_caret and CARET_SENTINEL in line.plain else 0
    if show_trail:
        fitted = truncate_text_cells(line, left_limit + caret_extra)
        cur_w = cell_len(fitted.plain.replace(CARET_SENTINEL, ""))
        gap = max(2, content_cols - cur_w - trail_w)
        fitted.append(" " * gap, style=cursor_s if selected else "")
        trail_s = cursor_s if selected else resolve_style(row.trail_slot, no_color=no_color)
        fitted.append(trail, style=trail_s)
        final_w = cell_len(fitted.plain.replace(CARET_SENTINEL, ""))
        if final_w < safe_cols:
            if selected:
                fitted.append(" " * (safe_cols - final_w), style=cursor_s)
            elif right_pad > 0:
                fitted.append(" " * (safe_cols - final_w))
        return fitted

    fitted = truncate_text_cells(line, content_cols + caret_extra)
    if selected:
        cur_w = cell_len(fitted.plain.replace(CARET_SENTINEL, ""))
        if cur_w < safe_cols:
            fitted.append(" " * (safe_cols - cur_w), style=cursor_s)
    return fitted


def _is_grapheme_continuation(ch: str) -> bool:
    cp = ord(ch)
    return (
        unicodedata.combining(ch) != 0
        or 0xFE00 <= cp <= 0xFE0F
        or 0xE0100 <= cp <= 0xE01EF
        or cp == 0x200D
        or 0x1F3FB <= cp <= 0x1F3FF
    )


def _left_elide_cells(text: str, max_cells: int, elision: str) -> str:
    """Keep the trailing cells of ``text``, prepending ``elision`` when truncated."""
    if max_cells <= 0:
        return ""
    if cell_len(text) <= max_cells:
        return text
    el_w = cell_len(elision)
    if max_cells <= el_w:
        return truncate_text_cells(Text(elision), max_cells).plain

    n = len(text)
    cut_idx = 0
    while cut_idx < n and cell_len(f"{elision}{text[cut_idx:]}") > max_cells:
        cut_idx += 1
        while cut_idx < n:
            ch = text[cut_idx]
            if _is_grapheme_continuation(ch):
                was_zwj = ord(ch) == 0x200D
                cut_idx += 1
                if was_zwj and cut_idx < n:
                    cut_idx += 1
            else:
                break

    if cut_idx > 0 and cut_idx < n:
        # Snap past nearby whitespace (within <= 8 cells) so words aren't clipped mid-token
        scan_end = min(n, cut_idx + 9)
        for ws_idx in range(cut_idx, scan_end):
            if text[ws_idx].isspace() and cell_len(text[cut_idx:ws_idx]) <= 8:
                after_ws = ws_idx
                while after_ws < n and text[after_ws].isspace():
                    after_ws += 1
                if after_ws < n:
                    snapped = f"{elision} {text[after_ws:]}"
                    if cell_len(snapped) <= max_cells:
                        return snapped
                break

    return f"{elision}{text[cut_idx:]}"


def _fit_hints_cells(hints: str, max_width: int) -> str:
    """Shed lower-priority `` · `` hint segments whole while preserving commit/cancel anchors."""
    if max_width <= 0 or " · " not in hints:
        return hints
    parts = hints.split(" · ")
    if max_width < 46:
        compacted: list[str] = []
        for p in parts:
            low_p = p.strip().lower()
            if low_p.startswith("ctrl+o "):
                compacted.append("^o open")
            elif low_p.startswith("ctrl+y "):
                compacted.append("^y copy")
            else:
                compacted.append(p)
        parts = compacted
    joined = " · ".join(parts)
    if cell_len(joined) <= max_width:
        return joined
    kept = list(range(len(parts)))

    def _prio(seg: str) -> int:
        low = seg.strip().lower()
        if (
            low.startswith(("enter", "⏎", "esc", "ctrl+s"))
            or " enter" in low
            or " ⏎" in low
            or " esc" in low
            or "ctrl+s" in low
        ):
            return 5
        if low.startswith(("n deny", "ctrl+o", "^o ", "ctrl+y", "^y ", "alt+⏎", "alt+enter")):
            return 4
        if low.startswith(("↑↓", "space")):
            return 3
        if low.startswith(("a always", "←→", "tab")):
            return 2
        if low.startswith(("pgdn", "pgup", "?")):
            return 1
        if low.startswith("alt+"):
            return 0
        return 3

    while len(kept) > 1:
        candidate = " · ".join(parts[i] for i in kept)
        if cell_len(candidate) <= max_width:
            return candidate
        drop_pos: int | None = None
        drop_prio = 5
        for pos, idx in enumerate(kept):
            p = _prio(parts[idx])
            if p < 5 and (drop_pos is None or p <= drop_prio):
                drop_prio = p
                drop_pos = pos
        if drop_pos is None:
            return candidate
        kept.pop(drop_pos)

    return " · ".join(parts[i] for i in kept)


def _fit_meta_segments(
    meta: str,
    max_width: int,
    *,
    allow_truncate_first: bool = False,
) -> str:
    """Keep whole `` · ``-separated segments from left to right that fit within ``max_width``."""
    if not meta or max_width <= 0:
        return ""
    if cell_len(meta) <= max_width:
        return meta
    if " · " in meta:
        parts = meta.split(" · ")
        while parts:
            candidate = " · ".join(parts)
            if cell_len(candidate) <= max_width:
                return candidate
            parts.pop()
    if allow_truncate_first:
        return truncate_text_cells(Text(meta), max_width).plain
    return ""


def _render_tabs_strip(
    tabs: Sequence[SheetTab],
    active_tab: int,
    max_width: int,
    *,
    glyphs: GlyphSet,
    no_color: bool,
) -> Text:
    """Render a compact horizontal tab strip windowed around ``active_tab``."""
    if not tabs or max_width <= 0:
        return Text()
    strong_s = resolve_style("strong", no_color=no_color)
    muted_s = resolve_style("muted", no_color=no_color)
    active_idx = max(0, min(active_tab, len(tabs) - 1))

    rendered: list[Text] = []
    widths: list[int] = []
    for idx, tab in enumerate(tabs):
        tok = Text()
        if idx == active_idx:
            inner = f"{tab.label} {tab.badge}" if tab.badge else tab.label
            tok.append(f"[{inner}]", style=strong_s)
        else:
            tok.append(tab.label, style=muted_s)
            if tab.badge:
                badge_s = resolve_style(tab.badge_slot, no_color=no_color)
                tok.append(f" {tab.badge}", style=badge_s)
        rendered.append(tok)
        widths.append(cell_len(tok.plain))

    sep = " · "
    sep_w = cell_len(sep)
    total_w = sum(widths) + sep_w * (len(rendered) - 1)
    if total_w <= max_width:
        out = Text()
        for idx, tok in enumerate(rendered):
            if idx > 0:
                out.append(sep, style=muted_s)
            out.append_text(tok)
        return out

    lo = active_idx
    hi = active_idx
    left_el = f"{glyphs.elision} "
    right_el = f" {glyphs.elision}"
    left_el_w = cell_len(left_el)
    right_el_w = cell_len(right_el)

    def _win_w(l_idx: int, h_idx: int) -> int:
        w = sum(widths[l_idx : h_idx + 1]) + sep_w * (h_idx - l_idx)
        if l_idx > 0:
            w += left_el_w
        if h_idx < len(rendered) - 1:
            w += right_el_w
        return w

    while True:
        grew = False
        if hi + 1 < len(rendered) and _win_w(lo, hi + 1) <= max_width:
            hi += 1
            grew = True
        if lo - 1 >= 0 and _win_w(lo - 1, hi) <= max_width:
            lo -= 1
            grew = True
        if not grew:
            break

    out = Text()
    if lo > 0:
        out.append(left_el, style=muted_s)
    for idx in range(lo, hi + 1):
        if idx > lo:
            out.append(sep, style=muted_s)
        out.append_text(rendered[idx])
    if hi < len(rendered) - 1:
        out.append(right_el, style=muted_s)
    return truncate_text_cells(out, max(1, max_width))


def _layout_list_body(
    frame: SheetFrame,
    *,
    width: int,
    height: int,
    glyphs: GlyphSet,
    no_color: bool,
    center_cursor: bool = False,
    right_pad: int = 0,
) -> list[tuple[Text, bool]]:
    """Lay out the scrollable row list of ``frame`` into ``(width, height)``."""
    if frame.input_value is not None or height <= 0:
        return []
    muted_s = resolve_style("muted", no_color=no_color)
    body_lines: list[tuple[Text, bool]] = []
    total = len(frame.rows)
    if total == 0:
        body_lines.append(
            (truncate_text_cells(Text(f"  {frame.empty_message}", style=muted_s), width), False)
        )
        return body_lines[:height]

    sel = frame.cursor if 0 <= frame.cursor < total else -1
    anchor = max(0, sel)
    wrap_width = max(4, width - max(0, right_pad))

    def _compute_meta_col(rows_slice: Sequence[SheetRow]) -> int:
        max_col = max(
            (_row_prefix_width(r, glyphs=glyphs) + cell_len(r.label) for r in rows_slice),
            default=0,
        )
        return min(max(12, wrap_width // 2), max_col + 2)

    cand_lo = max(0, anchor - height)
    cand_hi = min(total, anchor + height + 1)
    prov_meta_col = _compute_meta_col(frame.rows[cand_lo:cand_hi])

    def _wrap_row_lines(r: SheetRow, meta_col: int) -> list[str]:
        lead_slot = f"{r.state_glyph} " if r.state_glyph else "  "
        lead_str = ("  " * max(0, r.depth)) + lead_slot
        cur_w = cell_len(f"{lead_str}{r.label}")
        lbl_padded = r.label + (" " * max(2, meta_col - cur_w))
        first_pref = f"{lead_str}{lbl_padded}"
        cont_pref = " " * min(wrap_width // 3, cell_len(first_pref))
        return _wrap_plain_with_indent(
            r.meta, width=wrap_width, first_prefix=first_pref, rest_prefix=cont_pref
        )[:3]

    row_heights: dict[int, int] = {}

    def _row_height(idx: int) -> int:
        if idx in row_heights:
            return row_heights[idx]
        r = frame.rows[idx]
        if r.wrap_meta and r.meta and idx != sel:
            h = len(_wrap_row_lines(r, prov_meta_col))
        else:
            h = 1
        row_heights[idx] = h
        return h

    def _expand_window(line_budget: int) -> tuple[int, int]:
        lo = anchor
        hi = anchor
        used = min(line_budget, _row_height(anchor))
        if center_cursor:
            while True:
                grew = False
                if lo - 1 >= 0:
                    h_prev = _row_height(lo - 1)
                    if used + h_prev <= line_budget:
                        lo -= 1
                        used += h_prev
                        grew = True
                if hi + 1 < total:
                    h_next = _row_height(hi + 1)
                    if used + h_next <= line_budget:
                        hi += 1
                        used += h_next
                        grew = True
                if not grew:
                    break
        else:
            while lo - 1 >= 0:
                h_prev = _row_height(lo - 1)
                if used + h_prev <= line_budget:
                    lo -= 1
                    used += h_prev
                else:
                    break
            while hi + 1 < total:
                h_next = _row_height(hi + 1)
                if used + h_next <= line_budget:
                    hi += 1
                    used += h_next
                else:
                    break
        return lo, hi

    lo, hi = _expand_window(height)
    has_more = lo > 0 or hi < total - 1
    if has_more and height >= 3:
        list_budget = height - 1
        lo, hi = _expand_window(list_budget)
    else:
        list_budget = height

    shown = frame.rows[lo : hi + 1]
    meta_col = _compute_meta_col(shown)
    for abs_idx in range(lo, hi + 1):
        r = frame.rows[abs_idx]
        is_sel = abs_idx == sel
        if r.wrap_meta and r.meta and not is_sel:
            wrapped_meta = _wrap_row_lines(r, meta_col)
            st_slot = r.meta_slot if r.meta_slot != "muted" else r.state_slot
            st_style = resolve_style(st_slot, no_color=no_color)
            rem_lines = list_budget - len(body_lines)
            for w_i, w_ln in enumerate(wrapped_meta[: max(1, rem_lines)]):
                body_lines.append((Text(w_ln, style=st_style if w_i == 0 else muted_s), False))
        else:
            formatted_row = _format_sheet_row(
                r,
                selected=is_sel,
                meta_col=meta_col,
                cols=width,
                glyphs=glyphs,
                no_color=no_color,
                right_pad=right_pad,
            )
            body_lines.append((formatted_row, CARET_SENTINEL in formatted_row.plain))
    if has_more and len(body_lines) < height:
        above = lo
        below = max(0, total - (hi + 1))
        more_parts: list[str] = []
        if above:
            more_parts.append(f"↑{above}")
        if below:
            more_parts.append(f"↓{below} more")
        if more_parts:
            body_lines.append(
                (
                    truncate_text_cells(
                        Text(f"  {glyphs.elision} {' · '.join(more_parts)}", style=muted_s),
                        width,
                    ),
                    False,
                )
            )
    return body_lines[:height]


def _layout_detail_lines(
    detail: SheetDetail,
    *,
    width: int,
    height: int,
    glyphs: GlyphSet,
    no_color: bool,
    is_drawer: bool,
    full_pane: bool = False,
) -> list[Text]:
    """Lay out ``detail`` header and windowed content lines into ``(width, height)``."""
    if width <= 0 or height <= 0:
        return []
    edge_s = resolve_style("code.edge", no_color=no_color)
    strong_s = resolve_style("strong", no_color=no_color)
    muted_s = resolve_style("muted", no_color=no_color)
    rule_unit = glyphs.turn_rule[0] if glyphs.turn_rule else "─"

    out: list[Text] = []
    if is_drawer:
        hdr = Text()
        hdr.append(f"  {rule_unit * 2}", style=edge_s)
        if detail.title:
            hdr.append(" ", style=edge_s)
            hdr.append(detail.title, style=strong_s)
        if detail.meta:
            sep_str = f" {rule_unit * 2} "
            meta_avail = width - cell_len(hdr.plain) - cell_len(sep_str)
            fitted_meta = _fit_meta_segments(
                detail.meta, meta_avail, allow_truncate_first=not bool(detail.title)
            )
            if fitted_meta:
                hdr.append(sep_str, style=edge_s)
                hdr.append(fitted_meta, style=muted_s)
        hdr.append(" ", style=edge_s)
        rem_fill = width - cell_len(hdr.plain)
        if rem_fill > 0:
            hdr.append(rule_unit * max(2, rem_fill), style=edge_s)
        out.append(truncate_text_cells(hdr, width))
    elif (detail.title or detail.meta) and height >= 2:
        hdr = Text()
        if detail.title:
            hdr.append(detail.title, style=strong_s)
        if detail.meta:
            cur_w = cell_len(hdr.plain)
            if cur_w == 0:
                fitted_meta = _fit_meta_segments(detail.meta, width, allow_truncate_first=True)
                if fitted_meta:
                    hdr.append(fitted_meta, style=muted_s)
            else:
                meta_avail = width - cur_w - 2
                fitted_meta = _fit_meta_segments(detail.meta, meta_avail)
                if fitted_meta:
                    meta_w = cell_len(fitted_meta)
                    hdr.append(" " * max(2, width - cur_w - meta_w))
                    hdr.append(fitted_meta, style=muted_s)
        out.append(truncate_text_cells(hdr, width))

    content_h = height - len(out)
    if content_h <= 0:
        return out[:height]

    all_lines = list(detail.lines)
    needs_indicator = content_h >= 2 and len(all_lines) > content_h
    visible_count = (content_h - 1) if needs_indicator else content_h
    max_scroll = max(0, len(all_lines) - visible_count)
    scroll = max(0, min(detail.scroll, max_scroll))
    indent = "  " if (is_drawer or full_pane) else ""
    scroll_hint = "↑↓ scroll" if full_pane else "Alt+↑↓"

    for ln in all_lines[scroll : scroll + visible_count]:
        if indent:
            row_ln = Text(indent)
            row_ln.append_text(ln)
            out.append(truncate_text_cells(row_ln, width))
        else:
            out.append(truncate_text_cells(ln, width))

    if needs_indicator:
        remaining = max(0, len(all_lines) - (scroll + visible_count))
        if scroll == 0 and remaining > 0:
            ind = f"{glyphs.elision} ↓{remaining} more · {scroll_hint}"
            if cell_len(f"{indent}{ind}") > width:
                ind = f"{glyphs.elision} ↓{remaining} more"
        elif scroll > 0 and remaining > 0:
            ind = f"{glyphs.elision} ↑{scroll} · ↓{remaining} more"
        else:
            ind = f"{glyphs.elision} ↑{scroll}"
        out.append(truncate_text_cells(Text(f"{indent}{ind}", style=muted_s), width))

    return out[:height]


def layout_frame(
    frame: SheetFrame,
    cols: int,
    max_rows: int,
    *,
    glyphs: GlyphSet | None = None,
    no_color: bool = False,
) -> list[tuple[Text, bool]]:
    """Render ``frame`` into ``(line_text, has_caret)`` pairs within ``(cols, max_rows)``."""
    g = glyphs or resolve_glyph_set()
    safe_cols = max(12, cols - 1)
    budget = max(4, max_rows)

    muted_s = resolve_style("muted", no_color=no_color)
    text_s = resolve_style("text", no_color=no_color)
    edge_s = resolve_style("code.edge", no_color=no_color)

    header_lines: list[tuple[Text, bool]] = []
    query_lines: list[tuple[Text, bool]] = []
    tab_lines: list[tuple[Text, bool]] = []
    input_lines: list[tuple[Text, bool]] = []
    echo_lines: list[tuple[Text, bool]] = []
    status_lines: list[tuple[Text, bool]] = []
    hint_lines: list[tuple[Text, bool]] = []

    if frame.show_header and frame.title:
        header_lines.append(
            (
                _build_sheet_header_rule(
                    frame.title,
                    frame.summary,
                    cols=safe_cols,
                    glyphs=g,
                    no_color=no_color,
                ),
                False,
            )
        )

    tabs_rendered_inline = False
    if frame.query is not None:
        q_line = Text()
        q_line.append("  filter: ", style=muted_s)
        if frame.query:
            q_line.append(frame.query, style=text_s)
            q_line.append(CARET_SENTINEL)
        else:
            q_line.append(CARET_SENTINEL)
            q_line.append(frame.query_placeholder, style=muted_s)

        if frame.tabs and cols >= 96:
            q_vis_w = cell_len(q_line.plain.replace(CARET_SENTINEL, ""))
            full_tabs = _render_tabs_strip(
                frame.tabs, frame.active_tab, safe_cols, glyphs=g, no_color=no_color
            )
            tabs_w = cell_len(full_tabs.plain)
            if q_vis_w + 2 + tabs_w <= safe_cols:
                q_line.append(" " * (safe_cols - q_vis_w - tabs_w))
                q_line.append_text(full_tabs)
                tabs_rendered_inline = True

        query_lines.append((truncate_text_cells(q_line, safe_cols + 1), True))

    if frame.tabs and not tabs_rendered_inline:
        tab_line = Text("  ")
        tab_line.append_text(
            _render_tabs_strip(
                frame.tabs,
                frame.active_tab,
                max(8, safe_cols - 2),
                glyphs=g,
                no_color=no_color,
            )
        )
        tab_lines.append((truncate_text_cells(tab_line, safe_cols), False))

    if frame.input_value is not None:
        val, caret = frame.input_value
        clamped = max(0, min(caret, len(val)))
        prefix_str = f"  {g.prompt} "
        avail = max(6, safe_cols - cell_len(prefix_str) - 1)
        if len(val) <= avail:
            vis_before = val[:clamped]
            vis_after = val[clamped:]
            left_elide = ""
            right_elide = ""
        else:
            win_w = max(4, avail - 2)
            win_start = max(0, min(clamped - (win_w * 2 // 3), len(val) - win_w))
            win_end = min(len(val), win_start + win_w)
            left_elide = g.elision if win_start > 0 else ""
            right_elide = g.elision if win_end < len(val) else ""
            vis_before = val[win_start:clamped]
            vis_after = val[clamped:win_end]
        inp_line = Text()
        inp_line.append(prefix_str, style=resolve_style("role.user_strong", no_color=no_color))
        if left_elide:
            inp_line.append(left_elide, style=muted_s)
        if vis_before:
            inp_line.append(vis_before, style=text_s)
        inp_line.append(CARET_SENTINEL)
        if vis_after:
            inp_line.append(vis_after, style=text_s)
        elif not val and frame.input_placeholder:
            ph_fit = truncate_text_cells(Text(frame.input_placeholder), max(4, avail - 1)).plain
            inp_line.append(ph_fit, style=muted_s)
        if right_elide:
            inp_line.append(right_elide, style=muted_s)
        input_lines.append((inp_line, True))

    if frame.echo:
        echo_prefix = f"  {frame.echo_label} " if frame.echo_label else "  "
        echo_avail = max(4, safe_cols - cell_len(echo_prefix))
        elided_echo = _left_elide_cells(frame.echo, echo_avail, g.elision)
        echo_line = Text()
        echo_line.append(echo_prefix, style=muted_s)
        echo_line.append(elided_echo, style=text_s)
        echo_lines.append((truncate_text_cells(echo_line, safe_cols), False))

    if frame.status:
        st_slot = {
            "info": "muted",
            "warning": "state.attention",
            "error": "state.fail",
        }.get(frame.status_kind, "muted")
        st_glyph = {
            "info": g.done_dot,
            "warning": g.needs_you,
            "error": g.fail,
        }.get(frame.status_kind, g.done_dot)
        st_style = resolve_style(st_slot, no_color=no_color)
        wrapped_st = _wrap_plain_with_indent(
            frame.status, width=safe_cols, first_prefix=f"  {st_glyph} ", rest_prefix="    "
        )
        for st_ln in wrapped_st[:3]:
            status_lines.append((Text(st_ln, style=st_style), False))

    if frame.hints:
        fitted_hints = _fit_hints_cells(frame.hints, max(4, safe_cols - 2))
        hint_line = Text(f"  {fitted_hints}", style=muted_s)
        hint_lines.append((truncate_text_cells(hint_line, safe_cols), False))

    min_body = 0 if frame.input_value is not None else 1
    max_chrome = max(0, budget - min_body)

    def _chrome_count() -> int:
        return (
            len(header_lines)
            + len(query_lines)
            + len(tab_lines)
            + len(input_lines)
            + len(echo_lines)
            + len(status_lines)
            + len(hint_lines)
        )

    for bucket in (echo_lines, tab_lines, status_lines, hint_lines, header_lines):
        if _chrome_count() <= max_chrome:
            break
        bucket.clear()

    top_lines = [*header_lines, *query_lines, *tab_lines, *input_lines]
    bottom_lines = [*echo_lines, *status_lines, *hint_lines]
    avail_mid = max(0, budget - len(top_lines) - len(bottom_lines))

    if frame.detail is None:
        rule_unit = g.turn_rule[0] if g.turn_rule else "─"
        preview_lines: list[tuple[Text, bool]] = []
        if frame.preview and avail_mid >= 6:
            share = min(0.75, max(0.15, frame.preview_share))
            max_prev = min(len(frame.preview), max(2, round(avail_mid * share)))
            sep = Text(f"  {rule_unit * max(4, safe_cols - 4)}", style=edge_s)
            preview_lines.append((truncate_text_cells(sep, safe_cols), False))
            for p_ln in frame.preview[:max_prev]:
                pref = Text("  ")
                pref.append_text(p_ln)
                preview_lines.append((truncate_text_cells(pref, safe_cols), False))

        if len(preview_lines) >= avail_mid:
            preview_lines = []
        body_budget = max(1, avail_mid - len(preview_lines))
        body_lines = _layout_list_body(
            frame,
            width=safe_cols,
            height=body_budget,
            glyphs=g,
            no_color=no_color,
            center_cursor=False,
        )
        trimmed_mid = [*body_lines[:body_budget], *preview_lines][:avail_mid]
        return [*top_lines, *trimmed_mid, *bottom_lines][:budget]

    # Stacked full-width input + detail drawer at ALL widths (e.g. ToolReviewSheet note mode)
    if frame.input_value is not None:
        drawer_lines = [
            (ln, False)
            for ln in _layout_detail_lines(
                frame.detail,
                width=safe_cols,
                height=avail_mid,
                glyphs=g,
                no_color=no_color,
                is_drawer=True,
            )
        ]
        return [*top_lines, *drawer_lines[:avail_mid], *bottom_lines][:budget]

    # Full-pane detail view (no list rows / split pane — uses the entire sheet width)
    if not frame.rows and not frame.empty_message:
        full_lines = [
            (ln, False)
            for ln in _layout_detail_lines(
                frame.detail,
                width=safe_cols,
                height=avail_mid,
                glyphs=g,
                no_color=no_color,
                is_drawer=False,
                full_pane=True,
            )
        ]
        return [*top_lines, *full_lines[:avail_mid], *bottom_lines][:budget]

    if cols >= 96:
        left_w = max(36, min(safe_cols - 34, int(safe_cols * 0.44)))
        right_w = max(8, safe_cols - left_w - 3)
        gutter = " | " if g.rail == "|" else " │ "
        left_lines = _layout_list_body(
            frame,
            width=left_w,
            height=avail_mid,
            glyphs=g,
            no_color=no_color,
            center_cursor=True,
            right_pad=1,
        )
        right_lines = _layout_detail_lines(
            frame.detail,
            width=right_w,
            height=avail_mid,
            glyphs=g,
            no_color=no_color,
            is_drawer=False,
        )
        n_mid = min(avail_mid, max(len(left_lines), len(right_lines)))
        split_mid: list[tuple[Text, bool]] = []
        for idx in range(n_mid):
            if idx < len(left_lines):
                l_txt, l_caret = left_lines[idx]
                l_fit = truncate_text_cells(l_txt, left_w)
            else:
                l_fit, l_caret = Text(""), False
            pad = left_w - cell_len(l_fit.plain)
            combined = Text()
            combined.append_text(l_fit)
            if pad > 0:
                combined.append(" " * pad)
            combined.append(gutter, style=edge_s)
            if idx < len(right_lines):
                combined.append_text(truncate_text_cells(right_lines[idx], right_w))
            split_mid.append((combined, l_caret))
        return [*top_lines, *split_mid, *bottom_lines][:budget]

    # Narrow (<48 cols): shed optional browse detail, but keep safety detail (keep_at_narrow=True)
    if cols < 48 and not frame.detail.keep_at_narrow:
        narrow_body = _layout_list_body(
            frame,
            width=safe_cols,
            height=max(1, avail_mid),
            glyphs=g,
            no_color=no_color,
            center_cursor=True,
        )
        return [*top_lines, *narrow_body[:avail_mid], *bottom_lines][:budget]

    if cols < 48:
        narrow_list: list[tuple[Text, bool]] = []
        total_rows = len(frame.rows)
        if total_rows > 0:
            sel = frame.cursor if 0 <= frame.cursor < total_rows else 0
            focused_row = frame.rows[sel]
            meta_col = min(
                max(10, safe_cols // 2),
                _row_prefix_width(focused_row, glyphs=g) + cell_len(focused_row.label) + 2,
            )
            formatted_focus = _format_sheet_row(
                focused_row,
                selected=True,
                meta_col=meta_col,
                cols=safe_cols,
                glyphs=g,
                no_color=no_color,
            )
            narrow_list.append((formatted_focus, CARET_SENTINEL in formatted_focus.plain))
            if total_rows > 1 and avail_mid >= 4:
                above = sel
                below = max(0, total_rows - sel - 1)
                ind_parts: list[str] = []
                if above:
                    ind_parts.append(f"↑{above}")
                if below:
                    ind_parts.append(f"↓{below}")
                if ind_parts:
                    narrow_list.append(
                        (
                            truncate_text_cells(
                                Text(f"  {g.elision} {' '.join(ind_parts)}", style=muted_s),
                                safe_cols,
                            ),
                            False,
                        )
                    )
        drawer_h = max(0, avail_mid - len(narrow_list))
        drawer_lines = (
            [
                (ln, False)
                for ln in _layout_detail_lines(
                    frame.detail,
                    width=safe_cols,
                    height=drawer_h,
                    glyphs=g,
                    no_color=no_color,
                    is_drawer=True,
                )
            ]
            if drawer_h >= 2
            else []
        )
        stacked_narrow = [*narrow_list, *drawer_lines][:avail_mid]
        return [*top_lines, *stacked_narrow, *bottom_lines][:budget]

    # Mid-width stacked drawer (48 <= cols < 96)
    if avail_mid < 8:
        narrow_body = _layout_list_body(
            frame,
            width=safe_cols,
            height=max(1, avail_mid),
            glyphs=g,
            no_color=no_color,
            center_cursor=True,
        )
        return [*top_lines, *narrow_body[:avail_mid], *bottom_lines][:budget]

    if not frame.rows:
        list_h = 1
    else:
        target_list = max(3, avail_mid * 2 // 5)
        if len(frame.rows) < target_list:
            list_h = len(frame.rows)
        else:
            list_h = min(target_list, avail_mid - 2)
    drawer_h = max(0, avail_mid - list_h)
    list_lines = _layout_list_body(
        frame,
        width=safe_cols,
        height=list_h,
        glyphs=g,
        no_color=no_color,
        center_cursor=True,
    )
    drawer_lines = [
        (ln, False)
        for ln in _layout_detail_lines(
            frame.detail,
            width=safe_cols,
            height=drawer_h,
            glyphs=g,
            no_color=no_color,
            is_drawer=True,
        )
    ]
    stacked_mid = [*list_lines, *drawer_lines][:avail_mid]
    return [*top_lines, *stacked_mid, *bottom_lines][:budget]


class SheetHost(Generic[T]):
    """Lifecycle controller driving an ``InteractiveSheet`` with tracked async effect tasks."""

    def __init__(
        self,
        sheet: InteractiveSheet[T],
        *,
        on_redraw: Callable[[], None] | None = None,
        on_receipt: Callable[[str], None] | None = None,
        on_finish: Callable[[T | None], None] | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        arm_delay_s: float = 0.0,
    ) -> None:
        self.sheet = sheet
        self._on_redraw: Callable[[], None] = on_redraw or (lambda: None)
        self._on_receipt = on_receipt
        self._on_finish = on_finish
        effective_loop = loop or asyncio.get_running_loop()
        self.future: asyncio.Future[T | None] = effective_loop.create_future()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False
        self._effect_error = ""
        self._armed_at: float = time.monotonic() + float(arm_delay_s) if arm_delay_s > 0.0 else 0.0
        self._arm_timer: asyncio.TimerHandle | None = None
        if arm_delay_s > 0.0:
            self._arm_timer = effective_loop.call_later(float(arm_delay_s), self._on_arm_expired)
        bind_finish = getattr(sheet, "set_finish_callback", None)
        if callable(bind_finish):
            bind_finish(self.finish)
        init_effect_fn = getattr(sheet, "initial_effect", None)
        if callable(init_effect_fn):
            init_eff = init_effect_fn()
            if init_eff is not None:
                self._spawn_effect(init_eff)

    def _on_arm_expired(self) -> None:
        self._arm_timer = None
        if not self._closed:
            self._on_redraw()

    def is_armed(self) -> bool:
        """Return True once the type-ahead arming window has elapsed."""
        return self._armed_at <= 0.0 or time.monotonic() >= self._armed_at

    @property
    def closed(self) -> bool:
        return self._closed

    def frame(self) -> SheetFrame:
        f = self.sheet.frame()
        if self._effect_error and not f.status:
            return replace(f, status=self._effect_error, status_kind="error")
        if not self.is_armed() and not f.status:
            return replace(f, status="input paused briefly", status_kind="info")
        return f

    def handle_event(self, event: InputEvent) -> bool:
        """Forward ``event`` to the sheet. Returns True if consumed."""
        if self._closed:
            return False
        if not self.is_armed():
            if isinstance(event, (TextEvent, PasteEvent)):
                return True
            if isinstance(event, KeyEvent) and event.name in ("enter", "ctrl_x"):
                return True
        self._effect_error = ""
        if isinstance(event, TextEvent) and len(event.text) > 1:
            consumed = False
            for ch in event.text:
                if self._closed:
                    break
                step = self.sheet.handle(TextEvent(ch))
                if step is None:
                    continue
                consumed = True
                if step.effect is not None:
                    self._spawn_effect(step.effect)
                if step.done:
                    self.finish(step.result, receipt=step.receipt)
                    return True
            if consumed:
                self._on_redraw()
            return consumed
        step = self.sheet.handle(event)
        if step is None:
            return False
        if step.effect is not None:
            self._spawn_effect(step.effect)
        if step.done:
            self.finish(step.result, receipt=step.receipt)
        else:
            self._on_redraw()
        return True

    def _spawn_effect(self, factory: Callable[[], Awaitable[None]]) -> None:
        async def _runner() -> None:
            try:
                await factory()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                err_hook = getattr(self.sheet, "on_effect_error", None)
                if callable(err_hook):
                    err_hook(exc)
                else:
                    self._effect_error = str(exc)
            finally:
                if not self._closed:
                    self._on_redraw()

        task = asyncio.create_task(_runner())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def finish(self, result: T | None, *, receipt: str | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        if self._arm_timer is not None:
            self._arm_timer.cancel()
            self._arm_timer = None
        cur_task = asyncio.current_task()
        for t in list(self._tasks):
            if t is not cur_task and not t.done():
                t.cancel()
        self._tasks.clear()
        if receipt and self._on_receipt is not None:
            self._on_receipt(receipt)
        if not self.future.done():
            self.future.set_result(result)
        if self._on_finish is not None:
            self._on_finish(result)
        self._on_redraw()


@dataclass(frozen=True, slots=True)
class ListItem(Generic[T]):
    key: str
    label: str
    value: T
    meta: str = ""
    search_blob: str = ""
    preview: tuple[Text, ...] = ()


class ListSheet(Generic[T]):
    """Filterable single-select sheet (powers ``prompt_selection`` and ``CopyPicker``)."""

    def __init__(
        self,
        title: str,
        items: Sequence[ListItem[T]],
        *,
        allow_cancel: bool = True,
        default_key: str | None = None,
        hints: str | None = None,
        receipt_fn: Callable[[ListItem[T]], str | None] | None = None,
    ) -> None:
        self.title = title
        self._all = list(items)
        self._filtered = list(items)
        self._query = ""
        self._allow_cancel = allow_cancel
        self._receipt_fn = receipt_fn
        self._cursor = 0
        if default_key is not None:
            for i, it in enumerate(self._filtered):
                if it.key == default_key:
                    self._cursor = i
                    break
        self._status = ""
        self._hints = hints or (
            "↑↓ move · type to filter · ⏎ select" + (" · esc cancel" if allow_cancel else "")
        )

    def _refilter(self) -> None:
        q = self._query.strip().casefold()
        if not q:
            self._filtered = list(self._all)
        else:
            terms = q.split()
            self._filtered = [
                it
                for it in self._all
                if all(
                    t in it.label.casefold()
                    or t in it.meta.casefold()
                    or t in it.search_blob.casefold()
                    for t in terms
                )
            ]
        self._cursor = 0

    def frame(self) -> SheetFrame:
        rows = [SheetRow(key=it.key, label=it.label, meta=it.meta) for it in self._filtered]
        preview: Sequence[Text] = ()
        if self._filtered and 0 <= self._cursor < len(self._filtered):
            preview = self._filtered[self._cursor].preview
        summary = f"{len(self._filtered)}/{len(self._all)}" if self._query else f"{len(self._all)}"
        return SheetFrame(
            title=self.title,
            summary=summary,
            rows=rows,
            cursor=self._cursor,
            query=self._query,
            preview=preview,
            status=self._status,
            status_kind="warning" if self._status else "info",
            hints=self._hints,
        )

    def handle(self, event: InputEvent) -> SheetStep[T] | None:
        self._status = ""
        if isinstance(event, PasteEvent):
            clean = event.text.replace("\r", " ").replace("\n", " ").strip()
            if clean:
                self._query += clean
                self._refilter()
            return SheetStep()
        if isinstance(event, TextEvent):
            self._query += event.text
            self._refilter()
            return SheetStep()
        if isinstance(event, KeyEvent):
            k = event.name
            n = len(self._filtered)
            if k == "up" and n:
                self._cursor = (self._cursor - 1) % n
                return SheetStep()
            if k == "down" and n:
                self._cursor = (self._cursor + 1) % n
                return SheetStep()
            if k == "pageup" and n:
                self._cursor = max(0, self._cursor - 6)
                return SheetStep()
            if k == "pagedown" and n:
                self._cursor = min(n - 1, self._cursor + 6)
                return SheetStep()
            if k == "home" and n:
                self._cursor = 0
                return SheetStep()
            if k == "end" and n:
                self._cursor = n - 1
                return SheetStep()
            if k == "backspace":
                if self._query:
                    self._query = self._query[:-1]
                    self._refilter()
                return SheetStep()
            if k in ("ctrl_u", "ctrl_w"):
                if self._query:
                    self._query = ""
                    self._refilter()
                return SheetStep()
            if k == "enter":
                if self._filtered:
                    chosen = self._filtered[self._cursor]
                    rec = self._receipt_fn(chosen) if self._receipt_fn else None
                    return SheetStep(done=True, result=chosen.value, receipt=rec)
                self._status = "no matching items"
                return SheetStep()
            if k in ("escape", "ctrl_c", "ctrl_d"):
                if self._query and k == "escape":
                    self._query = ""
                    self._refilter()
                    return SheetStep()
                if self._allow_cancel:
                    return SheetStep(done=True, result=None)
                return SheetStep()
        return SheetStep()


class TextSheet:
    """Single-line text input sheet with cursor editing and empty validation."""

    def __init__(
        self,
        prompt: str,
        *,
        default: str | None = None,
        allow_empty: bool = True,
    ) -> None:
        self.prompt = prompt
        self._value = default or ""
        self._caret = len(self._value)
        self._allow_empty = allow_empty
        self._error = ""

    def frame(self) -> SheetFrame:
        return SheetFrame(
            title=self.prompt,
            input_value=(self._value, self._caret),
            status=self._error,
            status_kind="error" if self._error else "info",
            hints="⏎ submit · esc cancel",
        )

    def handle(self, event: InputEvent) -> SheetStep[str] | None:
        if isinstance(event, (TextEvent, PasteEvent)):
            chunk = event.text.replace("\r", " ").replace("\n", " ")
            if chunk:
                self._value = self._value[: self._caret] + chunk + self._value[self._caret :]
                self._caret += len(chunk)
                self._error = ""
            return SheetStep()
        if isinstance(event, KeyEvent):
            k = event.name
            edited = apply_single_line_edit_key(self._value, self._caret, k)
            if edited is not None:
                self._value, self._caret, mutated = edited
                if mutated and k in ("backspace", "delete", "ctrl_u"):
                    self._error = ""
                return SheetStep()
            if k == "enter":
                if not self._value.strip() and not self._allow_empty:
                    self._error = "Value cannot be empty."
                    return SheetStep()
                return SheetStep(done=True, result=self._value)
            if k in ("escape", "ctrl_c", "ctrl_d"):
                return SheetStep(done=True, result=None)
        return SheetStep()


def make_selection_sheet(
    prompt: str,
    options: Sequence[str],
    *,
    allow_cancel: bool = True,
    default: str | None = None,
) -> ListSheet[str]:
    items = [ListItem(key=str(o), label=str(o), value=str(o)) for o in options]
    return ListSheet(
        prompt,
        items,
        allow_cancel=allow_cancel,
        default_key=default,
    )


def make_copy_picker_sheet(artifacts: Sequence[CopyArtifact]) -> ListSheet[CopyArtifact]:
    items: list[ListItem[CopyArtifact]] = []
    muted_s = resolve_style("muted")
    for idx, art in enumerate(reversed(artifacts)):
        lines = art.content.splitlines() or [""]
        line_count = max(1, len(lines))
        first_line = lines[0].strip()[:44]
        prev = tuple(Text(ln[:100], style=muted_s) for ln in lines[:4] if ln.strip())
        items.append(
            ListItem(
                key=f"{art.item_id}:{idx}",
                label=f"[{art.kind}] {art.label}",
                value=art,
                meta=f"{line_count}L" + (f" · {first_line}" if first_line else ""),
                search_blob=art.content[:400],
                preview=prev,
            )
        )
    return ListSheet(
        "copy artifact",
        items,
        allow_cancel=True,
        hints="↑↓ move · type to filter · ⏎ copy · esc close",
    )


def _caret_line_col(text: str, caret: int) -> tuple[int, int, list[str]]:
    """Convert flat ``caret`` offset into ``(line_idx, col_idx, lines)``."""
    lines = text.split("\n")
    clamped = max(0, min(caret, len(text)))
    pos = 0
    for idx, ln in enumerate(lines):
        end = pos + len(ln)
        if clamped <= end:
            return idx, clamped - pos, lines
        pos = end + 1
    return len(lines) - 1, len(lines[-1]), lines


def _line_col_to_caret(lines: list[str], line_idx: int, col_idx: int) -> int:
    """Convert ``(line_idx, col_idx)`` back into a flat character offset."""
    safe_line = max(0, min(line_idx, len(lines) - 1))
    safe_col = max(0, min(col_idx, len(lines[safe_line])))
    return sum(len(ln) + 1 for ln in lines[:safe_line]) + safe_col


class ElicitationInteractiveSheet(InteractiveSheet[ElicitationResponsePayload]):
    """Unified ``InteractiveSheet`` v2 for MCP Elicitation forms and URL-consent prompts."""

    def __init__(
        self,
        request: ElicitationSheetRequest,
        *,
        open_url_fn: Callable[[str], object] | None = None,
        copy_fn: Callable[[str], bool | None] | None = None,
        edit_fn: Callable[[str, int], Awaitable[tuple[str, int] | str | None]] | None = None,
    ) -> None:
        self.request = request
        self._open_url_fn = open_url_fn
        self._copy_fn = copy_fn
        self._edit_fn = edit_fn
        self._focus_idx = 0
        self._values: dict[str, Any] = {}
        self._carets: dict[str, int] = {}
        self._multi_cursors: dict[str, int] = {}
        self._multi_folded: dict[str, bool] = {}
        self._touched: set[str] = set()
        self._errors: dict[str, str] = {}
        self._error = ""
        self._status = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"
        self._confirm_disable = False
        self._url_opened = False

        for idx, fld in enumerate(request.fields):
            if fld.kind == "boolean":
                self._values[fld.name] = bool(fld.default) if fld.default is not None else False
            elif fld.kind == "enum":
                if fld.default is not None:
                    self._values[fld.name] = str(fld.default)
                else:
                    self._values[fld.name] = None
            elif fld.kind == "multi_enum":
                if isinstance(fld.default, (list, tuple, set)):
                    self._values[fld.name] = [str(v) for v in fld.default]
                else:
                    self._values[fld.name] = []
                self._multi_cursors[fld.name] = 0
                self._multi_folded[fld.name] = len(fld.options) > 6 and idx != 0
            else:
                val = str(fld.default) if fld.default is not None else ""
                self._values[fld.name] = val
                self._carets[fld.name] = len(val)

    @property
    def current_field(self) -> ElicitationFieldSpec | None:
        if not self.request.fields:
            return None
        return self.request.fields[self._focus_idx % len(self.request.fields)]

    def _validate_single_field(self, fld: ElicitationFieldSpec) -> FieldVerdict:
        verdict = validate_field(fld, self._values.get(fld.name))
        if verdict.error is not None:
            self._errors[fld.name] = verdict.error
        else:
            self._errors.pop(fld.name, None)
        return verdict

    def _clear_field_error(self, fld_name: str) -> None:
        self._touched.add(fld_name)
        self._errors.pop(fld_name, None)
        self._error = ""

    def _move_focus(
        self,
        new_idx: int,
        *,
        direction: Literal["down", "up", "tab"] = "tab",
    ) -> None:
        n = len(self.request.fields)
        if n == 0:
            return
        old_fld = self.current_field
        if old_fld is not None:
            if old_fld.name in self._touched:
                self._validate_single_field(old_fld)
            if old_fld.kind == "multi_enum" and len(old_fld.options) > 6:
                self._multi_folded[old_fld.name] = True
        self._focus_idx = new_idx % n
        new_fld = self.current_field
        if new_fld is None:
            return
        if new_fld.kind == "multi_enum" and new_fld.options:
            if len(new_fld.options) > 6 and self._multi_folded.get(new_fld.name, False):
                self._multi_folded[new_fld.name] = False
            if direction == "up":
                self._multi_cursors[new_fld.name] = len(new_fld.options) - 1
            elif direction == "down":
                self._multi_cursors[new_fld.name] = 0
        elif new_fld.kind == "string" and new_fld.multiline:
            val = str(self._values.get(new_fld.name, ""))
            lines = val.split("\n")
            if direction == "up":
                self._carets[new_fld.name] = len(val)
            elif direction == "down":
                self._carets[new_fld.name] = len(lines[0])

    @staticmethod
    def _length_counter(fld: ElicitationFieldSpec, raw: str) -> tuple[str, str]:
        if fld.kind != "string" or fld.max_length is None:
            return "", "muted"
        n = len(raw)
        trail = f"{n}/{fld.max_length}"
        if n > fld.max_length:
            return trail, "state.fail"
        if fld.max_length > 0 and n >= int(fld.max_length * 0.9):
            return trail, "state.attention"
        return trail, "muted"

    def _append_field_rows(
        self,
        fld: ElicitationFieldSpec,
        *,
        focused: bool,
        rows: list[SheetRow],
    ) -> int:
        """Append one or more ``SheetRow`` entries for ``fld`` and return cursor row index (or -1)."""
        label = f"{fld.title or fld.name}{' *' if fld.required else ''}"
        cursor_idx = -1

        if fld.kind == "boolean":
            val = bool(self._values.get(fld.name, False))
            meta = "yes" if val else "no"
            if fld.description:
                meta = f"{meta} · {fld.description}"
            if focused:
                cursor_idx = len(rows)
            rows.append(SheetRow(key=fld.name, label=label, marked=val, meta=meta))

        elif fld.kind == "enum":
            cur = self._values.get(fld.name)
            trail = ""
            if cur is None:
                meta = "— choose —" if fld.required else "— not set —"
                if focused and fld.options:
                    trail = "← → choose"
            else:
                cur_str = str(cur)
                disp = cur_str
                for opt_val, opt_lbl in fld.options:
                    if opt_val == cur_str:
                        disp = opt_lbl or opt_val
                        break
                meta = f"◀ {disp} ▶" if focused and fld.options else disp
            if focused:
                cursor_idx = len(rows)
            rows.append(SheetRow(key=fld.name, label=label, meta=meta, trail=trail))

        elif fld.kind == "multi_enum":
            selected = set(self._values.get(fld.name, []))
            collapsible = len(fld.options) > 6
            is_folded = bool(self._multi_folded.get(fld.name, False)) if collapsible else False
            folded_prop: bool | None = is_folded if collapsible else None
            opt_word = "option" if len(fld.options) == 1 else "options"
            if is_folded and selected:
                sel_labels = [
                    opt_lbl or opt_val for opt_val, opt_lbl in fld.options if opt_val in selected
                ]
                shown_lbls = ", ".join(sel_labels[:3])
                if len(sel_labels) > 3:
                    shown_lbls = f"{shown_lbls}…"
                parent_meta = f"{shown_lbls} · {len(fld.options)} {opt_word}"
            else:
                parent_meta = f"{len(fld.options)} {opt_word} · {len(selected)} selected"
            parent_idx = len(rows)
            rows.append(
                SheetRow(
                    key=fld.name,
                    label=label,
                    meta=parent_meta,
                    folded=folded_prop,
                )
            )
            if is_folded or not fld.options:
                if focused:
                    cursor_idx = parent_idx
            else:
                sub_idx = self._multi_cursors.get(fld.name, 0) % len(fld.options)
                for opt_i, (opt_val, opt_lbl) in enumerate(fld.options):
                    opt_row_idx = len(rows)
                    rows.append(
                        SheetRow(
                            key=f"{fld.name}:{opt_i}",
                            label=opt_lbl or opt_val,
                            depth=1,
                            folded=None,
                            marked=(opt_val in selected),
                        )
                    )
                    if focused and opt_i == sub_idx:
                        cursor_idx = opt_row_idx

        elif fld.kind == "string" and fld.multiline:
            raw = str(self._values.get(fld.name, ""))
            caret = max(0, min(self._carets.get(fld.name, len(raw)), len(raw)))
            caret_line, caret_col, lines = _caret_line_col(raw, caret)
            max_vis = 5
            if len(lines) <= max_vis:
                start_ln, end_ln = 0, len(lines)
            elif focused:
                start_ln = max(0, min(caret_line - 2, len(lines) - max_vis))
                end_ln = start_ln + max_vis
            else:
                start_ln, end_ln = 0, max_vis

            trail, trail_slot = self._length_counter(fld, raw)
            for vis_i, ln_idx in enumerate(range(start_ln, end_ln)):
                ln_text = lines[ln_idx]
                if focused and ln_idx == caret_line:
                    ln_meta = f"{ln_text[:caret_col]}{CARET_SENTINEL}{ln_text[caret_col:]}"
                    cursor_idx = len(rows)
                else:
                    ln_meta = ln_text
                rows.append(
                    SheetRow(
                        key=fld.name if vis_i == 0 else f"{fld.name}:line:{ln_idx}",
                        label=label if vis_i == 0 else "",
                        meta=ln_meta,
                        trail=trail if vis_i == 0 else "",
                        trail_slot=trail_slot if vis_i == 0 else "muted",
                    )
                )
            hidden = len(lines) - (end_ln - start_ln)
            if hidden > 0:
                rows.append(
                    SheetRow(
                        key=f"{fld.name}:more",
                        label="",
                        meta=f"⋯ +{hidden} lines · ctrl+e editor",
                        dim=True,
                    )
                )

        else:
            raw = str(self._values.get(fld.name, ""))
            caret = max(0, min(self._carets.get(fld.name, len(raw)), len(raw)))
            meta = f"{raw[:caret]}{CARET_SENTINEL}{raw[caret:]}" if focused else raw
            has_bounds = fld.minimum is not None or fld.maximum is not None
            if not raw and has_bounds:
                bounds: list[str] = []
                if fld.minimum is not None:
                    bounds.append(f"min={fld.minimum:g}")
                if fld.maximum is not None:
                    bounds.append(f"max={fld.maximum:g}")
                if bounds:
                    bound_str = f"({', '.join(bounds)})"
                    meta = f"{meta} {bound_str}".strip() if meta else bound_str
            trail, trail_slot = self._length_counter(fld, raw)
            if focused:
                cursor_idx = len(rows)
            rows.append(
                SheetRow(
                    key=fld.name,
                    label=label,
                    meta=meta,
                    trail=trail,
                    trail_slot=trail_slot,
                )
            )

        err_msg = self._errors.get(fld.name)
        if err_msg:
            rows.append(
                SheetRow(
                    key=f"{fld.name}:error",
                    label="",
                    meta=f"✗ {err_msg}",
                    meta_slot="state.fail",
                    wrap_meta=True,
                )
            )

        return cursor_idx

    def frame(self) -> SheetFrame:
        rows: list[SheetRow] = []
        preview: list[Text] = []
        cursor = -1

        if self.request.mode == "url" and not self.request.fields:
            title = f"{self.request.server_name} needs you to open a link"
            summary = (
                f"{self.request.agent_name} · url consent"
                if self.request.agent_name
                else "url consent"
            )
            if self.request.message:
                rows.append(SheetRow(key="message", label=self.request.message))
            if self.request.url:
                safe_url = parse_safe_http_url(self.request.url)
                if safe_url is not None:
                    rows.append(
                        SheetRow(
                            key="host",
                            label="Host",
                            meta=safe_url.display_host,
                            meta_slot="strong",
                        )
                    )
                    g = resolve_glyph_set()
                    url_line = Text()
                    url_line.append(f"{g.ext_link} ", style=resolve_style("role.user"))
                    url_line.append(safe_url.display_host, style=resolve_style("strong"))
                    url_line.append("  ")
                    url_line.append(safe_url.url, style=make_link_style(safe_url.url))
                    preview.append(url_line)
                else:
                    rows.append(SheetRow(key="url", label="URL", meta=self.request.url))
            if self._url_opened:
                enter_hint = "⏎ done"
            elif self._open_url_fn is not None:
                enter_hint = "⏎ open link"
            else:
                enter_hint = "⏎ accept"
            hint_parts = [
                enter_hint,
                "ctrl+o open in browser",
                "ctrl+y copy URL",
                "ctrl+d decline",
            ]
            if self.request.can_disable_server:
                hint_parts.append("ctrl+x disable server")
            hint_parts.append("esc cancel")
        else:
            title = f"{self.request.server_name} needs input"
            n_fields = len(self.request.fields)
            field_word = "1 field" if n_fields == 1 else f"{n_fields} fields"
            summary = (
                f"{self.request.agent_name} · {field_word}"
                if self.request.agent_name
                else field_word
            )

            if self.request.message:
                preview.append(Text(self.request.message))
            if self.request.mode == "url" and self.request.url:
                safe_url = parse_safe_http_url(self.request.url)
                g = resolve_glyph_set()
                url_line = Text()
                url_line.append(f"{g.ext_link} ", style=resolve_style("role.user"))
                if safe_url is not None:
                    url_line.append(safe_url.display_host, style=resolve_style("strong"))
                    url_line.append("  ")
                    url_line.append(safe_url.url, style=make_link_style(safe_url.url))
                else:
                    url_line.append(self.request.url, style=resolve_style("muted"))
                preview.append(url_line)

            if self.request.fields:
                for idx, fld in enumerate(self.request.fields):
                    fld_cursor = self._append_field_rows(
                        fld,
                        focused=(idx == self._focus_idx),
                        rows=rows,
                    )
                    if idx == self._focus_idx:
                        cursor = fld_cursor
            else:
                if self.request.message:
                    rows.append(SheetRow(key="message", label=self.request.message))
                preview = []

            fld = self.current_field
            hint_parts = []
            if self.request.mode == "url" and self.request.url:
                hint_parts.extend(["ctrl+o open URL", "ctrl+y copy URL"])
            if fld is not None and fld.kind == "multi_enum":
                hint_parts.extend(["⏎/space toggle", "↑↓ option"])
                if len(fld.options) > 6:
                    hint_parts.append("←→ fold")
                hint_parts.append("tab field")
            elif fld is not None and fld.kind == "string" and fld.multiline:
                hint_parts.extend(["alt+⏎ newline", "tab field"])
            elif self.request.fields:
                hint_parts.append("tab/↑↓ move")
            hint_parts.append("ctrl+s submit")
            if fld is not None and fld.kind == "string" and self._edit_fn is not None:
                hint_parts.append("ctrl+e editor")
            hint_parts.append("ctrl+d decline")
            if self.request.can_disable_server:
                hint_parts.append("ctrl+x disable server")
            hint_parts.append("esc cancel")

        status = self._error or self._status
        status_kind: Literal["info", "warning", "error"] = (
            "error" if self._error else self._status_kind
        )
        return SheetFrame(
            title=title,
            summary=summary,
            rows=rows,
            cursor=cursor,
            preview=preview,
            status=status,
            status_kind=status_kind,
            hints=" · ".join(hint_parts),
        )

    def render(
        self,
        cols: int,
        max_rows: int,
        *,
        glyphs: GlyphSet | None = None,
        no_color: bool = False,
    ) -> list[tuple[Text, bool]]:
        return layout_frame(self.frame(), cols, max_rows, glyphs=glyphs, no_color=no_color)

    def validate_and_build_data(self) -> tuple[dict[str, Any] | None, str | None]:
        """Validate all fields via ``validate_field``; return ``(data, summary_error)``."""
        out: dict[str, Any] = {}
        new_errors: dict[str, str] = {}
        first_invalid_idx: int | None = None

        for idx, fld in enumerate(self.request.fields):
            verdict = validate_field(fld, self._values.get(fld.name))
            if verdict.error is not None:
                new_errors[fld.name] = verdict.error
                if first_invalid_idx is None:
                    first_invalid_idx = idx
            elif not verdict.omit:
                out[fld.name] = verdict.value

        self._errors = new_errors
        if new_errors:
            if first_invalid_idx is not None:
                self._focus_idx = first_invalid_idx
                bad_fld = self.request.fields[first_invalid_idx]
                if bad_fld.kind == "multi_enum":
                    self._multi_folded[bad_fld.name] = False
                    self._multi_cursors[bad_fld.name] = 0
            count = len(new_errors)
            summary_err = (
                "1 field needs attention" if count == 1 else f"{count} fields need attention"
            )
            return None, summary_err

        return out, None

    def _submit(self) -> SheetStep[ElicitationResponsePayload]:
        if self.request.mode == "url" and not self.request.fields:
            if self._open_url_fn is not None and not self._url_opened and self.request.url:
                return self._open_url()
            return SheetStep(done=True, result=ElicitationResponsePayload(action="accept", data={}))
        data, err = self.validate_and_build_data()
        if err is not None:
            self._error = err
            return SheetStep()
        return SheetStep(
            done=True,
            result=ElicitationResponsePayload(action="accept", data=data or {}),
        )

    def _open_url(self) -> SheetStep[ElicitationResponsePayload]:
        if self.request.mode != "url" or not self.request.url:
            return SheetStep()
        safe_url = parse_safe_http_url(self.request.url)
        if safe_url is None:
            self._error = "Blocked URL: only http:// and https:// links can be opened."
            return SheetStep()
        try:
            opener = self._open_url_fn or webbrowser.open
            opened = bool(opener(safe_url.url))
            if not opened:
                self._status = "Could not open browser — press Ctrl+Y to copy link"
                self._status_kind = "warning"
                return SheetStep()
            self._url_opened = True
            self._status = "opened in browser · Enter when done"
            self._status_kind = "info"
        except Exception as exc:
            self._error = f"Failed to open URL: {exc}"
        return SheetStep()

    def _copy_url(self) -> SheetStep[ElicitationResponsePayload]:
        if self.request.mode != "url" or not self.request.url:
            return SheetStep()
        if self._copy_fn is None:
            self._error = "Clipboard copy is unavailable."
            return SheetStep()
        try:
            res = self._copy_fn(self.request.url)
            if res is False:
                self._error = "Failed to copy URL."
            else:
                self._status = "copied URL"
        except Exception as exc:
            self._error = f"Failed to copy URL: {exc}"
        return SheetStep()

    def _handle_text_field_key(self, fld: ElicitationFieldSpec, k: str) -> bool:
        val = str(self._values.get(fld.name, ""))
        caret = max(0, min(self._carets.get(fld.name, len(val)), len(val)))
        is_multi = fld.kind == "string" and fld.multiline

        if k == "left":
            self._carets[fld.name] = max(0, caret - 1)
            return True
        if k == "right":
            self._carets[fld.name] = min(len(val), caret + 1)
            return True
        if k in ("home", "ctrl_a"):
            if is_multi:
                ln_idx, _, lines = _caret_line_col(val, caret)
                self._carets[fld.name] = _line_col_to_caret(lines, ln_idx, 0)
            else:
                self._carets[fld.name] = 0
            return True
        if k == "end":
            if is_multi:
                ln_idx, _, lines = _caret_line_col(val, caret)
                self._carets[fld.name] = _line_col_to_caret(lines, ln_idx, len(lines[ln_idx]))
            else:
                self._carets[fld.name] = len(val)
            return True
        if k == "backspace":
            if caret > 0:
                self._values[fld.name] = val[: caret - 1] + val[caret:]
                self._carets[fld.name] = caret - 1
                self._clear_field_error(fld.name)
            return True
        if k == "delete":
            if caret < len(val):
                self._values[fld.name] = val[:caret] + val[caret + 1 :]
                self._clear_field_error(fld.name)
            return True
        if k == "ctrl_u":
            if is_multi:
                ln_idx, _, lines = _caret_line_col(val, caret)
                line_start = _line_col_to_caret(lines, ln_idx, 0)
                self._values[fld.name] = val[:line_start] + val[caret:]
                self._carets[fld.name] = line_start
            else:
                self._values[fld.name] = val[caret:]
                self._carets[fld.name] = 0
            self._clear_field_error(fld.name)
            return True
        if k == "ctrl_k":
            if is_multi:
                ln_idx, _, lines = _caret_line_col(val, caret)
                line_end = _line_col_to_caret(lines, ln_idx, len(lines[ln_idx]))
                if caret == line_end and caret < len(val):
                    self._values[fld.name] = val[:caret] + val[caret + 1 :]
                else:
                    self._values[fld.name] = val[:caret] + val[line_end:]
            else:
                self._values[fld.name] = val[:caret]
            self._clear_field_error(fld.name)
            return True
        if k == "ctrl_w":
            before = val[:caret].rstrip()
            idx = before.rfind(" ")
            new_before = before[: idx + 1] if idx != -1 else ""
            self._values[fld.name] = new_before + val[caret:]
            self._carets[fld.name] = len(new_before)
            self._clear_field_error(fld.name)
            return True
        return False

    def _insert_field_text(
        self,
        fld: ElicitationFieldSpec,
        chunk: str,
    ) -> SheetStep[ElicitationResponsePayload]:
        val = str(self._values.get(fld.name, ""))
        caret = max(0, min(self._carets.get(fld.name, len(val)), len(val)))
        self._values[fld.name] = val[:caret] + chunk + val[caret:]
        self._carets[fld.name] = caret + len(chunk)
        self._clear_field_error(fld.name)
        return SheetStep()

    def _activate_multi_enum_field(
        self,
        fld: ElicitationFieldSpec,
    ) -> SheetStep[ElicitationResponsePayload]:
        if len(fld.options) > 6 and self._multi_folded.get(fld.name, False):
            self._multi_folded[fld.name] = False
        else:
            self._toggle_multi_enum_option(fld)
        return SheetStep()

    def _toggle_multi_enum_option(self, fld: ElicitationFieldSpec) -> None:
        if not fld.options:
            return
        sub_idx = self._multi_cursors.get(fld.name, 0) % len(fld.options)
        opt_val = fld.options[sub_idx][0]
        selected: list[str] = list(self._values.get(fld.name, []))
        if opt_val in selected:
            selected.remove(opt_val)
        else:
            selected.append(opt_val)
        self._values[fld.name] = selected
        self._clear_field_error(fld.name)

    def _cycle_enum(self, fld: ElicitationFieldSpec, step: int) -> None:
        if not fld.options:
            return
        opts = [opt[0] for opt in fld.options]
        cur = self._values.get(fld.name)
        if cur is None or str(cur) not in opts:
            self._values[fld.name] = opts[0] if step >= 0 else opts[-1]
        else:
            cur_i = opts.index(str(cur))
            self._values[fld.name] = opts[(cur_i + step) % len(opts)]
        self._clear_field_error(fld.name)

    def _open_external_editor(
        self,
        fld: ElicitationFieldSpec,
    ) -> SheetStep[ElicitationResponsePayload] | None:
        if fld.kind != "string" or self._edit_fn is None:
            return None
        edit_fn = self._edit_fn
        fld_name = fld.name
        cur_val = str(self._values.get(fld_name, ""))
        cur_caret = max(0, min(self._carets.get(fld_name, len(cur_val)), len(cur_val)))

        async def _effect() -> None:
            res = await edit_fn(cur_val, cur_caret)
            if isinstance(res, tuple):
                new_text, new_caret = res
                self._values[fld_name] = str(new_text)
                self._carets[fld_name] = max(0, min(int(new_caret), len(str(new_text))))
                self._clear_field_error(fld_name)
            elif isinstance(res, str):
                self._values[fld_name] = res
                self._carets[fld_name] = len(res)
                self._clear_field_error(fld_name)

        return SheetStep(effect=_effect)

    def handle(self, event: InputEvent) -> SheetStep[ElicitationResponsePayload] | None:
        self._error = ""
        self._status = ""
        self._status_kind = "info"

        is_ctrl_x = isinstance(event, KeyEvent) and event.name == "ctrl_x"
        if not is_ctrl_x:
            self._confirm_disable = False

        if isinstance(event, KeyEvent):
            k = event.name
            if k in ("escape", "ctrl_c"):
                return SheetStep(
                    done=True,
                    result=ElicitationResponsePayload(action="cancel", data=None),
                )
            if k == "ctrl_d":
                return SheetStep(
                    done=True,
                    result=ElicitationResponsePayload(action="decline", data=None),
                )
            if k == "ctrl_x":
                if not self.request.can_disable_server:
                    return None
                if not self._confirm_disable:
                    self._confirm_disable = True
                    self._status = f"Press Ctrl+X again to disable {self.request.server_name}"
                    self._status_kind = "warning"
                    return SheetStep()
                self._confirm_disable = False
                return SheetStep(
                    done=True,
                    result=ElicitationResponsePayload(action="disable_server", data=None),
                )
            if k == "ctrl_s":
                return self._submit()

            if k == "ctrl_o":
                if self.request.mode == "url" and self.request.url:
                    return self._open_url()
                return None
            if k == "ctrl_y":
                if self.request.mode == "url" and self.request.url:
                    return self._copy_url()
                return None

            n = len(self.request.fields)
            if n == 0:
                if k in ("enter", "alt_enter", "ctrl_enter"):
                    return self._submit()
                return None

            fld = self.current_field
            assert fld is not None

            if k == "tab":
                self._move_focus(self._focus_idx + 1, direction="tab")
                return SheetStep()
            if k == "shift_tab":
                self._move_focus(self._focus_idx - 1, direction="tab")
                return SheetStep()

            if k == "ctrl_e":
                return self._open_external_editor(fld)

            if k in ("alt_enter", "ctrl_j", "shift_enter"):
                if fld.kind == "string" and fld.multiline:
                    return self._insert_field_text(fld, "\n")
                if k in ("alt_enter", "ctrl_j"):
                    return self._submit()
                return SheetStep()

            if k == "ctrl_enter":
                return self._submit()

            if k in ("up", "down"):
                if fld.kind == "multi_enum":
                    collapsible = len(fld.options) > 6
                    is_folded = (
                        bool(self._multi_folded.get(fld.name, False)) if collapsible else False
                    )
                    if not is_folded and fld.options:
                        sub_idx = self._multi_cursors.get(fld.name, 0) % len(fld.options)
                        if k == "down" and sub_idx + 1 < len(fld.options):
                            self._multi_cursors[fld.name] = sub_idx + 1
                            return SheetStep()
                        if k == "up" and sub_idx > 0:
                            self._multi_cursors[fld.name] = sub_idx - 1
                            return SheetStep()
                    self._move_focus(
                        self._focus_idx + (1 if k == "down" else -1),
                        direction="down" if k == "down" else "up",
                    )
                    return SheetStep()

                if fld.kind == "string" and fld.multiline:
                    val = str(self._values.get(fld.name, ""))
                    caret = max(0, min(self._carets.get(fld.name, len(val)), len(val)))
                    ln_idx, col_idx, lines = _caret_line_col(val, caret)
                    if k == "up" and ln_idx > 0:
                        self._carets[fld.name] = _line_col_to_caret(lines, ln_idx - 1, col_idx)
                        return SheetStep()
                    if k == "down" and ln_idx + 1 < len(lines):
                        self._carets[fld.name] = _line_col_to_caret(lines, ln_idx + 1, col_idx)
                        return SheetStep()
                    self._move_focus(
                        self._focus_idx + (1 if k == "down" else -1),
                        direction="down" if k == "down" else "up",
                    )
                    return SheetStep()

                self._move_focus(
                    self._focus_idx + (1 if k == "down" else -1),
                    direction="down" if k == "down" else "up",
                )
                return SheetStep()

            if k == "enter":
                if fld.kind == "string" and fld.multiline:
                    return self._insert_field_text(fld, "\n")
                if fld.kind == "multi_enum":
                    return self._activate_multi_enum_field(fld)
                if self._focus_idx == n - 1:
                    return self._submit()
                self._move_focus(self._focus_idx + 1, direction="down")
                return SheetStep()

            if k == "space":
                if fld.kind == "boolean":
                    self._values[fld.name] = not bool(self._values.get(fld.name, False))
                    self._clear_field_error(fld.name)
                    return SheetStep()
                if fld.kind == "enum":
                    self._cycle_enum(fld, 1)
                    return SheetStep()
                if fld.kind == "multi_enum":
                    return self._activate_multi_enum_field(fld)
                return self._insert_field_text(fld, " ")

            if fld.kind == "boolean":
                if k in ("left", "right"):
                    self._values[fld.name] = not bool(self._values.get(fld.name, False))
                    self._clear_field_error(fld.name)
                    return SheetStep()
                return None

            if fld.kind == "enum":
                if k in ("left", "right") and fld.options:
                    self._cycle_enum(fld, 1 if k == "right" else -1)
                    return SheetStep()
                if k in ("backspace", "delete"):
                    if not fld.required:
                        self._values[fld.name] = None
                        self._clear_field_error(fld.name)
                    return SheetStep()
                return None

            if fld.kind == "multi_enum":
                if k in ("left", "right") and len(fld.options) > 6:
                    self._multi_folded[fld.name] = k == "left"
                    return SheetStep()
                if k in ("left", "right"):
                    return SheetStep()
                return None

            if self._handle_text_field_key(fld, k):
                return SheetStep()
            return None

        if isinstance(event, (TextEvent, PasteEvent)):
            fld = self.current_field
            if fld is None:
                return None
            if fld.kind == "string" and fld.multiline:
                chunk = event.text.replace("\r\n", "\n").replace("\r", "\n")
            else:
                chunk = event.text.replace("\r", " ").replace("\n", " ")
            if not chunk:
                return SheetStep()

            if fld.kind == "boolean":
                if chunk == " ":
                    self._values[fld.name] = not bool(self._values.get(fld.name, False))
                    self._clear_field_error(fld.name)
                else:
                    low = chunk.strip().lower()
                    if low in ("y", "yes", "1", "true", "t"):
                        self._values[fld.name] = True
                        self._clear_field_error(fld.name)
                    elif low in ("n", "no", "0", "false", "f"):
                        self._values[fld.name] = False
                        self._clear_field_error(fld.name)
                return SheetStep()

            if fld.kind == "enum" and fld.options:
                if chunk == " ":
                    self._cycle_enum(fld, 1)
                else:
                    low = chunk.strip().lower()
                    for opt_val, opt_lbl in fld.options:
                        if opt_val.lower().startswith(low) or opt_lbl.lower().startswith(low):
                            self._values[fld.name] = opt_val
                            self._clear_field_error(fld.name)
                            break
                return SheetStep()

            if fld.kind == "multi_enum":
                if chunk == " ":
                    return self._activate_multi_enum_field(fld)
                return SheetStep()

            return self._insert_field_text(fld, chunk)

        return None


def apply_single_line_edit_key(
    value: str,
    caret: int,
    key: str,
    *,
    clear_all_at_zero_ctrl_u: bool = False,
) -> tuple[str, int, bool] | None:
    """Apply standard single-line navigation/editing key, returning ``(new_value, new_caret, mutated)``."""
    if key == "left":
        return value, max(0, caret - 1), False
    if key == "right":
        return value, min(len(value), caret + 1), False
    if key in ("home", "ctrl_a"):
        return value, 0, False
    if key in ("end", "ctrl_e"):
        return value, len(value), False
    if key == "backspace":
        if caret > 0:
            return value[: caret - 1] + value[caret:], caret - 1, True
        return value, caret, False
    if key == "delete":
        if caret < len(value):
            return value[:caret] + value[caret + 1 :], caret, True
        return value, caret, False
    if key == "ctrl_u":
        if caret == 0 and clear_all_at_zero_ctrl_u:
            return "", 0, True
        return value[caret:], 0, True
    if key == "ctrl_k":
        return value[:caret], caret, True
    if key == "ctrl_w":
        before = value[:caret].rstrip()
        idx = before.rfind(" ")
        new_before = before[: idx + 1] if idx != -1 else ""
        return new_before + value[caret:], len(new_before), True
    return None


def should_keep_completion_dir_drill(
    cands: Sequence[Any],
    menu_idx: int | None,
    replacement: str,
) -> bool:
    """Return True when accepting a completion edit should keep directory drill-down open."""
    from fast_agent.ui.prompt.completion_adapter import CompletionAdapter

    eff_idx = 0 if menu_idx is None else (menu_idx % len(cands))
    accepted_cand = cands[eff_idx]
    is_lcp_step = len(cands) > 1 and menu_idx is None and replacement != accepted_cand.text
    if is_lcp_step:
        return replacement.endswith("/") or any(c.kind == "file" or c.is_dir for c in cands)
    return CompletionAdapter.is_directory_candidate(accepted_cand) or (
        replacement.endswith("/") and not replacement.lstrip().startswith("/")
    )


def notify_questionable_attachment(
    summary: Any,
    model_name: str | None,
    *,
    already_toasted: bool,
    notify_fn: Callable[[str], None],
) -> tuple[bool, bool]:
    """Toast once when a draft attachment MIME is unsupported by ``model_name``."""
    if not summary.any_questionable:
        return False, False
    if already_toasted:
        return True, False
    from fast_agent.llm.model_info import ModelInfo
    from fast_agent.ui.prompt.status_bar.attachment import UNKNOWN_ATTACHMENT_MIME

    model_info = ModelInfo.from_name(model_name) if model_name else None
    bad_mime = summary.mime_types[0] if summary.mime_types else "attachment"
    for mime in summary.mime_types:
        if mime == UNKNOWN_ATTACHMENT_MIME or (
            model_info is not None
            and not model_info.supports_mime(mime, resource_source="embedded")
        ):
            bad_mime = mime
            break
    model_label = model_name or "model"
    notify_fn(f"{bad_mime} not supported by {model_label} · F10 clears attachments")
    return True, True


__all__ = [
    "CARET_SENTINEL",
    "ElicitationInteractiveSheet",
    "InputEvent",
    "InteractiveSheet",
    "KeyEvent",
    "ListItem",
    "ListSheet",
    "PasteEvent",
    "SheetDetail",
    "SheetFrame",
    "SheetHost",
    "SheetRow",
    "SheetStep",
    "SheetTab",
    "TextEvent",
    "TextSheet",
    "apply_single_line_edit_key",
    "layout_frame",
    "make_copy_picker_sheet",
    "make_selection_sheet",
    "notify_questionable_attachment",
    "should_keep_completion_dir_drill",
]
