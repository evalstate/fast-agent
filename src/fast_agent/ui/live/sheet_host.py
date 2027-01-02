"""Unified, malleable bottom-sheet engine for `--live` (`stream` tail and `screen` dock).

All interactive list, tree, text-prompt, and domain picker sheets produce a pure ``SheetFrame``.
``layout_frame`` is the single layout function rendering ``SheetFrame`` at any terminal width
(40 / 72 / 120+ cols) using strict ANSI-16 styles, inverse-row selection cursors, and honest
``▸`` / ``▾`` fold indicators exclusively on genuinely expandable containers.
"""

from __future__ import annotations

import asyncio
import inspect
import time
import unicodedata
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeVar
from urllib.parse import urlsplit

from rich.cells import cell_len
from rich.text import Text

from fast_agent.human_input.elicitation_validation import (
    FieldVerdict,
    choice_key,
    format_bound,
    validate_field,
)
from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.ui.live.compact_sheet import CompactSheet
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
    sanitize_display_text,
    truncate_text_cells,
)
from fast_agent.ui.sheet_hints import (
    PRIO_ACTION,
    PRIO_ANCHOR,
    EscStep,
    action_hint,
    enter_hint,
    esc_hint,
    fold_hint,
    format_hints_plain,
    list_hints,
    move_hint,
    space_hint,
    tab_fields_hint,
)
from fast_agent.ui.sheet_primitives import SheetDetail, SheetFrame, SheetHint, SheetRow, SheetTab

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from fast_agent.mcp.oauth_callback_parse import SafeHttpUrlInfo
    from fast_agent.ui.live.model import CopyArtifact

CARET_SENTINEL = "\ufffe"


_SHEET_KEY_ALIASES: dict[str, str] = {
    "page_up": "pageup",
    "page_down": "pagedown",
    "alt_page_up": "alt_pageup",
    "alt_page_down": "alt_pagedown",
    "ctrl_page_up": "ctrl_pageup",
    "ctrl_page_down": "ctrl_pagedown",
    "shift_page_up": "shift_pageup",
    "shift_page_down": "shift_pagedown",
    "backtab": "shift_tab",
    "return": "enter",
    "ctrl_at": "ctrl_space",
    "ctrl+@": "ctrl_space",
}


def compact_viewport(cols: int, rows: int) -> bool:
    """Prefer single-pane sheets on phones and short landscape terminals."""
    return cols < 64 or (cols < 96 and rows < 22)


def normalize_sheet_key(name: str) -> str:
    """Return canonical sheet key name (e.g. ``page_up`` -> ``pageup``, ``backtab`` -> ``shift_tab``)."""
    if not name:
        return name
    direct = _SHEET_KEY_ALIASES.get(name)
    if direct is not None:
        return direct
    if "+" in name and name != "+":
        underscored = name.replace("+", "_")
        return _SHEET_KEY_ALIASES.get(underscored, underscored)
    return name


@dataclass(frozen=True, slots=True)
class KeyEvent:
    name: str
    row_index: int | None = None  # Absolute target for a pointer-driven row focus.

    def __post_init__(self) -> None:
        normalized = normalize_sheet_key(self.name)
        if normalized != self.name:
            object.__setattr__(self, "name", normalized)


@dataclass(frozen=True, slots=True)
class TextEvent:
    text: str


@dataclass(frozen=True, slots=True)
class PasteEvent:
    text: str


type InputEvent = KeyEvent | TextEvent | PasteEvent


def is_space_event(event: InputEvent) -> bool:
    """Return ``True`` for both ``KeyEvent('space')`` and ``TextEvent(' ')``."""
    return (isinstance(event, KeyEvent) and event.name == "space") or (
        isinstance(event, TextEvent) and event.text == " "
    )


def detail_scroll_delta(
    event: InputEvent,
    *,
    line_step: int = 3,
    page_step: int = 10,
) -> int | None:
    """Return signed detail-pane scroll delta for an ``InputEvent``, or ``None``.

    Primary bindings: ``shift_up`` / ``shift_down`` (±``line_step``) and
    ``shift_pageup`` / ``shift_pagedown`` (±``page_step``).
    Silent aliases: ``alt_up`` / ``alt_down``, ``ctrl_up`` / ``ctrl_down``,
    and ``alt_pageup`` / ``alt_pagedown``.
    """
    if not isinstance(event, KeyEvent):
        return None
    k = event.name
    if k in ("shift_up", "alt_up", "ctrl_up"):
        return -line_step
    if k in ("shift_down", "alt_down", "ctrl_down"):
        return line_step
    if k in ("shift_pageup", "alt_pageup"):
        return -page_step
    if k in ("shift_pagedown", "alt_pagedown"):
        return page_step
    return None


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
        line.append(" ", style=muted_s)
        segs = summary.split(" · ")
        for s_idx, seg in enumerate(segs):
            if s_idx > 0:
                line.append(glyphs.dot_sep, style=muted_s)
            low_seg = seg.strip().lower()
            if low_seg in {"error", "offline", "failed", "stale"} or low_seg.endswith(
                (" error", " errors", " offline", " failed")
            ):
                seg_s = resolve_style("state.critical", no_color=no_color)
            elif low_seg == "missed" or low_seg.endswith(" attention"):
                seg_s = resolve_style("role.system", no_color=no_color)
            elif low_seg == "connected":
                seg_s = resolve_style("state.ok_tick", no_color=no_color)
            else:
                seg_s = muted_s
            line.append(seg, style=seg_s)
    else:
        fill = max(2, cols - used)
        line.append(rule_unit * fill, style=edge_s)
    return truncate_text_cells(line, max(1, cols), ellipsis=glyphs.ellipsis)


def _row_mark(row: SheetRow, glyphs: GlyphSet) -> str:
    if row.square_mark:
        if glyphs.rail == "|":
            return "[x]" if row.marked else "[ ]"
        return "☑" if row.marked else "☐"
    return glyphs.done_dot if row.marked else glyphs.idle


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
    if row.marked is not None:
        w += cell_len(_row_mark(row, glyphs)) + 1
    if row.state_glyph and not inline_leaf_state:
        w += cell_len(f"{row.state_glyph} ")
    return w


def _row_content_width(row: SheetRow, meta_col: int, glyphs: GlyphSet) -> int:
    """Natural cell width before clipping or applying selection padding."""
    width = _row_prefix_width(row, glyphs=glyphs) + cell_len(row.label)
    if row.badge or row.meta:
        width = max(width + 2, meta_col)
    if row.badge:
        width += cell_len(row.badge) + 2
    if row.meta:
        width += max(4, cell_len(row.meta))
    if row.trail:
        width += 2 + cell_len(row.trail) + sum(cell_len(t) for t, _ in row.trail_prefix)
    return width


def _format_sheet_row(
    row: SheetRow,
    *,
    selected: bool,
    meta_col: int,
    cols: int,
    glyphs: GlyphSet,
    no_color: bool,
    right_pad: int = 0,
    fit_width: int | None = None,
) -> Text:
    safe_cols = max(4, fit_width if fit_width is not None else cols)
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

    if row.marked is not None:
        mark_s = resolve_style("role.user_strong", no_color=no_color) if row.marked else muted_s
        line.append(f"{_row_mark(row, glyphs)} ", style=cursor_s if selected else mark_s)

    if row.state_glyph and not inline_leaf_state:
        st_s = cursor_s if selected else resolve_style(row.state_slot, no_color=no_color)
        line.append(f"{row.state_glyph} ", style=st_s)

    line.append(row.label, style=cursor_s if selected else text_s)
    if CARET_SENTINEL in row.meta:
        # A long field name must not hide the value being edited in a dense list.
        line.truncate(max(1, content_cols // 2 - 2), overflow="ellipsis")
    trail = row.trail
    trail_w = cell_len(trail) + sum(cell_len(text) for text, _ in row.trail_prefix)
    show_trail = bool(trail) and content_cols >= trail_w + 6
    if show_trail and CARET_SENTINEL in row.meta and content_cols - trail_w < content_cols // 2 + 8:
        show_trail = False
    if (
        show_trail
        and cols < 48
        and not selected
        and row.trail_slot == "muted"
        and not row.trail_prefix
    ):
        show_trail = False
    left_limit = (content_cols - trail_w - 2) if show_trail else content_cols

    # Keep badges whole. Omit optional labels before truncating the row or its access cost.
    column = max(line.cell_len + 2, meta_col)
    if row.badge and column + cell_len(row.badge) <= left_limit:
        b_s = cursor_s if selected else resolve_style(row.badge_slot, no_color=no_color)
        line.append(" " * (column - line.cell_len), style=cursor_s if selected else text_s)
        line.append(row.badge, style=b_s)
        column = line.cell_len + 2

    has_caret = False
    if row.meta:
        rem = left_limit - column
        if rem >= 4:
            line.append(" " * (column - line.cell_len), style=cursor_s if selected else text_s)
            meta_style = cursor_s if selected else resolve_style(row.meta_slot, no_color=no_color)
            if CARET_SENTINEL in row.meta:
                has_caret = True
                before, _, after = row.meta.partition(CARET_SENTINEL)
                prefix, suffix = _caret_window(before, after, rem - 1, glyphs)
                line.append(prefix, style=meta_style)
                line.append(CARET_SENTINEL)
                line.append(suffix, style=meta_style)
            else:
                if row.elide_meta_left:
                    meta_trimmed = _left_elide_cells(row.meta, rem, glyphs.elision)
                else:
                    meta_trimmed = truncate_text_cells(
                        Text(row.meta), rem, ellipsis=glyphs.ellipsis
                    ).plain
                line.append(meta_trimmed, style=meta_style)

    caret_extra = 1 if has_caret and CARET_SENTINEL in line.plain else 0
    if show_trail:
        fitted = truncate_text_cells(line, left_limit + caret_extra, ellipsis=glyphs.ellipsis)
        cur_w = cell_len(fitted.plain.replace(CARET_SENTINEL, ""))
        gap = max(2, content_cols - cur_w - trail_w)
        fitted.append(" " * gap, style=cursor_s if selected else "")
        for text, slot in row.trail_prefix:
            fitted.append(
                text, style=cursor_s if selected else resolve_style(slot, no_color=no_color)
            )
        trail_s = cursor_s if selected else resolve_style(row.trail_slot, no_color=no_color)
        fitted.append(trail, style=trail_s)
        final_w = cell_len(fitted.plain.replace(CARET_SENTINEL, ""))
        if final_w < safe_cols:
            if selected:
                fitted.append(" " * (safe_cols - final_w), style=cursor_s)
            elif right_pad > 0:
                fitted.append(" " * (safe_cols - final_w))
        return fitted

    fitted = truncate_text_cells(line, content_cols + caret_extra, ellipsis=glyphs.ellipsis)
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
    # Pasted filters can be very long. Skip the bulk of the hidden prefix
    # before walking the final grapheme boundary.
    cut_idx, end = 0, n
    while end - cut_idx > 8:
        mid = (cut_idx + end) // 2
        if cell_len(text[mid:]) + el_w > max_cells:
            cut_idx = mid
        else:
            end = mid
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


def _caret_window(before: str, after: str, width: int, glyphs: GlyphSet) -> tuple[str, str]:
    """Fit editable text around the insertion point using terminal cells."""
    left = max(width * 2 // 3, width - cell_len(after))
    prefix = _left_elide_cells(before, left, glyphs.elision)
    suffix = truncate_text_cells(Text(after), width - cell_len(prefix), ellipsis=glyphs.elision)
    return prefix, suffix.plain


def _format_hint_key(key: str, glyphs: GlyphSet) -> str:
    """Translate Unicode arrow/ellipsis glyphs in a hint key when using ASCII glyphs."""
    if glyphs.arrow_up == "↑":
        return key
    out = key.replace("↑↓", "up/dn").replace("←→", "<-/->")
    return (
        out.replace("↑", glyphs.arrow_up)
        .replace("↓", glyphs.arrow_down)
        .replace("→", glyphs.arrow_right)
        .replace("←", "<-")
        .replace("…", glyphs.ellipsis)
    )


def _render_hints(
    hints: Sequence[SheetHint],
    max_width: int,
    *,
    glyphs: GlyphSet,
    no_color: bool,
) -> Text:
    """Render structured ``SheetHint`` items, shedding lowest-priority hints first."""
    items = [h for h in hints if h.key or h.verb]
    if not items or max_width <= 0:
        return Text()

    text_s = resolve_style("text", no_color=no_color)
    muted_s = resolve_style("muted", no_color=no_color)
    sep = glyphs.dot_sep
    sep_w = cell_len(sep)

    rendered: list[Text] = []
    widths: list[int] = []
    for hint in items:
        seg = Text()
        key_txt = _format_hint_key(hint.key, glyphs)
        verb_txt = hint.verb.replace("…", glyphs.ellipsis) if glyphs.ellipsis != "…" else hint.verb
        if key_txt:
            seg.append(key_txt, style=text_s)
        if verb_txt:
            seg.append(f" {verb_txt}" if key_txt else verb_txt, style=muted_s)
        rendered.append(seg)
        widths.append(cell_len(seg.plain))

    kept = list(range(len(items)))
    while len(kept) > 1:
        total_w = sum(widths[i] for i in kept) + sep_w * (len(kept) - 1)
        if total_w <= max_width:
            break
        drop_pos = 0
        drop_prio = items[kept[0]].priority
        for pos, idx in enumerate(kept):
            p = items[idx].priority
            if p <= drop_prio:
                drop_prio = p
                drop_pos = pos
        kept.pop(drop_pos)

    out = Text()
    for pos, idx in enumerate(kept):
        if pos > 0:
            out.append(sep, style=muted_s)
        out.append_text(rendered[idx])
    return truncate_text_cells(out, max(1, max_width), ellipsis=glyphs.ellipsis)


def _keyboard_hint_rows(frame: SheetFrame, width: int) -> list[list[SheetHint]]:
    """Turn compact tap targets into keyboard instructions, keeping submit and Esc together."""
    actions = list(frame.compact_actions)
    primary: list[SheetHint] = []
    commit = "enter" if any(h.key == "enter" for h in frame.hints) else "ctrl+s"
    for hint in frame.hints:
        if not hint.key or hint.key == "decline":  # Touch-only targets and spacers.
            continue
        if hint.key in (commit, "esc"):
            primary.append(replace(hint, priority=PRIO_ANCHOR))
        elif hint.key in ("↑", "↓", "↑↓"):
            primary.append(hint)
        else:
            actions.append(hint)
    primary.sort(key=lambda h: (h.key == "esc", h.key == commit))

    rows: list[list[SheetHint]] = []
    for bar in (actions, primary):
        if not bar:
            continue
        row: list[SheetHint] = []
        for hint in bar:
            pair = row[-1].key + hint.key if row else ""
            if pair in ("↑↓", "←→") and row[-1].verb == hint.verb:
                row[-1] = replace(hint, key=pair)
            elif pair == "↑↓":
                row[-1] = move_hint()
            else:
                row.append(hint)
        if cell_len(format_hints_plain(row)) > width:
            row = [replace(h, key=h.key.replace("ctrl+", "^")) for h in row]
        rows.append(row)
    return rows


def _fit_meta_segments(
    meta: str,
    max_width: int,
    *,
    allow_truncate_first: bool = False,
    sep: str = " · ",
    ellipsis: str = "…",
) -> str:
    """Keep whole `` · ``-separated segments from left to right that fit within ``max_width``."""
    if not meta or max_width <= 0:
        return ""
    norm = meta.replace(" · ", sep) if sep != " · " else meta
    if cell_len(norm) <= max_width:
        return norm
    if sep in norm:
        parts = norm.split(sep)
        while parts:
            candidate = sep.join(parts)
            if cell_len(candidate) <= max_width:
                return candidate
            parts.pop()
    if allow_truncate_first:
        return truncate_text_cells(Text(norm), max_width, ellipsis=ellipsis).plain
    return ""


def _control_bar(
    controls: Sequence[tuple[str, str]],
    width: int,
    *,
    glyphs: GlyphSet,
    no_color: bool,
) -> Text:
    """Spread the hit areas across the entire line, including button padding."""
    out = Text()
    space = width - len(controls) + 1
    # Prefer equal targets; reserve enough room for longer labels when possible.
    sizes = [min(width, max(4, cell_len(label))) for _, label in controls]
    if sum(sizes) + 2 * len(sizes) <= space:
        sizes = [size + 2 for size in sizes]
    while sum(sizes) > max(0, space):
        sizes[sizes.index(max(sizes))] -= 1
    for _ in range(space - sum(sizes)):
        sizes[sizes.index(min(sizes))] += 1
    for (key, label), size in zip(controls, sizes, strict=True):
        if out:
            out.append(
                "|" if glyphs.rail == "|" else "│", style=resolve_style("muted", no_color=no_color)
            )
        style = resolve_style("strong" if key else "tab.active", no_color=no_color)
        if key and cell_len(label) > size:
            shortcut = _format_hint_key(key, glyphs).replace("ctrl+", "^", 1)
            if cell_len(shortcut) <= size:
                label = shortcut
        button = truncate_text_cells(Text(label, style=style), size, ellipsis=glyphs.ellipsis)
        button.align("center", size)
        if key:
            button.apply_meta({"sheet_key": key})
        out.append_text(button)
    return out


def _render_tabs_strip(
    tabs: Sequence[SheetTab],
    active_tab: int,
    max_width: int,
    *,
    glyphs: GlyphSet,
    no_color: bool,
) -> Text:
    """Render a horizontal tab strip windowed around ``active_tab``."""
    if not tabs or max_width <= 0:
        return Text()
    active_s = (
        resolve_style("strong", no_color=True)
        if no_color
        else resolve_style("tab.active", no_color=False)
    )
    muted_s = resolve_style("muted", no_color=no_color)
    active_idx = max(0, min(active_tab, len(tabs) - 1))

    rendered: list[Text] = []
    widths: list[int] = []
    for idx, tab in enumerate(tabs):
        tok = Text()
        if tab.label_slot and not no_color:
            tok.append(tab.label, style=resolve_style(tab.label_slot))
            if idx == active_idx:
                tok.stylize("bold underline")
        elif idx == active_idx:
            tok.append(f"[{tab.label}]" if no_color else tab.label, style=active_s)
        else:
            tok.append(tab.label, style=muted_s)
        if tab.badge:
            badge_s = resolve_style(tab.badge_slot, no_color=no_color)
            tok.append(f" {tab.badge}", style=badge_s)
        rendered.append(tok)
        widths.append(cell_len(tok.plain))

    sep = "   "
    sep_w = cell_len(sep)
    total_w = sum(widths) + sep_w * (len(rendered) - 1)
    if total_w <= max_width:
        out = Text()
        for idx, tok in enumerate(rendered):
            if idx > 0:
                out.append(sep)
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
            out.append(sep)
        out.append_text(rendered[idx])
    if hi < len(rendered) - 1:
        out.append(right_el, style=muted_s)
    return truncate_text_cells(out, max(1, max_width), ellipsis=glyphs.ellipsis)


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
            (
                truncate_text_cells(
                    Text(f"  {frame.empty_message}", style=muted_s),
                    width,
                    ellipsis=glyphs.ellipsis,
                ),
                False,
            )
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
        badge = f"{r.badge}  " if r.badge else ""
        first_pref = f"{lead_str}{lbl_padded}{badge}"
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
        if r.section and height > 1:
            h += 1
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

    # When the whole list fits twice, spend the spare lines on taller tap targets.
    roomy = (
        frame.compact_controls
        and total * 2 <= height
        and not any(r.wrap_meta or r.section for r in frame.rows)
    )

    def append_row(line: Text, index: int) -> None:
        if frame.compact_controls:
            # The host removes the caret marker before drawing the row.
            line.truncate(width + int(CARET_SENTINEL in line.plain), overflow="ellipsis", pad=True)
            line.apply_meta({"sheet_row": index, "sheet_row_key": frame.rows[index].key})
        body_lines.append((line, CARET_SENTINEL in line.plain))

    # Measure the whole completion set so scrolling doesn't move either column edge.
    meta_col = _compute_meta_col(frame.rows if frame.fit_rows else frame.rows[lo : hi + 1])
    fit_width = None
    if frame.fit_rows:
        content_width = max(_row_content_width(row, meta_col, glyphs) for row in frame.rows)
        right_pad = min(2, max(0, width - content_width))
        fit_width = min(width, content_width + right_pad)
    for abs_idx in range(lo, hi + 1):
        r = frame.rows[abs_idx]
        is_sel = abs_idx == sel
        if r.section and list_budget > 1:
            heading = Text(f"  {r.section}", style=muted_s)
            heading.truncate(width)
            body_lines.append((heading, False))
        if r.wrap_meta and r.meta and not is_sel:
            wrapped_meta = _wrap_row_lines(r, meta_col)
            st_slot = r.meta_slot if r.meta_slot != "muted" else r.state_slot
            st_style = resolve_style(st_slot, no_color=no_color)
            rem_lines = list_budget - len(body_lines)
            for w_i, w_ln in enumerate(wrapped_meta[: max(1, rem_lines)]):
                append_row(Text(w_ln, style=st_style if w_i == 0 else muted_s), abs_idx)
        else:
            formatted_row = _format_sheet_row(
                replace(r, meta="") if roomy else r,
                selected=is_sel,
                meta_col=meta_col,
                cols=width,
                glyphs=glyphs,
                no_color=no_color,
                right_pad=right_pad,
                fit_width=fit_width,
            )
            append_row(formatted_row, abs_idx)
            if roomy:
                style = resolve_style("row.cursor", no_color=no_color) if is_sel else muted_s
                meta = r.meta
                if CARET_SENTINEL in meta:
                    before, _, after = meta.partition(CARET_SENTINEL)
                    meta = CARET_SENTINEL.join(_caret_window(before, after, width - 3, glyphs))
                sub = Text(f"  {meta}", style=style)
                append_row(sub, abs_idx)
    if has_more and len(body_lines) < height:
        above = lo
        below = max(0, total - (hi + 1))
        more_parts: list[str] = []
        if above:
            more_parts.append(f"{glyphs.arrow_up}{above}")
        if below:
            more_parts.append(f"{glyphs.arrow_down}{below} more")
        if more_parts:
            body_lines.append(
                (
                    truncate_text_cells(
                        Text(
                            f"  {glyphs.elision} {glyphs.dot_sep.join(more_parts)}",
                            style=muted_s,
                        ),
                        width,
                        ellipsis=glyphs.ellipsis,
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
    origin: tuple[int, int],
    place_detail: Callable[[int, int, int, Text], None] | None,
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
                detail.meta,
                meta_avail,
                allow_truncate_first=not bool(detail.title),
                sep=glyphs.dot_sep,
                ellipsis=glyphs.ellipsis,
            )
            if fitted_meta:
                hdr.append(sep_str, style=edge_s)
                hdr.append(fitted_meta, style=muted_s)
        hdr.append(" ", style=edge_s)
        rem_fill = width - cell_len(hdr.plain)
        if rem_fill > 0:
            hdr.append(rule_unit * max(2, rem_fill), style=edge_s)
        out.append(truncate_text_cells(hdr, width, ellipsis=glyphs.ellipsis))
    elif (detail.title or detail.meta) and height >= 2:
        hdr = Text()
        if detail.title:
            hdr.append(detail.title, style=strong_s)
        if detail.meta:
            cur_w = cell_len(hdr.plain)
            if cur_w == 0:
                fitted_meta = _fit_meta_segments(
                    detail.meta,
                    width,
                    allow_truncate_first=True,
                    sep=glyphs.dot_sep,
                    ellipsis=glyphs.ellipsis,
                )
                if fitted_meta:
                    hdr.append(fitted_meta, style=muted_s)
            else:
                meta_avail = width - cur_w - 2
                fitted_meta = _fit_meta_segments(
                    detail.meta,
                    meta_avail,
                    sep=glyphs.dot_sep,
                    ellipsis=glyphs.ellipsis,
                )
                if fitted_meta:
                    meta_w = cell_len(fitted_meta)
                    hdr.append(" " * max(2, width - cur_w - meta_w))
                    hdr.append(fitted_meta, style=muted_s)
        out.append(truncate_text_cells(hdr, width, ellipsis=glyphs.ellipsis))

    content_h = height - len(out)
    if content_h <= 0:
        return out[:height]

    all_lines = list(detail.lines)
    needs_indicator = content_h >= 2 and len(all_lines) > content_h
    visible_count = (content_h - 1) if needs_indicator else content_h
    max_scroll = max(0, len(all_lines) - visible_count)
    scroll = max(0, min(detail.scroll, max_scroll))
    indent = "  " if (is_drawer or full_pane) else ""
    scroll_hint = _format_hint_key("↑↓ scroll" if full_pane else "shift+↑↓", glyphs)

    body_width = width - len(indent)
    body = [
        truncate_text_cells(ln, body_width, ellipsis=glyphs.ellipsis)
        for ln in all_lines[scroll : scroll + visible_count]
    ]
    if detail.selectable and place_detail is not None and body:
        # Reserve the rows but keep the header, scroll hint and padding out of the selection.
        x, y = origin
        place_detail(x + len(indent), y + len(out), body_width, Text("\n").join(body))
        out.extend(Text() for _ in body)
    elif indent:
        out.extend(Text(indent).append_text(line) for line in body)
    else:
        out.extend(body)

    if needs_indicator:
        remaining = max(0, len(all_lines) - (scroll + visible_count))
        if scroll == 0 and remaining > 0:
            ind = (
                f"{glyphs.elision} {glyphs.arrow_down}{remaining} more{glyphs.dot_sep}{scroll_hint}"
            )
            if cell_len(f"{indent}{ind}") > width:
                ind = f"{glyphs.elision} {glyphs.arrow_down}{remaining} more"
        elif scroll > 0 and remaining > 0:
            ind = (
                f"{glyphs.elision} {glyphs.arrow_up}{scroll}"
                f"{glyphs.dot_sep}{glyphs.arrow_down}{remaining} more"
            )
        else:
            ind = f"{glyphs.elision} {glyphs.arrow_up}{scroll}"
        out.append(
            truncate_text_cells(
                Text(f"{indent}{ind}", style=muted_s), width, ellipsis=glyphs.ellipsis
            )
        )

    return out[:height]


def terminal_url_link(info: SafeHttpUrlInfo, label: str) -> Text:
    host = f"[{info.host}]" if ":" in info.host else info.display_host
    port = urlsplit(info.url).port
    endpoint = host if port is None else f"{host}:{port}"
    return Text(
        f"{resolve_glyph_set().ext_link} {endpoint} · {label}",
        style=make_link_style(info.url),
    )


def layout_frame(
    frame: SheetFrame,
    cols: int,
    max_rows: int,
    *,
    glyphs: GlyphSet | None = None,
    no_color: bool = False,
    keyboard_only: bool = False,
    place_detail: Callable[[int, int, int, Text], None] | None = None,
) -> list[tuple[Text, bool]]:
    """Render rows, optionally placing selectable detail separately at (x, y, width, text)."""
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
    link_lines: list[tuple[Text, bool]] = []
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

    tap_controls = frame.compact_controls and not keyboard_only
    if frame.tabs and tap_controls:
        tab = frame.tabs[frame.active_tab]
        label = f"{tab.label} {tab.badge}".strip()
        prev = "<" if g.rail == "|" else "←"
        # In editable filters, arrow keys belong to the caret, not the tab strip.
        back, forward = ("shift_tab", "tab") if frame.query_caret is not None else ("left", "right")
        controls = [(back, f"{prev} prev"), ("", label), (forward, f"next {g.arrow_right}")]
        tab_lines.append((_control_bar(controls, safe_cols, glyphs=g, no_color=no_color), False))
    elif frame.tabs:
        tab_line = Text("  ")
        cue = g.tab_cue
        # Editable queries take over the left/right arrows. Keep Tab discoverable
        # even when the strip must window around the selected provider.
        reserve = (
            cell_len(cue) + 2 if frame.compact_controls or frame.query_caret is not None else 0
        )
        tab_line.append_text(
            _render_tabs_strip(
                frame.tabs,
                frame.active_tab,
                max(8, safe_cols - 2 - reserve),
                glyphs=g,
                no_color=no_color,
            )
        )
        gap = safe_cols - tab_line.cell_len - cell_len(cue)
        if cue and gap >= 2:
            tab_line.append(" " * gap)
            tab_line.append(cue, style=muted_s)
        tab_lines.append((truncate_text_cells(tab_line, safe_cols, ellipsis=g.ellipsis), False))

    if frame.query is not None:
        q_line = Text()
        q_line.append(f"  {frame.query_label}: ", style=muted_s)
        if frame.query and frame.query_caret is not None:
            before, after = _caret_window(
                frame.query[: frame.query_caret],
                frame.query[frame.query_caret :],
                max(1, safe_cols - q_line.cell_len - 1),
                g,
            )
            q_line.append(before, style=text_s)
            q_line.append(CARET_SENTINEL)
            q_line.append(after, style=text_s)
        elif frame.query:
            q_line.append(
                _left_elide_cells(frame.query, safe_cols - q_line.cell_len - 1, g.elision),
                style=text_s,
            )
            q_line.append(CARET_SENTINEL)
        else:
            q_line.append(CARET_SENTINEL)
            placeholder = (
                frame.query_placeholder.replace("…", g.ellipsis)
                if g.ellipsis != "…"
                else frame.query_placeholder
            )
            q_line.append(placeholder, style=muted_s)
        query_lines.append((truncate_text_cells(q_line, safe_cols + 1, ellipsis=g.ellipsis), True))

    if frame.input_value is not None:
        val, caret = frame.input_value
        clamped = max(0, min(caret, len(val)))
        prefix_str = f"  {g.prompt} "
        avail = max(6, safe_cols - cell_len(prefix_str) - 1)
        vis_before, vis_after = _caret_window(val[:clamped], val[clamped:], avail, g)
        inp_line = Text()
        inp_line.append(prefix_str, style=resolve_style("role.user_strong", no_color=no_color))
        if vis_before:
            inp_line.append(vis_before, style=text_s)
        inp_line.append(CARET_SENTINEL)
        if vis_after:
            inp_line.append(vis_after, style=text_s)
        elif not val and frame.input_placeholder:
            ph_txt = (
                frame.input_placeholder.replace("…", g.ellipsis)
                if g.ellipsis != "…"
                else frame.input_placeholder
            )
            ph_fit = truncate_text_cells(Text(ph_txt), max(4, avail - 1), ellipsis=g.ellipsis).plain
            inp_line.append(ph_fit, style=muted_s)
        input_lines.append((inp_line, True))

    if frame.echo:
        echo_lbl = (
            g.arrow_right if frame.echo_label == "→" and g.arrow_right != "→" else frame.echo_label
        )
        echo_prefix = f"  {echo_lbl} " if echo_lbl else "  "
        echo_avail = max(4, safe_cols - cell_len(echo_prefix))
        parts = (frame.echo,)
        if frame.echo_break and budget >= 10 and cell_len(frame.echo) > echo_avail:
            head, separator, tail = frame.echo.partition(frame.echo_break)
            if head and separator and tail:
                parts = (head, separator + tail)
        for index, part in enumerate(parts):
            prefix = " " * cell_len(echo_prefix) if index else echo_prefix
            echo_line = Text(prefix, style=muted_s)
            echo_line.append(_left_elide_cells(part, echo_avail, g.elision), style=text_s)
            echo_lines.append(
                (truncate_text_cells(echo_line, safe_cols, ellipsis=g.ellipsis), False)
            )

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

    if frame.hints and tap_controls:
        for bar in (frame.compact_actions, frame.hints):
            if not bar:
                continue
            labels = [f"{_format_hint_key(h.key, g)} {h.verb}".strip() for h in bar]
            # Keep shortcuts on tap targets as long as they fit.
            if sum(max(4, cell_len(label)) + 1 for label in labels) > safe_cols + 1:
                labels = [label.replace("ctrl+", "^", 1) for label in labels]
            # Shed key prefixes individually before abbreviating action names.
            for idx in sorted(range(len(bar)), key=lambda i: len(bar[i].key), reverse=True):
                if sum(max(4, cell_len(label)) + 1 for label in labels) <= safe_cols + 1:
                    break
                hint = bar[idx]
                labels[idx] = (
                    _format_hint_key(hint.key, g)
                    if hint.key in ("?", "f1") or not hint.verb
                    else hint.verb
                )
            controls = [(h.key, label) for h, label in zip(bar, labels, strict=True)]
            hint_lines.append(
                (_control_bar(controls, safe_cols, glyphs=g, no_color=no_color), False)
            )
    elif frame.hints:
        indent = 1 if frame.compact_controls else 2
        width = safe_cols - indent
        bars = _keyboard_hint_rows(frame, width) if frame.compact_controls else [frame.hints]
        for bar in bars:
            hint_line = Text(" " * indent)
            hint_line.append_text(_render_hints(bar, width, glyphs=g, no_color=no_color))
            hint_lines.append((hint_line, False))

    if frame.link_line is not None:
        line = Text("  ")
        line.append_text(frame.link_line)
        link_lines.append((truncate_text_cells(line, safe_cols, ellipsis=g.ellipsis), False))

    prompt: list[Text] = []
    if frame.prompt:
        message = frame.prompt if isinstance(frame.prompt, Text) else Text(frame.prompt)
        prompt = [
            Text("  ", style=text_s) + line
            for line in _wrap_cell_text(message, max(8, safe_cols - 2))
        ]
    min_body = 0 if frame.input_value is not None or (prompt and not frame.rows) else 1
    # Reserve a line for the question and, on small screens, its paging controls.
    max_chrome = max(0, budget - min_body - min(2, len(prompt)))

    def _chrome_count() -> int:
        return (
            len(header_lines)
            + len(query_lines)
            + len(tab_lines)
            + len(input_lines)
            + len(link_lines)
            + len(echo_lines)
            + len(status_lines)
            + len(hint_lines)
        )

    if frame.compact_controls and _chrome_count() > max_chrome:
        echo_lines.clear()
        if len(hint_lines) > 1 and _chrome_count() > max_chrome:
            hint_lines.pop(0)
    for bucket in (echo_lines, tab_lines, status_lines, header_lines, hint_lines):
        if _chrome_count() <= max_chrome:
            break
        bucket.clear()

    if prompt:
        # Keep the question visible even when a long form scrolls. If a
        # question spans several pages, use the same keyboard and tap targets.
        room = budget - min_body - _chrome_count()
        limit = min(room, max(2, budget // 3) if frame.rows else budget)
        if len(prompt) > limit and limit >= 2:
            size = limit - 1
            pages = (len(prompt) + size - 1) // size
            page = frame.prompt_page % pages
            prompt = prompt[page * size : (page + 1) * size]
            controls = (("pageup", "PgUp"), ("", f"{page + 1}/{pages}"), ("pagedown", "PgDn"))
            pager = _control_bar(controls, min(30, safe_cols - 2), glyphs=g, no_color=no_color)
            header_lines.append((Text("  ") + pager, False))
        header_lines.extend((line, False) for line in prompt)

    top_lines = [*header_lines, *tab_lines, *query_lines, *input_lines, *link_lines]
    bottom_lines = [*echo_lines, *status_lines, *hint_lines]
    avail_mid = max(0, budget - len(top_lines) - len(bottom_lines))
    target_total = (
        budget if frame.fill_height else (min(budget, frame.min_rows) if frame.min_rows > 0 else 0)
    )
    target_mid = min(avail_mid, max(0, target_total - len(top_lines) - len(bottom_lines)))

    def _pad_mid(lines: list[tuple[Text, bool]]) -> list[tuple[Text, bool]]:
        clipped = lines[:avail_mid]
        if len(clipped) < target_mid:
            clipped.extend((Text(""), False) for _ in range(target_mid - len(clipped)))
        return clipped

    if frame.detail is None:
        rule_unit = g.turn_rule[0] if g.turn_rule else "─"
        preview_lines: list[tuple[Text, bool]] = []
        if frame.preview and avail_mid >= (3 if frame.compact_controls else 6):
            preview = frame.preview
            if frame.compact_controls:
                preview = [
                    part for line in preview for part in _wrap_cell_text(line, safe_cols - 2)
                ]
            share = min(0.75, max(0.15, frame.preview_share))
            max_prev = min(len(preview), max(2, round(avail_mid * share)))
            sep = Text(f"  {rule_unit * max(4, safe_cols - 4)}", style=edge_s)
            preview_lines.append((truncate_text_cells(sep, safe_cols, ellipsis=g.ellipsis), False))
            for p_ln in preview[:max_prev]:
                pref = Text("  ")
                pref.append_text(p_ln)
                preview_lines.append(
                    (truncate_text_cells(pref, safe_cols, ellipsis=g.ellipsis), False)
                )

        if len(preview_lines) >= avail_mid:
            preview_lines = preview_lines[: avail_mid - 1] if frame.compact_controls else []
        body_budget = max(1, avail_mid - len(preview_lines))
        body_lines = _layout_list_body(
            frame,
            width=safe_cols,
            height=body_budget,
            glyphs=g,
            no_color=no_color,
            center_cursor=False,
        )
        kept_body = body_lines[:body_budget]
        if preview_lines and len(kept_body) + len(preview_lines) < target_mid:
            pad_n = target_mid - len(kept_body) - len(preview_lines)
            kept_body = [*kept_body, *((Text(""), False) for _ in range(pad_n))]
        if place_detail is not None and frame.preview_selectable and len(preview_lines) > 1:
            # Short list previews (events, copy picker) have a separator and two-cell margin.
            preview_text = Text("\n").join(line[2:] for line, _ in preview_lines[1:])
            place_detail(2, len(top_lines) + len(kept_body) + 1, safe_cols - 2, preview_text)
            preview_lines[1:] = [(Text(), False) for _ in preview_lines[1:]]
        trimmed_mid = _pad_mid([*kept_body, *preview_lines])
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
                origin=(0, len(top_lines)),
                place_detail=place_detail,
            )
        ]
        return [*top_lines, *_pad_mid(drawer_lines), *bottom_lines][:budget]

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
                origin=(0, len(top_lines)),
                place_detail=place_detail,
            )
        ]
        return [*top_lines, *_pad_mid(full_lines), *bottom_lines][:budget]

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
            origin=(left_w + 3, len(top_lines)),
            place_detail=place_detail,
        )
        natural_mid = min(avail_mid, max(len(left_lines), len(right_lines)))
        n_mid = min(avail_mid, max(natural_mid, target_mid))
        split_mid: list[tuple[Text, bool]] = []
        for idx in range(n_mid):
            if idx < len(left_lines):
                l_txt, l_caret = left_lines[idx]
                l_fit = truncate_text_cells(l_txt, left_w, ellipsis=g.ellipsis)
            else:
                l_fit, l_caret = Text(""), False
            pad = left_w - cell_len(l_fit.plain)
            combined = Text()
            combined.append_text(l_fit)
            if pad > 0:
                combined.append(" " * pad)
            combined.append(gutter, style=edge_s)
            if idx < len(right_lines):
                combined.append_text(
                    truncate_text_cells(right_lines[idx], right_w, ellipsis=g.ellipsis)
                )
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
        return [*top_lines, *_pad_mid(narrow_body), *bottom_lines][:budget]

    if cols < 48 or (frame.compact_controls and frame.detail.keep_at_narrow):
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
            if frame.compact_controls:
                formatted_focus.truncate(safe_cols, pad=True)
                formatted_focus.apply_meta({"sheet_row": sel, "sheet_row_key": focused_row.key})
            narrow_list.append((formatted_focus, CARET_SENTINEL in formatted_focus.plain))
            if total_rows > 1 and avail_mid >= 4:
                above = sel
                below = max(0, total_rows - sel - 1)
                ind_parts: list[str] = []
                if above:
                    ind_parts.append(f"{g.arrow_up}{above}")
                if below:
                    ind_parts.append(f"{g.arrow_down}{below}")
                if ind_parts:
                    narrow_list.append(
                        (
                            truncate_text_cells(
                                Text(f"  {g.elision} {' '.join(ind_parts)}", style=muted_s),
                                safe_cols,
                                ellipsis=g.ellipsis,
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
                    origin=(0, len(top_lines) + len(narrow_list)),
                    place_detail=place_detail,
                )
            ]
            if drawer_h >= 2
            else []
        )
        stacked_narrow = _pad_mid([*narrow_list, *drawer_lines])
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
        return [*top_lines, *_pad_mid(narrow_body), *bottom_lines][:budget]

    target_list = max(3, frame.min_list_rows, avail_mid * 2 // 5)
    fixed_list_slot = target_mid >= 8
    if fixed_list_slot:
        list_h = min(target_list, avail_mid - 2)
    elif not frame.rows:
        list_h = 1
    elif len(frame.rows) < target_list:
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
    if fixed_list_slot and len(list_lines) < list_h:
        list_lines = [*list_lines, *((Text(""), False) for _ in range(list_h - len(list_lines)))]
    drawer_lines = [
        (ln, False)
        for ln in _layout_detail_lines(
            frame.detail,
            width=safe_cols,
            height=drawer_h,
            glyphs=g,
            no_color=no_color,
            is_drawer=True,
            origin=(0, len(top_lines) + len(list_lines)),
            place_detail=place_detail,
        )
    ]
    stacked_mid = _pad_mid([*list_lines, *drawer_lines])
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
        self._suppress_hc_enter_until = 0.0
        try:
            self._frame_accepts_cols = "cols" in inspect.signature(sheet.frame).parameters
        except (TypeError, ValueError):
            self._frame_accepts_cols = False
        self._compact: CompactSheet | None = None
        self._viewport_cols: int | None = None
        self._viewport_rows: int | None = None
        self._high_water_rows: int = 0
        self._armed_at: float = time.monotonic() + float(arm_delay_s) if arm_delay_s > 0.0 else 0.0
        self._arm_timer: asyncio.TimerHandle | None = None
        if arm_delay_s > 0.0:
            self._arm_timer = effective_loop.call_later(float(arm_delay_s), self._on_arm_expired)
        bind_finish = getattr(sheet, "set_finish_callback", None)
        if callable(bind_finish):
            bind_finish(self.finish)
        bind_redraw = getattr(sheet, "set_redraw_callback", None)
        if callable(bind_redraw):
            bind_redraw(self._safe_redraw)
        init_effect_fn = getattr(sheet, "initial_effect", None)
        if callable(init_effect_fn):
            init_eff = init_effect_fn()
            if init_eff is not None:
                self._spawn_effect(init_eff)

    def _safe_redraw(self) -> None:
        if not self._closed:
            self._on_redraw()

    def _on_arm_expired(self) -> None:
        self._arm_timer = None
        self._safe_redraw()

    def is_armed(self) -> bool:
        """Return True once the type-ahead arming window has elapsed."""
        return self._armed_at <= 0.0 or time.monotonic() >= self._armed_at

    @property
    def closed(self) -> bool:
        return self._closed

    def set_viewport(self, cols: int, rows: int) -> None:
        # Stabilize the list while filtering, but don't carry a taller mobile
        # layout into the first desktop frame (which would pin that height).
        if (cols, rows) != (self._viewport_cols, self._viewport_rows):
            self._high_water_rows = 0
        self._viewport_cols, self._viewport_rows = cols, rows
        if compact_viewport(cols, rows):
            self._compact = self._compact or CompactSheet()
        else:
            self._compact = None
        resize = getattr(self.sheet, "set_viewport", None)
        if resize is not None:
            resize(cols, rows)

    def note_rendered_rows(self, count: int, *, cols: int, max_rows: int) -> None:
        self._viewport_cols = cols
        if self._compact is not None:
            self._compact.note_height(count)
        self._high_water_rows = min(max_rows, max(count, self._high_water_rows))

    def layout(
        self,
        cols: int,
        rows: int,
        *,
        reserved_rows: int,
        glyphs: GlyphSet | None = None,
        no_color: bool = False,
        keyboard_only: bool = False,
        place_detail: Callable[[int, int, int, Text], None] | None = None,
    ) -> tuple[SheetFrame, list[tuple[Text, bool]]]:
        """Size and lay out a sheet in the space left by its host's surrounding UI."""
        self.set_viewport(cols, rows)
        frame = self.frame()
        budget = max(5, min(26 if frame.tall else 18, rows - reserved_rows))
        lines = layout_frame(
            frame,
            cols,
            budget,
            glyphs=glyphs,
            no_color=no_color,
            keyboard_only=keyboard_only,
            place_detail=place_detail,
        )
        self.note_rendered_rows(len(lines), cols=cols, max_rows=budget)
        return frame, lines

    def frame(self, *, cols: int | None = None) -> SheetFrame:
        eff_cols = cols if cols is not None else self._viewport_cols
        raw_sheet: Any = self.sheet
        f: SheetFrame = (
            raw_sheet.frame(cols=eff_cols)
            if (eff_cols is not None and self._frame_accepts_cols)
            else self.sheet.frame()
        )
        if self._effect_error and not f.status:
            f = replace(f, status=self._effect_error, status_kind="error")
        elif not self.is_armed() and not f.status:
            f = replace(f, status="input paused briefly", status_kind="info")
        if not f.fill_height and self._high_water_rows > f.min_rows:
            f = replace(f, min_rows=self._high_water_rows)
        if self._compact is not None and eff_cols is not None and not f.compact_controls:
            return self._compact.project(f, eff_cols)
        return f

    def handle_event(self, event: InputEvent) -> bool:
        """Forward ``event`` to the sheet. Returns True if consumed."""
        if self._closed:
            return False
        # Chat routes peer reports before dispatch. At startup or outside a session,
        # neither a Herdr report nor the delayed CR it sends may answer a prompt.
        if (
            isinstance(event, PasteEvent)
            and event.text.rstrip().endswith("</hc>")
            and is_hc_message(event.text)
        ):
            self._suppress_hc_enter_until = time.monotonic() + 1.0
            return True
        if (
            isinstance(event, KeyEvent)
            and event.name == "enter"
            and time.monotonic() <= self._suppress_hc_enter_until
        ):
            self._suppress_hc_enter_until = 0.0
            return True
        if not self.is_armed():
            if isinstance(event, (TextEvent, PasteEvent)):
                return True
            if isinstance(event, KeyEvent) and event.name in (
                "enter",
                "ctrl_x",
                "ctrl_s",
                "decline",
            ):
                return True
        self._effect_error = ""
        if self._compact is not None:
            key = event.name if isinstance(event, KeyEvent) else ""
            if isinstance(event, TextEvent) and event.text == "?":
                key = "?"
            was_inspecting = self._compact.inspecting
            if self._compact.handle(key, detail_scroll_delta(event)):
                if was_inspecting and not self._compact.inspecting:
                    close = getattr(self.sheet, "close_inspection", None)
                    if callable(close):
                        close()
                self._on_redraw()
                return True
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
            # Give each sheet first refusal, including nested Escape or confirmation
            # steps. A sheet with no cancellation handler must still be dismissible.
            if isinstance(event, KeyEvent) and event.name in ("escape", "ctrl_c"):
                if event.name == "ctrl_c":
                    self.handle_event(KeyEvent("escape"))
                self.finish(None)
                return True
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
        if receipt and self._on_receipt is not None:
            self._on_receipt(receipt)
        if not self.future.done():
            self.future.set_result(result)
        if self._on_finish is not None:
            self._on_finish(result)
        self._on_redraw()

    async def aclose(self) -> None:
        """Drain effects without repainting or calling exit again during teardown."""
        self._on_finish = None
        self._on_redraw = lambda: None
        self.finish(None)
        await self.wait_for_effects()

    async def wait_for_effects(self) -> None:
        """Wait for pending sheet work without dismissing the prompt."""
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)


@dataclass(frozen=True, slots=True)
class ListItem(Generic[T]):
    key: str
    label: str
    value: T
    meta: str = ""
    search_blob: str = ""
    preview: tuple[Text, ...] = ()
    trail: str = ""
    meta_slot: str = "muted"


class ListSheet(Generic[T]):
    """Filterable single-select sheet (powers ``prompt_selection`` and ``CopyPicker``)."""

    def __init__(
        self,
        title: str,
        items: Sequence[ListItem[T]],
        *,
        allow_cancel: bool = True,
        default_key: str | None = None,
        hints: Sequence[SheetHint] | None = None,
        enter_verb: str = "select",
        navigation: FilterListNav | None = None,
        esc_step: EscStep = "cancel",
        receipt_fn: Callable[[ListItem[T]], str | None] | None = None,
    ) -> None:
        self.title = title
        self._nav = navigation or FilterListNav(page_step=6, wrap=True)
        self._all: list[ListItem[T]]
        self._filtered: list[ListItem[T]]
        self.set_items(items)
        self._allow_cancel = allow_cancel
        self._enter_verb = enter_verb
        self._esc_step: EscStep = esc_step
        self._receipt_fn = receipt_fn
        if default_key is not None:
            for i, it in enumerate(self._filtered):
                if it.key == default_key:
                    self._nav.cursor = i
                    break
        self._status = ""
        self._hints = hints

    def set_items(self, items: Sequence[ListItem[T]]) -> None:
        """Refresh a list without dropping a filter typed while results were loading."""
        self._all = list(items)
        self._refilter()
        max_prev = max((len(it.preview) for it in self._all), default=0)
        prev_extra = (1 + min(max_prev, 6)) if max_prev > 0 else 0
        self._min_rows = min(18, 3 + max(1, len(self._all)) + prev_extra)

    def _refilter(self) -> None:
        q = self._nav.query.strip().casefold()
        if not q:
            self._filtered = self._all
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
        self._nav.cursor = 0

    def frame(self) -> SheetFrame:
        rows = [
            SheetRow(
                key=it.key, label=it.label, meta=it.meta, trail=it.trail, meta_slot=it.meta_slot
            )
            for it in self._filtered
        ]
        preview: Sequence[Text] = ()
        if self._filtered and 0 <= self._nav.cursor < len(self._filtered):
            preview = self._filtered[self._nav.cursor].preview
        summary = (
            f"{len(self._filtered)}/{len(self._all)}" if self._nav.query else f"{len(self._all)}"
        )
        frame_hints: Sequence[SheetHint] = (
            self._hints
            if self._hints is not None
            else list_hints(
                enter=self._enter_verb,
                has_query=bool(self._nav.query),
                esc=self._esc_step if self._allow_cancel else False,
            )
        )
        return SheetFrame(
            title=self.title,
            summary=summary,
            rows=rows,
            cursor=self._nav.cursor,
            query=self._nav.query,
            preview=preview,
            status=self._status,
            status_kind="warning" if self._status else "info",
            hints=frame_hints,
            min_rows=self._min_rows,
        )

    def handle(self, event: InputEvent) -> SheetStep[T]:
        self._status = ""
        if isinstance(event, PasteEvent):
            clean = event.text.replace("\r", " ").replace("\n", " ").strip()
            if self._nav.append_query(clean):
                self._refilter()
        elif isinstance(event, TextEvent) or is_space_event(event):
            self._nav.append_query(event.text if isinstance(event, TextEvent) else " ")
            self._refilter()
        else:
            k = event.name
            if self._nav.handle_nav_key(k, len(self._filtered), row_index=event.row_index):
                return SheetStep()
            handled, mutated = self._nav.handle_filter_key(k, allow_ctrl_w=True)
            if handled:
                if mutated:
                    self._refilter()
                return SheetStep()
            if k == "enter":
                if self._filtered:
                    chosen = self._filtered[self._nav.cursor]
                    rec = self._receipt_fn(chosen) if self._receipt_fn else None
                    return SheetStep(done=True, result=chosen.value, receipt=rec)
                self._status = "no matching items"
                return SheetStep()
            if k == "escape" and self._nav.clear_query():
                self._refilter()
            elif k in ("ctrl_c", "escape") or (k == "ctrl_d" and not self._nav.query):
                return SheetStep(done=self._allow_cancel)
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
            hints=(enter_hint("submit"), esc_hint("cancel")),
            min_rows=3,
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
                if mutated:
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
        enter_verb="copy",
        esc_step="close",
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


def _form_text(value: str, *, multiline: bool = False) -> str:
    """Keep schema strings and pasted terminal controls out of the renderer."""
    return sanitize_display_text(value, preserve_newlines=multiline).replace(CARET_SENTINEL, "")


class ElicitationInteractiveSheet(InteractiveSheet[ElicitationResponsePayload]):
    """MCP forms, plain input and URL consent in chat and standalone terminals."""

    def __init__(
        self,
        request: ElicitationSheetRequest,
        *,
        standalone: bool = False,
        copy_fn: Callable[[str], bool | None] | None = None,
        edit_fn: Callable[[str, int], Awaitable[tuple[str, int] | str | None]] | None = None,
    ) -> None:
        self.request = request
        self._standalone = standalone
        self._text_mode = False
        self._enum_prefix = ""
        self._cols = 80
        self._prompt_page = 0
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
        self._pending_url: str | None = None
        self._compact = False

        for idx, fld in enumerate(request.fields):
            if fld.kind == "boolean":
                self._values[fld.name] = validate_field(fld, fld.default).value
            elif fld.kind == "enum":
                self._values[fld.name] = fld.default
            elif fld.kind == "multi_enum":
                self._values[fld.name] = (
                    list(fld.default) if isinstance(fld.default, (list, tuple)) else None
                )
                self._multi_cursors[fld.name] = 0
                self._multi_folded[fld.name] = len(fld.options) > 6 and idx != 0
            else:
                val = (
                    _form_text(str(fld.default), multiline=fld.multiline)
                    if fld.default is not None
                    else ""
                )
                self._values[fld.name] = val
                self._carets[fld.name] = len(val)

    def set_viewport(self, cols: int, rows: int) -> None:
        if self._cols != cols:
            self._prompt_page = 0
        self._cols = cols
        self._compact = compact_viewport(cols, rows)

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
        elif new_fld.multiline and (not self._standalone or self._text_mode):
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
        field_idx: int,
        rows: list[SheetRow],
        targets: list[tuple[int, int | None, int | None]],
    ) -> int:
        """Append a field's display rows and tap targets; return its cursor row index or -1."""
        focused = field_idx == self._focus_idx
        label = f"{_form_text(fld.title or fld.name)}{' *' if fld.required else ''}"
        cursor_idx = -1

        def append_row(
            row: SheetRow, *, option: int | None = None, line: int | None = None
        ) -> None:
            rows.append(row)
            targets.append((field_idx, option, line))

        if fld.kind == "boolean":
            val = self._values[fld.name]
            meta = "— not set —" if val is None else "yes" if val else "no"
            if focused:
                cursor_idx = len(rows)
            append_row(SheetRow(key=fld.name, label=label, marked=val, meta=meta))

        elif fld.kind == "enum":
            index = fld.option_index(self._values.get(fld.name))
            trail = ""
            if index is None:
                meta = "— choose —" if fld.required else "— not set —"
                if focused and fld.options and not self._compact:
                    trail = "← → choose"
            else:
                opt_val, opt_lbl = fld.options[index]
                disp = _form_text(opt_lbl or str(opt_val))
                meta = f"◀ {disp} ▶" if focused else disp
            if focused:
                cursor_idx = len(rows)
            append_row(SheetRow(key=fld.name, label=label, meta=meta, trail=trail))

        elif fld.kind == "multi_enum":
            selected = set(map(choice_key, self._values[fld.name] or ()))
            collapsible = len(fld.options) > 6 or (
                self._compact and not focused and bool(fld.options)
            )
            is_folded = collapsible and (
                (self._compact and not focused) or self._multi_folded.get(fld.name, False)
            )
            folded_prop: bool | None = is_folded if collapsible else None
            opt_word = "option" if len(fld.options) == 1 else "options"
            if is_folded and selected:
                sel_labels = [
                    _form_text(opt_lbl or str(opt_val))
                    for opt_val, opt_lbl in fld.options
                    if choice_key(opt_val) in selected
                ]
                shown_lbls = ", ".join(sel_labels[:3])
                if len(sel_labels) > 3:
                    shown_lbls = f"{shown_lbls}…"
                parent_meta = f"{shown_lbls} · {len(fld.options)} {opt_word}"
            else:
                unset = self._values[fld.name] is None and not fld.required
                count = "not set" if unset else f"{len(selected)} selected"
                parent_meta = f"{len(fld.options)} {opt_word} · {count}"
            parent_idx = len(rows)
            append_row(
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
                    append_row(
                        SheetRow(
                            key=f"{fld.name}:{opt_i}",
                            label=_form_text(opt_lbl or str(opt_val)),
                            depth=1,
                            folded=None,
                            marked=choice_key(opt_val) in selected,
                        ),
                        option=opt_i,
                    )
                    if focused and opt_i == sub_idx:
                        cursor_idx = opt_row_idx

        elif fld.kind == "string" and fld.multiline:
            raw = str(self._values.get(fld.name, ""))
            caret = max(0, min(self._carets.get(fld.name, len(raw)), len(raw)))
            caret_line, caret_col, lines = _caret_line_col(raw, caret)
            max_vis = 3 if self._compact else 5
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
                append_row(
                    SheetRow(
                        key=fld.name if vis_i == 0 else f"{fld.name}:line:{ln_idx}",
                        label=label if vis_i == 0 else "",
                        meta=ln_meta,
                        trail=trail if vis_i == 0 else "",
                        trail_slot=trail_slot if vis_i == 0 else "muted",
                    ),
                    line=ln_idx,
                )
            hidden = len(lines) - (end_ln - start_ln)
            if hidden > 0:
                hidden_text = f"⋯ +{hidden} {'line' if hidden == 1 else 'lines'}"
                if not self._compact and self._edit_fn is not None:
                    hidden_text += " · ctrl+e editor"
                append_row(
                    SheetRow(
                        key=f"{fld.name}:more",
                        label="",
                        meta=hidden_text,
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
                    bounds.append(f"min={format_bound(fld.minimum)}")
                if fld.maximum is not None:
                    bounds.append(f"max={format_bound(fld.maximum)}")
                if bounds:
                    bound_str = f"({', '.join(bounds)})"
                    meta = f"{meta} {bound_str}".strip() if meta else bound_str
            trail, trail_slot = self._length_counter(fld, raw)
            if focused:
                cursor_idx = len(rows)
            append_row(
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
            append_row(
                SheetRow(
                    key=f"{fld.name}:error",
                    label="",
                    meta=f"✗ {_form_text(err_msg)}",
                    meta_slot="state.fail",
                    wrap_meta=True,
                )
            )

        return cursor_idx

    def _form_rows(
        self,
    ) -> tuple[list[SheetRow], list[tuple[int, int | None, int | None]], int]:
        rows: list[SheetRow] = []
        targets: list[tuple[int, int | None, int | None]] = []
        cursor = -1
        for idx, fld in enumerate(self.request.fields):
            field_cursor = self._append_field_rows(fld, field_idx=idx, rows=rows, targets=targets)
            if idx == self._focus_idx:
                cursor = field_cursor
        return rows, targets, cursor

    def _focus_row(self, row_index: int | None) -> None:
        if row_index is None or row_index < 0:
            return
        # Resolve against the actual frame rows, not field or physical line indices.
        _, targets, _ = self._form_rows()
        if row_index >= len(targets):
            return
        field_idx, option, line = targets[row_index]
        if field_idx != self._focus_idx:
            self._move_focus(field_idx)
        fld = self.request.fields[field_idx]
        if option is not None:
            self._multi_cursors[fld.name] = option
        elif line is not None:
            raw = str(self._values[fld.name])
            _, col, lines = _caret_line_col(raw, self._carets[fld.name])
            self._carets[fld.name] = _line_col_to_caret(lines, line, col)

    def _can_clear_choice(self, field: ElicitationFieldSpec) -> bool:
        return (
            not field.required
            and self._values[field.name] is not None
            and (
                field.kind == "enum"
                or (field.default is None and field.kind in ("boolean", "multi_enum"))
            )
        )

    def _edit_mode_hint(self) -> SheetHint:
        return action_hint("ctrl+t", "fields" if self._text_mode else "edit", priority=PRIO_ACTION)

    def _ctrl_d_deletes(self) -> bool:
        field = self.current_field
        if field is None or field.name not in self._carets:
            return False
        return self._carets[field.name] < len(self._values[field.name])

    def _compact_hints(self, *, has_safe_url: bool) -> tuple[list[SheetHint], list[SheetHint]]:
        hints: list[SheetHint] = []
        field_actions: list[SheetHint] = []
        fld = self.current_field
        if has_safe_url and self._copy_fn is not None:
            field_actions.append(action_hint("ctrl+y", "copy"))
        if self.request.mode == "url" and fld is None:
            if has_safe_url:
                # Keep Accept away from Review's tap target.
                if self._pending_url is None:
                    hints.extend((enter_hint("review"), SheetHint("")))
                else:
                    hints.extend((SheetHint("", "reviewed"), enter_hint("accept")))
        else:
            verb = self._submit_verb() if self.request.mode == "url" else "submit"
            if self.request.mode != "url" or has_safe_url:
                hints.append(
                    enter_hint(verb) if self._enter_submits() else action_hint("ctrl+s", verb)
                )
            if len(self.request.fields) > 1:
                if not self._standalone:
                    field_actions.append(action_hint("shift+tab", "prev field"))
                field_actions.append(tab_fields_hint("field" if self._standalone else "next field"))
            if fld is not None:
                if fld.kind == "boolean":
                    field_actions.append(space_hint("toggle"))
                elif fld.kind == "enum" and fld.options:
                    field_actions.extend((action_hint("←", ""), action_hint("→", "")))
                elif fld.kind == "multi_enum" and fld.options:
                    field_actions.extend(
                        (action_hint("↑", ""), action_hint("↓", ""), space_hint("toggle"))
                    )
                elif fld.kind in ("string", "integer", "number"):
                    if self._standalone:
                        field_actions.append(self._edit_mode_hint())
                    if not self._enter_submits() and (fld.multiline or self._text_mode):
                        field_actions.append(enter_hint("newline"))
                    elif self._standalone and fld.kind == "string" and fld.allow_newlines:
                        field_actions.append(action_hint("ctrl+j", "newline"))
                    if fld.kind == "string" and self._edit_fn is not None:
                        field_actions.append(action_hint("ctrl+e", "editor"))
                if self._can_clear_choice(fld):
                    field_actions.append(action_hint("delete", "clear"))

        # Ctrl+D still deletes a character in an editable field when the caret is not at the end.
        if self.request.server_name:
            if not self._ctrl_d_deletes():
                hints.append(action_hint("ctrl+d", "decline", priority=PRIO_ACTION))
            elif not self._standalone:
                hints.append(SheetHint("decline"))
        if self.request.can_disable_server:
            disable = action_hint("ctrl+x", "confirm" if self._confirm_disable else "disable")
            if len(hints) < 4 and self.request.mode != "url":
                hints.append(disable)
            elif len(field_actions) < 5:
                field_actions.append(disable)
        hints.append(esc_hint("cancel"))
        return hints, field_actions

    def _enter_submits(self) -> bool:
        field = self.current_field
        if field is None:
            return True
        if field.kind == "multi_enum":
            return False
        if self._standalone:
            return field.kind != "string" or not field.allow_newlines or not self._text_mode
        return not field.multiline and self._focus_idx == len(self.request.fields) - 1

    def _field_help(self, field: ElicitationFieldSpec) -> str:
        """Show details for the focused field without crowding every row."""
        parts: list[str] = []
        if field.description and field.description != self.request.message:
            parts.append(_form_text(field.description))
        if field.kind == "string":
            if field.pattern:
                parts.append(f"Pattern {_form_text(field.pattern)}")
            if field.format:
                example = {
                    "email": "user@example.com",
                    "url": "https://example.com",
                    "uri": "https://example.com",
                    "date": "YYYY-MM-DD",
                    "date-time": "YYYY-MM-DD HH:MM:SS",
                }.get(field.format)
                if example:
                    parts.append(example)
            if field.min_length:
                parts.append(
                    f"At least {field.min_length} character{'s' if field.min_length != 1 else ''}"
                )
        elif field.kind == "enum" and len(field.options) <= 6:
            parts.append(" · ".join(_form_text(label) for _, label in field.options))
        elif field.kind == "multi_enum":
            if not field.required and field.default is None:
                parts.append("Optional")
            if field.min_items is not None and field.min_items == field.max_items:
                parts.append(f"Choose exactly {field.min_items}")
            else:
                if field.min_items:
                    parts.append(f"Choose at least {field.min_items}")
                if field.max_items is not None:
                    parts.append(f"Choose up to {field.max_items}")
        elif field.kind in ("integer", "number"):
            if field.minimum is not None:
                parts.append(f"Min {format_bound(field.minimum)}")
            if field.maximum is not None:
                parts.append(f"Max {format_bound(field.maximum)}")
        return " · ".join(parts)

    def _hints(self, *, has_safe_url: bool) -> list[SheetHint]:
        hints: list[SheetHint] = []
        field = self.current_field
        if field is None:
            if self.request.mode != "url":
                hints.append(enter_hint("submit"))
            elif has_safe_url:
                hints.append(enter_hint(self._submit_verb()))
        else:
            if field.kind == "multi_enum":
                hints.extend([move_hint("option"), space_hint()])
                if len(field.options) > 6:
                    hints.append(fold_hint())
            elif field.kind == "boolean":
                hints.append(space_hint())
            elif field.kind == "enum":
                hints.append(action_hint("←→", "choose", priority=PRIO_ACTION))
            if self._can_clear_choice(field):
                hints.append(action_hint("delete", "clear"))
            if len(self.request.fields) > 1:
                hints.append(tab_fields_hint("field"))
            if self._enter_submits():
                hints.append(
                    enter_hint("submit")
                    if self._standalone
                    else action_hint("enter/ctrl+s", "submit", priority=PRIO_ANCHOR)
                )
            elif field.kind != "multi_enum":
                hints.append(
                    enter_hint("newline" if field.multiline or self._text_mode else "next")
                )
            if not self._enter_submits():
                hints.append(action_hint("ctrl+s", "submit", priority=PRIO_ANCHOR))
            if self._standalone and field.kind in ("string", "integer", "number"):
                hints.append(self._edit_mode_hint())
                if field.kind == "string" and field.allow_newlines and not self._text_mode:
                    keys = "ctrl+j/alt+enter" if field.multiline else "ctrl+j"
                    hints.append(action_hint(keys, "newline", priority=PRIO_ACTION))
                elif field.multiline:
                    hints.append(action_hint("alt+enter", "newline"))
            if field.kind == "string" and self._edit_fn is not None:
                hints.append(action_hint("ctrl+e", "editor"))
        if has_safe_url and self._copy_fn is not None:
            hints.append(action_hint("ctrl+y", "copy URL"))
        if self.request.server_name and not self._ctrl_d_deletes():
            hints.append(action_hint("ctrl+d", "decline"))
        if self.request.can_disable_server:
            hints.append(
                action_hint("ctrl+x", "confirm" if self._confirm_disable else "disable prompts")
            )
        hints.append(esc_hint("cancel"))
        return hints

    def frame(self) -> SheetFrame:
        request = self.request
        server = _form_text(request.server_name)
        agent = _form_text(request.agent_name)
        is_url = request.mode == "url"
        safe_url = self._safe_url() if is_url else None
        link_line = terminal_url_link(safe_url, "consent link") if safe_url is not None else None

        if is_url:
            title = f"{server or agent} needs you to open a link"
            summary = f"{agent} · url consent" if server and agent else "url consent"
        else:
            n = len(request.fields)
            count = "1 field" if n == 1 else f"{n} fields" if n else "Confirmation"
            if request.can_disable_server and server:
                title = f"{server} needs input"
            else:
                title = _form_text(
                    str(request.raw_schema.get("title") or agent or "Input requested")
                )
            summary = f"{agent} · {count}" if agent and agent != title else count

        message = _form_text(request.message, multiline=True)
        preview: list[Text] = []
        if field := self.current_field:
            rows, _, cursor = self._form_rows()
            if help_text := self._field_help(field):
                preview.append(Text(help_text, style=resolve_style("muted")))
            if not self._compact:
                preview = [
                    line
                    for text in preview
                    for line in _wrap_cell_text(text, max(4, self._cols - 2))
                ]
        else:
            rows = []
            cursor = -1

        compact_actions: list[SheetHint] = []
        if self._compact:
            hint_items, compact_actions = self._compact_hints(has_safe_url=safe_url is not None)
        else:
            hint_items = self._hints(has_safe_url=safe_url is not None)
        status = self._error or self._status
        status_kind: Literal["info", "warning", "error"] = (
            "error" if self._error else self._status_kind
        )
        if is_url and not status:
            if safe_url is None:
                status = "Blocked URL: a valid HTTP(S) link is required."
                status_kind = "error"
            elif self._pending_url is not None:
                status = "Accept only when you are ready to continue."
            else:
                status = "Follow the link using your terminal."
        return SheetFrame(
            title=title,
            summary=summary,
            rows=rows,
            cursor=cursor,
            prompt=message if message != title else "",
            prompt_page=self._prompt_page,
            empty_message="",
            preview=preview,
            preview_share=0.4,
            preview_selectable=False,
            link_line=link_line,
            status=status,
            status_kind=status_kind,
            hints=tuple(hint_items),
            fill_height=self._compact and not self._standalone,
            compact_controls=self._compact,
            compact_actions=tuple(compact_actions),
        )

    def render(
        self,
        cols: int,
        max_rows: int,
        *,
        glyphs: GlyphSet | None = None,
        no_color: bool = False,
    ) -> list[tuple[Text, bool]]:
        self.set_viewport(cols, max_rows)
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

    def _submit_verb(self) -> str:
        return "accept" if self._pending_url is not None else "review"

    def _submit(self) -> SheetStep[ElicitationResponsePayload]:
        safe_url = None
        if self.request.mode == "url":
            safe_url = self._safe_url()
            if safe_url is None:
                self._pending_url = None
                self._error = "Blocked URL: a valid HTTP(S) link is required."
                return SheetStep()
        data, err = self.validate_and_build_data()
        if err is not None:
            self._error = err
            return SheetStep()
        if safe_url is not None and self._pending_url != safe_url.url:
            self._pending_url = safe_url.url
            return SheetStep()
        return SheetStep(
            done=True,
            result=ElicitationResponsePayload(action="accept", data=data or {}),
        )

    def _safe_url(self) -> SafeHttpUrlInfo | None:
        # Don't load the MCP auth SDK just to open the startup model picker.
        from fast_agent.mcp.oauth_callback_parse import parse_safe_http_url

        return parse_safe_http_url(self.request.url)

    def _copy_url(self) -> SheetStep[ElicitationResponsePayload]:
        safe_url = self._safe_url()
        if safe_url is None:
            self._error = "Blocked URL: a valid HTTP(S) link is required."
            return SheetStep()
        if self._copy_fn is None:
            self._error = "Clipboard copy is unavailable."
            return SheetStep()
        try:
            res = self._copy_fn(safe_url.url)
            if res is False:
                self._error = "Failed to copy URL."
            else:
                self._status = "copied URL"
        except Exception:
            self._error = "Failed to copy URL."
        return SheetStep()

    def _handle_text_field_key(self, fld: ElicitationFieldSpec, key: str) -> None:
        value = self._values[fld.name]
        caret = self._carets[fld.name]
        start, end = 0, len(value)
        if fld.multiline and key in ("home", "end", "ctrl_a", "ctrl_e", "ctrl_u", "ctrl_k"):
            # Apply line-oriented edits only to the current line. At its
            # end Ctrl+K also removes the newline to join the following one.
            start = value.rfind("\n", 0, caret) + 1
            newline = value.find("\n", caret)
            if newline >= 0:
                end = newline + int(key == "ctrl_k" and caret == newline)
        edit = apply_single_line_edit_key(value[start:end], caret - start, key)
        if edit is not None:
            updated, offset, changed = edit
            self._carets[fld.name] = start + offset
            if changed:
                self._values[fld.name] = value[:start] + updated + value[end:]
                self._clear_field_error(fld.name)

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
        selected = self._values[fld.name]
        if selected is None:
            selected = self._values[fld.name] = []
        key = choice_key(opt_val)
        for idx, value in enumerate(selected):
            if choice_key(value) == key:
                del selected[idx]
                break
        else:
            selected.append(opt_val)
        self._clear_field_error(fld.name)

    def _cycle_enum(self, fld: ElicitationFieldSpec, step: int) -> None:
        if not fld.options:
            return
        cur = fld.option_index(self._values.get(fld.name))
        if cur is None:
            index = 0 if step >= 0 else -1
        else:
            index = (cur + step) % len(fld.options)
        self._values[fld.name] = fld.options[index][0]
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
            if res is not None:
                text, caret = res if isinstance(res, tuple) else (res, len(res))
                text = _form_text(text, multiline=fld.multiline)
                self._values[fld_name] = text
                self._carets[fld_name] = max(0, min(caret, len(text)))
                self._clear_field_error(fld_name)

        return SheetStep(effect=_effect)

    def handle(self, event: InputEvent) -> SheetStep[ElicitationResponsePayload] | None:
        self._error = ""
        self._status = ""
        self._status_kind = "info"

        is_ctrl_x = isinstance(event, KeyEvent) and event.name == "ctrl_x"
        if not is_ctrl_x:
            self._confirm_disable = False

        if isinstance(event, KeyEvent) and event.name == "space":
            event = TextEvent(" ")

        if isinstance(event, KeyEvent):
            self._enum_prefix = ""
            k = event.name
            if k in ("escape", "ctrl_c"):
                return SheetStep(
                    done=True,
                    result=ElicitationResponsePayload(action="cancel", data=None),
                )
            if k in ("pageup", "pagedown"):
                self._prompt_page += 1 if k == "pagedown" else -1
                return SheetStep()
            if k == "focus_row":
                self._focus_row(event.row_index)
                return SheetStep()
            if k in ("ctrl_d", "decline"):
                fld = self.current_field
                if k == "ctrl_d" and fld is not None and self._ctrl_d_deletes():
                    self._handle_text_field_key(fld, "delete")
                    return SheetStep()
                return SheetStep(
                    done=True,
                    result=ElicitationResponsePayload(action="decline", data=None),
                )
            if k == "ctrl_x":
                if not self.request.can_disable_server:
                    return SheetStep()
                if not self._confirm_disable:
                    self._confirm_disable = True
                    self._status = f"Press ctrl+x again to disable prompts from {_form_text(self.request.server_name)} for this session."
                    self._status_kind = "warning"
                    return SheetStep()
                self._confirm_disable = False
                return SheetStep(
                    done=True,
                    result=ElicitationResponsePayload(action="disable_server", data=None),
                )
            if k == "ctrl_s":
                return self._submit()

            if k == "ctrl_y":
                if self.request.mode == "url":
                    return self._copy_url()
                return SheetStep()

            n = len(self.request.fields)
            if n == 0:
                if k in ("enter", "alt_enter", "ctrl_enter"):
                    return self._submit()
                return SheetStep()

            fld = self.current_field
            assert fld is not None

            if k == "tab":
                self._move_focus(self._focus_idx + 1, direction="tab")
                return SheetStep()
            if k == "shift_tab":
                self._move_focus(self._focus_idx - 1, direction="tab")
                return SheetStep()

            if k == "ctrl_e" and (editor := self._open_external_editor(fld)) is not None:
                return editor

            if self._standalone:
                # Public standalone forms submit with Enter. Ctrl+T switches
                # arrows and Enter to text editing, independently of chat mode.
                if k == "ctrl_t":
                    self._text_mode = not self._text_mode
                    return SheetStep()
                if (
                    fld.kind == "string"
                    and fld.allow_newlines
                    and (
                        (k == "enter" and self._text_mode)
                        or (k == "ctrl_j" and not self._text_mode)
                    )
                ):
                    if not fld.multiline:
                        # A draft can grow to multiple lines without changing
                        # the caller's schema or another use of this request.
                        fields = self.request.fields.copy()
                        fields[self._focus_idx] = replace(fld, multiline=True)
                        self.request = replace(self.request, fields=fields)
                    return self._insert_field_text(fld, "\n")
                if k == "enter" and fld.kind != "multi_enum":
                    return self._submit()
                if (
                    k in ("left", "right")
                    and not self._text_mode
                    and n > 1
                    and fld.kind in ("string", "number", "integer")
                ):
                    self._move_focus(self._focus_idx + (1 if k == "right" else -1))
                    return SheetStep()

            if k in ("alt_enter", "ctrl_j", "shift_enter", "ctrl_m"):
                if fld.kind == "string" and fld.multiline:
                    return self._insert_field_text(fld, "\n")
                if not self._standalone and k in ("alt_enter", "ctrl_j"):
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

                if (
                    fld.kind == "string"
                    and fld.multiline
                    and (not self._standalone or self._text_mode)
                ):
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

            if k in ("backspace", "delete") and self._can_clear_choice(fld):
                self._values[fld.name] = None
                self._clear_field_error(fld.name)
                return SheetStep()

            if fld.kind == "boolean":
                if k in ("left", "right"):
                    self._values[fld.name] = not bool(self._values.get(fld.name, False))
                    self._clear_field_error(fld.name)
                    return SheetStep()
                return SheetStep()

            if fld.kind == "enum":
                if k in ("left", "right") and fld.options:
                    self._cycle_enum(fld, 1 if k == "right" else -1)
                    return SheetStep()
                return SheetStep()

            if fld.kind == "multi_enum":
                if k in ("left", "right") and len(fld.options) > 6:
                    self._multi_folded[fld.name] = k == "left"
                    return SheetStep()
                return SheetStep()

            self._handle_text_field_key(fld, k)
            return SheetStep()

        if isinstance(event, (TextEvent, PasteEvent)):
            fld = self.current_field
            if fld is None:
                return SheetStep()
            chunk = _form_text(event.text, multiline=fld.multiline)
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
                    self._enum_prefix = ""
                    self._cycle_enum(fld, 1)
                else:
                    # The host dispatches one character at a time. Try the
                    # accumulated prefix first, then start a new search.
                    typed = chunk.strip().casefold()
                    for prefix in (self._enum_prefix + typed, typed):
                        for value, label in fld.options:
                            if str(value).casefold().startswith(
                                prefix
                            ) or label.casefold().startswith(prefix):
                                self._enum_prefix = prefix
                                self._values[fld.name] = value
                                self._clear_field_error(fld.name)
                                return SheetStep()
                    self._enum_prefix = ""
                return SheetStep()

            if fld.kind == "multi_enum":
                if chunk == " ":
                    return self._activate_multi_enum_field(fld)
                return SheetStep()

            return self._insert_field_text(fld, chunk)

        return SheetStep()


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
    if key == "ctrl_d":
        if not value:
            return None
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


def step_list_cursor(
    cursor: int,
    count: int,
    key: str,
    *,
    page_step: int = 8,
    wrap: bool = False,
    row_index: int | None = None,
    extra_up: tuple[str, ...] = (),
    extra_down: tuple[str, ...] = (),
) -> int | None:
    """Compute next cursor index for list navigation keys, or ``None`` if ``key`` is not a nav key.

    Recognizes ``up``/``ctrl_p`` (+ ``extra_up``), ``down``/``ctrl_n`` (+ ``extra_down``),
    ``pageup``, ``pagedown``, ``home``, and ``end``.
    """
    k = normalize_sheet_key(key)
    if k == "focus_row":
        return row_index if row_index is not None and 0 <= row_index < count else None
    is_up = k in ("up", "ctrl_p") or (bool(extra_up) and k in extra_up)
    is_down = k in ("down", "ctrl_n") or (bool(extra_down) and k in extra_down)
    if not (is_up or is_down or k in ("pageup", "pagedown", "home", "end")):
        return None
    if count <= 0:
        return 0
    clamped = max(0, min(cursor, count - 1))
    if is_up:
        return (clamped - 1) % count if wrap else max(0, clamped - 1)
    if is_down:
        return (clamped + 1) % count if wrap else min(count - 1, clamped + 1)
    if k == "pageup":
        return max(0, clamped - page_step)
    if k == "pagedown":
        return min(count - 1, clamped + page_step)
    if k == "home":
        return 0
    return count - 1


def step_tab_index(
    active: int,
    count: int,
    event_or_key: InputEvent | str,
) -> int | None:
    """Return the next wrapped tab index for ``tab``/``shift_tab``/``left``/``right``, or ``None``.

    Accepts either an ``InputEvent`` (only ``KeyEvent`` matches) or a key-name ``str``
    (normalized via ``normalize_sheet_key``, so ``backtab`` maps to ``shift_tab``).
    Returns ``None`` if ``event_or_key`` is not a tab-navigation key or ``count <= 0``.
    """
    if isinstance(event_or_key, str):
        key = normalize_sheet_key(event_or_key)
    elif isinstance(event_or_key, KeyEvent):
        key = event_or_key.name
    else:
        return None

    if key in ("tab", "right"):
        delta = 1
    elif key in ("shift_tab", "left"):
        delta = -1
    else:
        return None

    if count <= 0:
        return None
    clamped = max(0, min(active, count - 1))
    return (clamped + delta) % count


@dataclass
class FilterListNav:
    """Shared filter-query, list-cursor, detail-scroll, and focus state for interactive sheets."""

    query: str = ""
    cursor: int = 0
    detail_scroll: int = 0
    focus: Literal["list", "filter"] = "list"
    page_step: int = 8
    wrap: bool = False

    def clamp_cursor(self, count: int) -> int:
        if count <= 0:
            self.cursor = 0
            return 0
        self.cursor = max(0, min(self.cursor, count - 1))
        return self.cursor

    def handle_nav_key(
        self,
        key: str,
        count: int,
        *,
        row_index: int | None = None,
        extra_up: tuple[str, ...] = (),
        extra_down: tuple[str, ...] = (),
    ) -> bool:
        """Handle list cursor movement keys, resetting ``detail_scroll`` and focusing ``list``."""
        new_cursor = step_list_cursor(
            self.cursor,
            count,
            key,
            page_step=self.page_step,
            wrap=self.wrap,
            row_index=row_index,
            extra_up=extra_up,
            extra_down=extra_down,
        )
        if new_cursor is None:
            return False
        self.cursor = new_cursor
        self.detail_scroll = 0
        self.focus = "list"
        return True

    def handle_filter_key(self, key: str, *, allow_ctrl_w: bool = True) -> tuple[bool, bool]:
        """Handle filter editing keys (``backspace``/``ctrl_u``/optional ``ctrl_w``).

        Returns ``(handled, mutated)``.
        """
        k = normalize_sheet_key(key)
        if k == "backspace":
            edited = apply_single_line_edit_key(self.query, len(self.query), "backspace")
            assert edited is not None
            new_q, _, mutated = edited
            self.query = new_q
            if mutated:
                self.detail_scroll = 0
            self.focus = "filter" if self.query else "list"
            return True, mutated
        if k == "ctrl_u":
            mutated = bool(self.query)
            self.query = ""
            self.focus = "list"
            if mutated:
                self.detail_scroll = 0
            return True, mutated
        if allow_ctrl_w and k == "ctrl_w":
            edited = apply_single_line_edit_key(self.query, len(self.query), "ctrl_w")
            assert edited is not None
            new_q, _, _ = edited
            mutated = new_q != self.query
            self.query = new_q
            if mutated:
                self.detail_scroll = 0
            self.focus = "filter" if self.query else "list"
            return True, mutated
        return False, False

    def append_query(self, text: str) -> bool:
        """Append printable text to ``query``, focusing ``filter`` and resetting ``detail_scroll``."""
        if not text:
            return False
        self.query += text
        self.focus = "filter"
        self.detail_scroll = 0
        return True

    def clear_query(self) -> bool:
        """Clear ``query``, returning ``True`` if it was non-empty."""
        if not self.query:
            self.focus = "list"
            return False
        self.query = ""
        self.focus = "list"
        self.detail_scroll = 0
        return True


class FilterListNavMixin:
    """Mixin forwarding legacy ``_query``/``_cursor``/``_detail_scroll``/``_focus`` properties to ``self._nav``."""

    _nav: FilterListNav

    @property
    def _query(self) -> str:
        return self._nav.query

    @_query.setter
    def _query(self, value: str) -> None:
        self._nav.query = value

    @property
    def _cursor(self) -> int:
        return self._nav.cursor

    @_cursor.setter
    def _cursor(self, value: int) -> None:
        self._nav.cursor = value

    @property
    def _detail_scroll(self) -> int:
        return self._nav.detail_scroll

    @_detail_scroll.setter
    def _detail_scroll(self, value: int) -> None:
        self._nav.detail_scroll = value

    @property
    def _focus(self) -> Literal["filter", "list"]:
        return self._nav.focus

    @_focus.setter
    def _focus(self, value: Literal["filter", "list"]) -> None:
        self._nav.focus = value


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
    notify_fn(f"{bad_mime} not supported by {model_label} · f10 clears attachments")
    return True, True


__all__ = [
    "CARET_SENTINEL",
    "ElicitationInteractiveSheet",
    "FilterListNav",
    "FilterListNavMixin",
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
    "detail_scroll_delta",
    "is_space_event",
    "layout_frame",
    "make_copy_picker_sheet",
    "make_selection_sheet",
    "normalize_sheet_key",
    "notify_questionable_attachment",
    "should_keep_completion_dir_drill",
    "step_list_cursor",
]
