"""Unified, malleable bottom-sheet engine for `--live` (`stream` tail and `screen` dock).

All interactive list, tree, text-prompt, and domain picker sheets produce a pure ``SheetFrame``.
``layout_frame`` is the single layout function rendering ``SheetFrame`` at any terminal width
(40 / 72 / 120+ cols) using strict ANSI-16 styles, inverse-row selection cursors, and honest
``▸`` / ``▾`` fold indicators exclusively on genuinely expandable containers.
"""

from __future__ import annotations

import asyncio
import math
import urllib.parse
import webbrowser
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

from rich.cells import cell_len
from rich.text import Text

from fast_agent.ui.live.markdown import _wrap_cell_text
from fast_agent.ui.live.model import (
    ElicitationFieldSpec,
    ElicitationResponsePayload,
    ElicitationSheetRequest,
)
from fast_agent.ui.live.styles import (
    GlyphSet,
    resolve_glyph_set,
    resolve_style,
    truncate_text_cells,
)
from fast_agent.ui.sheet_primitives import SheetFrame, SheetRow

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from fast_agent.ui.live.model import CopyArtifact
    from fast_agent.ui.live.sheets import (
        WorkbenchSheetWidget,
        render_caret_text_for_textual,
        textual_key_to_input_event,
    )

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


def _format_sheet_row(
    row: SheetRow,
    *,
    selected: bool,
    label_pad: int,
    cols: int,
    glyphs: GlyphSet,
    no_color: bool,
) -> Text:
    safe_cols = max(4, cols)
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

    lbl_text = row.label
    lbl_cells = cell_len(lbl_text)
    padded_lbl = lbl_text + (" " * max(0, label_pad - lbl_cells))
    line.append(padded_lbl, style=cursor_s if selected else text_s)

    if row.badge:
        b_s = cursor_s if selected else resolve_style(row.badge_slot, no_color=no_color)
        line.append(f"{row.badge}  ", style=b_s)

    if row.meta:
        cur_len = cell_len(line.plain)
        rem = safe_cols - cur_len
        if rem >= 4:
            meta_trimmed = truncate_text_cells(Text(row.meta), rem).plain
            line.append(meta_trimmed, style=cursor_s if selected else muted_s)

    fitted = truncate_text_cells(line, safe_cols)
    if selected:
        cur_w = cell_len(fitted.plain)
        if cur_w < safe_cols:
            fitted.append(" " * (safe_cols - cur_w), style=cursor_s)
    return fitted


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

    top_lines: list[tuple[Text, bool]] = []
    bottom_lines: list[tuple[Text, bool]] = []

    if frame.show_header and frame.title:
        top_lines.append(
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

    if frame.query is not None:
        q_line = Text()
        q_line.append("  filter: ", style=muted_s)
        if frame.query:
            q_line.append(frame.query, style=text_s)
            q_line.append(CARET_SENTINEL)
        else:
            q_line.append(CARET_SENTINEL)
            q_line.append(frame.query_placeholder, style=muted_s)
        top_lines.append((truncate_text_cells(q_line, safe_cols + 1), True))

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
        if right_elide:
            inp_line.append(right_elide, style=muted_s)
        top_lines.append((inp_line, True))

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
            bottom_lines.append((Text(st_ln, style=st_style), False))

    if frame.hints:
        hint_line = Text(f"  {frame.hints}", style=muted_s)
        bottom_lines.append((truncate_text_cells(hint_line, safe_cols), False))

    rule_unit = g.turn_rule[0] if g.turn_rule else "─"
    preview_lines: list[tuple[Text, bool]] = []
    if frame.preview and budget - len(top_lines) - len(bottom_lines) >= 6:
        max_prev = min(len(frame.preview), max(2, (budget - len(top_lines) - len(bottom_lines)) // 3))
        sep = Text(f"  {rule_unit * max(4, safe_cols - 4)}", style=edge_s)
        preview_lines.append((truncate_text_cells(sep, safe_cols), False))
        for p_ln in frame.preview[:max_prev]:
            pref = Text("  ")
            pref.append_text(p_ln)
            preview_lines.append((truncate_text_cells(pref, safe_cols), False))

    avail_mid = max(0, budget - len(top_lines) - len(bottom_lines))
    if len(preview_lines) >= avail_mid:
        preview_lines = []
    body_budget = max(1, avail_mid - len(preview_lines))
    body_lines: list[tuple[Text, bool]] = []

    if frame.input_value is None:
        total = len(frame.rows)
        if total == 0:
            body_lines.append(
                (truncate_text_cells(Text(f"  {frame.empty_message}", style=muted_s), safe_cols), False)
            )
        else:
            sel = frame.cursor if 0 <= frame.cursor < total else -1
            anchor = max(0, sel)
            has_more = total > body_budget
            list_slots = max(1, body_budget - (1 if has_more and body_budget >= 3 else 0))
            win_start = max(0, min(anchor - list_slots + 1, total - list_slots))
            if anchor < win_start:
                win_start = anchor
            shown = frame.rows[win_start : win_start + list_slots]
            max_lbl = max((cell_len(r.label) for r in shown), default=0)
            label_pad = min(max(10, safe_cols // 2), max_lbl + 2)
            for idx_in_win, r in enumerate(shown):
                abs_idx = win_start + idx_in_win
                is_sel = abs_idx == sel
                if r.wrap_meta and r.meta and not is_sel:
                    lead_slot = f"{r.state_glyph} " if r.state_glyph else "  "
                    lead_str = ("  " * max(0, r.depth)) + lead_slot
                    lbl_padded = r.label + (" " * max(2, label_pad - cell_len(r.label)))
                    first_pref = f"{lead_str}{lbl_padded}"
                    cont_pref = " " * min(safe_cols // 3, cell_len(first_pref))
                    wrapped_meta = _wrap_plain_with_indent(
                        r.meta, width=safe_cols, first_prefix=first_pref, rest_prefix=cont_pref
                    )
                    st_style = resolve_style(r.state_slot, no_color=no_color)
                    for w_i, w_ln in enumerate(wrapped_meta[:3]):
                        body_lines.append((Text(w_ln, style=st_style if w_i == 0 else muted_s), False))
                else:
                    body_lines.append(
                        (
                            _format_sheet_row(
                                r,
                                selected=is_sel,
                                label_pad=label_pad,
                                cols=safe_cols,
                                glyphs=g,
                                no_color=no_color,
                            ),
                            False,
                        )
                    )
            if has_more and len(body_lines) < body_budget:
                above = win_start
                below = max(0, total - (win_start + len(shown)))
                more_parts: list[str] = []
                if above:
                    more_parts.append(f"↑{above}")
                if below:
                    more_parts.append(f"↓{below} more")
                if more_parts:
                    body_lines.append(
                        (
                            truncate_text_cells(
                                Text(f"  {g.elision} {' · '.join(more_parts)}", style=muted_s),
                                safe_cols,
                            ),
                            False,
                        )
                    )

    trimmed_mid = [*body_lines[:body_budget], *preview_lines][:avail_mid]
    return [*top_lines, *trimmed_mid, *bottom_lines]


class SheetHost(Generic[T]):
    """Lifecycle controller driving an ``InteractiveSheet`` with tracked async effect tasks."""

    def __init__(
        self,
        sheet: InteractiveSheet[T],
        *,
        on_redraw: Callable[[], None],
        on_receipt: Callable[[str], None] | None = None,
        on_finish: Callable[[T | None], None] | None = None,
    ) -> None:
        self.sheet = sheet
        self._on_redraw = on_redraw
        self._on_receipt = on_receipt
        self._on_finish = on_finish
        self.future: asyncio.Future[T | None] = asyncio.get_running_loop().create_future()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._closed = False
        self._effect_error = ""
        bind_finish = getattr(sheet, "set_finish_callback", None)
        if callable(bind_finish):
            bind_finish(self.finish)

    @property
    def closed(self) -> bool:
        return self._closed

    def frame(self) -> SheetFrame:
        f = self.sheet.frame()
        if self._effect_error and not f.status:
            return SheetFrame(
                title=f.title,
                summary=f.summary,
                rows=f.rows,
                cursor=f.cursor,
                query=f.query,
                query_placeholder=f.query_placeholder,
                input_value=f.input_value,
                preview=f.preview,
                status=self._effect_error,
                status_kind="error",
                hints=f.hints,
                empty_message=f.empty_message,
                show_header=f.show_header,
            )
        return f

    def handle_event(self, event: InputEvent) -> bool:
        """Forward ``event`` to the sheet. Returns True if consumed."""
        if self._closed:
            return False
        self._effect_error = ""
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
            if k == "left":
                self._caret = max(0, self._caret - 1)
                return SheetStep()
            if k == "right":
                self._caret = min(len(self._value), self._caret + 1)
                return SheetStep()
            if k in ("home", "ctrl_a"):
                self._caret = 0
                return SheetStep()
            if k in ("end", "ctrl_e"):
                self._caret = len(self._value)
                return SheetStep()
            if k == "backspace":
                if self._caret > 0:
                    self._value = self._value[: self._caret - 1] + self._value[self._caret :]
                    self._caret -= 1
                    self._error = ""
                return SheetStep()
            if k == "delete":
                if self._caret < len(self._value):
                    self._value = self._value[: self._caret] + self._value[self._caret + 1 :]
                    self._error = ""
                return SheetStep()
            if k == "ctrl_u":
                self._value = self._value[self._caret :]
                self._caret = 0
                self._error = ""
                return SheetStep()
            if k == "ctrl_k":
                self._value = self._value[: self._caret]
                return SheetStep()
            if k == "ctrl_w":
                before = self._value[: self._caret].rstrip()
                idx = before.rfind(" ")
                new_before = before[: idx + 1] if idx != -1 else ""
                self._value = new_before + self._value[self._caret :]
                self._caret = len(new_before)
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


class ElicitationInteractiveSheet(InteractiveSheet[ElicitationResponsePayload]):
    """Unified ``InteractiveSheet`` implementation for MCP Elicitation forms and URL-consent prompts."""

    def __init__(
        self,
        request: ElicitationSheetRequest,
        *,
        open_url_fn: Callable[[str], object] | None = None,
    ) -> None:
        self.request = request
        self._open_url_fn = open_url_fn
        self._focus_idx = 0
        self._values: dict[str, Any] = {}
        self._carets: dict[str, int] = {}
        self._multi_cursors: dict[str, int] = {}
        self._error = ""
        self._status = ""

        for fld in request.fields:
            if fld.kind == "boolean":
                self._values[fld.name] = bool(fld.default) if fld.default is not None else False
            elif fld.kind == "enum":
                if fld.default is not None:
                    self._values[fld.name] = str(fld.default)
                elif fld.options:
                    self._values[fld.name] = fld.options[0][0]
                else:
                    self._values[fld.name] = ""
            elif fld.kind == "multi_enum":
                if isinstance(fld.default, (list, tuple, set)):
                    self._values[fld.name] = [str(v) for v in fld.default]
                else:
                    self._values[fld.name] = []
                self._multi_cursors[fld.name] = 0
            else:
                val = str(fld.default) if fld.default is not None else ""
                self._values[fld.name] = val
                self._carets[fld.name] = len(val)

    @property
    def current_field(self) -> ElicitationFieldSpec | None:
        if not self.request.fields:
            return None
        return self.request.fields[self._focus_idx % len(self.request.fields)]

    def _format_field_row(self, fld: ElicitationFieldSpec, *, focused: bool) -> SheetRow:
        label = f"{fld.title or fld.name}{' *' if fld.required else ''}"
        if fld.kind == "boolean":
            val = bool(self._values.get(fld.name, False))
            meta = "yes" if val else "no"
            if fld.description:
                meta = f"{meta} · {fld.description}"
            return SheetRow(key=fld.name, label=label, marked=val, meta=meta)

        if fld.kind == "enum":
            cur = str(self._values.get(fld.name, ""))
            disp = cur
            for opt_val, opt_lbl in fld.options:
                if opt_val == cur:
                    disp = opt_lbl or opt_val
                    break
            meta = f"◀ {disp} ▶" if focused and fld.options else disp
            return SheetRow(key=fld.name, label=label, meta=meta)

        if fld.kind == "multi_enum":
            selected = set(self._values.get(fld.name, []))
            sub_idx = self._multi_cursors.get(fld.name, 0)
            parts: list[str] = []
            for idx, (opt_val, opt_lbl) in enumerate(fld.options):
                mark = "x" if opt_val in selected else " "
                tok = f"[{mark}] {opt_lbl or opt_val}"
                if focused and idx == sub_idx:
                    tok = f"›{tok}‹"
                parts.append(tok)
            return SheetRow(key=fld.name, label=label, meta="  ".join(parts))

        raw = str(self._values.get(fld.name, ""))
        caret = max(0, min(self._carets.get(fld.name, len(raw)), len(raw)))
        if focused:
            meta = f"{raw[:caret]}|{raw[caret:]}" if caret < len(raw) else f"{raw}_"
        else:
            meta = raw
        if not raw and fld.minimum is not None or fld.maximum is not None:
            bounds: list[str] = []
            if fld.minimum is not None:
                bounds.append(f"min={fld.minimum:g}")
            if fld.maximum is not None:
                bounds.append(f"max={fld.maximum:g}")
            if bounds:
                bound_str = f"({', '.join(bounds)})"
                meta = f"{meta} {bound_str}".strip() if meta else bound_str
        return SheetRow(key=fld.name, label=label, meta=meta)

    def frame(self) -> SheetFrame:
        title = f"{self.request.server_name} needs input"
        summary = self.request.agent_name
        rows: list[SheetRow] = []
        preview: list[Text] = []

        if self.request.message:
            preview.append(Text(self.request.message))
        if self.request.mode == "url" and self.request.url:
            g = resolve_glyph_set()
            url_line = Text()
            url_line.append(f"{g.ext_link} ", style=resolve_style("role.user"))
            url_line.append(self.request.url, style=resolve_style("link"))
            preview.append(url_line)

        if self.request.fields:
            for idx, fld in enumerate(self.request.fields):
                rows.append(self._format_field_row(fld, focused=(idx == self._focus_idx)))
            cursor = self._focus_idx
        else:
            if self.request.message:
                rows.append(SheetRow(key="message", label=self.request.message))
            if self.request.mode == "url" and self.request.url:
                rows.append(SheetRow(key="url", label="URL", meta=self.request.url))
            cursor = -1
            preview = []

        hint_parts: list[str] = []
        if self.request.mode == "url" and self.request.url:
            hint_parts.append("ctrl+o open URL")
        if self.request.fields:
            hint_parts.append("tab/↑↓ move")
        hint_parts.extend(["⏎/alt+⏎ submit", "ctrl+d decline", "esc cancel"])

        status = self._error or self._status
        status_kind: str = "error" if self._error else "info"
        return SheetFrame(
            title=title,
            summary=summary,
            rows=rows,
            cursor=cursor,
            preview=preview,
            status=status,
            status_kind="error" if status_kind == "error" else "info",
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
        """Validate all fields strictly; return ``(data, error_message)``."""
        out: dict[str, Any] = {}
        for fld in self.request.fields:
            label = fld.title or fld.name
            raw = self._values.get(fld.name, "")
            if fld.kind == "boolean":
                out[fld.name] = bool(raw)
                continue
            if fld.kind == "multi_enum":
                selected = [str(v) for v in raw] if isinstance(raw, (list, tuple, set)) else []
                if fld.required and not selected:
                    return None, f"{label}: select at least one option"
                out[fld.name] = selected
                continue
            if fld.kind == "enum":
                text_val = str(raw).strip()
                if not text_val:
                    if fld.required:
                        return None, f"{label}: selection is required"
                    continue
                out[fld.name] = text_val
                continue

            text_val = str(raw).strip()
            if not text_val:
                if fld.required:
                    return None, f"{label}: value is required"
                continue

            if fld.kind == "integer":
                try:
                    int_val = int(text_val)
                except ValueError:
                    return None, f"{label}: must be an integer"
                if fld.minimum is not None and int_val < fld.minimum:
                    return None, f"{label}: must be >= {fld.minimum:g}"
                if fld.maximum is not None and int_val > fld.maximum:
                    return None, f"{label}: must be <= {fld.maximum:g}"
                out[fld.name] = int_val
                continue

            if fld.kind == "number":
                try:
                    num_val = float(text_val)
                except ValueError:
                    return None, f"{label}: must be a number"
                if not math.isfinite(num_val):
                    return None, f"{label}: must be a finite number"
                if fld.minimum is not None and num_val < fld.minimum:
                    return None, f"{label}: must be >= {fld.minimum:g}"
                if fld.maximum is not None and num_val > fld.maximum:
                    return None, f"{label}: must be <= {fld.maximum:g}"
                out[fld.name] = num_val
                continue

            out[fld.name] = text_val
        return out, None

    def _submit(self) -> SheetStep[ElicitationResponsePayload]:
        if self.request.mode == "url" and not self.request.fields:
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
        url = self.request.url.strip()
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            self._error = "Blocked URL: only http:// and https:// links can be opened."
            return SheetStep()
        try:
            opener = self._open_url_fn or webbrowser.open
            opener(url)
            self._status = "Opened URL in browser."
        except Exception as exc:
            self._error = f"Failed to open URL: {exc}"
        return SheetStep()

    def _handle_text_field_key(self, fld: ElicitationFieldSpec, k: str) -> bool:
        val = str(self._values.get(fld.name, ""))
        caret = max(0, min(self._carets.get(fld.name, len(val)), len(val)))
        if k == "left":
            self._carets[fld.name] = max(0, caret - 1)
            return True
        if k == "right":
            self._carets[fld.name] = min(len(val), caret + 1)
            return True
        if k in ("home", "ctrl_a"):
            self._carets[fld.name] = 0
            return True
        if k in ("end", "ctrl_e"):
            self._carets[fld.name] = len(val)
            return True
        if k == "backspace":
            if caret > 0:
                self._values[fld.name] = val[: caret - 1] + val[caret:]
                self._carets[fld.name] = caret - 1
            return True
        if k == "delete":
            if caret < len(val):
                self._values[fld.name] = val[:caret] + val[caret + 1 :]
            return True
        if k == "ctrl_u":
            self._values[fld.name] = val[caret:]
            self._carets[fld.name] = 0
            return True
        if k == "ctrl_k":
            self._values[fld.name] = val[:caret]
            return True
        if k == "ctrl_w":
            before = val[:caret].rstrip()
            idx = before.rfind(" ")
            new_before = before[: idx + 1] if idx != -1 else ""
            self._values[fld.name] = new_before + val[caret:]
            self._carets[fld.name] = len(new_before)
            return True
        return False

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

    def handle(self, event: InputEvent) -> SheetStep[ElicitationResponsePayload] | None:
        self._error = ""
        self._status = ""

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
            if k == "ctrl_o" and self.request.mode == "url" and self.request.url:
                return self._open_url()
            if k in ("alt_enter", "ctrl_enter"):
                return self._submit()

            n = len(self.request.fields)
            if n == 0:
                if k == "enter":
                    return self._submit()
                return SheetStep()

            if k in ("tab", "down"):
                self._focus_idx = (self._focus_idx + 1) % n
                return SheetStep()
            if k in ("shift_tab", "up"):
                self._focus_idx = (self._focus_idx - 1) % n
                return SheetStep()

            fld = self.current_field
            assert fld is not None

            if k == "enter":
                if fld.kind == "boolean":
                    self._values[fld.name] = not bool(self._values.get(fld.name, False))
                    return SheetStep()
                if fld.kind == "multi_enum":
                    self._toggle_multi_enum_option(fld)
                    return SheetStep()
                return self._submit()

            if fld.kind == "boolean":
                if k in ("left", "right"):
                    self._values[fld.name] = not bool(self._values.get(fld.name, False))
                return SheetStep()

            if fld.kind == "enum":
                if k in ("left", "right") and fld.options:
                    opts = [opt[0] for opt in fld.options]
                    cur = str(self._values.get(fld.name, opts[0]))
                    cur_i = opts.index(cur) if cur in opts else 0
                    step = 1 if k == "right" else -1
                    self._values[fld.name] = opts[(cur_i + step) % len(opts)]
                return SheetStep()

            if fld.kind == "multi_enum":
                if k in ("left", "right") and fld.options:
                    cur_sub = self._multi_cursors.get(fld.name, 0)
                    step = 1 if k == "right" else -1
                    self._multi_cursors[fld.name] = (cur_sub + step) % len(fld.options)
                return SheetStep()

            self._handle_text_field_key(fld, k)
            return SheetStep()

        if isinstance(event, (TextEvent, PasteEvent)):
            fld = self.current_field
            if fld is None:
                return SheetStep()
            chunk = event.text.replace("\r", " ").replace("\n", " ")
            if not chunk:
                return SheetStep()

            if fld.kind == "boolean":
                if chunk == " ":
                    self._values[fld.name] = not bool(self._values.get(fld.name, False))
                else:
                    low = chunk.strip().lower()
                    if low in ("y", "yes", "1", "true", "t"):
                        self._values[fld.name] = True
                    elif low in ("n", "no", "0", "false", "f"):
                        self._values[fld.name] = False
                return SheetStep()

            if fld.kind == "enum" and fld.options:
                if chunk == " ":
                    opts = [opt[0] for opt in fld.options]
                    cur = str(self._values.get(fld.name, opts[0]))
                    cur_i = opts.index(cur) if cur in opts else 0
                    self._values[fld.name] = opts[(cur_i + 1) % len(opts)]
                else:
                    low = chunk.strip().lower()
                    for opt_val, opt_lbl in fld.options:
                        if opt_val.lower().startswith(low) or opt_lbl.lower().startswith(low):
                            self._values[fld.name] = opt_val
                            break
                return SheetStep()

            if fld.kind == "multi_enum":
                if chunk == " ":
                    self._toggle_multi_enum_option(fld)
                return SheetStep()

            val = str(self._values.get(fld.name, ""))
            caret = max(0, min(self._carets.get(fld.name, len(val)), len(val)))
            self._values[fld.name] = val[:caret] + chunk + val[caret:]
            self._carets[fld.name] = caret + len(chunk)
            return SheetStep()

        return SheetStep()


_LAZY_TEXTUAL_EXPORTS: frozenset[str] = frozenset(
    {
        "WorkbenchSheetWidget",
        "textual_key_to_input_event",
        "render_caret_text_for_textual",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_TEXTUAL_EXPORTS:
        from fast_agent.ui.live import sheets

        return getattr(sheets, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CARET_SENTINEL",
    "ElicitationInteractiveSheet",
    "InputEvent",
    "InteractiveSheet",
    "KeyEvent",
    "ListItem",
    "ListSheet",
    "PasteEvent",
    "SheetFrame",
    "SheetHost",
    "SheetRow",
    "SheetStep",
    "TextEvent",
    "TextSheet",
    "WorkbenchSheetWidget",
    "layout_frame",
    "make_copy_picker_sheet",
    "make_selection_sheet",
    "render_caret_text_for_textual",
    "textual_key_to_input_event",
]

