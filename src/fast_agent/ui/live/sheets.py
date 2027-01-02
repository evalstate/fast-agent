"""ANSI-16 inline bottom-sheet widget hosting any ``SheetHost`` in ``WorkbenchApp``."""

from __future__ import annotations

import asyncio
import itertools
from typing import TYPE_CHECKING, Any

from rich.text import Text
from textual.widget import Widget

from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.ui.live.chrome import ChromeStatic, DetailStatic
from fast_agent.ui.live.fullscreen import FullscreenApp
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    InputEvent,
    KeyEvent,
    PasteEvent,
    SheetHost,
    TextEvent,
    normalize_sheet_key,
)
from fast_agent.ui.live.styles import resolve_style
from fast_agent.ui.terminal_streams import mark_live_stdin_owner

if TYPE_CHECKING:
    from textual import events
    from textual.app import App, ComposeResult

    from fast_agent.ui.live.sheet_host import InteractiveSheet


async def run_sheet_app[T](app: App[T]) -> T | None:
    """Run a dedicated sheet app without changing the caller's task scheduling."""
    loop = asyncio.get_running_loop()
    task_factory = loop.get_task_factory()
    mark_live_stdin_owner(1)
    try:
        result = await app.run_async()
    finally:
        mark_live_stdin_owner(-1)
        # Textual installs an eager task factory on the caller's loop.
        loop.set_task_factory(task_factory)
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError
    if app.return_code:
        raise RuntimeError(f"{type(app).__name__} exited after an internal error")
    return result


def _app_handle_hc_paste(widget: Widget, raw_text: str) -> bool:
    handler = getattr(widget.app, "handle_hc_paste", None)
    if callable(handler):
        handler(raw_text)
        return True
    return False


def _app_consume_suppressed_hc_enter(widget: Widget) -> bool:
    checker = getattr(widget.app, "consume_suppressed_hc_enter", None)
    if callable(checker):
        return bool(checker())
    return False


_TEXTUAL_SPECIAL_KEYS: dict[str, str] = {
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "tab": "tab",
    "shift+tab": "shift_tab",
    "enter": "enter",
    "shift+enter": "shift_enter",
    "alt+enter": "alt_enter",
    "ctrl+enter": "ctrl_enter",
    "escape": "escape",
    "backspace": "backspace",
    "delete": "delete",
    "home": "home",
    "end": "end",
    "pageup": "pageup",
    "pagedown": "pagedown",
    "ctrl+space": "ctrl_space",
    "ctrl+@": "ctrl_space",
    "ctrl_at": "ctrl_space",
    "ctrl+s": "ctrl_s",
    "ctrl+x": "ctrl_x",
    "ctrl+j": "ctrl_j",
    "alt+up": "alt_up",
    "alt+down": "alt_down",
    "alt+pageup": "alt_pageup",
    "alt+pagedown": "alt_pagedown",
    "shift+up": "shift_up",
    "shift+down": "shift_down",
    "shift+pageup": "shift_pageup",
    "shift+pagedown": "shift_pagedown",
    "ctrl+up": "ctrl_up",
    "ctrl+down": "ctrl_down",
    "f1": "f1",
}


def textual_key_to_input_event(event: events.Key) -> InputEvent | None:
    """Convert a Textual ``events.Key`` into a unified ``InputEvent``."""
    k = event.key
    if k == "space":
        return TextEvent(" ")
    mapped = _TEXTUAL_SPECIAL_KEYS.get(k)
    if mapped is not None:
        return KeyEvent(normalize_sheet_key(mapped))
    if k.startswith(("ctrl+", "alt+")):
        return KeyEvent(normalize_sheet_key(k))
    if event.is_printable and event.character:
        return TextEvent(event.character)
    return KeyEvent(normalize_sheet_key(k))


def render_caret_text_for_textual(line: Text, *, no_color: bool = False) -> Text:
    """Replace inline ``CARET_SENTINEL`` with an ANSI-16 inverse block cell for Textual."""
    plain = line.plain
    idx = plain.find(CARET_SENTINEL)
    if idx == -1:
        return line
    cursor_s = resolve_style("row.cursor", no_color=no_color)
    left = line[:idx]
    right = line[idx + 1 :]
    out = Text()
    out.append_text(left)
    if len(right) > 0:
        ch = right[:1].plain
        out.append(ch, style=cursor_s)
        out.append_text(right[1:])
    else:
        out.append(" ", style=cursor_s)
    return out


_SHEET_WIDGET_SEQ = itertools.count(1)


class WorkbenchSheetWidget(Widget):
    """Single docked bottom-sheet widget hosting any ``SheetHost`` in ``WorkbenchApp``."""

    can_focus = True
    ALLOW_SELECT = False

    DEFAULT_CSS = """
    WorkbenchSheetWidget {
        dock: bottom;
        layout: vertical;
        height: auto;
        max-height: 28;
        width: 100%;
        background: ansi_default;
        padding: 0;
    }
    WorkbenchSheetWidget > .wb-sheet-detail {
        position: absolute;
        background: ansi_default;
    }
    WorkbenchSheetWidget > .wb-sheet-body {
        width: 100%;
        height: auto;
        background: ansi_default;
    }
    """

    def __init__(
        self, host: SheetHost[Any], *, id: str | None = None, reserved_rows: int = 6
    ) -> None:
        super().__init__(id=id or f"workbench-sheet-{next(_SHEET_WIDGET_SEQ)}")
        self.host = host
        self._reserved_rows = reserved_rows
        self._compact_controls = False
        self._detail = DetailStatic(classes="wb-sheet-detail")

    def compose(self) -> ComposeResult:
        yield ChromeStatic(self._build_sheet_content(), classes="wb-sheet-body")
        yield self._detail

    def on_mount(self) -> None:
        if self.display:
            self.focus()
        self.refresh_sheet()

    def on_resize(self, _event: events.Resize) -> None:
        self.refresh_sheet()

    def _build_sheet_content(self) -> Text:
        cols = max(
            24,
            self.content_size.width
            or self.size.width
            or (self.app.size.width if self.app else 80)
            or 80,
        )
        app_h = (self.app.size.height if self.app else 30) or 30
        # A separate Static keeps multi-line selections out of the list and gutter.
        detail = self._detail
        detail_text: Text | None = None

        def place_detail(x: int, y: int, width: int, text: Text) -> None:
            nonlocal detail_text
            detail_text = text
            detail.styles.offset = (x, y)
            detail.styles.width = width

        frame, lines = self.host.layout(
            cols, app_h, reserved_rows=self._reserved_rows, place_detail=place_detail
        )
        self._compact_controls = frame.compact_controls
        detail.display = detail_text is not None
        if detail_text is not None:
            detail.update_detail(detail_text)
        out = Text()
        for idx, (ln, has_caret) in enumerate(lines):
            if idx > 0:
                out.append("\n")
            out.append_text(render_caret_text_for_textual(ln) if has_caret else ln)
        return out

    def refresh_sheet(self) -> None:
        if not self.is_mounted:
            return
        self.query_one(".wb-sheet-body", ChromeStatic).update(self._build_sheet_content())

    def action_cancel(self) -> None:
        self.host.handle_event(KeyEvent("escape"))

    def on_click(self, event: events.Click) -> None:
        if event.button != 1:
            return
        meta = event.style.meta
        if "sheet_row" in meta:
            index = meta["sheet_row"]
            # Async updates can replace/reorder rows between paint and tap.
            rows = self.host.frame().rows
            if 0 <= index < len(rows) and rows[index].key == meta["sheet_row_key"]:
                self.host.handle_event(KeyEvent("focus_row", row_index=index))
        elif "sheet_key" in meta:
            key = meta["sheet_key"]
            aliases = {
                "esc": "escape",
                "?": "f1",
                "↑": "up",
                "↓": "down",
                "←": "left",
                "→": "right",
                "shift+↑": "shift_up",
                "shift+↓": "shift_down",
            }
            key = aliases.get(key, key)
            self.host.handle_event(TextEvent(key) if len(key) == 1 else KeyEvent(key))
        else:
            return
        event.stop()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        if self._compact_controls:
            event.stop()
            self.host.handle_event(KeyEvent("up"))

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        if self._compact_controls:
            event.stop()
            self.host.handle_event(KeyEvent("down"))

    def on_paste(self, event: events.Paste) -> None:
        event.prevent_default()
        event.stop()
        if is_hc_message(event.text) and _app_handle_hc_paste(self, event.text):
            return
        self.host.handle_event(PasteEvent(event.text))

    def on_key(self, event: events.Key) -> None:
        if event.key == "enter" and _app_consume_suppressed_hc_enter(self):
            event.prevent_default()
            event.stop()
            return
        ev = textual_key_to_input_event(event)
        if ev is not None:
            event.prevent_default()
            event.stop()
            self.host.handle_event(ev)


class StandaloneSheetApp[T](FullscreenApp[T]):
    """Use Textual's console driver when raw POSIX input is unavailable."""

    ENABLE_COMMAND_PALETTE = False
    CSS = "Screen { background: ansi_default; }"

    def __init__(self, sheet: InteractiveSheet[T]) -> None:
        super().__init__(ansi_color=True)
        self.host = SheetHost(sheet, on_redraw=self.refresh_sheet, on_finish=self.exit)
        self.picker = WorkbenchSheetWidget(self.host, reserved_rows=1)

    def compose(self) -> ComposeResult:
        yield self.picker

    def refresh_sheet(self) -> None:
        if self.is_running and self.picker.is_mounted and not self.host.closed:
            self.picker.refresh_sheet()

    def on_resize(self) -> None:
        self.call_later(self.refresh_sheet)
