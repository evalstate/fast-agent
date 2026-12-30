"""Run Live sheets before startup and in Python or CLI commands outside a session."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import suppress
from typing import TYPE_CHECKING

from fast_agent.ui.live.sheet_host import KeyEvent, SheetHost
from fast_agent.ui.live.stream_terminal import ScrollbackTerminal
from fast_agent.ui.terminal_streams import (
    is_tty_stream,
    live_stdin_owned,
    supports_interactive_live,
    supports_interactive_scrollback,
)

if TYPE_CHECKING:
    from fast_agent.ui.live.sheet_host import InteractiveSheet


def standalone_sheet_available() -> bool:
    """A standalone prompt needs a free keyboard and a visible output terminal."""
    if live_stdin_owned() or sys.stdin is None or not is_tty_stream(sys.stdout):
        return False
    try:
        return (
            supports_interactive_live()
            and os.isatty(sys.stdin.fileno())
            and (os.name != "nt" or is_tty_stream(sys.__stdout__))
        )
    except (AttributeError, OSError, ValueError):
        return False


class _StandaloneTerminal(ScrollbackTerminal):
    _paint_pending = False

    def _redraw(self, *, force: bool = False) -> None:
        if not self._paint_pending:
            # A sheet effect can update or finish without a keystroke. Coalesce updates
            # on the same queue so only the input loop writes to the terminal.
            self._paint_pending = True
            self._input_queue.put_nowait(b"")

    def _apply_terminal_size(self, cols: int, rows: int) -> None:
        if (cols, rows) != (self.renderer.cols, self.renderer.rows):
            self.renderer.set_viewport(cols, rows)
            self._redraw()

    async def run[T](self, sheet: InteractiveSheet[T]) -> T | None:
        loop = asyncio.get_running_loop()
        host = SheetHost(sheet, on_redraw=self._redraw)
        try:
            self._enter_raw_mode(loop)
            self._reconcile_terminal_size(force_redraw=True)
            while not host.closed and not self._tty_hung_up:
                try:
                    chunk = await self._read_chunk()
                except TimeoutError:
                    events = self._parser.flush_pending_escape()
                else:
                    if chunk is None:
                        break
                    if not chunk:
                        self._paint_pending = False
                        lines = self.renderer.sheet_lines(host, reserved_rows=1)
                        with self._terminal_writes():
                            self.renderer.render_sheet(lines)
                        continue
                    events = self._parser.feed(chunk)
                self._reconcile_terminal_size()
                for event in events:
                    if isinstance(event, KeyEvent) and self._handle_window_event(event):
                        continue
                    host.handle_event(event)
                    if host.closed:
                        break
            return host.future.result() if host.closed else None
        finally:
            if not self._tty_hung_up:
                with suppress(OSError, ValueError):
                    self.renderer.clear_tail()
            self._leave_raw_mode(loop)
            await host.aclose()


async def run_standalone_sheet[T](sheet: InteractiveSheet[T]) -> T | None:
    """Display a Live sheet, returning None on cancellation or without a usable TTY."""
    if not standalone_sheet_available():
        return None
    if not supports_interactive_scrollback():
        from fast_agent.ui.live.sheets import StandaloneSheetApp, run_sheet_app

        app = StandaloneSheetApp(sheet)
        try:
            return await run_sheet_app(app)
        finally:
            await app.host.aclose()
    return await _StandaloneTerminal().run(sheet)
