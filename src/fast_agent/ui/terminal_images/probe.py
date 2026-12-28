"""Compatibility for textual-image's batched terminal probe.

Herdr can reply to primary DA before its Kitty graphics reply, and can emit
duplicate Kitty graphics replies (for example, from both the terminal core and
an attached viewer). textual-image 0.14.2 treats DA as an end marker, caching
a false negative and leaving the Kitty reply in the input stream; stopping
immediately after the first Kitty reply likewise leaves a duplicate reply to
echo into output and leak into the next prompt. Collect all replies and let the
stream settle briefly before restoring cooked mode. Keep the workaround scoped
to our initial probe, not a permanent library patch.
"""

from __future__ import annotations

import os
import re
import sys
import time
from contextlib import contextmanager, suppress
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from textual_image import _terminal as terminal

from fast_agent.ui.prompt.turn_input import suspend_turn_input
from fast_agent.ui.startup_screen import startup_screen_pending

_LIVE_STDIN_OWNERS = 0


def mark_live_stdin_owner(delta: int) -> None:
    """Track active raw-stdin UI owners (e.g. StreamSession) so probes never race fd 0."""
    global _LIVE_STDIN_OWNERS
    _LIVE_STDIN_OWNERS = max(0, _LIVE_STDIN_OWNERS + delta)


def _live_ui_owns_stdin() -> bool:
    if _LIVE_STDIN_OWNERS > 0:
        return True
    with suppress(Exception):
        from textual._context import active_app

        app = active_app.get()
        if app is not None and not getattr(app, "is_headless", False):
            return True
    return False


def _populate_passive_probe_result() -> None:
    """Populate `probe_terminal._result` passively via ioctl + env when stdin is already owned."""
    cell_w, cell_h = 9, 18
    with suppress(OSError, ValueError, ZeroDivisionError):
        rows, cols, width_px, height_px = terminal.get_tiocgwinsz()
        if rows > 0 and cols > 0 and width_px > 0 and height_px > 0:
            cw = int(width_px / cols)
            ch = int(height_px / rows)
            if cw > 0 and ch > 0:
                cell_w, cell_h = cw, ch
    term_prog = os.environ.get("TERM_PROGRAM", "").lower()
    term_name = os.environ.get("TERM", "").lower()
    tgp_supported = bool(
        os.environ.get("HERDR_ENV") == "1"
        or os.environ.get("HC_TERMINAL_ID")
        or os.environ.get("KITTY_WINDOW_ID")
        or os.environ.get("GHOSTTY_RESOURCES_DIR")
        or term_prog in {"ghostty", "kitty"}
        or "kitty" in term_name
        or "ghostty" in term_name
    )
    cast("Any", terminal.probe_terminal)._result = terminal.TerminalCapabilities(
        cell_size=terminal.CellSize(cell_w, cell_h),
        sixel=False,
        tgp=tgp_supported,
    )


if TYPE_CHECKING:
    from collections.abc import Generator

_PRIMARY_DA = re.compile(r"\x1b\[\?[0-9;]*c")
_GRAPHICS_REPLY = re.compile(r"\x1b_G[^\x1b]*\x1b\\")
# Non-graphics terminals never answer the Kitty query. Give asynchronous
# replies a short grace period without imposing the full timeout on them.
_CELL_REPLY = re.compile(r"\x1b\[6;[0-9]+;[0-9]+t")
_REPLY_GRACE_SECONDS = 0.25
# Brief quiet window after expected replies arrive to absorb duplicate graphics
# replies before restoring echo on the TTY.
_REPLY_SETTLE_SECONDS = 0.08
_MAX_REPLY_CHARS = 8192


_LIVE_REPLY = re.compile(rf"{_GRAPHICS_REPLY.pattern}|{_PRIMARY_DA.pattern}|{_CELL_REPLY.pattern}")
# A read may end anywhere in a response, even between ESC and the final backslash.
_LIVE_PARTIAL = re.compile(
    r"\x1b(?:_(?:G[^\x1b]{0,508}\x1b?)?|\[(?:\?[0-9;]{0,64}|6(?:;[0-9;]{0,16})?)?)?\Z"
)


class LiveImageProbe:
    """Use the fullscreen driver's sole input stream, never a second reader or a wait."""

    def __init__(self) -> None:
        self.query = terminal._tgp_support_query() + "\x1b[16t\x1b[c"
        _populate_passive_probe_result()

    @classmethod
    def if_needed(cls) -> LiveImageProbe | None:
        return None if hasattr(terminal.probe_terminal, "_result") else cls()

    def _consume(self, match: re.Match[str]) -> str:
        reply = match[0]
        if len(reply) > 512:
            return ""
        sixel, tgp, width, height = terminal._parse_probe_response(reply)
        probe = cast("Any", terminal.probe_terminal)
        caps = probe._result
        if width and height:
            caps = caps._replace(cell_size=terminal.CellSize(width, height))
        if sixel or tgp:
            caps = caps._replace(sixel=caps.sixel or sixel, tgp=caps.tgp or tgp)
        probe._result = caps
        return ""

    def filter_input(self, data: str) -> tuple[str, str]:
        """Return keys for Textual now and a possible reply prefix for the next read."""
        if "\x1b" not in data:
            return data, ""
        data = _LIVE_REPLY.sub(self._consume, data)
        partial = _LIVE_PARTIAL.search(data)
        if partial:
            return data[: partial.start()], partial[0]
        return data, ""


def _has_incomplete_graphics_reply(sequence: str) -> bool:
    if sequence.endswith(("\x1b", "\x1b_")):
        return True
    last_start = sequence.rfind("\x1b_G")
    if last_start == -1:
        return False
    return sequence.find("\x1b\\", last_start + 3) == -1


@contextmanager
def _capture_replies(timeout: float | None = None) -> Generator[SimpleNamespace]:
    if sys.__stdin__ is None:
        raise terminal.TerminalError("stdin is closed")
    fd = sys.__stdin__.buffer.fileno()
    response = SimpleNamespace(sequence="")
    try:
        rows, cols, width, height = terminal.get_tiocgwinsz()
        need_cell_reply = not (rows and cols and int(width / cols) and int(height / rows))
    except OSError:
        need_cell_reply = True
    with suspend_turn_input(), terminal.capture_mode():
        yield response
        deadline = time.monotonic() + (timeout if timeout is not None else 2.0)
        da_deadline: float | None = None
        last_rx: float | None = None
        while len(response.sequence) < _MAX_REPLY_CHARS:
            has_da = _PRIMARY_DA.search(response.sequence) is not None
            has_cell = not need_cell_reply or _CELL_REPLY.search(response.sequence) is not None
            has_graphics = _GRAPHICS_REPLY.search(response.sequence) is not None
            in_graphics_reply = _has_incomplete_graphics_reply(response.sequence)
            now = time.monotonic()
            if has_da and da_deadline is None:
                da_deadline = min(deadline, now + _REPLY_GRACE_SECONDS)
            if in_graphics_reply:
                base = last_rx if last_rx is not None else now
                end = min(deadline, base + _REPLY_GRACE_SECONDS)
            elif has_da and has_cell and has_graphics:
                base = last_rx if last_rx is not None else now
                end = min(deadline, base + _REPLY_SETTLE_SECONDS)
            else:
                end = da_deadline if da_deadline is not None else deadline
            # Silent PTYs otherwise stall fullscreen workbench startup
            # for two seconds. Once replies start, keep the full drain budget.
            if last_rx is None and startup_screen_pending():
                end = min(end, now + 0.5)
            remaining = end - now
            if remaining <= 0:
                break
            try:
                chunk = terminal.read(fd, 1, remaining)
            except TimeoutError:
                break
            if not chunk:
                break
            response.sequence += chunk
            last_rx = time.monotonic()


def prepare_terminal_image_probe() -> None:
    """Populate the library cache before renderable import selects a backend.

    Use textual-image's platform-specific IO and parser, preserving its tmux,
    Windows and cell-size handling. Never probe redirected/noninteractive IO,
    and never send escape queries if a live raw-stdin TUI already owns fd 0.
    """
    if hasattr(terminal.probe_terminal, "_result"):
        return
    if not (
        sys.__stdout__ is not None
        and sys.__stdout__.isatty()
        and sys.__stdin__ is not None
        and sys.__stdin__.isatty()
    ):
        return
    if _live_ui_owns_stdin():
        _populate_passive_probe_result()
        return
    original_capture = terminal.capture_until_primary_da
    terminal.capture_until_primary_da = _capture_replies
    try:
        terminal.probe_terminal()
    finally:
        terminal.capture_until_primary_da = original_capture
