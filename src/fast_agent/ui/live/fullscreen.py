"""Terminal driver shared by the fullscreen live interfaces."""

from __future__ import annotations

import asyncio
import os
import re
import select
import selectors
import signal
import sys
import time
from codecs import getincrementaldecoder
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from textual.app import App

if TYPE_CHECKING:
    from textual.driver import Driver
    from textual.message import Message


_KITTY_APC_ACK_RE = re.compile(r"\x1b_G[^\x1b]*\x1b\\")


def _build_hangup_safe_linux_driver_class() -> type[Driver] | None:
    if sys.platform == "win32":
        return None
    try:
        from textual import events as textual_events
        from textual._parser import ParseError
        from textual._xterm_parser import XTermParser
        from textual.drivers.linux_driver import LinuxDriver
        from textual.geometry import Size
    except Exception:
        return None

    class _HangupSafeLinuxDriver(LinuxDriver):
        """LinuxDriver subclass with PTY-hangup safety and reliable TIOCGWINSZ/SIGWINCH sync."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._hung_up: bool = False
            self._suspended: bool = False
            self._loop: asyncio.AbstractEventLoop | None = None
            self._last_pty_size: tuple[int, int] | None = None

        def _trigger_hangup(self) -> None:
            if self._hung_up:
                return
            self._hung_up = True
            self.exit_event.set()
            notify_fn = getattr(self._app, "_on_terminal_hangup", None)
            if callable(notify_fn):
                with suppress(RuntimeError, Exception):
                    self._app.call_from_thread(notify_fn)

        def _get_terminal_size(self) -> tuple[int, int]:
            # Query kernel TIOCGWINSZ on self.fileno directly first so stale $COLUMNS/$LINES
            # environment variables never mask live PTY resizes across herdr/tmux viewers.
            with suppress(OSError, ValueError):
                sz = os.get_terminal_size(self.fileno)
                if sz.columns > 0 and sz.lines > 0:
                    return (sz.columns, sz.lines)
            return super()._get_terminal_size()

        def _sync_pty_size(self) -> bool:
            if self._hung_up or self._suspended or self.exit_event.is_set():
                return False
            width, height = self._get_terminal_size()
            app_size = getattr(self._app, "size", None)
            app_dims = (int(app_size.width), int(app_size.height)) if app_size is not None else None
            if self._last_pty_size == (width, height) and app_dims == (width, height):
                return False
            self._last_pty_size = (width, height)
            if app_dims == (width, height):
                return False
            loop = self._loop
            if loop is None or loop.is_closed():
                return False
            textual_size = Size(width, height)
            resize_ev = textual_events.Resize(textual_size, textual_size)
            with suppress(RuntimeError, Exception):
                asyncio.run_coroutine_threadsafe(
                    self._app._post_message(resize_ev),
                    loop=loop,
                )
                return True
            return False

        def _enable_mouse_support(self) -> None:
            """Enable cell-coordinate SGR click, wheel, and button-drag (`?1002h`) without `?1003h`, `?1015h`, or `?1016h`."""
            if not self._mouse:
                return
            write = self.write
            write("\x1b[?1003l")
            write("\x1b[?1015l")
            write("\x1b[?1016l")
            write("\x1b[?1000h")
            write("\x1b[?1002h")
            write("\x1b[?1006h")
            self.flush()

        def _query_in_band_window_resize(self) -> None:
            """Stop any resize reports inherited from a previous terminal owner."""
            self.write("\x1b[?2048l")

        def _enable_in_band_window_resize(self) -> None:
            """Keep kernel TIOCGWINSZ + SIGWINCH as single source of truth (never enable ?2048h)."""

        def _enable_mouse_pixels(self) -> None:
            """Keep SGR mouse reporting in cell coordinates.

            DEC Mode 2048 (`CSI 48;...t`) in-band resize reporting is disabled so kernel
            `TIOCGWINSZ` stays the single source of truth; enabling `?1016h` pixel mouse
            reporting without `CSI 48;...t` leaves `terminal_pixel_size` unset and delivers
            raw pixel coordinates as cells.
            """
            self._mouse_pixels = False

        def _disable_mouse_support(self) -> None:
            if not self._mouse:
                return
            write = self.write
            write("\x1b[?1000l")
            write("\x1b[?1002l")
            write("\x1b[?1003l")
            write("\x1b[?1015l")
            write("\x1b[?1006l")
            write("\x1b[?1016l")
            self.flush()

        def _disable_herdr_focus_reporting(self) -> None:
            # Inside herdr-core, any non-observer viewer losing focus forwards ESC[O
            # while dec_mode(1004) is enabled. Disable ?1004 so another active viewer
            # does not get blurred; herdr-core still tracks viewer_focus and SIGWINCH.
            if os.environ.get("HC_TERMINAL_ID"):
                self.write("[?1004l")
                self.flush()

        def start_application_mode(self) -> None:
            with suppress(RuntimeError):
                self._loop = asyncio.get_running_loop()
            super().start_application_mode()
            self._disable_herdr_focus_reporting()
            self._last_pty_size = self._get_terminal_size()
            # LinuxDriver ignores SIGWINCH once DEC Mode 2048 (_in_band_window_resize) is
            # negotiated, which drops TIOCSWINSZ-only resizes on multiplexer viewer switches.
            if hasattr(signal, "SIGWINCH") and self._writer_thread is not None:

                def _on_sigwinch(_signum: int, _frame: Any) -> None:
                    self._sync_pty_size()

                with suppress(OSError, ValueError):
                    signal.signal(signal.SIGWINCH, _on_sigwinch)

        def suspend_application_mode(self) -> None:
            # Keep writes enabled until super().suspend_application_mode() finishes
            # flushing terminal teardown sequences (Kitty keyboard protocol pop,
            # alt-screen exit, mouse/paste/focus disable) and stops WriterThread.
            try:
                super().suspend_application_mode()
            finally:
                self._suspended = True

        def resume_application_mode(self) -> None:
            self._suspended = False
            super().resume_application_mode()
            self._disable_herdr_focus_reporting()
            self._last_pty_size = None
            self._sync_pty_size()

        def write(self, data: str) -> None:
            if self._hung_up or self._suspended:
                return
            wt = self._writer_thread
            if wt is not None and not wt.is_alive():
                self._trigger_hangup()
                return
            super().write(data)

        def stop_application_mode(self) -> None:
            wt = self._writer_thread
            if self._hung_up or (wt is not None and not wt.is_alive()):
                with suppress(Exception):
                    self.disable_input()
                return
            super().stop_application_mode()

        def close(self) -> None:
            wt = self._writer_thread
            if self._hung_up or (wt is not None and not wt.is_alive()):
                # An empty buffer flushes successfully even on a revoked PTY.
                # Late writer-thread or shutdown output still needs a usable fd.
                outputs = select.poll()
                for stream in (
                    self._file,
                    sys.stdout,
                    sys.stderr,
                    sys.__stdout__,
                    sys.__stderr__,
                ):
                    if stream is not None:
                        with suppress(AttributeError, OSError, ValueError):
                            outputs.register(stream.fileno(), 0)
                for fd, events in outputs.poll(0):
                    if events & (select.POLLHUP | select.POLLERR):
                        with open(os.devnull, "wb") as sink:
                            os.dup2(sink.fileno(), fd)
                return
            super().close()

        def run_input_thread(self) -> None:
            selector = selectors.SelectSelector()
            try:
                selector.register(self.fileno, selectors.EVENT_READ)
            except (OSError, ValueError):
                selector.close()
                self._trigger_hangup()
                return

            fileno = self.fileno
            event_read = selectors.EVENT_READ
            parser = XTermParser(self._debug)

            def dispatch(event: Message) -> None:
                # A late CSI 48 reply from Stream can span reads or include subparameters.
                # Textual enables pixel decoding *while parsing* it. Undo that before
                # the next token, even if a cell-coordinate tap is in the same read.
                if isinstance(event, textual_events.Resize):
                    parser.mouse_pixels = False
                    return
                self.process_message(event)

            get_time = time.monotonic
            decode = getincrementaldecoder("utf-8")(errors="replace").decode
            apc_carry = ""

            try:
                while not self.exit_event.is_set():
                    timeout_time = parser._timeout_time
                    if timeout_time is not None:
                        select_timeout = min(0.1, max(0.005, timeout_time - get_time()))
                    else:
                        select_timeout = 0.1
                    try:
                        ready = selector.select(select_timeout)
                    except (OSError, ValueError):
                        self._trigger_hangup()
                        return
                    if not ready and apc_carry:
                        carry = apc_carry
                        apc_carry = ""
                        for ev in parser.feed(carry):
                            dispatch(ev)
                    for _idx, (_key, mask) in enumerate(ready):
                        if mask & event_read:
                            try:
                                raw = os.read(fileno, 4096)
                            except (BlockingIOError, InterruptedError):
                                continue
                            except OSError:
                                self._trigger_hangup()
                                return
                            if not raw:
                                # EOF on stdin / deleted PTY / /dev/null — never spin!
                                self._trigger_hangup()
                                return
                            unicode_data = apc_carry + decode(raw, final=False)
                            apc_carry = ""
                            if "\x1b_G" in unicode_data:
                                unicode_data = _KITTY_APC_ACK_RE.sub("", unicode_data)
                                apc_idx = unicode_data.rfind("\x1b_G")
                                if apc_idx != -1 and len(unicode_data) - apc_idx < 512:
                                    apc_carry = unicode_data[apc_idx:]
                                    unicode_data = unicode_data[:apc_idx]
                            if unicode_data:
                                for ev in parser.feed(unicode_data):
                                    dispatch(ev)
                    for ev in parser.tick():
                        dispatch(ev)

                with suppress(OSError, ValueError, KeyError):
                    selector.unregister(fileno)
            finally:
                with suppress(Exception):
                    selector.close()
                with suppress(EOFError, ParseError, Exception):
                    for _ in parser.feed(""):
                        pass

    return _HangupSafeLinuxDriver


_HANGUP_SAFE_LINUX_DRIVER_CLS = _build_hangup_safe_linux_driver_class()


class FullscreenApp[ResultT](App[ResultT]):
    """Keep every fullscreen surface on the same PTY size and cell mouse protocol."""

    def get_driver_class(self) -> type[Driver]:
        cls = super().get_driver_class()
        if _HANGUP_SAFE_LINUX_DRIVER_CLS is not None and cls.__name__ == "LinuxDriver":
            return _HANGUP_SAFE_LINUX_DRIVER_CLS
        return cls

    def _on_terminal_hangup(self) -> None:
        self.exit()
