"""POSIX terminal ownership, keyboard decoding and resizing for Live scrollback."""

from __future__ import annotations

import asyncio
import codecs
import errno
import os
import shutil
import signal
import sys
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager, suppress
from string import ascii_lowercase
from typing import TYPE_CHECKING, Any, TextIO, cast

from fast_agent.ui.live.sheet_host import InputEvent, KeyEvent, PasteEvent, TextEvent
from fast_agent.ui.live.stream_renderer import (
    AUTOWRAP_ON,
    CURSOR_SHOW,
    ESU,
    PrimaryStreamRenderer,
)
from fast_agent.ui.live.styles import GlyphMode, no_color_enabled, resolve_glyph_set
from fast_agent.ui.terminal_streams import (
    ensure_blocking_tty_outputs,
    mark_live_stdin_owner,
    termios,
    unwrap_tty_stream,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator


# Terminal mode sequences (NEVER alt-screen, NEVER mouse tracking, NEVER CSI 2J).
BRACKETED_PASTE_ON = "\x1b[?2004h"
BRACKETED_PASTE_OFF = "\x1b[?2004l"
FOCUS_EVENTS_ON = "\x1b[?1004h"
FOCUS_EVENTS_OFF = "\x1b[?1004l"
IN_BAND_RESIZE_ON = "\x1b[?2048h"
IN_BAND_RESIZE_OFF = "\x1b[?2048l"
MOUSE_TRACKING_OFF = "\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1015l\x1b[?1016l\x1b[?1006l\x1b[?1007l"
TERMINAL_CLEANUP_SEQ = (
    MOUSE_TRACKING_OFF
    + BRACKETED_PASTE_OFF
    + FOCUS_EVENTS_OFF
    + IN_BAND_RESIZE_OFF
    + CURSOR_SHOW
    + AUTOWRAP_ON
    + ESU
)

_PASTE_START = "\x1b[200~"
_PASTE_END = "\x1b[201~"

_TTY_HANGUP_ERRNOS = frozenset({errno.EPIPE, errno.EIO, errno.ENXIO, errno.EBADF, errno.ECONNRESET})


class TerminalInputParser:
    """Incremental UTF-8 + ANSI escape + bracketed paste state machine."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf: str = ""
        self._in_paste: bool = False
        self._paste_chunks: list[str] = []

    def feed(self, data: bytes) -> list[InputEvent]:
        """Decode ``data`` and return all complete input events parsed so far."""
        if not data:
            return []
        self._buf += self._decoder.decode(data, final=False)
        return self._drain(flush_escape=False)

    @property
    def needs_timeout(self) -> bool:
        """Only a bare Escape or incomplete terminal reply can expire on its own."""
        return not self._in_paste and (self._buf == "\x1b" or self._buf.startswith("\x1b_"))

    def flush_pending_escape(self) -> list[InputEvent]:
        """Flush a trailing bare ``ESC`` if no continuation bytes arrived."""
        return self._drain(flush_escape=True)

    def _drain(self, *, flush_escape: bool) -> list[InputEvent]:
        events: list[InputEvent] = []
        buf = self._buf
        idx = 0
        n = len(buf)

        while idx < n:
            if self._in_paste:
                end_pos = buf.find(_PASTE_END, idx)
                if end_pos != -1:
                    self._paste_chunks.append(buf[idx:end_pos])
                    events.append(PasteEvent(text="".join(self._paste_chunks)))
                    self._paste_chunks.clear()
                    self._in_paste = False
                    idx = end_pos + len(_PASTE_END)
                    continue
                # Keep potential partial prefix of _PASTE_END in buffer.
                keep = len(_PASTE_END) - 1
                if n - idx > keep:
                    self._paste_chunks.append(buf[idx : n - keep])
                    idx = n - keep
                break

            ch = buf[idx]
            if ch == "\x1b":
                if idx + 1 >= n:
                    if flush_escape:
                        events.append(KeyEvent("escape"))
                        idx += 1
                    break

                nxt = buf[idx + 1]
                if nxt in ("\x7f", "\x08"):
                    events.append(KeyEvent("alt_backspace"))
                    idx += 2
                    continue
                if nxt in ("\r", "\n"):
                    events.append(KeyEvent("alt_enter"))
                    idx += 2
                    continue
                if nxt == "\x16":
                    events.append(KeyEvent("ctrl_alt_v"))
                    idx += 2
                    continue
                if nxt == "_":
                    # APC sequence (e.g. Kitty graphics ack \x1b_Gi=...;OK\x1b\\): swallow cleanly.
                    end_apc = buf.find("\x1b\\", idx + 2)
                    if end_apc == -1:
                        if flush_escape:
                            idx = n
                        break
                    idx = end_apc + 2
                    continue

                if nxt == "[":
                    # Check bracketed paste start first.
                    if buf.startswith(_PASTE_START, idx):
                        self._in_paste = True
                        self._paste_chunks.clear()
                        idx += len(_PASTE_START)
                        continue
                    if _PASTE_START.startswith(buf[idx:]):
                        # Incomplete prefix of [200~
                        break

                    # Parse CSI sequence: [ <params> <final byte 0x40..0x7E>
                    j = idx + 2
                    while j < n and not (0x40 <= ord(buf[j]) <= 0x7E):
                        j += 1
                    if j >= n:
                        # Incomplete CSI sequence — wait for more bytes.
                        break
                    seq = buf[idx : j + 1]
                    if seq == "\x1b[M":
                        # Legacy X10 mouse packet (`CSI M Cb Cx Cy`): swallow 3 payload bytes cleanly.
                        if j + 4 > n:
                            break
                        idx = j + 4
                        continue
                    idx = j + 1
                    if seq.startswith("\x1b[48;") and seq.endswith("t"):
                        parts = seq[5:-1].split(";")
                        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                            rows_val = int(parts[0])
                            cols_val = int(parts[1])
                            if cols_val > 0 and rows_val > 0:
                                events.append(KeyEvent(f"resize:{cols_val}x{rows_val}"))
                        continue
                    key = _CSI_MAP.get(seq)
                    if key is not None:
                        events.append(KeyEvent(key))
                    continue

                if nxt == "O":
                    if idx + 2 >= n:
                        break
                    seq = buf[idx : idx + 3]
                    idx += 3
                    key = _SS3_MAP.get(seq)
                    if key is not None:
                        events.append(KeyEvent(key))
                    continue

                # Unrecognized ESC+printable -> alt_<char> (never synthesize bare escape on Alt+letter!)
                if nxt.isprintable() and not nxt.isspace():
                    events.append(KeyEvent(f"alt_{nxt.lower()}"))
                    idx += 2
                    continue
                events.append(KeyEvent("escape"))
                idx += 1
                continue

            ctrl_key = _CTRL_MAP.get(ch)
            if ctrl_key is not None:
                events.append(KeyEvent(ctrl_key))
                idx += 1
                continue

            # Batch contiguous printable characters into one TextEvent.
            start = idx
            while idx < n and buf[idx] != "\x1b" and buf[idx] not in _CTRL_MAP:
                idx += 1
            text_chunk = buf[start:idx]
            if text_chunk:
                events.append(TextEvent(text=text_chunk))

        self._buf = buf[idx:]
        return events


_CTRL_MAP: dict[str, str] = {
    "\x00": "ctrl_space",
    "\r": "enter",
    "\n": "ctrl_j",
    "\x7f": "backspace",
    "\x08": "backspace",
    "\x09": "tab",
    "\x01": "ctrl_a",
    "\x02": "ctrl_b",
    "\x03": "ctrl_c",
    "\x04": "ctrl_d",
    "\x05": "ctrl_e",
    "\x06": "ctrl_f",
    "\x07": "ctrl_g",
    "\x0b": "ctrl_k",
    "\x0c": "ctrl_l",
    "\x0e": "ctrl_n",
    "\x0f": "ctrl_o",
    "\x10": "ctrl_p",
    "\x12": "ctrl_r",
    "\x13": "ctrl_s",
    "\x14": "ctrl_t",
    "\x15": "ctrl_u",
    "\x16": "ctrl_v",
    "\x17": "ctrl_w",
    "\x18": "ctrl_x",
    "\x19": "ctrl_y",
    "\x1a": "ctrl_z",
}


def _modified_keys() -> dict[str, str]:
    """Map complete xterm modifyOtherKeys and CSI-u sequences to the same keys."""
    keys = {
        (13, 2): "shift_enter",
        (13, 3): "alt_enter",
        (13, 5): "ctrl_enter",
        (32, 5): "ctrl_space",
        (127, 3): "alt_backspace",
        (ord("v"), 7): "ctrl_alt_v",
    }
    for letter in ascii_lowercase:
        keys[ord(letter), 3] = f"alt_{letter}"
        keys[ord(letter), 5] = f"ctrl_{letter}"

    bindings = {}
    for (code, modifier), key in keys.items():
        bindings[f"\x1b[27;{modifier};{code}~"] = key
        # Ignore Caps Lock and Num Lock bits only. A distinct Ctrl+M remains a
        # newline, while an ordinary carriage return still means Enter.
        for locks in (0, 64, 128, 192):
            bindings[f"\x1b[{code};{modifier + locks}u"] = key
    return bindings


_CSI_MAP: dict[str, str] = {
    "\x1b[A": "up",
    "\x1b[B": "down",
    "\x1b[C": "right",
    "\x1b[D": "left",
    "\x1b[1;2A": "shift_up",
    "\x1b[1;2B": "shift_down",
    "\x1b[1;3A": "alt_up",
    "\x1b[1;3B": "alt_down",
    "\x1b[1;3C": "alt_right",
    "\x1b[1;3D": "alt_left",
    "\x1b[1;5A": "ctrl_up",
    "\x1b[1;5B": "ctrl_down",
    "\x1b[1;5C": "ctrl_right",
    "\x1b[1;5D": "ctrl_left",
    **_modified_keys(),
    "\x1b[Z": "shift_tab",
    "\x1b[1;2Z": "shift_tab",
    "\x1b[H": "home",
    "\x1b[F": "end",
    "\x1b[1~": "home",
    "\x1b[4~": "end",
    "\x1b[3~": "delete",
    "\x1b[5~": "pageup",
    "\x1b[6~": "pagedown",
    "\x1b[5;2~": "shift_pageup",
    "\x1b[6;2~": "shift_pagedown",
    "\x1b[5;3~": "alt_pageup",
    "\x1b[6;3~": "alt_pagedown",
    "\x1b[11~": "f1",
    "\x1b[12~": "f2",
    "\x1b[13~": "f3",
    "\x1b[13;2~": "shift_f3",
    "\x1b[1;2R": "shift_f3",
    "\x1b[14~": "f4",
    "\x1b[15~": "f5",
    "\x1b[17~": "f6",
    "\x1b[17;2~": "shift_f6",
    "\x1b[18~": "f7",
    "\x1b[19~": "f8",
    "\x1b[20~": "f9",
    "\x1b[21~": "f10",
    "\x1b[23~": "f11",
    "\x1b[I": "focus_in",
    "\x1b[O": "focus_out",
}

_SS3_MAP: dict[str, str] = {
    "\x1bOA": "up",
    "\x1bOB": "down",
    "\x1bOC": "right",
    "\x1bOD": "left",
    "\x1bOH": "home",
    "\x1bOF": "end",
    "\x1bOP": "f1",
    "\x1bOQ": "f2",
    "\x1bOR": "f3",
    "\x1bOS": "f4",
}


class ScrollbackTerminal(ABC):
    """One raw input reader and one primary-screen renderer per terminal."""

    def __init__(
        self,
        *,
        renderer: PrimaryStreamRenderer | None = None,
        output_stream: TextIO | None = None,
        input_fd: int | None = None,
        input_queue: asyncio.Queue[bytes | None] | None = None,
        cols: int | None = None,
        rows: int | None = None,
        glyph_mode: GlyphMode = "auto",
        no_color: bool | None = None,
    ) -> None:
        stream = sys.stdout if output_stream is None else output_stream
        # Raw mode control sequences must bypass the same proxy as frame writes.
        self._output_stream = cast("TextIO", unwrap_tty_stream(stream) or stream)
        self._no_color = no_color_enabled() if no_color is None else no_color
        self._glyphs = resolve_glyph_set(glyph_mode)
        self.renderer = (
            renderer
            if renderer is not None
            else PrimaryStreamRenderer(
                self._output_stream,
                cols=cols,
                rows=rows,
                glyph_mode=glyph_mode,
                no_color=self._no_color,
            )
        )

        self._input_fd = input_fd
        self._external_input_queue = input_queue
        self._input_queue: asyncio.Queue[bytes | None] = (
            input_queue if input_queue is not None else asyncio.Queue()
        )
        self._parser = TerminalInputParser()
        self._escape_deadline = 0.0

        self._suspended_for_overlay = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._active_tty_fd: int | None = None
        self._saved_tty: tuple[list[Any], bool] | None = None
        self._reader_registered = False
        self._tty_hung_up = False
        self._restore_sigwinch: Callable[[], None] | None = None
        self._restore_sighup: Callable[[], None] | None = None

    @abstractmethod
    def _apply_terminal_size(self, cols: int, rows: int) -> None:
        """Update the layout and request a repaint for the new viewport."""

    @abstractmethod
    def _redraw(self, *, force: bool = False) -> None:
        """Schedule or perform a repaint."""

    async def _read_chunk(self, *, tick: float | None = None) -> bytes | None:
        # Spinner and resize redraws must not restart a pending lone Escape's timer.
        if self._parser.needs_timeout:
            now = time.monotonic()
            self._escape_deadline = self._escape_deadline or now + 0.03
            tick = self._escape_deadline - now
        else:
            self._escape_deadline = 0.0
        async with asyncio.timeout(tick):
            return await self._input_queue.get()

    def _detach_tty_reader(self) -> None:
        if self._reader_registered and self._active_tty_fd is not None and self._loop is not None:
            with suppress(Exception):
                self._loop.remove_reader(self._active_tty_fd)
            self._reader_registered = False
            mark_live_stdin_owner(-1)

    def _on_tty_hangup(self) -> None:
        if self._tty_hung_up:
            return
        self._tty_hung_up = True
        self._detach_tty_reader()
        # Drain/clear any buffered TextIOWrapper bytes now under suppress(OSError)
        # so CPython's interpreter finalizer never fails flushing sys.stdout with exit 120!
        with suppress(Exception):
            self._output_stream.flush()
        with suppress(Exception):
            self._input_queue.put_nowait(None)

    def _on_sighup(self) -> None:
        # A supervisor can send SIGHUP while the terminal is still attached.
        if (
            self._reader_registered
            and self._active_tty_fd is not None
            and os.isatty(self._active_tty_fd)
        ):
            with suppress(OSError, ValueError):
                self.renderer.clear_tail()
                self._write_raw(TERMINAL_CLEANUP_SEQ)
        self._on_tty_hangup()

    @contextmanager
    def _terminal_writes(self) -> Generator[None]:
        """Handle lost TTYs only at the output boundary, never around sheet logic."""
        try:
            yield
        except (BlockingIOError, InterruptedError):
            return
        except OSError as exc:
            if exc.errno not in _TTY_HANGUP_ERRNOS:
                raise
            self._on_tty_hangup()

    def _write_raw(self, seq: str) -> None:
        if self._tty_hung_up:
            return
        with self._terminal_writes():
            self._output_stream.write(seq)
            self._output_stream.flush()

    def _query_live_tty_size(self) -> os.terminal_size | None:
        for candidate_fd in (self._active_tty_fd, self._resolve_tty_fd()):
            if candidate_fd is not None:
                with suppress(OSError, ValueError):
                    size = os.get_terminal_size(candidate_fd)
                    if size.columns > 0 and size.lines > 0:
                        return size
        out_fileno = getattr(self._output_stream, "fileno", None)
        if callable(out_fileno):
            with suppress(OSError, ValueError):
                fd = out_fileno()
                if os.isatty(fd):
                    size = os.get_terminal_size(fd)
                    if size.columns > 0 and size.lines > 0:
                        return size
        return None

    def _query_terminal_size(self) -> os.terminal_size:
        live = self._query_live_tty_size()
        if live is not None:
            return live
        return shutil.get_terminal_size((self.renderer.cols, self.renderer.rows))

    # ------------------------------------------------------------------
    # POSIX terminal setup / suspend / guaranteed teardown
    # ------------------------------------------------------------------

    def _resolve_tty_fd(self) -> int | None:
        if self._external_input_queue is not None:
            return None
        if self._input_fd is not None:
            return self._input_fd
        try:
            if sys.stdin.isatty():
                return sys.stdin.fileno()
        except Exception:
            return None
        return None

    def _enter_raw_mode(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        fd = self._resolve_tty_fd()
        if self._external_input_queue is None:
            if fd is None or termios is None:
                raise RuntimeError("Scrollback requires an interactive POSIX TTY or an input queue")

        try:
            if fd is not None and termios is not None:
                # uvloop.add_reader sets O_NONBLOCK on the input's open file description.
                self._saved_tty = termios.tcgetattr(fd), os.get_blocking(fd)
                self._active_tty_fd = fd
                ensure_blocking_tty_outputs()
                mode = termios.tcgetattr(fd)
                # Clear CR/LF translations (ICRNL so Return arrives as \r, not \n) and
                # flow control (IXON/IXOFF), plus cbreak/no-echo/no-ISIG.
                mode[0] &= ~(
                    termios.ICRNL | termios.INLCR | termios.IGNCR | termios.IXON | termios.IXOFF
                )
                mode[3] &= ~(termios.ECHO | termios.ICANON | termios.ISIG)
                mode[6][termios.VMIN] = 1
                mode[6][termios.VTIME] = 0
                termios.tcsetattr(fd, termios.TCSADRAIN, mode)

                loop.add_reader(fd, self._on_stdin_readable, fd)
                self._reader_registered = True
                mark_live_stdin_owner(1)

            def _install_loop_safe_signal(
                sig: signal.Signals,
                cb: Callable[[], None],
            ) -> Callable[[], None] | None:
                with suppress(NotImplementedError, RuntimeError, ValueError, OSError):
                    prev_handler = signal.getsignal(sig)

                    def _on_sig(_signum: int, _frame: object) -> None:
                        with suppress(RuntimeError):
                            loop.call_soon_threadsafe(cb)

                    signal.signal(sig, _on_sig)
                    signal.siginterrupt(sig, False)

                    def _restore() -> None:
                        with suppress(Exception):
                            if prev_handler is not None and signal.getsignal(sig) is _on_sig:
                                signal.signal(sig, prev_handler)
                                if callable(prev_handler):
                                    signal.siginterrupt(sig, False)

                    return _restore
                return None

            if hasattr(signal, "SIGWINCH"):
                self._restore_sigwinch = _install_loop_safe_signal(
                    signal.SIGWINCH,
                    self._on_sigwinch,
                )

            if hasattr(signal, "SIGHUP") and self._restore_sighup is None:
                self._restore_sighup = _install_loop_safe_signal(
                    signal.SIGHUP,
                    self._on_sighup,
                )

            self._write_raw(
                MOUSE_TRACKING_OFF + BRACKETED_PASTE_ON + FOCUS_EVENTS_ON + IN_BAND_RESIZE_ON
            )
        except Exception:
            self._leave_raw_mode(loop)
            raise

    def _leave_raw_mode(
        self, loop: asyncio.AbstractEventLoop | None, *, keep_hangup_handler: bool = False
    ) -> None:
        if loop is not None:
            self._detach_tty_reader()
            if self._restore_sigwinch is not None:
                self._restore_sigwinch()
                self._restore_sigwinch = None
            if self._restore_sighup is not None and not keep_hangup_handler:
                self._restore_sighup()
                self._restore_sighup = None

        if self._saved_tty is not None and self._active_tty_fd is not None and termios is not None:
            mode, blocking = self._saved_tty
            with suppress(Exception):
                termios.tcsetattr(self._active_tty_fd, termios.TCSADRAIN, mode)
            with suppress(OSError):
                os.set_blocking(self._active_tty_fd, blocking)
            self._saved_tty = None

        with suppress(OSError, ValueError):
            self._write_raw(TERMINAL_CLEANUP_SEQ)

    def _on_stdin_readable(self, fd: int) -> None:
        try:
            chunk = os.read(fd, 4096)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            self._on_tty_hangup()
            return
        if not chunk:
            self._on_tty_hangup()
            return
        self._input_queue.put_nowait(chunk)

    def _reconcile_terminal_size(self, *, force_redraw: bool = False) -> None:
        if self._suspended_for_overlay or self._tty_hung_up:
            return
        live = self._query_live_tty_size()
        if live is not None and (live.columns, live.lines) != (
            self.renderer.cols,
            self.renderer.rows,
        ):
            self._apply_terminal_size(live.columns, live.lines)
            return
        if force_redraw:
            self._redraw(force=True)

    def _on_sigwinch(self) -> None:
        if self._suspended_for_overlay or self._tty_hung_up:
            return
        size = self._query_terminal_size()
        self._apply_terminal_size(size.columns, size.lines)

    def _handle_window_event(self, event: KeyEvent) -> bool:
        if event.name == "focus_out":
            return True
        if event.name == "focus_in":
            # Reconcile size only if PTY dimensions actually changed — never force redraw on hover focus!
            self._reconcile_terminal_size(force_redraw=False)
            return True
        if event.name.startswith("resize:"):
            live = self._query_live_tty_size()
            if live is not None:
                self._apply_terminal_size(live.columns, live.lines)
            else:
                cols_s, _, rows_s = event.name[7:].partition("x")
                if cols_s.isdigit() and rows_s.isdigit():
                    self._apply_terminal_size(int(cols_s), int(rows_s))
            return True
        return False
