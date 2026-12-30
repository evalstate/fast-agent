"""Small helpers for terminal-like streams and serialized TTY control writes."""

from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Protocol, TypeGuard, runtime_checkable

from rich.file_proxy import FileProxy

try:
    import termios
except ImportError:  # pragma: no cover - non-POSIX
    termios = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from typing import Any, TextIO

_CONTROL_LOCK = threading.RLock()
_ACTIVE_TTY_CONTROL_STREAM: TtyCapableStream | None = None
_ACTIVE_TTY_CONTROL_WRITER: Callable[[str], object] | None = None
_DEDICATED_BLOCKING_TTY_FDS: dict[tuple[int, int], int] = {}


_LIVE_STDIN_OWNERS = 0


def mark_live_stdin_owner(delta: int) -> None:
    """Track Live keyboard readers so terminal probes never race fd 0."""
    global _LIVE_STDIN_OWNERS
    _LIVE_STDIN_OWNERS = max(0, _LIVE_STDIN_OWNERS + delta)


def live_stdin_owned() -> bool:
    """Return True while a Live session or standalone prompt owns stdin."""
    return _LIVE_STDIN_OWNERS > 0


@contextmanager
def preserve_tty_blocking(fd: int) -> Generator[None, None, None]:
    """uvloop readers can leave O_NONBLOCK on the shell's shared terminal descriptor."""
    blocking = os.get_blocking(fd)
    try:
        yield
    finally:
        with suppress(OSError):
            os.set_blocking(fd, blocking)


def _tty_device_key(fd: int) -> tuple[int, int] | None:
    if (
        os.name == "nt"
        or not hasattr(os, "ttyname")
        or not hasattr(os, "O_NOCTTY")
        or not hasattr(os, "get_blocking")
    ):
        return None
    try:
        if not os.isatty(fd):
            return None
        st = os.fstat(fd)
    except OSError:
        return None
    return (st.st_dev, st.st_rdev)


def ensure_blocking_tty_outputs() -> None:
    """Decouple stdout (fd 1) and stderr (fd 2) onto dedicated blocking TTY descriptions.

    When uvloop, Textual, or StreamSession registers a non-blocking reader on stdin (fd 0),
    O_NONBLOCK applies to the kernel open file description shared by fds 0/1/2 on a PTY.
    Textual's LinuxDriver WriterThread writes to the output terminal without catching
    BlockingIOError. If the output shares stdin's non-blocking description, large frames
    can kill WriterThread and deadlock the UI queue. Opening a fresh O_WRONLY TTY description per
    distinct terminal device and dup2-ing it onto each stream's own fd keeps terminal writes
    100% blocking without merging distinct stdout/stderr TTY devices.
    """
    grouped_fds: dict[tuple[int, int], list[int]] = {}
    device_paths: dict[tuple[int, int], str | None] = {}

    for candidate in (sys.__stdout__, sys.__stderr__):
        if candidate is None:
            continue
        try:
            fd = candidate.fileno()
        except Exception:
            continue
        device_key = _tty_device_key(fd)
        if device_key is None:
            continue
        grouped_fds.setdefault(device_key, []).append(fd)
        if device_key not in device_paths:
            try:
                device_paths[device_key] = os.ttyname(fd)
            except OSError:
                device_paths[device_key] = None

    if not grouped_fds:
        return

    with _CONTROL_LOCK:
        for device_key, fds in grouped_fds.items():
            dedicated_fd = _DEDICATED_BLOCKING_TTY_FDS.get(device_key)
            if dedicated_fd is not None:
                try:
                    if (
                        not os.isatty(dedicated_fd)
                        or not os.get_blocking(dedicated_fd)
                        or _tty_device_key(dedicated_fd) != device_key
                    ):
                        os.close(dedicated_fd)
                        _DEDICATED_BLOCKING_TTY_FDS.pop(device_key, None)
                        dedicated_fd = None
                except OSError:
                    _DEDICATED_BLOCKING_TTY_FDS.pop(device_key, None)
                    dedicated_fd = None

            if dedicated_fd is None:
                tty_path = device_paths.get(device_key)
                candidates = (
                    [(tty_path, False), ("/dev/tty", True)] if tty_path else [("/dev/tty", True)]
                )
                for path, is_fallback in candidates:
                    try:
                        opened = os.open(path, os.O_WRONLY | os.O_NOCTTY)
                    except OSError:
                        continue
                    if is_fallback and _tty_device_key(opened) != device_key:
                        os.close(opened)
                        continue
                    try:
                        os.set_blocking(opened, True)
                    except OSError:
                        pass
                    _DEDICATED_BLOCKING_TTY_FDS[device_key] = opened
                    dedicated_fd = opened
                    break

            if dedicated_fd is not None:
                for fd in dict.fromkeys(fds):
                    if fd != dedicated_fd:
                        try:
                            os.dup2(dedicated_fd, fd)
                        except OSError:
                            pass
            else:
                for fd in dict.fromkeys(fds):
                    try:
                        os.set_blocking(fd, True)
                    except OSError:
                        pass


@runtime_checkable
class TtyCapableStream(Protocol):
    def isatty(self) -> bool: ...

    def write(self, value: str) -> object: ...

    def flush(self) -> object: ...


class TerminalOutputProxy:
    """Route application text through the host while preserving direct terminal control."""

    def __init__(self, stream: TextIO, write: Callable[[str], int]) -> None:
        self.stream = stream
        self.write = write

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


def _is_textual_capture(stream: object) -> bool:
    cls = type(stream)
    return cls.__module__.startswith("textual") and cls.__name__.endswith("Capture")


def is_tty_stream(stream: object) -> TypeGuard[TtyCapableStream]:
    if not isinstance(stream, TtyCapableStream) or _is_textual_capture(stream):
        return False
    try:
        return stream.isatty()
    except Exception:
        return False


def unwrap_tty_stream(
    stream: object | None = None,
    *,
    allow_control_fallback: bool = False,
) -> TtyCapableStream | None:
    """Return an unwrapped TTY stream, bypassing host text capture."""
    if allow_control_fallback and _ACTIVE_TTY_CONTROL_STREAM is not None:
        if stream is None or stream is sys.stdout or _is_textual_capture(stream):
            if is_tty_stream(_ACTIVE_TTY_CONTROL_STREAM):
                return _ACTIVE_TTY_CONTROL_STREAM

    candidate: object = sys.stdout if stream is None else stream
    while isinstance(candidate, (FileProxy, TerminalOutputProxy)):
        candidate = (
            candidate.stream
            if isinstance(candidate, TerminalOutputProxy)
            else candidate.rich_proxied_file
        )
    if is_tty_stream(candidate):
        return candidate
    if allow_control_fallback and _ACTIVE_TTY_CONTROL_STREAM is not None:
        if is_tty_stream(_ACTIVE_TTY_CONTROL_STREAM):
            return _ACTIVE_TTY_CONTROL_STREAM
    return None


def supports_interactive_live() -> bool:
    """Interactive hosts need both a keyboard and a capable output terminal."""
    return (
        sys.stdin.isatty() and sys.stdout.isatty() and os.environ.get("TERM", "").lower() != "dumb"
    )


def supports_interactive_scrollback() -> bool:
    """Only the interactive primary screen requires a POSIX raw input reader."""
    return os.name == "posix" and termios is not None


def supports_one_shot_scrollback() -> bool:
    """Whether stdout can paint scrollback frames without depending on stdin."""
    return os.environ.get("TERM", "").lower() != "dumb" and unwrap_tty_stream() is not None


@contextmanager
def use_tty_control_stream(
    stream: object | None = None,
) -> Generator[TtyCapableStream | None, None, None]:
    """Preserve access to the real TTY control stream across stdout capture (e.g. Textual)."""
    global _ACTIVE_TTY_CONTROL_STREAM

    resolved = unwrap_tty_stream(stream if stream is not None else sys.stdout)
    previous = _ACTIVE_TTY_CONTROL_STREAM
    _ACTIVE_TTY_CONTROL_STREAM = resolved
    try:
        yield resolved
    finally:
        _ACTIVE_TTY_CONTROL_STREAM = previous


@contextmanager
def use_tty_control_writer(
    writer: Callable[[str], object] | None,
) -> Generator[None, None, None]:
    """Route out-of-band OSC control sequences through an active TUI driver writer queue."""
    global _ACTIVE_TTY_CONTROL_WRITER

    previous = _ACTIVE_TTY_CONTROL_WRITER
    _ACTIVE_TTY_CONTROL_WRITER = writer
    try:
        yield
    finally:
        _ACTIVE_TTY_CONTROL_WRITER = previous


def emit_tty_control(
    sequence: str,
    *,
    stream: object | None = None,
    allow_control_fallback: bool = True,
) -> bool:
    """Thread-safely emit a raw terminal control sequence if a TTY stream is active."""
    if not sequence or os.environ.get("TERM", "").lower() == "dumb":
        return False
    with _CONTROL_LOCK:
        if (
            allow_control_fallback
            and _ACTIVE_TTY_CONTROL_WRITER is not None
            and _ACTIVE_TTY_CONTROL_STREAM is not None
            and (
                stream is None
                or stream is sys.stdout
                or stream is _ACTIVE_TTY_CONTROL_STREAM
                or _is_textual_capture(stream)
            )
        ):
            try:
                _ACTIVE_TTY_CONTROL_WRITER(sequence)
                return True
            except Exception:
                pass
        target = unwrap_tty_stream(stream, allow_control_fallback=allow_control_fallback)
        if target is None:
            return False
        try:
            target.write(sequence)
            target.flush()
        except (OSError, ValueError):
            return False
        return True
