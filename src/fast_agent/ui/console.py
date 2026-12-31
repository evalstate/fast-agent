"""
Centralized console configuration for MCP Agent.

This module provides shared console instances for consistent output handling:
- console: Main console for general output
- error_console: Error console for application errors (writes to stderr)
- server_console: Special console for MCP server output
"""

from __future__ import annotations

import io
import os
import re
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from importlib.resources import files
from pathlib import Path
from typing import IO, Literal, TextIO, cast

from rich.console import Console
from rich.theme import Theme

from fast_agent.utils.env import is_truthy_env_value

_DEFAULT_THEME_RELATIVE_PATH = Path("examples") / "markdown" / "fast-agent-theme.ini"
_SURROGATE_PATTERN = re.compile(r"[\ud800-\udbff][\udc00-\udfff]|[\ud800-\udfff]")
_ANSI_CSI_OSC_RE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])"
)

LiveConsoleSinkCallback = Callable[[str, bool], object]
_live_console_sink: LiveConsoleSinkCallback | None = None
_live_console_stdout_buffer: _LiveInterceptTextIO | None = None
_live_console_stderr_buffer: _LiveInterceptTextIO | None = None
_live_console_suspend_depth: int = 0


def _normalize_surrogate_code_points(text: str) -> str:
    """Recombine valid UTF-16 pairs and escape isolated surrogate units."""

    def replace(match: re.Match[str]) -> str:
        value = match.group()
        if len(value) == 2:
            high, low = map(ord, value)
            return chr(0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00))
        return f"\\u{ord(value):04x}"

    return _SURROGATE_PATTERN.sub(replace, text)


class _SurrogateSafeTextIO:
    """Terminal stream adapter that leaves valid Unicode untouched."""

    def __init__(self, stream: IO[str]) -> None:
        self._stream = cast("TextIO", stream)

    @property
    def encoding(self) -> str | None:
        return self._stream.encoding

    @property
    def errors(self) -> str | None:
        return self._stream.errors

    @property
    def closed(self) -> bool:
        return self._stream.closed

    def fileno(self) -> int:
        return self._stream.fileno()

    def flush(self) -> None:
        self._stream.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    def writable(self) -> bool:
        return self._stream.writable()

    def write(self, text: str) -> int:
        self._stream.write(_normalize_surrogate_code_points(text))
        return len(text)


class _LiveInterceptTextIO:
    """Line-buffering text sink that forwards shared console writes to the live UI."""

    encoding: str = "utf-8"
    errors: str = "replace"
    closed: bool = False

    def __init__(self, *, is_stderr: bool) -> None:
        self._is_stderr = is_stderr
        self._buffer = ""

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def fileno(self) -> int:
        raise io.UnsupportedOperation("live console capture active")

    def _emit_line(self, raw_line: str) -> None:
        sink = _live_console_sink
        if sink is None:
            return
        clean_line = _ANSI_CSI_OSC_RE.sub("", raw_line).replace("\r", "").strip()
        if not clean_line:
            return
        with suppress(Exception):
            sink(clean_line, self._is_stderr)

    def write(self, text: str) -> int:
        normalized = _normalize_surrogate_code_points(text)
        self._buffer += normalized
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._emit_line(line)
        return len(text)

    def flush(self) -> None:
        return None

    def flush_partial(self) -> None:
        if not self._buffer:
            return
        remaining = self._buffer
        self._buffer = ""
        self._emit_line(remaining)


class SurrogateSafeConsole(Console):
    """Rich console that cannot crash while encoding malformed surrogates."""

    _surrogate_safe_source: IO[str] | None = None
    _surrogate_safe_file: IO[str] | None = None

    @property
    def file(self) -> IO[str]:
        if (
            _live_console_sink is not None
            and _live_console_suspend_depth == 0
            and self in _shared_consoles()
        ):
            target_buffer = (
                _live_console_stderr_buffer
                if (self is error_console or self.stderr)
                else _live_console_stdout_buffer
            )
            if target_buffer is not None:
                return cast("IO[str]", target_buffer)
        source = super().file
        if source is not self._surrogate_safe_source:
            self._surrogate_safe_source = source
            self._surrogate_safe_file = cast("IO[str]", _SurrogateSafeTextIO(source))
        safe_file = self._surrogate_safe_file
        assert safe_file is not None
        return safe_file

    @file.setter
    def file(self, new_file: IO[str]) -> None:
        self._file = new_file
        self._surrogate_safe_source = None
        self._surrogate_safe_file = None


def _load_default_theme() -> Theme:
    source_theme = Path(__file__).resolve().parents[3] / _DEFAULT_THEME_RELATIVE_PATH
    if source_theme.is_file():
        return Theme.read(str(source_theme))

    packaged_theme = (
        files("fast_agent")
        .joinpath("resources")
        .joinpath("examples")
        .joinpath("markdown")
        .joinpath("fast-agent-theme.ini")
    )
    if packaged_theme.is_file():
        return Theme.from_file(
            io.StringIO(packaged_theme.read_text(encoding="utf-8")),
            source=str(_DEFAULT_THEME_RELATIVE_PATH),
        )

    return Theme()


_DEFAULT_THEME = _load_default_theme()


# When uvloop registers a reader, it makes the file description non-blocking
# and doesn't restore it. If stdin/stdout/stderr share the same TTY, writes
# can raise BlockingIOError. Use a dedicated blocking TTY stream when needed.
_blocking_console_file: IO[str] | None = None
_blocking_console_files: dict[tuple[int, int], IO[str]] = {}
_theme_applied = False
_theme_path: Path | None = None


def _supports_posix_tty_reopen() -> bool:
    return (
        os.name != "nt"
        and hasattr(os, "ttyname")
        and hasattr(os, "O_NOCTTY")
        and hasattr(os, "get_blocking")
    )


def _tty_device_key(fd: int) -> tuple[int, int] | None:
    if not _supports_posix_tty_reopen():
        return None
    try:
        if not os.isatty(fd):
            return None
        st = os.fstat(fd)
    except OSError:
        return None
    return (st.st_dev, st.st_rdev)


def _open_blocking_tty_fd(fd: int) -> int | None:
    expected_device = _tty_device_key(fd)
    if expected_device is None:
        return None
    try:
        tty_path = os.ttyname(fd)
        used_fallback = False
    except OSError:
        tty_path = "/dev/tty"
        used_fallback = True
    try:
        tty_fd = os.open(tty_path, os.O_WRONLY | os.O_NOCTTY)
    except OSError:
        return None
    if used_fallback and _tty_device_key(tty_fd) != expected_device:
        os.close(tty_fd)
        return None
    with suppress(Exception):
        os.set_blocking(tty_fd, True)
    return tty_fd


def _open_blocking_tty(stream: IO[str]) -> IO[str] | None:
    try:
        fd = stream.fileno()
    except Exception:
        return None
    tty_fd = _open_blocking_tty_fd(fd)
    if tty_fd is None:
        return None
    return os.fdopen(tty_fd, "w", buffering=1, encoding="utf-8", errors="replace")


def _reopen_nonblocking_tty_fd(fd: int) -> None:
    tty_fd = _open_blocking_tty_fd(fd)
    if tty_fd is None:
        return
    try:
        os.dup2(tty_fd, fd)
    finally:
        os.close(tty_fd)


def _redirect_standard_stream_to_blocking_tty(
    source_fd: int,
    blocking_stream: IO[str],
) -> None:
    try:
        blocking_fd = blocking_stream.fileno()
    except (OSError, ValueError):
        return
    source_device = _tty_device_key(source_fd)
    blocking_device = _tty_device_key(blocking_fd)

    for stream in (sys.__stdout__, sys.__stderr__):
        if stream is None:
            continue
        try:
            fd = stream.fileno()
            if fd == source_fd:
                os.dup2(blocking_fd, fd)
            elif os.isatty(fd) and not os.get_blocking(fd):
                fd_device = _tty_device_key(fd)
                if fd_device is not None and (
                    fd_device == blocking_device or fd_device == source_device
                ):
                    os.dup2(blocking_fd, fd)
                else:
                    _reopen_nonblocking_tty_fd(fd)
        except (OSError, ValueError):
            continue


def ensure_blocking_console() -> None:
    """
    Ensure the shared console writes to a blocking TTY stream when stdout/stderr
    has been made non-blocking by the event loop.
    """
    global _blocking_console_file

    if _live_console_sink is not None and _live_console_suspend_depth == 0:
        return

    current_file = console.file
    current_fd: int | None = None
    current_is_nonblocking = False
    try:
        current_fd = current_file.fileno()
        current_is_nonblocking = not os.get_blocking(current_fd)
    except Exception:
        current_fd = None

    if current_is_nonblocking and current_fd is not None:
        current_device = _tty_device_key(current_fd)
        blocking_stream = (
            _blocking_console_files.get(current_device) if current_device is not None else None
        )
        if blocking_stream is None or blocking_stream.closed:
            blocking_stream = _open_blocking_tty(current_file)
            if blocking_stream is not None and current_device is not None:
                _blocking_console_files[current_device] = blocking_stream
        if blocking_stream is not None:
            _blocking_console_file = blocking_stream
            _redirect_standard_stream_to_blocking_tty(current_fd, blocking_stream)
            console.file = blocking_stream
            return

    if not _supports_posix_tty_reopen():
        return

    for stream in (sys.__stdout__, sys.__stderr__):
        if stream is None:
            continue
        try:
            fd = stream.fileno()
            if os.isatty(fd) and not os.get_blocking(fd):
                _reopen_nonblocking_tty_fd(fd)
        except (OSError, ValueError):
            continue


def _shared_consoles() -> tuple[Console, ...]:
    return (console, error_console, server_console)


def configure_console_theme(
    theme_file: str | os.PathLike[str] | None,
    *,
    base_dir: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Apply or clear a shared Rich theme for all app consoles."""
    global _theme_applied, _theme_path

    target_path: Path | None = None
    if theme_file:
        target_path = Path(theme_file).expanduser()
        if not target_path.is_absolute() and base_dir is not None:
            target_path = Path(base_dir).expanduser() / target_path
        target_path = target_path.resolve()

    if _theme_applied and target_path == _theme_path:
        return _theme_path

    if _theme_applied:
        for shared_console in _shared_consoles():
            shared_console.pop_theme()
        _theme_applied = False
        _theme_path = None

    if target_path is None:
        return None

    theme = Theme.read(str(target_path))
    for shared_console in _shared_consoles():
        shared_console.push_theme(theme)

    _theme_applied = True
    _theme_path = target_path
    return target_path


# Allow forcing stderr via env (useful for ACP/stdio wrappers that import fast_agent early)
_default_stderr = is_truthy_env_value(os.environ.get("FAST_AGENT_FORCE_STDERR"))

# Main console for general output (stdout by default, can be toggled at runtime)
console: Console = SurrogateSafeConsole(
    stderr=_default_stderr,
    color_system="auto",
    theme=_DEFAULT_THEME,
)


def configure_console_stream(stream: Literal["stdout", "stderr"]) -> None:
    """
    Route the shared console to stdout (default) or stderr (required for stdio/ACP servers).
    """
    target_is_stderr = stream == "stderr"
    if console.stderr == target_is_stderr:
        return

    # Reset the underlying stream selection so Console.file uses the new stderr flag
    console._file = None
    console.stderr = target_is_stderr
    ensure_blocking_console()


# Error console for application errors
error_console: Console = SurrogateSafeConsole(
    stderr=True,
    style="bold red",
    theme=_DEFAULT_THEME,
)

# Special console for MCP server output
# This could have custom styling to distinguish server messages
server_console: Console = SurrogateSafeConsole(
    # Not stderr since we want to maintain output ordering with other messages
    style="dim blue",  # Or whatever style makes server output distinct
    theme=_DEFAULT_THEME,
)


def _standard_streams_share_tty() -> bool:
    if sys.stdout is None or sys.stderr is None:
        return False
    try:
        stdout_fd, stderr_fd = sys.stdout.fileno(), sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        return False
    if stdout_fd == stderr_fd:
        return os.isatty(stdout_fd)
    stdout_device = _tty_device_key(stdout_fd)
    return stdout_device is not None and stdout_device == _tty_device_key(stderr_fd)


@contextmanager
def capture_console_for_live(
    on_line: LiveConsoleSinkCallback,
    *,
    stderr_on_stdout_tty_only: bool = False,
) -> Generator[None]:
    """Forward shared console lines to live UI, optionally preserving separate stderr."""
    global _live_console_sink, _live_console_stdout_buffer, _live_console_stderr_buffer

    prev_sink = _live_console_sink
    prev_stdout_buffer = _live_console_stdout_buffer
    prev_stderr_buffer = _live_console_stderr_buffer

    stdout_buffer = _LiveInterceptTextIO(is_stderr=False)
    stderr_buffer = (
        _LiveInterceptTextIO(is_stderr=True)
        if not stderr_on_stdout_tty_only or _standard_streams_share_tty()
        else None
    )
    _live_console_sink = on_line
    _live_console_stdout_buffer = stdout_buffer
    _live_console_stderr_buffer = stderr_buffer
    try:
        yield
    finally:
        stdout_buffer.flush_partial()
        if stderr_buffer is not None:
            stderr_buffer.flush_partial()
        _live_console_sink = prev_sink
        _live_console_stdout_buffer = prev_stdout_buffer
        _live_console_stderr_buffer = prev_stderr_buffer


@contextmanager
def suspend_live_console_capture() -> Generator[None]:
    """Temporarily suspend live console interception (e.g. for interactive subshells)."""
    global _live_console_suspend_depth

    _live_console_suspend_depth += 1
    try:
        yield
    finally:
        _live_console_suspend_depth = max(0, _live_console_suspend_depth - 1)


# Drop-in replacement for Rich's module-level print that follows shared console routing.
rich_print = console.print
