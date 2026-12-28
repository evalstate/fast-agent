from __future__ import annotations

import io
import os
import select
import subprocess
import sys

import pytest
from rich.progress import Progress

from fast_agent.ui.console import (
    SurrogateSafeConsole,
    _redirect_standard_stream_to_blocking_tty,
)


class _CountingStream(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.flush_count = 0

    def flush(self) -> None:
        self.flush_count += 1
        super().flush()


def _strict_utf8_stream() -> tuple[io.BytesIO, io.TextIOWrapper]:
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="utf-8", errors="strict")
    return buffer, stream


def _stream_text(buffer: io.BytesIO, stream: io.TextIOWrapper) -> str:
    stream.flush()
    return buffer.getvalue().decode("utf-8")


def test_console_escapes_surrogates_and_preserves_valid_unicode() -> None:
    buffer, stream = _strict_utf8_stream()
    console = SurrogateSafeConsole(file=stream, color_system=None)

    console.print("valid 😀 malformed \ud83d\ude00 \ud800 \udfff")

    assert _stream_text(buffer, stream).splitlines() == ["valid 😀 malformed 😀 \\ud800 \\udfff"]


def test_console_file_direct_write_is_surrogate_safe() -> None:
    buffer, stream = _strict_utf8_stream()
    console = SurrogateSafeConsole(file=stream, color_system=None)

    written = console.file.write("streamed \ud800 text")

    assert written == len("streamed \ud800 text")
    assert _stream_text(buffer, stream) == "streamed \\ud800 text"


def test_console_reuses_adapter_without_implicit_flushes() -> None:
    stream = _CountingStream()
    console = SurrogateSafeConsole(file=stream, color_system=None)

    first = console.file
    second = console.file
    first.write("streamed \ud800 text")

    assert first is second
    assert stream.flush_count == 0
    assert stream.getvalue() == "streamed \\ud800 text"


def test_progress_stop_does_not_crash_on_surrogate_description() -> None:
    buffer, stream = _strict_utf8_stream()
    console = SurrogateSafeConsole(
        file=stream,
        force_terminal=True,
        color_system=None,
        width=80,
    )
    progress = Progress(console=console, auto_refresh=False)
    progress.add_task("invalid \ud83d\ude00", total=None)

    progress.start()
    progress.refresh()
    progress.stop()

    assert "😀" in _stream_text(buffer, stream)


def test_original_stdout_is_redirected_to_blocking_stream(monkeypatch) -> None:
    source_read, source_write = os.pipe()
    target_read, target_write = os.pipe()
    source = os.fdopen(source_write, "w", buffering=1, encoding="utf-8", closefd=False)
    target = os.fdopen(target_write, "w", buffering=1, encoding="utf-8", closefd=False)
    os.set_blocking(source_write, False)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "__stdout__", source)
            _redirect_standard_stream_to_blocking_tty(source_write, target)

            assert os.get_blocking(source_write)
            active_stdout = sys.__stdout__
            assert active_stdout is not None
            active_stdout.write("kitty")
            active_stdout.flush()

        assert os.read(target_read, 5) == b"kitty"
    finally:
        source.close()
        target.close()
        os.close(source_read)
        os.close(source_write)
        os.close(target_read)
        os.close(target_write)


def _drain_pty_master(master_fd: int) -> str:
    captured = bytearray()
    while True:
        ready, _, _ = select.select([master_fd], [], [], 0.1)
        if not ready:
            break
        try:
            chunk = os.read(master_fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        captured.extend(chunk)
    return captured.decode("utf-8", "replace")


@pytest.mark.skipif(not hasattr(os, "openpty"), reason="POSIX PTY required")
def test_ensure_blocking_console_preserves_distinct_stdout_and_stderr_ptys() -> None:
    master_out, slave_out = os.openpty()
    master_err, slave_err = os.openpty()

    child_code = r"""
import os
import sys

from fast_agent.ui.console import (
    configure_console_stream,
    console,
    ensure_blocking_console,
    error_console,
)

os.set_blocking(1, False)
os.set_blocking(2, False)

tty_out_before = os.ttyname(1)
tty_err_before = os.ttyname(2)
assert tty_out_before != tty_err_before

ensure_blocking_console()

assert os.get_blocking(1) is True
assert os.get_blocking(2) is True
assert os.ttyname(1) == tty_out_before
assert os.ttyname(2) == tty_err_before

sys.stdout.write("STDOUT_DIRECT\n")
sys.stdout.flush()
sys.stderr.write("STDERR_DIRECT\n")
sys.stderr.flush()
console.print("CONSOLE_STDOUT")
error_console.print("ERROR_CONSOLE_STDERR")

# Re-entering with stderr non-blocking and toggling console stream to stderr
# must also open PTY B rather than reusing PTY A's cached blocking stream.
os.set_blocking(2, False)
configure_console_stream("stderr")
assert os.get_blocking(2) is True
assert os.ttyname(2) == tty_err_before
console.print("CONSOLE_TOGGLED_STDERR")
"""

    try:
        proc = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdin=subprocess.DEVNULL,
            stdout=slave_out,
            stderr=slave_err,
            close_fds=True,
        )
        os.close(slave_out)
        os.close(slave_err)
        slave_out = -1
        slave_err = -1

        rc = proc.wait(timeout=15)
        stdout_text = _drain_pty_master(master_out)
        stderr_text = _drain_pty_master(master_err)
        assert rc == 0, f"child exited {rc}\nstdout={stdout_text!r}\nstderr={stderr_text!r}"
    finally:
        for fd in (master_out, master_err, slave_out, slave_err):
            if fd >= 0:
                os.close(fd)

    assert "STDOUT_DIRECT" in stdout_text
    assert "CONSOLE_STDOUT" in stdout_text
    assert "STDERR_DIRECT" not in stdout_text
    assert "ERROR_CONSOLE_STDERR" not in stdout_text
    assert "CONSOLE_TOGGLED_STDERR" not in stdout_text

    assert "STDERR_DIRECT" in stderr_text
    assert "ERROR_CONSOLE_STDERR" in stderr_text
    assert "CONSOLE_TOGGLED_STDERR" in stderr_text
    assert "STDOUT_DIRECT" not in stderr_text
    assert "CONSOLE_STDOUT" not in stderr_text


def test_tty_helpers_are_safe_without_posix_tty_apis(monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_agent.ui.console import ensure_blocking_console
    from fast_agent.ui.terminal_streams import ensure_blocking_tty_outputs

    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.delattr(os, "ttyname", raising=False)
    monkeypatch.delattr(os, "O_NOCTTY", raising=False)
    monkeypatch.delattr(os, "get_blocking", raising=False)

    ensure_blocking_tty_outputs()
    ensure_blocking_console()
