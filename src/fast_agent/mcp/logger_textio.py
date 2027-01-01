"""
Utilities for MCP stdio client integration with our logging system.
"""

import asyncio
import codecs
import io
import os
import re
import time
from collections.abc import Callable
from typing import TextIO

from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.failures import redact_mcp_failure_text

logger = get_logger(__name__)

_MAX_LINE = 8192
_READ_SIZE = 64 * 1024
_TERMINAL_CONTROLS = re.compile(
    r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~])|[\x00-\x1f\x7f-\x9f]"
)


class LoggerTextIO(io.StringIO):
    """Line-oriented logger with a pipe for subprocesses that bypass write()."""

    def __init__(
        self,
        server_name: str,
        *,
        on_line: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__()
        self.server_name = server_name
        self._on_line = on_line
        self._line_buffer = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._read_fd: int | None = None
        self._write_fd: int | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._poll: asyncio.TimerHandle | None = None
        self._log_until = 0.0
        self._log_budget = 0

    def _emit_line(self, line: str) -> None:
        line = _TERMINAL_CONTROLS.sub("", line.replace("\t", " "))
        if not line.strip():
            return
        # Bound whitespace runs before the credential matcher scans untrusted text.
        line = redact_mcp_failure_text(re.sub(r"\s{32,}", " ", line))
        if len(line) > _MAX_LINE:
            line = line[:_MAX_LINE] + "…"

        # Each debug event creates an async task. Limit these, not the diagnostic hook.
        now = time.monotonic()
        if now >= self._log_until:
            self._log_until = now + 1
            self._log_budget = 50
        log_line = self._log_budget > 0
        if log_line:
            self._log_budget -= 1
            logger.debug(f"{self.server_name} (stderr): {line}")

        if self._on_line is None:
            return
        try:
            self._on_line(line)
        except Exception:
            if log_line:
                logger.debug(f"{self.server_name}: stderr line hook failed", exc_info=True)

    def write(self, s: str) -> int:
        # Keep getvalue() useful for direct writes without storing an entire session.
        size = len(s)
        if self.tell() + size > _READ_SIZE:
            tail = (self.getvalue() + s[-_READ_SIZE:])[-_READ_SIZE:]
            self.seek(0)
            self.truncate()
            super().write(tail)
        else:
            super().write(s)
        for start in range(0, size, _READ_SIZE):
            self._consume(s[start : start + _READ_SIZE])
        return size

    def _consume(self, text: str) -> None:
        # Keep the prefix (including any credential labels) for redaction.
        # Package managers may refresh a progress line with CR rather than LF.
        lines = (self._line_buffer + text.replace("\r", "\n")).split("\n")
        self._line_buffer = lines.pop()[: _MAX_LINE + 1]
        for line in lines:
            self._emit_line(line[: _MAX_LINE + 1])

    def readable(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def fileno(self) -> int:
        """Give the SDK a real writer. Only the parent's reader is nonblocking."""
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if self._read_fd is None:
            self._read_fd, self._write_fd = os.pipe()
            os.set_blocking(self._read_fd, False)
        if self._write_fd is None:
            raise ValueError("stderr writer is closed")
        if self._loop is None:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                # Direct synchronous file-like use drains on close.
                return self._write_fd
            if os.name == "nt":
                # Windows event loops cannot register a pipe with add_reader.
                self._poll = self._loop.call_later(0, self._read_ready)
            else:
                self._loop.add_reader(self._read_fd, self._read_ready)
        return self._write_fd

    def close_writer(self) -> None:
        """After spawn only the child should hold the writer, so exit signals EOF."""
        if self._write_fd is not None:
            os.close(self._write_fd)
            self._write_fd = None

    def _read_ready(self) -> None:
        if self._drain(_READ_SIZE):
            self.close()
        elif self._poll is not None and self._loop is not None:
            self._poll = self._loop.call_later(0.01, self._read_ready)

    def _drain(self, budget: int) -> bool:
        """Read already available bytes, returning True at EOF."""
        assert self._read_fd is not None
        while budget > 0:
            try:
                data = os.read(self._read_fd, min(_READ_SIZE, budget))
            except BlockingIOError:
                return False
            except OSError:
                # A nonblocking Windows pipe with no data may raise OSError.
                return os.name != "nt"
            if not data:
                return True
            budget -= len(data)
            self._consume(self._decoder.decode(data))
        return False

    def close(self) -> None:
        if self.closed:
            return
        self.close_writer()
        if self._read_fd is not None:
            if self._poll is not None:
                self._poll.cancel()
            elif self._loop is not None and not self._loop.is_closed():
                self._loop.remove_reader(self._read_fd)
            try:
                # Never wait for EOF: descendants may still own (or spam) stderr.
                self._drain(1024 * 1024)
            finally:
                os.close(self._read_fd)
                self._read_fd = None
            self._consume(self._decoder.decode(b"", final=True))
        self._emit_line(self._line_buffer)
        super().close()


def get_stderr_handler(
    server_name: str,
    *,
    on_line: Callable[[str], None] | None = None,
) -> TextIO:
    """
    Get a stderr handler that routes MCP server errors to our logger.

    Args:
        server_name: The name of the server to include in logs

    Returns:
        A file-like object that can be used as stderr by MCP
    """
    return LoggerTextIO(server_name, on_line=on_line)
