from __future__ import annotations

import os

import pytest

from fast_agent.mcp import logger_textio
from fast_agent.mcp.logger_textio import LoggerTextIO


def test_logger_textio_buffers_partial_lines_and_delivers_nonblank_lines() -> None:
    delivered: list[str] = []
    with LoggerTextIO("demo", on_line=delivered.append) as stream:
        first, rest = "Partial ", "line\n\n \t\nNext line\n"
        assert stream.write(first) == len(first)
        assert delivered == []

        assert stream.write(rest) == len(rest)
        assert delivered == ["Partial line", "Next line"]
        assert stream.getvalue() == first + rest

    assert delivered == ["Partial line", "Next line"]


def test_logger_textio_delivers_trailing_partial_line_on_close() -> None:
    delivered: list[str] = []
    with LoggerTextIO("demo", on_line=delivered.append) as stream:
        stream.write("Complete line\nTrailing partial")
        assert delivered == ["Complete line"]

    assert delivered == ["Complete line", "Trailing partial"]


def test_logger_textio_drains_and_closes_pipe_even_with_inherited_writer() -> None:
    delivered: list[str] = []
    with LoggerTextIO("demo", on_line=delivered.append) as stream:
        fd = stream.fileno()
        assert stream.fileno() == fd
        os.write(fd, b"progress\rcomplete\npartial")
        inherited = os.dup(fd)
    try:
        stream.close()
        assert delivered == ["progress", "complete", "partial"]
        with pytest.raises(OSError):
            os.fstat(fd)
        with pytest.raises(ValueError):
            stream.fileno()
    finally:
        os.close(inherited)


def test_logger_textio_redacts_untrusted_stderr_before_logging_and_hook(monkeypatch) -> None:
    logged: list[str] = []
    delivered: list[str] = []
    monkeypatch.setattr(logger_textio.logger, "debug", logged.append)
    with LoggerTextIO("demo", on_line=delivered.append) as stream:
        stream.write("\x1b[31mAuthorization:\x1b[0m Bearer bad-secret\x07\r\n")
        stream.write("api_key=" + "secret" * 100_000)
        assert len(stream.getvalue()) < 100_000

    assert delivered == ["Authorization: [REDACTED]", "api_key: [REDACTED]"]
    assert logged == [f"demo (stderr): {line}" for line in delivered]
