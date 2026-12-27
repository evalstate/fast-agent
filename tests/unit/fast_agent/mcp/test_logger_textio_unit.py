from __future__ import annotations

import os
from types import SimpleNamespace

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


def test_logger_textio_reuses_devnull_fd_and_closes_it_once(monkeypatch) -> None:
    opened: list[tuple[str, int]] = []
    closed: list[int] = []

    def open_stub(path: str, flags: int) -> int:
        opened.append((path, flags))
        return 123

    monkeypatch.setattr(
        logger_textio,
        "os",
        SimpleNamespace(
            devnull=os.devnull, O_WRONLY=os.O_WRONLY, open=open_stub, close=closed.append
        ),
    )

    with LoggerTextIO("demo") as stream:
        assert stream.fileno() == 123
        assert stream.fileno() == 123
    stream.close()

    assert opened == [(os.devnull, os.O_WRONLY)]
    assert closed == [123]
