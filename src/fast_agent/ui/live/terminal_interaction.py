"""Suspend Live while a plugin owns the terminal."""

from __future__ import annotations

import os
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING

from fast_agent.command_actions.models import TerminalInteractionUnavailable
from fast_agent.ui.terminal_streams import preserve_tty_blocking, unwrap_tty_stream

if TYPE_CHECKING:
    from collections.abc import Generator
    from contextlib import AbstractContextManager


def _tty_fileno(source: object) -> int | None:
    if isinstance(source, int):
        return source if os.isatty(source) else None
    if source is not None:
        stream = unwrap_tty_stream(source)
        fileno = getattr(stream, "fileno", None)
        if callable(fileno):
            with suppress(OSError, ValueError):
                fd = fileno()
                if isinstance(fd, int) and os.isatty(fd):
                    return fd
    return None


@contextmanager
def terminal_app_session(
    input_source: object,
    output_stream: object,
    suspend_host: AbstractContextManager[None],
) -> Generator[None]:
    input_fd = _tty_fileno(input_source)
    output_fd = _tty_fileno(output_stream)
    if os.name != "posix" or input_fd is None or output_fd is None:
        raise TerminalInteractionUnavailable(
            "Terminal interaction requires an interactive POSIX TTY"
        )

    # Restore the cooked terminal's flags before the host registers its reader again.
    with suspend_host, preserve_tty_blocking(input_fd):
        yield
