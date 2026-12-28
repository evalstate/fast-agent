"""Bind a scoped prompt_toolkit application session to a live host's real TTY."""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager, suppress
from typing import TYPE_CHECKING

from fast_agent.command_actions.models import TerminalInteractionUnavailable
from fast_agent.ui.terminal_streams import unwrap_tty_stream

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

    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_input
    from prompt_toolkit.output import create_output

    # Borrow the host's descriptors without going through its capture streams.
    with ExitStack() as streams:
        try:
            stdin = streams.enter_context(open(input_fd, "r", encoding="utf-8", closefd=False))
            stdout = streams.enter_context(open(output_fd, "w", encoding="utf-8", closefd=False))
        except (OSError, ValueError) as exc:
            raise TerminalInteractionUnavailable(
                "Could not open the TTY for terminal interaction"
            ) from exc

        with (
            suspend_host,
            create_app_session(input=create_input(stdin), output=create_output(stdout)),
        ):
            yield
