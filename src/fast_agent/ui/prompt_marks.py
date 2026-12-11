"""Helpers for emitting terminal prompt marks (OSC 133)."""

from __future__ import annotations

import sys
from typing import TextIO

from fast_agent.config import Settings, get_settings
from fast_agent.integrations.herdr_lifecycle import report_prompt_mark
from fast_agent.ui.terminal_streams import emit_tty_control, unwrap_tty_stream

_OSC = "\x1b]"
_ST = "\x07"


def emit_prompt_mark(
    code: str,
    *,
    settings: Settings | None = None,
    stream: TextIO | None = None,
) -> None:
    """Emit an OSC 133 prompt mark if enabled and stdout is a TTY."""
    target = sys.stdout if stream is None else stream
    sequence = prompt_mark_sequence(code, settings=settings, stream=stream)
    if sequence:
        emit_tty_control(
            sequence,
            stream=target,
            allow_control_fallback=stream is None,
        )

    # OSC 133 A may clear status records. Publish the current status afterwards,
    # even when prompt marks themselves are disabled.
    report_prompt_mark(code)


def prompt_mark_sequence(
    code: str,
    *,
    settings: Settings | None = None,
    stream: TextIO | None = None,
) -> str:
    """Return an OSC 133 prompt mark sequence when enabled for a TTY."""
    if not code:
        return ""

    if (
        unwrap_tty_stream(
            sys.stdout if stream is None else stream, allow_control_fallback=stream is None
        )
        is None
    ):
        return ""

    resolved_settings = settings or get_settings()
    if not resolved_settings.logger.enable_prompt_marks:
        return ""

    return f"{_OSC}133;{code}{_ST}"
