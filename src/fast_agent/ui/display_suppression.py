"""Request-scoped helpers for suppressing interactive display output."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Literal, TypeAlias

if TYPE_CHECKING:
    from collections.abc import Generator

InteractiveDisplayMode: TypeAlias = Literal["normal", "progress_only", "monitor_only"]

_interactive_display_mode: ContextVar[InteractiveDisplayMode] = ContextVar(
    "interactive_display_mode",
    default="normal",
)
_tool_display_suppressed = ContextVar("tool_display_suppressed", default=False)


def interactive_display_mode() -> InteractiveDisplayMode:
    """Return the active request-scoped interactive display mode."""
    return _interactive_display_mode.get()


def _interactive_transcript_enabled() -> bool:
    return interactive_display_mode() == "normal"


@contextmanager
def suppress_interactive_display(
    mode: InteractiveDisplayMode = "progress_only",
) -> Generator[None]:
    """Temporarily suppress interactive transcript-oriented rendering."""
    token = _interactive_display_mode.set(mode)
    try:
        yield
    finally:
        _interactive_display_mode.reset(token)


def display_chat_enabled() -> bool:
    """Return True when chat-style interactive rendering is enabled."""
    return _interactive_transcript_enabled()


@contextmanager
def suppress_tool_display() -> Generator[None]:
    """Hide tool activity without changing chat or general status output."""
    token = _tool_display_suppressed.set(True)
    try:
        yield
    finally:
        _tool_display_suppressed.reset(token)


def display_tools_enabled() -> bool:
    """Return True when tool call/result rendering is enabled."""
    return _interactive_transcript_enabled() and not _tool_display_suppressed.get()


def display_status_enabled() -> bool:
    """Return True when transient status-line rendering is enabled."""
    return _interactive_transcript_enabled()


def display_usage_enabled() -> bool:
    """Return True when post-turn usage rendering is enabled."""
    return _interactive_transcript_enabled()
