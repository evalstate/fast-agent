"""Mark which aggregator may detach an MCP task during an interactive turn."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator

_interactive_detach_aggregator: ContextVar[object | None] = ContextVar(
    "fast_agent_interactive_task_detach_aggregator", default=None
)


@contextmanager
def use_interactive_task_detach(aggregator: object | None) -> Generator[None]:
    """Opt ``aggregator`` into detaching long-running MCP tasks during an interactive turn."""
    token = _interactive_detach_aggregator.set(aggregator)
    try:
        yield
    finally:
        _interactive_detach_aggregator.reset(token)


def interactive_task_detach_enabled(aggregator: object) -> bool:
    return _interactive_detach_aggregator.get() is aggregator
