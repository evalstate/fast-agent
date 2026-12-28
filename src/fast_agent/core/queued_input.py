"""Turn-scoped input handoff from interactive surfaces to the tool loop.

The callback belongs to one agent instance. Delegated agents inherit context but
must not consume input addressed to their parent. Non-interactive runs have no
source and need no terminal/UI dependencies.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended


@dataclass(frozen=True)
class _InputSource:
    agent: object
    take_messages: Callable[[], list[str]]
    on_background_wake: Callable[[PromptMessageExtended], None] | None


_source: ContextVar[_InputSource | None] = ContextVar("queued_input_source", default=None)


@contextmanager
def queued_input_source(
    agent: object,
    take_messages: Callable[[], list[str]],
    *,
    on_background_wake: Callable[[PromptMessageExtended], None] | None = None,
) -> Generator[None]:
    token = _source.set(_InputSource(agent, take_messages, on_background_wake))
    try:
        yield
    finally:
        _source.reset(token)


def take_queued_messages(agent: object) -> list[str]:
    source = _source.get()
    if source is None or source.agent is not agent:
        return []
    return source.take_messages()


def report_background_wake_delivery(agent: object, message: PromptMessageExtended) -> None:
    """Report input appended by the tool loop, only to the addressed agent's turn."""
    source = _source.get()
    if source is not None and source.agent is agent and source.on_background_wake is not None:
        source.on_background_wake(message)
