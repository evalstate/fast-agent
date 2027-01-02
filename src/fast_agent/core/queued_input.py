"""Turn-scoped input handoff from interactive surfaces to the tool loop.

The callback belongs to one agent instance. Delegated agents inherit context but
must not consume input addressed to their parent. Non-interactive runs have no
source and need no terminal/UI dependencies.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended


@dataclass(frozen=True)
class QueuedSteer:
    """One reserved user message. Return it to the FIFO unless the provider applies it."""

    text: str
    delivered: Callable[[], object]
    restore: Callable[[], object]


@dataclass
class ActiveSteering:
    llm: object
    reserve: Callable[[], Awaitable[QueuedSteer]]
    messages: list[PromptMessageExtended] = field(default_factory=list)


@dataclass
class _InputSource:
    agent: object
    take_messages: Callable[[], list[str]]
    on_background_wake: Callable[[PromptMessageExtended], None] | None
    reserve_steer: Callable[[], Awaitable[QueuedSteer]] | None
    applied: list[PromptMessageExtended] = field(default_factory=list)


_source: ContextVar[_InputSource | None] = ContextVar("queued_input_source", default=None)
_steering: ContextVar[ActiveSteering | None] = ContextVar("active_steering", default=None)


@contextmanager
def queued_input_source(
    agent: object,
    take_messages: Callable[[], list[str]],
    *,
    on_background_wake: Callable[[PromptMessageExtended], None] | None = None,
    reserve_steer: Callable[[], Awaitable[QueuedSteer]] | None = None,
) -> Generator[None]:
    token = _source.set(_InputSource(agent, take_messages, on_background_wake, reserve_steer))
    try:
        yield
    finally:
        _source.reset(token)


@contextmanager
def capture_steering(
    agent: object,
    llm: object,
    messages: list[PromptMessageExtended] | None = None,
) -> Generator[list[PromptMessageExtended]]:
    """Expose the logical step's applied turns for one provider attempt."""
    source = _source.get()
    active = (
        ActiveSteering(llm, source.reserve_steer, messages if messages is not None else [])
        if source and source.agent is agent and source.reserve_steer
        else None
    )
    token = _steering.set(active)
    try:
        yield active.messages if active else []
    finally:
        _steering.reset(token)
        if active and source:
            source.applied = active.messages


def active_steering(llm: object) -> ActiveSteering | None:
    active = _steering.get()
    return active if active and active.llm is llm else None


def take_applied_steering(agent: object) -> list[PromptMessageExtended]:
    """Include provider-applied input and output in the tool runner's turn transcript."""
    source = _source.get()
    if source is None or source.agent is not agent:
        return []
    messages, source.applied = source.applied, []
    return messages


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
