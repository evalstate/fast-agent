"""Bind provider attempts to one admitted journal inference, even without telemetry."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from fast_agent.llm.fastagent_llm import attempt_observer

from .conversation import Objects, observed

if TYPE_CHECKING:
    from collections.abc import Generator

    from fast_agent.llm.usage_tracking import TurnUsage, UsageAccumulator

    from .records import AttemptObserved, Record


class _UsageSource(Protocol):
    @property
    def usage_accumulator(self) -> UsageAccumulator | None: ...


class AttemptOwner(Protocol):
    @property
    def agent(self) -> _UsageSource: ...

    async def publish(self, events: tuple[Record, ...], objects: Objects) -> None: ...


class Attempts:
    """One pending ID per dispatch; all retries retain the original action."""

    def __init__(self, live: AttemptOwner) -> None:
        self.live = live
        self.source = live.agent.usage_accumulator
        self.request: AttemptObserved | None = None
        self.usage_start = 0
        self._nested: set[int] = set()
        self.receipts: list[tuple[str, list[TurnUsage]]] = []

    @contextmanager
    def capture(self) -> Generator[None]:
        parent = attempt_observer.get()
        source = self.source
        start = len(source.turns) if source is not None else 0
        token = attempt_observer.set(self)
        try:
            yield
        finally:
            attempt_observer.reset(token)
            # Reactive compaction uses the same accumulator as the failed request.
            # Its own receipts must not also enter the caller's direct-LLM fallback.
            if (
                isinstance(parent, Attempts)
                and parent.request is not None
                and source is not None
                and parent.source is source
            ):
                parent._nested.update(range(start, len(source.turns)))

    def begin(self, request: AttemptObserved) -> AttemptObserved:
        self.request = request
        self._nested.clear()
        self.usage_start = len(self.source.turns) if self.source is not None else 0
        return request

    def after_attempt(
        self, source: UsageAccumulator, response_id: str, turns: list[TurnUsage]
    ) -> None:
        # Synchronous provider-local replacements cannot await publication here.
        # Keep their actual boundaries (including empty slices) until the next fence.
        if self.request is not None and source is self.source:
            self.receipts.append((response_id, turns))

    async def before_attempt(self, source: UsageAccumulator) -> None:
        request = self.request
        if source is not self.source or request is None or not self.receipts:
            return  # The first dispatch is already admitted alongside its prompt.
        objects = Objects()
        events = self.finish(objects)
        retry = self.begin(request.model_copy(update={"attempt": uuid4().hex}))
        await self.live.publish((*events, retry), objects)

    def finish(self, objects: Objects) -> tuple[AttemptObserved, ...]:
        request = self.request
        if request is None:
            return ()
        if not self.receipts and self.source is not None:
            # Preserve direct receipts from LLMs without a model-request scope.
            direct = [
                turn
                for i, turn in enumerate(self.source.turns[self.usage_start :], self.usage_start)
                if i not in self._nested and not turn.merged_subagent
            ]
            self.receipts.append((request.attempt, direct))
        events = []
        for index, (response_id, turns) in enumerate(self.receipts):
            if index:
                request = request.model_copy(update={"attempt": response_id})
            events.extend(observed(request, turns, objects, admitted=not index))
        self.request = None
        self.receipts.clear()
        return tuple(events)
