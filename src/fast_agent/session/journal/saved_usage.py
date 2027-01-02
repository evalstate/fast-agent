"""Observed spend for explicit history saves outside a managed invocation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import uuid4

from fast_agent.llm.usage_tracking import UsageAccumulator

from .conversation import observed
from .messages import decode_messages
from .records import AttemptObserved, Batch, Origin

if TYPE_CHECKING:
    from fast_agent.llm.usage_tracking import TurnUsage
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.session.session_manager import Session

    from .conversation import Objects
    from .records import Record, Ref


def _offset(session: Session, name: str, source: object | None) -> int | None:
    """Only a standalone agent's cumulative direct ledger belongs to this writer."""
    assert session.journal is not None
    view = session.journal.view
    history = view.agents.get(name)
    if history is not None and (history.source is not None or history.bases or history.forks):
        return None  # Fork, import or managed conversation.
    count = 0
    for receipt in view.attempts.values():
        if receipt.origin.agent != name or receipt.child is not None:
            continue
        if not receipt.origin.action.startswith("save:"):
            return None  # A dispatcher owns this agent's receipts, even without typed turns.
        count += 1
    # A transcript-only seed is not in the caller's live list. Hydration/reset
    # replaces that list, so never subtract the seed from the restored ledger.
    seed = session._journal_usage_seed.get(name)
    if history is not None and seed is not None and seed[0] is source:
        count -= seed[1]
    return count


def _reported(messages: list[PromptMessageExtended]) -> tuple[TurnUsage, ...]:
    from fast_agent.constants import FAST_AGENT_SYNTHETIC_FINAL_CHANNEL
    from fast_agent.mcp.prompts.prompt_load import usage_reports_from_message

    from .copy import _usage_history

    return tuple(
        turn
        for message in _usage_history(messages)
        if FAST_AGENT_SYNTHETIC_FINAL_CHANNEL not in (message.channels or {})
        for report in usage_reports_from_message(message)
        for turn in report.provider_attempts
    )


@dataclass(frozen=True, slots=True)
class SavedUsage:
    source: object | None  # Opaque list identity only; never read live turns at commit.
    offset: int
    turns: tuple[TurnUsage, ...]

    @classmethod
    def capture(
        cls, session: Session, name: str, usage: UsageAccumulator | None
    ) -> SavedUsage | None:
        assert session.journal is not None
        source = usage.turns if isinstance(usage, UsageAccumulator) else None
        if not source:
            return cls(source, 0, ()) if name not in session.journal.view.agents else None
        offset = _offset(session, name, source)
        if offset is None:
            return None
        direct = [turn for turn in source if not turn.merged_subagent]
        if len(direct) <= offset:
            return None
        return cls(source, offset, tuple(turn.model_copy(deep=True) for turn in direct[offset:]))

    def observations(
        self,
        session: Session,
        name: str,
        changes: tuple[Record, ...],
        messages: tuple[Ref, ...],
        objects: Objects,
    ) -> tuple[tuple[AttemptObserved, ...], tuple[object, int] | None]:
        assert session.journal is not None
        view = session.journal.view
        # Another frozen save may have published first. Use cumulative positions,
        # never timestamps or value equality (identical attempts are still paid).
        offset = _offset(session, name, self.source)
        if offset is None:
            return (), None
        turns = self.turns[offset - self.offset :]
        seed = None
        if not self.turns and messages and name not in view.agents:
            # A caller may seed a new agent with a pre-existing transcript. Never
            # reconstruct the session ledger from subsequent edits or hydration.
            turns = _reported(decode_messages(messages, objects.data.__getitem__))
            if self.source is not None:
                seed = (self.source, len(turns))
        if not turns:
            return (), None
        if changes:
            view = view.apply(Batch(instance=view.instance, events=changes))
        request = AttemptObserved(
            origin=Origin.at(view.cursor(name), f"save:{uuid4().hex}"),
            attempt=uuid4().hex,
            observation=1,
        )
        return observed(request, turns, objects, admitted=False), seed
