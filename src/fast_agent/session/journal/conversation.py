"""Inert revision reads, usage observations and branch previews for the local owner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from fast_agent.constants import FAST_AGENT_SYNTHETIC_FINAL_CHANNEL
from fast_agent.history.compaction import estimate_restored_context, is_compacted_tail
from fast_agent.llm.usage_tracking import TurnUsage, UsageAccumulator
from fast_agent.mcp.prompts.prompt_load import usage_reports_from_message, with_catalog_cost
from fast_agent.types import LlmStopReason

from .messages import decode_messages, pending_calls
from .records import AttemptObserved, BranchSelected, Origin, Ref, _Frozen
from .sandbox import SandboxImage, SandboxScope, decode_sandbox

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

    from . import local
    from .projection import Projection
    from .records import Cursor


@dataclass(slots=True)
class Objects:
    """One commit's immutable payloads, independent of subsequent live mutations."""

    data: dict[Ref, bytes] = field(default_factory=dict)

    def put(self, body: bytes) -> Ref:
        ref = Ref.of(body)
        self.data[ref] = body
        return ref


class _Usage(_Frozen):
    version: Literal[1] = 1
    turn: TurnUsage


def started(cursor: Cursor) -> AttemptObserved:
    return AttemptObserved(
        origin=Origin.at(cursor, uuid4().hex), attempt=uuid4().hex, observation=1
    )


def observed(
    request: AttemptObserved,
    turns: Iterable[TurnUsage],
    objects: Objects,
    *,
    admitted: bool = True,
) -> tuple[AttemptObserved, ...]:
    """Correct a pending attempt or record an in-place provider replacement at first sight."""
    events = []
    for i, turn in enumerate(turns):
        if turn.merged_subagent:
            raise ValueError("child spend requires a child ledger")
        data = _Usage(turn=turn).model_dump_json(exclude_computed_fields=True).encode()
        events.append(
            AttemptObserved(
                origin=request.origin,
                attempt=uuid4().hex if i else request.attempt,
                observation=2 if admitted and not i else 1,
                usage=objects.put(data),
            )
        )
    if not admitted and not events:
        return (request,)  # A replacement without any usage is still a separate attempt.
    return tuple(events)


def decode_usage(data: bytes) -> TurnUsage:
    item = _Usage.model_validate_json(data)
    if item.model_dump_json(exclude_computed_fields=True).encode() != data:
        raise ValueError("invalid usage observation")
    return item.turn


@dataclass(frozen=True, slots=True)
class Spend:
    turns: list[TurnUsage]
    delegated: set[int]

    def install(self, agent: AgentProtocol, *, context: int | None = None) -> None:
        usage = agent.usage_accumulator
        if usage is None:
            return
        if context is None:
            context = usage.current_context_tokens
        if context is None:
            context = estimate_restored_context(agent.message_history)
        usage.reset()
        subtotal = getattr(agent, "subagent_usage_accumulator", None) or UsageAccumulator()
        subtotal.reset()
        # As on v8 restore, fill exact list prices missing from older observations.
        # Don't rewrite the ledger with today's estimate.
        for n, item in enumerate(self.turns):
            turn = with_catalog_cost(item)
            if n in self.delegated:
                usage.add_subagent_turn(turn, subtotal)
            else:
                usage.add_turn(turn)
        # The last observed charge can be from a different model or branch.
        if agent.llm is not None and agent.llm.model_name:
            usage.model = agent.llm.model_name
        usage.set_context_estimate(context)


def _spend(view: Projection, read: Callable[[Ref], bytes], agent: str | None) -> Spend:
    turns = []
    delegated = set()
    for item in view.attempts.values():
        if item.usage is None or (agent is not None and item.origin.agent != agent):
            continue
        if item.child is not None:
            delegated.add(len(turns))
        turns.append(decode_usage(read(item.usage)))
    return Spend(turns, delegated)


def tail_context_report(
    messages: list[PromptMessageExtended],
    *,
    direct_save: Callable[[], TurnUsage | None] | None = None,
) -> TurnUsage | None:
    """The observation on the selected assistant response, never a preceding turn."""
    if not messages:
        return None
    tail = messages[-1]
    if (
        tail.role != "assistant"
        or FAST_AGENT_SYNTHETIC_FINAL_CHANNEL in (tail.channels or {})
        or tail.stop_reason in (LlmStopReason.CANCELLED, LlmStopReason.ERROR, LlmStopReason.TIMEOUT)
        or is_compacted_tail(messages)
    ):
        return None
    reports = usage_reports_from_message(tail)
    if reports:
        return reports[-1].final_attempt
    return direct_save() if direct_save is not None else None


def _saved_context_report(
    view: Projection, read: Callable[[Ref], bytes], agent: str, revision: str
) -> TurnUsage | None:
    # Legacy direct saves may not have attached usage to the response. Only the
    # save observation on this exact revision is eligible, not the newest charge.
    for key in reversed(view.attempts):
        item = view.attempts[key]
        origin = item.origin
        if (
            origin.agent == agent
            and origin.revision == revision
            and origin.action.startswith("save:")
            and item.child is None
            and item.usage is not None
        ):
            return decode_usage(read(item.usage))
    return None


def read_spend(snapshot: local.Snapshot, *, agent: str | None = None) -> Spend:
    with snapshot.reader() as read:
        return _spend(snapshot.view, read, agent)


@dataclass(frozen=True, slots=True)
class Conversation:
    messages: list[PromptMessageExtended]
    sandbox: SandboxImage
    ledger: Spend
    context_report: TurnUsage | None = None

    @property
    def spend(self) -> list[TurnUsage]:
        return self.ledger.turns

    def install_usage(self, agent: AgentProtocol) -> None:
        report = self.context_report
        context = (
            report.effective_context_tokens if report is not None and not report.discarded else None
        )
        if context is None:
            context = estimate_restored_context(self.messages)
        self.ledger.install(agent, context=context)

    async def install(self, agent: McpAgent) -> None:
        # Clear provider handles and stale agent state, then restore incurred
        # spend and the selected conversation's occupancy independently.
        self.sandbox.check_policy(agent)
        agent.load_message_history(self.messages, clear_state=True)
        agent.last_turn_messages = []
        agent.clear_last_turn_cancellation()
        await self.sandbox.install(agent)
        self.install_usage(agent)


def read_revision(
    snapshot: local.Snapshot, workspace: Path, name: str, revision: str
) -> Conversation:
    """Validate the entire candidate without changing a cursor or a live agent."""
    view = snapshot.view
    agent = view.agents[name]
    target = agent.revisions[revision]
    root = target.root
    scope = SandboxScope(workspace, snapshot.path, name, view.instance, revision)
    with snapshot.reader() as read:
        messages = decode_messages(root.messages, read)
        if pending_calls(messages) != target.pending:
            raise ValueError("pending tool batch does not match the request")
        image = decode_sandbox(root, scope, read, output_index=agent.output_index)
        report = tail_context_report(
            messages, direct_save=lambda: _saved_context_report(view, read, name, revision)
        )
        return Conversation(messages, image, _spend(view, read, name), report)


@dataclass(frozen=True, slots=True)
class Preview:
    """Opaque IDs and counts only. No checkout, provider, helper or message read."""

    selection: BranchSelected
    selected: bool
    split_from: str | None
    common_turns: int
    selected_tail: tuple[str, ...]
    target_tail: tuple[str, ...]
    keys: int
    registry: Literal["absent", "sealed", "unavailable"]
    pending: int
    pending_calls: int
    interrupted: bool


def preview(view: Projection, name: str, branch: str) -> Preview:
    cursor = view.cursor(name)
    agent = view.agents[name]
    head = agent.head(branch)
    operation = BranchSelected(cursor=cursor, branch=branch, tip=agent.tips[branch])
    selected = agent.turns()
    target = agent.turns(branch)
    common = 0
    for left, right in zip(selected, target, strict=False):
        if left != right:
            break
        common += 1
    fork = agent.forks.get(branch)
    return Preview(
        operation,
        branch == agent.selected,
        fork.cursor.branch if fork else None,
        common,
        selected[common:],
        target[common:],
        len(head.root.values),
        "absent"
        if head.root.registry is None
        else "unavailable"
        if head.root.registry == "unavailable"
        else "sealed",
        sum(
            1
            for key, item in view.inbox.items()
            if key not in view.consumed
            and item.origin.agent == name
            and item.origin.branch == branch
        ),
        len(head.pending),
        head.in_progress,
    )
