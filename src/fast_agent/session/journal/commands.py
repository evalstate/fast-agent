"""Small shared command surface. No agent-app session, CLI state or implicit routing."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .catalog import pin
from .records import SnapshotSource

if TYPE_CHECKING:
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

    from .conversation import Preview
    from .runtime import LocalSession


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    draft: str | None = None
    response: PromptMessageExtended | None = None
    fork_id: str | None = None


type Navigation = tuple[Literal["switch"], str] | tuple[Literal["rewind"], int]


def parse_navigation(text: str) -> Navigation | None:
    match text.split():
        case ["/history", "branch", "switch", branch]:
            return "switch", branch
        case ["/history", "rewind", number]:
            if not number.isascii() or not number.isdigit() or len(number) > 8 or int(number) < 1:
                raise ValueError("expected /history rewind N (first prompt is 1)")
            return "rewind", int(number)
    return None


def format_preview(preview: Preview) -> str:
    selected = "*" if preview.selected else " "
    origin = f" from {preview.split_from}" if preview.split_from else ""
    status = " interrupted" if preview.interrupted else ""
    return (
        f"{selected} {preview.selection.branch}{origin} · "
        f"{preview.common_turns + len(preview.target_tail)} typed turns "
        f"({preview.common_turns} shared, +{len(preview.target_tail)} / "
        f"-{len(preview.selected_tail)}) · {preview.keys} keys · helpers {preview.registry} · "
        f"{preview.pending} pending · {preview.pending_calls} open calls{status}"
    )


def _usage(live: LocalSession) -> str:
    from fast_agent.history.compaction import estimate_restored_context
    from fast_agent.llm.pricing import aggregate_priced_attempts

    ledger = live.view.attempts
    if live.paused:
        return f"{len(ledger)} incurred attempts · retry before inspecting usage"
    accumulator = live.agent.usage_accumulator
    turns = accumulator.turns if accumulator is not None else []
    context = accumulator.current_context_tokens if accumulator is not None else None
    if context is None:
        context = estimate_restored_context(live.agent.message_history)
    known = sum(turn.total or 0 for turn in turns)
    unknown = len(ledger) - sum(t.total is not None for t in turns)
    costs = aggregate_priced_attempts(turns)
    unpriced = len(ledger) - costs.priced_calls
    price = "no price data"
    if costs.cost_usd is not None:
        price = f"{'≈' if costs.is_approx else ''}${costs.cost_usd:.6f} priced"
    prior = (
        "; pre-import coverage incomplete"
        if isinstance(live.history.source, SnapshotSource)
        else ""
    )
    return (
        f"{live.cursor.branch} context ~{context} tokens · "
        f"{len(ledger)} incurred attempts across branches · "
        f"{known} known tokens ({unknown} unknown) · "
        f"{price} ({unpriced} unpriced){prior}"
    )


_HELP = """/history · /history branches · /history branch show ID
/history branch switch ID · /history rewind N
/session fork · /session title NAME · /usage · /compact
/children · /pending · /deliver ID (sends a pending completion to the model)
/retry (storage only) · /repair (close an interrupted turn)"""


async def dispatch(live: LocalSession, text: str) -> Reply:
    """Only plain input, /deliver and /compact may invoke the model."""
    if not text.lstrip().startswith("/"):
        response = await live.send(text)
        return Reply(response.all_text() or "[non-text]", response=response)
    match parse_navigation(text):
        case ("switch", branch):
            await live.switch(live.show(branch))
            return Reply(f"Selected {live.cursor.branch}")
        case ("rewind", number):
            draft = await live.rewind(number, expected=live.cursor)
            return Reply(f"Selected {live.cursor.branch} · draft not sent", draft=draft)
    match text.split():
        case ["/help"]:
            return Reply(_HELP)
        case ["/history"]:
            prompts = await asyncio.to_thread(pin(live.snapshot).prompts)
            return Reply(
                "\n".join(f"{n}. {s}" for n, s in enumerate(prompts, 1)) or "No typed turns"
            )
        case ["/history", "branches"]:
            return Reply("\n".join(map(format_preview, live.branches())))
        case ["/history", "branch", "show", branch]:
            return Reply(format_preview(live.show(branch)))
        case ["/session", "title", name, *rest]:
            await live.title(" ".join((name, *rest)))
            return Reply("Title saved")
        case ["/session", "fork"]:
            sid = await live.fork()
            return Reply(f"Forked {sid}", fork_id=sid)
        case ["/usage"]:
            return Reply(_usage(live))
        case ["/compact"]:
            result = await live.compact()
            return Reply(f"Compacted {result.messages_before} → {result.messages_after} messages")
        case ["/retry"]:
            await live.retry()
            return Reply("Reinstalled committed state")
        case ["/repair"]:
            await live.repair()
            return Reply("Interrupted turn closed")
        case ["/children"]:
            links = (
                f"{child.session_id} · launched on {child.origin.branch} · collected through {child.through_seq}"
                for child in live.view.children.values()
            )
            return Reply("\n".join(links) or "No linked children")
        case ["/pending"]:
            return Reply("\n".join(live.pending()) or "No pending deliveries on this branch")
        case ["/deliver", delivery]:
            response = await live.deliver(delivery, expected=live.cursor)
            return Reply(response.all_text() or "[non-text]", response=response)
    raise ValueError("unknown journal command; try /help")
