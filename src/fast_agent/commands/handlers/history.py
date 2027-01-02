"""Shared history command handlers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from json import JSONDecodeError
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from fast_agent.commands.handlers.shared import (
    load_prompt_messages_result,
    replace_agent_history,
)
from fast_agent.commands.history_summaries import HistoryTurn, collect_user_turns
from fast_agent.commands.model_capabilities import (
    resolve_web_fetch_enabled,
    resolve_web_search_enabled,
)
from fast_agent.commands.protocols import HistoryEditableAgent, TemplateMessageProvider
from fast_agent.commands.results import CommandOutcome
from fast_agent.commands.summary_utils import optional_string
from fast_agent.constants import (
    ANTHROPIC_ASSISTANT_RAW_CONTENT,
    ANTHROPIC_CITATIONS_CHANNEL,
    ANTHROPIC_SERVER_TOOLS_CHANNEL,
    CONTROL_MESSAGE_SAVE_HISTORY,
)
from fast_agent.history.history_exporter import HistoryExporter
from fast_agent.types import LlmStopReason, PromptMessageExtended
from fast_agent.utils.count_display import format_count
from fast_agent.utils.text import sanitize_display_text

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from typing import Literal

    from fast_agent.commands.context import CommandContext
    from fast_agent.commands.shared_command_intents import HistoryReviewAction
    from fast_agent.interfaces import FastAgentLLMProtocol, LlmCapableProtocol
    from fast_agent.session.journal.catalog import Pinned
    from fast_agent.session.session_manager import Session, SessionManager

    type _HistorySaveSendFunc = Callable[[str, str], Awaitable[str]]


@runtime_checkable
class _WebToolsTupleCapable(Protocol):
    @property
    def web_tools_enabled(self) -> tuple[bool, bool]: ...


WEB_METADATA_TOOL_NAMES = frozenset({"web_search", "web_fetch"})
WEB_METADATA_TOOL_RESULT_TYPES = frozenset(
    f"{tool_name}_tool_result" for tool_name in WEB_METADATA_TOOL_NAMES
)


@dataclass(frozen=True, slots=True)
class _StrippedRawAssistantChannel:
    blocks: list[object]
    removed_count: int


@dataclass(frozen=True, slots=True)
class _StrippedWebMetadataMessage:
    message: PromptMessageExtended
    removed_count: int


@dataclass(frozen=True, slots=True)
class _HistoryRewindTarget:
    user_text: str
    turn_start_index: int


@dataclass(frozen=True, slots=True)
class _SelectedHistoryUserTurn:
    turn: HistoryTurn
    turn_index: int
    total_turns: int


def _history_target(agent_name: str, target_agent: str | None) -> str:
    return target_agent or agent_name


def _history_editable_agent(ctx: CommandContext, agent_name: str) -> HistoryEditableAgent:
    return cast("HistoryEditableAgent", ctx.agent_provider._agent(agent_name))


def _trim_history_for_rewind(
    history: list[PromptMessageExtended],
    *,
    turn_start_index: int,
    template_messages: list[PromptMessageExtended] | None = None,
) -> list[PromptMessageExtended]:
    previous_assistant_index = next(
        (
            index
            for index, message in reversed(tuple(enumerate(history[:turn_start_index])))
            if message.role == "assistant"
        ),
        None,
    )
    if previous_assistant_index is not None:
        return history[: previous_assistant_index + 1]
    if template_messages:
        return template_messages
    return history[:turn_start_index]


def _is_web_tool_trace_payload(payload: Mapping[str, object]) -> bool:
    block_type = payload.get("type")
    if not isinstance(block_type, str):
        return False

    if block_type == "server_tool_use":
        tool_name = payload.get("name")
        return isinstance(tool_name, str) and tool_name in WEB_METADATA_TOOL_NAMES

    return block_type in WEB_METADATA_TOOL_RESULT_TYPES


def _strip_web_tool_traces_from_raw_assistant_channel(
    blocks: Sequence[object],
) -> _StrippedRawAssistantChannel:
    retained: list[object] = []
    removed = 0

    for block in blocks:
        from fast_agent.mcp.helpers.content_helpers import get_text

        raw_text = get_text(block)
        if not isinstance(raw_text, str) or not raw_text:
            retained.append(block)
            continue

        try:
            payload = json.loads(raw_text)
        except JSONDecodeError:
            retained.append(block)
            continue

        if isinstance(payload, Mapping) and _is_web_tool_trace_payload(payload):
            removed += 1
            continue

        retained.append(block)

    return _StrippedRawAssistantChannel(blocks=retained, removed_count=removed)


def _strip_web_metadata_channels(
    message: PromptMessageExtended,
) -> _StrippedWebMetadataMessage:
    channels = message.channels
    if not isinstance(channels, Mapping) or not channels:
        return _StrippedWebMetadataMessage(message=message, removed_count=0)

    removed_blocks = 0
    retained: dict[str, Sequence[object]] = {}
    for channel_name, blocks in channels.items():
        if channel_name in {ANTHROPIC_SERVER_TOOLS_CHANNEL, ANTHROPIC_CITATIONS_CHANNEL}:
            removed_blocks += len(blocks)
            continue
        if channel_name == ANTHROPIC_ASSISTANT_RAW_CONTENT:
            cleaned_channel = _strip_web_tool_traces_from_raw_assistant_channel(blocks)
            removed_blocks += cleaned_channel.removed_count
            if cleaned_channel.blocks:
                retained[channel_name] = cleaned_channel.blocks
            continue
        retained[channel_name] = blocks

    if removed_blocks == 0:
        return _StrippedWebMetadataMessage(message=message, removed_count=0)

    return _StrippedWebMetadataMessage(
        message=message.model_copy(update={"channels": retained or None}),
        removed_count=removed_blocks,
    )


def web_tools_enabled_for_agent(agent_obj: LlmCapableProtocol | None) -> bool:
    """Return True when the agent's active LLM has web tools enabled."""
    llm = agent_obj.llm if agent_obj is not None else None
    return web_tools_enabled_for_llm(llm)


def web_tools_enabled_for_llm(llm: FastAgentLLMProtocol | None) -> bool:
    """Return True when the active LLM has web tools enabled."""
    if llm is None:
        return False
    if isinstance(llm, _WebToolsTupleCapable):
        web_search_enabled, web_fetch_enabled = llm.web_tools_enabled
        return bool(web_search_enabled or web_fetch_enabled)

    return bool(resolve_web_search_enabled(llm) or resolve_web_fetch_enabled(llm))


@runtime_checkable
class _HistoryNavigationIO(Protocol):
    async def confirm_history_move(self, action: str, preview: str) -> bool: ...


def _rewind_text(prompt: PromptMessageExtended) -> str | None:
    from fast_agent.mcp.helpers.content_helpers import get_text

    if not prompt.content:
        return None
    block = prompt.content[0]
    original = (block.meta or {}).get("fast_agent_original_text")
    return original if isinstance(original, str) else optional_string(get_text(block))


def _journal_draft(pinned: Pinned, turn: str) -> str:
    text = _rewind_text(pinned.prompt(turn))
    if text and text != "<no text>":
        return text
    raise ValueError("Selected turn has no text content to rewind.")


def _journal_manager(ctx: CommandContext) -> SessionManager | None:
    if not ctx.sessions_enabled:
        return None
    manager = ctx.resolve_session_manager()
    return manager if manager.format_version == 9 else None


def _owned_session(ctx: CommandContext, manager: SessionManager) -> Session | None:
    # An ACP attachment may share a manager with another foreground session.
    if ctx.acp_session_id is not None:
        return manager.get_owned_session(ctx.acp_session_id)
    return manager.current_session


async def handle_journal_history(
    ctx: CommandContext,
    *,
    agent_name: str,
    action: Literal["overview", "list", "show", "switch", "rewind"],
    branch: str | None = None,
    turn_index: int | None = None,
) -> CommandOutcome:
    """Use one immutable projection for display, confirmation and checkout."""
    from pydantic import ValidationError

    from fast_agent.session.journal.catalog import Pinned
    from fast_agent.session.journal.commands import format_preview
    from fast_agent.session.journal.conversation import preview
    from fast_agent.session.journal.storage import Paused, Stopped
    from fast_agent.session.locking import SessionClosedError

    outcome = CommandOutcome()
    manager = _journal_manager(ctx)
    if manager is None:
        outcome.add_message("History branches require a v9 session.", channel="warning")
        return outcome
    session = _owned_session(ctx, manager)
    if session is None or session.journal is None:
        outcome.add_message("No active journal session.", channel="error")
        return outcome
    snapshot = session.journal.snapshot
    view = snapshot.view
    if agent_name not in view.agents:
        outcome.add_message("No saved history for this agent yet.", channel="warning")
        return outcome

    pinned = Pinned(snapshot, agent_name)
    draft = None
    try:
        if action == "overview":
            prompts = await asyncio.to_thread(pinned.prompts)
            agent_label = sanitize_display_text(agent_name, preserve_newlines=False)
            lines = [
                f"{agent_label} · {pinned.cursor.branch} · typed turns for /history rewind <n>"
            ]
            for n, prompt in enumerate(prompts, 1):
                text = sanitize_display_text(prompt, preserve_newlines=False)
                lines.append(f"{n}. {text[:100]}{'…' if len(text) > 100 else ''}")
            if not prompts:
                lines.append("No restorable turns.")
            lines.append("/history show for visible context · /history branches for saved branches")
            outcome.add_message("\n".join(lines), verbatim=True, language="text")
            return outcome
        if action == "list":
            branches = await asyncio.to_thread(pinned.branches)
            outcome.add_message("\n".join(map(format_preview, branches)), verbatim=True)
            return outcome
        if action == "rewind":
            turns = pinned.history.turns()
            if turn_index is None or not 1 <= turn_index <= len(turns):
                raise ValueError("Turn outside restorable history. See /history for typed turns.")
            turn = turns[turn_index - 1]
            move = view.rewind(agent_name, turn)
            draft = await asyncio.to_thread(_journal_draft, pinned, turn)
            label = f"Rewind before turn {turn_index}"
            root = pinned.history.revisions[move.base].root
            details = (
                f"Keep {pinned.cursor.branch} and create {move.branch} · "
                f"{turn_index - 1} typed turns · {len(root.values)} keys."
            )
        else:
            assert branch is not None
            target = preview(view, agent_name, branch)
            details = format_preview(target)
            if action == "show" or target.selected:
                outcome.add_message(details)
                return outcome
            move = target.selection
            label = f"Switch to {branch}"

        agent = ctx.agent_provider._agent(agent_name)
        if isinstance(ctx.io, _HistoryNavigationIO) and not await ctx.io.confirm_history_move(
            label, details
        ):
            outcome.add_message("History selection unchanged.", channel="info")
            return outcome
        if (
            _owned_session(ctx, manager) is not session
            or ctx.agent_provider._agent(agent_name) is not agent
        ):
            raise ValueError("Session or agent changed. Refresh /history and try again.")
        await session.navigate(agent, move)
    except (ValidationError, OSError, Paused, Stopped, SessionClosedError):
        outcome.add_message("Journal unavailable. Reopen the session.", channel="error")
        return outcome
    except ValueError as exc:
        outcome.add_message(f"History: {sanitize_display_text(str(exc))}", channel="error")
        return outcome

    outcome.requires_refresh = True
    outcome.buffer_prefill = draft
    outcome.add_message(f"Selected {move.branch}. No input sent.", channel="info")
    return outcome


async def handle_show_history(
    ctx: CommandContext,
    *,
    agent_name: str,
    target_agent: str | None = None,
    typed_turns: bool = False,
) -> CommandOutcome:
    outcome = CommandOutcome()
    target = _history_target(agent_name, target_agent)
    if typed_turns and _journal_manager(ctx) is not None:
        return await handle_journal_history(ctx, agent_name=target, action="overview")
    agent_obj = _history_editable_agent(ctx, target)
    history = agent_obj.message_history
    usage = agent_obj.usage_accumulator
    await ctx.io.display_history_overview(target, list(history), usage)
    return outcome


def _add_history_turn_request_error(
    outcome: CommandOutcome,
    *,
    agent_name: str,
    turn_index: int | None,
    error: str | None,
    command: str,
    usage_action: str,
) -> bool:
    if error:
        outcome.add_message(error, channel="error", agent_name=agent_name)
        return True
    if turn_index is None:
        outcome.add_message(
            f"Usage: /history {usage_action} <turn>",
            channel="warning",
            agent_name=agent_name,
        )
        outcome.add_message(
            f"Tip: press Tab after '/history {command} ' to see turn options.",
            channel="info",
            agent_name=agent_name,
        )
        return True
    return False


def _history_rewind_target(
    outcome: CommandOutcome,
    *,
    agent_name: str,
    history: Sequence[PromptMessageExtended],
    turn_index: int,
) -> _HistoryRewindTarget | None:
    selected = _selected_history_user_turn(
        outcome,
        agent_name=agent_name,
        history=history,
        turn_index=turn_index,
        empty_action="rewind",
    )
    if selected is None:
        return None

    selected_turn = selected.turn
    user_text = _rewind_text(selected_turn.prompt)
    if not user_text or user_text == "<no text>":
        outcome.add_message(
            "Selected turn has no text content to rewind.",
            channel="error",
            agent_name=agent_name,
        )
        return None

    return _HistoryRewindTarget(
        user_text=user_text,
        turn_start_index=selected_turn.start_index,
    )


def _selected_history_user_turn(
    outcome: CommandOutcome,
    *,
    agent_name: str,
    history: Sequence[PromptMessageExtended],
    turn_index: int | None,
    empty_action: str,
) -> _SelectedHistoryUserTurn | None:
    user_turns = collect_user_turns(list(history))
    if not user_turns:
        outcome.add_message(
            f"No user turns available to {empty_action}.",
            channel="warning",
            agent_name=agent_name,
        )
        return None
    if turn_index is None:
        turn_index = len(user_turns)
    if turn_index < 1 or turn_index > len(user_turns):
        outcome.add_message("Turn index out of range.", channel="error", agent_name=agent_name)
        return None
    return _SelectedHistoryUserTurn(
        turn=user_turns[turn_index - 1],
        turn_index=turn_index,
        total_turns=len(user_turns),
    )


async def handle_history_rewind(
    ctx: CommandContext,
    *,
    agent_name: str,
    turn_index: int | None,
    error: str | None = None,
) -> CommandOutcome:
    outcome = CommandOutcome()

    if _add_history_turn_request_error(
        outcome,
        agent_name=agent_name,
        turn_index=turn_index,
        error=error,
        command="rewind",
        usage_action="rewind",
    ):
        return outcome
    assert turn_index is not None

    if _journal_manager(ctx) is not None:
        return await handle_journal_history(
            ctx, agent_name=agent_name, action="rewind", turn_index=turn_index
        )
    agent_obj = _history_editable_agent(ctx, agent_name)
    history = agent_obj.message_history
    rewind_target = _history_rewind_target(
        outcome,
        agent_name=agent_name,
        history=history,
        turn_index=turn_index,
    )
    if rewind_target is None:
        return outcome

    template_messages = (
        agent_obj.template_messages if isinstance(agent_obj, TemplateMessageProvider) else None
    )
    trimmed = _trim_history_for_rewind(
        list(history),
        turn_start_index=rewind_target.turn_start_index,
        template_messages=template_messages,
    )
    agent_obj.load_message_history(trimmed)

    outcome.buffer_prefill = rewind_target.user_text
    outcome.add_message(
        "History rewound. User turn loaded into input buffer.",
        channel="info",
        agent_name=agent_name,
    )
    return outcome


async def handle_history_review(
    ctx: CommandContext,
    *,
    agent_name: str,
    turn_index: int | None,
    error: str | None = None,
    action: HistoryReviewAction = "detail",
) -> CommandOutcome:
    outcome = CommandOutcome()

    if action == "detail":
        if _add_history_turn_request_error(
            outcome,
            agent_name=agent_name,
            turn_index=turn_index,
            error=error,
            command="detail",
            usage_action="detail",
        ):
            return outcome
    elif error:
        outcome.add_message(error, channel="error", agent_name=agent_name)
        return outcome

    agent_obj = _history_editable_agent(ctx, agent_name)
    history = agent_obj.message_history
    selected = _selected_history_user_turn(
        outcome,
        agent_name=agent_name,
        history=history,
        turn_index=turn_index,
        empty_action="review",
    )
    if selected is None:
        return outcome

    outcome.add_message(
        f"History {action}: turn {selected.turn_index}",
        channel="info",
        agent_name=agent_name,
    )

    await ctx.io.display_history_turn(
        agent_obj.name,
        list(selected.turn.messages),
        turn_index=selected.turn_index,
        total_turns=selected.total_turns,
    )

    return outcome


async def _journal_replace(
    ctx: CommandContext,
    outcome: CommandOutcome,
    target: str,
    messages: list[PromptMessageExtended],
    *,
    fresh: bool = False,
) -> bool | None:
    """None means there is no live journal; otherwise the outcome is authoritative."""
    manager = _journal_manager(ctx)
    if manager is None:
        return None
    session = _owned_session(ctx, manager)
    if session is None or session.journal is None:
        return None

    from fast_agent.session.journal.managed import Replacement, navigate
    from fast_agent.session.journal.projection import Conflict
    from fast_agent.session.journal.runtime import fence

    agent = ctx.agent_provider._agent(target)
    try:
        if target not in session.journal.view.agents:
            if not await session.save_history(agent, checkpoint=True):
                raise ValueError("could not save initial context")
        cursor = session.journal.view.cursor(target)
        await fence(navigate(session, agent, Replacement(cursor, messages, fresh)))
    except (OSError, RuntimeError, ValueError) as exc:
        reason = (
            sanitize_display_text(str(exc)) if isinstance(exc, Conflict) else type(exc).__name__
        )
        outcome.add_message(
            f"Cannot change saved history: {reason}",
            channel="error",
            agent_name=target,
        )
        return False
    outcome.requires_refresh = True
    if fresh:
        branch = session.journal.view.cursor(target).branch
        outcome.add_message(
            f"Selected {branch} with an empty sandbox. Previous history remains on {cursor.branch}.",
            channel="info",
            agent_name=target,
        )
    return True


async def handle_history_fix(
    ctx: CommandContext,
    *,
    agent_name: str,
    target_agent: str | None = None,
) -> CommandOutcome:
    outcome = CommandOutcome()
    target = _history_target(agent_name, target_agent)

    if manager := _journal_manager(ctx):
        from fast_agent.session.journal.repair import recover_live
        from fast_agent.session.journal.runtime import fence

        session = _owned_session(ctx, manager)
        if session is not None and session.journal is not None:
            saved = session.journal.view.agents.get(target)
            if saved and (saved.head().in_progress or saved.head().root.registry == "unavailable"):
                try:
                    await fence(recover_live(session, ctx.agent_provider._agent(target)))
                except (OSError, RuntimeError, ValueError) as exc:
                    outcome.add_message(
                        f"Could not repair session: {type(exc).__name__}. Check storage and helper key access.",
                        channel="error",
                        agent_name=target,
                    )
                else:
                    outcome.requires_refresh = True
                    outcome.add_message(
                        "Recovered the last durable turn. No calls were retried; check external effects.",
                        channel="info",
                        agent_name=target,
                    )
                return outcome

    agent_obj = _history_editable_agent(ctx, target)
    history = list(agent_obj.message_history)
    if not history:
        outcome.add_message("No history to fix.", channel="warning", agent_name=target)
        return outcome

    last_msg = history[-1]
    if (
        last_msg.role == "assistant"
        and last_msg.tool_calls
        and last_msg.stop_reason == LlmStopReason.TOOL_USE
    ):
        trimmed = history[:-1]
        result = await _journal_replace(ctx, outcome, target, trimmed)
        if result is False:
            return outcome
        if result is None:
            agent_obj.load_message_history(trimmed)
        outcome.add_message(
            f"Removed pending tool call from '{target}'.",
            channel="info",
            agent_name=target,
        )
    else:
        outcome.add_message(
            "No pending tool call found at end of history.",
            channel="warning",
            agent_name=target,
        )

    return outcome


async def handle_history_webclear(
    ctx: CommandContext,
    *,
    agent_name: str,
    target_agent: str | None = None,
) -> CommandOutcome:
    """Strip Anthropic web-search/fetch metadata channels from history."""
    outcome = CommandOutcome()
    target = _history_target(agent_name, target_agent)

    raw_agent = ctx.agent_provider._agent(target)
    if not web_tools_enabled_for_agent(cast("LlmCapableProtocol", raw_agent)):
        outcome.add_message(
            "Web metadata cleanup is only available when Anthropic web tools are enabled.",
            channel="warning",
            agent_name=target,
        )
        return outcome

    agent_obj = cast("HistoryEditableAgent", raw_agent)
    history = list(agent_obj.message_history)
    if not history:
        outcome.add_message("No history to clean.", channel="warning", agent_name=target)
        return outcome

    cleaned_history: list[PromptMessageExtended] = []
    removed_blocks = 0
    touched_messages = 0
    for message in history:
        cleaned_message = _strip_web_metadata_channels(message)
        cleaned_history.append(cleaned_message.message)
        if cleaned_message.removed_count > 0:
            removed_blocks += cleaned_message.removed_count
            touched_messages += 1

    if removed_blocks == 0:
        outcome.add_message(
            f"No web metadata channels found for agent '{target}'.",
            channel="warning",
            agent_name=target,
        )
        return outcome

    result = await _journal_replace(ctx, outcome, target, cleaned_history)
    if result is False:
        return outcome
    if result is None:
        agent_obj.load_message_history(cleaned_history)

    outcome.add_message(
        (
            f"Removed {format_count(removed_blocks, 'web metadata block')} from "
            f"{format_count(touched_messages, 'message')} for agent '{target}'."
        ),
        channel="info",
        agent_name=target,
    )
    return outcome


async def handle_history_clear_last(
    ctx: CommandContext,
    *,
    agent_name: str,
    target_agent: str | None = None,
) -> CommandOutcome:
    outcome = CommandOutcome()
    target = _history_target(agent_name, target_agent)

    agent_obj = _history_editable_agent(ctx, target)
    history = list(agent_obj.message_history)
    removed_message = None
    if history:
        result = await _journal_replace(ctx, outcome, target, history[:-1])
        if result is False:
            return outcome
        removed_message = history[-1] if result else agent_obj.pop_last_message()

    if removed_message:
        role_display = str(removed_message.role).capitalize()
        outcome.add_message(
            f"Removed last {role_display} for agent '{target}'.",
            channel="info",
            agent_name=target,
        )
    else:
        outcome.add_message(
            f"No messages to remove for agent '{target}'.",
            channel="warning",
            agent_name=target,
        )

    return outcome


async def handle_history_clear_all(
    ctx: CommandContext,
    *,
    agent_name: str,
    target_agent: str | None = None,
) -> CommandOutcome:
    outcome = CommandOutcome()
    target = _history_target(agent_name, target_agent)

    agent_obj = ctx.agent_provider._agent(target)
    if isinstance(agent_obj, HistoryEditableAgent):
        try:
            result = await _journal_replace(ctx, outcome, target, [], fresh=True)
            if result is False:
                return outcome
            if result is None:
                agent_obj.clear()
            outcome.add_message(
                f"History cleared for agent '{target}'.",
                channel="info",
                agent_name=target,
            )
        except Exception as exc:
            outcome.add_message(
                f"Failed to clear history for '{target}': {exc}",
                channel="error",
                agent_name=target,
            )
    else:
        outcome.add_message(
            f"Agent '{target}' does not support clearing history.",
            channel="warning",
            agent_name=target,
        )

    return outcome


async def handle_history_save(
    ctx: CommandContext,
    *,
    agent_name: str,
    filename: str | None,
    send_func: "_HistorySaveSendFunc | None",
    history_exporter: type[HistoryExporter] | HistoryExporter | None = None,
) -> CommandOutcome:
    outcome = CommandOutcome()

    exporter = history_exporter or HistoryExporter

    try:
        agent_obj = ctx.agent_provider._agent(agent_name)
        saved_path = await exporter.save(agent_obj, filename)
        outcome.add_message(
            f"History saved to {saved_path}",
            channel="info",
            agent_name=agent_name,
        )
        return outcome
    except Exception as exc:
        if send_func:
            control = CONTROL_MESSAGE_SAVE_HISTORY + (f" {filename}" if filename else "")
            result = await send_func(control, agent_name)
            if result:
                outcome.add_message(result, channel="info", agent_name=agent_name)
            return outcome
        outcome.add_message(
            f"Failed to save history: {exc}",
            channel="error",
            agent_name=agent_name,
        )
        return outcome


async def handle_history_load(
    ctx: CommandContext,
    *,
    agent_name: str,
    filename: str | None,
    error: str | None = None,
) -> CommandOutcome:
    outcome = CommandOutcome()

    if error:
        outcome.add_message(error, channel="error", agent_name=agent_name)
        return outcome

    if filename is None:
        outcome.add_message("Filename required for /history load", channel="error")
        return outcome

    agent_obj = ctx.agent_provider._agent(agent_name)
    load_result = load_prompt_messages_result(filename, label="history")
    if load_result.error is not None:
        outcome.add_message(load_result.error, channel="error", agent_name=agent_name)
        return outcome

    messages = load_result.messages
    if messages is None:
        return outcome

    result = await _journal_replace(ctx, outcome, agent_name, list(messages), fresh=True)
    if result is False:
        return outcome
    if result is None:
        replace_agent_history(agent_obj, messages)
    outcome.add_message(
        f"Loaded {format_count(len(messages), 'message')} from {filename}",
        channel="info",
        agent_name=agent_name,
    )

    return outcome
