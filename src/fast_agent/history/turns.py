"""Where user turns start in a conversation history.

A turn is one user prompt and everything the agent did in reply. User-role
messages that fast-agent adds itself are not prompts: tool results, tool-media
continuations, tool-loop messages (steering, hook additions, structured-output finalizers) and
compaction checkpoints all belong to (or summarise) other turns.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from mcp_types import TextContent

from fast_agent.constants import (
    FAST_AGENT_COMPACTION_CHANNEL,
    FAST_AGENT_TOOL_LOOP_MESSAGE,
    FAST_AGENT_TOOL_MEDIA_MESSAGE,
)
from fast_agent.integrations.hc_children import is_hc_message
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from mcp_types import ContentBlock

    from fast_agent.types import PromptMessageExtended

_CONTINUATION_CHANNELS = frozenset({FAST_AGENT_TOOL_LOOP_MESSAGE, FAST_AGENT_TOOL_MEDIA_MESSAGE})
_MERGED_PROMPT = "fast-agent-merged-user-prompt"


def tool_loop_message(message: PromptMessageExtended) -> PromptMessageExtended:
    """Keep in-turn input with its original prompt in history, replay and rewind."""
    marker = [TextContent(type="text", text="Tool loop message")]
    return message.model_copy(
        update={"channels": {**(message.channels or {}), FAST_AGENT_TOOL_LOOP_MESSAGE: marker}}
    )


def is_turn_continuation(message: PromptMessageExtended) -> bool:
    """True for an individual in-turn message, not necessarily the whole request."""
    if message.role == "assistant":
        return message.stop_reason == LlmStopReason.CONTINUE
    channels = message.channels or {}
    return (
        message.role == "user"
        and _MERGED_PROMPT not in channels
        and (bool(message.tool_results) or not _CONTINUATION_CHANNELS.isdisjoint(channels))
    )


def is_user_prompt(message: PromptMessageExtended) -> bool:
    """True for user input, as opposed to user-role messages fast-agent adds itself."""
    return (
        message.role == "user"
        and not is_turn_continuation(message)
        and FAST_AGENT_COMPACTION_CHANNEL not in (message.channels or {})
    )


def merged_tool_result_channels(
    result: PromptMessageExtended, following: PromptMessageExtended
) -> dict[str, list[ContentBlock]] | None:
    """Preserve the prompt boundary when folding input into a tool result for inference.

    Stored history keeps the two messages separate. Only the inference copy
    needs to distinguish a new prompt from in-turn steering or staged media.
    """
    channels: dict[str, list[ContentBlock]] = {}
    for message in (result, following):
        for name, blocks in (message.channels or {}).items():
            channels.setdefault(name, []).extend(blocks)
    if is_user_prompt(following):
        channels[_MERGED_PROMPT] = [TextContent(type="text", text="User prompt after tool result")]
    return channels or None


def is_request_continuation(messages: list[PromptMessageExtended]) -> bool:
    """Can this inference reuse the preceding turn's routing and deadline?

    A hook or background wake can append in-turn input even on the first
    request for a new prompt. Inspect the whole input since the last reply.
    """
    if not messages or not is_turn_continuation(messages[-1]):
        return False
    for message in reversed(messages):
        if message.role == "assistant":
            break
        if is_user_prompt(message):
            return False
    return True


def user_turn_starts(messages: list[PromptMessageExtended]) -> list[int]:
    """Indices where user turns start.

    Prompts sent before any assistant reply belong to the same turn.
    """
    starts: list[int] = []
    awaiting_reply = False
    for index, message in enumerate(messages):
        if is_user_prompt(message):
            if not awaiting_reply:
                starts.append(index)
                awaiting_reply = True
        elif message.role == "assistant":
            awaiting_reply = False
    return starts


def is_hc_prompt(message: PromptMessageExtended) -> bool:
    """True for a prompt that herdr-core delivered rather than a person typing it."""
    return is_user_prompt(message) and is_hc_message(message.first_text())


def is_mcp_events_prompt(message: PromptMessageExtended) -> bool:
    """True for a prompt that MCP events or MCP tasks delivered rather than a person typing it."""
    from fast_agent.mcp.background_wake import is_mcp_wake_message

    return is_user_prompt(message) and is_mcp_wake_message(message)


def typed_turn_starts(messages: list[PromptMessageExtended]) -> list[int]:
    """Indices where the turns a person reviews or rewinds to start.

    herdr-core and MCP event wakes start a turn for the model, but to the person
    they continue what they last asked, so those turns join the one before. Only
    the first turn may open with one.
    """
    starts = user_turn_starts(messages)
    return [
        start
        for start in starts
        if start == starts[0]
        or not (is_hc_prompt(messages[start]) or is_mcp_events_prompt(messages[start]))
    ]


def compacted_turn_count(message: PromptMessageExtended) -> int:
    """User turns folded into a compaction checkpoint; 0 for other messages."""
    blocks = (message.channels or {}).get(FAST_AGENT_COMPACTION_CHANNEL)
    if not blocks or not isinstance(blocks[0], TextContent):
        return 0
    try:
        metadata = json.loads(blocks[0].text)
    except ValueError:  # checkpoints can come from saved sessions on disk
        return 0
    count = metadata.get("turns_compacted") if isinstance(metadata, dict) else None
    return count if isinstance(count, int) else 0


def total_user_turns(messages: list[PromptMessageExtended]) -> int:
    """User turns in the conversation so far, including those compacted away."""
    return len(user_turn_starts(messages)) + sum(map(compacted_turn_count, messages))
