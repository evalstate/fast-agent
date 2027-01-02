"""Inert ACP presentation of a single selected journal projection."""

from __future__ import annotations

from typing import TYPE_CHECKING

from acp.schema import (
    AgentMessageChunk,
    ContentToolCallContent,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    UserMessageChunk,
)

from fast_agent.acp.content_conversion import convert_mcp_content_to_acp, user_visible_mcp_content
from fast_agent.acp.tool_kind_inference import infer_tool_kind
from fast_agent.mcp.background_wake import (
    EVENT_MESSAGE_PREAMBLE,
    TASK_MESSAGE_PREAMBLE,
    is_mcp_wake_message,
)
from fast_agent.mcp.message_roles import is_message_role

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from mcp_types import ContentBlock

    from fast_agent.acp.types import ACPContentBlock
    from fast_agent.session.journal.catalog import Pinned

type HistoryUpdate = UserMessageChunk | AgentMessageChunk | ToolCallStart | ToolCallProgress


def visible(
    content: Iterable[ContentBlock], *, as_typed: bool = False
) -> Iterator[ACPContentBlock]:
    for block in user_visible_mcp_content(content, as_typed=as_typed):
        converted = convert_mcp_content_to_acp(block)
        if converted is None:
            raise ValueError("Unsupported journal content")
        yield converted


def history(pinned: Pinned) -> list[HistoryUpdate]:
    """No agent, tools or v8 store. Only display public content from the selected root."""
    updates: list[HistoryUpdate] = []
    calls: dict[str, str] = {}
    for index, message in enumerate(pinned.messages()):
        role = str(message.role)
        if not is_message_role(role) or message.is_template:
            continue
        if message.tool_results:
            # Provider-facing result envelopes are never typed user prompts.
            for key, result in message.tool_results.items():
                if call_id := calls.pop(key, None):
                    updates.append(
                        ToolCallProgress(
                            tool_call_id=call_id,
                            status="failed" if result.is_error else "completed",
                            content=[
                                ContentToolCallContent(content=c) for c in visible(result.content)
                            ],
                        )
                    )
            continue
        if len(message.content) == 1 and is_mcp_wake_message(message):
            wake = message.content[0]
            audience = wake.annotations.audience if wake.annotations else None
            if (
                wake.type == "text"
                and wake.text.startswith((EVENT_MESSAGE_PREAMBLE, TASK_MESSAGE_PREAMBLE))
                and (not audience or "user" in audience)
            ):
                updates.append(UserMessageChunk(content=TextContentBlock(text=wake.text)))
            continue

        chunk = UserMessageChunk if role == "user" else AgentMessageChunk
        updates.extend(chunk(content=c) for c in visible(message.content, as_typed=role == "user"))
        if role == "assistant":
            for number, (key, call) in enumerate((message.tool_calls or {}).items()):
                if previous := calls.get(key):
                    updates.append(ToolCallProgress(tool_call_id=previous, status="failed"))
                call_id = calls[key] = f"history-{index}-{number}"
                name = call.params.name
                updates.append(
                    ToolCallStart(
                        tool_call_id=call_id,
                        name=name,
                        title=name,
                        kind=infer_tool_kind(name),
                        status="pending",
                    )
                )
    # A checkpoint can contain an interrupted batch, never a live tool.
    updates.extend(ToolCallProgress(tool_call_id=i, status="failed") for i in calls.values())
    return updates
