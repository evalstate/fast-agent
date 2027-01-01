"""Normalize prompt inputs one-to-one, without grouping adjacent messages by role."""

from collections.abc import Sequence

from mcp_types import PromptMessage

from fast_agent.mcp.helpers.content_blocks import text_content
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

type _Message = str | PromptMessage | PromptMessageExtended


def _as_extended(message: _Message) -> PromptMessageExtended:
    if isinstance(message, str):
        return PromptMessageExtended(role="user", content=[text_content(message)])
    if isinstance(message, PromptMessage):
        return PromptMessageExtended(role=message.role, content=[message.content])
    return message


def ensure_multipart_messages(
    messages: Sequence[PromptMessageExtended | PromptMessage] | None,
) -> list[PromptMessageExtended]:
    """Wrap single-block messages, preserving existing extended messages and metadata."""
    return normalize_to_extended_list(messages)


def normalize_to_extended_list(
    messages: _Message | Sequence[_Message] | None,
) -> list[PromptMessageExtended]:
    """Normalize one input or a sequence; unlike to_extended, never merge messages."""
    if messages is None:
        return []
    if isinstance(messages, (str, PromptMessage, PromptMessageExtended)):
        return [_as_extended(messages)]
    return [_as_extended(message) for message in messages]
