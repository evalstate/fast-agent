"""
Prompt class for easily creating and working with MCP prompt content.

This implementation is the canonical prompt helper for fast-agent runtime code.
"""

from mcp_types import CallToolRequest, ContentBlock, PromptMessage

from fast_agent.mcp.mcp_content import MCPPrompt, PromptContentItem
from fast_agent.mcp.message_roles import MessageRole
from fast_agent.types import AssistantMessagePhase, LlmStopReason, PromptMessageExtended


def _prompt_parts(
    items: tuple[PromptContentItem, ...], role: MessageRole
) -> tuple[MessageRole, list[ContentBlock]]:
    """Re-role a single typed message, or take the first role from formatted inputs."""
    if len(items) == 1:
        item = items[0]
        if isinstance(item, PromptMessage):
            return role, [item.content]
        if isinstance(item, PromptMessageExtended):
            return role, item.content

    messages = MCPPrompt(*items, role=role)
    return (messages[0]["role"] if messages else role), [msg["content"] for msg in messages]


class Prompt:
    """Construct extended messages from text, files, resources, blocks or messages."""

    @classmethod
    def user(cls, *content_items: PromptContentItem) -> PromptMessageExtended:
        """Create a user message, replacing any input role."""
        _, content = _prompt_parts(content_items, "user")
        return PromptMessageExtended(role="user", content=content)

    @classmethod
    def assistant(
        cls,
        *content_items: PromptContentItem,
        stop_reason: LlmStopReason | None = None,
        tool_calls: dict[str, CallToolRequest] | None = None,
        phase: AssistantMessagePhase | None = None,
    ) -> PromptMessageExtended:
        """Create an assistant message with the supplied metadata."""
        _, content = _prompt_parts(content_items, "assistant")
        return PromptMessageExtended(
            role="assistant",
            content=content,
            stop_reason=stop_reason,
            tool_calls=tool_calls,
            phase=phase,
        )

    @classmethod
    def message(
        cls, *content_items: PromptContentItem, role: MessageRole = "user"
    ) -> PromptMessageExtended:
        """Create a message, respecting a pre-formatted first item's role."""
        resolved_role, content = _prompt_parts(content_items, role)
        return PromptMessageExtended(role=resolved_role, content=content)

    @classmethod
    def conversation(cls, *messages) -> list[PromptMessage]:
        """
        Create a list of PromptMessages from various inputs.
        """
        result = []

        for item in messages:
            if isinstance(item, PromptMessageExtended):
                # Convert PromptMessageExtended to a list of PromptMessages
                result.extend(item.from_multipart())
            elif isinstance(item, dict) and "role" in item and "content" in item:
                # Convert a single message dict to PromptMessage
                result.append(PromptMessage(**item))
            elif isinstance(item, list):
                # Process each item in the list
                result.extend(
                    PromptMessage(**msg)
                    for msg in item
                    if isinstance(msg, dict) and "role" in msg and "content" in msg
                )
            # Ignore other types

        return result

    @classmethod
    def from_multipart(cls, multipart: list[PromptMessageExtended]) -> list[PromptMessage]:
        """
        Convert a list of PromptMessageExtended objects to PromptMessages.
        """
        result = []
        for mp in multipart:
            result.extend(mp.from_multipart())
        return result
