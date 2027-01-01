from collections.abc import Mapping, Sequence
from datetime import datetime, timezone

from mcp_types import (
    CallToolRequest,
    CallToolResult,
    ContentBlock,
    GetPromptResult,
    PromptMessage,
    Role,
    TextContent,
)
from pydantic import BaseModel, Field

from fast_agent.mcp.helpers.content_blocks import iter_text, text_content
from fast_agent.types.assistant_message_phase import AssistantMessagePhase
from fast_agent.types.llm_stop_reason import LlmStopReason


class PromptMessageExtended(BaseModel):
    """
    Extension of PromptMessage that handles multiple content parts.
    Internally converts to/from a sequence of standard PromptMessages.
    """

    role: Role
    content: list[ContentBlock] = Field(default_factory=list)
    tool_calls: dict[str, CallToolRequest] | None = None
    tool_results: dict[str, CallToolResult] | None = None
    channels: Mapping[str, Sequence[ContentBlock]] | None = None
    stop_reason: LlmStopReason | None = None
    phase: AssistantMessagePhase | None = None
    is_template: bool = False
    timestamp: datetime | None = None

    def ensure_timestamp(self, *, at: datetime | None = None) -> "PromptMessageExtended":
        """Stamp the message with a UTC wall-clock timestamp when one is missing."""
        if self.timestamp is None:
            self.timestamp = at or datetime.now(timezone.utc)
        return self

    @classmethod
    def to_extended(cls, messages: list[PromptMessage]) -> list["PromptMessageExtended"]:
        """Group consecutive MCP blocks with the same role into one message."""
        result: list[PromptMessageExtended] = []
        for message in messages:
            if result and result[-1].role == message.role:
                result[-1].content.append(message.content)
            else:
                result.append(cls(role=message.role, content=[message.content]))
        return result

    def from_multipart(self) -> list[PromptMessage]:
        """Convert this PromptMessageExtended to a sequence of standard PromptMessages."""
        return [
            PromptMessage(role=self.role, content=content_part) for content_part in self.content
        ]

    def first_text(self) -> str:
        """Return the first readable block or the display fallback when none exists."""
        return next(iter_text(self.content), "<no text>")

    def last_text(self) -> str | None:
        """Return the last readable block, if any."""
        return next(iter_text(reversed(self.content)), None)

    def all_text(self) -> str:
        """Join readable blocks, preserving empty text blocks."""
        return "\n".join(iter_text(self.content))

    def add_text(self, to_add: str) -> TextContent:
        text = text_content(to_add)
        self.content.append(text)
        return text

    @classmethod
    def parse_get_prompt_result(cls, result: GetPromptResult) -> list["PromptMessageExtended"]:
        """Group the blocks of an MCP prompt result into extended messages."""
        return cls.to_extended(result.messages)

    @classmethod
    def from_get_prompt_result(
        cls, result: GetPromptResult | None
    ) -> list["PromptMessageExtended"]:
        """Like parse_get_prompt_result, treating a missing prompt as empty."""
        return cls.parse_get_prompt_result(result) if result is not None else []
