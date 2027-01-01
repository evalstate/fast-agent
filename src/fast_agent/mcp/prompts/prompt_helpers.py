"""
Helper functions for working with PromptMessage and PromptMessageExtended objects.

These utilities simplify extracting content from nested message structures
without repetitive type checking.
"""

from typing import TYPE_CHECKING

from mcp_types import PromptMessage

from fast_agent.mcp.helpers.content_blocks import get_text, iter_text

if TYPE_CHECKING:
    from fast_agent.types import PromptMessageExtended


class MessageContent:
    """
    Helper class for working with message content in both PromptMessage and
    PromptMessageExtended objects.
    """

    @staticmethod
    def get_first_text(message: "PromptMessage | PromptMessageExtended") -> str | None:
        """Return None, not a display placeholder, when no block has text."""
        if isinstance(message, PromptMessage):
            return get_text(message.content)
        return next(iter_text(message.content), None)
