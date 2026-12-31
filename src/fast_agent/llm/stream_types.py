from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended


@dataclass(frozen=True)
class StreamChunk:
    """Typed streaming chunk emitted by providers."""

    text: str = ""
    is_reasoning: bool = False
    event: Literal["delta", "commit", "rollback"] = "delta"
    # Intermediate commits carry their snapshot; the last one is returned by generate().
    completed_message: PromptMessageExtended | None = None
