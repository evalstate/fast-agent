"""Toolkit-free labels and previews for the live input queue."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fast_agent.integrations.hc_children import unwrap_hc_message
from fast_agent.ui.live.draft_tokens import compact_file_tokens_for_display
from fast_agent.ui.live.styles import sanitize_display_text

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fast_agent.ui.live.model import QueuedInputMessage


def _one_line(text: str) -> str:
    return " ".join(sanitize_display_text(text).split())


def wake_display(payload: object) -> tuple[str, str]:
    """Project once for both the queue and the transcript. Never stringify opaque objects."""
    from fast_agent.mcp.background_wake import mcp_wake_heading, mcp_wake_summary_text
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

    if isinstance(payload, PromptMessageExtended):
        heading = mcp_wake_heading(payload)
        if heading:
            return _one_line(heading), mcp_wake_summary_text(payload, strip_envelopes=True)
        return "MCP wake", payload.all_text().strip()
    return "MCP wake", payload.strip() if isinstance(payload, str) else ""


def queue_source_label(message: QueuedInputMessage) -> str:
    if message.source == "mcp_wake":
        return f"MCP {_one_line(message.sender)}" if message.sender else "MCP wake"
    if message.source == "hc_peer":
        return _one_line(message.sender or "") or "hc"
    if message.source == "hc_notice":
        return "hc"
    return "you"


def queue_display_body(message: QueuedInputMessage) -> str:
    """Return the display body without touching the queued text or payload."""
    if message.source in ("hc_peer", "hc_notice"):
        return unwrap_hc_message(message.text)
    return compact_file_tokens_for_display(message.text)


def queue_preview(message: QueuedInputMessage) -> str:
    """Sanitized single-line preview, including the source or peer sender."""
    label = queue_source_label(message)
    body = _one_line(queue_display_body(message))
    return f"{label}: {body}" if body else label


def queue_rail_previews(queued: Sequence[QueuedInputMessage]) -> tuple[str, ...]:
    previews = tuple(queue_preview(message) for message in queued[:2])
    if len(queued) > 2:
        return (*previews, f"+{len(queued) - 2} more queued")
    return previews
