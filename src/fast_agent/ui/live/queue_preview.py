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


def wake_display(payload: object) -> tuple[str, str, str | None]:
    """Return the heading, full body and optional compact body for both live views."""
    from fast_agent.constants import MCP_EVENTS_BLOCK_META
    from fast_agent.mcp.background_wake import mcp_wake_heading, mcp_wake_summary_text
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

    if isinstance(payload, PromptMessageExtended):
        heading = mcp_wake_heading(payload)
        if heading:
            body = mcp_wake_summary_text(payload, strip_envelopes=True)
            compact = None
            if any(MCP_EVENTS_BLOCK_META in (block.meta or {}) for block in payload.content):
                compact = mcp_wake_summary_text(payload, strip_envelopes=True, compact_events=True)
            return _one_line(heading), body, compact
        return "MCP wake", payload.all_text().strip(), None
    return "MCP wake", payload.strip() if isinstance(payload, str) else "", None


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


def queue_preview(message: QueuedInputMessage, *, detail: bool = False) -> str:
    """Sanitized single-line preview, including the source or peer sender."""
    label = queue_source_label(message)
    body = _one_line(
        message.compact_text
        if not detail and message.compact_text is not None
        else queue_display_body(message)
    )
    return f"{label}: {body}" if body else label


def queue_rail_previews(
    queued: Sequence[QueuedInputMessage], *, detail: bool = False
) -> tuple[str, ...]:
    previews = tuple(queue_preview(message, detail=detail) for message in queued[:2])
    if len(queued) > 2:
        return (*previews, f"+{len(queued) - 2} more queued")
    return previews
