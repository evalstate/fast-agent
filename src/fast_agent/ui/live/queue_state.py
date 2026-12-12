"""Shared delivery and editing rules for the live input queue."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fast_agent.ui.live.model import QueuedInputMessage


def is_editable_queued_input(message: QueuedInputMessage) -> bool:
    """Only plain user drafts can be dropped or loaded into the composer."""
    return message.source == "user" and message.payload is None


def pop_queued_delivery(queued: list[QueuedInputMessage]) -> Any:
    """Take one FIFO delivery, coalescing only adjacent text-only Herdr notices."""
    if not queued:
        return None
    first = queued.pop(0)
    if first.payload is not None:
        return first.payload
    if first.source != "hc_notice":
        return first.text
    notices = [first.text]
    while queued and queued[0].source == "hc_notice" and queued[0].payload is None:
        notices.append(queued.pop(0).text)
    return "\n".join(notices)
