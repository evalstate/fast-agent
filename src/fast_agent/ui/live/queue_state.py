"""Shared delivery and editing rules for the live input queue."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fast_agent.ui.live.model import QueuedInputMessage, SteeringChoice


def busy_input_hint(*, choice: SteeringChoice | None, ascii_mode: bool) -> str:
    hint = f"type to {choice or 'queue'}" + ("..." if ascii_mode else "…")
    if choice is None:
        return hint
    alternate = "queue" if choice == "steer" else "steer"
    return hint + ("  " if ascii_mode else " · ") + f"Alt+S to {alternate}"


def is_plain_steer(text: str) -> bool:
    from fast_agent.ui.prompt.pasted_paths import pasted_image_paths

    stripped = text.strip()
    return bool(stripped) and not (
        stripped.startswith(("/", "!", "@", "#"))
        or stripped.casefold() in {"stop", "exit"}
        or any(word.startswith("^") for word in text.split())
        or pasted_image_paths(text)
    )


def is_editable_queued_input(message: QueuedInputMessage) -> bool:
    """Only plain user drafts can be dropped or loaded into the composer."""
    return message.source == "user" and message.payload is None and not message.steer_pending


def pop_queued_delivery(queued: list[QueuedInputMessage]) -> Any:
    """Take one FIFO delivery, coalescing only adjacent text-only Herdr notices."""
    if not queued or queued[0].steer_pending:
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
