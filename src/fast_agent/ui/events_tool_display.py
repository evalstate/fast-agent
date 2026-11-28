"""User-facing activity summaries for the built-in events tool."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fast_agent.ui.tool_result_preview import single_line_label
from fast_agent.utils.count_display import format_count

if TYPE_CHECKING:
    from mcp_types import CallToolResult

_MAX_ROWS = 3


@dataclass(frozen=True, slots=True)
class EventsActivity:
    summary: str
    details: tuple[str, ...] = ()


def _label(record: Mapping[str, object], key: str) -> str:
    value = record.get(key)
    return single_line_label(value) if isinstance(value, str) else ""


def _target(record: Mapping[str, object]) -> str:
    server, name = _label(record, "server"), _label(record, "name")
    return f"{server}/{name}" if server and name else ""


def events_pending(arguments: Mapping[str, object]) -> str:
    match arguments.get("action"):
        case "list":
            server = _label(arguments, "server")
            return f"Finding events on {server}…" if server else "Finding events…"
        case "status":
            return "Checking subscriptions…"
        case "subscribe":
            target = _target(arguments)
            return f"Subscribing to {target}…" if target else "Subscribing…"
        case "unsubscribe":
            subscription_id = _label(arguments, "id")
            return f"Unsubscribing {subscription_id}…" if subscription_id else "Unsubscribing…"
        case _:
            return "Running…"


def _string_list(value: object) -> str:
    if not isinstance(value, list):
        return ""
    return ", ".join(
        label for item in value if isinstance(item, str) and (label := single_line_label(item))
    )


def _descriptor(record: Mapping[str, object]) -> str:
    target = _target(record)
    if not target:
        return ""
    if delivery := _string_list(record.get("delivery")):
        target += f" ({delivery})"
    if required := _string_list(record.get("required_arguments")):
        target += f" · requires {required}"
    return target


def _subscription(record: Mapping[str, object]) -> str:
    return " · ".join(
        label
        for label in (_target(record), _label(record, "status"), _label(record, "id"))
        if label
    )


def preview_events_result(result: CallToolResult) -> EventsActivity | None:
    """Summarize the harness events tool's structured success payload."""
    data = result.structured_content
    if result.is_error or data is None:
        return None
    for key, noun, labeler in (
        ("events", "event", _descriptor),
        ("subscriptions", "subscription", _subscription),
    ):
        if isinstance(rows := data.get(key), list):
            details = [
                label
                for row in rows[:_MAX_ROWS]
                if isinstance(row, Mapping) and (label := labeler(row))
            ]
            if remaining := len(rows) - len(details):
                details.append(f"+{remaining:,} more")
            count = format_count(len(rows), noun)
            if key == "events":
                return EventsActivity(f"Found {count}", tuple(details))
            paused = " · wake paused" if data.get("wake_paused") is True else ""
            return EventsActivity(count + paused, tuple(details))

    if not (subscription_id := _label(data, "id")):
        return None
    if data.get("unsubscribed") is True:
        return EventsActivity(f"Unsubscribed {subscription_id}")
    target, status = _target(data), _label(data, "status")
    if not (target and status):
        return None
    detail = [subscription_id]
    if status != "active":
        detail.append(status)
    if data.get("wake") is True:
        detail.append("wakes on arrival")
    elif data.get("wake") is False:
        detail.append("no wake")
    if data.get("once") is True:
        detail.append("once")
    if every := _label(data, "every"):
        detail.append(f"minimum poll interval: {every}")
    return EventsActivity(f"Subscribed to {target}", (" · ".join(detail),))
