"""Session summary helpers for ACP and CLI rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fast_agent.commands.session_export_help import SESSION_EXPORT_USAGE
from fast_agent.session import (
    SessionEntrySummary,
    apply_session_window,
    build_session_entry_summaries,
    format_session_entries,
    get_session_manager,
)

if TYPE_CHECKING:
    from fast_agent.session import SessionManager


@dataclass(slots=True)
class SessionListSummary:
    entries: list[str]
    usage: str
    entry_summaries: list[SessionEntrySummary]


DEFAULT_SESSION_USAGE = "Usage: /session resume <id|number>"
FULL_SESSION_USAGE = (
    "Usage: /session list | /session new [title] | /session resume [id|number] | "
    "/session title <text> | /session fork [title] | /session delete <id|number|all> | "
    f"/session pin <title> | /session unpin | {SESSION_EXPORT_USAGE}"
)


def build_session_list_summary(
    *,
    manager: "SessionManager | None" = None,
    show_help: bool = False,
    current_session_id: str | None = None,
) -> SessionListSummary:
    manager = manager or get_session_manager()
    sessions = apply_session_window(manager.list_sessions(include_empty=False))

    if current_session_id is not None:
        current_name: str | None = current_session_id
    else:
        current = manager.current_session
        current_name = current.session_id if current else None
    entries = format_session_entries(
        sessions,
        current_name,
        mode="compact",
    )
    entry_summaries = build_session_entry_summaries(
        sessions,
        current_name,
        summary_limit=None,
    )
    usage = FULL_SESSION_USAGE if show_help else DEFAULT_SESSION_USAGE
    return SessionListSummary(
        entries=entries,
        usage=usage,
        entry_summaries=entry_summaries,
    )
