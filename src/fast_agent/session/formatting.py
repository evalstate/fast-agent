"""Shared session list formatting helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

from fast_agent.session.session_manager import (
    display_session_name,
    is_session_pinned,
    session_metadata_title,
)
from fast_agent.session.snapshot import SessionSnapshot, StoredSession
from fast_agent.utils.count_display import format_count

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .session_manager import Session

type SessionDisplayTarget = StoredSession | Session | SessionSnapshot


class SessionListMode(StrEnum):
    COMPACT = "compact"
    VERBOSE = "verbose"


def _snapshot_of(target: SessionDisplayTarget) -> SessionSnapshot:
    if isinstance(target, SessionSnapshot):
        return target
    return target.snapshot


def _metadata_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split())
    return normalized or None


def extract_session_title(
    target: Mapping[str, object] | SessionDisplayTarget | None,
) -> str | None:
    """Extract a display-friendly session title from a snapshot, session, or metadata mapping."""
    if target is None:
        return None
    if isinstance(target, Mapping):
        return session_metadata_title(target)
    return _snapshot_of(target).display_title


def format_session_reference(target: SessionDisplayTarget) -> str:
    """Return a compact session ID with its title when available."""
    snapshot = _snapshot_of(target)
    display_name = display_session_name(snapshot.session_id, session_format=snapshot.schema_version)
    title = snapshot.display_title
    return f"{display_name} · {title}" if title else display_name


def session_display_names(sessions: Iterable[SessionDisplayTarget]) -> dict[str, str]:
    """Show full IDs when another row would have the same short label."""
    labels = {
        snapshot.session_id: display_session_name(
            snapshot.session_id, session_format=snapshot.schema_version
        )
        for snapshot in map(_snapshot_of, sessions)
    }
    counts = Counter(labels.values())
    return {sid: label if counts[label] == 1 else sid for sid, label in labels.items()}


def _history_agent_names(snapshot: SessionSnapshot) -> list[str]:
    names = [
        normalized
        for agent_name, agent_snap in snapshot.continuation.agents.items()
        if (agent_snap.journal or agent_snap.history_file)
        and (normalized := _metadata_text(agent_name)) is not None
    ]
    return sorted(names)


def _history_count(snapshot: SessionSnapshot) -> int:
    return len(snapshot.history_files) + sum(
        agent.journal for agent in snapshot.continuation.agents.values()
    )


@dataclass(slots=True)
class SessionEntrySummary:
    index: int
    display_name: str
    is_current: bool
    is_pinned: bool
    timestamp: str
    agent_count: int | None = None
    agent_label: str | None = None
    summary: str | None = None
    is_empty: bool = False


def format_session_agent_label(entry: SessionEntrySummary) -> str | None:
    if not entry.agent_count or not entry.agent_label:
        return None
    return f"{format_count(entry.agent_count, 'agent')}: {entry.agent_label}"


def build_session_entry_summaries(
    sessions: Iterable[SessionDisplayTarget],
    current_session_name: str | None,
    *,
    summary_limit: int | None = 30,
) -> list[SessionEntrySummary]:
    session_list = list(sessions)
    if not session_list:
        return []

    labels = session_display_names(session_list)
    entries: list[SessionEntrySummary] = []
    for index, target in enumerate(session_list, 1):
        snapshot = _snapshot_of(target)
        is_current = current_session_name == snapshot.session_id if current_session_name else False
        display_name = labels[snapshot.session_id]
        timestamp = snapshot.last_activity.astimezone().strftime("%b %d %H:%M")
        pinned = is_session_pinned(snapshot)

        is_empty = not _history_count(snapshot)
        summary_text = snapshot.display_title
        if not summary_text:
            summary_value = None
        elif summary_limit is None:
            summary_value = summary_text
        else:
            summary_value = summary_text[:summary_limit]

        agent_count = None
        agent_label = None
        agent_names = _history_agent_names(snapshot)
        if len(agent_names) > 1:
            display_names = agent_names
            if len(agent_names) > 3:
                display_names = [*agent_names[:3], f"+{len(agent_names) - 3}"]
            agent_count = len(agent_names)
            agent_label = ", ".join(display_names)

        entries.append(
            SessionEntrySummary(
                index=index,
                display_name=display_name,
                is_current=is_current,
                is_pinned=pinned,
                is_empty=is_empty,
                timestamp=timestamp,
                agent_count=agent_count,
                agent_label=agent_label,
                summary=summary_value,
            )
        )

    return entries


def format_session_entries(
    sessions: Iterable[SessionDisplayTarget],
    current_session_name: str | None,
    *,
    mode: SessionListMode | Literal["compact", "verbose"],
) -> list[str]:
    """Format session entries for display in CLI or ACP outputs."""
    list_mode = SessionListMode(mode)
    session_list = list(sessions)
    if not session_list:
        return []

    max_index_width = len(str(len(session_list)))
    lines: list[str] = []

    if list_mode is SessionListMode.COMPACT:
        for entry in build_session_entry_summaries(
            session_list,
            current_session_name,
            summary_limit=30,
        ):
            index_str = f"{entry.index}.".rjust(max_index_width + 1)
            separator = " ▶ " if entry.is_current else " - "
            line = f"{index_str} {entry.display_name}{separator}{entry.timestamp}"
            if entry.is_pinned:
                line = f"{line} - pin"
            if entry.is_empty:
                line = f"{line} - empty"
            agent_label = format_session_agent_label(entry)
            if agent_label:
                line = f"{line} - {agent_label}"
            if entry.summary:
                line = f"{line} - {entry.summary}"
            lines.append(line)
        return lines

    if list_mode is not SessionListMode.VERBOSE:
        raise ValueError(f"Unsupported session list mode: {list_mode}")

    labels = session_display_names(session_list)
    for index, target in enumerate(session_list, 1):
        snapshot = _snapshot_of(target)
        is_current = current_session_name == snapshot.session_id if current_session_name else False
        index_str = f"{index}.".rjust(max_index_width + 1)

        display_name = labels[snapshot.session_id]

        current_marker = " 🟢" if is_current else ""
        pin_marker = " 📌" if is_session_pinned(snapshot) else ""
        created = snapshot.created_at.astimezone().strftime("%Y-%m-%d %H:%M")
        last_activity = snapshot.last_activity.astimezone().strftime("%Y-%m-%d %H:%M")
        history_count = _history_count(snapshot)
        lines.append(f"  {index_str} {display_name}{current_marker}{pin_marker}")
        lines.append(
            f"     Created: {created} | Last: {last_activity} | Histories: {history_count}"
        )

    return lines


def format_history_summary(summary: "Mapping[str, int]") -> str:
    """Format a history summary for display."""
    if not summary:
        return ""
    return ", ".join(
        f"{agent} ({format_count(count, 'message')})" for agent, count in sorted(summary.items())
    )
