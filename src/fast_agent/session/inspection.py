"""Read-only session inspection for plugins. Never activate a session or run helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .format import is_journal
from .journal import application, catalog, retention

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

    from .journal.local import Snapshot
    from .snapshot import SessionSnapshot


@dataclass(frozen=True, slots=True)
class SessionInspection:
    """Metadata and selected agent histories pinned to the same publication."""

    snapshot: SessionSnapshot = field(repr=False)
    _journal: Snapshot = field(repr=False)

    @property
    def version(self) -> int:
        return self._journal.manifest.version

    @property
    def instance(self) -> str:
        return self._journal.manifest.instance

    @property
    def agent_names(self) -> tuple[str, ...]:
        """Agents with saved roots, excluding configuration-only entries."""
        return tuple(self._journal.view.agents)

    def messages(self, name: str) -> list[PromptMessageExtended]:
        """Selected context only, not displaced branches or a complete spend ledger."""
        if name not in self._journal.view.agents:
            raise ValueError("agent has no saved history")
        return catalog.Pinned(self._journal, name).messages()


def inspect_session(directory: Path, *, workspace: Path | None = None) -> SessionInspection:
    """Read a v9 session without a writer lease or any v8 fallback.

    Pass the canonical session directory, not session.json. Supply the workspace
    when the caller knows it. A later retention cut or replacement invalidates
    message reads; refresh the inspection rather than mixing generations.
    """
    if os.name not in ("posix", "nt"):
        raise NotImplementedError("session journal requires local POSIX or Windows storage")
    if not is_journal(directory):
        raise ValueError("expected a session journal directory")
    with retention.reading(directory):
        journal = application.read_snapshot(directory, workspace=workspace)
        return SessionInspection(application.profile(journal), journal)
