"""One store selection for a manager's entire lifetime. Never probe another format."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from pathlib import Path

type SessionVersion = Literal[8, 9]


def session_version(value: SessionVersion | None = None) -> SessionVersion:
    """v9 requires private local POSIX directories and OS advisory locks."""
    if value is None:
        raw = os.environ.get("FAST_AGENT_SESSION_FORMAT", "").strip()
        if not raw:
            return 9 if os.name == "posix" else 8
        if raw not in ("8", "9"):
            raise ValueError("FAST_AGENT_SESSION_FORMAT must be 8 or 9")
        value = 8 if raw == "8" else 9
    if value not in (8, 9):
        raise ValueError("expected session format 8 or 9")
    if value == 9 and os.name != "posix":
        raise NotImplementedError("session journal requires local POSIX storage")
    return value


def session_root(home: Path, version: SessionVersion) -> Path:
    return home / ("sessions-v9" if version == 9 else "sessions")


def is_journal(path: Path) -> bool:
    """Classify a session directory structurally, not by trying parsers in turn."""
    while path.parent.name == "children":
        path = path.parent.parent
    return path.parent.name == "sessions-v9"


def in_journal_store(path: Path) -> bool:
    return "sessions-v9" in path.resolve().parts
