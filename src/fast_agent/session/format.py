"""The session runtime has one authoritative store. Older files are import inputs."""

from __future__ import annotations

import os
import warnings
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from pathlib import Path

type SessionVersion = Literal[9]


def session_version() -> SessionVersion:
    """Warn users with old launch scripts without starting a legacy writer."""
    if os.name not in ("posix", "nt"):
        raise NotImplementedError("Session journals require local POSIX or Windows storage.")
    if os.environ.get("FAST_AGENT_SESSION_FORMAT", "").strip() not in ("", "9"):
        warnings.warn(
            "FAST_AGENT_SESSION_FORMAT no longer selects a store. Sessions now use v9. "
            "Remove the setting and use --resume or fast-agent session migrate to copy older sessions.",
            FutureWarning,
            stacklevel=2,
        )
    return 9


def session_root(home: Path) -> Path:
    return home / "sessions-v9"


def is_journal(path: Path) -> bool:
    """Classify a session directory structurally, not by trying parsers in turn."""
    while path.parent.name == "children":
        path = path.parent.parent
    return path.parent.name == "sessions-v9"


def in_journal_store(path: Path) -> bool:
    return "sessions-v9" in path.resolve().parts
