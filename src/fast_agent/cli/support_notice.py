"""A one-time, local-only support link for returning interactive users."""

from __future__ import annotations

import json
from contextvars import ContextVar
from typing import TYPE_CHECKING

from fast_agent.cli.update_check import is_newer_version, is_prerelease_or_dev
from fast_agent.utils.versions import release_tuple

if TYPE_CHECKING:
    from pathlib import Path

# Only CLI sessions that reach Live count, not failed launches or UI redraws.
support_notice_home: ContextVar[Path | None] = ContextVar("support_notice_home", default=None)


def record_live_start(version: str, *, update_available: bool) -> bool:
    """Offer once on the third start after an observed upgrade, deferring to release news."""
    home = support_notice_home.get()
    if home is None or is_prerelease_or_dev(version) or not release_tuple(version):
        return False

    from filelock import FileLock

    from fast_agent.session.atomic_io import atomic_write_json

    path = home / "state" / "support-notice.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Concurrent terminals must not both show the link. Never wait for another launch.
        with FileLock(path.with_suffix(".lock"), timeout=0):
            if not path.exists():
                atomic_write_json(path, {"version": version, "starts": 0})
                return False

            state = json.loads(path.read_bytes())
            match state:
                case {"version": str(previous), "starts": int(starts)} if 0 <= starts < 3:
                    pass
                case _:
                    return False

            if is_newer_version(version, previous):
                starts = 1
            elif version == previous and starts:
                if starts == 2 and update_available:
                    return False
                starts += 1
            else:
                # Repeated starts on the original install and downgrades don't qualify.
                return False

            shown = starts == 3
            atomic_write_json(
                path, {"shown": True} if shown else {"version": version, "starts": starts}
            )
            return shown
    except (OSError, ValueError):
        # Unavailable, busy or malformed state must never interrupt startup.
        return False
