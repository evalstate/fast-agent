"""Single-checkpoint upgrade after an ordinary CLI resume misses the journal store."""

from __future__ import annotations

import asyncio
import os
import stat
from typing import TYPE_CHECKING

from fast_agent.session.format import session_root
from fast_agent.session.locking import SessionBusyError, SessionCheckpointBusyError
from fast_agent.session.session_manager import (
    display_session_name,
    journal_id_matches,
    journal_selector_prefix,
)

from .bulk import _scan
from .legacy import _checkpoint
from .migrate import (
    MigrationCompleted,
    MigrationSkipped,
    ReceiptError,
    _check_destination,
    _present,
    import_checkpoint,
    matches_workspace,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime
    from pathlib import Path

    from .wire import Manifest


class LegacyUpgradeError(ValueError):
    """An upgrade could not safely select or copy a checkpoint."""


def _latest_id(root: Path, names: list[str], *, workspace: Path) -> str | None:
    activity: dict[str, datetime] = {}
    for name in names:
        directory = root / name
        try:
            with _checkpoint(directory) as source:
                saved = source.snapshot
                if saved.session_id != name:
                    raise ValueError("snapshot ID does not match directory")
                if saved.execution.child_link or not saved.execution.resumable:
                    continue
                if not matches_workspace(saved.continuation.cwd, workspace):
                    continue
                # Ignore an empty placeholder, not a multi-agent or parent
                # checkpoint whose data may need an explicit import.
                if (
                    not saved.history_files
                    and len(saved.continuation.agents) <= 1
                    and not _present(directory / "children")
                ):
                    continue
                activity[name] = saved.last_activity
        except (OSError, ValueError) as exc:
            # Without a timestamp we cannot know which session was latest.
            raise LegacyUpgradeError(
                "cannot determine the latest legacy session; specify its full ID"
            ) from exc

    store = session_root(root.parent)
    latest = None
    for name in sorted(activity, key=activity.__getitem__, reverse=True):
        if latest is not None and activity[name] < activity[latest]:
            break
        try:
            _check_destination(store / name)
        except MigrationCompleted:
            continue
        except MigrationSkipped:
            # A destination collision is not permission to choose an older
            # conversation. The locked import will report the conflict.
            pass
        if latest is not None:
            raise LegacyUpgradeError("multiple latest legacy sessions; specify the full ID")
        latest = name
    return latest


def _named_id(names: list[str], selector: str) -> str | None:
    if selector in names:
        return selector
    candidates = [
        name for name in names if display_session_name(name, session_format=8) == selector
    ]
    if len(candidates) > 1:
        raise LegacyUpgradeError("ambiguous legacy session label; specify the full ID")
    return candidates[0] if candidates else None


def _reject_journal_collision(home: Path, selector: str) -> None:
    # Journal discovery can omit names for corrupt, foreign or ambiguous
    # journals. None of those is permission to reinterpret a selector.
    try:
        names = os.listdir(session_root(home))
    except FileNotFoundError:
        return
    prefix = journal_selector_prefix(selector)
    for name in names:
        if (
            name == selector
            or (os.name == "nt" and name.casefold() == selector.casefold())
            or display_session_name(name) == selector
            or (prefix and journal_id_matches(name, prefix))
        ):
            raise LegacyUpgradeError(
                "selector conflicts with the v9 store; check the journal or specify its full ID"
            )


async def upgrade_legacy_session(
    home: Path,
    selector: str | None,
    *,
    workspace: Path,
    accepts_id: Callable[[str], bool],
) -> Manifest | None:
    """Copy at most one legacy checkpoint. None as a selector means latest.

    Call only for an unpinned journal miss. Use the returned manifest instance
    for the subsequent journal open rather than running selector discovery again.
    """
    if selector is not None and not accepts_id(selector):
        return None
    try:
        home = home.resolve()
        root = home / "sessions"
        try:
            source = root.lstat()
        except FileNotFoundError:
            return None
        if os.name == "nt":
            from . import _windows

            _windows.prepare(home, create=False)
        if not stat.S_ISDIR(source.st_mode):
            raise LegacyUpgradeError("unsafe legacy sessions directory")
        with _scan(root, apply=True) as entries:
            names = [name for name in entries if not name.startswith(".")]
            if selector is None:
                session_id = await asyncio.to_thread(
                    _latest_id, root, names, workspace=workspace.resolve(strict=True)
                )
            else:
                _reject_journal_collision(home, selector)
                session_id = _named_id(names, selector)
            if session_id is None:
                return None
            if session_id.casefold() == "latest" or not accepts_id(session_id):
                raise LegacyUpgradeError("unsafe or unsupported legacy session ID")
            return await import_checkpoint(
                home,
                session_id,
                workspace=workspace,
                migration="apply",
                require_recorded_workspace=selector is None,
            )
    except LegacyUpgradeError:
        raise
    except MigrationSkipped as exc:
        raise LegacyUpgradeError(str(exc)) from exc
    except (SessionBusyError, SessionCheckpointBusyError) as exc:
        raise LegacyUpgradeError("busy; close the session and retry") from exc
    except FileExistsError as exc:
        raise LegacyUpgradeError("v9 ID already exists") from exc
    except ReceiptError as exc:
        raise LegacyUpgradeError(f"{exc}; check before deleting the v9 copy") from exc
    except Exception as exc:
        if str(exc) == "another migration is in progress":
            raise LegacyUpgradeError(
                "another migration is in progress; retry once it finishes"
            ) from exc
        raise LegacyUpgradeError("storage failure; check the v9 store before retrying") from exc
