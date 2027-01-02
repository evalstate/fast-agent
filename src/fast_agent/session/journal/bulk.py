"""One-off, non-destructive migration of a local legacy store."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fast_agent.session.locking import SessionBusyError, SessionCheckpointBusyError

from . import wire
from .migrate import MigrationSkipped, ReceiptError, import_checkpoint

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class MigrationResult:
    session_id: str
    skipped: str | None = None


async def migrate_sessions(
    home: Path, *, workspace: Path, apply: bool = False
) -> AsyncGenerator[MigrationResult]:
    """Preflight or copy one top-level checkpoint at a time, never following links."""
    if os.name != "posix":
        raise NotImplementedError("session migration requires local POSIX storage")
    import fcntl

    home = home.expanduser().resolve()
    root = home / "sessions"
    try:
        source = root.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(source.st_mode):
        raise ValueError("unsafe legacy sessions directory")
    folder = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if apply:
            # Serialize migrations, not ordinary v8 use. A second scan must
            # never preflight before our receipt, then publish after deletion.
            try:
                fcntl.flock(folder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("another migration is in progress") from exc
        for name in sorted(os.listdir(folder)):
            if name.startswith("."):
                continue
            try:
                wire.SESSION_ID.validate_python(name, strict=True)
                if name.casefold() == "latest":
                    raise ValueError("reserved selector")
            except ValueError:
                yield MigrationResult(name, "unsafe or unsupported ID")
                continue
            try:
                await import_checkpoint(
                    home, name, workspace=workspace, migration="apply" if apply else "preview"
                )
            except MigrationSkipped as exc:
                yield MigrationResult(name, str(exc))
            except FileExistsError:
                yield MigrationResult(name, "v9 ID already exists")
            except (SessionBusyError, SessionCheckpointBusyError):
                yield MigrationResult(name, "busy; close the session and retry")
            except ReceiptError as exc:
                raise ValueError(f"{name}: {exc}; check before deleting the v9 copy") from exc
            except Exception as exc:
                # No payloads, paths or provider details. A publication error
                # can be ambiguous: stop rather than reporting a safe skip.
                raise ValueError(
                    f"Migration stopped at {name}: storage failure ({type(exc).__name__}); "
                    "check the v9 store before retrying"
                ) from exc
            else:
                yield MigrationResult(name)
    finally:
        os.close(folder)
