"""One-off, non-destructive migration of a local legacy store."""

from __future__ import annotations

import os
import stat
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fast_agent.session.locking import (
    SessionBusyError,
    SessionCheckpointBusyError,
    session_busy_reason,
)

from . import wire
from .migrate import MigrationDetails, MigrationSkipped, ReceiptError, import_checkpoint

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class MigrationResult:
    session_id: str
    skipped: str | None = None
    children: int = 0


def nested_summary(children: int) -> str:
    if not children:
        return ""
    noun = "session" if children == 1 else "sessions"
    return f", including {children} nested {noun}"


@contextmanager
def _scan(root: Path, *, apply: bool) -> Generator[list[str]]:
    if sys.platform == "win32":
        from . import _windows_legacy

        with _windows_legacy.scan(root, apply=apply) as names:
            yield names
        return
    import fcntl

    folder = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if apply:
            # Serialize migrations, not ordinary v8 use. A second scan must
            # never preflight before our receipt, then publish after deletion.
            try:
                fcntl.flock(folder, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("another migration is in progress") from exc
        yield os.listdir(folder)
    finally:
        os.close(folder)


async def migrate_sessions(
    home: Path, *, workspace: Path, apply: bool = False
) -> AsyncGenerator[MigrationResult]:
    """Preflight or copy one top-level checkpoint at a time, never following links."""
    if os.name != "posix" and sys.platform != "win32":
        raise NotImplementedError("session migration requires local journal storage")
    home = home.expanduser().resolve()
    root = home / "sessions"
    try:
        source = root.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(source.st_mode):
        raise ValueError("unsafe legacy sessions directory")
    with _scan(root, apply=apply) as names:
        for name in sorted(names):
            if name.startswith("."):
                continue
            try:
                wire.SESSION_ID.validate_python(name, strict=True)
                if sys.platform == "win32":
                    from . import _windows

                    _windows.validate_id(name)
                if name.casefold() in ("latest", "sessions-v9"):
                    raise ValueError("reserved selector")
            except ValueError:
                yield MigrationResult(name, "unsafe or unsupported ID")
                continue
            try:
                details = MigrationDetails()
                await import_checkpoint(
                    home,
                    name,
                    workspace=workspace,
                    migration="apply" if apply else "preview",
                    migration_details=details,
                )
            except MigrationSkipped as exc:
                yield MigrationResult(name, str(exc))
            except FileExistsError:
                yield MigrationResult(name, "v9 ID already exists")
            except (SessionBusyError, SessionCheckpointBusyError) as exc:
                yield MigrationResult(name, session_busy_reason(exc, root_id=name))
            except ReceiptError as exc:
                raise ValueError(f"{name}: {exc}") from exc
            except Exception as exc:
                # No payloads, paths or provider details. A publication error
                # can be ambiguous: stop rather than reporting a safe skip.
                raise ValueError(
                    f"Migration stopped at {name}: storage failure ({type(exc).__name__}); "
                    "check the v9 store before retrying"
                ) from exc
            else:
                yield MigrationResult(name, children=details.children)
