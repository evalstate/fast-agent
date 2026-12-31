"""Crash-safe atomic file I/O primitives for persisted sessions (INV-5)."""

from __future__ import annotations

import json
import logging
import os
import secrets
import stat
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import threading
    from collections.abc import Generator


def _apply_mode_open_fd(fd: int, mode: int) -> bool:
    """Apply file permissions via fchmod when supported by the platform."""
    fchmod = getattr(os, "fchmod", None)
    if fchmod is not None:
        fchmod(fd, mode)
        return True
    return False


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    mode: int = 0o600,
    cancelled: threading.Event | None = None,
) -> None:
    """Atomically write bytes to ``path`` with ``mode`` and ``os.fsync`` before ``os.replace``."""
    if cancelled is not None and cancelled.is_set():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            delete=False,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        ) as handle:
            tmp_path = Path(handle.name)
            applied = _apply_mode_open_fd(handle.fileno(), mode)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if not applied:
            os.chmod(tmp_path, mode)
        if cancelled is not None and cancelled.is_set():
            return
        os.replace(tmp_path, path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)


def atomic_write_json(
    path: Path,
    payload: object,
    *,
    indent: int | None = 2,
    mode: int = 0o600,
) -> None:
    """Serialize ``payload`` as UTF-8 JSON and atomically write it to ``path``."""
    data = json.dumps(payload, indent=indent).encode("utf-8")
    atomic_write_bytes(path, data, mode=mode)


def atomic_stage_bytes(
    staging_dir: Path,
    prefix: str,
    data: bytes,
    *,
    suffix: str = ".tmp",
    mode: int = 0o600,
    cancelled: threading.Event | None = None,
) -> Path | None:
    """Write and ``fsync`` bytes into a staging file, honoring ``cancelled``."""
    if cancelled is not None and cancelled.is_set():
        return None
    staging_dir.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    committed = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            delete=False,
            dir=staging_dir,
            prefix=f".{prefix}.",
            suffix=suffix,
        ) as handle:
            tmp_path = Path(handle.name)
            applied = _apply_mode_open_fd(handle.fileno(), mode)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if not applied:
            os.chmod(tmp_path, mode)
        if cancelled is not None and cancelled.is_set():
            return None
        committed = True
        return tmp_path
    finally:
        if tmp_path is not None and not committed:
            tmp_path.unlink(missing_ok=True)


def _backup_file(path: Path) -> Path | None:
    """Keep the current inode available without moving it away from lock-free readers."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(mode):
        raise ValueError(f"Checkpoint destination is not a regular file: {path}")
    backup = path.with_name(f".{secrets.token_hex(12)}.tmp")
    try:
        os.link(path, backup)
    except OSError:
        # Filesystems without hard links still need a complete, private before-image.
        copy = atomic_stage_bytes(path.parent, "checkpoint", path.read_bytes())
        assert copy is not None  # No cancellation token.
        return copy
    return backup


@contextmanager
def checkpoint_file(
    path: Path, staged: Path | None, *, previous: Path | None = None
) -> Generator[None, None, None]:
    """Publish a staged file (or remove it) until the enclosing snapshot commit succeeds.

    Caller holds the checkpoint lock. Undo exceptions, not process death: each replace
    is atomic, but lock-free readers do not get a transaction across multiple files.
    """
    backup = _backup_file(path)
    try:
        with ExitStack() as rotation:
            if previous is not None and backup is not None:
                # Rotate before replacing current. Reuse the rotated file for rollback;
                # the nested scope also restores the *older* previous on failure.
                rotation.enter_context(checkpoint_file(previous, backup))
                restore = previous
            else:
                restore = backup

            if staged is None:
                path.unlink(missing_ok=True)
            else:
                os.replace(staged, path)
            try:
                yield
            except BaseException as error:
                try:
                    if restore is None:
                        path.unlink(missing_ok=True)
                    else:
                        os.replace(restore, path)
                except OSError as exc:
                    # Keep the last good version for recovery if the disk is still failing.
                    rotation.close()
                    if restore == backup:
                        backup = None
                    error.add_note(f"Could not restore {path} from {restore}: {exc}")
                raise
    finally:
        if backup is not None:
            # A rename between links to the same inode can leave the source in place.
            try:
                backup.unlink(missing_ok=True)
            except OSError:
                # Cleanup must not turn a successful snapshot commit into a failed save.
                logging.getLogger(__name__).warning("Could not remove checkpoint backup %s", backup)


def rotate_and_replace_history(
    *,
    current_path: Path,
    previous_path: Path,
    staged_path: Path,
) -> None:
    """Non-destructively rotate ``current_path`` to ``previous_path`` before replacing it."""
    current_path.parent.mkdir(parents=True, exist_ok=True)
    previous_path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint_file(current_path, staged_path, previous=previous_path):
        pass


__all__ = [
    "atomic_stage_bytes",
    "atomic_write_bytes",
    "atomic_write_json",
    "checkpoint_file",
    "rotate_and_replace_history",
]
