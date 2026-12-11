"""Process-safe persisted session locks."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import socket
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, cast

from filelock import FileLock, Timeout

from fast_agent.session.atomic_io import atomic_write_json

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from collections.abc import Generator


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class SessionOwner:
    host: str
    pid: int
    started_at: str
    acquired_at: str
    token: str
    surface: str | None = None

    @classmethod
    def from_dict(cls, payload: object) -> SessionOwner | None:
        if not isinstance(payload, dict):
            return None
        data = cast("dict[str, object]", payload)
        host = data.get("host")
        pid = data.get("pid")
        started_at = data.get("started_at")
        acquired_at = data.get("acquired_at")
        token = data.get("token")
        surface = data.get("surface")
        if (
            not isinstance(host, str)
            or not isinstance(pid, int)
            or isinstance(pid, bool)
            or not isinstance(started_at, str)
            or not isinstance(acquired_at, str)
            or not isinstance(token, str)
            or (surface is not None and not isinstance(surface, str))
        ):
            return None
        return cls(
            host=host,
            pid=pid,
            started_at=started_at,
            acquired_at=acquired_at,
            token=token,
            surface=surface,
        )

    def describe(self) -> str:
        surface = f", surface {self.surface}" if self.surface else ""
        return f"host {self.host}, pid {self.pid}{surface}, acquired {self.acquired_at}"


class SessionBusyError(RuntimeError):
    """Raised when a persisted session already has an exclusive owner."""

    def __init__(self, session_id: str, owner: SessionOwner | None) -> None:
        self.session_id = session_id
        self.owner = owner
        owner_text = owner.describe() if owner is not None else "owner details unavailable"
        super().__init__(
            f"Session '{session_id}' is active ({owner_text}). Wait for or close that process, "
            f"or fork its latest committed checkpoint with "
            f"'fast-agent session fork {session_id}'."
        )


class SessionCheckpointBusyError(RuntimeError):
    """Raised when a committed session checkpoint cannot be locked."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        super().__init__(
            f"Session '{session_id}' checkpoint is busy; retry after the save completes."
        )


class SessionClosedError(RuntimeError):
    """Raised when an operation is attempted on an aborted or closed session handle."""

    def __init__(self, session_id: str | None = None, message: str | None = None) -> None:
        self.session_id = session_id
        if message is not None:
            super().__init__(message)
        elif session_id is not None:
            super().__init__(f"Session '{session_id}' handle is closed.")
        else:
            super().__init__("Session handle is closed.")


@dataclass(slots=True)
class SessionOwnerLease:
    session_id: str
    owner: SessionOwner
    lock: FileLock
    metadata_path: Path
    _released: bool = False

    def release(self) -> None:
        if self._released:
            return
        try:
            current = _read_owner(self.metadata_path)
            if current is not None and current.token == self.owner.token:
                try:
                    self.metadata_path.unlink(missing_ok=True)
                except OSError:
                    pass
        finally:
            self.lock.release()
            self._released = True


class SessionLockStore:
    """Own directory-keyed lock paths outside persisted session directories."""

    def __init__(self, sessions_dir: Path) -> None:
        self.sessions_dir = sessions_dir.resolve()
        self.directory = self.sessions_dir / ".locks"
        self.directory.mkdir(parents=True, exist_ok=True)
        self._namespace_lock_path = self.directory / "_namespace.lock"

    @contextmanager
    def _namespace_guard(self, *, timeout: float = 2.0) -> Generator[None]:
        """Serialize lock-file creation/probing against ``.locks/`` GC without sleeping inside."""
        self.directory.mkdir(parents=True, exist_ok=True)
        guard = FileLock(
            self._namespace_lock_path,
            timeout=timeout,
            poll_interval=0.002,
            thread_local=False,
        )
        guard.acquire()
        try:
            yield
        finally:
            guard.release()

    def resolve_target_dir(self, target: Path | str | object) -> Path:
        """Resolve a ``Path``, ``.directory`` holder, or root ``session_id`` string."""
        if isinstance(target, Path):
            return target.resolve()
        if isinstance(target, str):
            return (self.sessions_dir / target).resolve()
        directory = getattr(target, "directory", None)
        if isinstance(directory, Path):
            return directory.resolve()
        raise TypeError(f"Unsupported session lock target: {target!r}")

    def lock_key_for(self, target: Path | str | object) -> str:
        """Return a stable, collision-free lock key derived from canonical directory identity."""
        resolved_dir = self.resolve_target_dir(target)
        try:
            rel = resolved_dir.relative_to(self.sessions_dir).as_posix()
        except ValueError:
            rel = resolved_dir.as_posix()
        digest = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:12]
        readable = "".join(char if char.isalnum() or char in "-_" else "_" for char in rel)
        return f"{readable[-48:] or 'session'}-{digest}"

    def acquire_owner(
        self,
        target: Path | str | object,
        *,
        started_at: str,
        surface: str | None,
        token: str,
        timeout: float = 0.25,
        session_id: str | None = None,
    ) -> SessionOwnerLease:
        resolved_dir = self.resolve_target_dir(target)
        key = self.lock_key_for(resolved_dir)
        display_id = session_id or resolved_dir.name
        lock_path = self.directory / f"{key}.owner.lock"
        metadata_path = self.directory / f"{key}.owner.json"
        deadline = time.monotonic() + max(timeout, 0.0)

        while True:
            last_owner: SessionOwner | None = None
            with self._namespace_guard():
                lock = FileLock(
                    lock_path,
                    timeout=0,
                    thread_local=False,
                )
                try:
                    lock.acquire()
                except Timeout:
                    last_owner = _read_owner(metadata_path)
                else:
                    owner = SessionOwner(
                        host=socket.gethostname(),
                        pid=os.getpid(),
                        started_at=started_at,
                        acquired_at=_utc_now(),
                        surface=surface,
                        token=token,
                    )
                    try:
                        atomic_write_json(metadata_path, asdict(owner))
                    except BaseException:
                        lock.release()
                        raise
                    return SessionOwnerLease(display_id, owner, lock, metadata_path)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SessionBusyError(display_id, last_owner)
            time.sleep(min(0.005, remaining))

    def _is_owned_unlocked(self, key: str) -> bool:
        lock_path = self.directory / f"{key}.owner.lock"
        if not lock_path.exists():
            return False

        if fcntl is not None:
            flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
            try:
                fd = os.open(lock_path, flags)
            except FileNotFoundError:
                return False
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
                except OSError as exc:
                    if exc.errno in {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}:
                        return True
                    raise
                fcntl.flock(fd, fcntl.LOCK_UN)
                return False
            finally:
                os.close(fd)

        lock = FileLock(lock_path, timeout=0, thread_local=False)
        try:
            lock.acquire()
        except Timeout:
            return True
        lock.release()
        return False

    def is_owned(self, target: Path | str | object) -> bool:
        """Passively probe whether any lease currently owns ``target`` without creating files."""
        if not self.directory.is_dir() or not self._namespace_lock_path.exists():
            return False
        key = self.lock_key_for(target)
        with self._namespace_guard():
            return self._is_owned_unlocked(key)

    def auxiliary(
        self,
        target: Path | str | object,
        role: str,
        *,
        timeout: float = 1.0,
    ) -> FileLock:
        """Return a transient lock kept outside the session directory."""
        self.directory.mkdir(parents=True, exist_ok=True)
        key = self.lock_key_for(target)
        return FileLock(
            self.directory / f"{key}.{role}.lock",
            timeout=timeout,
            poll_interval=0.005,
            thread_local=False,
        )

    @contextmanager
    def checkpoint(
        self,
        target: Path | str | object,
        *,
        timeout: float = 1.0,
        session_id: str | None = None,
    ) -> Generator[None]:
        resolved_dir = self.resolve_target_dir(target)
        display_id = session_id or resolved_dir.name
        lock = self.auxiliary(resolved_dir, "checkpoint", timeout=timeout)
        try:
            lock.acquire()
        except Timeout as exc:
            raise SessionCheckpointBusyError(display_id) from exc
        try:
            yield
        finally:
            lock.release()

    def _unlink_key_files_unlocked(self, key: str) -> None:
        for path in self.directory.glob(f"{key}.*"):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def release_and_cleanup_if_deleted(
        self,
        lease: SessionOwnerLease,
        target: Path | str | object,
    ) -> None:
        """Atomically unlink ``.locks/<key>.*`` while holding ``lease`` and ``_namespace_guard``."""
        resolved_dir = self.resolve_target_dir(target)
        key = self.lock_key_for(resolved_dir)
        with self._namespace_guard():
            try:
                if not resolved_dir.exists():
                    self._unlink_key_files_unlocked(key)
            finally:
                lease.release()

    def cleanup_lock_files(self, target: Path | str | object) -> None:
        """Remove all ``.locks/<key>.*`` files for an unowned, deleted session."""
        if not self.directory.is_dir():
            return
        resolved_dir = self.resolve_target_dir(target)
        key = self.lock_key_for(resolved_dir)
        with self._namespace_guard():
            if resolved_dir.exists() or self._is_owned_unlocked(key):
                return
            self._unlink_key_files_unlocked(key)


def _read_owner(path: Path) -> SessionOwner | None:
    try:
        return SessionOwner.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


__all__ = [
    "SessionBusyError",
    "SessionCheckpointBusyError",
    "SessionClosedError",
    "SessionLockStore",
    "SessionOwner",
    "SessionOwnerLease",
]
