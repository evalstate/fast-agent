"""Pin a legacy source tree and hold its directory-keyed v8 locks."""

from __future__ import annotations

import errno
import json
import os
import re
import socket
import stat
import sys
import time
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fast_agent.session.locking import (
    SessionBusyError,
    SessionCheckpointBusyError,
    SessionLockStore,
    SessionOwner,
)

from . import _files
from .legacy import _stamp

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

TREE_MAX_DEPTH = 16  # Levels of children below the root.
TREE_MAX_NODES = 128  # Bound the live descriptors/locks as well as the walk.
_NAMESPACE_TIMEOUT = 2.0  # Match the v8 namespace guard.
_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,199}")
_SOURCE_ERRORS = {
    errno.ENOENT,
    errno.ENOTDIR,
    errno.EISDIR,
    errno.EACCES,
    errno.EPERM,
    errno.ELOOP,
    errno.ENAMETOOLONG,
}


class UnsafeLegacyTree(ValueError):
    """The source cannot be safely read as one legacy tree."""


class GuardedNodes(dict[Path, os.stat_result]):
    """Pinned nodes in preorder; verify again before any irreversible step."""

    def __init__(self, check: Callable[[], None]) -> None:
        super().__init__()
        self._check = check

    def verify(self) -> None:
        """Recheck topology and lock identity while the guard is still active."""
        with _checked("session tree"):
            self._check()


@contextmanager
def _checked(subject: str) -> Generator[None]:
    try:
        yield
    except UnsafeLegacyTree:
        raise
    except ValueError as exc:  # Windows native type, spelling and reparse checks.
        raise UnsafeLegacyTree(
            f"unsafe legacy {subject}; check for links or invalid names"
        ) from exc
    except OSError as exc:
        if exc.errno in (errno.EMFILE, errno.ENFILE):
            raise UnsafeLegacyTree(
                "too many open files for this session tree; raise the open-file limit and retry"
            ) from exc
        if exc.errno not in _SOURCE_ERRORS and getattr(exc, "winerror", None) != 32:
            raise
        raise UnsafeLegacyTree(
            f"legacy {subject} is inaccessible or changed; inspect and retry"
        ) from exc


def _is_dir(info: os.stat_result) -> bool:
    return stat.S_ISDIR(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _is_lock(info: os.stat_result) -> bool:
    return (
        stat.S_ISREG(info.st_mode)
        and info.st_nlink == 1
        and not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    )


@dataclass(frozen=True)
class _Directory:
    path: Path
    info: os.stat_result
    fd: int | None

    def name(self, part: str) -> Path | str:
        return self.path / part if self.fd is None else part

    def stat(self, part: str) -> os.stat_result | None:
        try:
            return os.stat(self.name(part), dir_fd=self.fd, follow_symlinks=False)
        except FileNotFoundError:
            return None

    def check(self, expected: os.stat_result | None = None) -> os.stat_result:
        info = self.path.lstat()
        if (
            not _is_dir(info)
            or not os.path.samestat(self.info, info)
            or (expected is not None and _stamp(expected) != _stamp(info))
        ):
            raise UnsafeLegacyTree(
                "legacy directory changed during inspection; retry with it closed"
            )
        return info


def _pin(parent: _Directory, name: str, stack: ExitStack) -> _Directory:
    path = parent.path / name
    info = parent.stat(name)
    if info is None:
        raise FileNotFoundError(errno.ENOENT, "legacy directory not found", path)
    if not _is_dir(info):
        raise UnsafeLegacyTree(
            "unsafe legacy directory; expected a directory, not a link or reparse point"
        )
    fd = None
    if sys.platform == "win32":
        from . import _windows_legacy

        _windows_legacy._pin(stack, path)
    else:
        fd = os.open(
            parent.name(name), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent.fd
        )
        stack.callback(os.close, fd)
        if not os.path.samestat(info, os.fstat(fd)):
            raise UnsafeLegacyTree("legacy directory was replaced during inspection; retry")
    folder = _Directory(path, info, fd)
    folder.check()
    return folder


def _store(directory: Path, stack: ExitStack) -> _Directory:
    # import_checkpoint resolves the trusted home. Its ancestors need only
    # search permission, not permission to list every user's home directory.
    if os.name == "posix":
        home = directory.parent.parent
        fd = os.open(home, getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW)
        stack.callback(os.close, fd)
        return _pin(_Directory(home, os.fstat(fd), fd), "sessions", stack)

    # Windows pins each ancestor against replacement and reparse points.
    anchor, *rest = reversed(directory.parent.parents)
    store = _Directory(anchor, anchor.lstat(), None)
    for part in (*rest, directory.parent):
        store = _pin(store, part.name, stack)
    return store


def _name(name: str) -> None:
    if not _ID.fullmatch(name) or name.casefold() in ("latest", "sessions-v9"):
        raise UnsafeLegacyTree("unsafe legacy session directory name; use an exact session ID")
    if sys.platform == "win32":
        from . import _windows

        _windows.validate_id(name)


def _file(stack: ExitStack, folder: _Directory, name: str, *, create: bool) -> int:
    if sys.platform == "win32":
        from . import _windows_legacy

        return _windows_legacy.lock_file(stack, folder.path / name, create=create)
    access = os.O_RDWR | os.O_CREAT if create else os.O_RDONLY
    fd = os.open(folder.name(name), access | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=folder.fd)
    stack.callback(os.close, fd)
    return fd


def _lock_stat(folder: _Directory, name: str) -> os.stat_result | None:
    info = folder.stat(name)
    if info is not None and not _is_lock(info):
        raise UnsafeLegacyTree("unsafe legacy lock file; check .locks for links or invalid files")
    return info


def _same_lock(before: os.stat_result | None, after: os.stat_result | None) -> None:
    if (before is None) != (after is None) or (
        before is not None and after is not None and not os.path.samestat(before, after)
    ):
        raise UnsafeLegacyTree("legacy lock file was replaced; inspect .locks and retry")


def _hold(
    stack: ExitStack, folder: _Directory, name: str, *, preview: bool
) -> os.stat_result | None:
    before = _lock_stat(folder, name)
    if preview and before is None:
        return None
    fd = _file(stack, folder, name, create=not preview)
    info = os.fstat(fd)
    if not _is_lock(info):
        raise UnsafeLegacyTree("unsafe legacy lock file; check .locks for links or invalid files")
    if before is not None:
        _same_lock(before, info)
    try:
        _files.try_lock(fd, exclusive=not preview)
    except PermissionError as exc:
        if os.name == "posix" and exc.errno == errno.EACCES:
            raise BlockingIOError from exc  # A permitted flock contention errno.
        raise
    _same_lock(info, _lock_stat(folder, name))
    return info


def _local_owner(folder: _Directory, name: str) -> SessionOwner | None:
    # Only the verified lock establishes contention. Owner metadata may be
    # absent or stale, and no attacker-controlled strings go into diagnostics.
    try:
        with ExitStack() as stack:
            fd = _file(stack, folder, name, create=False)
            if not _is_lock(os.fstat(fd)):
                return None
            data = os.read(fd, 16385)
            if len(data) > 16384:
                return None
            owner = SessionOwner.from_dict(json.loads(data))
    except (OSError, ValueError, RecursionError):
        return None
    host = socket.gethostname()
    if owner is None or owner.host != host or not 0 < owner.pid <= 0xFFFFFFFF:
        return None
    return SessionOwner(host, owner.pid, "", "unknown", "")


def _lease(
    stack: ExitStack,
    folder: _Directory,
    key: str,
    sid: str,
    held: dict[str, os.stat_result | None],
    *,
    preview: bool,
) -> None:
    metadata = f"{key}.owner.json"
    _lock_stat(folder, metadata)
    name = f"{key}.owner.lock"
    # v8 serializes owner metadata writes and lock GC store-wide. Wait
    # briefly for that guard, never for an active session to close.
    deadline = time.monotonic() + _NAMESPACE_TIMEOUT
    with ExitStack() as namespace:
        while True:
            try:
                _hold(namespace, folder, "_namespace.lock", preview=preview)
                break
            except BlockingIOError as exc:
                namespace.close()
                if time.monotonic() >= deadline:
                    raise UnsafeLegacyTree("legacy lock namespace is busy; retry") from exc
                time.sleep(0.005)
        try:
            held[name] = _hold(stack, folder, name, preview=preview)
        except BlockingIOError as exc:
            raise SessionBusyError(sid, _local_owner(folder, metadata)) from exc
    name = f"{key}.checkpoint.lock"
    try:
        held[name] = _hold(stack, folder, name, preview=preview)
    except BlockingIOError as exc:
        raise SessionCheckpointBusyError(sid) from exc


@contextmanager
def _guard(directory: Path, *, preview: bool, tree: bool) -> Generator[GuardedNodes]:
    if os.name != "posix" and sys.platform != "win32":
        raise NotImplementedError("legacy import requires local journal storage")
    directory = directory.absolute()
    if directory.parent.name != "sessions" or ".." in directory.parts:
        raise UnsafeLegacyTree("expected a top-level directory in the legacy sessions store")

    with ExitStack() as stack:
        # An explicit import distinguishes an absent exact ID from invalid data.
        with _checked("source directory") if tree else nullcontext():
            if tree:
                _name(directory.name)
            store = _store(directory, stack)
            root = _pin(store, directory.name, stack)
            # The lock key includes the spelling, even on case-insensitive
            # POSIX volumes. Child IDs already come from directory entries.
            if store.fd is not None:
                with os.scandir(store.fd) as entries:
                    if not any(entry.name == directory.name for entry in entries):
                        raise UnsafeLegacyTree("use the exact legacy session ID")

        with _checked("lock namespace"):
            if not preview:
                try:
                    os.mkdir(store.name(".locks"), mode=0o700, dir_fd=store.fd)
                except FileExistsError:
                    pass
            folder = None if store.stat(".locks") is None else _pin(store, ".locks", stack)
            if folder is None and not preview:
                raise UnsafeLegacyTree("legacy .locks directory disappeared; inspect and retry")
            locks = SessionLockStore(store.path, create=False)
            if str(locks.sessions_dir) != str(store.path):
                raise UnsafeLegacyTree("legacy sessions path changed; inspect and retry")

        directories: list[tuple[_Directory, os.stat_result]] = []
        seen: set[tuple[int, int]] = set()
        held: dict[str, os.stat_result | None] = {}

        def track(node: _Directory) -> os.stat_result:
            info = node.check()
            key = info.st_dev, info.st_ino
            if info.st_dev != root.info.st_dev or key in seen:
                raise UnsafeLegacyTree("legacy tree crosses a mount or repeats a directory")
            seen.add(key)
            directories.append((node, info))
            return info

        def visit(node: _Directory, depth: int) -> None:
            if folder is not None:
                key = locks.lock_key_for_resolved(node.path)
                with _checked("session lock"):
                    _lease(stack, folder, key, node.path.name, held, preview=preview)
            nodes[node.path] = track(node)
            if not tree or node.stat("children") is None:
                return
            children = _pin(node, "children", stack)
            track(children)
            names: list[str] = []
            with os.scandir(children.fd if children.fd is not None else children.path) as entries:
                for entry in entries:
                    if depth >= TREE_MAX_DEPTH:
                        raise UnsafeLegacyTree("legacy tree exceeds the migration depth limit")
                    if len(nodes) + len(names) + 1 > TREE_MAX_NODES:
                        raise UnsafeLegacyTree("legacy tree exceeds the migration session limit")
                    _name(entry.name)
                    names.append(entry.name)
            for name in sorted(names):
                if len(nodes) >= TREE_MAX_NODES:
                    raise UnsafeLegacyTree("legacy tree exceeds the migration session limit")
                visit(_pin(children, name, stack), depth + 1)

        def check() -> None:
            store.check()
            if folder is None:
                if store.stat(".locks") is not None:
                    raise UnsafeLegacyTree("legacy .locks appeared during preview; retry")
            else:
                folder.check()
                for name, info in held.items():
                    _same_lock(info, _lock_stat(folder, name))
            for node, info in directories:
                node.check(info)

        nodes = GuardedNodes(check)
        with _checked("session tree"):
            visit(root, 0)
        nodes.verify()
        yield nodes


@contextmanager
def guarded_session(directory: Path, *, preview: bool) -> Generator[os.stat_result]:
    """Guard only the top-level session, for an independent legacy import."""
    with _guard(directory, preview=preview, tree=False) as nodes:
        yield next(iter(nodes.values()))
        nodes.verify()


@contextmanager
def guarded_tree(directory: Path, *, preview: bool) -> Generator[GuardedNodes]:
    """Guard the root and descendant checkpoints in deterministic preorder.

    Preview takes shared locks only on existing files, without provisioning any
    part of the store. Apply takes exclusive locks, including for missing files.
    Call verify() after reading the nodes and before publishing the copy.
    """
    with _guard(directory, preview=preview, tree=True) as nodes:
        yield nodes
