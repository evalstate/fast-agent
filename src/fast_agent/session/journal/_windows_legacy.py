"""Pinned, inert reads from the Windows v8 store, not a v9 ACL boundary."""

from __future__ import annotations

import os
import stat
import sys
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

from fast_agent.session.locking import (
    SessionBusyError,
    SessionCheckpointBusyError,
    SessionLockStore,
)

from . import _windows
from .legacy import _read_file, _stamp

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

if sys.platform != "win32":
    raise ImportError("native Windows storage only")

import msvcrt


def _pin(stack: ExitStack, path: Path) -> None:
    handle = _windows._open(
        path,
        _windows._READ,
        _windows._SHARE_READ | _windows._SHARE_WRITE,
        folder=True,
        private=False,
    )
    stack.callback(_windows._close, handle)
    _windows.exact(path)


def _file(stack: ExitStack, path: Path, *, lock: bool = False, create: bool = False) -> int:
    # No delete sharing. Also deny writes to checkpoint files until the
    # complete snapshot (including all linked archives) has been checked.
    share = _windows._SHARE_READ | (_windows._SHARE_WRITE if lock else 0)
    handle = _windows._open(path, _windows._READ, share, create=create, private=False)
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        _windows._close(handle)
        raise
    stack.callback(os.close, fd)
    _windows.exact(path)
    return fd


def _locks(stack: ExitStack, root: Path, *, preview: bool) -> Path | None:
    path = root / ".locks"
    if not preview:
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            pass
    try:
        _pin(stack, path)
    except FileNotFoundError:
        if preview:
            return None
        raise
    return path


def _hold(stack: ExitStack, path: Path, *, preview: bool) -> None:
    # v8's Windows FileLock locks byte zero. Cooperate on that byte without
    # truncating, unlinking or reading/writing any owner metadata.
    try:
        fd = _file(stack, path, lock=True, create=not preview)
    except FileNotFoundError:
        if preview:
            return
        raise
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("unsafe legacy lock file")
    _windows.try_lock(fd, exclusive=not preview)


@contextmanager
def scan(root: Path, *, apply: bool) -> Generator[list[str]]:
    _windows.prepare(root.parent, create=False)
    with ExitStack() as stack:
        _pin(stack, root)
        if apply:
            locks = _locks(stack, root, preview=False)
            assert locks is not None
            try:
                _hold(stack, locks / "_migration-v9.lock", preview=False)
            except BlockingIOError as exc:
                raise ValueError("another migration is in progress") from exc
        yield os.listdir(root)


@contextmanager
def guard(directory: Path, *, preview: bool) -> Generator[os.stat_result]:
    root = directory.parent
    with ExitStack() as stack:
        _pin(stack, root)
        _pin(stack, directory)
        before = directory.lstat()
        locks = _locks(stack, root, preview=preview)
        if locks is not None:
            # Construct only with the existing .locks directory pinned.
            key = SessionLockStore(root, create=False).lock_key_for(directory)
            try:
                with ExitStack() as namespace:
                    _hold(namespace, locks / "_namespace.lock", preview=preview)
                    _hold(stack, locks / f"{key}.owner.lock", preview=preview)
            except BlockingIOError as exc:
                raise SessionBusyError(directory.name, None) from exc
            try:
                _hold(stack, locks / f"{key}.checkpoint.lock", preview=preview)
            except BlockingIOError as exc:
                raise SessionCheckpointBusyError(directory.name) from exc
        yield before


@contextmanager
def reader(
    directory: Path, expected: os.stat_result | None
) -> Generator[Callable[[str, int], bytes]]:
    with ExitStack() as stack:
        if expected is None:
            # read_baseline: a trusted private copy, not a live store.
            _windows.validate_id(directory.name)
            _windows.prepare(directory.parent.resolve(strict=True), create=False)
            _pin(stack, directory)
            expected = directory.lstat()
        seen: dict[str, tuple[int, ...]] = {}

        def read(name: str, limit: int) -> bytes:
            if name in seen or not name.endswith(".json") or any(c in name for c in ":/\\"):
                raise ValueError("invalid or repeated legacy filename")
            fd = _file(stack, directory / name)
            data, seen[name] = _read_file(fd, limit)
            return data

        yield read
        for name, stamp in seen.items():
            with ExitStack() as check:
                info = os.fstat(_file(check, directory / name))
                if info.st_nlink != 1 or _stamp(info) != stamp:
                    raise ValueError("legacy snapshot changed during import")
        if _stamp(directory.lstat()) != _stamp(expected):
            raise ValueError("legacy directory changed during import")
