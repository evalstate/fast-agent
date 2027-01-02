"""Local journal primitives. Keep POSIX descriptor-relative operations intact."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

if sys.platform == "win32":
    from ._windows import Directory as Directory
    from ._windows import checked_stat as stat
    from ._windows import directory as directory
    from ._windows import link as link
    from ._windows import listdir as listdir
    from ._windows import mkdir as mkdir
    from ._windows import opened as opened
    from ._windows import replace as replace
    from ._windows import sync as sync
    from ._windows import try_lock as try_lock
    from ._windows import unlink as unlink
else:
    Directory = int

    def _private(info: os.stat_result) -> None:
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("journal requires a private path owned by this user")

    @contextmanager
    def directory(path: Path | str, *, parent: int | None = None) -> Generator[int]:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        try:
            _private(os.fstat(fd))
            yield fd
        finally:
            os.close(fd)

    @contextmanager
    def opened(
        folder: int, name: str, *, lock: bool = False
    ) -> Generator[tuple[int, os.stat_result]]:
        flags = os.O_RDWR | os.O_CREAT if lock else os.O_RDONLY
        fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=folder)
        try:
            info = os.fstat(fd)
            _private(info)
            yield fd, info
        finally:
            os.close(fd)

    def sync(folder: int) -> None:
        os.fsync(folder)

    def link(source: Path, name: str, *, dst_dir_fd: int) -> None:
        os.link(source, name, dst_dir_fd=dst_dir_fd)

    def replace(source: Path, name: str, *, dst_dir_fd: int) -> None:
        os.replace(source, name, dst_dir_fd=dst_dir_fd)

    def try_lock(fd: int, *, exclusive: bool) -> None:
        import fcntl

        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(fd, mode | fcntl.LOCK_NB)

    def mkdir(name: str, *, dir_fd: int) -> None:
        os.mkdir(name, mode=0o700, dir_fd=dir_fd)

    def stat(name: str, *, dir_fd: int) -> os.stat_result:
        return os.stat(name, dir_fd=dir_fd, follow_symlinks=False)

    def unlink(name: str, *, dir_fd: int) -> None:
        os.unlink(name, dir_fd=dir_fd)

    def listdir(folder: int) -> list[str]:
        return os.listdir(folder)
