"""Private journal authentication key for native Windows."""

from __future__ import annotations

import os
import secrets
import stat
import sys
import tempfile
from pathlib import Path

if sys.platform != "win32":
    raise ImportError("native Windows storage only")

import msvcrt

from .journal import _windows

_NAME = "journal-checkpoint.key"


def _read(folder: _windows.Directory) -> bytes:
    with _windows.opened(folder, _NAME) as (fd, info):
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != 32:
            raise ValueError("invalid local checkpoint key")
        secret = os.read(fd, 33)
        if len(secret) != 32:
            raise ValueError("invalid local checkpoint key")
        return secret


def _publish(folder: _windows.Directory) -> None:
    with tempfile.NamedTemporaryFile(dir=folder.path, delete_on_close=False) as temp:
        # Verify the inherited ACL before writing any secret bytes.
        _windows._private(msvcrt.get_osfhandle(temp.fileno()))
        temp.write(secrets.token_bytes(32))
        temp.flush()
        os.fsync(temp.fileno())
        temp.close()
        # Windows rename never overwrites. All creators read back the winner.
        try:
            os.rename(temp.name, folder.path / _NAME)
        except FileExistsError:
            return
        _windows.sync(folder)


def journal_key(*, create: bool) -> bytes:
    # Trust the configured state root, not the directory or key beneath it.
    root = Path(os.environ.get("XDG_STATE_HOME", os.environ.get("LOCALAPPDATA", "")))
    if not root.is_absolute() or len(root.drive) != 2:
        raise ValueError("expected an absolute local checkpoint state root")
    if create:
        _windows.require_user_owner()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root = root.resolve(strict=True)
    _windows.prepare(root, create=False)
    directory = root / "fast-agent"
    if create:
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            pass
    handle = _windows._open(
        directory,
        _windows._READ | _windows._WRITE,
        _windows._SHARE_READ | _windows._SHARE_WRITE,
        folder=True,
    )
    try:
        folder = _windows.Directory(directory, handle)
        try:
            return _read(folder)
        except FileNotFoundError:
            if not create:
                raise
        _publish(folder)
        return _read(folder)
    finally:
        _windows._close(handle)
