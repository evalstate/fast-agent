"""Private per-user keys outside session trees, separate for each purpose."""

from __future__ import annotations

import os
import secrets
import stat
import tempfile
from pathlib import Path
from typing import Literal


def checkpoint_key(purpose: Literal["ptc", "journal"], *, create: bool) -> bytes:
    if os.name != "posix":
        # PTC keys remain POSIX-only.
        if purpose == "journal" and os.name == "nt":
            from ._windows_key import journal_key

            return journal_key(create=create)
        raise ValueError("checkpoint keys require local POSIX execution")
    root = Path(os.environ.get("XDG_STATE_HOME", ""))
    if not root.is_absolute():
        root = Path.home() / ".local" / "state"
    directory = root / "fast-agent"
    key = directory / f"{purpose}-checkpoint.key"
    if create:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise ValueError("unsafe local checkpoint directory")
    if create and not key.exists():
        # Only publish a complete, private key. Concurrent first saves share the winner.
        with tempfile.NamedTemporaryFile(dir=directory) as temp:
            temp.write(secrets.token_bytes(32))
            temp.flush()
            os.fsync(temp.fileno())
            try:
                os.link(temp.name, key)
            except FileExistsError:
                pass
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(key, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
            raise ValueError("unsafe local checkpoint key")
        if info.st_size != 32:
            raise ValueError("invalid local checkpoint key")
        secret = os.read(fd, 33)
    finally:
        os.close(fd)
    if len(secret) != 32:
        raise ValueError("invalid local checkpoint key")
    return secret
