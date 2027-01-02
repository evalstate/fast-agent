"""Checked Windows terminal hints. Neither index grants a session lease."""

from __future__ import annotations

import os
import sys
import tempfile
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

from fast_agent.session.atomic_io import atomic_stage_bytes

from . import _windows as win

if TYPE_CHECKING:
    from collections.abc import Generator

if sys.platform != "win32":
    raise ImportError("native Windows terminal pointers only")


@contextmanager
def pointer_folder(core_id: str, terminal_id: str, *, create: bool) -> Generator[win.Directory]:
    """Pin every directory below the trusted runtime pointer location."""
    win.validate_id(core_id)
    win.validate_id(terminal_id)
    xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    runtime = Path(xdg or tempfile.gettempdir())
    if create and xdg:
        runtime.mkdir(mode=0o700, parents=True, exist_ok=True)
    runtime = runtime.resolve(strict=True)
    win.prepare(runtime, create=False)
    with ExitStack() as stack:
        current = runtime
        for name in ("fast-agent" if xdg else "fast-agent-user", "hc-terminals", core_id):
            current /= name
            if create:
                with suppress(FileExistsError):
                    current.mkdir(mode=0o700)
            handle = win._open(
                current, win._READ | win._WRITE, win._SHARE_READ | win._SHARE_WRITE, folder=True
            )
            stack.callback(win._close, handle)
        yield win.Directory(current, handle)


@contextmanager
def guard(folder: win.Directory, name: str) -> Generator[None]:
    """Serialize writers on byte zero of the terminal pointer guard."""
    with win.opened(folder, name, lock=True) as (fd, _):
        win.lock_fd(fd, timeout=2, poll_interval=0.005)
        yield


def publish(folder: win.Directory, name: str, data: bytes) -> None:
    """Replace only an absent or checked, exactly spelled private file under the guard."""
    with suppress(FileNotFoundError):
        win.checked_stat(name, dir_fd=folder)
    staged = atomic_stage_bytes(folder.path, "hc", data)
    assert staged is not None  # no cancellation token
    try:
        win.replace(staged, name, dst_dir_fd=folder)
    finally:
        staged.unlink(missing_ok=True)
