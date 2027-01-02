"""Pin a session tree across immutable reads. Only maintenance takes exclusivity.

Acquire ownership before exclusive(), then the checkpoint lock. Never acquire
ownership or call a guarded read inside exclusive(). Publication does not take
the exclusive guard. Unlike owner metadata the lock inode must survive deletion
of the session, so it lives outside both the session and .locks cleanup.
"""

from __future__ import annotations

import os
import re
import stat
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from typing import TYPE_CHECKING

from pydantic import TypeAdapter

from . import checkpoint, local, packing
from .records import SessionId

if TYPE_CHECKING:
    from collections.abc import Generator
    from contextlib import AbstractContextManager
    from pathlib import Path

_SESSION_ID = TypeAdapter(SessionId)
_SEGMENT = re.compile(r"[0-9a-f]{32}\.(?:jsonl|pack|index)")
_DIGEST = re.compile(r"[0-9a-f]{64}")


class Busy(BlockingIOError):
    """A reader or maintenance job holds an incompatible guard. Retry later."""


def _top(path: Path) -> Path:
    """Walk up both children/<id> and children/sessions-v9/<id> layouts."""
    while True:
        _SESSION_ID.validate_python(path.name, strict=True)
        if path.name == "latest":
            raise ValueError("expected a concrete journal session ID")
        base = path.parent
        if base.name == "sessions-v9":
            children = base.parent
            if children.name != "children" or children.parent.parent.name not in (
                "sessions-v9",
                "children",
            ):
                if base.parent.resolve(strict=True) != base.parent:
                    raise ValueError("expected a canonical journal home")
                return path
            base = children
        if base.name != "children":
            raise ValueError("expected a journal session path")
        path = base.parent


@contextmanager
def _tree(path: Path) -> Generator[tuple[Path, int, int]]:
    # O_NOFOLLOW only protects the last component of each open. Repeat the
    # walk at sweep time, not just on entry to the enclosing guard.
    top = _top(path)
    with local.directory(top.parent) as store, ExitStack() as tree:
        folder = store
        for part in path.relative_to(top.parent).parts:
            folder = tree.enter_context(local.directory(part, parent=folder))
        yield top, store, folder


@contextmanager
def _lockfile(path: Path) -> Generator[int]:
    with _tree(path) as (top, store, _):
        name = f".retention-{sha256(top.name.encode()).hexdigest()}.lock"
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(name, flags, 0o600, dir_fd=store)
        try:
            info = os.fstat(fd)
            local._private(info)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("expected a private regular retention lock")
            yield fd
        finally:
            os.close(fd)


def prepare(path: Path) -> None:
    """Provision the persistent lock on creation so ordinary reads don't write."""
    with _lockfile(path):
        pass


@contextmanager
def _guard(path: Path, *, maintenance: bool) -> Generator[None]:
    import fcntl

    mode = fcntl.LOCK_EX if maintenance else fcntl.LOCK_SH
    with _lockfile(path) as fd:
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as exc:  # LOCK_NB: EAGAIN or EACCES
            raise Busy(f"journal {path.name} has active readers or maintenance; retry") from exc
        yield


def reading(path: Path) -> AbstractContextManager[None]:
    """Share a guard across manifest selection and the last immutable read."""
    return _guard(path, maintenance=False)


def exclusive(path: Path) -> AbstractContextManager[None]:
    """Fail fast rather than waiting for readers while holding ownership."""
    return _guard(path, maintenance=True)


@dataclass(frozen=True, slots=True)
class Sweep:
    """Matched directory entries and logical bytes, not guaranteed disk savings."""

    files: int
    bytes: int


def _segments(snapshot: local.Snapshot) -> set[str]:
    """Follow the physical representation, not absolute sequence boundaries."""
    keep = set()
    end = len(snapshot.chain)
    while end:
        tip = snapshot.chain[end - 1]
        keep.add(packing.filename(tip))
        end -= packing.WIDTH if tip.pack is not None else 1
        if end < 0:
            raise ValueError("pack crosses the retained history boundary")
    return keep


def _indexes(snapshot: local.Snapshot) -> set[str]:
    return {
        checkpoint.page_name(tip)
        for tip in snapshot.chain[checkpoint.PAGE_COMMITS - 1 :: checkpoint.PAGE_COMMITS]
    }


def _sweepable(info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077


def sweep(snapshot: local.Snapshot, *, dry_run: bool = False) -> Sweep:
    """Reclaim orphans of a verified, durably published snapshot under maintenance.

    The caller holds ownership and exclusive() and has fenced publication.
    Never traverse children or anonymous staging (possibly active).
    Retain every referenced object, including history outside the current view.
    """
    baseline = snapshot.manifest.baseline
    targets = (
        ("journal", _SEGMENT, _segments(snapshot) | _indexes(snapshot)),
        ("objects", _DIGEST, {ref.digest for ref in snapshot.reachable}),
        ("baselines", _DIGEST, {baseline.ref.digest} if baseline else set()),
    )
    files = size = 0
    with _tree(snapshot.path) as (_, _, root), ExitStack() as stack:
        if local.read_manifest(root, snapshot.path.name) != snapshot.manifest:
            raise ValueError("cannot sweep a stale journal snapshot")
        # Validate all target directories before the first unlink.
        folders = []
        for name, pattern, keep in targets:
            try:
                folder = stack.enter_context(local.directory(name, parent=root))
            except FileNotFoundError:
                if name == "baselines" and baseline is None:
                    continue
                raise
            folders.append((folder, pattern, keep))

        for folder, pattern, keep in folders:
            before = files
            for name in os.listdir(folder):
                if name in keep or not pattern.fullmatch(name):
                    continue
                info = os.stat(name, dir_fd=folder, follow_symlinks=False)
                if not _sweepable(info):
                    continue
                if not dry_run:
                    os.unlink(name, dir_fd=folder)
                files += 1
                size += info.st_size
            if files != before and not dry_run:
                os.fsync(folder)
    return Sweep(files, size)
