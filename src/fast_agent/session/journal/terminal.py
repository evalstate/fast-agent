"""Private v9 hc routing hints, never part of the journal or a source of cursors.

A binding is live only while its terminal pointer and per-session attachment
agree. A hard kill releases the owner's kernel lock but leaves the matching
owner record. A clean release or any later lease invalidates that evidence.
"""

from __future__ import annotations

import json
import re
import stat
import sys
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from fast_agent.session.atomic_io import atomic_write_bytes
from fast_agent.session.format import session_root
from fast_agent.session.locking import SessionLockStore, SessionOwner

from . import _files, local, wire
from .projection import Conflict
from .records import Digest, Id, _Frozen

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from .records import Cursor
    from .runtime import LocalSession

_ROOT = ".hc-terminals"
_LIMIT = 16 * 1024


class _Attachment(_Frozen):
    version: Literal[9]
    store: str
    session_id: wire.FileId
    instance: wire.FileId
    agent: Id
    core_id: Id
    terminal_id: Id
    owner: Digest
    nonce: wire.FileId

    def routes(self, store: Path, core_id: str, terminal_id: str) -> bool:
        return (
            self.store == str(store) and self.core_id == core_id and self.terminal_id == terminal_id
        )


@dataclass(frozen=True, slots=True)
class TerminalTarget:
    session_id: str
    cursor: Cursor
    _attachment: _Attachment = field(repr=False)


def _pointer(core_id: str, terminal_id: str) -> str:
    for value in (core_id, terminal_id):
        if value in (".", "..") or not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", value):
            raise ValueError("invalid hc terminal identity")
        if sys.platform == "win32":
            from ._windows import validate_id

            validate_id(value)
    return f"{core_id}~{terminal_id}.json"


@contextmanager
def _guard(store: Path, *, create: bool = False) -> Generator[_files.Directory]:
    """Serialize compare-and-replace/unlink, not session replay or the live scope."""
    with local.directory(store) as base:
        if create:
            with suppress(FileExistsError):
                _files.mkdir(_ROOT, dir_fd=base)
        with local.directory(_ROOT, parent=base) as folder:
            if sys.platform == "win32":
                from ._windows_terminal import guard

                with guard(folder, ".guard.lock"):
                    yield folder
            else:
                import fcntl

                fcntl.flock(folder, fcntl.LOCK_EX)
                yield folder


def _lease_matches(path: Path, binding: _Attachment, *, active: bool) -> bool:
    with local.directory(path.parent / ".locks") as folder:
        locks = SessionLockStore(path.parent)
        key = locks.lock_key_for(path)
        # Missing lock infrastructure is not evidence that an owner died.
        for name in ("_namespace.lock", f"{key}.owner.lock"):
            if not stat.S_ISREG(_files.stat(name, dir_fd=folder).st_mode):
                return False
        if locks.is_owned(path) != active:
            return False
        raw = local.read_file(folder, f"{key}.owner.json", _LIMIT)
        owner = SessionOwner.from_dict(json.loads(raw))
        return (
            owner is not None
            and owner.surface == "journal"
            and sha256(owner.token.encode()).hexdigest() == binding.owner
        )


def _matches(folder: _files.Directory, name: str, data: bytes) -> bool:
    try:
        return local.read_file(folder, name, _LIMIT) == data
    except (OSError, ValueError):
        return False


def _remove(folder: _files.Directory, sidecar: str, pointer: str, data: bytes) -> None:
    # Either index may already belong to a new binding, even for the same lease.
    for name in (sidecar, pointer):
        if _matches(folder, name, data):
            _files.unlink(name, dir_fd=folder)
            _files.sync(folder)


@contextmanager
def bind(
    live: LocalSession,
    core_id: str,
    terminal_id: str,
    *,
    expected: TerminalTarget | None = None,
) -> Generator[None]:
    """Bind inside the owner scope. On recovery consume exactly the observed hint."""
    pointer = _pointer(core_id, terminal_id)
    snapshot = live.snapshot
    path = snapshot.path
    store = path.parent
    if local.location(store.parent, live.session_id) != path:
        raise Conflict("foreign terminal session")
    binding = _Attachment(
        version=9,
        store=str(store),
        session_id=live.session_id,
        instance=snapshot.manifest.instance,
        agent=live.name,
        core_id=core_id,
        terminal_id=terminal_id,
        owner=sha256(live.owner_token.encode()).hexdigest(),
        nonce=uuid4().hex,
    )
    sidecar = f"{binding.session_id}.json"
    data = binding.encoded()
    with _guard(store, create=True) as folder, local.directory(path) as session:
        if (
            local.read_manifest(session, live.session_id) != snapshot.manifest
            or set(snapshot.view.agents) != {binding.agent}
            or not _lease_matches(path, binding, active=True)
        ):
            raise Conflict("stale terminal session")
        if expected is not None:
            previous = expected._attachment
            observed = previous.encoded()
            if (
                expected.session_id != live.session_id
                or expected.cursor != live.cursor
                or not previous.routes(store, core_id, terminal_id)
                or previous.owner == binding.owner
                or not _matches(folder, pointer, observed)
                or not _matches(folder, sidecar, observed)
            ):
                raise Conflict("stale terminal recovery")
        # Attachment first: an incomplete publication can never authorize a lookup.
        try:
            for name in (sidecar, pointer):
                if sys.platform == "win32":
                    from ._windows_terminal import publish

                    publish(folder, name, data)
                else:
                    atomic_write_bytes(store / _ROOT / name, data)
                _files.sync(folder)
        except (OSError, ValueError):
            _remove(folder, sidecar, pointer, data)
            raise
    try:
        yield
    finally:
        with _guard(store) as folder:
            _remove(folder, sidecar, pointer, data)


def _lookup(
    home: Path,
    core_id: str,
    terminal_id: str,
    *,
    active: bool,
    decline: TerminalTarget | None = None,
) -> TerminalTarget | None:
    try:
        store = session_root(home.resolve(strict=True))
        if sys.platform == "win32":
            from . import _windows

            _windows.prepare(store.parent, create=False)
        pointer = _pointer(core_id, terminal_id)
        with _guard(store) as folder:
            data = local.read_file(folder, pointer, _LIMIT)
            binding = _Attachment.model_validate_json(data)
            sidecar = f"{binding.session_id}.json"
            if (
                binding.encoded() != data
                or not binding.routes(store, core_id, terminal_id)
                or not _matches(folder, sidecar, data)
            ):
                return None

        # Only the validated local ID enters path resolution, never a path from disk.
        path = local.location(store.parent, binding.session_id)
        # Check before replay too: a live writer could advance the tip and die during it.
        if not _lease_matches(path, binding, active=active):
            return None
        snapshot = local.recover(path)
        if snapshot.manifest.instance != binding.instance or set(snapshot.view.agents) != {
            binding.agent
        }:
            return None
        target = TerminalTarget(binding.session_id, snapshot.view.cursor(binding.agent), binding)
        with _guard(store) as folder:
            if (
                not _matches(folder, sidecar, data)
                or not _matches(folder, pointer, data)
                or not _lease_matches(snapshot.path, binding, active=active)
            ):
                return None
            if decline is not None:
                if target != decline:
                    return None
                _remove(folder, sidecar, pointer, data)
            return target
    except (OSError, ValueError, RecursionError):
        return None


def interrupted(home: Path, core_id: str, terminal_id: str) -> TerminalTarget | None:
    """Inspect a hard-killed owner's binding without claiming it."""
    return _lookup(home, core_id, terminal_id, active=False)


def active_parent(home: Path, core_id: str, terminal_id: str) -> TerminalTarget | None:
    """Resolve only the current lease's live attachment, never an interruption."""
    return _lookup(home, core_id, terminal_id, active=True)


def retire(home: Path, core_id: str, terminal_id: str, target: TerminalTarget) -> bool:
    """Decline only the interrupted binding and cursor the user actually saw."""
    return _lookup(home, core_id, terminal_id, active=False, decline=target) is not None
