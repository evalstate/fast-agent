"""Per-terminal session pointers for nesting ``hc`` child sessions.

Each ``fast-agent`` process bound to a local ``herdr-core`` terminal publishes a
small JSON pointer under the user's runtime directory. Child ``fast-agent``
processes spawned via ``hc run`` resolve their parent terminal via passive
``hc get`` and look up this pointer, then validate liveness against the parent
session's owner lease and persisted terminal attachment.
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from filelock import FileLock

from fast_agent.core.exceptions import AgentConfigError
from fast_agent.core.logging.logger import get_logger
from fast_agent.session.atomic_io import atomic_write_json
from fast_agent.session.format import session_root
from fast_agent.trace.propagation import TraceContext, read_context

if TYPE_CHECKING:
    from collections.abc import Generator

    from fast_agent.session.journal._files import Directory
    from fast_agent.session.locking import SessionLockStore

logger = get_logger(__name__)

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class LegacyHcTerminalBinding(AgentConfigError):
    """The terminal points into the legacy store, not to an attachable journal."""

    def __init__(self, session_id: str, *, top_level: bool) -> None:
        self.session_id = session_id
        message = (
            "The hc terminal is bound to a legacy session, which cannot be resumed or used "
            "as a worker parent. Start a v9 parent before launching workers."
        )
        if top_level and len(session_id) <= 255 and session_id.lower() != "latest":
            # Decoding already restricts IDs to shell-safe path segments. Keep
            # option-looking IDs positional, without changing the argv order otherwise.
            args = (
                f"--start -- {session_id}"
                if session_id.startswith("-")
                else f"{session_id} --start"
            )
            message += (
                "\nAfter closing any old fast-agent process, eligible sessions can be copied with "
                "`fast-agent session migrate --apply` and resumed explicitly. Bulk migration "
                "skips parents with children. To try a separate v9 copy of this checkpoint (not "
                "its hc children), run from the same workspace with the same fast-agent home:\n"
                f"  fast-agent session journal import {args}"
            )
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class HcTerminalPointer:
    """Published location of the active session bound to an ``hc`` terminal."""

    core_id: str
    terminal_id: str
    home_dir: Path
    session_id: str
    session_dir: Path
    instance: str
    owner_digest: str
    agent_name: str | None = None
    trace_context: TraceContext | None = None

    def store_root(self, home: Path) -> Path:
        """Accept only a canonical top-level or nested session in the requested home."""
        root = session_root(home)
        parts = self.session_dir.relative_to(root).parts
        if self.home_dir != home or not _is_session_path(parts, self.session_id):
            raise ValueError("unsafe hc session pointer")
        if sys.platform == "win32":
            from .journal import _windows

            # WindowsPath equality folds case. Validate exact spelling before
            # opening anything, and never resolve through an untrusted junction.
            if str(self.home_dir) != str(home) or str(self.session_dir) != str(
                root.joinpath(*parts)
            ):
                raise ValueError("unsafe hc journal pointer")
            for sid in parts[::2]:
                _windows.validate_id(sid)
            _windows.prepare(home, create=False)
            with _windows.directory(self.session_dir), _windows.directory(root / ".locks"):
                pass
        elif (
            self.session_dir.resolve(strict=True) != self.session_dir
            or (root / ".locks").is_symlink()
        ):
            raise ValueError("unsafe hc session pointer")
        return root


@dataclass(frozen=True, slots=True)
class HcParentSessionTarget:
    """Validated parent session target for nesting an ``hc`` child worker."""

    home_dir: Path
    parent_session_id: str
    parent_session_dir: Path
    parent_agent_name: str
    hc_terminal_id: str
    instance: str
    owner_digest: str
    hc_name: str | None = None
    parent_terminal_id: str | None = None
    core_id: str | None = None
    parent_model: str | None = None
    trace_context: TraceContext | None = None


def owner_digest(token: str) -> str:
    """Bind the hint to this lease without publishing its token."""
    return sha256(token.encode()).hexdigest()


def _read_private_record(path: Path, folder: Directory | None = None) -> object:
    try:
        if folder is not None:
            from .journal import local

            return json.loads(local.read_file(folder, path.name, 16 * 1024))
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 16 * 1024:
            return None
        if os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
            return None
        return json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return None


def owner_matches(locks: SessionLockStore, directory: Path, expected: str) -> bool:
    """Check the lease identity in addition to the caller's kernel-lock check."""
    from fast_agent.session.locking import SessionOwner

    key = locks.lock_key_for(directory)
    path = locks.directory / f"{key}.owner.json"
    if sys.platform == "win32":
        from .journal import local

        try:
            with local.directory(locks.directory) as folder:
                owner = SessionOwner.from_dict(_read_private_record(path, folder))
        except (OSError, ValueError):
            return False
    else:
        owner = SessionOwner.from_dict(_read_private_record(path))
    return owner is not None and owner_digest(owner.token) == expected


def _is_safe_segment(value: str) -> bool:
    return bool(value) and value not in {".", ".."} and bool(_SAFE_SEGMENT_RE.fullmatch(value))


def _is_session_path(parts: tuple[str, ...], session_id: str) -> bool:
    return (
        len(parts) % 2 == 1
        and parts[-1] == session_id
        and all(name == "children" for name in parts[1::2])
        and all(not name.startswith(".") and _is_safe_segment(name) for name in parts[::2])
    )


def _private_dir(path: Path, *, create: bool) -> Path | None:
    """Check that ``path`` is a private directory, optionally creating it."""
    try:
        if create:
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError as exc:
        logger.debug(
            "Failed to create hc terminal pointer dir", data={"path": str(path), "error": str(exc)}
        )
        return None

    if os.name == "posix":
        try:
            st = path.lstat()
            if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
                logger.warning(
                    "Refusing unsafe hc terminal pointer directory",
                    data={"path": str(path)},
                )
                return None
        except OSError:
            return None
    return path


def _pointer_root(*, create: bool) -> Path | None:
    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg_runtime:
        base = _private_dir(Path(xdg_runtime) / "fast-agent", create=create)
    else:
        uid_suffix = str(os.getuid()) if os.name == "posix" else "user"
        base = _private_dir(Path(tempfile.gettempdir()) / f"fast-agent-{uid_suffix}", create=create)
    if base is None:
        return None
    return _private_dir(base / "hc-terminals", create=create)


def _posix_pointer_path(core_id: str, terminal_id: str, *, create: bool) -> Path | None:
    """Return the pointer file path for ``(core_id, terminal_id)``, or None if unsafe."""
    if not _is_safe_segment(core_id) or not _is_safe_segment(terminal_id):
        return None
    root = _pointer_root(create=create)
    if root is None:
        return None
    core_dir = _private_dir(root / core_id, create=create)
    if core_dir is None:
        return None
    return core_dir / f"{terminal_id}.json"


@contextmanager
def _pointer_file(
    core_id: str,
    terminal_id: str,
    *,
    create: bool = False,
    writer: bool = False,
) -> Generator[tuple[Path, Directory | None]]:
    if sys.platform == "win32":
        from .journal._windows_terminal import guard, pointer_folder

        with pointer_folder(core_id, terminal_id, create=create) as folder:
            target = folder.path / f"{terminal_id}.json"
            with guard(folder, f"{terminal_id}.lock") if writer else nullcontext():
                yield target, folder
        return

    target = _posix_pointer_path(core_id, terminal_id, create=create)
    if target is None or (writer and not create and not target.exists()):
        raise FileNotFoundError("missing or unsafe hc terminal pointer")
    with FileLock(target.with_suffix(".lock"), timeout=2) if writer else nullcontext():
        yield target, None


def terminal_pointer_path(core_id: str, terminal_id: str) -> Path | None:
    """Return the pointer file path for ``(core_id, terminal_id)``, or None if unsafe."""
    try:
        with _pointer_file(core_id, terminal_id, create=True) as (target, _):
            return target
    except (OSError, ValueError):
        return None


def write_terminal_pointer(pointer: HcTerminalPointer) -> Path | None:
    """Atomically publish the active session pointer for an ``hc`` terminal."""
    try:
        with _pointer_file(pointer.core_id, pointer.terminal_id, create=True, writer=True) as (
            target,
            folder,
        ):
            payload: dict[str, object] = {
                "core_id": pointer.core_id,
                "terminal_id": pointer.terminal_id,
                "home_dir": str(pointer.home_dir.resolve() if folder is None else pointer.home_dir),
                "session_id": pointer.session_id,
                "session_dir": str(
                    pointer.session_dir.resolve() if folder is None else pointer.session_dir
                ),
                "agent_name": pointer.agent_name,
                "format_version": 9,
                "instance": pointer.instance,
                "owner_digest": pointer.owner_digest,
            }
            if pointer.trace_context is not None:
                payload["trace"] = pointer.trace_context.to_dict()
            if folder is None:
                atomic_write_json(target, payload, indent=2, mode=0o600)
            else:
                from .journal._windows_terminal import publish

                publish(folder, target.name, json.dumps(payload, indent=2).encode())
        return target
    except (OSError, ValueError) as exc:
        logger.debug("Failed to write hc terminal pointer", data={"error": str(exc)})
        return None


def read_terminal_pointer(
    core_id: str, terminal_id: str, *, legacy_home: Path | None = None
) -> HcTerminalPointer | None:
    """Read a v9 pointer; raise LegacyHcTerminalBinding only in the requested home."""
    try:
        with _pointer_file(core_id, terminal_id) as (target, folder):
            return _decode_pointer(
                core_id, terminal_id, _read_private_record(target, folder), legacy_home=legacy_home
            )
    except (OSError, ValueError):
        return None


def _decode_pointer(
    core_id: str, terminal_id: str, raw: object, *, legacy_home: Path | None = None
) -> HcTerminalPointer | None:
    if not isinstance(raw, dict):
        return None

    raw_core = raw.get("core_id")
    raw_terminal = raw.get("terminal_id")
    raw_home = raw.get("home_dir")
    raw_session_id = raw.get("session_id")
    raw_session_dir = raw.get("session_dir")
    raw_agent = raw.get("agent_name")
    # Original unversioned pointers can only designate v8 snapshots.
    version = raw.get("format_version", 8)
    instance = raw.get("instance")
    digest = raw.get("owner_digest")
    if (
        raw_core != core_id
        or raw_terminal != terminal_id
        or not isinstance(raw_home, str)
        or not raw_home
        or not isinstance(raw_session_id, str)
        or not raw_session_id
        or not isinstance(raw_session_dir, str)
        or not raw_session_dir
        or (raw_agent is not None and not isinstance(raw_agent, str))
    ):
        return None

    home = Path(raw_home)
    directory = Path(raw_session_dir)
    if type(version) is int and version == 8 and legacy_home is not None and home == legacy_home:
        # The legacy path is used only lexically. Do not open it or probe its lease.
        parts = directory.relative_to(legacy_home / "sessions").parts
        if _is_session_path(parts, raw_session_id):
            raise LegacyHcTerminalBinding(raw_session_id, top_level=len(parts) == 1)
    if (
        type(version) is not int
        or version != 9
        or not isinstance(instance, str)
        or not re.fullmatch("[0-9a-f]{32}", instance)
        or not isinstance(digest, str)
        or not re.fullmatch("[0-9a-f]{64}", digest)
    ):
        return None

    return HcTerminalPointer(
        core_id=core_id,
        terminal_id=terminal_id,
        home_dir=home,
        session_id=raw_session_id,
        session_dir=directory,
        agent_name=raw_agent,
        trace_context=read_context(raw.get("trace")),
        instance=instance,
        owner_digest=digest,
    )


def remove_terminal_pointer(
    core_id: str,
    terminal_id: str,
    *,
    expected_session_id: str,
    expected_instance: str,
    expected_owner_digest: str,
) -> None:
    """Best-effort removal of a terminal pointer on clean session close."""
    try:
        # A newer owner can rebind the same terminal even with an identical ID.
        with _pointer_file(core_id, terminal_id, writer=True) as (target, folder):
            current = _decode_pointer(core_id, terminal_id, _read_private_record(target, folder))
            if (
                current is None
                or current.session_id != expected_session_id
                or current.instance != expected_instance
                or current.owner_digest != expected_owner_digest
            ):
                return
            if folder is None:
                target.unlink(missing_ok=True)
            else:
                from .journal import _files

                _files.unlink(target.name, dir_fd=folder)
    except (OSError, ValueError):
        pass
