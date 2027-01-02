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
import tempfile
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from filelock import FileLock

from fast_agent.core.logging.logger import get_logger
from fast_agent.session.atomic_io import atomic_write_json
from fast_agent.session.format import session_root, session_version
from fast_agent.trace.propagation import TraceContext, read_context

if TYPE_CHECKING:
    from fast_agent.session.format import SessionVersion
    from fast_agent.session.locking import SessionLockStore

logger = get_logger(__name__)

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True, slots=True)
class HcTerminalPointer:
    """Published location of the active session bound to an ``hc`` terminal."""

    core_id: str
    terminal_id: str
    home_dir: Path
    session_id: str
    session_dir: Path
    agent_name: str | None = None
    trace_context: TraceContext | None = None
    format_version: SessionVersion = 8
    instance: str | None = None
    owner_digest: str | None = None

    def store_root(self, home: Path) -> Path:
        """Accept only a canonical top-level or nested session in the requested home."""
        root = session_root(home, self.format_version)
        parts = self.session_dir.relative_to(root).parts
        if (
            self.home_dir != home
            or len(parts) % 2 != 1
            or parts[-1] != self.session_id
            or any(name != "children" for name in parts[1::2])
            or any(name.startswith(".") or not _is_safe_segment(name) for name in parts[::2])
            or self.session_dir.resolve(strict=True) != self.session_dir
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
    hc_name: str | None = None
    parent_terminal_id: str | None = None
    core_id: str | None = None
    parent_model: str | None = None
    trace_context: TraceContext | None = None
    format_version: SessionVersion = field(default_factory=session_version)
    instance: str | None = None
    owner_digest: str | None = None


def owner_digest(token: str) -> str:
    """Bind the hint to this lease without publishing its token."""
    return sha256(token.encode()).hexdigest()


def _read_private_record(path: Path) -> object:
    try:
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
    owner = SessionOwner.from_dict(_read_private_record(locks.directory / f"{key}.owner.json"))
    return owner is not None and owner_digest(owner.token) == expected


def _is_safe_segment(value: str) -> bool:
    return bool(value) and value not in {".", ".."} and bool(_SAFE_SEGMENT_RE.fullmatch(value))


def _ensure_private_dir(path: Path) -> Path | None:
    """Ensure ``path`` exists and, on POSIX, is owned by the current uid."""
    try:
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


def _pointer_root() -> Path | None:
    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg_runtime:
        base = _ensure_private_dir(Path(xdg_runtime) / "fast-agent")
    else:
        uid_suffix = str(os.getuid()) if os.name == "posix" else "user"
        base = _ensure_private_dir(Path(tempfile.gettempdir()) / f"fast-agent-{uid_suffix}")
    if base is None:
        return None
    return _ensure_private_dir(base / "hc-terminals")


def terminal_pointer_path(core_id: str, terminal_id: str) -> Path | None:
    """Return the pointer file path for ``(core_id, terminal_id)``, or None if unsafe."""
    if not _is_safe_segment(core_id) or not _is_safe_segment(terminal_id):
        return None
    root = _pointer_root()
    if root is None:
        return None
    core_dir = _ensure_private_dir(root / core_id)
    if core_dir is None:
        return None
    return core_dir / f"{terminal_id}.json"


def write_terminal_pointer(pointer: HcTerminalPointer) -> Path | None:
    """Atomically publish the active session pointer for an ``hc`` terminal."""
    target = terminal_pointer_path(pointer.core_id, pointer.terminal_id)
    if target is None:
        return None

    payload: dict[str, object] = {
        "core_id": pointer.core_id,
        "terminal_id": pointer.terminal_id,
        "home_dir": str(pointer.home_dir.resolve()),
        "session_id": pointer.session_id,
        "session_dir": str(pointer.session_dir.resolve()),
        "agent_name": pointer.agent_name,
        "format_version": pointer.format_version,
        "instance": pointer.instance,
        "owner_digest": pointer.owner_digest,
    }
    if pointer.trace_context is not None:
        payload["trace"] = pointer.trace_context.to_dict()
    try:
        with FileLock(target.with_suffix(".lock"), timeout=2):
            atomic_write_json(target, payload, indent=2, mode=0o600)
        return target
    except OSError as exc:
        logger.debug(
            "Failed to write hc terminal pointer", data={"path": str(target), "error": str(exc)}
        )
        return None


def read_terminal_pointer(core_id: str, terminal_id: str) -> HcTerminalPointer | None:
    """Read a published terminal pointer, returning None if missing or malformed."""
    target = terminal_pointer_path(core_id, terminal_id)
    if target is None:
        return None
    raw = _read_private_record(target)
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
        type(version) is not int
        or version not in (8, 9)
        or (version == 8 and instance is not None)
        or (
            version == 9
            and (not isinstance(instance, str) or not re.fullmatch("[0-9a-f]{32}", instance))
        )
        or (version == 9 and digest is None)
        or (
            digest is not None
            and (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest))
        )
        or raw_core != core_id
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

    return HcTerminalPointer(
        core_id=core_id,
        terminal_id=terminal_id,
        home_dir=Path(raw_home),
        session_id=raw_session_id,
        session_dir=Path(raw_session_dir),
        agent_name=raw_agent,
        trace_context=read_context(raw.get("trace")),
        format_version=9 if version == 9 else 8,
        instance=instance,
        owner_digest=digest,
    )


def remove_terminal_pointer(
    core_id: str,
    terminal_id: str,
    *,
    expected_session_id: str | None = None,
    expected_format_version: SessionVersion = 8,
    expected_instance: str | None = None,
    expected_owner_digest: str | None = None,
) -> None:
    """Best-effort removal of a terminal pointer on clean session close."""
    target = terminal_pointer_path(core_id, terminal_id)
    if target is None or not target.exists():
        return
    try:
        # A newer owner can rebind the same terminal even with an identical ID.
        with FileLock(target.with_suffix(".lock"), timeout=2):
            current = read_terminal_pointer(core_id, terminal_id)
            if (
                current is None
                or (expected_session_id is not None and current.session_id != expected_session_id)
                or current.format_version != expected_format_version
                or current.instance != expected_instance
                or current.owner_digest != expected_owner_digest
            ):
                return
            target.unlink(missing_ok=True)
    except OSError:
        pass
