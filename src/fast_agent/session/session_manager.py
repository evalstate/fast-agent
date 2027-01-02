"""Session management for fast-agent.

Provides crash-safe, lease-enforced persistence and lifecycle management for
conversation sessions in the fast-agent home.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import json
import os
import pathlib
import re
import secrets
import shutil
import string
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from filelock import FileLock, Timeout

from fast_agent.constants import DEFAULT_HOME_DIR
from fast_agent.core.exit_status import block_fast_exit
from fast_agent.core.logging.logger import get_logger
from fast_agent.paths import resolve_home_paths
from fast_agent.ptc.context_blocks import user_authored_text
from fast_agent.session.atomic_io import (
    atomic_stage_bytes,
    atomic_write_bytes,
    atomic_write_json,
    checkpoint_file,
)
from fast_agent.session.format import SessionVersion, is_journal, session_root, session_version
from fast_agent.session.history_agent import HistoryAgent
from fast_agent.session.journal import application, local, retention, wire
from fast_agent.session.journal.messages import MessageChecks
from fast_agent.session.journal.storage import Journal
from fast_agent.session.locking import (
    SessionBusyError,
    SessionCheckpointBusyError,
    SessionClosedError,
    SessionLockStore,
    SessionOwner,
    SessionOwnerLease,
)
from fast_agent.session.ptc_checkpoint import HelperScope, read_store
from fast_agent.session.snapshot import (
    PtcStoreProvider,
    SessionChildLinkSnapshot,
    SessionExecutionSnapshot,
    SessionExecutionStatus,
    SessionReasoningChoice,
    SessionSnapshot,
    SessionTerminalAttachmentSnapshot,
    StoredSession,
    capture_git_snapshot_for_cwd,
    capture_save_stage1,
    clone_session_snapshot_for_fork,
    load_session_snapshot,
    merge_save_stage3_snapshot,
    normalize_utc_datetime,
    seed_session_snapshot,
    session_receipt_watermark,
    set_session_receipt_watermark,
)
from fast_agent.session.subagent_runs import (
    SUBAGENT_ALIAS_KEY,
    SUBAGENT_LABEL_KEY,
    SUBAGENT_ORDINAL_KEY,
    SUBAGENT_TASK_PREVIEW_KEY,
    format_subagent_alias,
)
from fast_agent.session.terminal_pointers import (
    HcTerminalPointer,
    owner_digest,
    owner_matches,
    remove_terminal_pointer,
    write_terminal_pointer,
)
from fast_agent.session.trajectory import TRAJECTORIES_DIR, TrajectoryRecord, save_trajectory_record
from fast_agent.utils.async_utils import run_coroutine
from fast_agent.utils.text import strip_to_none

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

    from fast_agent.interfaces import AgentProtocol, FastAgentLLMProtocol
    from fast_agent.llm.turn_summary import TurnCosts
    from fast_agent.ptc.store import SandboxStore
    from fast_agent.session.hydrator import SessionHydrationResult, SessionHydrationWarning
    from fast_agent.session.identity import SessionSaveIdentity
    from fast_agent.session.journal.managed_turn import Managed
    from fast_agent.session.journal.records import BranchSelected, Rewind
    from fast_agent.trace.propagation import TraceContext
    from fast_agent.types import PromptMessageExtended

logger = get_logger(__name__)

SESSION_ID_LENGTH = 6
SESSION_ID_ALPHABET = string.ascii_letters + string.digits
SESSION_TIMESTAMP_FORMAT = "%y%m%d%H%M"
SESSION_ID_PATTERN = re.compile(
    rf"^(?:[A-Za-z0-9]{{{SESSION_ID_LENGTH}}}|\d{{10}}-[A-Za-z0-9]{{{SESSION_ID_LENGTH}}})$"
)
HISTORY_PREFIX = "history_"
HISTORY_SUFFIX = ".json"
HISTORY_PREVIOUS_SUFFIX = "_previous.json"
LAST_USER_PROMPT_LIMIT = 200
_COMMIT_LOCK_RETRY_DEADLINE_S = 1.0
_COMMIT_LOCK_INITIAL_DELAY_S = 0.01
_COMMIT_LOCK_MAX_DELAY_S = 0.1


class HandleState(StrEnum):
    """Lifecycle state for an owned ``Session`` capability handle (Machine A)."""

    OPEN = "open"
    DRAINING = "draining"
    ABORTED = "aborted"
    CLOSED = "closed"


def session_metadata_title(metadata: Mapping[str, object] | None) -> str | None:
    """Extract the first displayable title or preview from a metadata mapping."""
    if metadata is None:
        return None
    for key in ("title", "label", "first_user_preview"):
        value = metadata.get(key)
        if isinstance(value, str) and (normalized := " ".join(value.split())):
            return normalized
    return None


def _normalized_home_override(cwd: pathlib.Path) -> str | None:
    """Return the active fast-agent home override as an absolute path string when set."""
    from fast_agent.home import resolve_fast_agent_home

    home = resolve_fast_agent_home(cwd=cwd)
    if home is None or home.source == "default":
        return None
    return str(home.path)


def _session_home_override(
    *,
    cwd: pathlib.Path,
    explicit_cwd: bool,
    home_override: str | pathlib.Path | None,
    respect_env_override: bool,
) -> str | pathlib.Path | None:
    if home_override is not None or not respect_env_override:
        return home_override

    from fast_agent.config import get_settings

    settings = get_settings()
    if settings.home is not None:
        return settings.home

    home_override = _normalized_home_override(cwd)
    if home_override is not None:
        return home_override

    if explicit_cwd and settings.home is None and settings._fast_agent_home_source == "default":
        return DEFAULT_HOME_DIR

    return None


_JOURNAL_ID = re.compile(r"[0-9a-f]{32}")
_JOURNAL_SELECTOR = re.compile(
    r"(?:j[0-9a-f]{6}(?:[0-9a-f]{2})?|[0-9a-f]{8,31})", re.IGNORECASE | re.ASCII
)


def journal_selector_prefix(selector: str) -> str | None:
    """Recognize ordinary CLI journal selectors, never plain numeric ordinals."""
    if selector.isdigit() or not _JOURNAL_SELECTOR.fullmatch(selector):
        return None
    return selector.lower().removeprefix("j")


def display_session_name(name: str, *, session_format: SessionVersion = 9) -> str:
    """Show generated IDs compactly, keeping numeric journal prefixes distinct from ordinals."""
    if session_format == 9 and _JOURNAL_ID.fullmatch(name):
        return f"j{name[:6]}"
    if SESSION_ID_PATTERN.match(name) and "-" in name:
        label = name.split("-", 1)[1]
        # A migrated numeric suffix could select an unrelated ordinal.
        return name if label.isdigit() else label
    return name


def is_session_pinned(target: StoredSession | Session | SessionSnapshot) -> bool:
    """Return True if the session or snapshot is marked as pinned."""
    if isinstance(target, SessionSnapshot):
        return target.is_pinned
    return target.snapshot.is_pinned


def _sanitize_component(name: str, limit: int = 100) -> str:
    """Sanitize a name for filesystem safety."""
    name = name.replace(" ", "_").replace("/", "_").replace("\\", "_")
    name = "".join(c for c in name if c.isalnum() or c in "_-.")
    return name[:limit] or "agent"


def ptc_store_filename(agent_name: str) -> str:
    """The per-agent checkpoint for PTC data and optional session helpers."""
    return f"ptc_store_{_sanitize_component(agent_name)}.json"


def _extract_history_agent(filename: str) -> str:
    """Extract agent name from a history filename."""
    if filename.startswith(HISTORY_PREFIX) and filename.endswith(HISTORY_SUFFIX):
        agent_name = filename[len(HISTORY_PREFIX) : -len(HISTORY_SUFFIX)]
        agent_name = agent_name.removesuffix("_previous")
        return agent_name or "agent"
    return pathlib.Path(filename).stem


def _normalize_explicit_session_id(session_id: str | None) -> str | None:
    """Return a stripped, path-safe explicit session id or None."""
    requested_id = strip_to_none(session_id)
    if requested_id is None:
        return None
    if "/" in requested_id or "\\" in requested_id:
        return None
    if pathlib.Path(requested_id).name != requested_id:
        return None
    if requested_id in {".", ".."} or requested_id.startswith("."):
        return None
    return requested_id


def _resolve_contained_session_file(
    root_dir: pathlib.Path,
    rel_path: str,
    *,
    must_exist: bool,
) -> pathlib.Path:
    """Resolve a relative session file path strictly contained inside root_dir without symlinks."""
    if not rel_path or "\x00" in rel_path or "\\" in rel_path:
        raise ValueError(f"Invalid session file path: {rel_path!r}")
    rel = pathlib.Path(rel_path)
    if rel.is_absolute() or rel_path.startswith("/"):
        raise ValueError(f"Session file path must be relative: {rel_path!r}")
    if not rel.parts or any(part in {"", ".", ".."} for part in rel.parts):
        raise ValueError(f"Session file path must not traverse directories: {rel_path!r}")

    root_resolved = root_dir.resolve()
    current = root_dir
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Session file path must not traverse symlinks: {rel_path!r}")

    resolved = current.resolve()
    if resolved == root_resolved or not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Session file path escapes session directory: {rel_path!r}")
    if must_exist and not resolved.is_file():
        raise ValueError(f"Session file does not exist: {rel_path!r}")
    return resolved


def _first_user_preview(messages: list["PromptMessageExtended"], limit: int = 240) -> str | None:
    for message in messages:
        if message.role != "user":
            continue
        if message.is_template or message.tool_results:
            continue
        text = " ".join(user_authored_text(message.content).split())
        if not text:
            continue
        return text[:limit]
    return None


def normalize_user_prompt(value: object, limit: int = LAST_USER_PROMPT_LIMIT) -> str | None:
    if isinstance(value, str):
        text = value
    else:
        content = getattr(value, "content", None)
        blocks = content if isinstance(content, list) else [content] if content is not None else []
        text = user_authored_text(blocks)
    normalized = " ".join(text.split())
    return normalized[:limit] if normalized else None


def _last_user_prompt(
    messages: list["PromptMessageExtended"],
    limit: int = LAST_USER_PROMPT_LIMIT,
) -> str | None:
    for message in reversed(messages):
        if message.role != "user":
            continue
        if message.is_template or message.tool_results:
            continue
        if prompt := normalize_user_prompt(message, limit):
            return prompt
    return None


def get_session_history_window() -> int:
    """Return the configured session history window size."""
    from fast_agent.config import DEFAULT_SESSION_HISTORY_WINDOW, get_settings

    try:
        settings = get_settings()
        value = settings.session_history_window
        if isinstance(value, bool):
            return DEFAULT_SESSION_HISTORY_WINDOW
        if isinstance(value, int):
            return value
        return int(value)
    except Exception:
        return DEFAULT_SESSION_HISTORY_WINDOW


def apply_session_window(
    sessions: "Sequence[StoredSession]",
    limit: int | None = None,
) -> list[StoredSession]:
    """Apply the session list window while preserving pinned overflow entries.

    The primary list remains the newest ``limit`` sessions by ``last_activity``. Any
    pinned sessions that would otherwise fall outside the window are appended at the
    bottom so they remain visible/selectable.
    """
    session_list = list(sessions)
    if not session_list:
        return []

    if limit is None:
        limit = get_session_history_window()

    if limit <= 0:
        return session_list

    visible = list(session_list[:limit])
    visible_ids = {session.session_id for session in visible}
    overflow_pinned = [
        session
        for session in session_list[limit:]
        if is_session_pinned(session) and session.session_id not in visible_ids
    ]
    return visible + overflow_pinned


def summarize_session_histories(session: StoredSession | Session) -> dict[str, int]:
    """Summarize available histories for a session by agent name."""
    if is_journal(session.directory):
        from fast_agent.session.journal.catalog import Pinned

        with retention.reading(session.directory):
            snapshot = application.read_snapshot(session.directory)
            return {name: len(Pinned(snapshot, name).messages()) for name in snapshot.view.agents}
    history_files = list(session.snapshot.history_files)
    if not history_files:
        history_files = [path.name for path in session.directory.glob("history_*.json")]

    summary: dict[str, int] = {}
    for filename in history_files:
        if filename.endswith(HISTORY_PREVIOUS_SUFFIX):
            continue
        path = session.directory / filename
        if not path.exists():
            continue

        agent_name = _extract_history_agent(filename)
        try:
            from fast_agent.mcp.prompt_serialization import load_messages

            summary[agent_name] = len(load_messages(str(path)))
        except Exception as exc:
            logger.warning(
                "Failed to summarize session history",
                data={"session": session.session_id, "file": filename, "error": str(exc)},
            )
    return summary


@dataclass(frozen=True)
class ResumeSessionAgentsResult:
    """Structured result for SessionManager.resume_session_agents."""

    session: Session | StoredSession
    loaded: dict[str, pathlib.Path]
    missing_agents: list[str]
    usage_notices: list[str] = field(default_factory=list)
    warnings: list[SessionHydrationWarning] = field(default_factory=list)
    active_agent: str | None = None


@dataclass(frozen=True, slots=True)
class SessionDeleteResult:
    """Detailed persisted session deletion outcome."""

    session_id: str
    status: Literal["deleted", "not_found", "invalid", "busy", "pinned", "error"]
    owner: SessionOwner | None = None

    @property
    def deleted(self) -> bool:
        return self.status == "deleted"


@dataclass(frozen=True, slots=True)
class SessionPruneResult:
    """Detailed persisted session pruning outcome."""

    removed: int
    busy: tuple[SessionDeleteResult, ...] = ()


def _read_profile(
    directory: pathlib.Path, *, workspace: pathlib.Path | None = None
) -> SessionSnapshot:
    if is_journal(directory):
        return application.read_profile(directory, workspace=workspace)
    with (directory / "session.json").open(encoding="utf-8") as handle:
        return load_session_snapshot(json.load(handle))


def _is_directory_user_visible(
    session_dir: pathlib.Path, *, listed_snapshot: SessionSnapshot | None = None
) -> bool:
    """Evaluate whether a session directory contains user-visible content on disk."""
    if not session_dir.is_dir():
        return False
    snapshot = listed_snapshot
    if snapshot is None and (session_dir / "session.json").is_file():
        try:
            snapshot = _read_profile(session_dir)
        except Exception:
            return True
    if snapshot is not None and not snapshot.is_empty:
        return True
    trajectory_dir = session_dir / TRAJECTORIES_DIR
    if trajectory_dir.is_dir() and any(trajectory_dir.iterdir()):
        return True
    children_dir = session_dir / "children"
    if children_dir.is_dir() and any(children_dir.iterdir()):
        return True
    for entry in session_dir.iterdir():
        if entry.name == "session.json" or entry.name.startswith("."):
            continue
        if entry.is_file():
            return True
    return False


def latest_history_path_for_session(
    directory: pathlib.Path,
    snapshot: SessionSnapshot | None,
    agent_name: str | None = None,
) -> pathlib.Path | None:
    """Return the latest persisted history path for ``agent_name`` or the active agent."""
    if is_journal(directory):
        return None  # No mutable history filename (including any stale lookalike files).
    agents = snapshot.continuation.agents if snapshot is not None else {}
    if agent_name is not None:
        agent_snap = agents.get(agent_name)
        if agent_snap is not None and agent_snap.history_file:
            candidate = directory / agent_snap.history_file
            if candidate.is_file():
                return candidate
        direct = directory / f"{HISTORY_PREFIX}{_sanitize_component(agent_name)}{HISTORY_SUFFIX}"
        return direct if direct.is_file() else None

    active = snapshot.continuation.active_agent if snapshot is not None else None
    if active is not None:
        agent_snap = agents.get(active)
        if agent_snap is not None and agent_snap.history_file:
            candidate = directory / agent_snap.history_file
            if candidate.is_file():
                return candidate

    candidates = [
        path
        for path in directory.glob(f"{HISTORY_PREFIX}*{HISTORY_SUFFIX}")
        if not path.name.endswith(HISTORY_PREVIOUS_SUFFIX) and path.is_file()
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


async def _run_cancellable_thread[T](
    cancel_event: threading.Event,
    fn: Callable[..., T],
    *args: Any,
    on_cancel_result: Callable[[T], None] | None = None,
    **kwargs: Any,
) -> T:
    """Run ``fn`` in a worker thread, owning its executor future until the thread exits on cancellation."""
    loop = asyncio.get_running_loop()
    exec_fut = loop.run_in_executor(None, functools.partial(fn, *args, **kwargs))
    try:
        return await asyncio.shield(exec_fut)
    except BaseException:
        cancel_event.set()
        while not exec_fut.done():
            with contextlib.suppress(BaseException):
                await asyncio.shield(exec_fut)
        if on_cancel_result is not None and not exec_fut.cancelled():
            with contextlib.suppress(BaseException):
                result = exec_fut.result()
                on_cancel_result(result)
        raise


def _cancel_future(fut: asyncio.Future[None]) -> None:
    if not fut.done():
        fut.cancel()


def _resolve_future(fut: asyncio.Future[None]) -> None:
    if not fut.done():
        fut.set_result(None)


class _SaveGate:
    """Loop-safe per-handle FIFO & lifecycle gate (Machine C, P1-6).

    Never binds an event loop across idle periods: each contending coroutine
    registers a ``Future`` bound to its own running loop.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: HandleState = HandleState.OPEN
        self._active: bool = False
        self._aux_ops: int = 0
        self._deleting: bool = False
        self._waiters: deque[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = deque()
        self._idle_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []
        self._on_idle_callback: Callable[[], None] | None = None
        self.cancel_event = threading.Event()
        self._active_save_cancel: threading.Event | None = None

    @property
    def state(self) -> HandleState:
        with self._lock:
            return self._state

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._active or bool(self._waiters) or self._aux_ops > 0

    @property
    def is_deleting(self) -> bool:
        with self._lock:
            return self._deleting

    def _is_idle_locked(self) -> bool:
        return not self._active and not self._waiters and self._aux_ops == 0

    def can_commit(self) -> bool:
        with self._lock:
            return (
                self._state in {HandleState.OPEN, HandleState.DRAINING}
                and not self.cancel_event.is_set()
                and not self._deleting
            )

    def set_active_save_cancel(self, event: threading.Event | None) -> None:
        with self._lock:
            self._active_save_cancel = event
            if event is not None and self.cancel_event.is_set():
                event.set()

    def _notify_idle_waiters_locked(self) -> None:
        if not self._idle_waiters:
            return
        waiters = list(self._idle_waiters)
        self._idle_waiters.clear()
        for loop, fut in waiters:
            if fut.done():
                continue
            try:
                loop.call_soon_threadsafe(_resolve_future, fut)
            except RuntimeError:
                pass

    def _maybe_take_idle_callback_locked(self) -> Callable[[], None] | None:
        if not self._is_idle_locked():
            return None
        self._notify_idle_waiters_locked()
        if not self._deleting and self._state in {HandleState.ABORTED, HandleState.DRAINING}:
            callback = self._on_idle_callback
            self._on_idle_callback = None
            return callback
        return None

    def _cancel_waiters_locked(self) -> None:
        while self._waiters:
            loop, fut = self._waiters.popleft()
            if fut.done():
                continue
            try:
                loop.call_soon_threadsafe(_cancel_future, fut)
            except RuntimeError:
                pass

    def _deliver_slot(self, fut: asyncio.Future[None]) -> None:
        if not fut.done():
            fut.set_result(None)
            return
        # Waiter was cancelled before delivery; pass the baton immediately.
        self.exit_save()

    def _wake_next_locked(self) -> Callable[[], None] | None:
        while self._waiters:
            loop, fut = self._waiters.popleft()
            if fut.done():
                continue
            try:
                loop.call_soon_threadsafe(self._deliver_slot, fut)
                return None
            except RuntimeError:
                continue
        self._active = False
        return self._maybe_take_idle_callback_locked()

    def enter_aux_op(self, *, allow_draining: bool = False) -> bool:
        with self._lock:
            allowed = (
                {HandleState.OPEN, HandleState.DRAINING} if allow_draining else {HandleState.OPEN}
            )
            if self._state not in allowed or self._deleting:
                return False
            self._aux_ops += 1
            return True

    def exit_aux_op(self) -> None:
        callback: Callable[[], None] | None = None
        with self._lock:
            if self._aux_ops > 0:
                self._aux_ops -= 1
            callback = self._maybe_take_idle_callback_locked()
        if callback is not None:
            callback()

    async def enter_save(self) -> bool:
        entry: tuple[asyncio.AbstractEventLoop, asyncio.Future[None]] | None = None
        with self._lock:
            if self._state is not HandleState.OPEN or self._deleting:
                return False
            if not self._active and not self._waiters:
                self._active = True
                return True
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[None] = loop.create_future()
            entry = (loop, fut)
            self._waiters.append(entry)

        assert entry is not None
        _, fut = entry
        try:
            await fut
        except asyncio.CancelledError:
            release_slot = False
            callback: Callable[[], None] | None = None
            with self._lock:
                if entry in self._waiters:
                    self._waiters.remove(entry)
                    callback = self._maybe_take_idle_callback_locked()
                elif fut.done() and not fut.cancelled():
                    # _deliver_slot already handed us the active slot.
                    release_slot = True
            if release_slot:
                self.exit_save()
            elif callback is not None:
                callback()
            raise

        with self._lock:
            if (
                self._state in {HandleState.ABORTED, HandleState.CLOSED}
                or self.cancel_event.is_set()
                or self._deleting
            ):
                pass
            else:
                return True
        self.exit_save()
        return False

    def exit_save(self) -> None:
        callback: Callable[[], None] | None = None
        with self._lock:
            if self._state in {HandleState.ABORTED, HandleState.CLOSED}:
                self._cancel_waiters_locked()
                self._active = False
                callback = self._maybe_take_idle_callback_locked()
            else:
                callback = self._wake_next_locked()
        if callback is not None:
            callback()

    async def wait_idle(self) -> None:
        while True:
            with self._lock:
                if self._is_idle_locked():
                    return
                loop = asyncio.get_running_loop()
                fut: asyncio.Future[None] = loop.create_future()
                entry = (loop, fut)
                self._idle_waiters.append(entry)
            try:
                await fut
            except asyncio.CancelledError:
                with self._lock:
                    if entry in self._idle_waiters:
                        self._idle_waiters.remove(entry)
                raise

    async def begin_drain(self) -> bool:
        with self._lock:
            if self._state is HandleState.OPEN:
                self._state = HandleState.DRAINING
            elif self._state is HandleState.CLOSED:
                return False
        await self.wait_idle()
        with self._lock:
            return self._state is HandleState.DRAINING and not self._deleting

    def defer_drain_close(self, on_idle: Callable[[], None]) -> bool:
        """Transition OPEN -> DRAINING; return True if already idle, else invoke ``on_idle`` when drained."""
        with self._lock:
            if self._state is HandleState.CLOSED:
                return True
            if self._state is HandleState.ABORTED:
                if self._deleting:
                    return False
                if self._is_idle_locked():
                    return True
                self._on_idle_callback = on_idle
                return False
            if self._state is HandleState.OPEN:
                self._state = HandleState.DRAINING
            if self._is_idle_locked():
                return True
            self._on_idle_callback = on_idle
            return False

    def begin_delete(self) -> None:
        """Hold the owner lease while aborting writers and deleting the session directory."""
        with self._lock:
            self._deleting = True
            if self._state is not HandleState.CLOSED:
                self._state = HandleState.ABORTED
            self.cancel_event.set()
            if self._active_save_cancel is not None:
                self._active_save_cancel.set()
            self._cancel_waiters_locked()
            self._on_idle_callback = None

    def finish_delete(self, *, on_idle: Callable[[], None]) -> bool:
        """Release the delete hold; return True if idle now, else invoke ``on_idle`` when writers exit."""
        with self._lock:
            self._deleting = False
            if self._state is HandleState.CLOSED:
                return False
            if self._is_idle_locked():
                self._notify_idle_waiters_locked()
                return True
            self._on_idle_callback = on_idle
            return False

    def abort(self, *, on_idle: Callable[[], None] | None = None) -> bool:
        """Transition to ABORTED, cancel queued waiters, and return True if idle immediately."""
        with self._lock:
            if self._state is HandleState.CLOSED:
                return True
            self._state = HandleState.ABORTED
            self.cancel_event.set()
            if self._active_save_cancel is not None:
                self._active_save_cancel.set()
            self._cancel_waiters_locked()
            if self._deleting:
                return False
            if self._is_idle_locked():
                self._notify_idle_waiters_locked()
                return True
            if on_idle is not None:
                self._on_idle_callback = on_idle
            return False

    def mark_closed(self) -> None:
        with self._lock:
            self._state = HandleState.CLOSED
            self._deleting = False
            self.cancel_event.set()
            if self._active_save_cancel is not None:
                self._active_save_cancel.set()
            self._cancel_waiters_locked()
            self._on_idle_callback = None
            self._notify_idle_waiters_locked()


class Session:
    """Leased capability handle to an owned persisted session (INV-2)."""

    def __init__(
        self,
        snapshot: SessionSnapshot,
        directory: pathlib.Path,
        *,
        manager: SessionManager,
        lease: SessionOwnerLease,
        journal: Journal | None = None,
    ) -> None:
        self.journal = journal
        self._journal_turns: set[str] = set()
        self._journal_moving = False
        self._journal_usage_seed: dict[str, tuple[object, int]] = {}
        self._message_checks = MessageChecks()
        # A failed seal can only be retried with the exact, trusted live capture.
        self._journal_unsealed: dict[str, tuple[str, str]] = {}
        self.format_version = manager.format_version
        self._snapshot: SessionSnapshot = snapshot
        self.directory: pathlib.Path = directory.resolve()
        self._manager: SessionManager = manager
        self._lease: SessionOwnerLease | None = lease
        self._gate = _SaveGate()
        self._commit_lock = threading.RLock()
        self._close_lock = threading.RLock()
        self._close_task: asyncio.Task[None] | None = None
        self._close_done_event = threading.Event()
        self._close_error: BaseException | None = None
        self._deleted: bool = False
        self._last_save_prompt: str | None = snapshot.metadata.last_user_prompt
        self._reasoning_choices: dict[str, SessionReasoningChoice] = {}
        self._saved_ptc_stores: dict[str, tuple[weakref.ref[SandboxStore], int]] = {}

    def enter_auxiliary_write(self) -> None:
        """Admit a non-history write/child op while the handle is OPEN (INV-2, INV-3)."""
        if not self._gate.enter_aux_op(allow_draining=False):
            raise SessionClosedError(self.session_id)

    def exit_auxiliary_write(self) -> None:
        """Release a previously admitted auxiliary write/child op."""
        self._gate.exit_aux_op()

    @property
    def session_id(self) -> str:
        return self._snapshot.session_id

    @property
    def snapshot(self) -> SessionSnapshot:
        return self._snapshot

    @property
    def state(self) -> HandleState:
        return self._gate.state

    @property
    def manager(self) -> SessionManager:
        return self._manager

    def _staging_dir(self) -> pathlib.Path:
        return self._manager.base_dir / ".staging"

    def _default_save_identity(self) -> "SessionSaveIdentity":
        from fast_agent.session.identity import SessionSaveIdentity

        cwd_value = self._snapshot.continuation.cwd
        session_cwd = pathlib.Path(cwd_value) if cwd_value else None
        return SessionSaveIdentity(
            manager=self._manager,
            session=self,
            created=False,
            acp_session_id=self._snapshot.continuation.lineage.acp_session_id,
            session_cwd=session_cwd,
            session_store_scope="workspace",
            session_store_cwd=self._manager.workspace_dir,
        )

    def _read_disk_snapshot(self) -> SessionSnapshot:
        if self.journal is not None:
            return application.profile(self.journal.snapshot)
        return _read_profile(self.directory)

    async def _acquire_checkpoint_lock_async(self) -> FileLock:
        deadline = time.monotonic() + _COMMIT_LOCK_RETRY_DEADLINE_S
        delay = _COMMIT_LOCK_INITIAL_DELAY_S
        lock = self._manager._locks.auxiliary(self.directory, "checkpoint", timeout=0)
        while True:
            try:
                lock.acquire()
                return lock
            except Timeout as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._gate.can_commit():
                    raise SessionCheckpointBusyError(self.session_id) from exc
                await asyncio.sleep(min(delay, remaining))
                delay = min(delay * 2, _COMMIT_LOCK_MAX_DELAY_S)

    async def save_history(
        self,
        agent: AgentProtocol,
        filename: str | None = None,
        *,
        agent_registry: Mapping[str, AgentProtocol] | None = None,
        identity: "SessionSaveIdentity | None" = None,
        resolved_prompts: Mapping[str, str] | None = None,
        checkpoint: bool = False,
        _journal_base: Managed | None = None,
    ) -> str | None:
        """Persist an agent's history and snapshot via the 4-stage pipeline (Machine B)."""
        if self.state is not HandleState.OPEN:
            return None

        # --- Stage 1 (CAPTURED): pure in-memory, 0 disk I/O, 0 git subprocesses ---
        # v9 freezes its own canonical bytes below, before yielding. In-turn
        # metadata saves only need the two text previews, never a second transcript.
        messages = agent.message_history
        if self.journal is None:
            messages = [message.model_copy(deep=True) for message in messages]
        first_preview = _first_user_preview(messages)
        last_user_prompt = _last_user_prompt(messages)

        rotate = filename is None
        target_filename = (
            f"{HISTORY_PREFIX}{_sanitize_component(agent.name)}{HISTORY_SUFFIX}"
            if filename is None
            else filename
        )

        ptc_agent_name = agent.name
        ptc_fname = ptc_store_filename(ptc_agent_name)
        ptc_store: SandboxStore | None = (
            agent.ptc_store if isinstance(agent, PtcStoreProvider) else None
        )
        ptc_state: str | None = None
        functions: str | None = None
        ptc_unlink = False
        ptc_revision: int | None = None
        if ptc_store is not None and self.journal is None:
            saved_entry = self._saved_ptc_stores.get(ptc_agent_name)
            rev = ptc_store.revision
            if saved_entry is None or saved_entry[0]() is not ptc_store or saved_entry[1] != rev:
                ptc_revision = rev
                functions = ptc_store.function_state
                if ptc_store.has_state:
                    ptc_state = ptc_store.to_state()
                else:
                    ptc_unlink = True

        effective_identity = identity or self._default_save_identity()
        previous_choice = self._reasoning_choices.get(agent.name)
        stage1 = capture_save_stage1(
            session=self,
            active_agent=agent,
            agent_registry=agent_registry,
            identity=effective_identity,
            resolved_prompts=resolved_prompts,
            refresh_git=not checkpoint,
        )

        # An explicit choice of the catalog default must still override provider config.
        if (
            previous_choice is not None
            and agent.llm is not None
            and agent.llm.reasoning_effort == previous_choice.setting
        ):
            previous_choice.apply(stage1.saved_agent_snapshot)

        journal_save = None
        if self.journal is not None:
            from fast_agent.session.journal.managed import Save

            if filename is not None:
                raise ValueError("use history export for a named file outside a journal")
            journal_save = Save.freeze(
                self,
                stage1,
                messages,
                ptc_store,
                usage=getattr(agent, "usage_accumulator", None),
                baseline=_journal_base is not None,
            )
            if _journal_base is not None:
                _journal_base.remember_history(journal_save.messages)

        # --- Acquire _SaveGate FIFO slot ---
        entered = await self._gate.enter_save()
        if not entered:
            return None

        save_cancel = threading.Event()
        self._gate.set_active_save_cancel(save_cancel)
        staged_history: pathlib.Path | None = None
        staged_ptc: pathlib.Path | None = None
        try:
            # --- Stage 2 (STAGED): off OS lock ---
            if not self._gate.can_commit():
                return None

            staged_git = None
            if stage1.refresh_git or journal_save is None:
                staged_git = await _run_cancellable_thread(
                    save_cancel,
                    capture_git_snapshot_for_cwd,
                    stage1.git_capture_cwd,
                    refresh=stage1.refresh_git,
                )
            if not self._gate.can_commit():
                return None

            if journal_save is not None:
                from fast_agent.session.journal.runtime import fence

                return await fence(
                    asyncio.to_thread(
                        journal_save.commit,
                        self,
                        staged_git,
                        first_preview,
                        last_user_prompt,
                        previous_choice,
                        checkpoint=checkpoint,
                    )
                )

            export_agent = HistoryAgent(
                agent=agent,
                message_history=messages,
                # An explicit destination can point outside the session directory.
                include_session_transcript=pathlib.Path(target_filename).name == target_filename,
            )
            staging_dir = self._staging_dir()
            staging_dir.mkdir(parents=True, exist_ok=True)
            token = secrets.token_hex(8)
            history_suffix = pathlib.Path(target_filename).suffix or HISTORY_SUFFIX
            history_tmp = (
                staging_dir
                / f".{self.session_id}.{_sanitize_component(target_filename)}.tmp-{token}{history_suffix}"
            )
            staged_history = history_tmp

            from fast_agent.history.history_exporter import HistoryExporter

            export_save = HistoryExporter.save
            save_params = inspect.signature(export_save).parameters
            if "cancelled" in save_params or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in save_params.values()
            ):
                await export_save(
                    cast("AgentProtocol", export_agent),
                    str(history_tmp),
                    compact=checkpoint,
                    cancelled=save_cancel,
                )
            else:
                await export_save(
                    cast("AgentProtocol", export_agent),
                    str(history_tmp),
                    compact=checkpoint,
                )
            if not self._gate.can_commit():
                return None

            if ptc_state is not None:
                if functions is not None:
                    scope = HelperScope(self.manager.workspace_dir, self.directory, ptc_agent_name)
                    sealed = await _run_cancellable_thread(
                        save_cancel, scope.seal, ptc_state, functions
                    )
                    if sealed is None:
                        # Don't lose ordinary data or cache the failed helper save.
                        ptc_revision = None
                        logger.warning("Session helpers could not be saved: local key unavailable.")
                    else:
                        ptc_state = sealed
                staged_ptc = await _run_cancellable_thread(
                    save_cancel,
                    atomic_stage_bytes,
                    staging_dir,
                    f"{self.session_id}.{ptc_fname}",
                    ptc_state.encode("utf-8"),
                    cancelled=save_cancel,
                    on_cancel_result=lambda path: (
                        path.unlink(missing_ok=True) if isinstance(path, pathlib.Path) else None
                    ),
                )
                if staged_ptc is None or not self._gate.can_commit():
                    return None

            # --- Stage 3 (COMMITTING): bounded retry on checkpoint.lock, then 0 awaits ---
            checkpoint_lock = await self._acquire_checkpoint_lock_async()
            try:
                with self._commit_lock:
                    if not self._gate.can_commit() or not self.directory.is_dir():
                        return None

                    existing_snapshot = self._read_disk_snapshot()
                    target_path = self.directory / target_filename

                    previous_path = (
                        self.directory / f"{target_path.stem}{HISTORY_PREVIOUS_SUFFIX}"
                        if rotate
                        else None
                    )
                    ptc_path = self.directory / ptc_fname
                    # Roll back successful replacements under both locks if any later
                    # operation fails. session.json is the final publication point.
                    with contextlib.ExitStack() as checkpoint_files:
                        checkpoint_files.enter_context(
                            checkpoint_file(target_path, history_tmp, previous=previous_path)
                        )
                        staged_history = None
                        if ptc_unlink or staged_ptc is not None:
                            checkpoint_files.enter_context(checkpoint_file(ptc_path, staged_ptc))
                            staged_ptc = None

                        actual_ptc_file = ptc_fname if ptc_path.is_file() else None
                        committed_snapshot = merge_save_stage3_snapshot(
                            existing_snapshot=existing_snapshot,
                            stage1=stage1,
                            staged_git=staged_git,
                            committed_at=datetime.now(timezone.utc),
                            history_filename=target_filename,
                            ptc_store_file=actual_ptc_file,
                            first_user_preview=first_preview,
                            last_user_prompt=last_user_prompt,
                            prev_handle_last_user_prompt=self._last_save_prompt,
                            checkpoint=checkpoint,
                            live_receipt_watermark=session_receipt_watermark(self),
                        )
                        # Don't overwrite a newer F6 or /model choice made while staging.
                        choice = self._reasoning_choices.get(stage1.saved_agent_name)
                        if choice is not None and choice is not previous_choice:
                            choice.apply(
                                committed_snapshot.continuation.agents[stage1.saved_agent_name]
                            )
                        atomic_write_json(
                            self.directory / "session.json",
                            committed_snapshot.model_dump(mode="json"),
                            indent=2,
                        )

                    # --- Stage 4 (COMMITTED): advance memory caches ONLY after session.json replace ---
                    self._snapshot = committed_snapshot
                    self._last_save_prompt = committed_snapshot.metadata.last_user_prompt
                    if ptc_store is not None and ptc_revision is not None:
                        self._saved_ptc_stores[ptc_agent_name] = (
                            weakref.ref(ptc_store),
                            ptc_revision,
                        )
                    return str(target_path)
            finally:
                checkpoint_lock.release()
        finally:
            save_cancel.set()
            self._gate.set_active_save_cancel(None)
            if staged_history is not None:
                staged_history.unlink(missing_ok=True)
            if staged_ptc is not None:
                staged_ptc.unlink(missing_ok=True)
            self._gate.exit_save()

    async def navigate(self, agent: AgentProtocol, operation: Rewind | BranchSelected) -> None:
        from fast_agent.session.journal.managed import navigate
        from fast_agent.session.journal.runtime import fence

        await fence(navigate(self, agent, operation))

    async def save_trajectory_record(self, record: TrajectoryRecord) -> pathlib.Path:
        """Persist a stateless trajectory record under ``<session>/trajectories``."""
        return await save_trajectory_record(self, record)

    async def wait_for_history_save(self) -> None:
        """Await completion of all currently queued/active history saves."""
        await self._gate.wait_idle()

    def _patch_snapshot_internal(
        self,
        fn: Callable[[SessionSnapshot], None],
        *,
        allow_draining: bool = False,
    ) -> SessionSnapshot:
        """Atomically read-modify-write ``session.json`` under ``checkpoint.lock`` and commit fence."""
        allowed = {HandleState.OPEN, HandleState.DRAINING} if allow_draining else {HandleState.OPEN}
        if not self._gate.enter_aux_op(allow_draining=allow_draining):
            raise SessionClosedError(self.session_id)
        try:
            # The journal worker itself takes checkpoint.lock for publication.
            lock = (
                contextlib.nullcontext()
                if self.journal is not None
                else self._manager._locks.checkpoint(
                    self.directory,
                    timeout=_COMMIT_LOCK_RETRY_DEADLINE_S,
                    session_id=self.session_id,
                )
            )
            with lock:
                with self._commit_lock:
                    if (
                        self.state not in allowed
                        or self._gate.is_deleting
                        or not self.directory.is_dir()
                    ):
                        raise SessionClosedError(self.session_id)
                    draft = self._read_disk_snapshot().model_copy(deep=True)
                    fn(draft)
                    validated = SessionSnapshot.model_validate(draft.model_dump(mode="python"))
                    if self.journal is not None:
                        application.publish(self.journal, validated)
                    else:
                        atomic_write_json(
                            self.directory / "session.json",
                            validated.model_dump(mode="json"),
                            indent=2,
                        )
                    # Advance the cache only after publication succeeds.
                    self._snapshot = validated
                    return validated
        finally:
            self._gate.exit_aux_op()

    def patch_snapshot(self, fn: Callable[[SessionSnapshot], None]) -> SessionSnapshot:
        """Atomically read-modify-write ``session.json`` under ``checkpoint.lock``."""
        return self._patch_snapshot_internal(fn, allow_draining=False)

    def remember_reasoning(self, agent_name: str, llm: FastAgentLLMProtocol) -> None:
        """Persist a selection made between turns, without saving another history."""
        setting = llm.reasoning_effort
        if setting is None:
            return
        choice = SessionReasoningChoice(llm.provider.config_name, llm.model_name, setting)
        self._reasoning_choices[agent_name] = choice
        if agent_name not in self._snapshot.continuation.agents:
            return  # The first history save will capture it.
        try:
            self.patch_snapshot(lambda snap: choice.apply(snap.continuation.agents.get(agent_name)))
        except (SessionClosedError, SessionCheckpointBusyError, OSError) as exc:
            logger.warning(f"Could not save reasoning selection for {agent_name}: {exc}")

    def set_title(self, title: str) -> None:
        """Set or clear the session title."""
        normalized = strip_to_none(title)

        def _patch(snap: SessionSnapshot) -> None:
            snap.metadata.title = normalized
            snap.last_activity = datetime.now(timezone.utc)

        self.patch_snapshot(_patch)

    def set_pinned(self, pinned: bool) -> None:
        """Pin or unpin the session."""

        def _patch(snap: SessionSnapshot) -> None:
            snap.metadata.pinned = bool(pinned)

        self.patch_snapshot(_patch)

    def set_last_user_prompt(self, prompt: object) -> str | None:
        """Record the normalized last user prompt."""
        normalized = normalize_user_prompt(prompt)
        if normalized is None:
            return None

        def _patch(snap: SessionSnapshot) -> None:
            snap.metadata.last_user_prompt = normalized
            if snap.metadata.first_user_preview is None:
                snap.metadata.first_user_preview = normalized

        self.patch_snapshot(_patch)
        return normalized

    def set_execution_status(self, status: SessionExecutionStatus) -> None:
        """Update the persisted execution status."""
        now = datetime.now(timezone.utc)

        def _patch(snap: SessionSnapshot) -> None:
            snap.execution.status = status
            if status in ("completed", "failed", "cancelled"):
                snap.execution.completed_at = now
            elif status == "running":
                if snap.execution.started_at is None:
                    snap.execution.started_at = now
                snap.execution.completed_at = None

        self.patch_snapshot(_patch)

    def set_terminal_attachment(
        self,
        attachment: SessionTerminalAttachmentSnapshot | None,
    ) -> None:
        """Update the persisted terminal attachment."""
        stamped = (
            attachment.model_copy(update={"updated_at": datetime.now(timezone.utc)})
            if attachment is not None
            else None
        )

        def _patch(snap: SessionSnapshot) -> None:
            snap.execution.terminal_attachment = stamped

        self.patch_snapshot(_patch)

    def persist_receipt_watermark(
        self,
        watermark: Mapping[str, int],
        *,
        turn: tuple[str, PromptMessageExtended, TurnCosts] | None = None,
    ) -> None:
        """Commit any delegated receipt alongside its watermark in one snapshot patch."""
        cleaned = {
            str(child_id): count
            for child_id, count in watermark.items()
            if isinstance(count, int) and not isinstance(count, bool) and count >= 0
        }
        set_session_receipt_watermark(self, cleaned)

        def _patch(snap: SessionSnapshot) -> None:
            snap.analysis.receipt_watermark = dict(cleaned)
            if turn is not None:
                snap.record_turn_costs(*turn)

        self.patch_snapshot(_patch)

    def load_snapshot(self) -> SessionSnapshot:
        """Read and validate the authoritative ``session.json`` from disk."""
        return self._read_disk_snapshot()

    def load_snapshot_unlocked(self) -> SessionSnapshot:
        """Read and validate ``session.json`` without acquiring locks."""
        return self._read_disk_snapshot()

    def has_persisted_content(self) -> bool:
        """Return True when the session has persisted histories, trajectories, or children."""
        if self.journal is not None:
            if self.journal.view.agents:
                return True
        else:
            for filename in self._snapshot.history_files:
                if (self.directory / filename).is_file():
                    return True
            for entry in self.directory.glob(f"{HISTORY_PREFIX}*{HISTORY_SUFFIX}"):
                if not entry.name.endswith(HISTORY_PREVIOUS_SUFFIX) and entry.is_file():
                    return True
        trajectory_dir = self.directory / TRAJECTORIES_DIR
        if trajectory_dir.is_dir() and any(trajectory_dir.iterdir()):
            return True
        children_dir = self.directory / "children"
        if children_dir.is_dir() and any(children_dir.iterdir()):
            return True
        return False

    def is_user_visible(self) -> bool:
        """Return True when the session directory contains user-visible content."""
        return _is_directory_user_visible(self.directory)

    def latest_history_path(self, agent_name: str | None = None) -> pathlib.Path | None:
        """Return the latest persisted history path for ``agent_name`` or the active agent."""
        return latest_history_path_for_session(self.directory, self._snapshot, agent_name)

    def _unlink_terminal(self, core_id: str, terminal_id: str) -> None:
        if self.journal is None:
            remove_terminal_pointer(core_id, terminal_id, expected_session_id=self.session_id)
            return
        remove_terminal_pointer(
            core_id,
            terminal_id,
            expected_session_id=self.session_id,
            expected_format_version=9,
            expected_instance=self.journal.view.instance,
            expected_owner_digest=owner_digest(self.journal.owner_token),
        )

    def _commit_clean_close_metadata(self) -> tuple[str | None, str | None]:
        """Commit terminal_attachment.active=False and hc completed BEFORE pointer unlink/unlock (INV-8).

        Returns ``(core_id, terminal_id)`` to unlink after commit, if any.
        """
        pointer_to_unlink: tuple[str | None, str | None] = (None, None)
        if not self.directory.is_dir():
            return pointer_to_unlink

        if self.journal is not None:
            with self._commit_lock:
                if self.journal.retry_pending_sync():
                    previous = self._snapshot.execution.terminal_attachment
                    self._snapshot = application.profile(self.journal.snapshot)
                    self._last_save_prompt = self._snapshot.metadata.last_user_prompt
                    # A previous close may already have published this exact
                    # inactive attachment without acknowledging it to this handle.
                    if previous is not None and previous.active and previous.core_id:
                        pointer_to_unlink = (previous.core_id, previous.terminal_id)

        has_content = self.has_persisted_content()
        now = datetime.now(timezone.utc)

        def _patch(snap: SessionSnapshot) -> None:
            nonlocal pointer_to_unlink
            att = snap.execution.terminal_attachment
            if att is not None and att.active:
                snap.execution.terminal_attachment = att.model_copy(
                    update={"active": False, "updated_at": now}
                )
                if att.core_id:
                    pointer_to_unlink = (att.core_id, att.terminal_id)
            link = snap.execution.child_link
            if (
                link is not None
                and link.tool_name == "hc"
                and snap.execution.status == "running"
                and has_content
            ):
                snap.execution.status = "completed"
                snap.execution.completed_at = now

        needs_patch = False
        att = self._snapshot.execution.terminal_attachment
        if att is not None and att.active:
            needs_patch = True
        link = self._snapshot.execution.child_link
        if (
            link is not None
            and link.tool_name == "hc"
            and self._snapshot.execution.status == "running"
            and has_content
        ):
            needs_patch = True

        if needs_patch:
            self._patch_snapshot_internal(_patch, allow_draining=True)
        return pointer_to_unlink

    def _finalize_closed(
        self, *, cleanup_locks: bool = False, checkpoint_on_abort: bool = False
    ) -> None:
        """Transition handle to CLOSED, release OS lease, and unregister from manager."""
        with self._close_lock:
            should_cleanup = cleanup_locks or self._deleted
            abort = should_cleanup or self.state is HandleState.ABORTED
            self._gate.mark_closed()
            self._saved_ptc_stores.clear()
            self._journal_unsealed.clear()
            self._journal_usage_seed.clear()
            self._message_checks = MessageChecks()
            lease = self._lease
            self._lease = None
            try:
                if self.journal is not None and lease is not None:
                    self.journal.close_sync(
                        abort=abort, checkpoint_on_abort=checkpoint_on_abort and not should_cleanup
                    )
            finally:
                if lease is not None:
                    if should_cleanup:
                        self._manager._locks.release_and_cleanup_if_deleted(lease, self.directory)
                    else:
                        lease.release()
                elif should_cleanup:
                    self._manager._locks.cleanup_lock_files(self.directory)
                self._manager._unregister_handle(self)

    def _finalize_closed_after_delete(self) -> None:
        """Deferred finalizer invoked when a deleted session's background Stage-2 task exits."""
        self._finalize_closed(cleanup_locks=True)

    def _finalize_after_drain(self) -> None:
        """Sync completion callback invoked when a deferred draining handle becomes idle."""
        with self._close_lock:
            if self.state is HandleState.CLOSED or self._gate.is_deleting:
                return
            try:
                core_id, terminal_id = self._commit_clean_close_metadata()
                if core_id and terminal_id:
                    self._unlink_terminal(core_id, terminal_id)
            except Exception as exc:
                block_fast_exit("session.deferred_close")
                logger.warning(
                    "Failed to finalize clean-close metadata after drain",
                    data={"session": self.session_id, "error": str(exc)},
                )
            finally:
                self._finalize_closed()

    async def _run_clean_close_finalizer(self) -> None:
        try:
            can_finalize = await self._gate.begin_drain()
            if self.state is HandleState.CLOSED or self._gate.is_deleting:
                return
            if can_finalize:
                core_id, terminal_id = self._commit_clean_close_metadata()
                if core_id and terminal_id:
                    self._unlink_terminal(core_id, terminal_id)
            if self.state is not HandleState.CLOSED and not self._gate.is_deleting:
                self._finalize_closed()
        except BaseException as exc:
            self._close_error = exc
            raise
        finally:
            with self._close_lock:
                current_task = asyncio.current_task()
                if self._close_task is current_task:
                    self._close_task = None
                self._close_done_event.set()

    def _consume_detached_close_exception(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning(
                "Clean-close finalizer failed",
                data={"session": self.session_id, "error": str(exc)},
            )

    async def close_cleanly(self) -> None:
        """Drain queued saves, commit clean-close metadata, unlink pointer, then release lease (INV-8)."""
        if self.state is HandleState.CLOSED:
            return
        if self.state is HandleState.ABORTED:
            await self._gate.wait_idle()
            if self.state is not HandleState.CLOSED and not self._gate.is_deleting:
                self._finalize_closed()
            return

        loop = asyncio.get_running_loop()
        task: asyncio.Task[None] | None = None
        wait_other_loop = False
        with self._close_lock:
            if self.state is HandleState.CLOSED:
                return
            existing = self._close_task
            if existing is not None and not existing.done():
                if existing.get_loop() is loop:
                    task = existing
                else:
                    wait_other_loop = True
            else:
                self._close_done_event.clear()
                self._close_error = None
                task = loop.create_task(self._run_clean_close_finalizer())
                task.add_done_callback(self._consume_detached_close_exception)
                self._close_task = task

        if task is not None:
            await asyncio.shield(task)
            return

        if wait_other_loop:
            # Different event loop from an already-running finalizer: wait for full
            # clean-close completion (metadata commit + pointer unlink + lock release).
            await asyncio.to_thread(self._close_done_event.wait)
            if self._close_error is not None:
                raise self._close_error

    def abort(self) -> None:
        """Cancel queued/staged saves and release lease as soon as any active writer unwinds."""
        self._abort(checkpoint_if_idle=False)

    def _abort(self, *, checkpoint_if_idle: bool) -> None:
        att = self._snapshot.execution.terminal_attachment
        if att is not None and att.active and att.core_id:
            self._unlink_terminal(att.core_id, att.terminal_id)
        self._saved_ptc_stores.clear()
        with self._commit_lock:
            checkpoint = checkpoint_if_idle and self.state is HandleState.OPEN
            idle_now = self._gate.abort(on_idle=self._finalize_closed)
        if idle_now:
            self._finalize_closed(checkpoint_on_abort=checkpoint)

    def delete(self) -> bool:
        """Abort and delete this owned session from disk."""
        return self._manager.delete_owned_session(self, only_if_empty=False)

    def delete_if_empty(self) -> bool:
        """Delete this owned session only if it has no user-visible content."""
        return self._manager.delete_owned_session(self, only_if_empty=True)


class SessionManager:
    """Manages conversation sessions stored in the fast-agent home."""

    def __init__(
        self,
        *,
        cwd: pathlib.Path | None = None,
        home_override: str | pathlib.Path | None = None,
        respect_env_override: bool = True,
        surface: str | None = None,
        retain_multiple: bool = False,
        session_format: SessionVersion | None = None,
    ) -> None:
        """Initialize session manager."""
        explicit_cwd = cwd is not None
        base = (cwd or pathlib.Path.cwd()).resolve()
        home_override = _session_home_override(
            cwd=base,
            explicit_cwd=explicit_cwd,
            home_override=home_override,
            respect_env_override=respect_env_override,
        )
        home_paths = resolve_home_paths(cwd=base, override=home_override)
        self.workspace_dir = base
        self.home_dir = home_paths.root
        self.format_version = session_version(session_format)
        self.base_dir = session_root(self.home_dir, self.format_version)
        if self.format_version == 9:
            self.base_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            with local.directory(self.base_dir):
                (self.base_dir / ".locks").mkdir(mode=0o700, exist_ok=True)
                with local.directory(self.base_dir / ".locks"):
                    pass
        else:
            self.base_dir.mkdir(parents=True, exist_ok=True)
        self._locks = SessionLockStore(self.base_dir)
        self._started_at = datetime.now(timezone.utc).isoformat()
        self._surface = surface
        self._retain_multiple = retain_multiple
        self._map_lock = threading.RLock()
        self._owned_by_dir: dict[pathlib.Path, Session] = {}
        self._current_session: Session | None = None
        self._terminal_binding: SessionTerminalAttachmentSnapshot | None = None
        self._terminal_default_agent: str | None = None
        self._terminal_trace: TraceContext | None = None
        # Activity is local to this Live monitor, never restored from a saved ledger.
        self.running_native_workers: set[str] = set()

    @property
    def retain_multiple(self) -> bool:
        """Whether this manager retains multiple simultaneous leased sessions."""
        return self._retain_multiple

    def _validate_store_dir(self, target_dir: pathlib.Path) -> pathlib.Path:
        """Ensure ``target_dir`` resolves strictly inside ``self.base_dir`` (INV-2, INV-7)."""
        base_resolved = self.base_dir.resolve()
        resolved = target_dir.resolve()
        if self.format_version == 9 and resolved != target_dir.absolute():
            raise ValueError("expected a canonical journal path")
        if resolved == base_resolved or not resolved.is_relative_to(base_resolved):
            raise ValueError(
                f"Session path {target_dir!r} is outside store directory {self.base_dir!r}"
            )
        if self.format_version == 9:
            parts = resolved.relative_to(base_resolved).parts
            if len(parts) % 2 != 1 or any(part != "children" for part in parts[1::2]):
                raise ValueError("expected a top-level or child journal")
            for name in parts[::2]:
                application.SESSION_ID.validate_python(name, strict=True)
        return resolved

    def _validate_target(
        self, target: str | pathlib.Path | StoredSession | Session
    ) -> pathlib.Path | None:
        """Validate foreign handles/paths with ValueError while returning None on invalid str IDs."""
        if isinstance(target, Session):
            if target.manager is not self:
                raise ValueError("Session handle does not belong to this SessionManager")
            return self._validate_store_dir(target.directory)
        if isinstance(target, StoredSession):
            return self._validate_store_dir(target.directory)
        if isinstance(target, pathlib.Path):
            return self._validate_store_dir(target)
        return self._resolve_target_dir(target)

    def _resolve_target_dir(
        self, target: str | pathlib.Path | StoredSession | Session
    ) -> pathlib.Path | None:
        if isinstance(target, (Session, StoredSession)):
            return target.directory.resolve()
        if isinstance(target, pathlib.Path):
            return target.resolve()
        session_id = _normalize_explicit_session_id(target)
        if session_id is None:
            return None
        base_resolved = self.base_dir.resolve()
        resolved = (self.base_dir / session_id).resolve()
        if self.format_version == 9 and resolved != self.base_dir / session_id:
            return None
        if resolved == base_resolved or not resolved.is_relative_to(base_resolved):
            return None
        return resolved

    def _register_handle(self, session: Session) -> None:
        with self._map_lock:
            self._owned_by_dir[session.directory] = session

    def _unregister_handle(self, session: Session) -> None:
        with self._map_lock:
            if self._owned_by_dir.get(session.directory) is session:
                del self._owned_by_dir[session.directory]
            if self._current_session is session:
                self._current_session = None

    def get_owned_session(
        self, target: str | pathlib.Path | StoredSession | Session
    ) -> Session | None:
        """Return the active owned ``Session`` handle for ``target`` if held by this manager."""
        resolved = self._resolve_target_dir(target)
        if resolved is None:
            return None
        with self._map_lock:
            handle = self._owned_by_dir.get(resolved)
            if handle is not None and handle.state is not HandleState.CLOSED:
                if isinstance(target, Session) and handle is not target:
                    return None
                if (
                    isinstance(target, StoredSession)
                    and target.instance is not None
                    and (handle.journal is None or handle.journal.view.instance != target.instance)
                ):
                    return None
                return handle
        return None

    async def wait_for_session_saves(
        self,
        session_id: str | pathlib.Path | Session | None = None,
    ) -> None:
        """Wait for queued/active saves on one or all owned sessions."""
        if session_id is not None:
            handle = self.get_owned_session(session_id)
            if handle is not None:
                await handle.wait_for_history_save()
            return
        with self._map_lock:
            handles = list(self._owned_by_dir.values())
        for handle in handles:
            await handle.wait_for_history_save()

    async def drain_current_session_saves(self) -> None:
        """Wait for all pending history saves on the active session."""
        current = self._current_session
        if current is not None:
            await current.wait_for_history_save()

    @property
    def current_session(self) -> Session | None:
        """Get the currently active session."""
        return self._current_session

    def create_session(self, name: str | None = None, metadata: dict | None = None) -> Session:
        """Create a new owned session."""
        session_metadata = dict(metadata or {})
        session_id = None
        if name and SESSION_ID_PATTERN.match(name):
            session_id = name
        elif name:
            session_metadata.setdefault("title", name)

        if session_id is None:
            session_id = self._generate_session_id()

        while True:
            session_dir = self._validate_store_dir(self.base_dir / session_id)
            if session_dir.exists():
                session_id = self._generate_session_id()
                continue
            lease = self._locks.acquire_owner(
                session_dir,
                started_at=self._started_at,
                surface=self._surface,
                token=secrets.token_urlsafe(24),
                session_id=session_id,
            )
            try:
                session_dir.mkdir(mode=0o700)
            except FileExistsError:
                lease.release()
                session_id = self._generate_session_id()
                continue
            except BaseException:
                lease.release()
                raise
            break

        return self._initialize_new_session(session_id, session_dir, session_metadata, lease)

    def _new_handle(
        self, snapshot: SessionSnapshot, directory: pathlib.Path, lease: SessionOwnerLease
    ) -> Session:
        journal = None
        if self.format_version == 9:
            manifest = wire.Manifest.empty(snapshot.session_id, workspace=self.workspace_dir)
            journal = Journal.attach(directory, self._locks, lease, new=manifest)
            try:
                application.publish(journal, snapshot)
            except BaseException:
                journal.close_sync(abort=True)
                raise
        else:
            atomic_write_json(
                directory / "session.json", snapshot.model_dump(mode="json"), indent=2
            )
        session = Session(snapshot, directory, manager=self, lease=lease, journal=journal)
        self._register_handle(session)
        return session

    def _initialize_new_session(
        self,
        session_id: str,
        session_dir: pathlib.Path,
        metadata: Mapping[str, object],
        lease: SessionOwnerLease,
        *,
        activate: bool = True,
    ) -> Session:
        """Write initial ``session.json`` for a freshly created owned session and activate it."""
        try:
            now = datetime.now(timezone.utc)
            snapshot = seed_session_snapshot(
                session_id=session_id,
                created_at=now,
                metadata=metadata,
            )
            session = self._new_handle(snapshot, session_dir, lease)
        except BaseException:
            shutil.rmtree(session_dir, ignore_errors=True)
            self._locks.release_and_cleanup_if_deleted(lease, session_dir)
            raise
        if activate:
            try:
                self._activate(session)
            except BaseException:
                self.delete_owned_session(session, only_if_empty=False)
                raise
        self._prune_sessions()
        logger.info(f"Created new session: {session_id}")
        return session

    def create_session_with_id(
        self,
        session_id: str,
        metadata: dict | None = None,
        *,
        metadata_id_key: str | None = "acp_session_id",
        activate: bool = True,
        require_new: bool = False,
    ) -> Session:
        """Create or load by ID. A fresh agent must never adopt an unhydrated session."""
        requested_id = _normalize_explicit_session_id(session_id)
        session_metadata = dict(metadata or {})
        if requested_id and metadata_id_key is not None:
            session_metadata.setdefault(metadata_id_key, requested_id)

        if self.format_version == 9:
            if not requested_id or requested_id == "latest" or requested_id != session_id:
                raise ValueError("expected a concrete journal session ID")
            application.SESSION_ID.validate_python(requested_id, strict=True)
        if requested_id is None:
            logger.warning(
                "Invalid session id provided; falling back to generated id",
                data={"session_id": session_id},
            )
            return self.create_session(metadata=session_metadata)

        session_dir = (self.base_dir / requested_id).resolve()
        if self.format_version == 9 and session_dir != self.base_dir / requested_id:
            raise ValueError("expected a canonical journal path")
        if session_dir.exists():
            if require_new:
                raise FileExistsError("session already exists; hydrate it before sending")
            session = self.load_session(requested_id, activate=activate)
            if session is not None:
                if metadata_id_key == "acp_session_id":
                    if session.snapshot.continuation.lineage.acp_session_id != requested_id:

                        def _stamp_acp(snap: SessionSnapshot) -> None:
                            snap.continuation.lineage.acp_session_id = requested_id

                        session.patch_snapshot(_stamp_acp)
                elif metadata_id_key is not None:
                    if session.snapshot.metadata.extras.get(metadata_id_key) != requested_id:
                        key = metadata_id_key

                        def _stamp_extra(snap: SessionSnapshot) -> None:
                            snap.metadata.extras[key] = requested_id

                        session.patch_snapshot(_stamp_extra)
                return session

        lease = self._locks.acquire_owner(
            session_dir,
            started_at=self._started_at,
            surface=self._surface,
            token=secrets.token_urlsafe(24),
            session_id=requested_id,
        )
        try:
            session_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
        except FileExistsError:
            lease.release()
            if require_new:
                raise
            loaded = self.load_session(requested_id, activate=activate)
            if loaded is None:
                raise RuntimeError(
                    f"Session '{requested_id}' appeared without valid metadata."
                ) from None
            return loaded
        except BaseException:
            lease.release()
            raise

        return self._initialize_new_session(
            requested_id,
            session_dir,
            session_metadata,
            lease,
            activate=activate,
        )

    def acquire_session_for_id(
        self,
        session_id: str,
        *,
        metadata: dict[str, object] | None = None,
        metadata_id_key: str | None = "acp_session_id",
        activate: bool = True,
    ) -> tuple[Session, bool]:
        """Acquire or create a leased session for ``session_id`` without clobbering ``current_session`` when ``activate=False``."""
        owned = self.get_owned_session(session_id)
        if owned is not None and owned.state is HandleState.OPEN:
            if activate:
                self._activate(owned)
            return owned, False
        loaded = self.load_session(session_id, activate=activate)
        if loaded is not None:
            return loaded, False
        created = self.create_session_with_id(
            session_id,
            metadata=dict(metadata) if metadata is not None else None,
            metadata_id_key=metadata_id_key,
            activate=activate,
        )
        return created, True

    def create_child_session(
        self,
        parent: Session,
        child_link: SessionChildLinkSnapshot,
        *,
        session_id: str | None = None,
        alias_slug: str | None = None,
        label: str | None = None,
        task_preview: str | None = None,
    ) -> Session:
        """Create a leased, non-resumable child session below an existing parent."""
        if parent.manager is not self:
            raise ValueError("Parent session is not owned by this SessionManager")
        self._validate_store_dir(parent.directory)
        if child_link.parent_session_id != parent.session_id:
            raise ValueError("Child link parent_session_id does not match parent session")

        parent.enter_auxiliary_write()
        try:
            with self._locks.auxiliary(parent.directory, "subagents", timeout=5.0):
                with parent._commit_lock:
                    if (
                        parent.state is not HandleState.OPEN
                        or parent._gate.is_deleting
                        or not parent.directory.is_dir()
                    ):
                        raise SessionClosedError(parent.session_id)
                return self._create_child_session_locked(
                    parent.directory,
                    parent.session_id,
                    child_link,
                    session_id=session_id,
                    alias_slug=alias_slug,
                    label=label,
                    task_preview=task_preview,
                )
        finally:
            parent.exit_auxiliary_write()

    def _create_child_session_locked(
        self,
        parent_dir: pathlib.Path,
        parent_session_id: str,
        child_link: SessionChildLinkSnapshot,
        *,
        session_id: str | None = None,
        alias_slug: str | None = None,
        label: str | None = None,
        task_preview: str | None = None,
    ) -> Session:
        children_dir = parent_dir / "children"
        children_dir.mkdir(mode=0o700, exist_ok=True)
        if self.format_version == 9:
            with local.directory(children_dir):
                pass
        ordinal = self._next_subagent_ordinal(children_dir) if alias_slug is not None else None
        explicit_id = _normalize_explicit_session_id(session_id) if session_id is not None else None
        if session_id is not None and explicit_id is None:
            raise ValueError(f"Invalid child session id: {session_id!r}")
        while True:
            child_id = explicit_id if explicit_id is not None else self._generate_session_id()
            if self.format_version == 9:
                application.SESSION_ID.validate_python(child_id, strict=True)
                if child_id in ("latest", "sessions-v9"):
                    raise ValueError("reserved child session ID")
            child_dir = children_dir / child_id
            try:
                child_dir.mkdir(mode=0o700)
            except FileExistsError:
                if explicit_id is not None:
                    raise
                continue
            break

        try:
            lease = self._locks.acquire_owner(
                child_dir,
                started_at=self._started_at,
                surface=self._surface,
                token=secrets.token_urlsafe(24),
                session_id=child_id,
            )
        except BaseException:
            shutil.rmtree(child_dir, ignore_errors=True)
            raise

        now = datetime.now(timezone.utc)
        metadata: dict[str, object] = {}
        if ordinal is not None and alias_slug is not None:
            metadata[SUBAGENT_ALIAS_KEY] = format_subagent_alias(ordinal, alias_slug)
            metadata[SUBAGENT_ORDINAL_KEY] = ordinal
            if label is not None:
                metadata[SUBAGENT_LABEL_KEY] = label
            if task_preview is not None:
                metadata[SUBAGENT_TASK_PREVIEW_KEY] = task_preview

        execution = SessionExecutionSnapshot(
            resumable=False,
            child_link=child_link,
            status="running",
            started_at=now,
        )
        snapshot = seed_session_snapshot(
            session_id=child_id,
            created_at=now,
            metadata=metadata,
            execution=execution,
        )
        try:
            child = self._new_handle(snapshot, child_dir, lease)
        except BaseException:
            shutil.rmtree(child_dir, ignore_errors=True)
            self._locks.release_and_cleanup_if_deleted(lease, child_dir)
            raise

        logger.info(
            "Created child session",
            data={
                "parent_session": parent_session_id,
                "child_session": child_id,
                "subagent_alias": metadata.get(SUBAGENT_ALIAS_KEY),
            },
        )
        return child

    def create_hc_child_session(
        self,
        parent_session_dir: pathlib.Path,
        parent_session_id: str,
        child_link: SessionChildLinkSnapshot,
        *,
        session_id: str | None = None,
        alias_slug: str = "hc",
        label: str | None = None,
        expected_parent_terminal_id: str | None = None,
        expected_core_id: str | None = None,
        expected_parent_instance: str | None = None,
        expected_owner_digest: str | None = None,
    ) -> Session:
        """Create and activate a cross-process ``hc`` child session under an existing parent."""
        resolved_parent_dir = self._validate_store_dir(parent_session_dir)
        metadata_file = resolved_parent_dir / "session.json"
        with self._locks.auxiliary(resolved_parent_dir, "subagents", timeout=5.0):
            if not metadata_file.is_file():
                raise FileNotFoundError(f"Parent session metadata missing: {metadata_file}")
            if self.format_version == 9:
                saved = application.read_snapshot(resolved_parent_dir)
                parent_snapshot = application.profile(saved)
                if expected_parent_instance is not None and (
                    saved.manifest.instance != expected_parent_instance
                ):
                    raise ValueError("Parent session instance no longer matches")
                if expected_owner_digest is not None and (
                    not self.is_session_owned(resolved_parent_dir)
                    or not owner_matches(self._locks, resolved_parent_dir, expected_owner_digest)
                ):
                    raise ValueError("Parent session owner no longer matches")
            else:
                parent_snapshot = _read_profile(resolved_parent_dir)
            if parent_snapshot.session_id != parent_session_id:
                raise ValueError(
                    f"Parent session id mismatch: expected {parent_session_id!r}, "
                    f"found {parent_snapshot.session_id!r}"
                )
            if expected_parent_terminal_id is not None:
                if not self.is_session_owned(resolved_parent_dir):
                    raise ValueError(f"Parent session is no longer owned: {parent_session_id!r}")
                attachment = parent_snapshot.execution.terminal_attachment
                if (
                    attachment is None
                    or not attachment.active
                    or attachment.terminal_id != expected_parent_terminal_id
                    or attachment.core_id != expected_core_id
                ):
                    raise ValueError(
                        f"Parent session terminal attachment no longer matches: {parent_session_id!r}"
                    )
            child = self._create_child_session_locked(
                resolved_parent_dir,
                parent_session_id,
                child_link,
                session_id=session_id,
                alias_slug=alias_slug,
                label=label,
            )
        try:
            self._activate(child)
        except BaseException:
            self.delete_owned_session(child, only_if_empty=False)
            raise
        return child

    @staticmethod
    def _next_subagent_ordinal(children_dir: pathlib.Path) -> int:
        ordinals: list[int] = []
        child_count = 0
        for child_dir in children_dir.iterdir():
            metadata_file = child_dir / "session.json"
            if not child_dir.is_dir() or not metadata_file.exists():
                continue
            child_count += 1
            try:
                snapshot = _read_profile(child_dir)
            except Exception:
                continue
            ordinal = snapshot.metadata.extras.get(SUBAGENT_ORDINAL_KEY)
            if isinstance(ordinal, int) and ordinal > 0:
                ordinals.append(ordinal)
        return max(max(ordinals, default=0), child_count) + 1

    def read_session(self, target: str | pathlib.Path) -> StoredSession | None:
        """Read an immutable, unleased ``StoredSession`` from disk (INV-2).

        Returns ``None`` when the directory or ``session.json`` does not exist.
        Raises ``ValueError`` / ``json.JSONDecodeError`` if ``session.json`` is corrupt
        or if a ``Path`` points outside this manager's store directory.
        """
        if isinstance(target, pathlib.Path):
            resolved_dir: pathlib.Path | None = self._validate_store_dir(target)
        else:
            resolved_dir = self._resolve_target_dir(target)
        if resolved_dir is None:
            return None
        metadata_file = resolved_dir / "session.json"
        if not resolved_dir.is_dir() or not metadata_file.is_file():
            return None
        workspace = self.workspace_dir if resolved_dir.parent == self.base_dir else None
        return self._inspect(resolved_dir, workspace=workspace)

    def _inspect(
        self, directory: pathlib.Path, *, workspace: pathlib.Path | None = None
    ) -> StoredSession:
        if self.format_version == 9:
            return application.inspect_profile(directory, workspace=workspace)
        return StoredSession(directory.resolve(), _read_profile(directory))

    def list_child_sessions(
        self,
        parent: Session | StoredSession | pathlib.Path,
    ) -> list[StoredSession]:
        """Return immutable ``StoredSession`` views for child sessions."""
        if isinstance(parent, Session):
            if parent.manager is not self:
                raise ValueError("Parent session handle does not belong to this SessionManager")
            parent_dir = self._validate_store_dir(parent.directory)
            parent_label = parent.session_id
        elif isinstance(parent, StoredSession):
            parent_dir = self._validate_store_dir(parent.directory)
            parent_label = parent.session_id
        else:
            parent_dir = self._validate_store_dir(parent)
            parent_label = parent_dir.name

        children_dir = parent_dir / "children"
        if not children_dir.is_dir():
            return []

        children: list[StoredSession] = []
        for child_dir in children_dir.iterdir():
            metadata_file = child_dir / "session.json"
            if not child_dir.is_dir() or not metadata_file.is_file():
                continue
            try:
                stored = self._inspect(child_dir)
            except Exception as exc:
                logger.warning(
                    "Failed to load child session metadata",
                    data={
                        "parent_session": parent_label,
                        "path": str(metadata_file),
                        "error": str(exc),
                    },
                )
                continue
            children.append(stored)

        children.sort(key=lambda child: (child.snapshot.created_at, child.session_id))
        return children

    def list_sessions(self, *, include_empty: bool = True) -> list[StoredSession]:
        """List all available top-level sessions as immutable ``StoredSession`` values."""
        sessions: list[StoredSession] = []
        if not self.base_dir.is_dir():
            return sessions

        for session_dir in self.base_dir.iterdir():
            if not session_dir.is_dir() or session_dir.name.startswith("."):
                continue

            metadata_file = session_dir / "session.json"
            if not metadata_file.is_file():
                continue
            try:
                stored = self._inspect(session_dir, workspace=self.workspace_dir)
                snapshot = stored.snapshot
            except Exception as exc:
                logger.warning(f"Failed to load session metadata from {metadata_file}: {exc}")
                continue
            if snapshot.execution.child_link is not None:
                continue
            if (
                not include_empty
                and snapshot.is_empty
                and not _is_directory_user_visible(session_dir, listed_snapshot=snapshot)
            ):
                continue
            sessions.append(stored)

        sessions.sort(key=lambda item: item.snapshot.last_activity, reverse=True)
        return sessions

    def patch_unowned(
        self,
        target: str | pathlib.Path | StoredSession,
        fn: Callable[[SessionSnapshot], None],
        *,
        expected_instance: str | None = None,
    ) -> SessionSnapshot | None:
        """Apply a one-shot patch; never write through a stale selection."""
        if isinstance(target, StoredSession) and target.instance is not None:
            if expected_instance is not None and target.instance != expected_instance:
                return None
            expected_instance = target.instance
        if expected_instance is not None and self.format_version != 9:
            return None
        resolved_dir = self._validate_target(target)
        if resolved_dir is None or not resolved_dir.is_dir():
            return None

        owned = self.get_owned_session(resolved_dir)
        if owned is not None:
            if expected_instance is not None and (
                owned.journal is None or owned.journal.view.instance != expected_instance
            ):
                return None
            return owned.patch_snapshot(fn)

        metadata_file = resolved_dir / "session.json"
        if not metadata_file.is_file():
            return None

        lease = self._locks.acquire_owner(
            resolved_dir,
            started_at=self._started_at,
            surface=self._surface or "maintenance",
            token=secrets.token_urlsafe(24),
            session_id=resolved_dir.name,
        )
        try:
            if self.format_version == 9:
                journal = self._attach(resolved_dir, lease, expected_instance)
                if journal is None:
                    return None
                try:
                    draft = application.profile(journal.snapshot)
                    fn(draft)
                    validated = SessionSnapshot.model_validate(draft.model_dump(mode="python"))
                    application.publish(journal, validated)
                    return validated
                finally:
                    journal.close_sync()
            with self._locks.checkpoint(
                resolved_dir,
                timeout=_COMMIT_LOCK_RETRY_DEADLINE_S,
                session_id=resolved_dir.name,
            ):
                if not metadata_file.is_file():
                    return None
                with metadata_file.open(encoding="utf-8") as handle:
                    draft = load_session_snapshot(json.load(handle)).model_copy(deep=True)
                fn(draft)
                validated = SessionSnapshot.model_validate(draft.model_dump(mode="python"))
                atomic_write_json(
                    metadata_file,
                    validated.model_dump(mode="json"),
                    indent=2,
                )
                return validated
        finally:
            lease.release()

    def prune_empty_sessions(self) -> int:
        """Remove abandoned unpinned sessions that contain only startup metadata."""
        return self.prune_empty_sessions_result().removed

    def prune_empty_sessions_result(self) -> SessionPruneResult:
        """Remove disposable sessions and report owner-busy skips."""
        current_id = self._current_session.session_id if self._current_session else None
        removed = 0
        busy: list[SessionDeleteResult] = []
        for stored in self.list_sessions():
            if stored.session_id == current_id:
                continue
            owned = self.get_owned_session(stored.directory)
            if (owned is not None and owned._gate.is_busy) or _is_directory_user_visible(
                stored.directory
            ):
                continue
            result = self._delete_session_result_impl(stored.session_id, only_if_empty=True)
            if result is None:
                continue
            if result.deleted:
                removed += 1
            elif result.status == "busy":
                busy.append(result)
        return SessionPruneResult(removed=removed, busy=tuple(busy))

    def _attach(
        self, path: pathlib.Path, lease: SessionOwnerLease, expected_instance: str | None
    ) -> Journal | None:
        # Check the routing boundary before re-publishing any recovered pointer.
        with retention.reading(path), local.directory(path) as folder:
            manifest = local.read_manifest(folder, path.name)
            if expected_instance is not None and manifest.instance != expected_instance:
                return None
            application.check_workspace(manifest, self.workspace_dir)
            if manifest.tip is None:
                raise local.CorruptJournal("incomplete journal creation")
            return Journal.attach(path, self._locks, lease)

    def load_session(
        self, name: str, *, activate: bool = True, expected_instance: str | None = None
    ) -> Session | None:
        """Load under ownership, optionally requiring the journal seen at selection."""
        if expected_instance is not None and self.format_version != 9:
            return None
        session_id = _normalize_explicit_session_id(name)
        if session_id is None:
            logger.warning(
                "Invalid session id provided for loading",
                data={"session_id": name},
            )
            return None
        session_dir = (self.base_dir / session_id).resolve()
        if session_dir == self.base_dir.resolve() or not session_dir.is_relative_to(
            self.base_dir.resolve()
        ):
            return None
        if self.format_version == 9 and session_dir != self.base_dir / session_id:
            return None
        metadata_file = session_dir / "session.json"
        if not session_dir.is_dir() or not metadata_file.is_file():
            return None

        existing = self.get_owned_session(session_dir)
        if existing is not None and existing.state is HandleState.OPEN:
            if expected_instance is not None and (
                existing.journal is None or existing.journal.view.instance != expected_instance
            ):
                return None
            existing._snapshot = existing._read_disk_snapshot()
            if activate:
                self._activate(existing)
            return existing

        lease = self._locks.acquire_owner(
            session_dir,
            started_at=self._started_at,
            surface=self._surface,
            token=secrets.token_urlsafe(24),
            session_id=session_id,
        )
        try:
            if not metadata_file.is_file():
                lease.release()
                return None
            journal = None
            if self.format_version == 9:
                journal = self._attach(session_dir, lease, expected_instance)
                if journal is None:
                    lease.release()
                    return None
                try:
                    snapshot = application.profile(journal.snapshot)
                except BaseException:
                    journal.close_sync(abort=True)
                    raise
            else:
                snapshot = _read_profile(session_dir)
            session = Session(snapshot, session_dir, manager=self, lease=lease, journal=journal)
            self._register_handle(session)
        except FileNotFoundError:
            lease.release()
            return None
        except BaseException:
            lease.release()
            raise

        if activate:
            try:
                self._activate(session)
            except BaseException:
                session.abort()
                raise
        logger.info(f"Loaded session: {session_id}")
        return session

    def delete_session(self, name: str) -> bool:
        """Delete an unowned session, preserving the compatibility boolean API."""
        return self.delete_session_result(name).deleted

    def delete_session_result(
        self,
        name: str,
        *,
        protect_pinned: bool = False,
        expected_instance: str | None = None,
    ) -> SessionDeleteResult:
        """Delete an unowned session, checking any instance and pin under the deletion lock."""
        if expected_instance is not None and self.format_version != 9:
            return SessionDeleteResult(name, "invalid")
        result = self._delete_session_result_impl(
            name,
            only_if_empty=False,
            protect_pinned=protect_pinned,
            expected_instance=expected_instance,
        )
        assert result is not None
        return result

    def _validate_deletable_session_dir(
        self,
        session_id: str,
    ) -> tuple[pathlib.Path | None, SessionDeleteResult | None]:
        if not session_id or session_id.startswith(".") or "/" in session_id or "\\" in session_id:
            return None, SessionDeleteResult(session_id, "invalid")
        raw_dir = self.base_dir / session_id
        if raw_dir.is_symlink():
            return None, SessionDeleteResult(session_id, "invalid")
        if not raw_dir.exists():
            return None, SessionDeleteResult(session_id, "not_found")
        if not raw_dir.is_dir():
            return None, SessionDeleteResult(session_id, "invalid")
        base_resolved = self.base_dir.resolve()
        resolved_dir = raw_dir.resolve()
        if resolved_dir == base_resolved or not resolved_dir.is_relative_to(base_resolved):
            return None, SessionDeleteResult(session_id, "invalid")
        snapshot_path = resolved_dir / "session.json"
        if (
            snapshot_path.is_symlink()
            or not snapshot_path.is_file()
            or not snapshot_path.resolve().is_relative_to(resolved_dir)
        ):
            return None, SessionDeleteResult(session_id, "invalid")
        return resolved_dir, None

    def _delete_session_result_impl(
        self,
        name: str,
        *,
        only_if_empty: bool,
        protect_pinned: bool = False,
        expected_instance: str | None = None,
    ) -> SessionDeleteResult | None:
        session_id = _normalize_explicit_session_id(name)
        if session_id is None:
            logger.warning(
                "Invalid session id provided for deletion",
                data={"session_id": name},
            )
            return SessionDeleteResult(name, "invalid")
        session_dir, validation_error = self._validate_deletable_session_dir(session_id)
        if validation_error is not None or session_dir is None:
            if validation_error is not None and validation_error.status == "invalid":
                logger.warning(
                    "Refusing to delete non-session or escaping target",
                    data={"session_id": session_id},
                )
            return validation_error or SessionDeleteResult(session_id, "invalid")

        owned = self.get_owned_session(session_dir)
        if owned is not None and owned._lease is not None:
            return SessionDeleteResult(session_id, "busy", owned._lease.owner)

        try:
            lease = self._locks.acquire_owner(
                session_dir,
                started_at=self._started_at,
                surface=self._surface or "maintenance",
                token=secrets.token_urlsafe(24),
                session_id=session_id,
            )
        except SessionBusyError as exc:
            return SessionDeleteResult(session_id, "busy", exc.owner)

        deleted = False
        try:
            if self.format_version == 9:
                result = self._delete_journal(
                    session_dir,
                    only_if_empty=only_if_empty,
                    protect_pinned=protect_pinned,
                    expected_instance=expected_instance,
                )
                deleted = result is not None and result.deleted
                return result
            with self._locks.checkpoint(session_dir, session_id=session_id):
                with self._locks.auxiliary(session_dir, "subagents", timeout=2.0):
                    rechecked_dir, recheck_error = self._validate_deletable_session_dir(session_id)
                    if recheck_error is not None or rechecked_dir != session_dir:
                        return recheck_error or SessionDeleteResult(session_id, "invalid")
                    if protect_pinned:
                        stored = self.read_session(session_dir)
                        if stored is None:
                            return SessionDeleteResult(session_id, "invalid")
                        if is_session_pinned(stored):
                            return SessionDeleteResult(session_id, "pinned")
                    if only_if_empty and _is_directory_user_visible(session_dir):
                        return None
                    if self._has_owned_descendant(session_dir):
                        return SessionDeleteResult(session_id, "busy")
                    shutil.rmtree(session_dir)
                    deleted = True
            logger.info(f"Deleted session: {session_id}")
            return SessionDeleteResult(session_id, "deleted")
        except Exception as exc:
            logger.error(f"Failed to delete session {session_id}: {exc}")
            return SessionDeleteResult(session_id, "error")
        finally:
            if deleted:
                self._locks.release_and_cleanup_if_deleted(lease, session_dir)
            else:
                lease.release()

    def _delete_journal(
        self,
        directory: pathlib.Path,
        *,
        only_if_empty: bool,
        protect_pinned: bool = False,
        expected_instance: str | None = None,
        owned: Session | None = None,
    ) -> SessionDeleteResult | None:
        """Owner is already held. Never race a tree reader or a pending committer."""
        sid = directory.name
        busy = SessionDeleteResult(sid, "busy")
        try:
            with (
                retention.exclusive(directory),
                self._locks.checkpoint(directory),
                self._locks.auxiliary(directory, "subagents"),
                contextlib.ExitStack() as stack,
            ):
                if owned is not None:
                    # Never wait under checkpoint.lock for a publisher awaiting that lock.
                    if not owned._commit_lock.acquire(blocking=False):
                        return busy
                    stack.callback(owned._commit_lock.release)
                    if owned._gate.is_busy or owned.state is not HandleState.OPEN:
                        return busy
                saved = local.recover(directory)
                application.check_workspace(saved.manifest, self.workspace_dir)
                if expected_instance is not None and saved.manifest.instance != expected_instance:
                    return SessionDeleteResult(sid, "not_found")
                if owned is not None and (
                    owned.journal is None or owned.journal.snapshot.manifest != saved.manifest
                ):
                    return busy
                snapshot = application.profile(saved, exclusive=True)
                if protect_pinned and snapshot.is_pinned:
                    return SessionDeleteResult(sid, "pinned")
                if only_if_empty and (
                    not snapshot.is_empty
                    or any(
                        path.is_dir() and any(path.iterdir())
                        for path in (directory / TRAJECTORIES_DIR, directory / "children")
                    )
                ):
                    return None
                if self._has_owned_descendant(directory):
                    return busy
                if owned is not None:
                    owned._gate.begin_delete()
                shutil.rmtree(directory)
                if owned is not None:
                    owned._deleted = True
                    att = snapshot.execution.terminal_attachment
                    if att is not None and att.active and att.core_id:
                        owned._unlink_terminal(att.core_id, att.terminal_id)
            return SessionDeleteResult(sid, "deleted")
        except (retention.Busy, SessionCheckpointBusyError, Timeout):
            return busy
        except (OSError, ValueError) as exc:
            logger.error(f"Failed to delete journal {sid}: {exc}")
            return SessionDeleteResult(sid, "error")
        finally:
            if owned is not None and owned._gate.is_deleting:
                if owned._gate.finish_delete(on_idle=owned._finalize_closed):
                    owned._finalize_closed()

    def delete_owned_session(self, session: Session, *, only_if_empty: bool = False) -> bool:
        """Delete a session owned by this manager as an explicit lifecycle action."""
        if session.manager is not self:
            raise ValueError("Session handle does not belong to this SessionManager")
        self._validate_store_dir(session.directory)
        if session.state is HandleState.CLOSED:
            return False
        if self.get_owned_session(session.directory) is not session:
            return False
        if self.format_version == 9:
            # An initialized agent always makes a journal nonempty. The harness
            # asks on every exit; don't replay a whole live journal to refuse it.
            # Actual deletion still requires the exclusive guard and a fresh read.
            if only_if_empty and session.journal is not None and session.journal.view.agents:
                return False
            result = self._delete_journal(
                session.directory, only_if_empty=only_if_empty, owned=session
            )
            return result is not None and result.deleted

        if only_if_empty:
            if session._gate.is_busy:
                return False
            deleted_empty = False
            try:
                with self._locks.checkpoint(session.directory, session_id=session.session_id):
                    with self._locks.auxiliary(session.directory, "subagents", timeout=2.0):
                        with session._commit_lock:
                            if session.state is HandleState.CLOSED:
                                return False
                            if session._gate.is_busy or _is_directory_user_visible(
                                session.directory
                            ):
                                return False
                            if self._has_owned_descendant(session.directory):
                                return False
                            session._gate.begin_delete()
                        att = session.snapshot.execution.terminal_attachment
                        if att is not None and att.active and att.core_id:
                            session._unlink_terminal(att.core_id, att.terminal_id)
                        if session.directory.exists():
                            shutil.rmtree(session.directory)
                        session._deleted = True
                        deleted_empty = True
            except Exception as exc:
                logger.error(f"Failed to delete owned session {session.session_id}: {exc}")
                if session._gate.is_deleting:
                    idle_now = session._gate.finish_delete(on_idle=session._finalize_closed)
                    if idle_now:
                        session._finalize_closed(cleanup_locks=False)
                return False
            if deleted_empty:
                idle_now = session._gate.finish_delete(
                    on_idle=session._finalize_closed_after_delete
                )
                if idle_now:
                    session._finalize_closed(cleanup_locks=True)
                logger.info(f"Deleted owned session: {session.session_id}")
                return True
            return False

        if self._has_owned_descendant(session.directory):
            return False

        # Unconditional delete: fence off all future directory writes under _commit_lock
        # while holding owner.lock until BOTH rmtree AND active Stage-2 unwinding complete.
        with session._commit_lock:
            if session.state is HandleState.CLOSED:
                return False
            session._gate.begin_delete()

        att = session.snapshot.execution.terminal_attachment
        if att is not None and att.active and att.core_id:
            session._unlink_terminal(att.core_id, att.terminal_id)

        deleted = False
        try:
            with self._locks.checkpoint(session.directory, session_id=session.session_id):
                with self._locks.auxiliary(session.directory, "subagents", timeout=2.0):
                    if self._has_owned_descendant(session.directory):
                        return False
                    if session.directory.exists():
                        shutil.rmtree(session.directory)
                    session._deleted = True
                    deleted = True
        except Exception as exc:
            logger.error(f"Failed to delete owned session {session.session_id}: {exc}")
            return False
        finally:
            on_idle = session._finalize_closed_after_delete if deleted else session._finalize_closed
            idle_now = session._gate.finish_delete(on_idle=on_idle)
            if idle_now:
                session._finalize_closed(cleanup_locks=deleted)

        logger.info(f"Deleted owned session: {session.session_id}")
        return True

    async def save_current_session(
        self,
        agent: AgentProtocol,
        filename: str | None = None,
        *,
        agent_registry: Mapping[str, AgentProtocol] | None = None,
        identity: "SessionSaveIdentity | None" = None,
        resolved_prompts: Mapping[str, str] | None = None,
        checkpoint: bool = False,
    ) -> str | None:
        """Save history to the current session (or explicit ``identity.session``)."""
        if identity is not None:
            target = identity.session
            if self.format_version == 9 and (
                identity.manager is not self
                or target.manager is not self
                or target.state is not HandleState.OPEN
                or not target.directory.is_dir()
            ):
                raise SessionClosedError(target.session_id)
            if not self._retain_multiple or self._current_session is None:
                self._current_session = target
            if target.directory.exists() and target.state is HandleState.OPEN:
                return await target.save_history(
                    agent,
                    filename,
                    agent_registry=agent_registry,
                    identity=identity,
                    resolved_prompts=resolved_prompts,
                    checkpoint=checkpoint,
                )

        if self._current_session and not self._current_session.directory.exists():
            missing_session_id = self._current_session.session_id
            if self.format_version == 9:
                raise SessionClosedError(missing_session_id)
            logger.warning(
                "Current session directory is missing; creating a replacement session",
                data={"session": missing_session_id},
            )
            self.release_session(self._current_session)

        if not self._current_session:
            agent_name = agent.name
            metadata: dict[str, Any] = {}
            if agent_name:
                metadata["agent_name"] = agent_name
            model_name = agent.config.model
            if model_name:
                metadata["model"] = model_name
            self.create_session(metadata=metadata or None)
            logger.warning(
                "save_current_session created a fallback session; "
                "the session hook should have created one earlier",
                data={"agent_name": agent_name},
            )

        assert self._current_session is not None
        return await self._current_session.save_history(
            agent,
            filename,
            agent_registry=agent_registry,
            identity=identity,
            resolved_prompts=resolved_prompts,
            checkpoint=checkpoint,
        )

    def load_latest_session(
        self,
        *,
        require_content: bool = False,
        activate: bool = True,
    ) -> Session | None:
        """Load the most recently used session not owned by another process."""
        for stored in self.list_sessions(include_empty=not require_content):
            if self.owned_elsewhere(stored.directory):
                continue
            return self.load_session(
                stored.session_id, activate=activate, expected_instance=stored.instance
            )
        return None

    async def _hydrate_session_agents_async(
        self,
        agents: Mapping[str, AgentProtocol],
        name: str | None = None,
        fallback_agent_name: str | None = None,
        *,
        activate: bool = True,
    ) -> SessionHydrationResult | None:
        from fast_agent.session.hydrator import SessionHydrationPolicy, SessionHydrator

        # A lease permits verification, not activation. In particular, rejecting a
        # helper must not redirect the next turn or release an existing tab's lease.
        session_name = self.resolve_session_name(name)
        previous = self._current_session if activate else None
        with self._map_lock:
            retained = tuple(self._owned_by_dir.values())
        session = (
            self.load_latest_session(require_content=True, activate=False)
            if session_name is None
            else self.load_session(session_name, activate=False)
        )
        if session is None:
            return None

        switch_from = previous if previous is not session else None
        try:
            await session.wait_for_history_save()
            if activate and previous is not self._current_session:
                raise SessionClosedError(message="Active session changed during resume")
            if switch_from is not None:
                if (
                    switch_from._gate.is_busy
                    or switch_from._journal_moving
                    or session._journal_moving
                ):
                    raise SessionCheckpointBusyError(switch_from.session_id)
                # A managed turn must not observe the new transcript on the old handle.
                switch_from._journal_moving = session._journal_moving = True
            try:
                hydration = SessionHydrator().hydrate_session(
                    session=session,
                    agents=agents,
                    fallback_agent_name=fallback_agent_name,
                    policy=SessionHydrationPolicy(reset_missing=switch_from is not None),
                    switch_from=switch_from,
                )
                if inspect.isawaitable(hydration):
                    hydration = await hydration
                if activate:
                    self.set_current_session(session)
                return hydration
            finally:
                if switch_from is not None:
                    switch_from._journal_moving = session._journal_moving = False
        except BaseException:
            if session not in retained:
                session.abort()
            raise

    def resume_session(
        self,
        agent: AgentProtocol,
        name: str | None = None,
    ) -> tuple[Session, pathlib.Path | None, list[str]] | None:
        """Resume a session through the hydrator compatibility path."""
        result = self.resume_session_agents(
            {agent.name: agent},
            name,
            fallback_agent_name=agent.name,
        )
        if result is None:
            return None

        assert isinstance(result.session, Session)
        notices = list(result.usage_notices)
        notices.extend(warning.message for warning in result.warnings)
        return result.session, result.loaded.get(agent.name), notices

    async def resume_session_agents_async(
        self,
        agents: Mapping[str, AgentProtocol],
        name: str | None = None,
        fallback_agent_name: str | None = None,
        *,
        activate: bool = True,
    ) -> ResumeSessionAgentsResult | None:
        """Resume a session and adapt hydrator output for local callers."""
        displaced_session = self._current_session if activate else None
        prev_dir: pathlib.Path | None = None
        prev_id: str | None = None
        if displaced_session is not None and displaced_session.manager is self:
            prev_dir = displaced_session.directory
            prev_id = displaced_session.session_id
            await displaced_session.wait_for_history_save()
        hydration = await self._hydrate_session_agents_async(
            agents,
            name,
            fallback_agent_name=fallback_agent_name,
            activate=activate,
        )
        if hydration is None:
            return None
        hydrated_session = hydration.session
        assert isinstance(hydrated_session, Session)
        if (
            activate
            and prev_dir is not None
            and prev_id is not None
            and prev_dir != hydrated_session.directory
        ):
            if (
                displaced_session is not None
                and displaced_session.state is not HandleState.CLOSED
                and self.get_owned_session(prev_dir) is displaced_session
            ):
                displaced_session.delete_if_empty()
            else:
                self._delete_session_result_impl(prev_id, only_if_empty=True)

        missing_agents = list(hydration.skipped_agents)
        if missing_agents:
            logger.warning(
                "Session metadata references missing agents",
                data={"session": hydrated_session.session_id, "agents": missing_agents},
            )

        return ResumeSessionAgentsResult(
            session=hydrated_session,
            loaded=dict(hydration.loaded_agents),
            missing_agents=missing_agents,
            usage_notices=list(hydration.usage_notices),
            warnings=list(hydration.warnings),
            active_agent=hydration.active_agent,
        )

    def resume_session_agents(
        self,
        agents: Mapping[str, AgentProtocol],
        name: str | None = None,
        fallback_agent_name: str | None = None,
        *,
        activate: bool = True,
    ) -> ResumeSessionAgentsResult | None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return run_coroutine(
                self.resume_session_agents_async(
                    agents,
                    name,
                    fallback_agent_name=fallback_agent_name,
                    activate=activate,
                )
            )
        raise RuntimeError(
            "SessionManager.resume_session_agents() cannot be used from an async context; "
            "use resume_session_agents_async() instead."
        )

    def fork_current_session(self, title: str | None = None) -> Session | None:
        """Fork the current or latest committed checkpoint."""
        return self.fork_session(title=title)

    def fork_session(
        self,
        source: str | pathlib.Path | StoredSession | Session | None = None,
        *,
        title: str | None = None,
        activate: bool = True,
    ) -> Session | None:
        """Fork a named, stored, or current session without requiring source ownership."""
        source_dir: pathlib.Path | None
        if isinstance(source, (Session, StoredSession, pathlib.Path)):
            source_dir = self._validate_target(source)
        elif isinstance(source, str):
            resolved_name = self.resolve_session_name(source)
            source_dir = self._resolve_target_dir(resolved_name) if resolved_name else None
        elif self._current_session is not None:
            source_dir = self._current_session.directory
        else:
            sessions = self.list_sessions()
            source_dir = sessions[0].directory if sessions else None

        if source_dir is None or not (source_dir / "session.json").is_file():
            return None

        if self.format_version == 9:
            expected_instance = None
            if isinstance(source, StoredSession):
                expected_instance = source.instance
            elif isinstance(source, Session) and source.journal is not None:
                expected_instance = source.journal.view.instance
            new_session = self._fork_journal(source_dir, title, expected_instance)
        else:
            with self._locks.checkpoint(
                source_dir,
                timeout=_COMMIT_LOCK_RETRY_DEADLINE_S,
                session_id=source_dir.name,
            ):
                with (source_dir / "session.json").open(encoding="utf-8") as handle:
                    source_snapshot = load_session_snapshot(json.load(handle))
                new_session = self._publish_fork(
                    source_dir=source_dir,
                    source_snapshot=source_snapshot,
                    title=title,
                )
        if activate:
            try:
                self._activate(new_session)
            except BaseException:
                self.delete_owned_session(new_session, only_if_empty=False)
                raise
        return new_session

    def _fork_journal(
        self, source_dir: pathlib.Path, title: str | None, expected_instance: str | None
    ) -> Session:
        from fast_agent.session.journal.branch_copy import prepare
        from fast_agent.session.snapshot import SessionAnalysisSnapshot

        session_id = self.generate_session_id()
        directory = self.base_dir / session_id
        target = wire.Manifest.empty(session_id, workspace=self.workspace_dir)
        # Immutable reads don't stall normal publication, and no destination
        # lease is acquired until every source byte has been detached.
        with retention.reading(source_dir):
            source = application.read_snapshot(source_dir, workspace=self.workspace_dir)
            if expected_instance is not None and source.view.instance != expected_instance:
                raise ValueError("cannot fork a replaced session")
            cloned = clone_session_snapshot_for_fork(
                application.profile(source),
                new_session_id=session_id,
                copied_history_files={},
                cloned_at=target.created,
                title=title,
            )
            cloned.analysis = SessionAnalysisSnapshot()
            events, objects = prepare(source, self.home_dir, target, workspace=self.workspace_dir)
        lease = self._locks.acquire_owner(
            directory,
            started_at=self._started_at,
            surface=self._surface,
            token=secrets.token_urlsafe(24),
            session_id=session_id,
        )
        created = False
        try:
            directory.mkdir(mode=0o700)
            created = True
            journal = Journal.attach(directory, self._locks, lease, new=target)
            try:
                application.publish(journal, cloned, events, objects)
            except BaseException:
                journal.close_sync(abort=True)
                raise
            session = Session(cloned, directory, manager=self, lease=lease, journal=journal)
            self._register_handle(session)
            return session
        except BaseException:
            if created:
                shutil.rmtree(directory, ignore_errors=True)
            self._locks.release_and_cleanup_if_deleted(lease, directory)
            raise

    def _publish_fork(
        self,
        *,
        source_dir: pathlib.Path,
        source_snapshot: SessionSnapshot,
        title: str | None,
    ) -> Session:
        session_id = self.generate_session_id()
        session_dir = (self.base_dir / session_id).resolve()
        lease = self._locks.acquire_owner(
            session_dir,
            started_at=self._started_at,
            surface=self._surface,
            token=secrets.token_urlsafe(24),
            session_id=session_id,
        )
        staging_root = self.base_dir / ".staging"
        staging_root.mkdir(exist_ok=True)
        staging_dir = staging_root / f"{session_id}-{lease.owner.token}"
        try:
            staging_dir.mkdir()
            created_at = datetime.now(timezone.utc)
            copied_history_files = self._copy_fork_history_files(
                source_dir=source_dir,
                snapshot=source_snapshot,
                dest_dir=staging_dir,
            )
            self._copy_fork_ptc_store_files(
                source_dir=source_dir,
                snapshot=source_snapshot,
                dest_dir=staging_dir,
                session_dir=session_dir,
            )
            forked_snapshot = clone_session_snapshot_for_fork(
                source_snapshot,
                new_session_id=session_id,
                copied_history_files=copied_history_files,
                cloned_at=created_at,
                title=title,
            )
            self._copy_fork_archives(
                source_dir=source_dir,
                snapshot=forked_snapshot,
                dest_dir=staging_dir,
            )
            atomic_write_json(
                staging_dir / "session.json",
                forked_snapshot.model_dump(mode="json"),
                indent=2,
            )
            os.replace(staging_dir, session_dir)
            session = Session(forked_snapshot, session_dir, manager=self, lease=lease)
            self._register_handle(session)
            return session
        except BaseException:
            shutil.rmtree(staging_dir, ignore_errors=True)
            self._locks.release_and_cleanup_if_deleted(lease, session_dir)
            raise

    def _prune_sessions(self, max_sessions: int | None = None) -> None:
        """Remove older sessions beyond the rolling window."""
        if max_sessions is None:
            if self.format_version == 9:
                return  # The display window is not authorization to discard retained branches.
            max_sessions = get_session_history_window()
        if max_sessions <= 0:
            return
        sessions = self.list_sessions()
        if len(sessions) <= max_sessions:
            return
        current_id = self._current_session.session_id if self._current_session else None
        for stored in sessions[max_sessions:]:
            if current_id and stored.session_id == current_id:
                continue
            if is_session_pinned(stored):
                continue
            self.delete_session(stored.session_id)

    def resolve_session_selection(
        self, name: str | None
    ) -> tuple[str | None, StoredSession | None]:
        """Resolve a selector and return the unleased profile if resolution read one.

        Exact IDs may resolve without reading metadata. Only an omitted name
        means resume latest. Owning or hydrating still requires a fresh load.
        """
        session_name = strip_to_none(name)
        if not session_name:
            return None, None
        if session_name.isdigit():
            try:
                ordinal = int(session_name)
            except ValueError:
                # Not all Unicode digits can be parsed, and Python limits long integers.
                ordinal = 0
            if ordinal > 0:
                sessions = apply_session_window(self.list_sessions(include_empty=False))
                if ordinal <= len(sessions):
                    selected = sessions[ordinal - 1]
                    return selected.session_id, selected
        prefix = journal_selector_prefix(session_name) if self.format_version == 9 else None
        if prefix:
            # Count names before reading any profiles. Unreadable sessions must
            # neither redirect exact IDs nor make shared prefixes look unique.
            try:
                names = os.listdir(self.base_dir)
                candidates = [
                    sid for sid in names if sid.startswith(prefix) and _JOURNAL_ID.fullmatch(sid)
                ]
                if session_name in names or len(candidates) != 1:
                    # None would resume latest rather than fail the requested lookup.
                    return session_name, None
                stored = self.read_session(candidates[0])
            except (OSError, ValueError):
                return session_name, None
            if stored is None or stored.snapshot.execution.child_link is not None:
                return session_name, None
            return stored.session_id, stored
        if (
            self.format_version == 9
            and _normalize_explicit_session_id(session_name) == session_name
        ):
            try:
                if (self.base_dir / session_name).exists(follow_symlinks=False):
                    return session_name, None
            except OSError:
                return session_name, None
        sessions = self.list_sessions()
        for session in sessions:
            if session.session_id == session_name:
                return session_name, session
        matches = [
            session
            for session in sessions
            if session.session_id.endswith(f"-{session_name}")
            and SESSION_ID_PATTERN.match(session.session_id)
        ]
        if len(matches) == 1:
            return matches[0].session_id, matches[0]
        for session in sessions:
            if session.snapshot.continuation.lineage.acp_session_id == session_name:
                return session.session_id, session
        return session_name, None

    def resolve_session_name(self, name: str | None) -> str | None:
        """Public wrapper to resolve a session identifier or ordinal index."""
        return self.resolve_session_selection(name)[0]

    def generate_session_id(self) -> str:
        """Generate a unique session identifier without creating a session."""
        session_id = self._generate_session_id()
        session_dir = self.base_dir / session_id
        while session_dir.exists():
            session_id = self._generate_session_id()
            session_dir = self.base_dir / session_id
        return session_id

    def _generate_session_id(self) -> str:
        """Generate a secure session identifier."""
        if self.format_version == 9:
            return uuid4().hex
        timestamp = datetime.now().strftime(SESSION_TIMESTAMP_FORMAT)
        random_suffix = "".join(
            secrets.choice(SESSION_ID_ALPHABET) for _ in range(SESSION_ID_LENGTH)
        )
        return f"{timestamp}-{random_suffix}"

    @staticmethod
    def _copy_history_file(src_path: pathlib.Path, dest_dir: pathlib.Path) -> str:
        dest_name = src_path.name
        dest_path = _resolve_contained_session_file(dest_dir, dest_name, must_exist=False)
        if dest_path.exists():
            stem = src_path.stem
            suffix = src_path.suffix
            counter = 1
            while dest_path.exists():
                dest_name = f"{stem}_{counter}{suffix}"
                dest_path = _resolve_contained_session_file(dest_dir, dest_name, must_exist=False)
                counter += 1
        atomic_write_bytes(dest_path, src_path.read_bytes())
        return dest_name

    def _copy_fork_history_files(
        self,
        *,
        source_dir: pathlib.Path,
        snapshot: SessionSnapshot,
        dest_dir: pathlib.Path,
    ) -> dict[str, str]:
        copied_history_files: dict[str, str] = {}
        for agent_snapshot in snapshot.continuation.agents.values():
            history_file = agent_snapshot.history_file
            if history_file is None or history_file in copied_history_files:
                continue

            src_path = _resolve_contained_session_file(source_dir, history_file, must_exist=False)
            if not src_path.is_file():
                logger.warning(
                    "Session history file missing during fork",
                    data={"session": snapshot.session_id, "file": history_file},
                )
                continue

            copied_history_files[history_file] = self._copy_history_file(src_path, dest_dir)
        return copied_history_files

    @staticmethod
    def _copy_fork_archives(
        *,
        source_dir: pathlib.Path,
        snapshot: SessionSnapshot,
        dest_dir: pathlib.Path,
    ) -> None:
        """Follow only the archive chains reachable from the staged histories."""
        from fast_agent.history.atif_reconstruction import (
            HistoryArchiveUnavailableError,
            HistoryReconstructionError,
            reconstruct_history,
        )
        from fast_agent.mcp.prompt_serialization import load_messages

        def stage_archive(name: str, data: bytes) -> None:
            if not name.startswith("compacted_") or not name.endswith(".json"):
                raise ValueError(f"Invalid compaction archive filename: {name!r}")
            target = _resolve_contained_session_file(dest_dir, name, must_exist=False)
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError(f"Conflicting compaction archive: {name!r}")
                return
            atomic_write_bytes(target, data)

        for agent_name, agent in snapshot.continuation.agents.items():
            if agent.history_file is None:
                continue
            history = load_messages(str(dest_dir / agent.history_file))
            try:
                reconstruct_history(
                    history, source_dir, agent_name, on_verified_archive=stage_archive
                )
            except HistoryArchiveUnavailableError as exc:
                # Disabled persistence and old sessions may never have had an
                # archive. Preserve resume without guessing or weakening export.
                logger.warning(
                    "Forking session without full compaction history",
                    data={"session": source_dir.name, "agent": agent_name, "error": str(exc)},
                )
            except HistoryReconstructionError as exc:
                raise ValueError(f"Cannot fork history for agent {agent_name!r}: {exc}") from exc

    def _copy_fork_ptc_store_files(
        self,
        *,
        source_dir: pathlib.Path,
        snapshot: SessionSnapshot,
        dest_dir: pathlib.Path,
        session_dir: pathlib.Path,
    ) -> None:
        """Copy data and bind verified functions to the final, not staging, directory."""
        for agent_name, agent_snapshot in snapshot.continuation.agents.items():
            filename = agent_snapshot.ptc_store_file
            if filename is None:
                continue
            src_path = _resolve_contained_session_file(source_dir, filename, must_exist=False)
            if not src_path.is_file():
                continue
            dest_path = _resolve_contained_session_file(dest_dir, filename, must_exist=False)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            scope = HelperScope(self.workspace_dir, source_dir, agent_name)
            atomic_write_bytes(dest_path, scope.fork(read_store(src_path), session_dir))

    def _has_owned_descendant(self, session_dir: pathlib.Path) -> bool:
        children_dir = session_dir / "children"
        if not children_dir.is_dir():
            return False
        for child_dir in children_dir.iterdir():
            if self.format_version == 9 and child_dir.is_symlink():
                raise ValueError("unexpected symbolic link under children")
            if not child_dir.is_dir():
                continue
            if self.format_version == 9 and child_dir.name == "sessions-v9":
                # Dedicated children have a private store and owner namespace.
                child_locks = SessionLockStore(child_dir)
                if any(
                    child_locks.is_owned(path) or self._has_owned_descendant(path)
                    for path in child_dir.iterdir()
                    if not path.name.startswith(".") and path.is_dir()
                ):
                    return True
                continue
            resolved_child = child_dir.resolve()
            if self.is_session_owned(resolved_child):
                return True
            if self._has_owned_descendant(resolved_child):
                return True
        return False

    def _publish_terminal_pointer(
        self,
        session: Session,
        binding: SessionTerminalAttachmentSnapshot,
    ) -> None:
        if not binding.core_id:
            return
        write_terminal_pointer(
            HcTerminalPointer(
                core_id=binding.core_id,
                terminal_id=binding.terminal_id,
                home_dir=self.home_dir,
                session_id=session.session_id,
                session_dir=session.directory,
                # Workers can start before the first turn saves an active agent.
                agent_name=session.snapshot.continuation.active_agent
                or self._terminal_default_agent,
                trace_context=self._terminal_trace,
                format_version=self.format_version,
                instance=session.journal.view.instance if session.journal is not None else None,
                owner_digest=(
                    owner_digest(session.journal.owner_token)
                    if session.journal is not None
                    else None
                ),
            )
        )

    @contextlib.contextmanager
    def advertise_trace(self, context: TraceContext) -> Generator[None, None, None]:
        """Expose a live run only in the ephemeral pointer, never saved history."""

        def publish(value: TraceContext | None) -> None:
            self._terminal_trace = value
            current = self._current_session
            if self._terminal_binding and current and self.owns_session(current):
                self._publish_terminal_pointer(current, self._terminal_binding)

        previous = self._terminal_trace
        publish(context)
        try:
            yield
        finally:
            publish(previous)

    def bind_terminal(
        self, terminal_id: str, *, core_id: str | None = None, default_agent: str | None = None
    ) -> None:
        """Bind active interactive sessions in this manager to a terminal identity."""
        self._terminal_default_agent = default_agent
        self._terminal_binding = SessionTerminalAttachmentSnapshot(
            core_id=core_id,
            terminal_id=terminal_id,
            active=True,
        )
        current = self._current_session
        if current is not None and self.owns_session(current):
            current.set_terminal_attachment(self._terminal_binding)
            self._publish_terminal_pointer(current, self._terminal_binding)

    async def close_terminal_binding_after_saves(self) -> None:
        """Close the terminal binding once any in-flight history save has finished."""
        current = self._current_session
        if current is not None:
            await current.wait_for_history_save()
        self.close_terminal_binding_cleanly()

    def close_terminal_binding_cleanly(self) -> None:
        """Mark the currently bound session cleanly closed BEFORE unlinking pointer (INV-8)."""
        binding = self._terminal_binding
        current = self._current_session
        if binding is None or current is None or not self.owns_session(current):
            self._terminal_binding = None
            return
        core_id, terminal_id = current._commit_clean_close_metadata()
        self._terminal_binding = None
        unlink_core = core_id or binding.core_id
        unlink_terminal = terminal_id or binding.terminal_id
        if unlink_core:
            current._unlink_terminal(unlink_core, unlink_terminal)

    def _activate(self, session: Session) -> None:
        current = self._current_session
        if not self._retain_multiple and current is not None and current is not session:
            if current.state is not HandleState.CLOSED:
                idle_now = current._gate.defer_drain_close(current._finalize_after_drain)
                if current.state is HandleState.DRAINING:
                    core_id, terminal_id = current._commit_clean_close_metadata()
                    if core_id and terminal_id:
                        current._unlink_terminal(core_id, terminal_id)
                if idle_now:
                    current._finalize_closed()
        self._current_session = session
        if self._terminal_binding is not None and self.owns_session(session):
            session.set_terminal_attachment(self._terminal_binding)
            self._publish_terminal_pointer(session, self._terminal_binding)

    def owns_session(self, target: str | pathlib.Path | StoredSession | Session) -> bool:
        """Return whether this manager retains the session owner lease."""
        resolved = self._validate_target(target)
        if resolved is None:
            return False
        return self.get_owned_session(target) is not None

    def is_session_owned(self, target: str | pathlib.Path | StoredSession | Session) -> bool:
        """Return whether this manager or another live process holds the owner lease."""
        resolved = self._validate_target(target)
        if resolved is None:
            return False
        if self.get_owned_session(resolved) is not None:
            return True
        return self._locks.is_owned(resolved)

    def owned_elsewhere(self, target: str | pathlib.Path | StoredSession | Session) -> bool:
        """Return whether another manager or process holds the session owner lease."""
        resolved = self._validate_target(target)
        if resolved is None:
            return False
        if self.get_owned_session(resolved) is not None:
            return False
        return self._locks.is_owned(resolved)

    def retire_terminal_binding(
        self,
        session_id: str,
        terminal_id: str,
        *,
        core_id: str | None = None,
        expected_updated_at: datetime | None = None,
        expected_instance: str | None = None,
    ) -> None:
        """Mark a previously interrupted session's terminal binding inactive without loading it."""
        expected_utc = (
            normalize_utc_datetime(expected_updated_at) if expected_updated_at is not None else None
        )

        def _retire(snap: SessionSnapshot) -> None:
            attachment = snap.execution.terminal_attachment
            if attachment is None or not attachment.active or attachment.terminal_id != terminal_id:
                return
            if (
                core_id is not None
                and attachment.core_id is not None
                and attachment.core_id != core_id
            ):
                return
            if expected_utc is not None and attachment.updated_at != expected_utc:
                return
            snap.execution.terminal_attachment = SessionTerminalAttachmentSnapshot(
                core_id=core_id if core_id is not None else attachment.core_id,
                terminal_id=terminal_id,
                active=False,
                updated_at=datetime.now(timezone.utc),
            )

        try:
            self.patch_unowned(session_id, _retire, expected_instance=expected_instance)
        except SessionBusyError:
            return

    def find_interrupted_terminal_session(
        self,
        terminal_id: str,
        *,
        core_id: str | None = None,
    ) -> StoredSession | None:
        """Return the most recently bound interrupted, unlocked session for ``terminal_id``."""
        candidates: list[tuple[datetime, StoredSession, bool]] = []
        for stored in self.list_sessions(include_empty=False):
            snapshot = stored.snapshot
            if not snapshot.execution.resumable:
                continue
            attachment = snapshot.execution.terminal_attachment
            if attachment is None or attachment.terminal_id != terminal_id:
                continue
            if (
                core_id is not None
                and attachment.core_id is not None
                and attachment.core_id != core_id
            ):
                continue
            order_ts = attachment.updated_at or snapshot.last_activity
            candidates.append((order_ts, stored, attachment.active))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _ts, stored, active in candidates:
            if not active:
                return None
            if self.owned_elsewhere(stored.directory):
                continue
            return stored
        return None

    def release_session(self, target: str | pathlib.Path | StoredSession | Session) -> None:
        """Abort and release one owned session handle."""
        resolved = self._validate_target(target)
        if resolved is None:
            return
        handle = self.get_owned_session(target)
        if handle is not None:
            # Harness and ACP release rather than close_cleanly. Only index
            # an idle journal, after fencing both host and journal admissions.
            handle._abort(checkpoint_if_idle=True)

    def close(self) -> None:
        """Abort and release all owned session handles (keeping busy entries until lease release)."""
        with self._map_lock:
            handles = list(self._owned_by_dir.values())
            self._current_session = None
        for handle in handles:
            handle.abort()
            if handle.state is not HandleState.CLOSED:
                block_fast_exit("session.undrained")

    def set_current_session(self, session: Session) -> None:
        """Set the current session."""
        if session.manager is not self:
            raise ValueError("Session handle does not belong to this SessionManager")
        self._validate_store_dir(session.directory)
        if self.get_owned_session(session) is not session or session.state is not HandleState.OPEN:
            raise SessionClosedError(session.session_id)
        self._activate(session)


_session_manager: SessionManager | None = None


def reset_session_manager() -> None:
    """Reset the global session manager (forces reinitialization)."""
    global _session_manager
    if _session_manager is not None:
        _session_manager.close()
    _session_manager = None


def set_session_manager(manager: SessionManager) -> None:
    """Set the process-level session manager for legacy consumers."""
    global _session_manager
    if _session_manager is not None and _session_manager is not manager:
        _session_manager.close()
    _session_manager = manager


def get_session_manager(
    *,
    cwd: pathlib.Path | None = None,
    home_override: str | pathlib.Path | None = None,
    respect_env_override: bool = True,
) -> SessionManager:
    """Return the registered process-level session manager."""
    explicit_cwd = cwd is not None
    resolved_cwd = cwd.resolve() if cwd is not None else pathlib.Path.cwd().resolve()
    home_override = _session_home_override(
        cwd=resolved_cwd,
        explicit_cwd=explicit_cwd,
        home_override=home_override,
        respect_env_override=respect_env_override,
    )
    expected_paths = resolve_home_paths(cwd=resolved_cwd, override=home_override)
    if _session_manager is None:
        raise RuntimeError(
            "No active session manager has been registered. Create a SessionManager at the "
            "runtime/session boundary and pass it through Context or CommandContext."
        )
    if _session_manager.base_dir != session_root(
        expected_paths.root, _session_manager.format_version
    ):
        raise RuntimeError(
            "Active session manager does not match the requested session store. Pass the "
            "correct SessionManager explicitly instead of resolving a new one."
        )
    if explicit_cwd and _session_manager.workspace_dir != resolved_cwd:
        raise RuntimeError(
            "Active session manager workspace does not match the requested cwd. Pass the "
            "correct SessionManager explicitly instead of switching the global manager."
        )
    return _session_manager


def get_active_session_manager() -> SessionManager:
    """Return the process-level session manager without resolving a store."""
    if _session_manager is None:
        raise RuntimeError("No active session manager has been registered")
    return _session_manager
