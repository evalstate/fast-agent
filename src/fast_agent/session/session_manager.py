"""
Session management for fast-agent.

Provides automatic saving and loading of conversation sessions in the fast-agent home.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import pathlib
import re
import secrets
import shutil
import string
import tempfile
import threading
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, cast

from filelock import FileLock, Timeout

from fast_agent.constants import DEFAULT_HOME_DIR
from fast_agent.core.logging.logger import get_logger
from fast_agent.paths import resolve_home_paths
from fast_agent.ptc.context_blocks import user_authored_text
from fast_agent.session.history_agent import HistoryAgent
from fast_agent.session.locking import (
    SessionBusyError,
    SessionCheckpointBusyError,
    SessionLockStore,
    SessionOwner,
    SessionOwnerLease,
)
from fast_agent.session.snapshot import (
    PtcStoreProvider,
    SessionChildLinkSnapshot,
    SessionExecutionStatus,
    SessionSnapshot,
    SessionTerminalAttachmentSnapshot,
    capture_session_snapshot,
    clone_session_snapshot_for_fork,
    load_session_snapshot,
    session_info_from_snapshot,
    session_receipt_watermark,
    snapshot_from_session_info,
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
    remove_terminal_pointer,
    write_terminal_pointer,
)
from fast_agent.session.trajectory import TRAJECTORIES_DIR
from fast_agent.utils.async_utils import run_coroutine
from fast_agent.utils.text import strip_to_none

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.ptc.store import SandboxStore
    from fast_agent.session.hydrator import SessionHydrationResult, SessionHydrationWarning
    from fast_agent.session.identity import SessionSaveIdentity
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


def session_metadata_title(metadata: Mapping[str, object] | None) -> str | None:
    """Extract the first displayable title or preview from session metadata."""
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


def display_session_name(name: str) -> str:
    """Return a display-friendly session name without timestamp prefixes."""
    if SESSION_ID_PATTERN.match(name) and "-" in name:
        return name.split("-", 1)[1]
    return name


def is_session_pinned(info: "SessionInfo") -> bool:
    """Return True if the session is marked as pinned."""
    value = info.metadata.get("pinned") if isinstance(info.metadata, dict) else None
    return value is True


def _sanitize_component(name: str, limit: int = 100) -> str:
    """Sanitize a name for filesystem safety."""
    name = name.replace(" ", "_").replace("/", "_").replace("\\", "_")
    name = "".join(c for c in name if c.isalnum() or c in "_-.")
    return name[:limit] or "agent"


def ptc_store_filename(agent_name: str) -> str:
    """The session file holding the values an agent's PTC code kept with ``store()``."""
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
    if pathlib.Path(requested_id).name != requested_id:
        return None
    return requested_id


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
    sessions: "Sequence[SessionInfo]",
    limit: int | None = None,
) -> list["SessionInfo"]:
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
    visible_names = {session.name for session in visible}
    overflow_pinned = [
        session
        for session in session_list[limit:]
        if is_session_pinned(session) and session.name not in visible_names
    ]
    return visible + overflow_pinned


def summarize_session_histories(session: "Session") -> dict[str, int]:
    """Summarize available histories for a session by agent name."""
    history_files = list(session.info.history_files)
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
                data={"session": session.info.name, "file": filename, "error": str(exc)},
            )
    return summary


@dataclass
class SessionInfo:
    """Metadata about a session."""

    name: str
    created_at: datetime
    last_activity: datetime
    history_files: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> SessionInfo:
        """Create SessionInfo from a ``to_dict()`` payload or current session snapshot."""
        if "schema_version" in data:
            return session_info_from_snapshot(load_session_snapshot(data))
        return cls(
            name=data["name"],
            created_at=datetime.fromisoformat(data["created_at"]),
            last_activity=datetime.fromisoformat(data["last_activity"]),
            history_files=list(data.get("history_files", [])),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "created_at": self.created_at.isoformat(),
            "last_activity": self.last_activity.isoformat(),
            "history_files": self.history_files,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class ResumeSessionAgentsResult:
    """Structured result for SessionManager.resume_session_agents."""

    session: Session
    loaded: dict[str, pathlib.Path]
    missing_agents: list[str]
    usage_notices: list[str] = field(default_factory=list)
    warnings: list[SessionHydrationWarning] = field(default_factory=list)
    active_agent: str | None = None


@dataclass(frozen=True, slots=True)
class SessionDeleteResult:
    """Detailed persisted session deletion outcome."""

    session_id: str
    status: Literal["deleted", "not_found", "invalid", "busy", "error"]
    owner: SessionOwner | None = None

    @property
    def deleted(self) -> bool:
        return self.status == "deleted"


@dataclass(frozen=True, slots=True)
class SessionPruneResult:
    """Detailed persisted session pruning outcome."""

    removed: int
    busy: tuple[SessionDeleteResult, ...] = ()


def _is_directory_user_visible(session_dir: pathlib.Path) -> bool:
    """Evaluate whether a session directory contains user-visible content on disk."""
    if not session_dir.is_dir():
        return False
    metadata_file = session_dir / "session.json"
    if metadata_file.is_file():
        try:
            with metadata_file.open(encoding="utf-8") as handle:
                snapshot = load_session_snapshot(json.load(handle))
            info = session_info_from_snapshot(snapshot)
        except Exception:
            return True
        if is_session_pinned(info) or session_metadata_title(info.metadata) is not None:
            return True
        if info.history_files:
            return True
        if any(agent.history_file for agent in snapshot.continuation.agents.values()):
            return True
        history_map = info.metadata.get("last_history_by_agent")
        if isinstance(history_map, dict) and history_map:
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


@dataclass(slots=True, weakref_slot=True)
class _SessionPersistenceState:
    """Manager-owned persistence coordinator shared by all handles for one incarnation."""

    session_id: str
    directory: pathlib.Path
    lock_id: str
    incarnation: int
    save_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending_saves: int = 0
    deleted: bool = False
    retained: bool = False
    lease: SessionOwnerLease | None = None
    # Weak reference to the store object and revision last written per agent, so
    # unchanged stores are skipped on frequent checkpoints without retaining dead stores.
    saved_ptc_stores: dict[str, tuple[weakref.ref[SandboxStore], int]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _PreparedSaveRequest:
    """Immutable agent-owned save payload frozen before awaiting the save FIFO."""

    export_agent: AgentProtocol
    prepared_snapshot: SessionSnapshot
    first_preview: str | None
    last_user_prompt: str | None
    agent_name: str | None
    rotating: bool
    current_filename: str | None
    previous_filename: str | None
    target_filename: str
    checkpoint: bool
    ptc_agent_name: str | None
    ptc_store: SandboxStore | None
    ptc_revision: int | None
    ptc_state: str | None
    ptc_unlink: bool


class Session:
    """Represents a single conversation session."""

    def __init__(
        self,
        info: SessionInfo,
        directory: pathlib.Path,
        *,
        manager: SessionManager | None = None,
    ) -> None:
        """Initialize session."""
        self.info = info
        self.directory = directory
        self._manager = manager
        self._state = (
            manager._get_or_create_state(info.name, directory)
            if manager is not None
            else _SessionPersistenceState(
                session_id=info.name,
                directory=directory.resolve(),
                lock_id=info.name,
                incarnation=0,
            )
        )

    @property
    def manager(self) -> SessionManager | None:
        """Return the manager that owns this session, when available."""
        return self._manager

    def _is_invalidated(self) -> bool:
        if self._state.deleted or not self.directory.exists():
            return True
        if self._manager is not None:
            key = self._state.directory
            active_state = self._manager._session_states.get(key)
            if active_state is not None and active_state is not self._state:
                return True
            live_state = self._manager._live_states.get(key)
            if live_state is not None and live_state is not self._state:
                return True
        return False

    def _capture_save_request(
        self,
        agent: AgentProtocol,
        filename: str | None,
        *,
        agent_registry: Mapping[str, AgentProtocol] | None,
        identity: "SessionSaveIdentity | None",
        resolved_prompts: Mapping[str, str] | None,
        checkpoint: bool,
    ) -> _PreparedSaveRequest:
        """Freeze all agent-owned state synchronously before any potentially-contended await."""
        messages = list(agent.message_history)
        export_agent = cast("AgentProtocol", HistoryAgent(agent=agent, message_history=messages))
        first_preview = _first_user_preview(messages)
        last_user_prompt = _last_user_prompt(messages)

        rotating = filename is None
        current_filename: str | None = None
        previous_filename: str | None = None
        agent_name = getattr(agent, "name", None)

        if filename is None:
            agent_label = _sanitize_component(agent_name or "agent")
            current_filename = f"history_{agent_label}.json"
            previous_filename = f"history_{agent_label}_previous.json"
            target_filename = current_filename
        else:
            target_filename = filename

        ptc_agent_name: str | None = None
        ptc_store: SandboxStore | None = None
        ptc_revision: int | None = None
        ptc_state: str | None = None
        ptc_unlink = False
        if isinstance(agent, PtcStoreProvider) and (store := agent.ptc_store) is not None:
            store_revision = store.revision
            saved = self._state.saved_ptc_stores.get(agent.name)
            if not (saved is not None and saved[0]() is store and saved[1] == store_revision):
                ptc_agent_name = agent.name
                ptc_store = store
                ptc_revision = store_revision
                if len(store) == 0:
                    ptc_unlink = True
                else:
                    ptc_state = store.to_state()

        prepared_snapshot = capture_session_snapshot(
            session=self,
            active_agent=agent,
            agent_registry=agent_registry,
            identity=identity or self._default_save_identity(),
            resolved_prompts=resolved_prompts,
            refresh_git=not checkpoint,
        )

        return _PreparedSaveRequest(
            export_agent=export_agent,
            prepared_snapshot=prepared_snapshot,
            first_preview=first_preview,
            last_user_prompt=last_user_prompt,
            agent_name=agent_name,
            rotating=rotating,
            current_filename=current_filename,
            previous_filename=previous_filename,
            target_filename=target_filename,
            checkpoint=checkpoint,
            ptc_agent_name=ptc_agent_name,
            ptc_store=ptc_store,
            ptc_revision=ptc_revision,
            ptc_state=ptc_state,
            ptc_unlink=ptc_unlink,
        )

    async def save_history(
        self,
        agent: AgentProtocol,
        filename: str | None = None,
        *,
        agent_registry: Mapping[str, AgentProtocol] | None = None,
        identity: "SessionSaveIdentity | None" = None,
        resolved_prompts: Mapping[str, str] | None = None,
        checkpoint: bool = False,
    ) -> str | None:
        """Save agent history to this session.

        ``checkpoint`` marks frequent mid-turn saves: history is written as
        compact JSON and previously captured git state is reused instead of
        re-queried. Turn-boundary saves keep the full-fidelity behaviour.

        Returns the persisted history file path, or ``None`` if this session
        incarnation was deleted or invalidated before commit.
        """
        state = self._state
        if self._is_invalidated():
            return None
        if self._manager is not None:
            self._manager._acquire_owner_for_state(state, retain=False)
        state.pending_saves += 1
        if self._manager is not None:
            self._manager._session_states[state.directory] = state
        try:
            request = self._capture_save_request(
                agent,
                filename,
                agent_registry=agent_registry,
                identity=identity,
                resolved_prompts=resolved_prompts,
                checkpoint=checkpoint,
            )
            async with state.save_lock:
                return await self._save_history_transaction(request)
        finally:
            state.pending_saves -= 1
            if state.pending_saves == 0 and not state.retained:
                if self._manager is not None:
                    self._manager._release_state_lease(state)

    async def wait_for_history_save(self) -> None:
        """Wait for all pending history saves on this session incarnation to finish."""
        state = self._state
        while state.pending_saves > 0:
            async with state.save_lock:
                if state.pending_saves == 0:
                    break
            await asyncio.sleep(0)

    def _staging_dir(self) -> pathlib.Path:
        if self._manager is not None:
            staging_root = self._manager.base_dir / ".staging"
        else:
            staging_root = self.directory.parent / ".staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        return staging_root

    @staticmethod
    def _write_path_fsync(path: pathlib.Path, text: str) -> None:
        with path.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())

    async def _acquire_commit_lock(self) -> FileLock | None:
        """Acquire the checkpoint lock with bounded async backoff.

        Returns the acquired ``FileLock``, or ``None`` if this incarnation was
        invalidated or its lease was released while waiting. Raises
        ``SessionCheckpointBusyError`` once the bounded retry window is exhausted.
        """
        manager = self._manager
        if manager is None:
            raise RuntimeError("Persisted session operations require an owning SessionManager.")
        deadline = time.monotonic() + _COMMIT_LOCK_RETRY_DEADLINE_S
        delay = _COMMIT_LOCK_INITIAL_DELAY_S
        while True:
            if self._is_invalidated() or self._state.lease is None:
                return None
            lock = manager._locks.auxiliary(self._state.lock_id, "checkpoint", timeout=0)
            try:
                lock.acquire()
                return lock
            except Timeout:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SessionCheckpointBusyError(self.info.name) from None
                await asyncio.sleep(min(delay, remaining))
                delay = min(delay * 2, _COMMIT_LOCK_MAX_DELAY_S)

    async def _save_history_transaction(
        self,
        request: _PreparedSaveRequest,
    ) -> str | None:
        """Stage history and PTC files off-lock, then commit synchronously under checkpoint lock."""
        from fast_agent.history.history_exporter import HistoryExporter

        if self._is_invalidated() or self._state.lease is None:
            return None

        existing_before_prepare = self._load_snapshot_or_compatibility()
        prev_last_prompt = existing_before_prepare.metadata.last_user_prompt
        first_preview = (
            request.first_preview
            if existing_before_prepare.metadata.first_user_preview is None
            and "first_user_preview" not in self.info.metadata
            else None
        )
        last_user_prompt = request.last_user_prompt
        rotating = request.rotating
        current_filename = request.current_filename
        previous_filename = request.previous_filename
        target_filename = request.target_filename
        agent_name = request.agent_name
        checkpoint = request.checkpoint

        ptc_record: tuple[str, SandboxStore, int] | None = None
        ptc_state: str | None = None
        ptc_unlink = False
        if (
            request.ptc_agent_name is not None
            and request.ptc_store is not None
            and request.ptc_revision is not None
        ):
            saved = self._state.saved_ptc_stores.get(request.ptc_agent_name)
            if not (
                saved is not None
                and saved[0]() is request.ptc_store
                and saved[1] == request.ptc_revision
            ):
                ptc_record = (request.ptc_agent_name, request.ptc_store, request.ptc_revision)
                ptc_state = request.ptc_state
                ptc_unlink = request.ptc_unlink

        prepared_snapshot = request.prepared_snapshot

        target_path = self.directory / target_filename
        staging_dir = self._staging_dir()
        history_tmp: pathlib.Path | None = None
        ptc_tmp: pathlib.Path | None = None

        try:
            # --- Prepare phase (async, NO checkpoint FileLock held) ---
            # Keep the destination suffix so HistoryExporter selects the exact
            # format for the target filename (suffixless targets stay delimited text).
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                delete=False,
                dir=staging_dir,
                prefix=f".{self.info.name}.{_sanitize_component(target_path.name)}.tmp-",
                suffix=target_path.suffix or ".tmp",
            ) as handle:
                history_tmp = pathlib.Path(handle.name)

            await HistoryExporter.save(request.export_agent, str(history_tmp), compact=checkpoint)

            if ptc_record is not None and ptc_state is not None:
                ptc_filename = ptc_store_filename(ptc_record[0])
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    delete=False,
                    dir=staging_dir,
                    prefix=f".{self.info.name}.{ptc_filename}.tmp-",
                    suffix=".json",
                ) as handle:
                    ptc_tmp = pathlib.Path(handle.name)
                ptc_tmp_path = ptc_tmp
                ptc_payload = ptc_state
                ptc_cancelled = threading.Event()

                def _write_ptc_cancellable() -> None:
                    if ptc_cancelled.is_set():
                        return
                    try:
                        self._write_path_fsync(ptc_tmp_path, ptc_payload)
                    finally:
                        if ptc_cancelled.is_set():
                            ptc_tmp_path.unlink(missing_ok=True)

                try:
                    await asyncio.to_thread(_write_ptc_cancellable)
                except BaseException:
                    ptc_cancelled.set()
                    raise

            # --- Commit phase (bounded async lock retry, then 100% synchronous under lock) ---
            commit_lock = await self._acquire_commit_lock()
            if commit_lock is None:
                return None
            try:
                if self._is_invalidated() or self._state.lease is None:
                    return None

                existing_snapshot = self._load_snapshot_or_compatibility()
                now = datetime.now()
                self.info.last_activity = now

                if rotating and current_filename and previous_filename:
                    current_path = self.directory / current_filename
                    previous_path = self.directory / previous_filename
                    if current_path.exists():
                        current_path.replace(previous_path)
                    history_tmp.replace(current_path)
                else:
                    if target_path.parent != self.directory:
                        target_path.parent.mkdir(parents=True, exist_ok=True)
                    history_tmp.replace(target_path)

                if ptc_record is not None:
                    ptc_agent_name, ptc_store, ptc_revision = ptc_record
                    ptc_path = self.directory / ptc_store_filename(ptc_agent_name)
                    if ptc_unlink:
                        ptc_path.unlink(missing_ok=True)
                    else:
                        assert ptc_tmp is not None
                        ptc_tmp.replace(ptc_path)
                    self._state.saved_ptc_stores[ptc_agent_name] = (
                        weakref.ref(ptc_store),
                        ptc_revision,
                    )

                # Update session info and merge session-owned mutable metadata from disk.
                if rotating and current_filename:
                    history_files = [
                        name
                        for name in self.info.history_files
                        if name not in {current_filename, previous_filename}
                    ]
                    if previous_filename:
                        previous_path = self.directory / previous_filename
                        if previous_path.exists():
                            history_files.append(previous_filename)
                    history_files.append(current_filename)
                    self.info.history_files = history_files
                elif target_filename not in self.info.history_files:
                    self.info.history_files.append(target_filename)

                if agent_name:
                    history_map = self.info.metadata.get("last_history_by_agent")
                    if not isinstance(history_map, dict):
                        history_map = {}
                    history_map[agent_name] = target_filename
                    self.info.metadata["last_history_by_agent"] = history_map

                merged_metadata = existing_snapshot.metadata.model_copy(deep=True)
                if merged_metadata.title is not None:
                    self.info.metadata["title"] = merged_metadata.title
                else:
                    self.info.metadata.pop("title", None)
                if merged_metadata.pinned:
                    self.info.metadata["pinned"] = True
                else:
                    self.info.metadata.pop("pinned", None)
                if merged_metadata.first_user_preview is None and first_preview:
                    merged_metadata.first_user_preview = first_preview
                if merged_metadata.first_user_preview is not None:
                    self.info.metadata["first_user_preview"] = merged_metadata.first_user_preview

                disk_last_prompt = existing_snapshot.metadata.last_user_prompt
                if disk_last_prompt != prev_last_prompt:
                    merged_metadata.last_user_prompt = disk_last_prompt
                elif last_user_prompt:
                    merged_metadata.last_user_prompt = last_user_prompt
                if merged_metadata.last_user_prompt is not None:
                    self.info.metadata["last_user_prompt"] = merged_metadata.last_user_prompt
                else:
                    self.info.metadata.pop("last_user_prompt", None)

                info_extras = snapshot_from_session_info(self.info).metadata.extras
                for extra_key, extra_value in info_extras.items():
                    merged_metadata.extras.setdefault(extra_key, extra_value)

                snapshot = prepared_snapshot
                snapshot.created_at = existing_snapshot.created_at
                snapshot.last_activity = now
                snapshot.execution = existing_snapshot.execution.model_copy(deep=True)
                snapshot.metadata = merged_metadata

                merged_agents = dict(existing_snapshot.continuation.agents)
                merged_agents.update(prepared_snapshot.continuation.agents)
                if agent_name and agent_name in merged_agents:
                    merged_agents[agent_name].history_file = target_filename
                    ptc_fname = ptc_store_filename(agent_name)
                    merged_agents[agent_name].ptc_store_file = (
                        ptc_fname if (self.directory / ptc_fname).is_file() else None
                    )
                snapshot.continuation.agents = merged_agents

                watermark = (
                    existing_snapshot.analysis.receipt_watermark
                    or session_receipt_watermark(self)
                    or {}
                )
                snapshot.analysis.receipt_watermark = dict(watermark)

                if (
                    not checkpoint
                    and snapshot.execution.child_link is not None
                    and snapshot.execution.child_link.tool_name == "hc"
                    and snapshot.execution.status == "running"
                ):
                    snapshot.execution.status = "completed"
                    snapshot.execution.completed_at = now
                self._write_snapshot(snapshot)
                return str(target_path)
            finally:
                commit_lock.release()
        finally:
            for temp_path in (history_tmp, ptc_tmp):
                if temp_path and temp_path.exists():
                    try:
                        temp_path.unlink()
                    except Exception:
                        logger.warning(
                            "Failed to clean up staged session file",
                            data={"path": str(temp_path)},
                        )

    def _save_metadata(self) -> None:
        """Save session metadata without replacing persisted runtime state."""
        with self._mutation_lock():
            self._save_metadata_locked()

    def _save_metadata_locked(self) -> None:
        updated = snapshot_from_session_info(self.info)
        snapshot = self._load_snapshot_or_compatibility()
        snapshot.created_at = updated.created_at
        snapshot.last_activity = updated.last_activity
        snapshot.metadata = updated.metadata
        _merge_compatibility_continuation(snapshot, updated)
        self._write_snapshot(snapshot)

    def _save_snapshot(self, snapshot: SessionSnapshot) -> None:
        """Save a typed snapshot payload."""
        with self._mutation_lock():
            self._write_snapshot(snapshot)

    def persist_receipt_watermark(self, watermark: Mapping[str, int]) -> None:
        """Attach and atomically persist the per-child ``hc`` receipt watermark when ``session.json`` exists."""
        from fast_agent.session.snapshot import set_session_receipt_watermark

        if self._is_invalidated():
            raise RuntimeError(f"Session handle '{self.info.name}' has been invalidated.")
        clean = {
            str(k): int(v)
            for k, v in watermark.items()
            if isinstance(v, int) and not isinstance(v, bool) and v >= 0
        }
        set_session_receipt_watermark(self, clean)
        metadata_file = self.directory / "session.json"
        if not metadata_file.exists():
            return
        with self._mutation_lock():
            snapshot = self._load_snapshot_or_compatibility()
            if snapshot.analysis.receipt_watermark != clean:
                snapshot.analysis.receipt_watermark = clean
                self._write_snapshot(snapshot)

    def _write_snapshot(self, snapshot: SessionSnapshot) -> None:
        metadata_file = self.directory / "session.json"
        payload = snapshot.model_dump(mode="json")
        self._atomic_write_json(metadata_file, payload)

    def _default_save_identity(self) -> "SessionSaveIdentity":
        """Build a compatibility save identity when a caller does not supply one."""
        from fast_agent.session.identity import SessionSaveIdentity

        metadata = self.info.metadata if isinstance(self.info.metadata, dict) else {}
        raw_session_cwd = metadata.get("cwd")
        session_cwd = None
        if isinstance(raw_session_cwd, str) and raw_session_cwd:
            session_cwd = pathlib.Path(raw_session_cwd).expanduser().resolve()

        acp_session_id = metadata.get("acp_session_id")
        manager = self._manager
        if manager is None:
            raise RuntimeError(
                "Session save requires an owning SessionManager. Load or create sessions through "
                "SessionManager, or pass an explicit SessionSaveIdentity."
            )

        return SessionSaveIdentity(
            manager=manager,
            session=self,
            created=False,
            acp_session_id=acp_session_id if isinstance(acp_session_id, str) else None,
            session_cwd=session_cwd,
            session_store_scope="workspace",
            session_store_cwd=manager.workspace_dir,
        )

    def set_pinned(self, pinned: bool) -> None:
        """Pin or unpin the session to prevent auto-pruning."""
        with self._mutation_lock():
            snapshot = self._load_snapshot_or_compatibility()
            snapshot.metadata.pinned = pinned
            if pinned:
                self.info.metadata["pinned"] = True
            else:
                self.info.metadata.pop("pinned", None)
            _merge_compatibility_continuation(snapshot, snapshot_from_session_info(self.info))
            self._write_snapshot(snapshot)

    def has_persisted_content(self) -> bool:
        """Return True when this session has saved conversation history."""
        if self.info.history_files:
            return True
        history_map = self.info.metadata.get("last_history_by_agent")
        if isinstance(history_map, dict) and history_map:
            return True
        trajectory_dir = self.directory / TRAJECTORIES_DIR
        if trajectory_dir.is_dir() and any(trajectory_dir.iterdir()):
            return True
        children_dir = self.directory / "children"
        if children_dir.is_dir() and any(children_dir.iterdir()):
            return True
        return any(self.directory.glob(f"{HISTORY_PREFIX}*{HISTORY_SUFFIX}"))

    def set_execution_status(self, status: SessionExecutionStatus) -> None:
        """Record the terminal lifecycle state for an execution session."""
        with self._mutation_lock():
            snapshot = self._load_snapshot_or_compatibility()
            now = datetime.now()
            snapshot.last_activity = now
            snapshot.execution.status = status
            snapshot.execution.completed_at = now if status != "running" else None
            self.info.last_activity = now
            self._write_snapshot(snapshot)

    def set_terminal_attachment(
        self,
        attachment: SessionTerminalAttachmentSnapshot | None,
    ) -> None:
        """Record or clear the interactive terminal attachment for this session."""
        stamped = (
            attachment.model_copy(update={"updated_at": datetime.now()})
            if attachment is not None and attachment.updated_at is None
            else attachment
        )
        with self._mutation_lock():
            snapshot = self._load_snapshot_or_compatibility()
            snapshot.execution.terminal_attachment = stamped
            self._write_snapshot(snapshot)

    def _load_snapshot_or_compatibility(self) -> SessionSnapshot:
        metadata_file = self.directory / "session.json"
        try:
            with metadata_file.open(encoding="utf-8") as handle:
                return load_session_snapshot(json.load(handle))
        except Exception:
            return snapshot_from_session_info(self.info)

    def load_snapshot(self) -> SessionSnapshot:
        """Load the typed continuation snapshot for this session."""
        with self._checkpoint_lock():
            return self._load_snapshot_or_compatibility()

    def load_snapshot_unlocked(self) -> SessionSnapshot:
        """Load the snapshot without acquiring a checkpoint lock.

        ``session.json`` is replaced atomically, so parent-side inspection of
        live child sessions can read it without colliding with child saves.
        """
        return self._load_snapshot_or_compatibility()

    def is_user_visible(self) -> bool:
        """Return whether this session should appear in interactive session surfaces."""
        if self.has_persisted_content() or is_session_pinned(self.info):
            return True
        return session_metadata_title(self.info.metadata) is not None

    def delete_if_empty(self) -> bool:
        """Delete this session when it only contains startup metadata."""
        if self._is_invalidated() or self._state.pending_saves > 0:
            return False
        manager = self._manager
        if manager is None:
            return False
        return manager.delete_owned_session(self, only_if_empty=True)

    def _atomic_write_json(self, path: pathlib.Path, payload: dict[str, Any]) -> None:
        self._atomic_write_text(path, json.dumps(payload, indent=2))

    def _atomic_write_text(self, path: pathlib.Path, text: str) -> None:
        temp_path: pathlib.Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                delete=False,
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
            ) as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
                temp_path = pathlib.Path(handle.name)
            temp_path.replace(path)
        finally:
            if temp_path and temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    logger.warning(
                        "Failed to clean up session metadata temp file",
                        data={"path": str(temp_path)},
                    )

    def _checkpoint_lock(self):
        manager = self._manager
        if manager is None:
            raise RuntimeError("Persisted session operations require an owning SessionManager.")
        return manager._locks.checkpoint(self._state.lock_id)

    @contextmanager
    def _mutation_lock(self) -> Generator[None]:
        manager = self._manager
        if manager is None:
            raise RuntimeError("Persisted session operations require an owning SessionManager.")
        if self._is_invalidated():
            raise RuntimeError(f"Session handle '{self.info.name}' has been invalidated.")
        state = self._state
        manager._acquire_owner_for_state(state, retain=False)
        try:
            with manager._locks.checkpoint(state.lock_id):
                if self._is_invalidated():
                    raise RuntimeError(f"Session handle '{self.info.name}' has been invalidated.")
                yield
        finally:
            if state.pending_saves == 0 and not state.retained:
                manager._release_state_lease(state)

    def delete(self) -> None:
        """Delete this session."""
        manager = self._manager
        if manager is None:
            raise RuntimeError("Persisted session deletion requires an owning SessionManager.")
        manager.delete_owned_session(self)

    def set_title(self, title: str) -> None:
        """Set a user-friendly title for this session."""
        with self._mutation_lock():
            snapshot = self._load_snapshot_or_compatibility()
            now = datetime.now()
            snapshot.metadata.title = title
            snapshot.last_activity = now
            self.info.metadata["title"] = title
            self.info.last_activity = now
            _merge_compatibility_continuation(snapshot, snapshot_from_session_info(self.info))
            self._write_snapshot(snapshot)

    def set_last_user_prompt(self, prompt: object) -> str | None:
        """Persist the normalized latest external user prompt."""
        normalized = normalize_user_prompt(prompt)
        if normalized is None:
            return None
        with self._mutation_lock():
            snapshot = self._load_snapshot_or_compatibility()
            now = datetime.now()
            snapshot.metadata.last_user_prompt = normalized
            snapshot.last_activity = now
            self.info.metadata["last_user_prompt"] = normalized
            self.info.last_activity = now
            _merge_compatibility_continuation(snapshot, snapshot_from_session_info(self.info))
            self._write_snapshot(snapshot)
        return normalized

    def latest_history_path(self, agent_name: str | None = None) -> pathlib.Path | None:
        """Return the most recent history file for this session, if any."""
        if agent_name:
            history_map = self.info.metadata.get("last_history_by_agent")
            if isinstance(history_map, dict):
                filename = history_map.get(agent_name)
                if filename:
                    path = self.directory / filename
                    if path.exists():
                        return path

        for filename in reversed(self.info.history_files):
            path = self.directory / filename
            if path.exists():
                return path
        candidates = sorted(
            self.directory.glob("history_*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        return candidates[0] if candidates else None


def _merge_compatibility_continuation(
    snapshot: SessionSnapshot,
    updated: SessionSnapshot,
) -> None:
    continuation = snapshot.continuation
    updated_continuation = updated.continuation

    if updated_continuation.active_agent is not None:
        continuation.active_agent = updated_continuation.active_agent
    if updated_continuation.cwd is not None:
        continuation.cwd = updated_continuation.cwd
    if updated_continuation.git is not None:
        continuation.git = updated_continuation.git
    if updated_continuation.lineage.forked_from is not None:
        continuation.lineage.forked_from = updated_continuation.lineage.forked_from
    if updated_continuation.lineage.acp_session_id is not None:
        continuation.lineage.acp_session_id = updated_continuation.lineage.acp_session_id

    for agent_name, updated_agent in updated_continuation.agents.items():
        agent = continuation.agents.get(agent_name)
        if agent is None:
            continuation.agents[agent_name] = updated_agent
        elif updated_agent.history_file is not None:
            agent.history_file = updated_agent.history_file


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
        self.base_dir = home_paths.sessions
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._locks = SessionLockStore(self.base_dir)
        self._started_at = datetime.now(timezone.utc).isoformat()
        self._surface = surface
        self._retain_multiple = retain_multiple
        self._next_incarnation = 0
        self._session_states: dict[pathlib.Path, _SessionPersistenceState] = {}
        self._live_states: weakref.WeakValueDictionary[pathlib.Path, _SessionPersistenceState] = (
            weakref.WeakValueDictionary()
        )
        self._current_session: Session | None = None
        self._terminal_binding: SessionTerminalAttachmentSnapshot | None = None

    def _lock_id_for_dir(self, directory: pathlib.Path, session_id: str) -> str:
        # Lock files are a cross-process contract keyed by session id (hc recovery and
        # parent-side child inspection look them up by id), so the location never changes it.
        del directory
        return session_id

    def _get_or_create_state(
        self, session_id: str, directory: pathlib.Path | None = None
    ) -> _SessionPersistenceState:
        key = (directory if directory is not None else self.base_dir / session_id).resolve()
        state = self._session_states.get(key)
        if state is not None and not state.deleted:
            return state
        live_state = self._live_states.get(key)
        if live_state is not None and not live_state.deleted:
            return live_state
        self._next_incarnation += 1
        state = _SessionPersistenceState(
            session_id=session_id,
            directory=key,
            lock_id=self._lock_id_for_dir(key, session_id),
            incarnation=self._next_incarnation,
        )
        self._live_states[key] = state
        return state

    def _lookup_active_state(self, target: str | Session) -> _SessionPersistenceState | None:
        if isinstance(target, Session):
            return self._session_states.get(target.directory.resolve())
        top_key = (self.base_dir / target).resolve()
        state = self._session_states.get(top_key)
        if state is not None:
            return state
        for candidate in self._session_states.values():
            if candidate.session_id == target:
                return candidate
        return None

    def _release_state_lease(self, state: _SessionPersistenceState) -> None:
        lease = state.lease
        state.lease = None
        state.retained = False
        state.saved_ptc_stores.clear()
        if state.pending_saves == 0 and self._session_states.get(state.directory) is state:
            self._session_states.pop(state.directory, None)
        if lease is not None:
            try:
                lease.release()
            except Exception as exc:
                logger.warning(
                    "Failed to release session owner lease",
                    data={"session": state.session_id, "error": str(exc)},
                )
        if self._current_session is not None and self._current_session._state is state:
            self._current_session = None

    def _invalidate_session_state(
        self,
        directory: pathlib.Path,
        *,
        expected_state: _SessionPersistenceState | None = None,
    ) -> None:
        target_dir = directory.resolve()
        states_to_invalidate: list[_SessionPersistenceState] = []
        seen: set[int] = set()

        def _collect(candidate: _SessionPersistenceState | None) -> None:
            if candidate is None or id(candidate) in seen:
                return
            seen.add(id(candidate))
            states_to_invalidate.append(candidate)

        if expected_state is not None:
            _collect(expected_state)
        else:
            _collect(self._session_states.get(target_dir))
            _collect(self._live_states.get(target_dir))

        for mapping in (self._session_states, self._live_states):
            for key, candidate in list(mapping.items()):
                if key == target_dir or target_dir in key.parents:
                    _collect(candidate)

        for state in states_to_invalidate:
            state.deleted = True
            state.retained = False
            state.saved_ptc_stores.clear()
            if self._session_states.get(state.directory) is state:
                self._session_states.pop(state.directory, None)
            if self._live_states.get(state.directory) is state:
                self._live_states.pop(state.directory, None)
            self._release_state_lease(state)

    async def wait_for_session_saves(self, session_id: str | None = None) -> None:
        """Wait for all pending history saves on one session (or all sessions)."""
        if session_id is not None:
            top_key = (self.base_dir / session_id).resolve()
            matches = [
                state
                for state in list(self._session_states.values())
                if state.directory == top_key or state.session_id == session_id
            ]
            for state in matches:
                while state.pending_saves > 0:
                    async with state.save_lock:
                        if state.pending_saves == 0:
                            break
                    await asyncio.sleep(0)
            return
        for state in list(self._session_states.values()):
            while state.pending_saves > 0:
                async with state.save_lock:
                    if state.pending_saves == 0:
                        break
                await asyncio.sleep(0)

    async def drain_current_session_saves(self) -> None:
        """Wait for all pending history saves on the active session incarnation."""
        current = self._current_session
        if current is not None:
            await current.wait_for_history_save()

    @property
    def current_session(self) -> Session | None:
        """Get the currently active session."""
        return self._current_session

    def create_session(self, name: str | None = None, metadata: dict | None = None) -> Session:
        """Create a new session."""
        session_metadata = dict(metadata or {})
        session_id = None
        if name and SESSION_ID_PATTERN.match(name):
            session_id = name
        elif name:
            session_metadata.setdefault("title", name)

        if session_id is None:
            session_id = self._generate_session_id()

        while True:
            session_dir = self.base_dir / session_id
            if session_dir.exists():
                session_id = self._generate_session_id()
                continue
            self._acquire_owner(session_id)
            try:
                session_dir.mkdir()
            except FileExistsError:
                self.release_session(session_id)
                session_id = self._generate_session_id()
                continue
            break

        return self._initialize_new_session(session_id, session_dir, session_metadata)

    def _initialize_new_session(
        self, session_id: str, session_dir: pathlib.Path, metadata: dict
    ) -> Session:
        """Write metadata for a freshly created (owned) session directory and activate it."""
        try:
            now = datetime.now()
            info = SessionInfo(
                name=session_id,
                created_at=now,
                last_activity=now,
                history_files=[],
                metadata=metadata,
            )
            session = Session(info, session_dir, manager=self)
            session._save_metadata()
        except BaseException:
            shutil.rmtree(session_dir, ignore_errors=True)
            self.release_session(session_id)
            raise
        self._activate(session)
        self._prune_sessions()
        logger.info(f"Created new session: {session_id}")
        return session

    def create_session_with_id(
        self,
        session_id: str,
        metadata: dict | None = None,
        *,
        metadata_id_key: str | None = "acp_session_id",
    ) -> Session:
        """Create or load a session using the provided id."""
        requested_id = _normalize_explicit_session_id(session_id)
        session_metadata = dict(metadata or {})
        if requested_id and metadata_id_key is not None:
            session_metadata.setdefault(metadata_id_key, requested_id)

        if requested_id is None:
            logger.warning(
                "Invalid session id provided; falling back to generated id",
                data={"session_id": session_id},
            )
            return self.create_session(metadata=session_metadata)

        session_dir = self.base_dir / requested_id
        if session_dir.exists():
            session = self.load_session(requested_id)
            if session:
                if (
                    metadata_id_key is not None
                    and session.info.metadata.get(metadata_id_key) != requested_id
                ):
                    session.info.metadata[metadata_id_key] = requested_id
                    session._save_metadata()
                return session

        self._acquire_owner(requested_id)
        try:
            session_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            self.release_session(requested_id)
            loaded = self.load_session(requested_id)
            if loaded is None:
                raise RuntimeError(
                    f"Session '{requested_id}' appeared without valid metadata."
                ) from None
            return loaded

        return self._initialize_new_session(requested_id, session_dir, session_metadata)

    def create_child_session(
        self,
        parent: Session,
        child_link: SessionChildLinkSnapshot,
        *,
        session_id: str | None = None,
        alias_slug: str | None = None,
        label: str | None = None,
        task_preview: str | None = None,
        acquire_owner: bool = False,
    ) -> Session:
        """Create a detached, non-resumable child below an existing session."""
        if parent.manager is not self:
            raise ValueError("Parent session is not owned by this SessionManager")
        if child_link.parent_session_id != parent.info.name:
            raise ValueError("Child link parent_session_id does not match parent session")

        with self._locks.auxiliary(parent.info.name, "subagents", timeout=5):
            return self._create_child_session_locked(
                parent,
                child_link,
                session_id=session_id,
                alias_slug=alias_slug,
                label=label,
                task_preview=task_preview,
                acquire_owner=acquire_owner,
            )

    def _create_child_session_locked(
        self,
        parent: Session,
        child_link: SessionChildLinkSnapshot,
        *,
        session_id: str | None = None,
        alias_slug: str | None = None,
        label: str | None = None,
        task_preview: str | None = None,
        acquire_owner: bool = False,
    ) -> Session:
        children_dir = parent.directory / "children"
        children_dir.mkdir(exist_ok=True)
        ordinal = self._next_subagent_ordinal(children_dir) if alias_slug is not None else None
        explicit_id = _normalize_explicit_session_id(session_id) if session_id is not None else None
        if session_id is not None and explicit_id is None:
            raise ValueError(f"Invalid child session id: {session_id!r}")
        while True:
            child_id = explicit_id if explicit_id is not None else self._generate_session_id()
            child_dir = children_dir / child_id
            try:
                child_dir.mkdir()
            except FileExistsError:
                if explicit_id is not None:
                    raise
                continue
            break
        if acquire_owner:
            try:
                self._acquire_owner(child_id, directory=child_dir)
            except BaseException:
                shutil.rmtree(child_dir, ignore_errors=True)
                raise

        now = datetime.now()
        metadata: dict[str, Any] = {}
        if ordinal is not None and alias_slug is not None:
            metadata[SUBAGENT_ALIAS_KEY] = format_subagent_alias(ordinal, alias_slug)
            metadata[SUBAGENT_ORDINAL_KEY] = ordinal
            if label is not None:
                metadata[SUBAGENT_LABEL_KEY] = label
            if task_preview is not None:
                metadata[SUBAGENT_TASK_PREVIEW_KEY] = task_preview
        child = Session(
            SessionInfo(
                name=child_id,
                created_at=now,
                last_activity=now,
                history_files=[],
                metadata=metadata,
            ),
            child_dir,
            manager=self,
        )
        snapshot = snapshot_from_session_info(child.info)
        snapshot.execution.resumable = False
        snapshot.execution.child_link = child_link
        snapshot.execution.status = "running"
        snapshot.execution.started_at = now
        try:
            child._save_snapshot(snapshot)
        except Exception:
            shutil.rmtree(child_dir, ignore_errors=True)
            self.release_session(child)
            raise
        logger.info(
            "Created child session",
            data={
                "parent_session": parent.info.name,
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
    ) -> Session:
        """Create and activate a cross-process ``hc`` child session under an existing parent."""
        metadata_file = parent_session_dir / "session.json"
        with self._locks.auxiliary(parent_session_id, "subagents", timeout=5):
            if not metadata_file.is_file():
                raise FileNotFoundError(f"Parent session metadata missing: {metadata_file}")
            with metadata_file.open(encoding="utf-8") as handle:
                parent_snapshot = load_session_snapshot(json.load(handle))
            if parent_snapshot.session_id != parent_session_id:
                raise ValueError(
                    f"Parent session id mismatch: expected {parent_session_id!r}, "
                    f"found {parent_snapshot.session_id!r}"
                )
            if expected_parent_terminal_id is not None:
                if not self.is_session_owned(parent_session_id):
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
            parent_info = session_info_from_snapshot(parent_snapshot)
            parent = Session(parent_info, parent_session_dir, manager=self)
            child = self._create_child_session_locked(
                parent,
                child_link,
                session_id=session_id,
                alias_slug=alias_slug,
                label=label,
                acquire_owner=True,
            )
        self._activate(child)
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
                with metadata_file.open(encoding="utf-8") as handle:
                    snapshot = load_session_snapshot(json.load(handle))
            except Exception:
                continue
            ordinal = snapshot.metadata.extras.get(SUBAGENT_ORDINAL_KEY)
            if isinstance(ordinal, int) and ordinal > 0:
                ordinals.append(ordinal)
        return max(max(ordinals, default=0), child_count) + 1

    def list_child_sessions(self, parent: Session) -> list[Session]:
        """Return child sessions without changing the active root session."""
        if parent.manager is not self:
            raise ValueError("Parent session is not owned by this SessionManager")

        children_dir = parent.directory / "children"
        if not children_dir.is_dir():
            return []

        children: list[Session] = []
        for child_dir in children_dir.iterdir():
            metadata_file = child_dir / "session.json"
            if not child_dir.is_dir() or not metadata_file.exists():
                continue
            try:
                with metadata_file.open(encoding="utf-8") as handle:
                    info = session_info_from_snapshot(load_session_snapshot(json.load(handle)))
            except Exception as exc:
                logger.warning(
                    "Failed to load child session metadata",
                    data={
                        "parent_session": parent.info.name,
                        "path": str(metadata_file),
                        "error": str(exc),
                    },
                )
                continue
            children.append(Session(info, child_dir, manager=self))

        children.sort(key=lambda child: child.info.last_activity, reverse=True)
        return children

    def list_sessions(self, *, include_empty: bool = True) -> list[SessionInfo]:
        """List all available sessions."""
        sessions = []
        if not self.base_dir.exists():
            return sessions

        for session_dir in self.base_dir.iterdir():
            if not session_dir.is_dir():
                continue

            metadata_file = session_dir / "session.json"
            if metadata_file.exists():
                try:
                    with metadata_file.open(encoding="utf-8") as f:
                        snapshot = load_session_snapshot(json.load(f))
                        if snapshot.execution.child_link is not None:
                            continue
                        info = session_info_from_snapshot(snapshot)
                        if not include_empty:
                            session = Session(info, session_dir, manager=self)
                            if not session.is_user_visible():
                                continue
                        sessions.append(info)
                except Exception as e:
                    logger.warning(f"Failed to load session metadata from {metadata_file}: {e}")

        sessions.sort(key=lambda info: info.last_activity, reverse=True)
        return sessions

    def prune_empty_sessions(self) -> int:
        """Remove abandoned unpinned sessions that contain only startup metadata."""
        return self.prune_empty_sessions_result().removed

    def prune_empty_sessions_result(self) -> SessionPruneResult:
        """Remove disposable sessions and report owner-busy skips."""
        current_name = self._current_session.info.name if self._current_session else None
        removed = 0
        busy: list[SessionDeleteResult] = []
        for info in self.list_sessions():
            if info.name == current_name:
                continue
            session_dir = (self.base_dir / info.name).resolve()
            active_state = self._session_states.get(session_dir)
            if (
                active_state is not None and active_state.pending_saves > 0
            ) or _is_directory_user_visible(session_dir):
                continue
            result = self._delete_session_result_impl(info.name, only_if_empty=True)
            if result is None:
                continue
            if result.deleted:
                removed += 1
            elif result.status == "busy":
                busy.append(result)
        return SessionPruneResult(removed=removed, busy=tuple(busy))

    def load_session(self, name: str) -> Session | None:
        """Acquire ownership, then load an existing session without mutating it."""
        session_id = _normalize_explicit_session_id(name)
        if session_id is None:
            logger.warning(
                "Invalid session id provided for loading",
                data={"session_id": name},
            )
            return None
        session_dir = self.base_dir / session_id
        metadata_file = session_dir / "session.json"

        if not session_dir.is_dir() or not metadata_file.exists():
            return None

        acquired_here = not self.owns_session(session_id)
        self._acquire_owner(session_id)
        try:
            with metadata_file.open(encoding="utf-8") as f:
                data = json.load(f)
                snapshot = load_session_snapshot(data)

            info = session_info_from_snapshot(snapshot)
            session = Session(info, session_dir, manager=self)
            self._activate(session)
            logger.info(f"Loaded session: {session_id}")
            return session
        except Exception as e:
            if acquired_here:
                self.release_session(session_id)
            logger.error(f"Failed to load session {session_id}: {e}")
            return None

    def delete_session(self, name: str) -> bool:
        """Delete an unowned session, preserving the compatibility boolean API."""
        return self.delete_session_result(name).deleted

    def delete_session_result(self, name: str) -> SessionDeleteResult:
        """Delete a session unless any manager or process owns it."""
        result = self._delete_session_result_impl(name, only_if_empty=False)
        assert result is not None
        return result

    def _delete_session_result_impl(
        self, name: str, *, only_if_empty: bool
    ) -> SessionDeleteResult | None:
        session_id = _normalize_explicit_session_id(name)
        if session_id is None:
            logger.warning(
                "Invalid session id provided for deletion",
                data={"session_id": name},
            )
            return SessionDeleteResult(name, "invalid")
        session_dir = self.base_dir / session_id

        if not session_dir.is_dir():
            return SessionDeleteResult(session_id, "not_found")

        resolved_dir = session_dir.resolve()
        state = self._session_states.get(resolved_dir)
        if state is not None and state.lease is not None:
            return SessionDeleteResult(session_id, "busy", state.lease.owner)

        try:
            lease = self._locks.acquire_owner(
                session_id,
                started_at=self._started_at,
                surface=self._surface or "maintenance",
                token=secrets.token_urlsafe(24),
            )
        except SessionBusyError as exc:
            return SessionDeleteResult(session_id, "busy", exc.owner)

        try:
            with self._locks.checkpoint(session_id):
                with self._locks.auxiliary(session_id, "subagents", timeout=2.0):
                    if only_if_empty and (
                        (state is not None and state.pending_saves > 0)
                        or _is_directory_user_visible(session_dir)
                    ):
                        return None
                    if self._has_owned_descendant(session_dir):
                        return SessionDeleteResult(session_id, "busy")
                    shutil.rmtree(session_dir)
            self._invalidate_session_state(resolved_dir)
            logger.info(f"Deleted session: {session_id}")
            return SessionDeleteResult(session_id, "deleted")
        except Exception as e:
            logger.error(f"Failed to delete session {session_id}: {e}")
            return SessionDeleteResult(session_id, "error")
        finally:
            lease.release()

    def delete_owned_session(self, session: Session, *, only_if_empty: bool = False) -> bool:
        """Delete a session owned by this manager as an explicit lifecycle action."""
        session_id = session.info.name
        state = session._state
        if state.deleted:
            return False
        active_state = self._session_states.get(state.directory)
        if active_state is not None and active_state is not state:
            return False
        live_state = self._live_states.get(state.directory)
        if live_state is not None and live_state is not state:
            return False
        if state.lease is None:
            try:
                lease = self._locks.acquire_owner(
                    state.lock_id,
                    started_at=self._started_at,
                    surface=self._surface or "maintenance",
                    token=secrets.token_urlsafe(24),
                )
            except SessionBusyError:
                return False
            try:
                with self._locks.checkpoint(state.lock_id):
                    with self._locks.auxiliary(state.lock_id, "subagents", timeout=2.0):
                        if not session.directory.is_dir():
                            self._invalidate_session_state(state.directory, expected_state=state)
                            return False
                        if only_if_empty and (
                            state.pending_saves > 0 or _is_directory_user_visible(session.directory)
                        ):
                            return False
                        if self._has_owned_descendant(session.directory):
                            return False
                        shutil.rmtree(session.directory)
            except FileNotFoundError:
                self._invalidate_session_state(state.directory, expected_state=state)
                return False
            finally:
                lease.release()
            self._invalidate_session_state(state.directory, expected_state=state)
            logger.info(f"Deleted session: {session_id}")
            return True
        try:
            with self._locks.checkpoint(state.lock_id):
                with self._locks.auxiliary(state.lock_id, "subagents", timeout=2.0):
                    if only_if_empty and (
                        state.pending_saves > 0 or _is_directory_user_visible(session.directory)
                    ):
                        return False
                    if self._has_owned_descendant(session.directory):
                        return False
                    shutil.rmtree(session.directory)
        except FileNotFoundError:
            self._invalidate_session_state(state.directory, expected_state=state)
            return False
        self._invalidate_session_state(state.directory, expected_state=state)
        logger.info(f"Deleted session: {session_id}")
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
        """Save history to the current session."""
        if identity is not None:
            self._current_session = identity.session

        if self._current_session and not self._current_session.directory.exists():
            missing_session_id = self._current_session.info.name
            logger.warning(
                "Current session directory is missing; creating a replacement session",
                data={"session": missing_session_id},
            )
            self.release_session(missing_session_id)

        if not self._current_session:
            # Auto-create a session if none exists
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

    def load_latest_session(self, *, require_content: bool = False) -> Session | None:
        """Load the most recently used session not owned by another process."""
        sessions = self.list_sessions()
        for info in sessions:
            if self.owned_elsewhere(info.name):
                continue
            if not require_content:
                return self.load_session(info.name)
            session = self.get_session(info.name)
            if session is not None and session.has_persisted_content():
                return self.load_session(info.name)
        return None

    async def _hydrate_session_agents_async(
        self,
        agents: Mapping[str, AgentProtocol],
        name: str | None = None,
        fallback_agent_name: str | None = None,
    ) -> SessionHydrationResult | None:
        from fast_agent.session.hydrator import SessionHydrator

        session_name = self._resolve_session_name(name)
        session = (
            self.load_latest_session(require_content=True)
            if session_name is None
            else self.load_session(session_name)
        )
        if session is None:
            return None

        await session.wait_for_history_save()

        hydration = SessionHydrator().hydrate_session(
            session=session,
            agents=agents,
            fallback_agent_name=fallback_agent_name,
        )
        if inspect.isawaitable(hydration):
            return await hydration
        return hydration

    def resume_session(
        self, agent: AgentProtocol, name: str | None = None
    ) -> tuple[Session, pathlib.Path | None, list[str]] | None:
        """Resume a session through the hydrator compatibility path."""
        result = self.resume_session_agents(
            {agent.name: agent},
            name,
            fallback_agent_name=agent.name,
        )
        if result is None:
            return None

        notices = list(result.usage_notices)
        notices.extend(warning.message for warning in result.warnings)
        return result.session, result.loaded.get(agent.name), notices

    async def resume_session_agents_async(
        self,
        agents: Mapping[str, AgentProtocol],
        name: str | None = None,
        fallback_agent_name: str | None = None,
    ) -> ResumeSessionAgentsResult | None:
        """Resume a session and adapt hydrator output for local callers."""
        displaced_session = self._current_session
        if displaced_session is not None:
            await displaced_session.wait_for_history_save()
        hydration = await self._hydrate_session_agents_async(
            agents,
            name,
            fallback_agent_name=fallback_agent_name,
        )
        if hydration is None:
            return None
        if (
            displaced_session is not None
            and displaced_session._state is not hydration.session._state
        ):
            displaced_session.delete_if_empty()

        missing_agents = list(hydration.skipped_agents)
        if missing_agents:
            logger.warning(
                "Session metadata references missing agents",
                data={"session": hydration.session.info.name, "agents": missing_agents},
            )

        return ResumeSessionAgentsResult(
            session=hydration.session,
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
    ) -> ResumeSessionAgentsResult | None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return run_coroutine(
                self.resume_session_agents_async(
                    agents,
                    name,
                    fallback_agent_name=fallback_agent_name,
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
        source_name: str | None = None,
        *,
        title: str | None = None,
    ) -> Session | None:
        """Fork a named or current session without acquiring source ownership."""
        if source_name is not None:
            resolved_name = self._resolve_session_name(source_name)
            source = self.get_session(resolved_name) if resolved_name is not None else None
        elif self._current_session is not None:
            source = self._current_session
        else:
            sessions = self.list_sessions()
            source = self.get_session(sessions[0].name) if sessions else None
        if not source:
            return None

        with self._locks.checkpoint(source._state.lock_id):
            source_snapshot = self._load_authoritative_snapshot(source)
            new_session = self._publish_fork(
                source=source,
                source_snapshot=source_snapshot,
                title=title,
            )
        self._activate(new_session)
        return new_session

    def _publish_fork(
        self,
        *,
        source: Session,
        source_snapshot: SessionSnapshot,
        title: str | None,
    ) -> Session:
        session_id = self.generate_session_id()
        lease = self._acquire_owner(session_id)
        session_dir = self.base_dir / session_id
        staging_root = self.base_dir / ".staging"
        staging_root.mkdir(exist_ok=True)
        staging_dir = staging_root / f"{session_id}-{lease.owner.token}"
        try:
            staging_dir.mkdir()
            created_at = datetime.now()
            copied_history_files = self._copy_fork_history_files(
                source=source,
                snapshot=source_snapshot,
                dest_dir=staging_dir,
            )
            self._copy_fork_ptc_store_files(
                source=source, snapshot=source_snapshot, dest_dir=staging_dir
            )
            forked_snapshot = clone_session_snapshot_for_fork(
                source_snapshot,
                new_session_id=session_id,
                copied_history_files=copied_history_files,
                cloned_at=created_at,
                title=title,
            )
            staging_session = Session(
                session_info_from_snapshot(forked_snapshot),
                staging_dir,
                manager=None,
            )
            staging_session._write_snapshot(forked_snapshot)
            staging_dir.replace(session_dir)
            return Session(
                session_info_from_snapshot(forked_snapshot),
                session_dir,
                manager=self,
            )
        except BaseException:
            shutil.rmtree(staging_dir, ignore_errors=True)
            self.release_session(session_id)
            raise

    def get_session(self, name: str) -> Session | None:
        """Get a session without making it current."""
        session_id = _normalize_explicit_session_id(name)
        if session_id is None:
            logger.warning(
                "Invalid session id provided for lookup",
                data={"session_id": name},
            )
            return None
        session_dir = self.base_dir / session_id
        metadata_file = session_dir / "session.json"

        if not session_dir.is_dir() or not metadata_file.exists():
            return None

        try:
            with metadata_file.open(encoding="utf-8") as f:
                data = json.load(f)
                info = session_info_from_snapshot(load_session_snapshot(data))
            return Session(info, session_dir, manager=self)
        except Exception as e:
            logger.error(f"Failed to get session {session_id}: {e}")
            return None

    def _prune_sessions(self, max_sessions: int | None = None) -> None:
        """Remove older sessions beyond the rolling window."""
        if max_sessions is None:
            max_sessions = get_session_history_window()
        if max_sessions <= 0:
            return
        sessions = self.list_sessions()
        if len(sessions) <= max_sessions:
            return
        current_name = self._current_session.info.name if self._current_session else None
        for session_info in sessions[max_sessions:]:
            if current_name and session_info.name == current_name:
                continue
            if is_session_pinned(session_info):
                continue
            self.delete_session(session_info.name)

    def _resolve_session_name(self, name: str | None) -> str | None:
        """Resolve a session name or ordinal index into a session id."""
        session_name = strip_to_none(name)
        if not session_name:
            return None
        if session_name.isdigit():
            ordinal = int(session_name)
            if ordinal > 0:
                sessions = apply_session_window(self.list_sessions())
                if ordinal <= len(sessions):
                    return sessions[ordinal - 1].name
        sessions = self.list_sessions()
        if any(session.name == session_name for session in sessions):
            return session_name
        matches = [
            session.name
            for session in sessions
            if session.name.endswith(f"-{session_name}") and SESSION_ID_PATTERN.match(session.name)
        ]
        if len(matches) == 1:
            return matches[0]
        for session in sessions:
            metadata = session.metadata
            if isinstance(metadata, dict) and metadata.get("acp_session_id") == session_name:
                return session.name
        return session_name

    def resolve_session_name(self, name: str | None) -> str | None:
        """Public wrapper to resolve a session identifier or ordinal index."""
        return self._resolve_session_name(name)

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
        timestamp = datetime.now().strftime(SESSION_TIMESTAMP_FORMAT)
        random_suffix = "".join(
            secrets.choice(SESSION_ID_ALPHABET) for _ in range(SESSION_ID_LENGTH)
        )
        return f"{timestamp}-{random_suffix}"

    def _copy_history_file(self, src_path: pathlib.Path, dest_dir: pathlib.Path) -> str:
        dest_name = src_path.name
        dest_path = dest_dir / dest_name
        if dest_path.exists():
            stem = src_path.stem
            suffix = src_path.suffix
            counter = 1
            while dest_path.exists():
                dest_name = f"{stem}_{counter}{suffix}"
                dest_path = dest_dir / dest_name
                counter += 1
        shutil.copy2(src_path, dest_path)
        return dest_name

    def _load_authoritative_snapshot(self, session: Session) -> SessionSnapshot:
        metadata_file = session.directory / "session.json"
        try:
            with metadata_file.open(encoding="utf-8") as handle:
                return load_session_snapshot(json.load(handle))
        except Exception as exc:
            logger.warning(
                "Failed to load typed session snapshot; using compatibility projection",
                data={"session": session.info.name, "error": str(exc)},
            )
            return snapshot_from_session_info(session.info)

    def _copy_fork_history_files(
        self,
        *,
        source: Session,
        snapshot: SessionSnapshot,
        dest_dir: pathlib.Path,
    ) -> dict[str, str]:
        copied_history_files: dict[str, str] = {}
        for agent_snapshot in snapshot.continuation.agents.values():
            history_file = agent_snapshot.history_file
            if history_file is None or history_file in copied_history_files:
                continue

            src_path = source.directory / history_file
            if not src_path.exists():
                logger.warning(
                    "Session history file missing during fork",
                    data={"session": source.info.name, "file": history_file},
                )
                continue

            copied_history_files[history_file] = self._copy_history_file(src_path, dest_dir)
        return copied_history_files

    @staticmethod
    def _copy_fork_ptc_store_files(
        *, source: Session, snapshot: SessionSnapshot, dest_dir: pathlib.Path
    ) -> None:
        """Copy PTC store files under their own names, which the cloned snapshot keeps."""
        for agent_snapshot in snapshot.continuation.agents.values():
            filename = agent_snapshot.ptc_store_file
            if filename is not None and (source.directory / filename).is_file():
                shutil.copy2(source.directory / filename, dest_dir / filename)

    def _acquire_owner_for_state(
        self, state: _SessionPersistenceState, *, retain: bool = True
    ) -> SessionOwnerLease:
        if state.deleted:
            raise RuntimeError(f"Session handle '{state.session_id}' has been invalidated.")
        if state.lease is not None:
            if retain:
                state.retained = True
            self._session_states[state.directory] = state
            return state.lease
        lease = self._locks.acquire_owner(
            state.lock_id,
            started_at=self._started_at,
            surface=self._surface,
            token=secrets.token_urlsafe(24),
        )
        state.lease = lease
        if retain:
            state.retained = True
        self._session_states[state.directory] = state
        self._live_states[state.directory] = state
        return lease

    def _acquire_owner(
        self,
        session_id: str,
        *,
        directory: pathlib.Path | None = None,
        retain: bool = True,
    ) -> SessionOwnerLease:
        target_dir = (directory if directory is not None else self.base_dir / session_id).resolve()
        state = self._get_or_create_state(session_id, target_dir)
        return self._acquire_owner_for_state(state, retain=retain)

    def _has_owned_descendant(self, session_dir: pathlib.Path) -> bool:
        children_dir = session_dir / "children"
        if not children_dir.is_dir():
            return False
        for child_dir in children_dir.iterdir():
            if not child_dir.is_dir():
                continue
            child_id = child_dir.name
            resolved_child = child_dir.resolve()
            child_state = self._session_states.get(resolved_child)
            lock_id = self._lock_id_for_dir(resolved_child, child_id)
            if (child_state is not None and child_state.lease is not None) or self._locks.is_owned(
                lock_id
            ):
                return True
            if self._has_owned_descendant(child_dir):
                return True
        return False

    def _publish_terminal_pointer(
        self,
        session: Session,
        binding: SessionTerminalAttachmentSnapshot,
    ) -> None:
        if not binding.core_id:
            return
        snapshot = session.load_snapshot_unlocked()
        write_terminal_pointer(
            HcTerminalPointer(
                core_id=binding.core_id,
                terminal_id=binding.terminal_id,
                home_dir=self.home_dir,
                session_id=session.info.name,
                session_dir=session.directory,
                agent_name=snapshot.continuation.active_agent,
            )
        )

    def bind_terminal(self, terminal_id: str, *, core_id: str | None = None) -> None:
        """Bind active interactive sessions in this manager to a terminal identity."""
        self._terminal_binding = SessionTerminalAttachmentSnapshot(
            core_id=core_id,
            terminal_id=terminal_id,
            active=True,
        )
        current = self._current_session
        if current is not None and self.owns_session(current.info.name):
            current.set_terminal_attachment(self._terminal_binding)
            self._publish_terminal_pointer(current, self._terminal_binding)

    async def close_terminal_binding_after_saves(self) -> None:
        """Close the terminal binding once any in-flight history save has finished.

        A save holds the session checkpoint lock while it awaits its write, so closing
        mid-save from the same event loop would fail as busy.
        """
        current = self._current_session
        if current is not None:
            await current.wait_for_history_save()
        self.close_terminal_binding_cleanly()

    def close_terminal_binding_cleanly(self) -> None:
        """Mark the currently bound session cleanly closed before releasing its lease."""
        binding = self._terminal_binding
        current = self._current_session
        self._terminal_binding = None
        if binding is None or current is None or not self.owns_session(current.info.name):
            return
        if binding.core_id:
            remove_terminal_pointer(
                binding.core_id,
                binding.terminal_id,
                expected_session_id=current.info.name,
            )
        current.set_terminal_attachment(binding.model_copy(update={"active": False}))
        self._finalize_hc_child_if_active(current)

    @staticmethod
    def _finalize_hc_child_if_active(session: Session) -> None:
        snapshot = session.load_snapshot_unlocked()
        if (
            snapshot.execution.child_link is not None
            and snapshot.execution.child_link.tool_name == "hc"
            and snapshot.execution.status == "running"
            and session.has_persisted_content()
        ):
            session.set_execution_status("completed")

    def _activate(self, session: Session) -> None:
        current = self._current_session
        if (
            not self._retain_multiple
            and current is not None
            and current._state is not session._state
        ):
            if self.owns_session(current):
                if self._terminal_binding is not None:
                    current.set_terminal_attachment(
                        self._terminal_binding.model_copy(update={"active": False})
                    )
                self._finalize_hc_child_if_active(current)
            current._state.retained = False
            if current._state.pending_saves == 0:
                self._release_state_lease(current._state)
        if session._state.lease is not None:
            session._state.retained = True
        self._current_session = session
        if self._terminal_binding is not None and self.owns_session(session):
            session.set_terminal_attachment(self._terminal_binding)
            self._publish_terminal_pointer(session, self._terminal_binding)

    def owns_session(self, session_id: str | Session) -> bool:
        """Return whether this manager retains the session owner lease."""
        state = self._lookup_active_state(session_id)
        return state is not None and state.lease is not None

    def is_session_owned(self, session_id: str | Session) -> bool:
        """Return whether this manager or another live process holds the owner lease."""
        if self.owns_session(session_id):
            return True
        if isinstance(session_id, Session):
            return self._locks.is_owned(session_id._state.lock_id)
        return self._locks.is_owned(session_id)

    def owned_elsewhere(self, session_id: str | Session) -> bool:
        """Return whether another manager or process holds the session owner lease."""
        if self.owns_session(session_id):
            return False
        if isinstance(session_id, Session):
            return self._locks.is_owned(session_id._state.lock_id)
        return self._locks.is_owned(session_id)

    def retire_terminal_binding(
        self,
        session_id: str,
        terminal_id: str,
        *,
        core_id: str | None = None,
        expected_updated_at: datetime | None = None,
    ) -> None:
        """Mark a previously interrupted session's terminal binding inactive without loading it."""
        session = self.get_session(session_id)
        if session is None:
            return
        acquired_here = not self.owns_session(session_id)
        try:
            self._acquire_owner(session_id)
        except SessionBusyError:
            return
        try:
            try:
                snapshot = session.load_snapshot()
            except Exception:
                return
            attachment = snapshot.execution.terminal_attachment
            if attachment is None or not attachment.active or attachment.terminal_id != terminal_id:
                return
            if (
                core_id is not None
                and attachment.core_id is not None
                and attachment.core_id != core_id
            ):
                return
            if expected_updated_at is not None and attachment.updated_at != expected_updated_at:
                return
            session.set_terminal_attachment(
                SessionTerminalAttachmentSnapshot(
                    core_id=core_id if core_id is not None else attachment.core_id,
                    terminal_id=terminal_id,
                    active=False,
                )
            )
        finally:
            if acquired_here:
                self.release_session(session_id)

    def find_interrupted_terminal_session(
        self,
        terminal_id: str,
        *,
        core_id: str | None = None,
    ) -> SessionInfo | None:
        """Return the most recently bound interrupted, unlocked session for ``terminal_id``.

        Orders matching resumable sessions by their terminal-binding timestamp
        (falling back to ``last_activity``). The most recently bound session decides
        the outcome: if still ``active`` and not owned elsewhere, return it; if it
        closed cleanly (``active=False``), older sessions are not resurrected.
        """
        candidates: list[tuple[datetime, SessionInfo, bool]] = []
        for info in self.list_sessions(include_empty=False):
            session = self.get_session(info.name)
            if session is None or not session.has_persisted_content():
                continue
            try:
                snapshot = session.load_snapshot()
            except Exception:
                continue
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
            order_ts = attachment.updated_at or info.last_activity
            candidates.append((order_ts, info, attachment.active))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _ts, info, active in candidates:
            if not active:
                return None
            if self.owned_elsewhere(info.name):
                continue
            return info
        return None

    def release_session(self, session_id: str | Session) -> None:
        """Release one retained session owner lease."""
        state = self._lookup_active_state(session_id)
        if state is not None:
            if state.pending_saves > 0:
                self._invalidate_session_state(state.directory, expected_state=state)
            else:
                self._release_state_lease(state)

    def close(self) -> None:
        """Release all retained owner leases and terminate pending writers."""
        seen: set[int] = set()
        states: list[_SessionPersistenceState] = []
        for state in list(self._session_states.values()) + list(self._live_states.values()):
            if id(state) not in seen:
                seen.add(id(state))
                states.append(state)
        for state in states:
            state.deleted = True
            self._release_state_lease(state)
        self._session_states.clear()
        self._live_states.clear()
        self._current_session = None

    def set_current_session(self, session: Session) -> None:
        """Set the current session."""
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
    """Return the registered process-level session manager.

    Session managers are created by explicit runtime/session boundaries. This
    accessor exists only for legacy paths that receive that established manager
    through process context.
    """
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
    if _session_manager.base_dir != expected_paths.sessions:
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
