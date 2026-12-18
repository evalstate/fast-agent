"""SEP-2663 MCP Tasks client extension, task manager, and WakeSource implementation."""

from __future__ import annotations

import asyncio
import json
import math
import random
import re
import time
from contextlib import ExitStack, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import escape
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol

from mcp.client.extension import ClaimContext, ClientExtension, ResultClaim
from mcp.client.session import ClientRequestContext
from mcp.shared.exceptions import MCPError
from mcp_types import (
    INVALID_PARAMS,
    CallToolResult,
    ElicitRequestURLParams,
    ErrorData,
    InputRequest,
    InputRequests,
    InputResponses,
    TextContent,
)
from pydantic import ValidationError

import fast_agent.trace as trace
from fast_agent.constants import MCP_TASKS_BLOCK_META
from fast_agent.core.logging.logger import get_logger
from fast_agent.integrations.herdr_lifecycle import herdr_blocked
from fast_agent.mcp.background_wake import (
    TASK_MESSAGE_PREAMBLE,
    BackgroundWaitItem,
    WakeSource,
    clear_mcp_event_counts,
    record_mcp_event_count,
)
from fast_agent.mcp.elicitation_handlers import display_url_elicitations_now
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.tasks_extension import (
    CANCEL_TASK_RESULT_ADAPTER,
    GET_TASK_RESULT_ADAPTER,
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    TASK_STATUS_NOTIFICATION,
    TASK_STATUS_NOTIFICATION_ADAPTER,
    TASKS_EXTENSION,
    UPDATE_TASK_RESULT_ADAPTER,
    CancelledTask,
    CancelTaskRequest,
    CancelTaskRequestParams,
    CancelTaskResult,
    CompletedTask,
    DetailedTask,
    FailedTask,
    GetTaskRequest,
    GetTaskRequestParams,
    GetTaskResult,
    InputRequiredTask,
    ModernCreateTaskResult,
    TaskStatus,
    TaskStatusNotificationParams,
    UpdateTaskRequest,
    UpdateTaskRequestParams,
    UpdateTaskResult,
)
from fast_agent.mcp.uri_security import sanitize_call_tool_result

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence

    from mcp.client.session import ClientSession

    from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
    from fast_agent.mcp.url_elicitation_required import URLElicitationDisplayItem

logger = get_logger(__name__)

MIN_POLL_INTERVAL_MS: Final[int] = 100
MAX_POLL_INTERVAL_MS: Final[int] = 300_000
DEFAULT_POLL_INTERVAL_MS: Final[int] = 1_000
DEFAULT_FOREGROUND_TIMEOUT_SECONDS: Final[float] = 30.0
MAX_BACKOFF_SECONDS: Final[float] = 30.0
MAX_INBOX_ITEMS: Final[int] = 50
MAX_TERMINAL_ENTRIES: Final[int] = 32
MIN_REDACTED_TASK_ID_LENGTH: Final[int] = 8
_TASKS_PROTOCOL_VERSIONS: Final[frozenset[str]] = frozenset({"2026-07-28"})

type TaskCallMode = Literal["detach_on_timeout", "wait_until_terminal"]

mcp_task_call_mode: ContextVar[TaskCallMode] = ContextVar(
    "fast_agent_mcp_task_call_mode", default="detach_on_timeout"
)

_interactive_detach_aggregator: ContextVar[object | None] = ContextVar(
    "fast_agent_interactive_task_detach_aggregator", default=None
)

type TaskProgressCallback = Callable[[float, float | None, str | None], Awaitable[None]]

_mcp_task_progress_callback: ContextVar[TaskProgressCallback | None] = ContextVar(
    "fast_agent_mcp_task_progress_callback", default=None
)


@contextmanager
def use_interactive_task_detach(aggregator: object | None) -> Generator[None]:
    """Opt ``aggregator`` into detaching long-running MCP tasks during an interactive turn."""
    token = _interactive_detach_aggregator.set(aggregator)
    try:
        yield
    finally:
        _interactive_detach_aggregator.reset(token)


@contextmanager
def use_mcp_task_call_mode(mode: TaskCallMode) -> Generator[None]:
    """Temporarily select MCP task resolution mode ('detach_on_timeout' or 'wait_until_terminal')."""
    token = mcp_task_call_mode.set(mode)
    try:
        yield
    finally:
        mcp_task_call_mode.reset(token)


@contextmanager
def use_mcp_task_progress_callback(
    callback: TaskProgressCallback | None,
) -> Generator[None]:
    """Bind a tool progress callback to receive foreground MCP task status updates."""
    token = _mcp_task_progress_callback.set(callback)
    try:
        yield
    finally:
        _mcp_task_progress_callback.reset(token)


def _format_task_progress_message(entry: TaskEntry, *, awaiting_input: bool = False) -> str:
    """Format a redacted single-line progress message for a foreground MCP task."""
    status_label = (
        "awaiting browser input" if awaiting_input and not entry.is_terminal else entry.status
    )
    if entry.status_message:
        safe = redact_task_id(
            entry.status_message,
            remote_task_id=entry.remote_task_id,
            handle=entry.handle,
        ).strip()
        if safe:
            return f"{entry.handle} · {status_label}: {safe}"
    return f"{entry.handle} · {status_label}"


class McpTaskDetached(Exception):
    """Internal control flow raised when a live task detaches to background polling."""

    def __init__(self, entry: TaskEntry) -> None:
        super().__init__(f"MCP task {entry.handle} detached")
        self.entry = entry


class McpTaskExecutionError(RuntimeError):
    """Typed non-MCPError exception for a task that transitioned to ``failed``."""

    def __init__(self, handle: str, error: ErrorData) -> None:
        super().__init__(f"MCP task {handle} failed ({error.code}): {error.message}")
        self.handle = handle
        self.error = error


class McpTaskCancelledError(RuntimeError):
    """Typed exception for a task that transitioned to ``cancelled``."""

    def __init__(self, handle: str) -> None:
        super().__init__(f"MCP task {handle} was cancelled.")
        self.handle = handle


class McpTaskPollError(RuntimeError):
    """Typed non-MCPError exception for post-creation polling/update failures."""

    def __init__(self, handle: str, message: str) -> None:
        super().__init__(message)
        self.handle = handle


class McpTaskResultValidationError(ValueError):
    """A completed task result failed its envelope or tool ``outputSchema`` validation.

    Unlike transport/observer errors during validation, this is a permanent task failure.
    """


async def validate_task_tool_result(
    session: ClientSession, tool_name: str, result: CallToolResult
) -> CallToolResult:
    """Validate a non-error task tool result's outputSchema and sanitize inline file:// URIs."""
    if not result.is_error:
        try:
            await session.validate_tool_result(tool_name, result)
        except RuntimeError as exc:  # The SDK raises RuntimeError for schema violations.
            raise McpTaskResultValidationError(str(exc)) from exc
    return sanitize_call_tool_result(result)


def redact_task_id(text: str, *, remote_task_id: str, handle: str) -> str:
    """Replace a server bearer ``remote_task_id`` with ``handle`` in harness-generated text.

    Short IDs (e.g. ``"1"`` from dev servers) are left alone so arbitrary text is never corrupted.
    """
    if len(remote_task_id) < MIN_REDACTED_TASK_ID_LENGTH or remote_task_id not in text:
        return text
    return text.replace(remote_task_id, handle)


def redact_value(value: Any, *, remote_task_id: str, handle: str) -> Any:
    """Recursively redact exact occurrences of ``remote_task_id`` inside nested JSON values."""
    if len(remote_task_id) < MIN_REDACTED_TASK_ID_LENGTH:
        return value
    if isinstance(value, str):
        return redact_task_id(value, remote_task_id=remote_task_id, handle=handle)
    if isinstance(value, dict):
        return {
            redact_value(k, remote_task_id=remote_task_id, handle=handle): redact_value(
                v, remote_task_id=remote_task_id, handle=handle
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_value(item, remote_task_id=remote_task_id, handle=handle) for item in value]
    if isinstance(value, tuple):
        return tuple(
            redact_value(item, remote_task_id=remote_task_id, handle=handle) for item in value
        )
    return value


def redact_error_data(error: ErrorData, *, remote_task_id: str, handle: str) -> ErrorData:
    """Return a copy of ``ErrorData`` with any ``remote_task_id`` occurrences redacted."""
    new_message = redact_task_id(error.message, remote_task_id=remote_task_id, handle=handle)
    new_data = redact_value(error.data, remote_task_id=remote_task_id, handle=handle)
    if new_message == error.message and new_data == error.data:
        return error
    return error.model_copy(update={"message": new_message, "data": new_data})


async def _await_with_detach_budget[T](coro: Awaitable[T], timeout: float) -> tuple[bool, T | None]:
    """Run ``coro`` bounded by ``timeout``; returns ``(False, None)`` ONLY on budget expiry."""
    cm = asyncio.timeout(None if timeout == math.inf else max(0.0, timeout))
    try:
        async with cm:
            return True, await coro
    except TimeoutError:
        if cm.expired():
            return False, None
        raise


def _clamp_poll_interval_seconds(poll_interval_ms: int | None) -> float:
    ms = DEFAULT_POLL_INTERVAL_MS if poll_interval_ms is None else poll_interval_ms
    clamped = max(MIN_POLL_INTERVAL_MS, min(MAX_POLL_INTERVAL_MS, ms))
    return clamped / 1000.0


def _parse_iso_timestamp(raw: str | None) -> float | None:
    if not raw:
        return None
    normalized = raw.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _remaining_ttl_seconds(created_at: str, ttl_ms: int | None) -> float | None:
    if ttl_ms is None:  # null means unlimited; a non-positive TTL is already expired.
        return None
    created_ts = _parse_iso_timestamp(created_at)
    if created_ts is None:
        return None
    return (created_ts + (ttl_ms / 1000.0)) - time.time()


def _is_ttl_expired(created_at: str, ttl_ms: int | None) -> bool:
    remaining = _remaining_ttl_seconds(created_at, ttl_ms)
    return remaining is not None and remaining <= 0.0


def _extract_result_summary(result: CallToolResult, *, handle: str | None = None) -> str:
    parts: list[str] = []
    non_text_count = 0
    for block in result.content:
        if isinstance(block, TextContent) and block.text:
            parts.append(block.text)
        elif not isinstance(block, TextContent):
            non_text_count += 1
    if parts:
        return "\n".join(parts)
    if result.structured_content is not None:
        return json.dumps(result.structured_content, indent=2, sort_keys=True)
    if non_text_count > 0:
        noun = "block" if non_text_count == 1 else "blocks"
        if handle:
            return (
                f"({non_text_count} non-text content {noun}; call "
                f"tasks(action='status', task_id='{handle}') to retrieve)"
            )
        return f"({non_text_count} non-text content {noun})"
    return "(empty result)"


def build_detached_tool_result(entry: TaskEntry, *, display_server_name: str) -> CallToolResult:
    """Build a model-facing non-error CallToolResult for a detached background task.

    Never includes the server's raw bearer ``remote_task_id``.
    """
    safe_status_message = (
        redact_task_id(
            entry.status_message, remote_task_id=entry.remote_task_id, handle=entry.handle
        )
        if entry.status_message is not None
        else None
    )
    safe_last_error = (
        redact_task_id(
            entry.last_poll_error, remote_task_id=entry.remote_task_id, handle=entry.handle
        )
        if entry.last_poll_error is not None
        else None
    )
    if safe_last_error:
        message = (
            f"Tool '{display_server_name}/{entry.tool_name}' was accepted by the server as "
            f"task '{entry.handle}', but a follow-up poll failed ({safe_last_error}). "
            f"Do NOT re-call the tool; call tasks(action='wait'|'status', task_id='{entry.handle}') "
            f"to poll/authenticate safely or end your turn to wait for background updates."
        )
    else:
        message = (
            f"Tool '{display_server_name}/{entry.tool_name}' is running in the background as "
            f"task '{entry.handle}' (status: {entry.status}). End your turn to resume automatically "
            f"when this task completes or requires input, or call "
            f"tasks(action='wait'|'status'|'cancel', task_id='{entry.handle}')."
        )
    payload: dict[str, Any] = {
        "status": "detached",
        "task_id": entry.handle,
        "server": display_server_name,
        "tool": entry.tool_name,
        "task_status": entry.status,
        "status_message": safe_status_message,
        "wake": entry.wake,
        "message": message,
    }
    if safe_last_error is not None:
        payload["last_error"] = safe_last_error
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload, indent=2))],
        is_error=False,
    )


def _input_request_fingerprint(request: InputRequest) -> str:
    """Stable fingerprint of an input request's content (ignoring ``_meta``) for key-reuse checks."""
    payload = request.model_dump(mode="json", by_alias=True, exclude_none=True)
    params = payload.get("params")
    if isinstance(params, dict):
        params.pop("_meta", None)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


async def fulfill_input_requests_with_callbacks(
    session: ClientSession,
    input_requests: InputRequests,
) -> InputResponses:
    """Fulfill SEP-2663 ``inputRequests`` strictly in the foreground via ``ClientSession``."""
    responses: InputResponses = {}
    for key, req in input_requests.items():
        meta = req.params.meta if req.params is not None else None
        req_ctx = ClientRequestContext(session=session, request_id=key, meta=meta)
        outcome = await session.dispatch_input_request(req_ctx, req)
        if isinstance(outcome, ErrorData):
            raise RuntimeError(f"Client callback declined input request '{key}': {outcome.message}")
        responses[key] = outcome
    return responses


@dataclass
class TaskEntry:
    """Tracked SEP-2663 task entry keyed by opaque local ``handle``."""

    handle: str
    remote_task_id: str
    server_name: str
    tool_name: str
    status: TaskStatus
    status_message: str | None
    created_at: str
    last_updated_at: str
    ttl_ms: int | None
    poll_interval_ms: int | None = None
    server_identity: str | None = None
    wake: bool = True
    answered_input_keys: set[str] = field(default_factory=set)
    answered_input_fingerprints: dict[str, str] = field(default_factory=dict, repr=False)
    pending_input_requests: InputRequests | None = None
    result: CallToolResult | None = None
    error: ErrorData | None = None
    consumed: bool = False
    expired: bool = False
    cancellation_requested: bool = False
    last_poll_error: str | None = None
    state_seq: int = 0
    status_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    input_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    pending_push_state: TaskStatusNotificationParams | None = field(default=None, repr=False)
    last_url_elicitations: list[URLElicitationDisplayItem] = field(default_factory=list, repr=False)
    watcher_task: asyncio.Task[None] | None = field(default=None, repr=False)

    @property
    def is_terminal(self) -> bool:
        if self.expired or self.status == "cancelled":
            return True
        if self.status == "completed":
            return self.result is not None
        if self.status == "failed":
            return self.error is not None
        return False

    def unanswered_input_requests(self) -> InputRequests:
        if not self.pending_input_requests:
            return {}
        return {
            key: req
            for key, req in self.pending_input_requests.items()
            if key not in self.answered_input_keys
        }

    def display_input_keys(self) -> list[str]:
        """Return sorted bearer-redacted input request keys for user/model display."""
        return [
            redact_task_id(key, remote_task_id=self.remote_task_id, handle=self.handle)
            for key in sorted(self.unanswered_input_requests().keys())
        ]


@dataclass(frozen=True, slots=True)
class TaskServerSnapshot:
    """Per-server summary of SEP-2663 tracked tasks and inbox state."""

    working_count: int = 0
    input_required_count: int = 0
    completed_count: int = 0
    failed_count: int = 0
    cancelled_count: int = 0
    expired_count: int = 0
    queued_count: int = 0
    last_error: str | None = None

    @property
    def active_count(self) -> int:
        return self.working_count + self.input_required_count

    @property
    def has_tasks(self) -> bool:
        return (
            self.active_count
            + self.completed_count
            + self.failed_count
            + self.cancelled_count
            + self.expired_count
            + self.queued_count
        ) > 0


@dataclass(frozen=True)
class TaskInboxItem:
    """One background task update queued for the next wake or model turn."""

    handle: str
    server_name: str
    tool_name: str
    status: str
    status_message: str | None = None
    detail: str | None = None
    requires_input: bool = False
    input_keys: tuple[str, ...] = ()


def _trace_task(phase: str, task: TaskEntry | TaskInboxItem) -> None:
    # Remote task IDs are bearer credentials. Only export the local handle,
    # including on resume where the handle comes from a persisted snapshot.
    if not trace.enabled() or not re.fullmatch(r"task-[0-9]+", task.handle):
        return
    status = "expired" if isinstance(task, TaskEntry) and task.expired else task.status
    trace.note(f"mcp.task.{phase}", handle=task.handle, status=status)


def format_task_messages(items: Sequence[TaskInboxItem]) -> str:
    """Render queued task updates as one user message for the model (opaque handles only)."""
    blocks: list[str] = [TASK_MESSAGE_PREAMBLE]
    for item in items:
        attrs = (
            f'task="{escape(item.handle)}" '
            f'server="{escape(item.server_name)}" '
            f'tool="{escape(item.tool_name)}" '
            f'status="{escape(item.status)}"'
        )
        lines: list[str] = []
        if item.status_message:
            lines.append(item.status_message)
        if item.requires_input:
            keys_str = ", ".join(item.input_keys) if item.input_keys else "input"
            lines.append(
                f"This task requires foreground client input ({keys_str}). "
                f"Call tasks(action='wait', task_id='{item.handle}') or ask the user to run "
                f"/tasks input {item.handle}."
            )
        if item.detail:
            lines.append(item.detail)
        body = "\n".join(lines).replace("</", "<\\/")
        blocks.append(f"<mcp-task {attrs}>\n{body}\n</mcp-task>")
    return "\n\n".join(blocks)


def build_task_prompt_message(items: Sequence[TaskInboxItem]) -> PromptMessageExtended:
    """Wrap queued task updates in a meta-tagged user message (opaque handles only)."""
    metadata: dict[str, Any] = {
        "count": len(items),
        "items": [
            {
                "server": item.server_name,
                "tool": item.tool_name,
                "taskId": item.handle,
                "status": item.status,
            }
            for item in items
        ],
    }
    return PromptMessageExtended(
        role="user",
        content=[
            TextContent(
                type="text",
                text=format_task_messages(items),
                meta={MCP_TASKS_BLOCK_META: metadata},
            )
        ],
    )


class TaskRequestsProtocol(Protocol):
    """Minimal aggregator surface required by ``McpTaskManager``."""

    def server_display_name(self, server_name: str) -> str: ...

    def resolve_server_key(self, server_name: str) -> str: ...

    def server_identity(self, server_name: str) -> str | None: ...

    async def get_task(
        self,
        server_name: str,
        task_id: str,
        *,
        interactive: bool = True,
    ) -> GetTaskResult: ...

    async def update_task(
        self,
        server_name: str,
        task_id: str,
        input_responses: InputResponses,
    ) -> UpdateTaskResult: ...

    async def cancel_task(self, server_name: str, task_id: str) -> Any: ...

    async def fulfill_task_input_requests(
        self,
        server_name: str,
        input_requests: InputRequests,
    ) -> tuple[InputResponses, list[URLElicitationDisplayItem]]: ...

    async def validate_and_sanitize_task_tool_result(
        self,
        server_name: str,
        tool_name: str,
        result: CallToolResult,
        *,
        interactive: bool = False,
    ) -> CallToolResult: ...


class McpTaskManager(WakeSource):
    """Manage SEP-2663 MCP tasks, opaque local handles, background watchers, and wakes."""

    def __init__(
        self,
        requests: TaskRequestsProtocol,
        *,
        owner: str | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._requests = requests
        self._owner = owner or f"tasks:{id(self)}"
        self._sleep = sleep
        self._jitter = jitter
        self._next_handle_num = 1
        self._entries: dict[str, TaskEntry] = {}
        self._by_remote: dict[tuple[str, str], str] = {}
        self._inbox: list[TaskInboxItem] = []
        self._wake = asyncio.Event()
        self._notified_input_keys: dict[str, frozenset[str]] = {}

    @property
    def next_handle_num(self) -> int:
        return self._next_handle_num

    def advance_next_handle_num(self, minimum: int) -> None:
        if minimum > self._next_handle_num:
            self._next_handle_num = minimum

    def _mint_handle(self) -> str:
        while True:
            candidate = f"task-{self._next_handle_num}"
            self._next_handle_num += 1
            if candidate not in self._entries:
                return candidate

    def _display_server(self, server_name: str) -> str:
        return self._requests.server_display_name(server_name)

    def redact_all(self, text: str) -> str:
        """Redact any tracked server bearer ``remote_task_id`` from ``text``."""
        redacted = text
        for entry in self._entries.values():
            redacted = redact_task_id(
                redacted, remote_task_id=entry.remote_task_id, handle=entry.handle
            )
        return redacted

    def _recompute_wake(self) -> None:
        if any(
            (entry := self._entries.get(item.handle)) is not None and entry.wake
            for item in self._inbox
        ):
            self._wake.set()
        else:
            self._wake.clear()

    def _sync_notification_count(self) -> None:
        if self._inbox:
            record_mcp_event_count(len(self._inbox), owner=self._owner)
        else:
            clear_mcp_event_counts(owner=self._owner)

    def entries(self) -> list[TaskEntry]:
        return list(self._entries.values())

    def has_entries(self) -> bool:
        return bool(self._entries)

    def server_snapshot(self, server_name: str) -> TaskServerSnapshot:
        """Return a summary of SEP-2663 tracked tasks and inbox state for ``server_name``."""
        canonical = self._requests.resolve_server_key(server_name)
        working_count = 0
        input_required_count = 0
        completed_count = 0
        failed_count = 0
        cancelled_count = 0
        expired_count = 0
        active_error: str | None = None
        terminal_error: str | None = None

        for entry in self._entries.values():
            if entry.server_name != canonical:
                continue
            if entry.expired:
                expired_count += 1
            elif entry.status == "working":
                working_count += 1
            elif entry.status == "input_required":
                input_required_count += 1
            elif entry.status == "completed":
                completed_count += 1
            elif entry.status == "failed":
                failed_count += 1
            elif entry.status == "cancelled":
                cancelled_count += 1

            if entry.last_poll_error:
                if not entry.is_terminal and active_error is None:
                    active_error = entry.last_poll_error
                elif terminal_error is None:
                    terminal_error = entry.last_poll_error

        queued_count = sum(1 for item in self._inbox if item.server_name == canonical)
        return TaskServerSnapshot(
            working_count=working_count,
            input_required_count=input_required_count,
            completed_count=completed_count,
            failed_count=failed_count,
            cancelled_count=cancelled_count,
            expired_count=expired_count,
            queued_count=queued_count,
            last_error=active_error or terminal_error,
        )

    def get_entry(self, handle: str) -> TaskEntry | None:
        return self._entries.get(handle)

    def pending_inbox_item(self, handle: str) -> TaskInboxItem | None:
        for item in self._inbox:
            if item.handle == handle:
                return item
        return None

    def require_entry(self, handle: str) -> TaskEntry:
        entry = self._entries.get(handle)
        if entry is None:
            raise LookupError(f"No MCP task found with id '{handle}'.")
        return entry

    def _release_remote(self, entry: TaskEntry) -> None:
        """Stop routing ``(server, taskId)`` to ``entry`` so a reused remote id gets a new handle."""
        key = (entry.server_name, entry.remote_task_id)
        if self._by_remote.get(key) == entry.handle:
            del self._by_remote[key]

    def _state_changed(self, entry: TaskEntry) -> None:
        entry.state_seq += 1
        entry.status_event.set()
        if entry.is_terminal:
            self._release_remote(entry)

    @staticmethod
    def _check_input_key_reuse(entry: TaskEntry, input_requests: InputRequests) -> None:
        """Reject a server reusing an answered ``inputRequests`` key for a different request."""
        reused = sorted(
            key
            for key, request in input_requests.items()
            if (seen := entry.answered_input_fingerprints.get(key)) is not None
            and seen != _input_request_fingerprint(request)
        )
        if reused:
            message = (
                f"Server reused answered input request key(s) {', '.join(reused)} for a "
                f"different request on task '{entry.handle}'."
            )
            raise McpTaskPollError(
                entry.handle,
                redact_task_id(message, remote_task_id=entry.remote_task_id, handle=entry.handle),
            )

    def register_created(
        self,
        *,
        server_name: str,
        tool_name: str,
        created: ModernCreateTaskResult,
        wake: bool = True,
    ) -> TaskEntry:
        """Register a newly created SEP-2663 task and mint an opaque local handle."""
        canonical_server = self._requests.resolve_server_key(server_name)
        remote_key = (canonical_server, created.task_id)
        existing_handle = self._by_remote.get(remote_key)
        if existing_handle is not None and existing_handle in self._entries:
            return self._entries[existing_handle]
        handle = self._mint_handle()
        safe_msg = (
            redact_task_id(created.status_message, remote_task_id=created.task_id, handle=handle)
            if created.status_message is not None
            else None
        )
        entry = TaskEntry(
            handle=handle,
            remote_task_id=created.task_id,
            server_name=canonical_server,
            tool_name=tool_name,
            status=created.status,
            status_message=safe_msg,
            created_at=created.created_at,
            last_updated_at=created.last_updated_at,
            ttl_ms=created.ttl_ms,
            poll_interval_ms=created.poll_interval_ms,
            server_identity=self._requests.server_identity(canonical_server),
            wake=wake,
        )
        self._entries[handle] = entry
        self._by_remote[remote_key] = handle
        _trace_task("created", entry)
        return entry

    def _apply_common_fields(
        self,
        entry: TaskEntry,
        task: DetailedTask | TaskStatusNotificationParams,
    ) -> None:
        entry.status_message = (
            redact_task_id(
                task.status_message,
                remote_task_id=entry.remote_task_id,
                handle=entry.handle,
            )
            if task.status_message is not None
            else None
        )
        entry.created_at = task.created_at
        entry.last_updated_at = task.last_updated_at
        entry.ttl_ms = task.ttl_ms
        if task.poll_interval_ms is not None:
            entry.poll_interval_ms = task.poll_interval_ms
        entry.last_poll_error = None

    def _apply_non_completed_state(
        self,
        entry: TaskEntry,
        task: DetailedTask | TaskStatusNotificationParams,
    ) -> bool:
        """Apply a non-CompletedTask update synchronously with monotonic guards."""
        if task.task_id != entry.remote_task_id:
            logger.warning(f"Ignoring mismatched task update for handle '{entry.handle}'")
            return False
        if entry.is_terminal:
            return False
        if isinstance(task, InputRequiredTask):
            self._check_input_key_reuse(entry, task.input_requests)

        before = (entry.status, entry.status_message)
        self._apply_common_fields(entry, task)
        entry.status = task.status

        if isinstance(task, InputRequiredTask):
            entry.pending_input_requests = dict(task.input_requests)
        elif task.status != "input_required":
            entry.pending_input_requests = None

        if isinstance(task, FailedTask):
            entry.error = redact_error_data(
                task.error, remote_task_id=entry.remote_task_id, handle=entry.handle
            )
            entry.result = None
        elif isinstance(task, CancelledTask):
            entry.pending_input_requests = None

        entry.state_seq += 1
        # An unchanged working poll must not wake a foreground waiter into polling again at once.
        if (entry.status, entry.status_message) != before or entry.status != "working":
            entry.status_event.set()
        if entry.is_terminal:
            self._release_remote(entry)
        return True

    async def _apply_task_state(
        self,
        entry: TaskEntry,
        task: DetailedTask | TaskStatusNotificationParams,
        *,
        interactive: bool = False,
        requests: TaskRequestsProtocol | None = None,
    ) -> bool:
        """Apply a task state update with outputSchema validation and monotonic guards."""
        if task.task_id != entry.remote_task_id:
            logger.warning(f"Ignoring mismatched task update for handle '{entry.handle}'")
            return False
        if entry.is_terminal:
            return False

        if not isinstance(task, CompletedTask):
            return self._apply_non_completed_state(entry, task)

        # Validate CallToolResult envelope and tool outputSchema BEFORE marking terminal.
        # Transport/auth errors while validating propagate so the caller can retry later.
        try:
            validated_envelope = CallToolResult.model_validate(task.result)
            if validated_envelope.result_type != "complete":
                raise McpTaskResultValidationError(
                    f"Completed task result must have resultType 'complete', "
                    f"got '{validated_envelope.result_type}'."
                )
            checked = await (requests or self._requests).validate_and_sanitize_task_tool_result(
                entry.server_name,
                entry.tool_name,
                validated_envelope,
                interactive=interactive,
            )
        except (ValidationError, McpTaskResultValidationError) as exc:
            if entry.is_terminal:
                return False
            safe_err = redact_task_id(
                str(exc), remote_task_id=entry.remote_task_id, handle=entry.handle
            )
            self._apply_common_fields(entry, task)
            entry.status = "failed"
            entry.result = None
            entry.pending_input_requests = None
            entry.error = ErrorData(
                code=INVALID_PARAMS,
                message=f"Invalid tool result for '{entry.tool_name}': {safe_err}",
            )
            self._state_changed(entry)
            return True

        if entry.is_terminal:
            return False

        self._apply_common_fields(entry, task)
        entry.status = "completed"
        entry.pending_input_requests = None
        entry.result = checked
        entry.error = None
        self._state_changed(entry)
        return True

    async def _drain_pending_push(
        self,
        entry: TaskEntry,
        *,
        interactive: bool = False,
        requests: TaskRequestsProtocol | None = None,
    ) -> bool:
        pending = entry.pending_push_state
        if pending is None:
            return False
        entry.pending_push_state = None
        try:
            applied = await self._apply_task_state(
                entry, pending, interactive=interactive, requests=requests
            )
            if applied:
                _trace_task("pushed", entry)
            return applied
        except BaseException:
            # Keep the pushed result for a retry if validation was interrupted or hit a transport error.
            if entry.pending_push_state is None and not entry.is_terminal:
                entry.pending_push_state = pending
            raise

    def handle_status_notification(
        self,
        server_name: str,
        params: TaskStatusNotificationParams,
    ) -> None:
        """Apply an inbound ``notifications/tasks`` push update in wire order."""
        canonical_server = self._requests.resolve_server_key(server_name)
        handle = self._by_remote.get((canonical_server, params.task_id))
        if handle is None:
            return
        entry = self._entries.get(handle)
        if entry is None or entry.is_terminal:
            return
        if isinstance(params, CompletedTask):
            # Defer async outputSchema validation off the synchronous wire receive loop.
            entry.pending_push_state = params
            entry.state_seq += 1
            entry.status_event.set()
            return
        if entry.pending_push_state is not None:
            return  # A queued CompletedTask outranks any late non-terminal notification.
        if self._apply_non_completed_state(entry, params):
            _trace_task("pushed", entry)

    def _enqueue_item(self, entry: TaskEntry, item: TaskInboxItem) -> None:
        if entry.consumed:
            return
        # Replace any earlier non-terminal notification for the same task handle.
        self._inbox = [existing for existing in self._inbox if existing.handle != entry.handle]
        if len(self._inbox) >= MAX_INBOX_ITEMS:
            evicted = self._entries.get(self._inbox.pop(0).handle)
            if evicted is not None and evicted.is_terminal:
                evicted.consumed = True  # Let _prune_consumed_terminal_entries reclaim it.
        self._inbox.append(item)
        _trace_task("queued", item)
        self._recompute_wake()
        self._sync_notification_count()

    def _drop_queued_for_handle(self, handle: str) -> None:
        before = len(self._inbox)
        self._inbox = [item for item in self._inbox if item.handle != handle]
        if len(self._inbox) != before:
            self._recompute_wake()
            self._sync_notification_count()

    def _deliver_terminal_update(self, entry: TaskEntry) -> None:
        if entry.consumed:
            return
        display_server = self._display_server(entry.server_name)
        if entry.expired:
            detail = (
                entry.last_poll_error or "Task expired or is no longer available on the server."
            )
            status_label = "expired"
        elif entry.status == "completed" and entry.result is not None:
            detail = _extract_result_summary(entry.result, handle=entry.handle)
            if entry.result.is_error:
                detail = f"[tool error] {detail}"
            status_label = "completed"
        elif entry.status == "failed" and entry.error is not None:
            detail = f"Error ({entry.error.code}): {entry.error.message}"
            status_label = "failed"
        elif entry.status == "cancelled":
            detail = entry.status_message or "Task was cancelled."
            status_label = "cancelled"
        else:
            detail = entry.status_message or f"Task finished with status '{entry.status}'."
            status_label = entry.status
        safe_detail = redact_task_id(
            detail, remote_task_id=entry.remote_task_id, handle=entry.handle
        )
        safe_status_msg = (
            redact_task_id(
                entry.status_message,
                remote_task_id=entry.remote_task_id,
                handle=entry.handle,
            )
            if entry.status_message is not None
            else None
        )
        self._enqueue_item(
            entry,
            TaskInboxItem(
                handle=entry.handle,
                server_name=display_server,
                tool_name=entry.tool_name,
                status=status_label,
                status_message=safe_status_msg,
                detail=safe_detail,
            ),
        )

    def _deliver_input_required_update(self, entry: TaskEntry, unanswered: InputRequests) -> None:
        key_set = frozenset(unanswered.keys())
        if self._notified_input_keys.get(entry.handle) == key_set:
            return
        self._notified_input_keys[entry.handle] = key_set
        display_server = self._display_server(entry.server_name)
        safe_keys = tuple(entry.display_input_keys())
        self._enqueue_item(
            entry,
            TaskInboxItem(
                handle=entry.handle,
                server_name=display_server,
                tool_name=entry.tool_name,
                status="input_required",
                status_message=entry.status_message,
                requires_input=True,
                input_keys=safe_keys,
            ),
        )

    def _mark_expired(self, entry: TaskEntry, reason: str) -> None:
        if entry.is_terminal:
            return
        entry.expired = True
        entry.pending_input_requests = None
        entry.last_poll_error = redact_task_id(
            reason, remote_task_id=entry.remote_task_id, handle=entry.handle
        )
        self._state_changed(entry)
        _trace_task("expired", entry)

    def _expire_if_ttl_elapsed(self, entry: TaskEntry) -> bool:
        """TTL backstop: expire a task still unfinished after its latest observed TTL elapsed."""
        if not _is_ttl_expired(entry.created_at, entry.ttl_ms):
            return False
        self._mark_expired(entry, "Task TTL expired before completion.")
        return True

    def _mark_unavailable(self, entry: TaskEntry, exc: MCPError) -> None:
        self._mark_expired(
            entry,
            f"Task '{entry.handle}' expired or is no longer available on the server ({exc.message}).",
        )

    @staticmethod
    def _redacted_error(entry: TaskEntry, exc: Exception) -> RuntimeError:
        return RuntimeError(
            redact_task_id(str(exc), remote_task_id=entry.remote_task_id, handle=entry.handle)
        )

    def start_background_watcher(self, handle: str) -> None:
        """Start (or ensure) a background non-interactive poller for ``handle``."""
        entry = self._entries.get(handle)
        if entry is None or entry.is_terminal:
            return
        if entry.watcher_task is not None and not entry.watcher_task.done():
            return
        with trace.background():
            entry.watcher_task = asyncio.create_task(
                self._watch_loop(entry),
                name=f"mcp-task-watcher:{entry.handle}",
            )

    async def _stop_watcher(self, entry: TaskEntry) -> None:
        """Cancel and await ``entry``'s background watcher so only one loop polls the task."""
        task = entry.watcher_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        entry.watcher_task = None

    def _deliver_poll_stopped(self, entry: TaskEntry) -> None:
        self._enqueue_item(
            entry,
            TaskInboxItem(
                handle=entry.handle,
                server_name=self._display_server(entry.server_name),
                tool_name=entry.tool_name,
                status=entry.status,
                status_message=entry.status_message,
                detail=entry.last_poll_error,
            ),
        )

    async def _watch_loop(self, entry: TaskEntry) -> None:
        consecutive_errors = 0
        try:
            while entry.handle in self._entries and not entry.is_terminal:
                try:
                    await self._poll_once(entry, interactive=False)
                    consecutive_errors = 0
                except Exception as exc:
                    entry.last_poll_error = redact_task_id(
                        str(exc), remote_task_id=entry.remote_task_id, handle=entry.handle
                    )
                    if isinstance(exc, MCPError) and exc.code == MISSING_REQUIRED_CLIENT_CAPABILITY:
                        # Retrying with unchanged client capabilities can never succeed.
                        entry.last_poll_error = (
                            f"Server requires a client capability that is not enabled "
                            f"({entry.last_poll_error}). Background polling stopped; enable the "
                            f"capability, then call tasks(action='wait'|'status', "
                            f"task_id='{entry.handle}')."
                        )
                        self._deliver_poll_stopped(entry)
                        return
                    consecutive_errors += 1

                if entry.is_terminal or self._expire_if_ttl_elapsed(entry):
                    break
                if consecutive_errors:
                    backoff = min(
                        MAX_BACKOFF_SECONDS,
                        (2 ** min(consecutive_errors, 5)) * (0.5 + 0.5 * self._jitter()),
                    )
                    await self._sleep(backoff)
                    continue
                # Never fulfill input in the background: notify once per key set, keep polling.
                if entry.status == "input_required" and (
                    unanswered := entry.unanswered_input_requests()
                ):
                    self._deliver_input_required_update(entry, unanswered)

                # Sleep for pollIntervalMs or until a notifications/tasks push wakes us early.
                entry.status_event.clear()
                delay = _clamp_poll_interval_seconds(entry.poll_interval_ms)
                try:
                    await asyncio.wait_for(entry.status_event.wait(), timeout=delay)
                except TimeoutError:
                    pass
            if entry.is_terminal and not entry.consumed:
                self._deliver_terminal_update(entry)
        except asyncio.CancelledError:
            return
        finally:
            if entry.watcher_task is asyncio.current_task():
                entry.watcher_task = None

    async def _poll_once(
        self,
        entry: TaskEntry,
        *,
        interactive: bool,
        requests: TaskRequestsProtocol | None = None,
    ) -> None:
        """Apply one ``tasks/get`` result unless a push already advanced the task state."""
        requests = requests or self._requests
        if entry.pending_push_state is not None:
            await self._drain_pending_push(entry, interactive=interactive, requests=requests)
        if entry.is_terminal:
            return
        seq_before = entry.state_seq
        try:
            result = await requests.get_task(
                entry.server_name, entry.remote_task_id, interactive=interactive
            )
        except MCPError as exc:
            # Only tasks/get proves the task is unknown/expired (tasks/update reuses -32602).
            if exc.code != INVALID_PARAMS:
                raise
            self._mark_unavailable(entry, exc)
            return
        if result.task_id != entry.remote_task_id:
            raise RuntimeError("Server returned a mismatched taskId for tasks/get.")
        if entry.pending_push_state is not None:
            await self._drain_pending_push(entry, interactive=interactive, requests=requests)
        # Discard a stale poll response if state advanced while awaiting the RPC.
        if not entry.is_terminal and entry.state_seq == seq_before:
            if await self._apply_task_state(
                entry, result, interactive=interactive, requests=requests
            ):
                _trace_task("polled", entry)

    async def refresh_task(self, handle: str, *, interactive: bool = True) -> TaskEntry:
        """Fetch latest task state from the server once and update the local entry."""
        entry = self.require_entry(handle)
        try:
            await self._poll_once(entry, interactive=interactive)
        except MCPError as exc:
            raise self._redacted_error(entry, exc) from exc
        return entry

    async def _fulfill_entry_input_locked(
        self,
        entry: TaskEntry,
        requests: TaskRequestsProtocol | None = None,
    ) -> bool:
        """Serialize foreground input fulfillment per task without blocking wire delivery."""
        requests = requests or self._requests
        async with entry.input_lock:
            if entry.pending_push_state is not None:
                await self._drain_pending_push(entry, interactive=True, requests=requests)
            if entry.is_terminal or entry.status != "input_required":
                return False
            unanswered = entry.unanswered_input_requests()
            if not unanswered:
                return False

            responses, url_items = await requests.fulfill_task_input_requests(
                entry.server_name, unanswered
            )
            entry.last_url_elicitations.extend(url_items)
            # Never send tasks/update or overwrite state if a terminal push arrived meanwhile.
            if entry.pending_push_state is not None:
                await self._drain_pending_push(entry, interactive=True, requests=requests)
            if entry.is_terminal:
                return False
            try:
                await requests.update_task(entry.server_name, entry.remote_task_id, responses)
            except MCPError as exc:
                if exc.code == INVALID_PARAMS:
                    # -32602 may only reject the input; refresh to learn whether the task is gone.
                    await self._poll_once(entry, interactive=True, requests=requests)
                    if entry.is_terminal:
                        return False
                raise
            for key in responses:
                entry.answered_input_fingerprints[key] = _input_request_fingerprint(unanswered[key])
            entry.answered_input_keys.update(responses.keys())
            self._notified_input_keys.pop(entry.handle, None)
            self._drop_queued_for_handle(entry.handle)
            entry.pending_input_requests = None
            if not entry.is_terminal:
                entry.status = "working"
                entry.state_seq += 1
                entry.status_event.set()
            return True

    async def fulfill_input(self, handle: str) -> TaskEntry:
        """Fulfill outstanding ``inputRequests`` for ``handle`` in the foreground."""
        entry = self.require_entry(handle)
        entry.last_url_elicitations = []
        try:
            await self._stop_watcher(entry)
            if not entry.is_terminal:
                await self.refresh_task(handle, interactive=True)
            try:
                fulfilled = await self._fulfill_entry_input_locked(entry)
            except MCPError as exc:
                raise self._redacted_error(entry, exc) from exc
            if fulfilled and not entry.is_terminal:
                await self.refresh_task(handle, interactive=True)
        finally:
            if not entry.is_terminal:
                self.start_background_watcher(entry.handle)
        return entry

    async def _drive_foreground(
        self,
        entry: TaskEntry,
        *,
        budget: float,
        interrupt: asyncio.Event | None = None,
        requests: TaskRequestsProtocol | None = None,
    ) -> bool:
        """Poll ``entry`` in the foreground, fulfilling ``input_required`` while pausing the clock.

        Returns True once the task is terminal, or False when ``budget`` seconds (``math.inf``
        for no limit) run out or ``interrupt`` is set while the task is working. RPC errors
        propagate to the caller.
        """
        deadline = time.monotonic() + max(0.0, budget)
        progress_cb = _mcp_task_progress_callback.get()
        last_reported: str | None = None
        update_count = 0

        url_elicitation_blocked = False

        async def emit_progress() -> None:
            nonlocal last_reported, update_count
            if progress_cb is None:
                return
            msg = _format_task_progress_message(entry, awaiting_input=url_elicitation_blocked)
            if msg == last_reported:
                return
            last_reported = msg
            update_count += 1
            with suppress(Exception):
                await progress_cb(float(update_count), None, msg)

        def interrupted() -> bool:
            return interrupt is not None and interrupt.is_set() and entry.status == "working"

        await emit_progress()

        with ExitStack() as blocked_stack:
            while True:
                if entry.pending_push_state is not None:
                    await self._drain_pending_push(entry, interactive=True, requests=requests)
                    await emit_progress()
                if entry.is_terminal:
                    return True

                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                finished, _ = await _await_with_detach_budget(
                    self._poll_once(entry, interactive=True, requests=requests),
                    remaining,
                )
                if not finished:
                    return False
                await emit_progress()
                if entry.is_terminal or self._expire_if_ttl_elapsed(entry):
                    return True

                unanswered = (
                    entry.unanswered_input_requests() if entry.status == "input_required" else {}
                )
                if unanswered:
                    has_url = any(
                        isinstance(req.params, ElicitRequestURLParams)
                        for req in unanswered.values()
                    )
                    # Pause the deadline ONLY while fulfilling foreground input!
                    input_started = time.monotonic()
                    try:
                        await self._fulfill_entry_input_locked(entry, requests)
                    finally:
                        deadline += time.monotonic() - input_started
                    if has_url and not entry.is_terminal and not url_elicitation_blocked:
                        blocked_stack.enter_context(herdr_blocked(kind="auth"))
                        url_elicitation_blocked = True
                    await emit_progress()
                    continue

                remaining = deadline - time.monotonic()
                if remaining <= 0.0 or interrupted():
                    return False
                entry.status_event.clear()
                try:
                    await asyncio.wait_for(
                        entry.status_event.wait(),
                        timeout=min(
                            remaining, _clamp_poll_interval_seconds(entry.poll_interval_ms)
                        ),
                    )
                except TimeoutError:
                    pass
                if interrupted():
                    return False

    def _settle_terminal(self, entry: TaskEntry, *, consume: bool) -> None:
        """Consume a terminal result for the caller, or keep it queued for the model's wake."""
        if consume:
            self.acknowledge_terminal(entry.handle)
        else:
            self._deliver_terminal_update(entry)

    async def wait_for_task(
        self,
        handle: str,
        *,
        wait_sec: float = DEFAULT_FOREGROUND_TIMEOUT_SECONDS,
        interrupt: asyncio.Event | None = None,
        consume: bool = True,
    ) -> TaskEntry:
        """Foreground wait for ``handle``, fulfilling ``input_required`` while pausing the clock.

        The background watcher is paused while waiting so a single loop owns polling; it is
        restarted if the task is still active on return. Returns early once ``interrupt`` is set.
        With ``consume=False`` a terminal result stays queued for the model's next wake.
        """
        entry = self.require_entry(handle)
        entry.last_url_elicitations = []
        try:
            await self._stop_watcher(entry)
            await self._drive_foreground(entry, budget=wait_sec, interrupt=interrupt)
        except MCPError as exc:
            raise self._redacted_error(entry, exc) from exc
        finally:
            if not entry.is_terminal:
                self.start_background_watcher(entry.handle)
        if entry.is_terminal:
            self._settle_terminal(entry, consume=consume)
        return entry

    async def cancel_task(self, handle: str, *, consume: bool = True) -> TaskEntry:
        """Send cooperative ``tasks/cancel`` for ``handle`` and refresh remote status.

        With ``consume=False`` a terminal result stays queued for the model's next wake.
        """
        entry = self.require_entry(handle)
        if entry.is_terminal:
            return entry
        try:
            await self._requests.cancel_task(entry.server_name, entry.remote_task_id)
        except MCPError as exc:
            raise self._redacted_error(entry, exc) from exc
        entry.cancellation_requested = True
        _trace_task("cancel_requested", entry)
        entry.last_updated_at = datetime.now(timezone.utc).isoformat()
        try:
            await self.refresh_task(handle, interactive=True)
        except Exception as exc:
            entry.last_poll_error = redact_task_id(
                str(exc), remote_task_id=entry.remote_task_id, handle=entry.handle
            )
        if entry.is_terminal:
            await self._stop_watcher(entry)
            self._settle_terminal(entry, consume=consume)
        else:
            self.start_background_watcher(entry.handle)
        return entry

    def _remove_entry(self, handle: str) -> None:
        entry = self._entries.pop(handle, None)
        if entry is not None:
            self._release_remote(entry)
        self._notified_input_keys.pop(handle, None)
        self._drop_queued_for_handle(handle)

    def _prune_consumed_terminal_entries(self) -> None:
        prunable = [
            handle
            for handle, entry in self._entries.items()
            if entry.is_terminal and entry.consumed and self.pending_inbox_item(handle) is None
        ]
        excess = len(prunable) - MAX_TERMINAL_ENTRIES
        for handle in prunable[: max(0, excess)]:
            self._remove_entry(handle)

    def acknowledge_terminal(self, handle: str) -> None:
        """Mark a terminal task consumed and drop any undrained wake notice for it."""
        entry = self._entries.get(handle)
        if entry is None or not entry.is_terminal:
            return
        if not entry.consumed:
            _trace_task("acknowledged", entry)
        entry.consumed = True
        self._drop_queued_for_handle(handle)
        self._recompute_wake()
        self._sync_notification_count()
        self._prune_consumed_terminal_entries()

    def set_wake(self, handle: str, *, wake: bool) -> TaskEntry:
        entry = self.require_entry(handle)
        entry.wake = wake
        self._recompute_wake()
        return entry

    def clear_terminal(self) -> int:
        terminal_handles = [handle for handle, entry in self._entries.items() if entry.is_terminal]
        for handle in terminal_handles:
            self._remove_entry(handle)
        return len(terminal_handles)

    async def stop_for_server(self, server_name: str) -> int:
        """Stop watchers and expire active tasks belonging to a detached server."""
        canonical = self._requests.resolve_server_key(server_name)
        display = self._display_server(canonical)
        matching = [entry for entry in self._entries.values() if entry.server_name == canonical]
        watched_handles = {entry.handle for entry in matching if entry.watcher_task is not None}
        tasks = [
            entry.watcher_task
            for entry in matching
            if entry.watcher_task is not None and not entry.watcher_task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for entry in matching:
            entry.watcher_task = None
            if entry.is_terminal:
                if entry.handle in watched_handles and not entry.consumed:
                    existing = self.pending_inbox_item(entry.handle)
                    if existing is None or existing.status == "input_required":
                        self._deliver_terminal_update(entry)
                continue
            self._notified_input_keys.pop(entry.handle, None)
            self._mark_expired(
                entry,
                f"Task '{entry.handle}' stopped because server '{display}' was detached.",
            )
            self._deliver_terminal_update(entry)
        self._recompute_wake()
        self._sync_notification_count()
        return len(matching)

    def persistable_entries(self) -> list[TaskEntry]:
        """Return active tasks plus terminal tasks that still have an unconsumed wake item."""
        queued_handles = {item.handle for item in self._inbox}
        return [
            entry
            for entry in self._entries.values()
            if (not entry.is_terminal) or (entry.handle in queued_handles)
        ]

    def restore_entry(
        self,
        *,
        handle: str,
        remote_task_id: str,
        server_name: str,
        tool_name: str,
        status: TaskStatus,
        status_message: str | None,
        created_at: str,
        last_updated_at: str,
        ttl_ms: int | None,
        poll_interval_ms: int | None,
        wake: bool,
        answered_input_keys: Sequence[str],
        server_identity: str | None = None,
        expired: bool = False,
        terminal_detail: str | None = None,
        terminal_is_error: bool = False,
        terminal_result: dict[str, Any] | None = None,
        terminal_error: dict[str, Any] | None = None,
        pending_wake: bool = False,
    ) -> TaskEntry:
        """Restore a persisted task snapshot preserving its opaque local handle."""
        canonical_server = self._requests.resolve_server_key(server_name)
        safe_status_msg = (
            redact_task_id(status_message, remote_task_id=remote_task_id, handle=handle)
            if status_message is not None
            else None
        )
        safe_detail = (
            redact_task_id(terminal_detail, remote_task_id=remote_task_id, handle=handle)
            if terminal_detail is not None
            else None
        )
        entry = TaskEntry(
            handle=handle,
            remote_task_id=remote_task_id,
            server_name=canonical_server,
            tool_name=tool_name,
            status=status,
            status_message=safe_status_msg,
            created_at=created_at,
            last_updated_at=last_updated_at,
            ttl_ms=ttl_ms,
            poll_interval_ms=poll_interval_ms,
            server_identity=server_identity or self._requests.server_identity(canonical_server),
            wake=wake,
            answered_input_keys=set(answered_input_keys),
            expired=expired,
        )
        if pending_wake and (expired or status in {"completed", "failed", "cancelled"}):
            if expired:
                entry.last_poll_error = (
                    safe_detail or "Task expired or is no longer available on the server."
                )
            elif status == "completed":
                if terminal_result is not None:
                    parsed_result = CallToolResult.model_validate(terminal_result)
                    entry.result = sanitize_call_tool_result(parsed_result)
                else:
                    entry.result = CallToolResult(
                        content=[TextContent(type="text", text=safe_detail or "(empty result)")],
                        is_error=terminal_is_error,
                    )
            elif status == "failed":
                if terminal_error is not None:
                    entry.error = redact_error_data(
                        ErrorData.model_validate(terminal_error),
                        remote_task_id=remote_task_id,
                        handle=handle,
                    )
                else:
                    entry.error = ErrorData(
                        code=INVALID_PARAMS,
                        message=safe_detail or "Task failed.",
                    )

        self._entries[handle] = entry
        _trace_task("resumed", entry)
        if not entry.is_terminal:
            self._by_remote[(canonical_server, remote_task_id)] = handle
        # Keep handle counter ahead of any restored task-<n> handles.
        if handle.startswith("task-"):
            suffix = handle[len("task-") :]
            if suffix.isdigit():
                self.advance_next_handle_num(int(suffix) + 1)

        if pending_wake and entry.is_terminal:
            display_server = self._display_server(entry.server_name)
            status_label = "expired" if entry.expired else entry.status
            self._enqueue_item(
                entry,
                TaskInboxItem(
                    handle=entry.handle,
                    server_name=display_server,
                    tool_name=entry.tool_name,
                    status=status_label,
                    status_message=entry.status_message,
                    detail=safe_detail,
                ),
            )
        elif not entry.is_terminal:
            self.start_background_watcher(handle)
        return entry

    # ------------------------------------------------------------------
    # WakeSource implementation
    # ------------------------------------------------------------------

    def has_wake_ready(self) -> bool:
        return self._wake.is_set()

    async def wait_for_wake_ready(self) -> None:
        await self._wake.wait()

    def take_wake_messages(self) -> list[PromptMessageExtended]:
        if not self._inbox:
            return []
        items = list(self._inbox)
        self._inbox.clear()
        self._wake.clear()
        self._sync_notification_count()
        for item in items:
            _trace_task("delivered", item)
            entry = self._entries.get(item.handle)
            if entry is not None and entry.is_terminal:
                entry.consumed = True
        self._prune_consumed_terminal_entries()
        return [build_task_prompt_message(items)]

    def active_wait_items(self) -> Sequence[BackgroundWaitItem]:
        return tuple(
            BackgroundWaitItem(
                kind="task",
                label=f"{self._display_server(entry.server_name)}/{entry.tool_name} ({entry.handle})",
            )
            for entry in self._entries.values()
            if not entry.is_terminal and entry.wake
        )

    async def start_configured(self) -> None:
        for entry in self._entries.values():
            if not entry.is_terminal:
                self.start_background_watcher(entry.handle)

    async def stop_watchers(self) -> None:
        """Cancel all background watchers, keeping entries and queued updates intact."""
        tasks = [
            entry.watcher_task
            for entry in self._entries.values()
            if entry.watcher_task is not None and not entry.watcher_task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for entry in self._entries.values():
            entry.watcher_task = None

    async def aclose(self) -> None:
        await self.stop_watchers()
        clear_mcp_event_counts(owner=self._owner)

    async def reset(self) -> None:
        await self.aclose()
        self._entries.clear()
        self._by_remote.clear()
        self._inbox.clear()
        self._notified_input_keys.clear()
        self._wake.clear()
        self._sync_notification_count()


class _SessionTaskRequests:
    """``TaskRequestsProtocol`` over one open ``ClientSession`` (all task ids belong to it)."""

    def __init__(self, session: ClientSession) -> None:
        self._session = session

    def server_display_name(self, server_name: str) -> str:
        return server_name

    def resolve_server_key(self, server_name: str) -> str:
        return server_name

    def server_identity(self, server_name: str) -> str | None:
        del server_name
        return None

    async def get_task(
        self,
        server_name: str,
        task_id: str,
        *,
        interactive: bool = True,
    ) -> GetTaskResult:
        del server_name, interactive
        return await self._session.send_request(
            GetTaskRequest(params=GetTaskRequestParams(taskId=task_id)),
            GET_TASK_RESULT_ADAPTER,
        )

    async def update_task(
        self,
        server_name: str,
        task_id: str,
        input_responses: InputResponses,
    ) -> UpdateTaskResult:
        del server_name
        return await self._session.send_request(
            UpdateTaskRequest(
                params=UpdateTaskRequestParams(taskId=task_id, inputResponses=input_responses)
            ),
            UPDATE_TASK_RESULT_ADAPTER,
        )

    async def cancel_task(self, server_name: str, task_id: str) -> CancelTaskResult:
        del server_name
        return await self._session.send_request(
            CancelTaskRequest(params=CancelTaskRequestParams(taskId=task_id)),
            CANCEL_TASK_RESULT_ADAPTER,
        )

    async def fulfill_task_input_requests(
        self,
        server_name: str,
        input_requests: InputRequests,
    ) -> tuple[InputResponses, list[URLElicitationDisplayItem]]:
        del server_name
        return await fulfill_input_requests_with_callbacks(self._session, input_requests), []

    async def validate_and_sanitize_task_tool_result(
        self,
        server_name: str,
        tool_name: str,
        result: CallToolResult,
        *,
        interactive: bool = False,
    ) -> CallToolResult:
        del server_name, interactive
        return await validate_task_tool_result(self._session, tool_name, result)


class TasksClientExtension(ClientExtension):
    """MCP SDK ClientExtension claiming SEP-2663 ``resultType: "task"`` tool responses."""

    identifier = TASKS_EXTENSION

    def __init__(self, callbacks: MCPClientCallbackRuntime) -> None:
        self._callbacks = callbacks
        self._claims: tuple[ResultClaim[Any], ...] = (
            ResultClaim(
                result_type="task",
                model=ModernCreateTaskResult,
                resolve=self._resolve_task,
                protocol_versions=_TASKS_PROTOCOL_VERSIONS,
            ),
        )

    def claims(self) -> Sequence[ResultClaim[Any]]:
        return self._claims

    def intercept_notification(
        self,
        method: str,
        params: Mapping[str, Any] | None,
    ) -> bool:
        """Intercept ``notifications/tasks`` in wire order and forward to ``McpTaskManager``."""
        if method != TASK_STATUS_NOTIFICATION:
            return False
        if params is None:
            return True
        try:
            validated = TASK_STATUS_NOTIFICATION_ADAPTER.validate_python(
                dict(params), by_name=False
            )
            aggregator = self._callbacks.aggregator
            server_name = self._callbacks.server_name
            if aggregator is not None and server_name is not None:
                aggregator.tasks.handle_status_notification(server_name, validated)
            if self._callbacks.transport_notification_handler is not None:
                with suppress(Exception):
                    self._callbacks.transport_notification_handler(method)
        except Exception as exc:
            logger.debug(f"Ignoring invalid notifications/tasks payload: {exc}")
        return True

    def _resolve_foreground_timeout(self) -> float:
        context = self._callbacks.context
        if context is not None and context.config is not None and context.config.mcp is not None:
            return context.config.mcp.client.task_foreground_timeout_seconds
        return DEFAULT_FOREGROUND_TIMEOUT_SECONDS

    def _post_create_error(
        self,
        *,
        entry: TaskEntry,
        task_manager: McpTaskManager,
        can_detach: bool,
        exc: Exception,
    ) -> Exception:
        """Map a post-creation failure to detach (when allowed) or a typed poll error."""
        safe_err = redact_task_id(
            str(exc), remote_task_id=entry.remote_task_id, handle=entry.handle
        )
        entry.last_poll_error = safe_err
        if can_detach:
            task_manager.start_background_watcher(entry.handle)
            _trace_task("detached", entry)
            return McpTaskDetached(entry)
        return McpTaskPollError(
            entry.handle,
            f"MCP task {entry.handle} was created on the server, but follow-up polling failed: {safe_err}",
        )

    async def _resolve_task(
        self,
        created: ModernCreateTaskResult,
        ctx: ClaimContext,
    ) -> CallToolResult:
        aggregator = self._callbacks.aggregator
        raw_server_name = self._callbacks.server_name
        # Poll over the already-open tools/call session; detached tasks move to the aggregator.
        session_requests = _SessionTaskRequests(ctx.session)
        task_manager = (
            aggregator.tasks if aggregator is not None else McpTaskManager(session_requests)
        )
        entry = task_manager.register_created(
            server_name=raw_server_name or "mcp",
            tool_name=ctx.tool_name,
            created=created,
            wake=True,
        )
        can_detach = (
            aggregator is not None
            and mcp_task_call_mode.get() == "detach_on_timeout"
            and _interactive_detach_aggregator.get() is aggregator
            and raw_server_name is not None
            and aggregator.holds_persistent_connection(raw_server_name)
        )
        budget = self._resolve_foreground_timeout() if can_detach else math.inf

        # An interrupted or failed observation leaves the live handle tracked (never removed) so
        # /tasks status|cancel and session resume still reach the server's accepted work.
        try:
            # Show URL elicitations now: the server may wait on the user before finishing.
            with display_url_elicitations_now():
                finished = await task_manager._drive_foreground(
                    entry, budget=budget, requests=session_requests
                )
        except asyncio.CancelledError:
            if (
                not entry.is_terminal
                and aggregator is not None
                and _interactive_detach_aggregator.get() is aggregator
                and raw_server_name is not None
                and aggregator.holds_persistent_connection(raw_server_name)
            ):
                task_manager.start_background_watcher(entry.handle)
            raise
        except Exception as exc:
            raise self._post_create_error(
                entry=entry, task_manager=task_manager, can_detach=can_detach, exc=exc
            ) from exc
        if not finished:
            task_manager.start_background_watcher(entry.handle)
            _trace_task("detached", entry)
            raise McpTaskDetached(entry)

        task_manager.acknowledge_terminal(entry.handle)
        if entry.status == "completed" and entry.result is not None:
            return entry.result
        if entry.status == "failed" and entry.error is not None:
            raise McpTaskExecutionError(entry.handle, entry.error)
        if entry.status == "cancelled":
            raise McpTaskCancelledError(entry.handle)
        raise McpTaskPollError(
            entry.handle,
            entry.last_poll_error or f"MCP task {entry.handle} expired.",
        )
