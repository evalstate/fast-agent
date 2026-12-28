"""Per-room state and SEP-2663 task state machine for the MCP Tasks Playground."""

from __future__ import annotations

import asyncio
import contextlib
import re
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

TASKS_EXTENSION = "io.modelcontextprotocol/tasks"
MISSING_REQUIRED_CLIENT_CAPABILITY = -32021
HEADER_MISMATCH = -32020
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

type TaskStatus = Literal["working", "input_required", "completed", "failed", "cancelled"]
TERMINAL_STATUSES: frozenset[TaskStatus] = frozenset({"completed", "failed", "cancelled"})

MAX_TASKS_PER_ROOM = 100
MAX_RPC_LOG = 200
ROOM_TTL_SECONDS = 4 * 3600
MAX_ROOMS = 500
PUBLIC_ROOM_ID = "public"
ROOM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")

_ROOM_ADJECTIVES = (
    "amber",
    "cedar",
    "cobalt",
    "crisp",
    "delta",
    "glass",
    "linen",
    "lunar",
    "matte",
    "prism",
    "quartz",
    "signal",
    "silver",
    "slate",
    "solar",
    "vector",
)
_ROOM_NOUNS = (
    "beacon",
    "bridge",
    "clock",
    "dial",
    "gate",
    "latch",
    "meter",
    "node",
    "pulse",
    "relay",
    "scope",
    "switch",
    "trace",
    "valve",
    "wave",
    "wire",
)


class TaskLookupError(Exception):
    """Raised when a task cannot be found or has expired."""


class TaskNotFoundError(TaskLookupError):
    """Raised when a taskId is unknown in the current room."""


class TaskExpiredError(TaskLookupError):
    """Raised when a taskId has exceeded its TTL."""


class InvalidInputResponseError(Exception):
    """Raised when an inputResponse shape does not match its outstanding inputRequest."""


class RoomCapacityError(Exception):
    """Raised when a room is full of active non-terminal tasks."""


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()


def _response_matches_request(
    request_wire: Mapping[str, Any], response_wire: Mapping[str, Any]
) -> bool:
    """Verify a client MRTR response matches the kind of the outstanding request."""
    method = request_wire.get("method")
    if method == "elicitation/create":
        action = response_wire.get("action")
        return action in ("accept", "decline", "cancel") and "model" not in response_wire
    if method == "sampling/createMessage":
        return (
            response_wire.get("role") == "assistant"
            and "content" in response_wire
            and isinstance(response_wire.get("model"), str)
        )
    if method == "roots/list":
        return isinstance(response_wire.get("roots"), list)
    return False


@dataclass
class TaskRecord:
    """In-memory state for one SEP-2663 task."""

    task_id: str
    tool_name: str
    title: str
    arguments: dict[str, Any] = field(default_factory=dict)
    manual: bool = False
    status: TaskStatus = "working"
    status_message: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    ttl_ms: int | None = None
    poll_interval_ms: int | None = 1000
    input_requests: dict[str, dict[str, Any]] = field(default_factory=dict)
    answered_responses: dict[str, dict[str, Any]] = field(default_factory=dict)
    url_decisions: dict[str, Literal["approve", "decline"]] = field(default_factory=dict)
    next_request_seq: int = 0
    client: str | None = None
    client_name: str | None = None
    client_version: str | None = None
    client_label: str | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    cancel_requested: bool = False
    updated_event: asyncio.Event = field(default_factory=asyncio.Event)
    bg_task: asyncio.Task[None] | None = None

    def is_expired(self, now: datetime | None = None) -> bool:
        if self.ttl_ms is None:
            return False
        current = now or datetime.now(UTC)
        elapsed_ms = (current - self.created_at).total_seconds() * 1000.0
        return elapsed_ms >= self.ttl_ms

    def touch(self) -> None:
        self.last_updated_at = datetime.now(UTC)

    def wake(self) -> None:
        self.updated_event.set()
        self.updated_event = asyncio.Event()

    def next_input_key(self) -> str:
        """Mint a monotonically unique inputRequests key never reused on this task."""
        self.next_request_seq += 1
        return f"req-{self.next_request_seq}"

    def _base_wire(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "taskId": self.task_id,
            "status": self.status,
            "createdAt": self.created_at.isoformat(),
            "lastUpdatedAt": self.last_updated_at.isoformat(),
            "ttlMs": self.ttl_ms,
        }
        if self.status_message is not None:
            payload["statusMessage"] = self.status_message
        if self.poll_interval_ms is not None:
            payload["pollIntervalMs"] = self.poll_interval_ms
        return payload

    def to_create_wire(self) -> dict[str, Any]:
        """Serialize as flat SEP-2663 CreateTaskResult (always preserving ttlMs)."""
        payload = self._base_wire()
        payload["resultType"] = "task"
        return payload

    def to_get_wire(self) -> dict[str, Any]:
        """Serialize as flat SEP-2663 GetTaskResult (always preserving ttlMs)."""
        payload = self._base_wire()
        payload["resultType"] = "complete"
        if self.status == "input_required":
            payload["inputRequests"] = dict(self.input_requests)
        elif self.status == "completed":
            payload["result"] = dict(self.result or {"content": [], "resultType": "complete"})
        elif self.status == "failed":
            payload["error"] = dict(
                self.error or {"code": INTERNAL_ERROR, "message": "Task execution failed"}
            )
        return payload

    def to_ui_dict(self) -> dict[str, Any]:
        return {
            "taskId": self.task_id,
            "toolName": self.tool_name,
            "title": self.title,
            "manual": self.manual,
            "arguments": self.arguments,
            "status": self.status,
            "statusMessage": self.status_message,
            "createdAt": self.created_at.isoformat(),
            "lastUpdatedAt": self.last_updated_at.isoformat(),
            "ttlMs": self.ttl_ms,
            "pollIntervalMs": self.poll_interval_ms,
            "inputRequests": dict(self.input_requests),
            "answeredKeys": sorted(self.answered_responses.keys()),
            "urlDecisions": dict(self.url_decisions),
            "client": self.client,
            "clientName": self.client_name,
            "clientVersion": self.client_version,
            "clientLabel": self.client_label,
            "result": self.result,
            "error": self.error,
            "cancelRequested": self.cancel_requested,
        }


@dataclass
class RoomState:
    """Isolated per-room state for tasks, URL approvals, RPC logs, and browser SSE."""

    room_id: str = PUBLIC_ROOM_ID
    tasks: dict[str, TaskRecord] = field(default_factory=dict)
    rpc_log: list[dict[str, Any]] = field(default_factory=list)
    url_approvals: dict[str, dict[str, Any]] = field(default_factory=dict)
    subscribers: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)
    last_touched: float = field(default_factory=time.monotonic)
    async_tasks_enabled: bool = True
    poll_interval_override_ms: int | None = None
    poll_count: int = 0

    def touch(self) -> None:
        self.last_touched = time.monotonic()

    def effective_poll_interval_ms(self, default: int = 1000) -> int:
        if self.poll_interval_override_ms is not None:
            return self.poll_interval_override_ms
        return default

    def update_live_poll_intervals(self, poll_interval_ms: int) -> None:
        for record in self.tasks.values():
            if record.status not in TERMINAL_STATUSES:
                record.poll_interval_ms = poll_interval_ms

    def record_poll(self, task_id: str, *, status: str | None = None, fault: bool = False) -> None:
        self.touch()
        self.poll_count += 1
        self.notify(
            {
                "kind": "poll_event",
                "taskId": task_id,
                "status": status,
                "fault": fault,
            }
        )

    def has_live_activity(self) -> bool:
        if self.subscribers:
            return True
        return any(record.status not in TERMINAL_STATUSES for record in self.tasks.values())

    def notify(self, payload: dict[str, Any]) -> None:
        for queue in list(self.subscribers):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(payload)

    def log_rpc(self, method: str, detail: dict[str, Any]) -> None:
        self.touch()
        entry = {"at": _iso_now(), "method": method, **detail}
        self.rpc_log.append(entry)
        if len(self.rpc_log) > MAX_RPC_LOG:
            del self.rpc_log[:-MAX_RPC_LOG]
        self.notify({"kind": "rpc", "method": method})

    def cleanup_url_approvals(self, task_id: str, *, req_key: str | None = None) -> None:
        stale = [
            eid
            for eid, entry in self.url_approvals.items()
            if entry.get("taskId") == task_id
            and (req_key is None or entry.get("reqKey") == req_key)
        ]
        for eid in stale:
            self.url_approvals.pop(eid, None)

    def prune_expired(self) -> None:
        now = datetime.now(UTC)
        expired_ids = [tid for tid, rec in self.tasks.items() if rec.is_expired(now)]
        for tid in expired_ids:
            rec = self.tasks.pop(tid, None)
            self.cleanup_url_approvals(tid)
            if rec is not None and rec.bg_task is not None and not rec.bg_task.done():
                rec.bg_task.cancel()

    def create_task(
        self,
        *,
        tool_name: str,
        title: str,
        arguments: dict[str, Any] | None = None,
        manual: bool = False,
        status_message: str | None = None,
        ttl_ms: int | None = None,
        poll_interval_ms: int | None = 1000,
        client: str | None = None,
        client_name: str | None = None,
        client_version: str | None = None,
        client_label: str | None = None,
    ) -> TaskRecord:
        self.touch()
        self.prune_expired()
        if len(self.tasks) >= MAX_TASKS_PER_ROOM:
            # Prefer evicting the oldest terminal task; reject if all slots hold active work.
            evict_id = next(
                (tid for tid, rec in self.tasks.items() if rec.status in TERMINAL_STATUSES),
                None,
            )
            if evict_id is None:
                raise RoomCapacityError(
                    f"Room task capacity ({MAX_TASKS_PER_ROOM}) reached with active tasks"
                )
            evicted = self.tasks.pop(evict_id, None)
            self.cleanup_url_approvals(evict_id)
            if evicted is not None and evicted.bg_task is not None and not evicted.bg_task.done():
                evicted.bg_task.cancel()

        task_id = f"tsk_{secrets.token_urlsafe(18)}"
        record = TaskRecord(
            task_id=task_id,
            tool_name=tool_name,
            title=title,
            arguments=dict(arguments or {}),
            manual=manual,
            status="working",
            status_message=status_message,
            ttl_ms=ttl_ms,
            poll_interval_ms=poll_interval_ms,
            client=client,
            client_name=client_name,
            client_version=client_version,
            client_label=client_label,
        )
        self.tasks[task_id] = record
        self.notify({"kind": "task_event", "event": "created", "taskId": task_id})
        return record

    def get_task(self, task_id: str) -> TaskRecord:
        self.touch()
        record = self.tasks.get(task_id)
        if record is None:
            raise TaskNotFoundError(f"Failed to retrieve task: Task {task_id!r} not found")
        if record.is_expired():
            self.tasks.pop(task_id, None)
            self.cleanup_url_approvals(task_id)
            if record.bg_task is not None and not record.bg_task.done():
                record.bg_task.cancel()
            self.notify({"kind": "state"})
            raise TaskExpiredError("Failed to retrieve task: Task has expired")
        return record

    def set_progress(self, record: TaskRecord, message: str) -> None:
        if record.status in TERMINAL_STATUSES:
            return
        if record.manual:
            record.input_requests.clear()
            self.cleanup_url_approvals(record.task_id)
        record.status = "working"
        record.status_message = message
        record.touch()
        self.notify({"kind": "task_event", "event": "progress", "taskId": record.task_id})

    def set_input_required(
        self,
        record: TaskRecord,
        requests: dict[str, dict[str, Any]],
        *,
        status_message: str,
    ) -> None:
        if record.status in TERMINAL_STATUSES:
            return
        if record.manual:
            stale_eids = [
                eid
                for eid, entry in self.url_approvals.items()
                if entry.get("taskId") == record.task_id and entry.get("reqKey") not in requests
            ]
            for eid in stale_eids:
                self.url_approvals.pop(eid, None)
        else:
            for old_key in set(record.input_requests) - set(requests):
                self.cleanup_url_approvals(record.task_id, req_key=old_key)
        record.status = "input_required"
        record.status_message = status_message
        record.input_requests = dict(requests)
        record.touch()
        self.notify({"kind": "input_event", "event": "requested", "taskId": record.task_id})

    def apply_input_responses(
        self, task_id: str, responses: dict[str, dict[str, Any]]
    ) -> TaskRecord:
        record = self.get_task(task_id)
        if record.status != "input_required":
            return record

        # Validate every known outstanding response kind BEFORE consuming any key.
        matched_keys: list[str] = []
        for key, response in responses.items():
            # SEP-2663: ignore unknown or already-answered keys without failing.
            outstanding = record.input_requests.get(key)
            if outstanding is None:
                continue
            if not _response_matches_request(outstanding, response):
                expected_method = outstanding.get("method", "unknown")
                raise InvalidInputResponseError(
                    f"Input response for {key!r} does not match expected {expected_method!r} result"
                )
            matched_keys.append(key)

        if matched_keys:
            for key in matched_keys:
                outstanding = record.input_requests.pop(key)
                resp = dict(responses[key])
                record.answered_responses[key] = resp
                params = outstanding.get("params")
                if (
                    outstanding.get("method") == "elicitation/create"
                    and isinstance(params, Mapping)
                    and params.get("mode") == "url"
                    and resp.get("action") in ("decline", "cancel")
                ):
                    self.cleanup_url_approvals(task_id, req_key=key)

            record.touch()
            if not record.input_requests:
                record.status = "working"
                record.status_message = "Input received; resuming execution..."
                record.wake()
            self.notify({"kind": "input_event", "event": "responded", "taskId": record.task_id})
        return record

    def record_url_decision(
        self,
        elicitation_id: str,
        decision: Literal["approve", "decline"],
    ) -> tuple[bool, str, TaskRecord | None]:
        """Record a one-shot browser decision for a live URL elicitation token."""
        entry = self.url_approvals.get(elicitation_id)
        if entry is None:
            return (False, "Approval link not found or expired.", None)
        if entry.get("resolved"):
            return (False, "This approval link has already been used.", None)
        task_id = str(entry["taskId"])
        req_key = str(entry["reqKey"])
        try:
            record = self.get_task(task_id)
        except TaskLookupError as exc:
            self.url_approvals.pop(elicitation_id, None)
            return (False, str(exc), None)
        if record.status in TERMINAL_STATUSES:
            self.url_approvals.pop(elicitation_id, None)
            return (False, f"Task {task_id} is already {record.status}.", record)

        entry["resolved"] = True
        entry["decision"] = decision
        record.url_decisions[req_key] = decision
        record.touch()
        record.wake()
        self.notify({"kind": "input_event", "event": "url_decision", "taskId": task_id})
        return (True, f"Decision recorded: {decision}.", record)

    def request_cancel(self, task_id: str) -> TaskRecord:
        record = self.get_task(task_id)
        if record.status in TERMINAL_STATUSES:
            return record
        record.cancel_requested = True
        record.status = "cancelled"
        record.status_message = "Cancelled by client request"
        record.input_requests.clear()
        self.cleanup_url_approvals(task_id)
        record.touch()
        if record.bg_task is not None and not record.bg_task.done():
            record.bg_task.cancel()
        record.wake()
        self.notify({"kind": "task_event", "event": "cancelled", "taskId": record.task_id})
        return record

    def complete_task(
        self,
        record: TaskRecord,
        result: dict[str, Any],
        *,
        status_message: str = "Completed",
    ) -> None:
        if record.status in TERMINAL_STATUSES:
            return
        record.status = "completed"
        record.status_message = status_message
        record.input_requests.clear()
        self.cleanup_url_approvals(record.task_id)
        record.result = dict(result)
        record.touch()
        self.notify({"kind": "task_event", "event": "completed", "taskId": record.task_id})

    def fail_task(
        self,
        record: TaskRecord,
        *,
        code: int = INTERNAL_ERROR,
        message: str = "Task execution failed",
        data: Any = None,
    ) -> None:
        if record.status in TERMINAL_STATUSES:
            return
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        record.status = "failed"
        record.status_message = message
        record.input_requests.clear()
        self.cleanup_url_approvals(record.task_id)
        record.error = err
        record.touch()
        self.notify({"kind": "task_event", "event": "failed", "taskId": record.task_id})

    def cancel_task(self, record: TaskRecord, *, reason: str = "Cancelled") -> None:
        if record.status in TERMINAL_STATUSES:
            return
        record.status = "cancelled"
        record.status_message = reason
        record.input_requests.clear()
        self.cleanup_url_approvals(record.task_id)
        record.touch()
        self.notify({"kind": "task_event", "event": "cancelled", "taskId": record.task_id})

    def purge_task(self, task_id: str) -> bool:
        record = self.tasks.pop(task_id, None)
        self.cleanup_url_approvals(task_id)
        if record is None:
            return False
        if record.bg_task is not None and not record.bg_task.done():
            record.bg_task.cancel()
        self.notify({"kind": "state"})
        return True

    def reset(self) -> list[asyncio.Task[None]]:
        self.touch()
        cancelled_tasks: list[asyncio.Task[None]] = []
        for record in list(self.tasks.values()):
            if record.bg_task is not None and not record.bg_task.done():
                record.bg_task.cancel()
                cancelled_tasks.append(record.bg_task)
        self.tasks.clear()
        self.rpc_log.clear()
        self.url_approvals.clear()
        self.poll_count = 0
        self.notify({"kind": "state"})
        return cancelled_tasks


class RoomRegistry:
    """In-memory registry of isolated playground rooms."""

    def __init__(self) -> None:
        self._rooms: dict[str, RoomState] = {
            PUBLIC_ROOM_ID: RoomState(room_id=PUBLIC_ROOM_ID),
        }

    def new_room_id(self) -> str:
        """Mint a readable, high-entropy room slug (>= 19 chars, >= 32 bits entropy)."""
        for _ in range(16):
            candidate = (
                f"{secrets.choice(_ROOM_ADJECTIVES)}-"
                f"{secrets.choice(_ROOM_NOUNS)}-"
                f"{secrets.token_hex(4)}"
            )
            if candidate not in self._rooms:
                return candidate
        return f"room-{secrets.token_hex(6)}"

    def validate_room_id(self, room_id: str) -> str | None:
        cleaned = room_id.strip()
        if ROOM_ID_RE.match(cleaned):
            return cleaned
        return None

    def get_or_create(self, room_id: str) -> RoomState:
        self._prune()
        room = self._rooms.get(room_id)
        if room is None:
            room = RoomState(room_id=room_id)
            self._rooms[room_id] = room
        else:
            room.touch()
        return room

    def _prune(self) -> None:
        now = time.monotonic()
        expired = [
            rid
            for rid, room in self._rooms.items()
            if rid != PUBLIC_ROOM_ID
            and not room.has_live_activity()
            and (now - room.last_touched) > ROOM_TTL_SECONDS
        ]
        for rid in expired:
            room = self._rooms.pop(rid, None)
            if room is not None:
                room.reset()

        if len(self._rooms) > MAX_ROOMS:
            evictable = sorted(
                (
                    (room.has_live_activity(), room.last_touched, rid)
                    for rid, room in self._rooms.items()
                    if rid != PUBLIC_ROOM_ID
                ),
                key=lambda item: (item[0], item[1]),
            )
            overflow = len(self._rooms) - MAX_ROOMS
            for _, _, rid in evictable[:overflow]:
                room = self._rooms.pop(rid, None)
                if room is not None:
                    room.reset()

    async def shutdown_all(self) -> None:
        """Cancel and await all active background worker tasks across all rooms."""
        pending: list[asyncio.Task[None]] = []
        for room in list(self._rooms.values()):
            pending.extend(room.reset())
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
