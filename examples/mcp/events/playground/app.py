"""Standalone Streamable HTTP MCP Events (SEP-3415) playground server.

Provides a SEP-3415 MCP server with poll and push delivery and isolated
per-room endpoints at ``/r/<room_id>/mcp`` (plus a ``/mcp`` public fallback)
alongside a browser control plane for triggering events, testing truncated
gaps, subscription revocations, ``maxAgeMs``, ``maxEvents``, and ``--resume``.

Run locally:
    uv run examples/mcp/events/playground/app.py --port 8765

Deploy to Hugging Face Spaces (Docker Space, port 7860):
    Upload the contents of this directory to a Docker Space repository.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import contextvars
import json
import os
import re
import secrets
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import uvicorn
from mcp.server.extension import Extension, MethodBinding
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.exceptions import MCPError
from mcp.shared.subscriptions import SUBSCRIPTION_ID_META_KEY
from mcp_types import (
    INVALID_PARAMS,
    ErrorData,
    Notification,
    PaginatedRequestParams,
    PaginatedResult,
    RequestParams,
    Result,
)
from pydantic import BaseModel, ConfigDict, Field
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mcp.server.context import ServerRequestContext
    from starlette.types import ASGIApp, Receive, Scope, Send

# ---------------------------------------------------------------------------
# SEP-3415 wire models (inlined so this server has zero fast-agent dependency)
# ---------------------------------------------------------------------------

EVENTS_EXTENSION = "io.modelcontextprotocol/events"
EVENTS_NOT_FOUND = -32023
EVENTS_FORBIDDEN = -32024
EVENTS_UNSUPPORTED = -32026


class EventDescriptor(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    name: str
    description: str | None = None
    delivery: list[str]
    input_schema: dict[str, Any] | None = Field(default=None, alias="inputSchema")
    payload_schema: dict[str, Any] | None = Field(default=None, alias="payloadSchema")
    meta: dict[str, Any] | None = Field(default=None, alias="_meta")


class EventOccurrence(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    event_id: str = Field(alias="eventId")
    name: str
    timestamp: str
    data: dict[str, Any]
    cursor: str | None = None
    meta: dict[str, Any] | None = Field(default=None, alias="_meta")


class ListEventsResult(PaginatedResult):
    events: list[EventDescriptor]
    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


class PollEventsRequestParams(RequestParams):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    cursor: str | None = None
    max_age_ms: int | None = Field(default=None, alias="maxAgeMs")
    max_events: int | None = Field(default=None, alias="maxEvents")


class PollEventsResult(Result):
    events: list[EventOccurrence] = Field(default_factory=list)
    cursor: str | None = None
    truncated: bool = False
    has_more: bool = Field(default=False, alias="hasMore")
    next_poll_ms: int | None = Field(default=None, alias="nextPollMs")
    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


class StreamEventsRequestParams(RequestParams):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    cursor: str | None = None
    max_age_ms: int | None = Field(default=None, alias="maxAgeMs")
    heartbeat_ms: int | None = Field(default=None, alias="heartbeatMs")


class StreamEventsResult(Result):
    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


class EventStreamActive(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    cursor: str | None = None
    truncated: bool = False
    heartbeat_ms: int = Field(alias="heartbeatMs")


class EventStreamHeartbeat(BaseModel):
    cursor: str | None = None


class EventStreamTerminated(BaseModel):
    error: ErrorData


# ---------------------------------------------------------------------------
# Per-room in-memory playground state
# ---------------------------------------------------------------------------

MAX_STREAM_HISTORY = 500
MAX_POLL_LOG = 200
MAX_RECENT_EVENTS = 100
ROOM_ACTIVITY_LIMIT = 10
DEFAULT_HEARTBEAT_MS = 5_000
MAX_HEARTBEAT_MS = 30_000
ROOM_TTL_SECONDS = 4 * 3600
MAX_ROOMS = 500
PUBLIC_ROOM_ID = "public"
ROOM_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,31}$")
ROOM_MCP_PATH_RE = re.compile(r"^/r/([^/]+)/mcp/?$")

_ROOM_ADJECTIVES = (
    "amber",
    "cobalt",
    "crisp",
    "delta",
    "echo",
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
    "bus",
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
)


@dataclass(frozen=True)
class StoredEvent:
    event_id: str
    stream_seq: int
    name: str
    filter_key: str
    timestamp: datetime
    data: dict[str, Any]

    def to_occurrence(self, *, include_cursor: bool = False) -> EventOccurrence:
        return EventOccurrence(
            event_id=self.event_id,
            name=self.name,
            timestamp=self.timestamp.isoformat(),
            data=self.data,
            cursor=str(self.stream_seq) if include_cursor else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "name": self.name,
            "filter_key": self.filter_key,
            "timestamp": self.timestamp.isoformat(),
            "data": self.data,
        }


@dataclass
class PlaygroundState:
    room_id: str = PUBLIC_ROOM_ID
    push_enabled: bool = True
    poll_enabled: bool = True
    poll_interval_ms: int = field(
        default_factory=lambda: max(250, int(os.environ.get("POLL_INTERVAL_MS", "2000")))
    )
    heartbeat_ms: int = field(
        default_factory=lambda: max(
            1_000,
            min(int(os.environ.get("HEARTBEAT_MS", str(DEFAULT_HEARTBEAT_MS))), MAX_HEARTBEAT_MS),
        )
    )
    streams: dict[tuple[str, str], list[StoredEvent]] = field(default_factory=dict)
    stream_totals: dict[tuple[str, str], int] = field(default_factory=dict)
    pending_gaps: set[tuple[str, str]] = field(default_factory=set)
    forbidden_keys: set[tuple[str, str]] = field(default_factory=set)
    poll_log: list[dict[str, Any]] = field(default_factory=list)
    delivery_log: list[dict[str, Any]] = field(default_factory=list)
    recent_events: list[dict[str, Any]] = field(default_factory=list)
    last_polled: dict[tuple[str, str], float] = field(default_factory=dict)
    active_pollers: dict[tuple[str, str, str], dict[str, Any]] = field(default_factory=dict)
    open_streams: dict[int, dict[str, Any]] = field(default_factory=dict)
    push_stream_count: int = 0
    push_delivered_count: int = 0
    poll_count: int = 0
    poll_delivered_count: int = 0
    emitted_count: int = 0
    delivery_seq: int = 0
    event_seq: int = 0
    last_touched: float = field(default_factory=time.monotonic)
    subscribers: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)
    # Set and replaced on every state change, so waiting push streams in this room wake up.
    changed: asyncio.Event = field(default_factory=asyncio.Event)

    def touch(self) -> None:
        self.last_touched = time.monotonic()

    def notify_browser(self, payload: dict[str, Any]) -> None:
        for queue in list(self.subscribers):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(payload)

    def wake_streams(self) -> None:
        self.changed.set()
        self.changed = asyncio.Event()

    def notify(self, payload: dict[str, Any]) -> None:
        self.notify_browser(payload)
        self.wake_streams()

    def arm_gap(self, key: tuple[str, str]) -> None:
        self.touch()
        # Arm both the next-poll one-shot marker and every matching currently open push stream.
        self.pending_gaps.add(key)
        target = f"{key[0]}:{key[1]}"
        for info in self.open_streams.values():
            if info.get("key") == target:
                info["pending_gap"] = True
        self.notify({"kind": "fault", "channel": "control", "reason": "gap_armed", "name": key[0]})

    def _poll_active_cutoff(self) -> float:
        window = max((self.poll_interval_ms * 4) / 1000.0, 20.0)
        return time.monotonic() - window

    def active_streams(self) -> list[str]:
        cutoff = self._poll_active_cutoff()
        active: list[str] = []
        seen: set[str] = set()
        for info in self.open_streams.values():
            key_str = str(info.get("key", ""))
            if key_str and key_str not in seen:
                seen.add(key_str)
                active.append(key_str)
        for k, ts in sorted(self.last_polled.items(), key=lambda item: item[1], reverse=True):
            if ts >= cutoff:
                key_str = f"{k[0]}:{k[1]}"
                if key_str not in seen:
                    seen.add(key_str)
                    active.append(key_str)
        return active

    def active_polls(self) -> list[dict[str, Any]]:
        cutoff = self._poll_active_cutoff()
        now_mono = time.monotonic()
        stale_keys = [
            poller_key
            for poller_key, info in self.active_pollers.items()
            if float(info.get("last_polled_mono", 0.0)) < cutoff
        ]
        for poller_key in stale_keys:
            self.active_pollers.pop(poller_key, None)

        ordered = sorted(
            self.active_pollers.values(),
            key=lambda item: float(item.get("last_polled_mono", 0.0)),
            reverse=True,
        )
        return [
            {
                **{k: v for k, v in info.items() if k != "last_polled_mono"},
                "idle_seconds": round(
                    max(0.0, now_mono - float(info.get("last_polled_mono", 0.0))), 1
                ),
            }
            for info in ordered
        ]

    def emit(self, event_name: str, filter_key: str, data: dict[str, Any]) -> StoredEvent:
        self.touch()
        key = (event_name, filter_key)
        self.event_seq += 1
        self.emitted_count += 1
        stream_seq = self.stream_totals.get(key, 0) + 1
        self.stream_totals[key] = stream_seq
        record = StoredEvent(
            event_id=f"ev-{self.event_seq}",
            stream_seq=stream_seq,
            name=event_name,
            filter_key=filter_key,
            timestamp=datetime.now(UTC),
            data=data,
        )
        bucket = self.streams.setdefault(key, [])
        bucket.append(record)
        if len(bucket) > MAX_STREAM_HISTORY:
            del bucket[:-MAX_STREAM_HISTORY]

        self.recent_events.append(record.to_dict())
        if len(self.recent_events) > MAX_RECENT_EVENTS:
            del self.recent_events[:-MAX_RECENT_EVENTS]
        self.notify(
            {
                "kind": "emit",
                "event_id": record.event_id,
                "name": event_name,
                "filter_key": filter_key,
            }
        )
        return record

    def record_delivery(self, entry: dict[str, Any]) -> None:
        self.delivery_seq += 1
        is_idle_poll = (
            entry.get("mode") == "poll"
            and entry.get("returned", 0) == 0
            and not entry.get("truncated")
            and not entry.get("has_more")
            and not entry.get("error")
        )
        if is_idle_poll and self.delivery_log:
            last = self.delivery_log[-1]
            if (
                last.get("mode") == "poll"
                and last.get("returned", 0) == 0
                and not last.get("truncated")
                and not last.get("has_more")
                and not last.get("error")
                and last.get("client") == entry.get("client")
                and last.get("name") == entry.get("name")
                and last.get("arguments") == entry.get("arguments")
                and last.get("cursor_out") == entry.get("cursor_out")
            ):
                last["at"] = entry.get("at")
                last["cursor_in"] = entry.get("cursor_in")
                last["polls"] = int(last.get("polls", 1)) + 1
                return

        self.delivery_log.append(entry)
        if len(self.delivery_log) > MAX_POLL_LOG:
            del self.delivery_log[:-MAX_POLL_LOG]

    def reset(self) -> None:
        # Keep stream_totals and event_seq monotonic so connected clients see
        # truncated=True and fresh event IDs instead of silently skipping events.
        self.touch()
        self.streams.clear()
        self.pending_gaps.clear()
        self.forbidden_keys.clear()
        self.poll_log.clear()
        self.delivery_log.clear()
        self.active_pollers.clear()
        self.push_delivered_count = 0
        self.poll_count = 0
        self.poll_delivered_count = 0
        self.emitted_count = 0
        self.delivery_seq = 0
        self.recent_events.clear()
        self.last_polled.clear()
        self.notify({"kind": "state"})


class RoomRegistry:
    def __init__(self) -> None:
        self._rooms: dict[str, PlaygroundState] = {
            PUBLIC_ROOM_ID: PlaygroundState(room_id=PUBLIC_ROOM_ID)
        }

    def new_room_id(self) -> str:
        for _ in range(16):
            candidate = (
                f"{secrets.choice(_ROOM_ADJECTIVES)}-"
                f"{secrets.choice(_ROOM_NOUNS)}-"
                f"{secrets.randbelow(90) + 10}"
            )
            if candidate not in self._rooms:
                return candidate
        return f"room-{secrets.token_hex(4)}"

    def validate_room_id(self, room_id: str) -> str | None:
        cleaned = room_id.strip().lower()
        if ROOM_ID_RE.match(cleaned):
            return cleaned
        return None

    def get_or_create(self, room_id: str) -> PlaygroundState:
        self._prune()
        room = self._rooms.get(room_id)
        if room is None:
            room = PlaygroundState(room_id=room_id)
            self._rooms[room_id] = room
        else:
            room.touch()
        return room

    def _prune(self) -> None:
        now = time.monotonic()
        expired = [
            rid
            for rid, room in self._rooms.items()
            if rid != PUBLIC_ROOM_ID and (now - room.last_touched) > ROOM_TTL_SECONDS
        ]
        for rid in expired:
            self._rooms.pop(rid, None)

        if len(self._rooms) > MAX_ROOMS:
            evictable = sorted(
                (
                    (bool(room.open_streams or room.subscribers), room.last_touched, rid)
                    for rid, room in self._rooms.items()
                    if rid != PUBLIC_ROOM_ID
                ),
                key=lambda item: (item[0], item[1]),
            )
            overflow = len(self._rooms) - MAX_ROOMS
            for _, _, rid in evictable[:overflow]:
                self._rooms.pop(rid, None)


registry = RoomRegistry()
current_room_var: contextvars.ContextVar[PlaygroundState | None] = contextvars.ContextVar(
    "current_room", default=None
)


def get_state() -> PlaygroundState:
    room = current_room_var.get()
    if room is not None:
        return room
    return registry.get_or_create(PUBLIC_ROOM_ID)


def _resolve_stream_key(
    name: str, arguments: dict[str, Any], delivery: Literal["poll", "push"]
) -> tuple[str, str]:
    if name == "job.status_changed":
        job_id = arguments.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise MCPError(INVALID_PARAMS, "job_id is required")
        return ("job.status_changed", job_id.strip())
    if name == "system.pulse":
        return ("system.pulse", "*")
    if name == "webhook.only_alert":
        raise MCPError(
            EVENTS_UNSUPPORTED,
            f"Event {name!r} does not support {delivery} delivery",
            {"feature": "deliveryMode", "value": delivery},
        )
    raise MCPError(EVENTS_NOT_FOUND, "NotFound", {"kind": "event"})


# ---------------------------------------------------------------------------
# SEP-3415 extension handlers
# ---------------------------------------------------------------------------


def _extract_client_identity(ctx: ServerRequestContext[Any, Any]) -> dict[str, str | None]:
    client_params = ctx.session.client_params
    client_info = client_params.client_info if client_params is not None else None
    client_name = client_info.name.strip() if client_info and client_info.name else None
    client_version = client_info.version.strip() if client_info and client_info.version else None

    http_req = ctx.request if isinstance(ctx.request, Request) else None
    user_agent = http_req.headers.get("user-agent") if http_req is not None else None

    if client_name:
        client_display = (
            f"{client_name} {client_version}".strip() if client_version else client_name
        )
    elif user_agent:
        client_display = user_agent.split()[0][:40]
    else:
        client_display = "mcp-client"

    return {
        "client": client_display,
        "client_name": client_name,
        "client_version": client_version,
    }


async def list_events(
    ctx: ServerRequestContext[Any, Any], params: PaginatedRequestParams
) -> ListEventsResult:
    del ctx, params
    state = get_state()
    state.touch()
    modes: list[str] = []
    if state.poll_enabled:
        modes.append("poll")
    if state.push_enabled:
        modes.append("push")
    return ListEventsResult(
        events=[
            EventDescriptor(
                name="job.status_changed",
                description=(
                    "Fires when a job transitions between stages (queued, running, done, failed)."
                ),
                delivery=modes,
                input_schema={
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string", "description": "Target job identifier"}
                    },
                    "required": ["job_id"],
                },
                payload_schema={
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string"},
                        "stage": {"type": "string"},
                        "detail": {"type": "string"},
                    },
                },
            ),
            EventDescriptor(
                name="system.pulse",
                description="Server pulse event with no required arguments.",
                delivery=modes,
                input_schema={"type": "object", "properties": {}},
                payload_schema={
                    "type": "object",
                    "properties": {
                        "seq": {"type": "integer"},
                        "note": {"type": "string"},
                    },
                },
            ),
            EventDescriptor(
                name="webhook.only_alert",
                description="Webhook-only alert (not pollable; useful for testing client UI).",
                delivery=["webhook"],
                input_schema={"type": "object", "properties": {}},
            ),
        ]
    )


async def poll_events(
    ctx: ServerRequestContext[Any, Any], params: PollEventsRequestParams
) -> PollEventsResult:
    state = get_state()
    state.touch()
    key = _resolve_stream_key(params.name, params.arguments, "poll")
    identity = _extract_client_identity(ctx)
    client_display = identity["client"] or "mcp-client"

    if not state.poll_enabled:
        poller_key = (client_display, params.name, key[1])
        state.active_pollers.pop(poller_key, None)
        state.record_delivery(
            {
                "mode": "poll",
                "at": datetime.now(UTC).isoformat(),
                "name": params.name,
                "arguments": dict(params.arguments),
                "client": client_display,
                "client_name": identity["client_name"],
                "client_version": identity["client_version"],
                "cursor_in": params.cursor,
                "cursor_out": params.cursor,
                "returned": 0,
                "truncated": False,
                "has_more": False,
                "error": "-32026 Poll delivery disabled",
            }
        )
        state.notify_browser(
            {
                "kind": "fault",
                "channel": "poll",
                "reason": "poll_disabled",
                "name": params.name,
                "client": client_display,
            }
        )
        raise MCPError(
            EVENTS_UNSUPPORTED,
            "Poll delivery is disabled in this room",
            {"feature": "deliveryMode", "value": "poll"},
        )

    if key in state.forbidden_keys:
        poller_key = (client_display, params.name, key[1])
        state.active_pollers.pop(poller_key, None)
        state.record_delivery(
            {
                "mode": "poll",
                "at": datetime.now(UTC).isoformat(),
                "name": params.name,
                "arguments": dict(params.arguments),
                "client": client_display,
                "client_name": identity["client_name"],
                "client_version": identity["client_version"],
                "cursor_in": params.cursor,
                "cursor_out": params.cursor,
                "returned": 0,
                "truncated": False,
                "has_more": False,
                "error": "-32024 Forbidden (subscription revoked)",
            }
        )
        state.notify_browser(
            {
                "kind": "fault",
                "channel": "poll",
                "reason": "forbidden",
                "name": params.name,
                "client": client_display,
            }
        )
        raise MCPError(EVENTS_FORBIDDEN, "Subscription revoked by server")

    now_mono = time.monotonic()
    state.last_polled[key] = now_mono

    history = state.streams.get(key, [])
    total = state.stream_totals.get(key, 0)
    # Sequence number of the last evicted event (0 when nothing has been trimmed).
    evicted_through = total - len(history)
    truncated = False

    if params.cursor is None:
        start = len(history)
    else:
        try:
            cursor_seq = int(params.cursor)
        except ValueError as exc:
            raise MCPError(INVALID_PARAMS, f"Invalid cursor: {params.cursor!r}") from exc
        if cursor_seq < 0:
            raise MCPError(INVALID_PARAMS, f"Invalid cursor: {params.cursor!r}")
        if cursor_seq < evicted_through or cursor_seq > total:
            truncated = True
            start = 0
        else:
            start = cursor_seq - evicted_through

    if key in state.pending_gaps and params.cursor is not None:
        state.pending_gaps.discard(key)
        truncated = True

    sliced = history[start:]
    if params.max_age_ms is not None and params.max_age_ms >= 0:
        cutoff = datetime.now(UTC) - timedelta(milliseconds=params.max_age_ms)
        filtered = [ev for ev in sliced if ev.timestamp >= cutoff]
        if len(filtered) < len(sliced):
            truncated = True
        sliced = filtered

    has_more = False
    next_cursor_seq = total
    if params.max_events is not None and params.max_events > 0 and len(sliced) > params.max_events:
        sliced = sliced[: params.max_events]
        has_more = True
        next_cursor_seq = sliced[-1].stream_seq

    result = PollEventsResult(
        events=[ev.to_occurrence() for ev in sliced],
        cursor=str(next_cursor_seq),
        truncated=truncated,
        has_more=has_more,
        next_poll_ms=state.poll_interval_ms,
    )

    now_iso = datetime.now(UTC).isoformat()
    returned_count = len(result.events)
    state.poll_count += 1
    state.poll_delivered_count += returned_count

    poller_key = (client_display, params.name, key[1])
    poller_info = state.active_pollers.get(poller_key)
    if poller_info is None:
        poller_info = {
            "client": client_display,
            "client_name": identity["client_name"],
            "client_version": identity["client_version"],
            "key": f"{key[0]}:{key[1]}",
            "name": params.name,
            "filter_key": key[1],
            "arguments": dict(params.arguments),
            "cursor": result.cursor,
            "polls": 1,
            "delivered": returned_count,
            "last_polled_at": now_iso,
            "last_polled_mono": now_mono,
        }
        state.active_pollers[poller_key] = poller_info
    else:
        poller_info["cursor"] = result.cursor
        poller_info["polls"] = int(poller_info.get("polls", 0)) + 1
        poller_info["delivered"] = int(poller_info.get("delivered", 0)) + returned_count
        poller_info["last_polled_at"] = now_iso
        poller_info["last_polled_mono"] = now_mono

    poll_entry = {
        "at": now_iso,
        "name": params.name,
        "arguments": dict(params.arguments),
        "client": client_display,
        "client_name": identity["client_name"],
        "client_version": identity["client_version"],
        "cursor_in": params.cursor,
        "cursor_out": result.cursor,
        "returned": returned_count,
        "truncated": truncated,
        "has_more": has_more,
    }
    state.poll_log.append(poll_entry)
    if len(state.poll_log) > MAX_POLL_LOG:
        del state.poll_log[:-MAX_POLL_LOG]
    state.record_delivery({"mode": "poll", **poll_entry})

    state.notify_browser(
        {
            "kind": "fault" if truncated else "poll",
            "channel": "poll",
            "client": client_display,
            "name": params.name,
            "filter_key": key[1],
            "returned": returned_count,
            "truncated": truncated,
            "cursor": result.cursor,
        }
    )

    return result


def _events_after(
    state: PlaygroundState, key: tuple[str, str], position: int
) -> tuple[list[StoredEvent], int, bool]:
    """Return the events after ``position``, the position they follow, and whether any were lost."""
    history = state.streams.get(key, [])
    total = state.stream_totals.get(key, 0)
    evicted_through = total - len(history)
    if position < evicted_through or position > total:
        return list(history), evicted_through, True
    return [ev for ev in history if ev.stream_seq > position], position, False


async def stream_events(
    ctx: ServerRequestContext[Any, Any], params: StreamEventsRequestParams
) -> StreamEventsResult:
    state = get_state()
    state.touch()
    key = _resolve_stream_key(params.name, params.arguments, "push")
    identity = _extract_client_identity(ctx)
    client_display = identity["client"] or "mcp-client"
    if not state.push_enabled:
        state.record_delivery(
            {
                "mode": "stream",
                "at": datetime.now(UTC).isoformat(),
                "name": params.name,
                "arguments": dict(params.arguments),
                "client": client_display,
                "cursor_in": params.cursor,
                "cursor_out": params.cursor,
                "returned": 0,
                "truncated": False,
                "has_more": False,
                "error": "-32026 Push delivery disabled",
            }
        )
        state.notify_browser(
            {
                "kind": "fault",
                "channel": "push",
                "reason": "push_disabled",
                "name": params.name,
                "client": client_display,
            }
        )
        raise MCPError(
            EVENTS_UNSUPPORTED,
            "Push delivery is disabled in this room",
            {"feature": "deliveryMode", "value": "push"},
        )
    if key in state.forbidden_keys:
        state.record_delivery(
            {
                "mode": "stream",
                "at": datetime.now(UTC).isoformat(),
                "name": params.name,
                "arguments": dict(params.arguments),
                "client": client_display,
                "cursor_in": params.cursor,
                "cursor_out": params.cursor,
                "returned": 0,
                "truncated": False,
                "has_more": False,
                "error": "-32024 Forbidden (subscription revoked)",
            }
        )
        state.notify_browser(
            {
                "kind": "fault",
                "channel": "push",
                "reason": "forbidden",
                "name": params.name,
                "client": client_display,
            }
        )
        raise MCPError(EVENTS_FORBIDDEN, "Subscription revoked by server")

    client_heartbeat_ms = (
        max(1_000, min(params.heartbeat_ms, MAX_HEARTBEAT_MS))
        if params.heartbeat_ms is not None
        else None
    )
    heartbeat_ms = client_heartbeat_ms if client_heartbeat_ms is not None else state.heartbeat_ms
    heartbeat_s = heartbeat_ms / 1000.0
    meta = {SUBSCRIPTION_ID_META_KEY: ctx.request_id}
    loop = asyncio.get_running_loop()
    last_sent = loop.time()

    async def send(kind: str, frame: BaseModel) -> None:
        nonlocal last_sent
        notification = Notification[dict[str, Any], str](
            method=f"notifications/events/{kind}",
            params=frame.model_dump(by_alias=True, exclude_none=True) | {"_meta": meta},
        )
        await ctx.session.send_notification(notification, related_request_id=ctx.request_id)
        last_sent = loop.time()

    # Take the wake-up event before reading, so an emit or gap during send is not missed.
    changed = state.changed
    if params.cursor is None:
        events, position, truncated = [], state.stream_totals.get(key, 0), False
    else:
        try:
            cursor_seq = int(params.cursor)
        except ValueError as exc:
            raise MCPError(INVALID_PARAMS, f"Invalid cursor: {params.cursor!r}") from exc
        if cursor_seq < 0:
            raise MCPError(INVALID_PARAMS, f"Invalid cursor: {params.cursor!r}")
        events, position, truncated = _events_after(state, key, cursor_seq)
    if params.max_age_ms is not None and params.max_age_ms >= 0:
        cutoff = datetime.now(UTC) - timedelta(milliseconds=params.max_age_ms)
        recent = [ev for ev in events if ev.timestamp >= cutoff]
        if len(recent) < len(events):
            truncated = True
            position = recent[0].stream_seq - 1 if recent else events[-1].stream_seq
        events = recent

    opened_at = datetime.now(UTC).isoformat()

    state.push_stream_count += 1
    stream_id = state.push_stream_count
    info: dict[str, Any] = {
        "stream": stream_id,
        "client": client_display,
        "client_name": identity["client_name"],
        "client_version": identity["client_version"],
        "key": f"{key[0]}:{key[1]}",
        "name": params.name,
        "arguments": dict(params.arguments),
        "opened_at": opened_at,
        "cursor": str(position),
        "heartbeat_ms": heartbeat_ms,
        "delivered": 0,
        "pending_gap": False,
        "close_reason": None,
    }
    state.open_streams[stream_id] = info
    state.record_delivery(
        {
            "mode": "stream",
            "at": opened_at,
            "name": params.name,
            "arguments": dict(params.arguments),
            "client": client_display,
            "cursor_in": params.cursor,
            "cursor_out": str(position),
            "returned": 0,
            "truncated": truncated,
            "has_more": False,
            "note": "opened events/stream",
        }
    )
    state.notify_browser(
        {
            "kind": "stream_open",
            "channel": "push",
            "stream": stream_id,
            "client": client_display,
            "name": params.name,
            "filter_key": key[1],
            "cursor": str(position),
        }
    )
    close_note = "closed events/stream"
    try:
        await send(
            "active",
            EventStreamActive(cursor=str(position), truncated=truncated, heartbeat_ms=heartbeat_ms),
        )
        # The stream runs until the client closes it, push is disabled/dropped, or revoked.
        while True:
            if info["close_reason"] is not None or not state.push_enabled:
                close_note = info["close_reason"] or "closed events/stream (push disabled)"
                return StreamEventsResult.model_validate({"_meta": meta})
            cursor_before = str(position)
            delivered_now = 0
            for ev in events:
                await send("event", ev.to_occurrence(include_cursor=True))
                position = ev.stream_seq
                info["delivered"] += 1
                delivered_now += 1
            info["cursor"] = str(position)
            if delivered_now:
                state.touch()
                state.push_delivered_count += delivered_now
                state.record_delivery(
                    {
                        "mode": "push",
                        "at": datetime.now(UTC).isoformat(),
                        "name": params.name,
                        "arguments": dict(params.arguments),
                        "client": client_display,
                        "cursor_in": cursor_before,
                        "cursor_out": str(position),
                        "returned": delivered_now,
                        "truncated": truncated,
                        "has_more": False,
                    }
                )
                state.notify_browser(
                    {
                        "kind": "push",
                        "stream": stream_id,
                        "client": client_display,
                        "name": params.name,
                        "filter_key": key[1],
                        "returned": delivered_now,
                        "truncated": truncated,
                        "cursor": str(position),
                    }
                )

            remaining = max(0.0, (last_sent + heartbeat_s) - loop.time())
            try:
                async with asyncio.timeout(remaining):
                    await changed.wait()
            except TimeoutError:
                state.touch()
                await send("heartbeat", EventStreamHeartbeat(cursor=str(position)))
                state.notify_browser(
                    {
                        "kind": "heartbeat",
                        "stream": stream_id,
                        "client": client_display,
                        "name": params.name,
                        "cursor": str(position),
                    }
                )

            if info["close_reason"] is not None or not state.push_enabled:
                close_note = info["close_reason"] or "closed events/stream (push disabled)"
                return StreamEventsResult.model_validate({"_meta": meta})

            if key in state.forbidden_keys:
                close_note = "terminated events/stream (forbidden)"
                state.notify_browser(
                    {
                        "kind": "fault",
                        "channel": "push",
                        "reason": "forbidden",
                        "name": params.name,
                    }
                )
                error = ErrorData(code=EVENTS_FORBIDDEN, message="Subscription revoked by server")
                await send("terminated", EventStreamTerminated(error=error))
                return StreamEventsResult.model_validate({"_meta": meta})

            heartbeat_changed = False
            if client_heartbeat_ms is None and state.heartbeat_ms != heartbeat_ms:
                heartbeat_ms = state.heartbeat_ms
                heartbeat_s = heartbeat_ms / 1000.0
                info["heartbeat_ms"] = heartbeat_ms
                heartbeat_changed = True

            changed = state.changed
            events, position, truncated = _events_after(state, key, position)
            if info["pending_gap"]:
                info["pending_gap"] = False
                truncated = True
            if truncated:
                state.notify_browser(
                    {
                        "kind": "fault",
                        "channel": "push",
                        "name": params.name,
                        "filter_key": key[1],
                        "truncated": True,
                    }
                )
                active = EventStreamActive(
                    cursor=str(position), truncated=True, heartbeat_ms=heartbeat_ms
                )
                await send("active", active)
            elif heartbeat_changed:
                active = EventStreamActive(
                    cursor=str(position), truncated=False, heartbeat_ms=heartbeat_ms
                )
                await send("active", active)
                state.notify_browser({"kind": "state"})
    finally:
        state.open_streams.pop(stream_id, None)
        state.record_delivery(
            {
                "mode": "stream",
                "at": datetime.now(UTC).isoformat(),
                "name": params.name,
                "arguments": dict(params.arguments),
                "client": client_display,
                "cursor_in": str(position),
                "cursor_out": str(position),
                "returned": 0,
                "truncated": False,
                "has_more": False,
                "note": close_note,
            }
        )
        state.notify_browser({"kind": "state"})


class PlaygroundEventsExtension(Extension):
    identifier = EVENTS_EXTENSION

    def methods(self) -> list[MethodBinding]:
        return [
            MethodBinding("events/list", PaginatedRequestParams, list_events),
            MethodBinding("events/poll", PollEventsRequestParams, poll_events),
            MethodBinding("events/stream", StreamEventsRequestParams, stream_events),
        ]


mcp = MCPServer("events-playground", extensions=[PlaygroundEventsExtension()])


@mcp.tool()
def start_job(job_id: str, description: str = "training run") -> str:
    """Start a new background job and emit its initial queued event."""
    state = get_state()
    state.emit(
        "job.status_changed",
        job_id,
        {"job_id": job_id, "stage": "queued", "detail": description},
    )
    return (
        f"Started job {job_id} ({description}). "
        f"Subscribe to job.status_changed with job_id={job_id} to follow updates."
    )


@mcp.tool()
def get_job_details(job_id: str) -> dict[str, Any]:
    """Fetch recorded history and latest stage for a job."""
    state = get_state()
    state.touch()
    history = state.streams.get(("job.status_changed", job_id), [])
    return {
        "job_id": job_id,
        "stages": [
            {"event_id": ev.event_id, "timestamp": ev.timestamp.isoformat(), **ev.data}
            for ev in history
        ],
        "latest_stage": history[-1].data.get("stage", "unknown") if history else "unknown",
    }


@mcp.tool()
def advance_job(job_id: str, stage: str, detail: str = "") -> str:
    """Advance a job to a new stage, firing job.status_changed."""
    state = get_state()
    state.emit(
        "job.status_changed",
        job_id,
        {"job_id": job_id, "stage": stage, "detail": detail},
    )
    return f"Job {job_id} -> {stage}"


# ---------------------------------------------------------------------------
# HTTP control plane & browser UI
# ---------------------------------------------------------------------------


def _room_from_request(request: Request) -> PlaygroundState | None:
    raw_room = request.path_params.get("room_id")
    if raw_room is None:
        return registry.get_or_create(PUBLIC_ROOM_ID)
    valid = registry.validate_room_id(str(raw_room))
    if valid is None:
        return None
    return registry.get_or_create(valid)


def _invalid_room_response() -> JSONResponse:
    return JSONResponse(
        {"error": "room_id must be 3-32 lowercase letters, digits, or hyphens"},
        status_code=400,
    )


STATIC_DIR = Path(__file__).resolve().parent / "static"


async def http_health(request: Request) -> JSONResponse:
    del request
    return JSONResponse({"status": "ok"})


async def http_static_hf_logo(request: Request) -> Response:
    del request
    asset = STATIC_DIR / "hf-logo.svg"
    if not asset.is_file():
        return JSONResponse({"error": "asset not found"}, status_code=404)
    return FileResponse(
        asset,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=86400"},
    )


async def http_emit(request: Request) -> JSONResponse:
    state = _room_from_request(request)
    if state is None:
        return _invalid_room_response()
    body = await request.json()
    event_name = str(body.get("event_name") or "job.status_changed")
    filter_key = str(body.get("filter_key") or body.get("job_id") or "*")
    data = body.get("data")
    if not isinstance(data, dict):
        data = {
            "job_id": filter_key,
            "stage": str(body.get("stage") or "running"),
            "detail": str(body.get("detail") or ""),
        }
    record = state.emit(event_name, filter_key, data)
    return JSONResponse(record.to_dict())


async def http_gap(request: Request) -> JSONResponse:
    state = _room_from_request(request)
    if state is None:
        return _invalid_room_response()
    body = await request.json()
    key = (
        str(body.get("event_name") or "job.status_changed"),
        str(body.get("filter_key") or body.get("job_id") or "*"),
    )
    state.arm_gap(key)
    return JSONResponse({"gap_armed": list(key)})


async def http_terminate(request: Request) -> JSONResponse:
    state = _room_from_request(request)
    if state is None:
        return _invalid_room_response()
    body = await request.json()
    key = (
        str(body.get("event_name") or "job.status_changed"),
        str(body.get("filter_key") or body.get("job_id") or "*"),
    )
    state.forbidden_keys.add(key)
    state.notify({"kind": "fault", "channel": "control", "reason": "revoked", "name": key[0]})
    return JSONResponse({"forbidden": list(key)})


async def http_unterminate(request: Request) -> JSONResponse:
    state = _room_from_request(request)
    if state is None:
        return _invalid_room_response()
    body = await request.json()
    key = (
        str(body.get("event_name") or "job.status_changed"),
        str(body.get("filter_key") or body.get("job_id") or "*"),
    )
    state.forbidden_keys.discard(key)
    state.notify({"kind": "state"})
    return JSONResponse({"restored": list(key)})


async def http_config(request: Request) -> JSONResponse:
    state = _room_from_request(request)
    if state is None:
        return _invalid_room_response()
    body = await request.json()
    if not isinstance(body, dict):
        return JSONResponse({"error": "JSON object body required"}, status_code=400)
    updated = False
    if "poll_interval_ms" in body:
        raw_poll = body["poll_interval_ms"]
        if isinstance(raw_poll, bool):
            return JSONResponse({"error": "poll_interval_ms must be an integer"}, status_code=400)
        try:
            state.poll_interval_ms = max(250, min(int(raw_poll), 300_000))
        except (TypeError, ValueError):
            return JSONResponse({"error": "poll_interval_ms must be an integer"}, status_code=400)
        updated = True
    if "heartbeat_ms" in body:
        raw_hb = body["heartbeat_ms"]
        if isinstance(raw_hb, bool):
            return JSONResponse({"error": "heartbeat_ms must be an integer"}, status_code=400)
        try:
            state.heartbeat_ms = max(1_000, min(int(raw_hb), MAX_HEARTBEAT_MS))
        except (TypeError, ValueError):
            return JSONResponse({"error": "heartbeat_ms must be an integer"}, status_code=400)
        updated = True
    if "push_enabled" in body:
        raw_push = body["push_enabled"]
        if not isinstance(raw_push, bool):
            return JSONResponse({"error": "push_enabled must be a boolean"}, status_code=400)
        state.push_enabled = raw_push
        if not raw_push:
            for info in state.open_streams.values():
                if info["close_reason"] is None:
                    info["close_reason"] = "closed events/stream (push disabled)"
        updated = True
    if "poll_enabled" in body:
        raw_poll_enabled = body["poll_enabled"]
        if not isinstance(raw_poll_enabled, bool):
            return JSONResponse({"error": "poll_enabled must be a boolean"}, status_code=400)
        state.poll_enabled = raw_poll_enabled
        if not raw_poll_enabled:
            state.active_pollers.clear()
            state.last_polled.clear()
        updated = True
    if updated:
        state.touch()
        state.notify({"kind": "state"})
    return JSONResponse(
        {
            "poll_interval_ms": state.poll_interval_ms,
            "heartbeat_ms": state.heartbeat_ms,
            "push_enabled": state.push_enabled,
            "poll_enabled": state.poll_enabled,
        }
    )


async def http_drop_streams(request: Request) -> JSONResponse:
    state = _room_from_request(request)
    if state is None:
        return _invalid_room_response()
    raw = await request.body()
    body: dict[str, Any] = {}
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        if not isinstance(parsed, dict):
            return JSONResponse({"error": "JSON object body required"}, status_code=400)
        body = parsed

    target_stream = body.get("stream")
    count = 0
    if target_stream is not None:
        if isinstance(target_stream, bool):
            return JSONResponse({"error": "stream must be an integer"}, status_code=400)
        try:
            target_id = int(target_stream)
        except (TypeError, ValueError):
            return JSONResponse({"error": "stream must be an integer"}, status_code=400)
        info = state.open_streams.get(target_id)
        if info is not None:
            info["close_reason"] = "dropped events/stream"
            count = 1
    else:
        for info in state.open_streams.values():
            info["close_reason"] = "dropped events/stream"
            count += 1

    state.touch()
    state.wake_streams()
    state.notify_browser({"kind": "stream_drop", "dropped": count})
    return JSONResponse({"dropped": count})


async def http_reset(request: Request) -> JSONResponse:
    state = _room_from_request(request)
    if state is None:
        return _invalid_room_response()
    state.reset()
    return JSONResponse({"reset": True, "room_id": state.room_id})


async def http_stats(request: Request) -> JSONResponse:
    state = _room_from_request(request)
    if state is None:
        return _invalid_room_response()
    return JSONResponse(
        {
            "room_id": state.room_id,
            "activity_limit": ROOM_ACTIVITY_LIMIT,
            "push_enabled": state.push_enabled,
            "poll_enabled": state.poll_enabled,
            "poll_interval_ms": state.poll_interval_ms,
            "heartbeat_ms": state.heartbeat_ms,
            "push_delivered_count": state.push_delivered_count,
            "poll_delivered_count": state.poll_delivered_count,
            "delivery_count": state.delivery_seq,
            "streams": {f"{k[0]}:{k[1]}": len(v) for k, v in state.streams.items()},
            "active_streams": state.active_streams(),
            "active_polls": state.active_polls(),
            "pending_gaps": [f"{k[0]}:{k[1]}" for k in sorted(state.pending_gaps)],
            "forbidden": [f"{k[0]}:{k[1]}" for k in sorted(state.forbidden_keys)],
            "open_streams": [
                {k: v for k, v in info.items() if k not in ("pending_gap", "close_reason")}
                for info in state.open_streams.values()
            ],
            "event_count": state.emitted_count,
            "poll_count": state.poll_count,
            "recent_events": state.recent_events[-ROOM_ACTIVITY_LIMIT:],
            "recent_polls": state.poll_log[-ROOM_ACTIVITY_LIMIT:],
            "recent_deliveries": state.delivery_log[-ROOM_ACTIVITY_LIMIT:],
        }
    )


async def http_stream(request: Request) -> Response:
    """Server-Sent Events stream pushing real-time emit/poll pulses to the UI."""
    state = _room_from_request(request)
    if state is None:
        return _invalid_room_response()

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
    state.subscribers.add(queue)

    async def event_generator() -> AsyncIterator[str]:
        try:
            yield f"data: {json.dumps({'kind': 'connected'})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(item)}\n\n"
                except TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            state.subscribers.discard(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="playground-room" content="__ROOM_ID__">
  <title>MCP Events Test Lab</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    :root {
      color-scheme: light;
      --bg: #eceef2;
      --surface: #ffffff;
      --surface-subtle: #f5f6f9;
      --border: #d4dae3;
      --border-strong: #b4becd;
      --ink: #12161f;
      --muted: #4c5667;
      --accent: #1849d6;
      --accent-hover: #1239aa;
      --warm: #c84323;
      --warm-soft: #fdf1ee;
      --ok: #16794b;
      --scope-bg: #0d121c;
      --scope-border: #202a3d;
      --scope-ink: #e5ebf5;
      --scope-muted: #8c9bb3;
      --scope-emit: #3b82f6;
      --scope-push: #38bdf8;
      --scope-poll: #34d399;
      --scope-fault: #f97316;
      --font-sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --font-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
      --text-heading: 1.125rem;
      --text-body: 0.9375rem;
      --text-sm: 0.8125rem;
      --radius: 10px;
      --radius-sm: 6px;
      --ease: cubic-bezier(0.22, 1, 0.36, 1);
    }

    * { box-sizing: border-box; }

    html, body {
      overflow-x: clip;
    }

    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: var(--text-body);
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }

    a {
      color: var(--ink);
      text-decoration: none;
    }

    a:hover {
      color: var(--accent);
    }

    .topbar {
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(236, 238, 242, 0.92);
      backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
    }

    .topbar-inner {
      max-width: 1120px;
      margin: 0 auto;
      padding: 0.8rem 1.5rem;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
    }

    .brand {
      display: flex;
      align-items: baseline;
      gap: 0.75rem;
      min-width: 0;
    }

    .brand-title {
      font-size: 1.125rem;
      font-weight: 600;
      letter-spacing: -0.02em;
      white-space: nowrap;
    }

    .brand-room {
      font-family: var(--font-mono);
      font-size: var(--text-sm);
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .nav {
      display: flex;
      align-items: center;
      gap: 1.25rem;
      font-size: var(--text-sm);
      font-weight: 500;
      white-space: nowrap;
    }

    .nav a {
      color: var(--muted);
      transition: color 160ms var(--ease);
    }

    .nav a:hover {
      color: var(--ink);
    }

    .page {
      max-width: 1120px;
      margin: 0 auto;
      padding: 1.5rem 1.5rem 3rem;
      display: flex;
      flex-direction: column;
      gap: 1.35rem;
    }

    /* Opening workspace band */
    .opening {
      display: grid;
      grid-template-columns: minmax(0, 0.84fr) minmax(0, 1.16fr);
      gap: 1.35rem;
      align-items: center;
    }

    .opening > * {
      min-width: 0;
    }

    .opening-left {
      display: flex;
      flex-direction: column;
      justify-content: center;
    }

    h1 {
      margin: 0 0 0.4rem;
      font-size: clamp(1.7rem, 2.8vw, 2.25rem);
      font-weight: 600;
      line-height: 1.08;
      letter-spacing: -0.03em;
      color: var(--ink);
    }

    .opening-lead {
      margin: 0;
      max-width: 54ch;
      color: var(--muted);
      font-size: var(--text-body);
    }

    .connect-panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 0.85rem 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.6rem;
    }

    .connect-tip {
      margin: 0;
      font-size: 0.78rem;
      color: var(--muted);
      line-height: 1.4;
    }

    .connect-tip code {
      font-family: var(--font-mono);
      color: var(--ink);
      font-weight: 500;
    }

    .connect-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.65rem;
      flex-wrap: wrap;
    }

    .segmented {
      display: inline-flex;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 2px;
      gap: 2px;
    }

    .segmented button,
    .segmented label {
      position: relative;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      margin: 0;
      padding: 0.3rem 0.62rem;
      border: 0;
      border-radius: 4px;
      background: transparent;
      color: var(--muted);
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
      transition: background-color 150ms var(--ease), color 150ms var(--ease);
    }

    .segmented input[type="radio"] {
      position: absolute;
      opacity: 0;
      pointer-events: none;
    }

    .segmented button[aria-selected="true"],
    .segmented label:has(input:checked) {
      background: var(--surface);
      color: var(--ink);
      box-shadow: 0 1px 2px rgba(18, 22, 31, 0.08);
    }

    .command-row {
      display: flex;
      align-items: center;
      gap: 0.6rem;
    }

    .command-code {
      flex: 1;
      min-width: 0;
      padding: 0.52rem 0.7rem;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      font-family: var(--font-mono);
      font-size: 0.775rem;
      color: var(--ink);
      overflow-x: auto;
      white-space: nowrap;
    }

    .btn-primary {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 0.5rem 0.95rem;
      border: 1px solid var(--accent);
      border-radius: var(--radius-sm);
      background: var(--accent);
      color: #ffffff;
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
      transition: background-color 150ms var(--ease), border-color 150ms var(--ease), transform 120ms var(--ease);
    }

    .btn-primary:hover {
      background: var(--accent-hover);
      border-color: var(--accent-hover);
    }

    .btn-primary:active {
      transform: translateY(1px);
    }

    .btn-secondary {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 0.46rem 0.82rem;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      background: var(--surface);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
      transition: background-color 150ms var(--ease), border-color 150ms var(--ease);
    }

    .btn-secondary:hover {
      background: var(--surface-subtle);
      border-color: var(--ink);
    }

    .btn-waiting {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 0.46rem 0.82rem;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      background: var(--surface-subtle);
      color: var(--muted);
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
      transition: background-color 160ms var(--ease), border-color 160ms var(--ease), color 160ms var(--ease);
    }

    .btn-waiting:hover {
      border-color: var(--border-strong);
      color: var(--ink);
    }

    .btn-danger {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 0.46rem 0.82rem;
      border: 1px solid #e6b4a8;
      border-radius: var(--radius-sm);
      background: var(--warm-soft);
      color: var(--warm);
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
      transition: background-color 150ms var(--ease), border-color 150ms var(--ease);
    }

    .btn-danger:hover {
      background: #fae2dc;
      border-color: var(--warm);
    }

    .toast {
      min-height: 1.2rem;
      font-size: var(--text-sm);
      color: var(--ok);
      font-weight: 500;
    }

    /* Hero hardware-styled 3-channel oscilloscope & delivery deck */
    .scope-unit {
      background: var(--surface);
      border: 1px solid var(--border-strong);
      border-radius: var(--radius);
      padding: 1.05rem 1.15rem;
      display: flex;
      flex-direction: column;
      gap: 0.85rem;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }

    .scope-screen {
      background: radial-gradient(circle at 50% 15%, #121a2b 0%, var(--scope-bg) 72%);
      border: 1px solid var(--scope-border);
      border-radius: var(--radius-sm);
      padding: 0.7rem 0.9rem 0.6rem;
      display: flex;
      flex-direction: column;
      gap: 0.45rem;
      box-shadow: inset 0 1px 14px rgba(0, 0, 0, 0.45);
    }

    .scope-screen-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
      flex-wrap: wrap;
      font-family: var(--font-mono);
      font-size: var(--text-sm);
      color: var(--scope-muted);
    }

    .scope-title-group {
      display: flex;
      align-items: center;
      gap: 0.75rem;
      min-width: 0;
      flex: 1;
    }

    .scope-title-label {
      color: var(--scope-ink);
      font-weight: 500;
      letter-spacing: 0.03em;
      text-transform: uppercase;
      font-size: 0.75rem;
      white-space: nowrap;
    }

    .scope-ticker {
      color: var(--scope-muted);
      font-size: 0.76rem;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      padding-left: 0.75rem;
      border-left: 1px solid #233049;
    }

    .scope-leds {
      display: inline-flex;
      align-items: center;
      gap: 0.85rem;
    }

    .led-item {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      color: var(--scope-muted);
      transition: color 180ms var(--ease);
    }

    .led-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #28354d;
      transition: background-color 160ms var(--ease), box-shadow 160ms var(--ease);
    }

    .led-item.lit-emit {
      color: var(--scope-ink);
    }

    .led-item.lit-emit .led-dot {
      background: var(--scope-emit);
      box-shadow: 0 0 8px rgba(59, 130, 246, 0.9);
    }

    .led-item.carrier-on {
      color: #bae6fd;
    }

    .led-item.carrier-on .led-dot {
      background: var(--scope-push);
      box-shadow: 0 0 6px rgba(56, 189, 248, 0.65);
    }

    .led-item.poller-on {
      color: #a7f3d0;
    }

    .led-item.poller-on .led-dot {
      background: var(--scope-poll);
      box-shadow: 0 0 6px rgba(52, 211, 153, 0.65);
    }

    .led-item.lit-push {
      color: var(--scope-ink);
    }

    .led-item.lit-push .led-dot {
      background: var(--scope-push);
      box-shadow: 0 0 9px rgba(56, 189, 248, 0.95);
    }

    .led-item.lit-poll {
      color: var(--scope-ink);
    }

    .led-item.lit-poll .led-dot {
      background: var(--scope-poll);
      box-shadow: 0 0 8px rgba(52, 211, 153, 0.9);
    }

    .led-item.lit-fault {
      color: var(--scope-ink);
    }

    .led-item.lit-fault .led-dot {
      background: var(--scope-fault);
      box-shadow: 0 0 8px rgba(249, 115, 22, 0.9);
    }

    .scope-unit.push-disabled #led-push {
      color: #5b687e;
      opacity: 0.7;
    }

    .scope-unit.push-disabled #led-push .led-dot {
      background: #334155;
      box-shadow: none;
    }

    .scope-unit.push-disabled #trace-push {
      stroke: #475569;
      stroke-dasharray: 4 4;
      opacity: 0.55;
    }

    .scope-unit.push-disabled #glow-push {
      opacity: 0;
    }

    .scope-unit.push-disabled #label-push {
      fill: #475569;
      opacity: 0.65;
    }

    .scope-unit.poll-disabled #led-poll {
      color: #5b687e;
      opacity: 0.7;
    }

    .scope-unit.poll-disabled #led-poll .led-dot {
      background: #334155;
      box-shadow: none;
    }

    .scope-unit.poll-disabled #trace-poll {
      stroke: #475569;
      stroke-dasharray: 4 4;
      opacity: 0.55;
    }

    .scope-unit.poll-disabled #glow-poll {
      opacity: 0;
    }

    .scope-unit.poll-disabled #label-poll {
      fill: #475569;
      opacity: 0.65;
    }

    .scope-canvas {
      width: 100%;
      height: 184px;
      display: block;
    }

    .scope-readout-row {
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      justify-content: space-between;
      gap: 0.65rem 1.5rem;
    }

    .scope-readout {
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem 2rem;
      font-variant-numeric: tabular-nums;
    }

    .scope-readout > div {
      white-space: nowrap;
    }

    .readout-value.is-muted {
      color: var(--muted);
    }

    .readout-sub {
      font-size: 0.75rem;
      color: var(--muted);
      font-weight: 400;
      margin-left: 0.2rem;
    }

    .readout-label {
      display: block;
      font-size: var(--text-sm);
      color: var(--muted);
    }

    .readout-value {
      display: block;
      font-family: var(--font-mono);
      font-size: var(--text-body);
      font-weight: 500;
      color: var(--ink);
    }

    .scope-status-line {
      font-family: var(--font-mono);
      font-size: var(--text-sm);
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 100%;
    }

    .scope-subscribers {
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
      padding-top: 0.75rem;
      border-top: 1px solid var(--border);
    }

    .scope-subscribers-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
      flex-wrap: wrap;
    }

    .scope-subscribers-title {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      font-size: var(--text-sm);
      font-weight: 600;
      color: var(--ink);
    }

    /* Sections */
    .section {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1.25rem 1.4rem;
    }

    .section-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 1rem;
      flex-wrap: wrap;
      margin-bottom: 0.85rem;
    }

    h2 {
      margin: 0;
      font-size: var(--text-heading);
      font-weight: 600;
      letter-spacing: -0.02em;
      color: var(--ink);
    }

    .section-note {
      margin: 0;
      font-size: var(--text-sm);
      color: var(--muted);
    }

    /* Prompts list */
    .prompt-list {
      display: flex;
      flex-direction: column;
    }

    .prompt-row {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 0.75rem 1.25rem;
      align-items: center;
      padding: 0.9rem 0;
      border-top: 1px solid var(--border);
    }

    .prompt-row:first-child {
      padding-top: 0.2rem;
      border-top: 0;
    }

    .prompt-row:last-child {
      padding-bottom: 0;
    }

    .prompt-row > div {
      min-width: 0;
    }

    .prompt-title {
      margin: 0 0 0.2rem;
      font-size: var(--text-body);
      font-weight: 600;
      color: var(--ink);
    }

    .prompt-input {
      margin: 0 0 0.3rem;
      font-family: var(--font-mono);
      font-size: var(--text-sm);
      line-height: 1.45;
      color: var(--ink);
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 0.45rem 0.68rem;
      display: block;
      width: 100%;
      resize: vertical;
      min-height: 2.35rem;
      transition: border-color 150ms var(--ease), background-color 150ms var(--ease);
    }

    .prompt-input:focus {
      outline: none;
      border-color: var(--accent);
      background: var(--surface);
    }

    .tui-group {
      margin-top: 1.15rem;
      padding-top: 1rem;
      border-top: 1px solid var(--border);
    }

    .tui-group-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 0.75rem;
      margin-bottom: 0.65rem;
    }

    .tui-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 0.55rem 1.5rem;
    }

    .tui-cmd {
      display: flex;
      align-items: baseline;
      gap: 0.65rem;
      font-size: var(--text-sm);
      color: var(--muted);
      padding: 0.35rem 0.5rem;
      border-radius: var(--radius-sm);
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      cursor: pointer;
      text-align: left;
      font-family: var(--font-sans);
      transition: border-color 150ms var(--ease), background-color 150ms var(--ease);
    }

    .tui-cmd:hover {
      border-color: var(--border-strong);
      background: var(--surface);
    }

    .tui-cmd code {
      font-family: var(--font-mono);
      color: var(--ink);
      font-weight: 500;
      white-space: nowrap;
    }

    .hf-banner {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1rem 1.4rem;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
      flex-wrap: wrap;
    }

    .hf-banner-left {
      display: flex;
      align-items: center;
      gap: 0.85rem;
      min-width: 0;
    }

    .hf-logo {
      flex: 0 0 auto;
      width: 38px;
      height: 38px;
      display: block;
    }

    .hf-banner-title {
      margin: 0;
      font-size: var(--text-body);
      font-weight: 600;
      color: var(--ink);
    }

    .hf-banner-sub {
      margin: 0.1rem 0 0;
      font-size: var(--text-sm);
      color: var(--muted);
    }

    .hf-banner-sub a {
      color: var(--accent);
      font-family: var(--font-mono);
      font-weight: 500;
    }

    .hf-banner-sub a:hover {
      text-decoration: underline;
    }

    .prompt-step {
      margin: 0;
      font-size: var(--text-sm);
      color: var(--muted);
    }

    .prompt-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      align-items: center;
      justify-content: flex-end;
    }

    /* Control deck */
    .deck-grid {
      display: grid;
      grid-template-columns: minmax(0, 0.85fr) minmax(0, 1.15fr);
      gap: 1.5rem;
    }

    .deck-col {
      display: flex;
      flex-direction: column;
      gap: 0.7rem;
    }

    .deck-col + .deck-col {
      padding-left: 1.5rem;
      border-left: 1px solid var(--border);
    }

    h3 {
      margin: 0;
      font-size: var(--text-body);
      font-weight: 600;
      color: var(--ink);
    }

    .mono-sub {
      font-family: var(--font-mono);
      font-size: var(--text-sm);
      font-weight: 400;
      color: var(--muted);
      margin-left: 0.35rem;
    }

    .field-row {
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem;
      align-items: flex-end;
    }

    .field {
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
      flex: 1;
      min-width: 140px;
    }

    .field-compact {
      flex: 0 0 auto;
      min-width: 110px;
    }

    .field label {
      font-size: var(--text-sm);
      color: var(--muted);
      font-weight: 500;
    }

    input[type="text"],
    input[type="number"] {
      width: 100%;
      padding: 0.46rem 0.62rem;
      border: 1px solid var(--border-strong);
      border-radius: var(--radius-sm);
      background: var(--surface);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      transition: border-color 150ms var(--ease);
    }

    input[type="text"]:focus,
    input[type="number"]:focus {
      outline: none;
      border-color: var(--accent);
    }

    .action-row {
      display: flex;
      flex-wrap: wrap;
      gap: 0.6rem;
      align-items: center;
      margin-top: 0.1rem;
    }

    .fault-bar {
      margin-top: 1.15rem;
      padding-top: 1rem;
      border-top: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
    }

    .fault-controls {
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem 1rem;
      align-items: flex-end;
      justify-content: space-between;
    }

    .fault-group {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      align-items: flex-end;
    }

    .fault-notes {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 0.5rem 1.5rem;
      font-size: var(--text-sm);
      color: var(--muted);
    }

    .fault-notes p {
      margin: 0;
    }

    .fault-notes strong {
      color: var(--ink);
      font-weight: 500;
    }

    .fault-notes code {
      font-family: var(--font-mono);
      color: var(--ink);
    }

    /* Server delivery controls (Push & Poll lanes) */
    .server-controls {
      display: flex;
      flex-direction: column;
      gap: 0.7rem;
      padding: 0.8rem 0.95rem;
      border-radius: var(--radius-sm);
      background: var(--surface-subtle);
      border: 1px solid var(--border);
    }

    .server-controls-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.45rem 1rem;
    }

    .server-controls-title {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.55rem;
      font-size: var(--text-sm);
      font-weight: 600;
      color: var(--ink);
    }

    .delivery-lanes {
      display: grid;
      grid-template-columns: minmax(0, 1.25fr) minmax(0, 0.95fr);
      gap: 0.75rem;
    }

    .delivery-lane {
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 0.65rem;
      padding: 0.7rem 0.8rem;
      border-radius: var(--radius-sm);
      background: var(--surface);
      border: 1px solid var(--border);
    }

    .delivery-lane-head {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
    }

    .lane-method {
      font-family: var(--font-mono);
      font-size: 0.75rem;
      color: var(--muted);
    }

    .push-switch {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.44rem 0.8rem;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: var(--text-sm);
      font-weight: 500;
      cursor: pointer;
      transition: background-color 150ms var(--ease), border-color 150ms var(--ease);
    }

    .push-switch:hover {
      border-color: var(--ink);
    }

    .push-switch-track {
      position: relative;
      width: 30px;
      height: 17px;
      border-radius: 999px;
      background: #cbd5e1;
      transition: background-color 160ms var(--ease);
      flex: 0 0 auto;
    }

    .push-switch-track::after {
      content: "";
      position: absolute;
      top: 2px;
      left: 2px;
      width: 13px;
      height: 13px;
      border-radius: 50%;
      background: #ffffff;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.25);
      transition: transform 160ms var(--ease);
    }

    .push-switch[aria-pressed="true"] .push-switch-track {
      background: #0284c7;
    }

    .push-switch.poll-switch[aria-pressed="true"] .push-switch-track {
      background: #059669;
    }

    .push-switch[aria-pressed="true"] .push-switch-track::after {
      transform: translateX(13px);
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      padding: 0.22rem 0.58rem;
      border-radius: 999px;
      font-family: var(--font-mono);
      font-size: 0.75rem;
      font-weight: 500;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
    }

    .status-pill.pill-on {
      border-color: #7dd3fc;
      background: #f0f9ff;
      color: #0369a1;
    }

    .status-pill.pill-off {
      border-color: var(--border);
      background: var(--surface-subtle);
      color: var(--muted);
    }

    .is-disabled {
      opacity: 0.5;
    }

    .is-disabled button,
    .is-disabled input {
      cursor: not-allowed;
    }

    /* Push subscribers roster */
    .roster-list {
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
    }

    .roster-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem 1rem;
      padding: 0.65rem 0.85rem;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      background: var(--surface-subtle);
      flex-wrap: wrap;
    }

    .roster-main {
      display: flex;
      flex-direction: column;
      gap: 0.2rem;
      min-width: 0;
    }

    .roster-title {
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.45rem;
      font-size: var(--text-sm);
      font-weight: 600;
      color: var(--ink);
    }

    .live-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--scope-push);
      box-shadow: 0 0 6px rgba(56, 189, 248, 0.8);
      flex: 0 0 auto;
    }

    .live-dot.dot-poll {
      background: var(--scope-poll);
      box-shadow: 0 0 6px rgba(52, 211, 153, 0.8);
    }

    .stream-tag {
      font-family: var(--font-mono);
      font-size: 0.75rem;
      font-weight: 500;
      padding: 0.08rem 0.42rem;
      border-radius: 4px;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--muted);
    }

    .roster-meta {
      font-family: var(--font-mono);
      font-size: 0.78rem;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      word-break: break-word;
    }

    .btn-compact {
      padding: 0.3rem 0.65rem;
      font-size: 0.78rem;
    }

    .mode-badge {
      display: inline-block;
      padding: 0.05rem 0.38rem;
      border-radius: 4px;
      font-family: var(--font-mono);
      font-size: 0.72rem;
      font-weight: 600;
      letter-spacing: 0.02em;
      margin-right: 0.4rem;
      vertical-align: middle;
    }

    .mode-push {
      background: #e0f2fe;
      color: #0369a1;
      border: 1px solid #bae6fd;
    }

    .mode-poll {
      background: #dcfce7;
      color: #15803d;
      border: 1px solid #bbf7d0;
    }

    .mode-stream {
      background: #f1f5f9;
      color: #475569;
      border: 1px solid #cbd5e1;
    }

    /* Activity inspector */
    .inspector-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 1.5rem;
    }

    .inspector-col + .inspector-col {
      padding-left: 1.5rem;
      border-left: 1px solid var(--border);
    }

    .col-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 0.5rem;
      flex-wrap: wrap;
    }

    .log-list {
      margin-top: 0.6rem;
      display: flex;
      flex-direction: column;
      max-height: 440px;
      overflow-y: auto;
    }

    .log-item {
      padding: 0.55rem 0;
      border-top: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 0.2rem;
      font-size: var(--text-sm);
    }

    .log-item:first-child {
      border-top: 0;
      padding-top: 0.15rem;
    }

    .log-meta {
      display: flex;
      justify-content: space-between;
      gap: 0.5rem;
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
      color: var(--ink);
    }

    .log-time {
      color: var(--muted);
    }

    .log-detail {
      color: var(--muted);
      font-family: var(--font-mono);
      word-break: break-word;
    }

    .status-warn {
      color: var(--warm);
      font-weight: 500;
    }

    .status-ok {
      color: var(--ok);
      font-weight: 500;
    }

    .empty-state {
      margin: 0.65rem 0 0;
      font-size: var(--text-sm);
      color: var(--muted);
    }

    pre.raw-json {
      margin: 0.6rem 0 0;
      padding: 0.85rem;
      border-radius: var(--radius-sm);
      background: var(--scope-bg);
      color: var(--scope-ink);
      font-family: var(--font-mono);
      font-size: var(--text-sm);
      overflow: auto;
      max-height: 360px;
    }

    .hidden {
      display: none !important;
    }

    .footer {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 0.75rem;
      font-size: var(--text-sm);
      color: var(--muted);
      padding-top: 0.2rem;
    }

    .footer code {
      font-family: var(--font-mono);
      color: var(--ink);
    }

    @media (max-width: 880px) {
      .opening {
        grid-template-columns: 1fr;
        gap: 1.1rem;
      }
      .delivery-lanes,
      .deck-grid,
      .inspector-grid,
      .fault-notes,
      .tui-grid {
        grid-template-columns: 1fr;
      }
      .deck-col + .deck-col,
      .inspector-col + .inspector-col {
        padding-left: 0;
        padding-top: 1.15rem;
        border-left: 0;
        border-top: 1px solid var(--border);
      }
    }

    @media (max-width: 640px) {
      .topbar-inner {
        padding: 0.75rem 1rem;
        flex-wrap: wrap;
        gap: 0.4rem 1rem;
      }
      .brand-room {
        display: none;
      }
      .nav {
        gap: 1rem;
      }
      .page {
        padding: 1.15rem 1rem 2.25rem;
      }
      .section {
        padding: 1.05rem 1rem;
      }
      .prompt-row {
        grid-template-columns: 1fr;
      }
      .prompt-actions {
        justify-content: flex-start;
      }
      .command-row {
        flex-direction: column;
        align-items: stretch;
      }
      .segmented {
        max-width: 100%;
        overflow-x: auto;
      }
    }

    @media (prefers-reduced-motion: reduce) {
      *,
      *::before,
      *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
      }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <span class="brand-title">MCP Events Test Lab</span>
        <span class="brand-room" id="header-room"></span>
      </div>
      <nav class="nav" aria-label="Playground links">
        <a href="/new">New room</a>
        <a href="https://modelcontextprotocol.io/seps/3415-events-extension" target="_blank" rel="noreferrer">SEP-3415 spec</a>
        <a href="https://fast-agent.ai" target="_blank" rel="noreferrer">fast-agent</a>
      </nav>
    </div>
  </header>

  <main class="page">
    <section class="opening">
      <div class="opening-left">
        <h1>MCP Events Test Lab</h1>
        <p class="opening-lead">
          Trigger server events in your isolated room and watch fast-agent wake from idle, catch up after gaps, and handle revoked streams.
        </p>
      </div>

      <div class="connect-panel">
        <div class="connect-head">
          <div class="segmented" role="tablist" aria-label="Connection command format">
            <button type="button" role="tab" aria-selected="true" data-cmd="uvx" onclick="setCmdMode('uvx')">uvx</button>
            <button type="button" role="tab" aria-selected="false" data-cmd="go" onclick="setCmdMode('go')">fast-agent go</button>
            <button type="button" role="tab" aria-selected="false" data-cmd="connect" onclick="setCmdMode('connect')">/mcp connect</button>
            <button type="button" role="tab" aria-selected="false" data-cmd="url" onclick="setCmdMode('url')">URL</button>
          </div>
          <span class="toast" id="toast" role="status" aria-live="polite"></span>
        </div>
        <div class="command-row">
          <code class="command-code" id="cmd-output"></code>
          <button type="button" class="btn-primary" onclick="copyCurrentCommand()">Copy</button>
        </div>
        <p class="connect-tip">
          Monitor live HTTP/SSE channel activity in fast-agent with <code>/mcp</code>, and inspect or switch subscriptions with <code>/events</code>.
        </p>
      </div>
    </section>

    <section class="scope-unit" id="scope-unit" aria-label="Live signal monitor and delivery controls">
      <div class="scope-screen">
        <div class="scope-screen-head">
          <div class="scope-title-group">
            <span class="scope-title-label">Signal Monitor</span>
            <span class="scope-ticker" id="scope-last-signal">IDLE · awaiting room traffic</span>
          </div>
          <div class="scope-leds">
            <span class="led-item" id="led-emit"><span class="led-dot"></span>Emit</span>
            <span class="led-item" id="led-push"><span class="led-dot"></span><span id="led-push-label">Push</span></span>
            <span class="led-item" id="led-poll"><span class="led-dot"></span><span id="led-poll-label">Poll</span></span>
          </div>
        </div>
        <svg class="scope-canvas" id="scope-svg" viewBox="0 0 1020 184" role="img" aria-label="Live 3-channel waveform showing emitted events in blue, push deliveries and heartbeats in cyan, and client polls in green">
          <!-- Vertical graticule divisions -->
          <line x1="72" y1="0" x2="72" y2="184" stroke="#1b263b" stroke-width="1" />
          <line x1="208" y1="0" x2="208" y2="184" stroke="#162033" stroke-width="1" />
          <line x1="344" y1="0" x2="344" y2="184" stroke="#162033" stroke-width="1" />
          <line x1="480" y1="0" x2="480" y2="184" stroke="#162033" stroke-width="1" />
          <line x1="616" y1="0" x2="616" y2="184" stroke="#162033" stroke-width="1" />
          <line x1="752" y1="0" x2="752" y2="184" stroke="#162033" stroke-width="1" />
          <line x1="888" y1="0" x2="888" y2="184" stroke="#162033" stroke-width="1" />
          <!-- Channel baselines & separator rules -->
          <line x1="72" y1="44" x2="1014" y2="44" stroke="#1d2940" stroke-width="1" />
          <line x1="0" y1="62" x2="1020" y2="62" stroke="#131c2e" stroke-width="1" stroke-dasharray="2 4" />
          <line x1="72" y1="104" x2="1014" y2="104" stroke="#1f2d45" stroke-width="1" />
          <line x1="0" y1="124" x2="1020" y2="124" stroke="#131c2e" stroke-width="1" stroke-dasharray="2 4" />
          <line x1="72" y1="160" x2="1014" y2="160" stroke="#1d2940" stroke-width="1" />
          <!-- Left-edge channel labels -->
          <text id="label-emit" x="6" y="47" fill="#93c5fd" font-family="IBM Plex Mono, monospace" font-size="10.5" font-weight="500">CH1 EMIT</text>
          <text id="label-push" x="6" y="107" fill="#7dd3fc" font-family="IBM Plex Mono, monospace" font-size="10.5" font-weight="500">CH2 PUSH</text>
          <text id="label-poll" x="6" y="163" fill="#6ee7b7" font-family="IBM Plex Mono, monospace" font-size="10.5" font-weight="500">CH3 POLL</text>
          <!-- Phosphor under-glow traces -->
          <polyline id="glow-emit" fill="none" stroke="#3b82f6" stroke-width="6" stroke-opacity="0.18" stroke-linejoin="round" points="72,44 1014,44" />
          <polyline id="glow-push" fill="none" stroke="#38bdf8" stroke-width="6" stroke-opacity="0.18" stroke-linejoin="round" points="72,104 1014,104" />
          <polyline id="glow-poll" fill="none" stroke="#34d399" stroke-width="6" stroke-opacity="0.18" stroke-linejoin="round" points="72,160 1014,160" />
          <!-- Primary waveform traces -->
          <polyline id="trace-emit" fill="none" stroke="#3b82f6" stroke-width="2.2" stroke-linejoin="round" points="72,44 1014,44" />
          <polyline id="trace-push" fill="none" stroke="#38bdf8" stroke-width="2.1" stroke-linejoin="round" points="72,104 1014,104" />
          <polyline id="trace-poll" fill="none" stroke="#34d399" stroke-width="2.0" stroke-linejoin="round" points="72,160 1014,160" />
        </svg>
      </div>

      <div class="scope-readout-row">
        <div class="scope-readout">
          <div>
            <span class="readout-label">Emitted</span>
            <span class="readout-value" id="metric-events">0</span>
          </div>
          <div>
            <span class="readout-label">Push streams</span>
            <span class="readout-value" id="metric-push">0 live</span>
          </div>
          <div>
            <span class="readout-label">Poll requests</span>
            <span class="readout-value" id="metric-polls">0</span>
          </div>
          <div>
            <span class="readout-label">Cadence</span>
            <span class="readout-value" id="metric-interval">heartbeat 5000ms · poll 2000ms</span>
          </div>
        </div>
        <div class="scope-status-line" id="scope-status">Waiting for an MCP client to subscribe via push or poll</div>
      </div>

      <div class="server-controls" aria-label="Server delivery controls">
        <div class="server-controls-head">
          <div class="server-controls-title">
            <span>Server delivery controls</span>
            <span class="status-pill pill-on" id="delivery-modes-pill">events/list: poll + push</span>
          </div>
          <span class="section-note">Controls which delivery modes this room advertises in <code>events/list</code> and enforces on requests.</span>
        </div>

        <div class="delivery-lanes">
          <div class="delivery-lane">
            <div class="delivery-lane-head">
              <button type="button" class="push-switch" id="push-toggle-btn" aria-pressed="true" onclick="togglePush()">
                <span class="push-switch-track" aria-hidden="true"></span>
                <span>Push delivery</span>
              </button>
              <code class="lane-method">events/stream</code>
            </div>
            <div class="fault-group" id="push-controls-group">
              <div class="field field-compact">
                <label for="heartbeat-ms" title="SEP-3415 notifications/events/heartbeat stream keepalive interval">Stream heartbeat (<code>heartbeatMs</code>)</label>
                <input id="heartbeat-ms" type="number" value="5000" min="1000" max="30000" step="1000">
              </div>
              <button type="button" class="btn-secondary" id="heartbeat-apply-btn" onclick="setHeartbeatMs()">Apply</button>
              <button type="button" class="btn-secondary" id="drop-streams-btn" onclick="dropPushStreams()">Drop push streams</button>
            </div>
          </div>

          <div class="delivery-lane">
            <div class="delivery-lane-head">
              <button type="button" class="push-switch poll-switch" id="poll-toggle-btn" aria-pressed="true" onclick="togglePoll()">
                <span class="push-switch-track" aria-hidden="true"></span>
                <span>Poll delivery</span>
              </button>
              <code class="lane-method">events/poll</code>
            </div>
            <div class="fault-group" id="poll-controls-group">
              <div class="field field-compact">
                <label for="poll-ms" title="SEP-3415 PollEventsResult.nextPollMs interval returned to polling clients">Poll interval (<code>nextPollMs</code>)</label>
                <input id="poll-ms" type="number" value="2000" min="250" max="300000" step="250">
              </div>
              <button type="button" class="btn-secondary" id="poll-apply-btn" onclick="setPollMs()">Apply</button>
            </div>
          </div>
        </div>
      </div>

      <div class="scope-subscribers" id="push-clients-section">
        <div class="scope-subscribers-head">
          <div class="scope-subscribers-title">
            <span>Active subscribers</span>
            <span class="status-pill pill-off" id="push-clients-badge">0 active</span>
          </div>
          <span class="section-note">Identified automatically via MCP <code>clientInfo</code> — run <code>/mcp</code> in fast-agent to watch client-side channel activity.</span>
        </div>
        <div class="roster-list" id="push-clients-list">
          <p class="empty-state">No active subscribers yet. Connect fast-agent and subscribe to system.pulse or job.status_changed.</p>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="section-head">
        <h2>Prompts to try in fast-agent</h2>
        <p class="section-note">Trigger buttons activate automatically as soon as fast-agent subscribes via push or poll.</p>
      </div>

      <div class="prompt-list">
        <div class="prompt-row">
          <div>
            <p class="prompt-title">Wake on pulse</p>
            <textarea class="prompt-input" spellcheck="false" id="prompt-1" rows="1" aria-label="Wake on pulse prompt">Register for system.pulse and tell me an interesting fact every time it triggers.</textarea>
            <p class="prompt-step" id="hint-hb">Waiting for a system.pulse subscription, or click Send pulse anytime. Edit the prompt to ask for one trigger (subscribe once) if you want it to stop after the first event.</p>
          </div>
          <div class="prompt-actions">
            <button type="button" class="btn-secondary" onclick="copyPrompt('prompt-1')">Copy prompt</button>
            <button type="button" class="btn-waiting" id="trigger-hb" onclick="emitPulse()">Send pulse</button>
          </div>
        </div>

        <div class="prompt-row">
          <div>
            <p class="prompt-title">Follow a job to completion</p>
            <textarea class="prompt-input" spellcheck="false" id="prompt-2" rows="2" aria-label="Follow a job prompt">Start job-1 for "nightly fine-tune", subscribe to job.status_changed for it, and summarize the run once it finishes.</textarea>
            <p class="prompt-step" id="hint-job">Waiting for a job.status_changed subscription, then emit running and done.</p>
          </div>
          <div class="prompt-actions">
            <button type="button" class="btn-secondary" onclick="copyPrompt('prompt-2')">Copy prompt</button>
            <button type="button" class="btn-waiting" id="trigger-job-run" onclick="emitQuickJob('running')">Emit running</button>
            <button type="button" class="btn-waiting" id="trigger-job-done" onclick="emitQuickJob('done')">Emit done</button>
          </div>
        </div>

        <div class="prompt-row">
          <div>
            <p class="prompt-title">Test gaps and revocation</p>
            <textarea class="prompt-input" spellcheck="false" id="prompt-3" rows="2" aria-label="Recover from gap prompt">Watch job-1 and if the server reports truncated events, fetch full job details to catch up.</textarea>
            <p class="prompt-step">Arm truncated gap sends truncated: true on the active push stream or next poll; Revoke job sends -32024 Forbidden so fast-agent ends the subscription.</p>
          </div>
          <div class="prompt-actions">
            <button type="button" class="btn-secondary" onclick="copyPrompt('prompt-3')">Copy prompt</button>
            <button type="button" class="btn-waiting" id="trigger-gap" onclick="armGap()">Arm truncated gap</button>
            <button type="button" class="btn-waiting" id="trigger-revoke" onclick="armTerm()">Revoke job</button>
          </div>
        </div>

        <div class="prompt-row">
          <div>
            <p class="prompt-title">Buffer events without waking</p>
            <textarea class="prompt-input" spellcheck="false" id="prompt-4" rows="1" aria-label="Passive buffering prompt">Subscribe passively (wake=false) to system.pulse and hold updates until I ask.</textarea>
            <p class="prompt-step">Send a few pulses to see them queue in the toolbar (and under <code>/mcp</code>) without waking the agent. Your next turn automatically includes all queued events.</p>
          </div>
          <div class="prompt-actions">
            <button type="button" class="btn-secondary" onclick="copyPrompt('prompt-4')">Copy prompt</button>
            <button type="button" class="btn-waiting" id="trigger-hb-passive" onclick="emitPulse()">Send pulse</button>
          </div>
        </div>
      </div>

      <div class="tui-group" aria-label="fast-agent commands">
        <div class="tui-group-head">
          <h3>fast-agent commands</h3>
          <span class="section-note">Click any command to copy — use <code>/mcp</code> to watch the live activity stream.</span>
        </div>
        <div class="tui-grid">
          <button type="button" class="tui-cmd" onclick="copyText('/mcp', 'Copied /mcp')">
            <code>/mcp</code>
            <span>Monitor the live HTTP/SSE channel activity stream, open push streams, and counters</span>
          </button>
          <button type="button" class="tui-cmd" onclick="copyText('/events', 'Copied /events')">
            <code>/events</code>
            <span>Inspect active, reconnecting, completed, and revoked subscriptions</span>
          </button>
          <button type="button" class="tui-cmd" onclick="copyText('/events select', 'Copied /events select')">
            <code>/events select</code>
            <span>Interactive picker to subscribe or unsubscribe</span>
          </button>
          <button type="button" class="tui-cmd" onclick="copyText('/events list', 'Copied /events list')">
            <code>/events list</code>
            <span>List advertised events and delivery modes (push / poll)</span>
          </button>
          <button type="button" class="tui-cmd" onclick="copyText('/events subscribe ', 'Copied /events subscribe')">
            <code>/events subscribe &lt;server&gt; ... --poll</code>
            <span>Switch an active or new subscription to --poll or --push</span>
          </button>
          <button type="button" class="tui-cmd" onclick="copyText('/events poll ', 'Copied /events poll')">
            <code>/events poll &lt;id&gt;</code>
            <span>Force an immediate poll without waiting</span>
          </button>
          <button type="button" class="tui-cmd" onclick="copyText('/events unsubscribe all', 'Copied /events unsubscribe all')">
            <code>/events unsubscribe all</code>
            <span>Stop all active push streams and polling loops</span>
          </button>
          <button type="button" class="tui-cmd" onclick="copyText(getCommandText('connect'), 'Copied /mcp connect')">
            <code>/mcp connect ...</code>
            <span>Attach this isolated room inside an already-running fast-agent session</span>
          </button>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="section-head">
        <h2>Event control deck</h2>
        <p class="section-note">Custom event payloads and fault injection for this room.</p>
      </div>

      <div class="deck-grid">
        <div class="deck-col">
          <h3>System pulse <span class="mono-sub">system.pulse</span></h3>
          <div class="field">
            <label for="hb-note">Optional note</label>
            <input id="hb-note" type="text" value="manual pulse" placeholder="manual pulse">
          </div>
          <div class="action-row">
            <button type="button" class="btn-primary" onclick="emitPulse()">Send pulse</button>
          </div>
        </div>

        <div class="deck-col">
          <h3>Job lifecycle <span class="mono-sub">job.status_changed</span></h3>
          <div class="field-row">
            <div class="field field-compact">
              <label for="job">job_id</label>
              <input id="job" type="text" value="job-1">
            </div>
            <div class="field">
              <label for="detail">detail</label>
              <input id="detail" type="text" value="manual trigger">
            </div>
          </div>
          <div class="action-row">
            <div class="segmented" role="radiogroup" aria-label="Job stage">
              <label><input type="radio" name="stage" value="queued">queued</label>
              <label><input type="radio" name="stage" value="running" checked>running</label>
              <label><input type="radio" name="stage" value="done">done</label>
              <label><input type="radio" name="stage" value="failed">failed</label>
            </div>
            <button type="button" class="btn-primary" onclick="emitSelectedJob()">Emit stage</button>
          </div>
        </div>
      </div>

      <div class="fault-bar">
        <div class="fault-controls">
          <div class="fault-group">
            <button type="button" class="btn-secondary" onclick="armGap()">Arm truncated gap</button>
            <button type="button" class="btn-danger" onclick="armTerm()">Revoke job</button>
            <button type="button" class="btn-secondary" onclick="unTerm()">Restore job</button>
            <button type="button" class="btn-danger" onclick="resetAll()">Reset room</button>
          </div>
        </div>

        <div class="fault-notes">
          <p><strong>Delivery toggles (above):</strong> disabling push or poll removes that mode from <code>events/list</code> and rejects <code>events/stream</code> or <code>events/poll</code> with <code>-32026</code>; active subscriptions on that mode terminate after refreshing <code>events/list</code>, while new subscriptions automatically pick the remaining mode.</p>
          <p><strong>Drop push streams:</strong> closes open <code>events/stream</code> responses cleanly with their final result (without revoking) so fast-agent reconnects from its saved <code>cursor</code> and catches up retained events.</p>
          <p><strong>Arm truncated gap:</strong> marks the next delivery with <code>truncated: true</code>, simulating aged-out events so the agent knows to re-fetch state via <code>get_job_details</code>.</p>
          <p><strong>Revoke job:</strong> returns <code>-32024 Forbidden</code> (or terminates the push stream) so fast-agent ends the subscription cleanly.</p>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="section-head">
        <h2>Room activity <span class="status-pill pill-off" id="activity-window-badge">Last 10</span></h2>
        <div class="segmented" role="tablist" aria-label="Activity view mode">
          <button type="button" role="tab" aria-selected="true" data-view="formatted" onclick="setViewMode('formatted')">Formatted log</button>
          <button type="button" role="tab" aria-selected="false" data-view="raw" onclick="setViewMode('raw')">Raw JSON</button>
        </div>
      </div>

      <div class="inspector-grid" id="view-formatted">
        <div class="inspector-col">
          <div class="col-head">
            <h3>Recent events</h3>
            <span class="mono-sub" id="events-window-note">0 emitted</span>
          </div>
          <div class="log-list" id="events-list">
            <p class="empty-state">No events emitted in this room yet.</p>
          </div>
        </div>
        <div class="inspector-col">
          <div class="col-head">
            <h3>Delivery &amp; poll log</h3>
            <span class="mono-sub" id="deliveries-window-note">0 deliveries</span>
          </div>
          <div class="log-list" id="polls-list">
            <p class="empty-state">Waiting for push deliveries or events/poll calls.</p>
          </div>
        </div>
      </div>

      <div class="inspector-grid hidden" id="view-raw">
        <div class="inspector-col">
          <h3>Room &amp; events</h3>
          <pre class="raw-json" id="events-raw">Loading...</pre>
        </div>
        <div class="inspector-col">
          <h3>Deliveries &amp; streams</h3>
          <pre class="raw-json" id="polls-raw">Loading...</pre>
        </div>
      </div>
    </section>

    <section class="hf-banner" aria-label="Hugging Face MCP Server">
      <div class="hf-banner-left">
        <img class="hf-logo" src="/static/hf-logo.svg" alt="Hugging Face logo" width="38" height="38">
        <div>
          <p class="hf-banner-title">Try with HF Jobs on the Hugging Face MCP Server</p>
          <p class="hf-banner-sub">Connect to <a href="https://hf.co/mcp" target="_blank" rel="noreferrer">https://hf.co/mcp</a> to subscribe to live HF Jobs events in fast-agent.</p>
        </div>
      </div>
      <a class="btn-secondary" href="https://hf.co/mcp" target="_blank" rel="noreferrer">Open hf.co/mcp</a>
    </section>

    <footer class="footer">
      <span>Isolated room <code id="footer-room"></code> expires after 4 hours of inactivity.</span>
      <span>fast-agent TUI commands: <code>/mcp</code> · <code>/events</code> · <code>/events select</code></span>
    </footer>
  </main>

  <script>
    const roomMeta = document.querySelector('meta[name="playground-room"]');
    const roomId = roomMeta ? roomMeta.content : 'public';
    const apiPrefix = roomId === 'public' ? '' : '/r/' + encodeURIComponent(roomId);
    const mcpUrl = window.location.origin + apiPrefix + '/mcp';

    let cmdMode = 'uvx';
    let activeJobId = null;
    let pushEnabled = true;
    let pollEnabled = true;
    let openStreamsCount = 0;
    let activePollsCount = 0;

    document.getElementById('header-room').textContent = 'room: ' + roomId;
    document.getElementById('footer-room').textContent = roomId;

    // -----------------------------------------------------------------------
    // Live 3-channel oscilloscope waveform (scrolling SVG traces)
    // -----------------------------------------------------------------------
    const SAMPLES = 164;
    const X_START = 72;
    const X_WIDTH = 1014 - X_START;
    const emitBuf = new Array(SAMPLES).fill(0);
    const pushBuf = new Array(SAMPLES).fill(0);
    const pollBuf = new Array(SAMPLES).fill(0);
    const emitQueue = [];
    const pushQueue = [];
    const pollQueue = [];
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    function pushCarrierBase() {
      return (pushEnabled && openStreamsCount > 0) ? 0.22 : 0;
    }

    function setTicker(text) {
      const el = document.getElementById('scope-last-signal');
      if (el) el.textContent = text;
    }

    function flashLed(kind, targetId) {
      const id = targetId || (kind === 'emit' ? 'led-emit' : (kind === 'push' ? 'led-push' : 'led-poll'));
      const el = document.getElementById(id);
      if (!el) return;
      const cls = kind === 'emit'
        ? 'lit-emit'
        : (kind === 'push' ? 'lit-push' : (kind === 'fault' ? 'lit-fault' : 'lit-poll'));
      el.classList.remove('lit-emit', 'lit-push', 'lit-poll', 'lit-fault');
      void el.offsetWidth;
      el.classList.add(cls);
      setTimeout(() => el.classList.remove(cls), 520);
    }

    function enqueueSamples(queue, samples) {
      queue.push(...samples);
      if (queue.length > SAMPLES) {
        queue.splice(0, queue.length - SAMPLES);
      }
    }

    function stepReducedMotion(emitVal, pushVal, pollVal) {
      emitBuf.shift();
      emitBuf.push(emitVal);
      pushBuf.shift();
      pushBuf.push(pushVal);
      pollBuf.shift();
      pollBuf.push(pollVal);
      renderWaveforms();
    }

    function pushPulse(msg) {
      const kind = typeof msg === 'string' ? msg : (msg && msg.kind);
      const base = pushCarrierBase();
      const evName = (msg && msg.name) ? msg.name : 'event';
      const client = (msg && msg.client) ? msg.client : 'mcp-client';

      if (kind === 'emit') {
        if (reducedMotion) {
          stepReducedMotion(1.0, base, 0);
        } else {
          enqueueSamples(emitQueue, [1, 1, 1, 1, 0]);
        }
        const evId = (msg && msg.event_id) ? msg.event_id + ' · ' : '';
        setTicker('EMIT · ' + evId + evName);
        flashLed('emit');
      } else if (kind === 'stream_open') {
        if (reducedMotion) {
          stepReducedMotion(0, 0.72, 0);
        } else {
          enqueueSamples(pushQueue, [0.72, 0.52, 0.22]);
        }
        setTicker('PUSH OPEN · ' + client + ' -> ' + evName);
        flashLed('push');
      } else if (kind === 'push') {
        if (reducedMotion) {
          stepReducedMotion(0, 1.0, 0);
        } else {
          enqueueSamples(pushQueue, [1.0, 1.0, 1.0, 0.7, base]);
        }
        const n = (msg && msg.returned) || 1;
        setTicker('PUSH · ' + evName + ' -> ' + client + ' (' + n + ' delivered)');
        flashLed('push');
      } else if (kind === 'heartbeat') {
        if (reducedMotion) {
          stepReducedMotion(0, 0.55, 0);
        } else {
          enqueueSamples(pushQueue, [0.55, 0.55, base]);
        }
        const streamNo = (msg && msg.stream) ? 'stream #' + msg.stream : 'push stream';
        setTicker('STREAM HEARTBEAT · ' + streamNo + ' (cursor ' + (msg.cursor ?? '0') + ')');
        flashLed('push');
      } else if (kind === 'stream_drop') {
        if (reducedMotion) {
          stepReducedMotion(0, -0.38, 0);
        } else {
          enqueueSamples(pushQueue, [-0.38, -0.38, 0]);
        }
        setTicker('STREAM DROP · closed ' + (msg.dropped ?? 0) + ' push stream(s)');
        flashLed('fault', 'led-push');
      } else if (kind === 'fault') {
        const channel = msg && msg.channel;
        const reason = (msg && msg.reason) ? msg.reason : (msg && msg.truncated ? 'truncated gap' : 'fault');
        if (channel === 'push' || (msg && msg.reason === 'push_disabled')) {
          if (reducedMotion) {
            stepReducedMotion(0, -0.38, 0);
          } else {
            enqueueSamples(pushQueue, [-0.38, -0.38, 0]);
          }
          setTicker('PUSH FAULT · ' + evName + ' (' + reason + ')');
          flashLed('fault', 'led-push');
        } else if (channel === 'poll') {
          if (reducedMotion) {
            stepReducedMotion(0, base, -0.45);
          } else {
            enqueueSamples(pollQueue, [-0.45, 0.85, -0.45, 0]);
          }
          setTicker('POLL FAULT · ' + evName + ' <- ' + client + ' (' + reason + ')');
          flashLed('fault', 'led-poll');
        } else {
          setTicker('CONTROL · ' + evName + ' (' + reason + ')');
          flashLed('fault', 'led-emit');
        }
      } else if (kind === 'poll') {
        const returned = (msg && msg.returned) || 0;
        const h = returned > 0 ? 1.0 : 0.65;
        if (reducedMotion) {
          stepReducedMotion(0, base, h);
        } else {
          enqueueSamples(pollQueue, [h, h, 0]);
        }
        setTicker(
          'POLL · ' + evName + ' <- ' + client +
          (returned > 0 ? ' (' + returned + ' delivered)' : ' (cursor ' + (msg.cursor ?? '0') + ')')
        );
        flashLed('poll');
      }
    }

    function renderWaveforms() {
      const step = X_WIDTH / (SAMPLES - 1);
      const emitPts = emitBuf.map((v, i) => (X_START + i * step).toFixed(1) + ',' + (44 - v * 28).toFixed(1)).join(' ');
      const pushPts = pushBuf.map((v, i) => (X_START + i * step).toFixed(1) + ',' + (104 - v * 28).toFixed(1)).join(' ');
      const pollPts = pollBuf.map((v, i) => (X_START + i * step).toFixed(1) + ',' + (160 - v * 26).toFixed(1)).join(' ');
      document.getElementById('trace-emit').setAttribute('points', emitPts);
      document.getElementById('trace-push').setAttribute('points', pushPts);
      document.getElementById('trace-poll').setAttribute('points', pollPts);
      document.getElementById('glow-emit').setAttribute('points', emitPts);
      document.getElementById('glow-push').setAttribute('points', pushPts);
      document.getElementById('glow-poll').setAttribute('points', pollPts);
    }

    if (!reducedMotion) {
      setInterval(() => {
        emitBuf.shift();
        emitBuf.push(emitQueue.length ? emitQueue.shift() : 0);
        pushBuf.shift();
        pushBuf.push(pushQueue.length ? pushQueue.shift() : pushCarrierBase());
        pollBuf.shift();
        pollBuf.push(pollQueue.length ? pollQueue.shift() : 0);
        renderWaveforms();
      }, 60);
    }

    // -----------------------------------------------------------------------
    // Connection command bar
    // -----------------------------------------------------------------------
    function getCommandText(mode) {
      if (mode === 'uvx') return 'uvx fast-agent-mcp@latest go --url ' + mcpUrl;
      if (mode === 'go') return 'fast-agent go --url ' + mcpUrl;
      if (mode === 'connect') return '/mcp connect ' + mcpUrl + ' --name playground';
      return mcpUrl;
    }

    function setCmdMode(mode) {
      cmdMode = mode;
      document.querySelectorAll('[data-cmd]').forEach((btn) => {
        btn.setAttribute('aria-selected', btn.dataset.cmd === mode ? 'true' : 'false');
      });
      document.getElementById('cmd-output').textContent = getCommandText(mode);
    }

    function setViewMode(mode) {
      document.querySelectorAll('[data-view]').forEach((btn) => {
        btn.setAttribute('aria-selected', btn.dataset.view === mode ? 'true' : 'false');
      });
      document.getElementById('view-formatted').classList.toggle('hidden', mode !== 'formatted');
      document.getElementById('view-raw').classList.toggle('hidden', mode !== 'raw');
    }

    function toast(msg) {
      const el = document.getElementById('toast');
      el.textContent = msg;
      setTimeout(() => { if (el.textContent === msg) el.textContent = ''; }, 2600);
    }

    async function copyText(text, label) {
      try {
        await navigator.clipboard.writeText(text);
        toast(label || 'Copied to clipboard');
      } catch {
        toast('Select and copy manually');
      }
    }

    function copyCurrentCommand() {
      copyText(getCommandText(cmdMode), 'Command copied');
    }

    function copyPrompt(id) {
      const el = document.getElementById(id);
      if (el) {
        const text = (typeof el.value === 'string' ? el.value : el.textContent).trim();
        copyText(text, 'Prompt copied');
      }
    }

    // -----------------------------------------------------------------------
    // Control plane actions
    // -----------------------------------------------------------------------
    async function post(path, body = {}) {
      const r = await fetch(apiPrefix + path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await r.json();
      await refresh();
      return data;
    }

    function jobId() { return document.getElementById('job').value.trim() || 'job-1'; }
    function targetJobId() { return activeJobId || jobId(); }
    function detail() { return document.getElementById('detail').value; }
    function selectedStage() {
      const checked = document.querySelector('input[name="stage"]:checked');
      return checked ? checked.value : 'running';
    }

    async function emitQuickJob(stage) {
      const target = targetJobId();
      const res = await post('/emit', {
        event_name: 'job.status_changed',
        job_id: target,
        stage,
        detail: stage === 'done' ? 'completed cleanly' : 'in progress',
      });
      toast('Emitted ' + res.event_id + ' (' + target + ': ' + stage + ')');
    }

    async function emitSelectedJob() {
      const stage = selectedStage();
      const res = await post('/emit', {
        event_name: 'job.status_changed',
        job_id: jobId(),
        stage,
        detail: detail(),
      });
      toast('Emitted ' + res.event_id + ' (' + stage + ')');
    }

    async function emitPulse() {
      const note = document.getElementById('hb-note').value;
      const res = await post('/emit', {
        event_name: 'system.pulse',
        filter_key: '*',
        data: { seq: Date.now(), note },
      });
      toast('Emitted ' + res.event_id + ' (system.pulse)');
    }

    async function armGap() {
      const target = targetJobId();
      await post('/emit-gap', { event_name: 'job.status_changed', job_id: target });
      toast('Armed truncated gap for ' + target);
    }

    async function armTerm() {
      const target = targetJobId();
      await post('/terminate', { event_name: 'job.status_changed', job_id: target });
      toast('Revoked subscription for ' + target);
    }

    async function unTerm() {
      const target = targetJobId();
      await post('/unterminate', { event_name: 'job.status_changed', job_id: target });
      toast('Restored subscription for ' + target);
    }

    async function setPollMs() {
      const ms = parseInt(document.getElementById('poll-ms').value, 10);
      const res = await post('/config', { poll_interval_ms: ms });
      toast('nextPollMs set to ' + res.poll_interval_ms + ' ms');
    }

    function deliveryModesLabel(pushOn, pollOn) {
      if (pushOn && pollOn) return 'poll + push';
      if (pollOn) return 'poll only';
      if (pushOn) return 'push only';
      return 'none (-32026)';
    }

    async function togglePush() {
      const next = !pushEnabled;
      const res = await post('/config', { push_enabled: next });
      const modes = deliveryModesLabel(res.push_enabled !== false, res.poll_enabled !== false);
      toast((res.push_enabled ? 'Push delivery enabled' : 'Push delivery disabled') + ' (' + modes + ')');
    }

    async function togglePoll() {
      const next = !pollEnabled;
      const res = await post('/config', { poll_enabled: next });
      const modes = deliveryModesLabel(res.push_enabled !== false, res.poll_enabled !== false);
      toast((res.poll_enabled ? 'Poll delivery enabled' : 'Poll delivery disabled') + ' (' + modes + ')');
    }

    async function setHeartbeatMs() {
      const ms = parseInt(document.getElementById('heartbeat-ms').value, 10);
      const res = await post('/config', { heartbeat_ms: ms });
      toast('heartbeatMs set to ' + res.heartbeat_ms + ' ms');
    }

    async function dropPushStreams(streamId) {
      const body = streamId !== undefined ? { stream: streamId } : {};
      const res = await post('/drop-streams', body);
      if (streamId !== undefined) {
        toast(res.dropped ? 'Dropped push stream #' + streamId : 'Stream #' + streamId + ' already closed');
      } else {
        toast('Dropped ' + res.dropped + ' open push stream' + (res.dropped === 1 ? '' : 's'));
      }
    }

    async function resetAll() {
      await post('/reset');
      toast('Room streams and delivery logs cleared');
    }

    // -----------------------------------------------------------------------
    // Contextual prompt button activation & activity rendering
    // -----------------------------------------------------------------------
    function setTriggerActive(id, active, activeClass = 'btn-primary') {
      const btn = document.getElementById(id);
      if (!btn) return;
      btn.className = active ? activeClass : 'btn-waiting';
    }

    function formatArgs(args) {
      if (!args || typeof args !== 'object') return '{}';
      const entries = Object.entries(args);
      if (!entries.length) return '{}';
      return entries.map(([k, v]) => k + '=' + String(v)).join(', ');
    }

    function syncPushControls(data) {
      pushEnabled = data.push_enabled !== false;
      pollEnabled = data.poll_enabled !== false;
      const openStreams = data.open_streams || [];
      const activePolls = data.active_polls || [];
      openStreamsCount = openStreams.length;
      activePollsCount = activePolls.length;

      const scopeUnit = document.getElementById('scope-unit');
      if (scopeUnit) {
        scopeUnit.classList.toggle('push-disabled', !pushEnabled);
        scopeUnit.classList.toggle('poll-disabled', !pollEnabled);
      }

      const ledPush = document.getElementById('led-push');
      const ledPushLabel = document.getElementById('led-push-label');
      if (ledPush) ledPush.classList.toggle('carrier-on', pushEnabled && openStreamsCount > 0);
      if (ledPushLabel) ledPushLabel.textContent = pushEnabled ? 'Push' : 'Push off';

      const ledPoll = document.getElementById('led-poll');
      const ledPollLabel = document.getElementById('led-poll-label');
      if (ledPoll) ledPoll.classList.toggle('poller-on', pollEnabled && activePollsCount > 0);
      if (ledPollLabel) ledPollLabel.textContent = pollEnabled ? 'Poll' : 'Poll off';

      const toggleBtn = document.getElementById('push-toggle-btn');
      if (toggleBtn) toggleBtn.setAttribute('aria-pressed', pushEnabled ? 'true' : 'false');

      const pollToggleBtn = document.getElementById('poll-toggle-btn');
      if (pollToggleBtn) pollToggleBtn.setAttribute('aria-pressed', pollEnabled ? 'true' : 'false');

      const modesPill = document.getElementById('delivery-modes-pill');
      if (modesPill) {
        modesPill.textContent = 'events/list: ' + deliveryModesLabel(pushEnabled, pollEnabled);
        modesPill.className = 'status-pill ' + ((pushEnabled || pollEnabled) ? 'pill-on' : 'pill-off');
      }

      const controlsGroup = document.getElementById('push-controls-group');
      if (controlsGroup) controlsGroup.classList.toggle('is-disabled', !pushEnabled);

      const hbInput = document.getElementById('heartbeat-ms');
      if (hbInput) {
        hbInput.disabled = !pushEnabled;
        if (document.activeElement !== hbInput && data.heartbeat_ms !== undefined) {
          hbInput.value = String(data.heartbeat_ms);
        }
      }
      const hbBtn = document.getElementById('heartbeat-apply-btn');
      if (hbBtn) hbBtn.disabled = !pushEnabled;
      const dropBtn = document.getElementById('drop-streams-btn');
      if (dropBtn) dropBtn.disabled = !pushEnabled;

      const pollControlsGroup = document.getElementById('poll-controls-group');
      if (pollControlsGroup) pollControlsGroup.classList.toggle('is-disabled', !pollEnabled);

      const pollInput = document.getElementById('poll-ms');
      if (pollInput) {
        pollInput.disabled = !pollEnabled;
        if (document.activeElement !== pollInput && data.poll_interval_ms !== undefined) {
          pollInput.value = String(data.poll_interval_ms);
        }
      }
      const pollBtn = document.getElementById('poll-apply-btn');
      if (pollBtn) pollBtn.disabled = !pollEnabled;

      const metricPush = document.getElementById('metric-push');
      if (metricPush) {
        if (!pushEnabled) {
          metricPush.textContent = 'OFF';
          metricPush.classList.add('is-muted');
          metricPush.title = 'Push delivery is disabled in this room';
        } else {
          metricPush.classList.remove('is-muted');
          const delivered = data.push_delivered_count || 0;
          metricPush.innerHTML = escapeHtml(openStreamsCount + ' live') +
            (delivered > 0 ? '<span class="readout-sub">(' + escapeHtml(delivered) + ' ev)</span>' : '');
          metricPush.title = openStreamsCount + ' open push stream(s), ' + delivered + ' event(s) delivered via push';
        }
      }

      const metricPolls = document.getElementById('metric-polls');
      if (metricPolls) {
        if (!pollEnabled) {
          metricPolls.textContent = 'OFF';
          metricPolls.classList.add('is-muted');
          metricPolls.title = 'Poll delivery is disabled in this room';
        } else {
          metricPolls.classList.remove('is-muted');
          const polls = data.poll_count || 0;
          const pollDelivered = data.poll_delivered_count || 0;
          metricPolls.innerHTML = escapeHtml(String(polls)) +
            (pollDelivered > 0 ? '<span class="readout-sub">(' + escapeHtml(pollDelivered) + ' ev)</span>' : '');
          metricPolls.title = polls + ' poll request(s), ' + pollDelivered + ' event(s) delivered via poll';
        }
      }

      const metricInterval = document.getElementById('metric-interval');
      if (metricInterval) {
        const hbPart = pushEnabled ? 'heartbeat ' + String(data.heartbeat_ms) + 'ms' : 'push off';
        const pollPart = pollEnabled ? 'poll ' + String(data.poll_interval_ms) + 'ms' : 'poll off';
        metricInterval.textContent = hbPart + ' · ' + pollPart;
      }
    }

    function updateSubscriptionStates(data) {
      const list = data.active_streams || [];
      const openStreams = data.open_streams || [];
      const activePolls = data.active_polls || [];
      const pushKeys = new Set(openStreams.map((s) => s.key));
      const pollKeys = new Set(activePolls.map((p) => p.key));
      for (const k of list) {
        if (!pushKeys.has(k)) pollKeys.add(k);
      }

      const hbPush = pushKeys.has('system.pulse:*');
      const hbPoll = pollKeys.has('system.pulse:*');
      const hbActive = hbPush || hbPoll || list.some((s) => s.startsWith('system.pulse:'));
      const jobStream = openStreams.map((s) => s.key).find((s) => s.startsWith('job.status_changed:'))
        || activePolls.map((p) => p.key).find((s) => s.startsWith('job.status_changed:'))
        || list.find((s) => s.startsWith('job.status_changed:'));
      const jobActive = Boolean(jobStream);
      const jobPush = Boolean(jobStream && pushKeys.has(jobStream));
      activeJobId = jobStream ? jobStream.slice('job.status_changed:'.length) : null;

      setTriggerActive('trigger-hb', hbActive, 'btn-primary');
      setTriggerActive('trigger-hb-passive', hbActive, 'btn-primary');
      setTriggerActive('trigger-job-run', jobActive, 'btn-primary');
      setTriggerActive('trigger-job-done', jobActive, 'btn-primary');
      setTriggerActive('trigger-gap', jobActive, 'btn-primary');
      setTriggerActive('trigger-revoke', jobActive, 'btn-danger');

      document.getElementById('hint-hb').textContent = hbPush && hbPoll
        ? 'Subscribed via push and poll to system.pulse. Click Send pulse to trigger both.'
        : (hbPush
          ? 'Client subscribed via push to system.pulse. Click Send pulse to wake the agent immediately.'
          : (hbActive
            ? 'Client is polling system.pulse. Click Send pulse to wake the agent on the next poll.'
            : 'Waiting for a system.pulse subscription, or click Send pulse anytime. Edit the prompt to subscribe once if you want it to stop after the first event.'));
      document.getElementById('hint-job').textContent = jobPush
        ? 'Client subscribed via push to job.status_changed (' + activeJobId + '). Emit running or done.'
        : (jobActive
          ? 'Client is polling job.status_changed (' + activeJobId + '). Emit running or done.'
          : 'Waiting for a job.status_changed subscription, then emit running and done.');

      const statusEl = document.getElementById('scope-status');
      if (openStreams.length && pollKeys.size) {
        statusEl.textContent = 'Push (' + openStreams.length + ') + Poll (' + (activePolls.length || pollKeys.size) + '): ' + list.join(', ');
      } else if (openStreams.length) {
        const label = openStreams.length === 1 ? '1 stream' : openStreams.length + ' streams';
        statusEl.textContent = 'Push active (' + label + '): ' + Array.from(pushKeys).join(', ');
      } else if (pollKeys.size) {
        const label = activePolls.length === 1 ? '1 poller' : (activePolls.length || pollKeys.size) + ' pollers';
        statusEl.textContent = 'Polling (' + label + '): ' + Array.from(pollKeys).join(', ');
      } else if (!pushEnabled && !pollEnabled) {
        statusEl.textContent = 'Push and poll disabled — events/list advertises no delivery modes (-32026)';
      } else if (!pushEnabled) {
        statusEl.textContent = 'Push disabled — events/list advertises poll only';
      } else if (!pollEnabled) {
        statusEl.textContent = 'Poll disabled — events/list advertises push only';
      } else {
        statusEl.textContent = 'Waiting for an MCP client to subscribe via push or poll';
      }
    }

    function shortTime(iso) {
      if (!iso) return '';
      const d = new Date(iso);
      return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString([], { hour12: false });
    }

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');
    }

    function renderSubscribers(data) {
      const badge = document.getElementById('push-clients-badge');
      const listEl = document.getElementById('push-clients-list');
      const openStreams = data.open_streams || [];
      const activePolls = data.active_polls || [];
      const totalActive = openStreams.length + activePolls.length;

      if (badge) {
        const parts = [];
        if (openStreams.length) parts.push(openStreams.length + ' push');
        if (activePolls.length) parts.push(activePolls.length + ' poll');
        badge.textContent = totalActive ? parts.join(' · ') : '0 active';
        badge.className = 'status-pill ' + (totalActive > 0 ? 'pill-on' : 'pill-off');
      }

      if (!totalActive) {
        if (!pushEnabled && !pollEnabled) {
          listEl.innerHTML = '<p class="empty-state">Both push and poll delivery are disabled in this room — enable at least one mode above so clients can subscribe.</p>';
        } else if (!pushEnabled) {
          listEl.innerHTML = '<p class="empty-state">Push delivery is disabled — new subscriptions automatically use events/poll and will appear here as active pollers.</p>';
        } else if (!pollEnabled) {
          listEl.innerHTML = '<p class="empty-state">Poll delivery is disabled — new subscriptions use events/stream (push only) and will appear here as open push streams.</p>';
        } else {
          listEl.innerHTML = '<p class="empty-state">No active subscribers yet. Connect fast-agent and subscribe to system.pulse or job.status_changed.</p>';
        }
        return;
      }

      const pushRows = openStreams.map((s) => {
        const argsStr = formatArgs(s.arguments);
        const hb = s.heartbeat_ms !== undefined ? s.heartbeat_ms : data.heartbeat_ms;
        return (
          '<div class="roster-row">' +
            '<div class="roster-main">' +
              '<div class="roster-title">' +
                '<span class="live-dot" aria-hidden="true"></span>' +
                '<span class="mode-badge mode-push">PUSH</span>' +
                '<span>' + escapeHtml(s.client || 'mcp-client') + '</span>' +
                '<span class="stream-tag">#' + escapeHtml(s.stream) + '</span>' +
                '<span class="stream-tag">' + escapeHtml(s.name) + ' (' + escapeHtml(argsStr) + ')</span>' +
              '</div>' +
              '<div class="roster-meta">' +
                'cursor ' + escapeHtml(s.cursor) +
                ' · delivered ' + escapeHtml(s.delivered || 0) +
                ' · heartbeat ' + escapeHtml(hb) + 'ms' +
                ' · since ' + escapeHtml(shortTime(s.opened_at)) +
              '</div>' +
            '</div>' +
            '<button type="button" class="btn-secondary btn-compact" onclick="dropPushStreams(' + Number(s.stream) + ')">Drop</button>' +
          '</div>'
        );
      });

      const pollRows = activePolls.map((p) => {
        const argsStr = formatArgs(p.arguments);
        const idle = typeof p.idle_seconds === 'number' ? p.idle_seconds.toFixed(1) + 's ago' : shortTime(p.last_polled_at);
        return (
          '<div class="roster-row">' +
            '<div class="roster-main">' +
              '<div class="roster-title">' +
                '<span class="live-dot dot-poll" aria-hidden="true"></span>' +
                '<span class="mode-badge mode-poll">POLL</span>' +
                '<span>' + escapeHtml(p.client || 'mcp-client') + '</span>' +
                '<span class="stream-tag">' + escapeHtml(p.name) + ' (' + escapeHtml(argsStr) + ')</span>' +
              '</div>' +
              '<div class="roster-meta">' +
                'cursor ' + escapeHtml(p.cursor) +
                ' · delivered ' + escapeHtml(p.delivered || 0) +
                ' · polls ' + escapeHtml(p.polls || 1) +
                ' · last poll ' + escapeHtml(idle) +
              '</div>' +
            '</div>' +
          '</div>'
        );
      });

      listEl.innerHTML = pushRows.concat(pollRows).join('');
    }

    function renderFormatted(data) {
      const limit = data.activity_limit || 10;
      const badgeEl = document.getElementById('activity-window-badge');
      if (badgeEl) badgeEl.textContent = 'Last ' + limit;

      const evContainer = document.getElementById('events-list');
      const events = (data.recent_events || []).slice(-limit).reverse();
      const totalEvents = data.event_count || events.length;
      const evNote = document.getElementById('events-window-note');
      if (evNote) {
        evNote.textContent = totalEvents > limit
          ? 'last ' + events.length + ' of ' + totalEvents
          : totalEvents + ' emitted';
      }
      if (!events.length) {
        evContainer.innerHTML = '<p class="empty-state">No events emitted in this room yet.</p>';
      } else {
        evContainer.innerHTML = events.map((ev) => {
          const payload = JSON.stringify(ev.data || {});
          return (
            '<div class="log-item">' +
              '<div class="log-meta">' +
                '<span>' + escapeHtml(ev.event_id) + ' ' + escapeHtml(ev.name) + ' (' + escapeHtml(ev.filter_key) + ')</span>' +
                '<span class="log-time">' + escapeHtml(shortTime(ev.timestamp)) + '</span>' +
              '</div>' +
              '<div class="log-detail">' + escapeHtml(payload) + '</div>' +
            '</div>'
          );
        }).join('');
      }

      const pollContainer = document.getElementById('polls-list');
      const deliveries = (data.recent_deliveries || data.recent_polls || []).slice(-limit).reverse();
      const totalDeliveries = data.delivery_count || deliveries.length;
      const delNote = document.getElementById('deliveries-window-note');
      if (delNote) {
        delNote.textContent = totalDeliveries > deliveries.length
          ? 'last ' + deliveries.length + ' of ' + totalDeliveries + ' frames'
          : deliveries.length + (deliveries.length === 1 ? ' entry' : ' entries');
      }
      if (!deliveries.length) {
        pollContainer.innerHTML = '<p class="empty-state">Waiting for push deliveries or events/poll calls.</p>';
      } else {
        pollContainer.innerHTML = deliveries.map((p) => {
          const mode = p.mode || 'poll';
          const badgeClass = mode === 'push' ? 'mode-push' : (mode === 'stream' ? 'mode-stream' : 'mode-poll');
          const badge = '<span class="mode-badge ' + badgeClass + '">' + escapeHtml(mode.toUpperCase()) + '</span>';
          const clientPart = p.client ? ' · ' + escapeHtml(p.client) : '';
          let summary = '';
          if (p.error) {
            summary = '<span class="status-warn">' + escapeHtml(p.error) + '</span>';
          } else if (mode === 'stream') {
            const note = p.note || 'stream lifecycle';
            const cOut = p.cursor_out === null || p.cursor_out === undefined ? 'none' : p.cursor_out;
            summary = escapeHtml(note) + ' (cursor ' + escapeHtml(cOut) + ')';
          } else {
            const flags = [];
            if (p.returned > 0) flags.push('<span class="status-ok">delivered ' + escapeHtml(p.returned) + '</span>');
            if ((p.polls || 0) > 1) flags.push('idle ×' + escapeHtml(p.polls));
            if (p.truncated) flags.push('<span class="status-warn">truncated</span>');
            if (p.has_more) flags.push('<span class="status-warn">hasMore</span>');
            const cIn = p.cursor_in === null || p.cursor_in === undefined ? 'none' : p.cursor_in;
            summary = 'cursor ' + escapeHtml(cIn) + ' -> ' + escapeHtml(p.cursor_out) + (flags.length ? '  ' + flags.join('  ') : '');
          }
          return (
            '<div class="log-item">' +
              '<div class="log-meta">' +
                '<span>' + badge + escapeHtml(p.name) + clientPart + '</span>' +
                '<span class="log-time">' + escapeHtml(shortTime(p.at)) + '</span>' +
              '</div>' +
              '<div class="log-detail">' + summary + '</div>' +
            '</div>'
          );
        }).join('');
      }
    }

    async function refresh() {
      try {
        const r = await fetch(apiPrefix + '/stats');
        const data = await r.json();

        document.getElementById('metric-events').textContent = String(data.event_count || 0);

        const tickerEl = document.getElementById('scope-last-signal');
        if (tickerEl && tickerEl.textContent === 'IDLE · awaiting room traffic') {
          const latestDel = (data.recent_deliveries || []).slice(-1)[0];
          const latestEv = (data.recent_events || []).slice(-1)[0];
          if (latestDel) {
            const m = String(latestDel.mode || 'poll').toUpperCase();
            tickerEl.textContent = m + ' · ' + latestDel.name + (latestDel.client ? ' · ' + latestDel.client : '');
          } else if (latestEv) {
            tickerEl.textContent = 'EMIT · ' + latestEv.event_id + ' · ' + latestEv.name;
          }
        }

        syncPushControls(data);
        updateSubscriptionStates(data);
        renderSubscribers(data);
        renderFormatted(data);

        document.getElementById('events-raw').textContent = JSON.stringify({
          room_id: data.room_id,
          activity_limit: data.activity_limit,
          push_enabled: data.push_enabled,
          poll_enabled: data.poll_enabled,
          heartbeat_ms: data.heartbeat_ms,
          poll_interval_ms: data.poll_interval_ms,
          active_streams: data.active_streams,
          streams: data.streams,
          pending_gaps: data.pending_gaps,
          forbidden: data.forbidden,
          recent_events: data.recent_events,
        }, null, 2);
        document.getElementById('polls-raw').textContent = JSON.stringify({
          push_delivered_count: data.push_delivered_count,
          poll_delivered_count: data.poll_delivered_count,
          open_streams: data.open_streams,
          active_polls: data.active_polls,
          recent_deliveries: data.recent_deliveries,
          poll_count: data.poll_count,
          recent_polls: data.recent_polls,
        }, null, 2);
      } catch (err) {
        document.getElementById('polls-raw').textContent = String(err);
      }
    }

    function connectStream() {
      if (typeof EventSource === 'undefined') return;
      const es = new EventSource(apiPrefix + '/stream');
      es.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (
            msg.kind === 'emit' ||
            msg.kind === 'stream_open' ||
            msg.kind === 'push' ||
            msg.kind === 'heartbeat' ||
            msg.kind === 'poll' ||
            msg.kind === 'stream_drop' ||
            msg.kind === 'fault'
          ) {
            pushPulse(msg);
            if (msg.kind !== 'heartbeat') {
              refresh();
            }
          } else if (msg.kind === 'state') {
            refresh();
          }
        } catch {
          refresh();
        }
      };
    }

    setCmdMode('uvx');
    setInterval(refresh, 4000);
    refresh();
    window.addEventListener('load', () => setTimeout(connectStream, 150));
  </script>
</body>
</html>
"""


def _render_dashboard(room_id: str) -> HTMLResponse:
    return HTMLResponse(DASHBOARD_HTML.replace("__ROOM_ID__", room_id))


async def http_root(request: Request) -> RedirectResponse:
    del request
    room_id = registry.new_room_id()
    registry.get_or_create(room_id)
    return RedirectResponse(
        url=f"/r/{room_id}",
        status_code=302,
        headers={"Cache-Control": "no-store"},
    )


async def http_room_index(request: Request) -> Response:
    raw_room = str(request.path_params["room_id"])
    valid = registry.validate_room_id(raw_room)
    if valid is None:
        return RedirectResponse(
            url=f"/r/{registry.new_room_id()}",
            status_code=302,
            headers={"Cache-Control": "no-store"},
        )
    registry.get_or_create(valid)
    return _render_dashboard(valid)


# Disable localhost-only Host header checks so the server works behind reverse
# proxies such as Hugging Face Spaces (*.hf.space).
mcp_app = mcp.streamable_http_app(
    streamable_http_path="/mcp",
    stateless_http=True,
    host="0.0.0.0",
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@contextlib.asynccontextmanager
async def lifespan(starlette_app: Starlette):
    del starlette_app
    async with mcp.session_manager.run():
        yield


starlette_app = Starlette(
    lifespan=lifespan,
    routes=[
        Route("/", http_root, methods=["GET"]),
        Route("/new", http_root, methods=["GET"]),
        Route("/r/{room_id}", http_room_index, methods=["GET"]),
        Route("/health", http_health, methods=["GET"]),
        Route("/static/hf-logo.svg", http_static_hf_logo, methods=["GET"]),
        # Room-scoped control plane
        Route("/r/{room_id}/emit", http_emit, methods=["POST"]),
        Route("/r/{room_id}/emit-gap", http_gap, methods=["POST"]),
        Route("/r/{room_id}/terminate", http_terminate, methods=["POST"]),
        Route("/r/{room_id}/unterminate", http_unterminate, methods=["POST"]),
        Route("/r/{room_id}/config", http_config, methods=["POST"]),
        Route("/r/{room_id}/drop-streams", http_drop_streams, methods=["POST"]),
        Route("/r/{room_id}/reset", http_reset, methods=["POST"]),
        Route("/r/{room_id}/stats", http_stats, methods=["GET"]),
        Route("/r/{room_id}/stream", http_stream, methods=["GET"]),
        # Public fallback control plane (backwards compatible)
        Route("/emit", http_emit, methods=["POST"]),
        Route("/emit-gap", http_gap, methods=["POST"]),
        Route("/terminate", http_terminate, methods=["POST"]),
        Route("/unterminate", http_unterminate, methods=["POST"]),
        Route("/config", http_config, methods=["POST"]),
        Route("/drop-streams", http_drop_streams, methods=["POST"]),
        Route("/reset", http_reset, methods=["POST"]),
        Route("/stats", http_stats, methods=["GET"]),
        Route("/stream", http_stream, methods=["GET"]),
        *mcp_app.routes,
    ],
)


class RoomScopeMiddleware:
    """Bind per-room PlaygroundState via ContextVar for /r/<room_id>/mcp."""

    def __init__(self, inner: ASGIApp) -> None:
        self._inner = inner

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._inner(scope, receive, send)
            return

        path: str = scope.get("path", "")
        match = ROOM_MCP_PATH_RE.match(path)
        if match is not None:
            valid = registry.validate_room_id(match.group(1))
            if valid is None:
                response = _invalid_room_response()
                await response(scope, receive, send)
                return
            room_state = registry.get_or_create(valid)
            token = current_room_var.set(room_state)
            rewritten = dict(scope)
            rewritten["path"] = "/mcp"
            if "raw_path" in rewritten:
                rewritten["raw_path"] = b"/mcp"
            try:
                await self._inner(rewritten, receive, send)
            finally:
                current_room_var.reset(token)
            return

        if path in ("/mcp", "/mcp/"):
            token = current_room_var.set(registry.get_or_create(PUBLIC_ROOM_ID))
            try:
                await self._inner(scope, receive, send)
            finally:
                current_room_var.reset(token)
            return

        await self._inner(scope, receive, send)


app: ASGIApp = RoomScopeMiddleware(starlette_app)


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP Events (SEP-3415) Playground Server")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
