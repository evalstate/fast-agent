from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from functools import partial
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal, cast

from mcp_types import (
    JSONRPCError,
    JSONRPCMessage,
    JSONRPCNotification,
    JSONRPCRequest,
    JSONRPCResponse,
    RequestId,
)
from pydantic import BaseModel, ConfigDict

from fast_agent.utils.text import strip_casefold

if TYPE_CHECKING:
    from collections.abc import Callable

ChannelName = Literal["post-json", "post-sse", "listen", "get", "resumption", "stdio"]
EventType = Literal[
    "message",
    "connect",
    "disconnect",
    "keepalive",
    "error",
    "unsupported",
]
PostChannelName = Literal["post-json", "post-sse"]
PostMode = Literal["json", "sse"]
POST_CHANNEL_MODE_BY_NAME: dict[PostChannelName, PostMode] = {
    "post-json": "json",
    "post-sse": "sse",
}
POST_CHANNEL_NAME_BY_MODE: dict[PostMode, PostChannelName] = {
    mode: channel for channel, mode in POST_CHANNEL_MODE_BY_NAME.items()
}
POST_CHANNEL_NAMES: tuple[PostChannelName, ...] = tuple(POST_CHANNEL_MODE_BY_NAME)
TRACKED_CHANNEL_NAMES: tuple[ChannelName, ...] = (
    *POST_CHANNEL_NAMES,
    "listen",
    "get",
    "resumption",
    "stdio",
)


class ActivityState(StrEnum):
    ERROR = "error"
    DISABLED = "disabled"
    REQUEST = "request"
    RESPONSE = "response"
    NOTIFICATION = "notification"
    PING = "ping"
    NONE = "none"


@dataclass(slots=True)
class ChannelEvent:
    """Event emitted by the tracking transport indicating channel activity."""

    channel: ChannelName
    event_type: EventType
    message: JSONRPCMessage | None = None
    raw_event: str | None = None
    detail: str | None = None
    status_code: int | None = None


@dataclass
class MessageCounts:
    request: int = 0
    notification: int = 0
    response: int = 0

    def increment(self, classification: ActivityState) -> None:
        if classification is ActivityState.REQUEST:
            self.request += 1
        elif classification is ActivityState.NOTIFICATION:
            self.notification += 1
        elif classification is ActivityState.RESPONSE:
            self.response += 1


@dataclass
class _ChannelState:
    """Mutable activity state for one channel (or one POST sub-mode)."""

    count: int = 0
    counts: MessageCounts = field(default_factory=MessageCounts)
    connected: bool = False
    had_connection: bool = False
    unsupported: bool = False
    connect_at: datetime | None = None
    disconnect_at: datetime | None = None
    last_summary: str | None = None
    last_at: datetime | None = None
    last_event: str | None = None
    last_event_at: datetime | None = None
    last_error: str | None = None
    last_status_code: int | None = None
    ping_count: int = 0
    last_ping_at: datetime | None = None

    @property
    def has_activity(self) -> bool:
        return not self.unsupported and bool(
            self.count or self.ping_count or self.connected or self.disconnect_at or self.last_error
        )

    def mark(self, event: str, now: datetime) -> None:
        self.last_event = event
        self.last_event_at = now

    def message(self, summary: str, now: datetime) -> None:
        self.last_summary = summary
        self.last_at = now

    def connect(self, now: datetime, status_code: int | None) -> None:
        self.connected = True
        self.had_connection = True
        self.connect_at = now
        self.mark("connect", now)
        self.last_error = None
        self.last_status_code = status_code

    def disconnect(self, now: datetime) -> None:
        self.connected = False
        self.disconnect_at = now
        self.mark("disconnect", now)

    def error(self, detail: str | None, now: datetime, status_code: int | None = None) -> None:
        self.last_error = detail
        self.last_status_code = status_code
        self.mark("error", now)

    def state(self, *, disabled_on_405: bool = False) -> str:
        if self.connected:
            return "open"
        if self.last_error is not None:
            return "disabled" if disabled_on_405 and self.last_status_code == 405 else "error"
        if self.had_connection:
            return "off"
        return "idle"


def _summarise_message(message: JSONRPCMessage) -> str:
    if isinstance(message, JSONRPCRequest):
        method = message.method or ""
        return f"request {method}"
    if isinstance(message, JSONRPCNotification):
        method = message.method or ""
        return f"notify {method}"
    if isinstance(message, JSONRPCResponse):
        return "response"
    if isinstance(message, JSONRPCError):
        code = message.error.code
        return f"error {code}" if code is not None else "error"
    return "message"


def _summarise_classified_message(
    classification: ActivityState,
    message: JSONRPCMessage,
) -> str:
    if classification is ActivityState.PING:
        return "ping"
    return _summarise_message(message)


class ChannelSnapshot(BaseModel):
    """Snapshot of aggregated activity for a single transport channel."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    message_count: int = 0
    mode: str | None = None
    mode_counts: dict[str, int] | None = None
    last_message_summary: str | None = None
    last_message_at: datetime | None = None
    connected: bool | None = None
    state: str | None = None
    last_event: str | None = None
    last_event_at: datetime | None = None
    ping_count: int | None = None
    ping_last_at: datetime | None = None
    last_error: str | None = None
    connect_at: datetime | None = None
    disconnect_at: datetime | None = None
    last_status_code: int | None = None
    request_count: int = 0
    response_count: int = 0
    notification_count: int = 0
    activity_buckets: list[str] | None = None
    activity_bucket_seconds: int | None = None
    activity_bucket_count: int | None = None


class DiscoverySnapshot(BaseModel):
    """Outcome of the modern discovery probe and any legacy fallback."""

    state: Literal["pending", "modern", "legacy-fallback", "failed"]
    status_code: int | None = None
    detail: str | None = None


class TransportSnapshot(BaseModel):
    """Collection of channel snapshots for a transport."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    discovery: DiscoverySnapshot | None = None
    post: ChannelSnapshot | None = None
    post_json: ChannelSnapshot | None = None
    post_sse: ChannelSnapshot | None = None
    listen: ChannelSnapshot | None = None
    get: ChannelSnapshot | None = None
    resumption: ChannelSnapshot | None = None
    stdio: ChannelSnapshot | None = None
    activity_bucket_seconds: int | None = None
    activity_bucket_count: int | None = None


class TransportChannelMetrics:
    """Aggregates low-level channel events into user-visible metrics."""

    def __init__(
        self,
        bucket_seconds: int | None = None,
        bucket_count: int | None = None,
    ) -> None:
        self._lock = Lock()

        self._post = _ChannelState()
        self._post_modes: set[str] = set()
        self._post_mode_stats: dict[PostMode, _ChannelState] = {
            "json": _ChannelState(),
            "sse": _ChannelState(),
        }
        self._listen = _ChannelState()
        self._get = _ChannelState()
        self._resumption = _ChannelState()
        self._stdio = _ChannelState()
        self._channel_event_handlers: dict[
            ChannelName,
            Callable[[ChannelEvent, datetime], None],
        ] = {
            "post-json": self._handle_post_event,
            "post-sse": self._handle_post_event,
            "listen": self._handle_listen_event,
            "get": self._handle_get_event,
            "resumption": self._handle_resumption_event,
            "stdio": self._handle_stdio_event,
        }

        self._response_channel_by_id: OrderedDict[RequestId, ChannelName] = OrderedDict()
        self._ping_request_ids: set[RequestId] = set()
        self._discovery_state: Literal["pending", "modern", "legacy-fallback", "failed"] | None = (
            None
        )
        self._discovery_status_code: int | None = None
        self._discovery_detail: str | None = None

        self._init_history(bucket_seconds, bucket_count)

    def _init_history(self, bucket_seconds: int | None, bucket_count: int | None) -> None:
        try:
            seconds = 30 if bucket_seconds is None else int(bucket_seconds)
        except (TypeError, ValueError):
            seconds = 30
        if seconds <= 0:
            seconds = 30

        try:
            count = 20 if bucket_count is None else int(bucket_count)
        except (TypeError, ValueError):
            count = 20
        if count <= 0:
            count = 20

        self._history_bucket_seconds = seconds
        self._history_bucket_count = count
        self._history_priority = {
            ActivityState.ERROR: 5,
            ActivityState.DISABLED: 4,
            ActivityState.REQUEST: 4,
            ActivityState.RESPONSE: 3,
            ActivityState.NOTIFICATION: 2,
            ActivityState.PING: 2,
            ActivityState.NONE: 1,
        }
        self._history: dict[ChannelName, deque[tuple[int, ActivityState]]] = {
            channel: deque(maxlen=self._history_bucket_count) for channel in TRACKED_CHANNEL_NAMES
        }

    def record_event(self, event: ChannelEvent) -> None:
        now = datetime.now(timezone.utc)
        with self._lock:
            self._channel_event_handlers[event.channel](event, now)

    def register_ping_request(self, request_id: RequestId) -> None:
        with self._lock:
            self._ping_request_ids.add(request_id)

    def record_discovery_response(self, status_code: int) -> None:
        with self._lock:
            self._discovery_status_code = status_code
            self._discovery_detail = f"HTTP {status_code}"
            self._discovery_state = "failed" if status_code >= 400 else "pending"

    def resolve_negotiation(self, *, protocol_mode: str, protocol_era: str) -> None:
        with self._lock:
            if protocol_era == "modern":
                self._discovery_state = "modern"
            elif protocol_mode == "auto" and self._discovery_state is not None:
                self._discovery_state = "legacy-fallback"

    def _handle_post_event(self, event: ChannelEvent, now: datetime) -> None:
        mode = POST_CHANNEL_MODE_BY_NAME[cast("PostChannelName", event.channel)]
        states = (self._post, self._post_mode_stats[mode])
        if event.event_type == "message" and event.message is not None:
            self._post_modes.add(mode)
            classification = self._classify_exchange(event.message)
            summary = _summarise_classified_message(classification, event.message)
            for state in states:
                state.count += 1
                state.counts.increment(classification)
                state.message(summary, now)
            self._record_response_channel(event)
            if classification is not ActivityState.PING:
                self._record_history(event.channel, classification, now)
        elif event.event_type == "error":
            for state in states:
                state.error(event.detail, now)
            self._record_history(event.channel, ActivityState.ERROR, now)

    def _handle_get_event(self, event: ChannelEvent, now: datetime) -> None:
        channel = self._get
        if event.event_type == "connect":
            channel.connect(now, event.status_code)
        elif event.event_type == "disconnect":
            channel.disconnect(now)
        elif event.event_type == "keepalive":
            self._register_ping(now)
            channel.mark(event.raw_event or "keepalive", now)
            self._record_history("get", ActivityState.PING, now)
        elif event.event_type == "message" and event.message is not None:
            channel.count += 1
            classification = self._classify_exchange(event.message)
            if classification is ActivityState.PING:
                self._register_ping(now)
            else:
                channel.counts.increment(classification)
            channel.message(_summarise_classified_message(classification, event.message), now)
            channel.mark("ping" if classification is ActivityState.PING else "message", now)
            self._record_response_channel(event)
            self._record_history("get", classification, now)
        elif event.event_type == "error":
            channel.error(event.detail, now, event.status_code)
            # Record 405 as "disabled" in timeline, not "error"
            timeline_state = (
                ActivityState.DISABLED if event.status_code == 405 else ActivityState.ERROR
            )
            self._record_history("get", timeline_state, now)

    def _handle_listen_event(self, event: ChannelEvent, now: datetime) -> None:
        channel = self._listen
        if event.event_type == "message":
            channel.unsupported = False
            channel.count += 1
            if event.message is None:
                channel.counts.notification += 1
                summary = event.detail or "subscription event"
                classification = ActivityState.NOTIFICATION
            else:
                classification = self._classify_message(event.message)
                channel.counts.increment(classification)
                summary = _summarise_classified_message(classification, event.message)
            channel.message(summary, now)
            channel.mark("message", now)
            self._record_history("listen", classification, now)
        elif event.event_type == "connect":
            channel.connect(now, event.status_code)
        elif event.event_type == "disconnect":
            channel.disconnect(now)
        elif event.event_type == "error":
            channel.connected = False
            channel.error(event.detail, now, event.status_code)
            self._record_history("listen", ActivityState.ERROR, now)
        elif event.event_type == "unsupported":
            channel.connected = False
            channel.unsupported = True
            channel.mark("unsupported", now)

    def _handle_resumption_event(self, event: ChannelEvent, now: datetime) -> None:
        channel = self._resumption
        if event.event_type == "connect":
            channel.count += 1
            channel.counts.increment(ActivityState.REQUEST)
            channel.mark("request", now)
            channel.message(event.detail or "resume", now)
            self._record_history("resumption", ActivityState.REQUEST, now)
        elif event.event_type == "message" and event.message is not None:
            channel.count += 1
            classification = self._classify_exchange(event.message)
            channel.counts.increment(classification)
            channel.message(_summarise_classified_message(classification, event.message), now)
            self._record_response_channel(event)
            self._record_history("resumption", classification, now)
        elif event.event_type == "error":
            channel.error(event.detail, now)
            self._record_history("resumption", ActivityState.ERROR, now)

    def _handle_stdio_event(self, event: ChannelEvent, now: datetime) -> None:
        channel = self._stdio
        if event.event_type == "connect":
            channel.connect(now, event.status_code)
        elif event.event_type == "disconnect":
            channel.disconnect(now)
        elif event.event_type == "message":
            channel.count += 1
            if event.message is not None:
                # Real message event with JSON-RPC content
                classification = self._classify_exchange(event.message)
                summary = _summarise_classified_message(classification, event.message)
                self._record_response_channel(event)
            else:
                # Synthetic event from MCP operation activity (ServerStats)
                classification = ActivityState.REQUEST
                summary = event.detail or "request"
            channel.counts.increment(classification)
            channel.message(summary, now)
            channel.mark("message", now)
            self._record_history("stdio", classification, now)
        elif event.event_type == "error":
            channel.error(event.detail, now)
            self._record_history("stdio", ActivityState.ERROR, now)

    def _record_response_channel(self, event: ChannelEvent) -> None:
        if (
            isinstance(event.message, (JSONRPCResponse, JSONRPCError))
            and event.message.id is not None
        ):
            self._response_channel_by_id[event.message.id] = event.channel
            self._response_channel_by_id.move_to_end(event.message.id)
            # Channel attribution is transient; diagnostics may never look it up.
            if len(self._response_channel_by_id) > 1024:
                self._response_channel_by_id.popitem(last=False)

    def consume_response_channel(self, request_id: RequestId | None) -> ChannelName | None:
        if request_id is None:
            return None
        with self._lock:
            return self._response_channel_by_id.pop(request_id, None)

    def _classify_exchange(self, message: JSONRPCMessage) -> ActivityState:
        """Classify a message, treating responses to tracked ping requests as pings."""
        classification = self._classify_message(message)
        if not isinstance(message, (JSONRPCRequest, JSONRPCResponse, JSONRPCError)):
            return classification
        request_id = message.id
        if request_id is None:
            return classification
        if classification is ActivityState.PING and isinstance(message, JSONRPCRequest):
            self._ping_request_ids.add(request_id)
            return classification
        if classification is ActivityState.RESPONSE and request_id in self._ping_request_ids:
            self._ping_request_ids.discard(request_id)
            return ActivityState.PING
        return classification

    def _register_ping(self, timestamp: datetime) -> None:
        self._get.ping_count += 1
        self._get.last_ping_at = timestamp

    def _classify_message(self, message: JSONRPCMessage | None) -> ActivityState:
        if isinstance(message, (JSONRPCResponse, JSONRPCError)):
            return ActivityState.RESPONSE
        if isinstance(message, JSONRPCRequest):
            fallback = ActivityState.REQUEST
        elif isinstance(message, JSONRPCNotification):
            fallback = ActivityState.NOTIFICATION
        else:
            return ActivityState.NONE
        method = message.method
        method = strip_casefold(method) if isinstance(method, str) else ""
        if method and (method == "ping" or method.endswith(("/ping", ".ping"))):
            return ActivityState.PING
        return fallback

    def _record_history(
        self,
        channel: ChannelName,
        state: ActivityState,
        timestamp: datetime,
    ) -> None:
        if state is ActivityState.NONE:
            return
        history = self._history.get(channel)
        if history is None:
            return

        bucket = int(timestamp.timestamp() // self._history_bucket_seconds)
        if history and history[-1][0] == bucket:
            existing = history[-1][1]
            if self._history_priority.get(state, 0) >= self._history_priority.get(existing, 0):
                history[-1] = (bucket, state)
            return

        while history and bucket - history[0][0] >= self._history_bucket_count:
            history.popleft()

        history.append((bucket, state))

    def _build_activity_buckets(self, key: ChannelName, now: datetime) -> list[str]:
        history = self._history.get(key)
        if not history:
            return ["none"] * self._history_bucket_count

        history_map = dict(history)
        current_bucket = int(now.timestamp() // self._history_bucket_seconds)
        buckets: list[str] = []
        for offset in range(self._history_bucket_count - 1, -1, -1):
            bucket_index = current_bucket - offset
            buckets.append(history_map.get(bucket_index, ActivityState.NONE).value)
        return buckets

    def _merge_activity_buckets(
        self,
        keys: tuple[ChannelName, ...],
        now: datetime,
    ) -> list[str] | None:
        sequences = [self._build_activity_buckets(key, now) for key in keys if key in self._history]
        if not sequences:
            return None

        merged: list[str] = []
        for idx in range(self._history_bucket_count):
            best_state = ActivityState.NONE
            best_priority = 0
            for seq in sequences:
                state = ActivityState(seq[idx])
                priority = self._history_priority.get(state, 0)
                if priority > best_priority:
                    best_state = state
                    best_priority = priority
            merged.append(best_state.value)

        if all(state == "none" for state in merged):
            return None
        return merged

    def _channel_snapshot(
        self,
        channel: _ChannelState,
        build_activity_buckets: Callable[[], list[str] | None],
        *,
        connection: bool = False,
        status_code: bool = False,
        pings: bool = False,
        disabled_on_405: bool = False,
        **extra: Any,
    ) -> ChannelSnapshot | None:
        if not channel.has_activity:
            return None
        # Buckets are built lazily so inactive channels skip history work under the lock.
        activity_buckets = build_activity_buckets()
        fields: dict[str, Any] = {
            "message_count": channel.count,
            "last_message_summary": channel.last_summary,
            "last_message_at": channel.last_at,
            "last_error": channel.last_error,
            "last_event": channel.last_event,
            "last_event_at": channel.last_event_at,
            "request_count": channel.counts.request,
            "response_count": channel.counts.response,
            "notification_count": channel.counts.notification,
            "activity_buckets": activity_buckets,
            "activity_bucket_seconds": self._history_bucket_seconds,
            "activity_bucket_count": self._history_bucket_count,
        }
        if connection:
            fields.update(
                connected=channel.connected,
                state=channel.state(disabled_on_405=disabled_on_405),
                connect_at=channel.connect_at,
                disconnect_at=channel.disconnect_at,
            )
        else:
            fields["state"] = "error" if channel.last_error else None
        if status_code:
            fields["last_status_code"] = channel.last_status_code
        if pings:
            fields.update(ping_count=channel.ping_count, ping_last_at=channel.last_ping_at)
        return ChannelSnapshot(**fields, **extra)

    def snapshot(self) -> TransportSnapshot:
        with self._lock:
            channels = (self._post, self._listen, self._get, self._resumption, self._stdio)
            if self._discovery_state is None and not any(c.has_activity for c in channels):
                return TransportSnapshot()

            now = datetime.now(timezone.utc)
            post_mode_counts = {
                mode: stats.count for mode, stats in self._post_mode_stats.items() if stats.count
            }
            return TransportSnapshot(
                discovery=self._build_discovery_snapshot(),
                post=self._channel_snapshot(
                    self._post,
                    partial(self._merge_activity_buckets, POST_CHANNEL_NAMES, now),
                    mode=self._post_mode(),
                    mode_counts=post_mode_counts or None,
                ),
                post_json=self._post_mode_snapshot("json", now),
                post_sse=self._post_mode_snapshot("sse", now),
                listen=self._channel_snapshot(
                    self._listen,
                    partial(self._build_activity_buckets, "listen", now),
                    connection=True,
                    status_code=True,
                ),
                get=self._channel_snapshot(
                    self._get,
                    partial(self._build_activity_buckets, "get", now),
                    connection=True,
                    status_code=True,
                    pings=True,
                    disabled_on_405=True,
                ),
                resumption=self._channel_snapshot(
                    self._resumption, partial(self._build_activity_buckets, "resumption", now)
                ),
                stdio=self._channel_snapshot(
                    self._stdio,
                    partial(self._build_activity_buckets, "stdio", now),
                    connection=True,
                ),
                activity_bucket_seconds=self._history_bucket_seconds,
                activity_bucket_count=self._history_bucket_count,
            )

    def _post_mode_snapshot(self, mode: PostMode, now: datetime) -> ChannelSnapshot | None:
        return self._channel_snapshot(
            self._post_mode_stats[mode],
            partial(self._build_activity_buckets, POST_CHANNEL_NAME_BY_MODE[mode], now),
            mode=mode,
        )

    def _build_discovery_snapshot(self) -> DiscoverySnapshot | None:
        if self._discovery_state is None:
            return None
        return DiscoverySnapshot(
            state=self._discovery_state,
            status_code=self._discovery_status_code,
            detail=self._discovery_detail,
        )

    def _post_mode(self) -> str | None:
        if not self._post_modes:
            return None
        if len(self._post_modes) == 1:
            return next(iter(self._post_modes))
        return "mixed"
