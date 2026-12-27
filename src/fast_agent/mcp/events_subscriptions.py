"""Client-side subscriptions for the MCP Events extension (SEP-3415).

Poll and push delivery. The client owns subscription state: this module runs
one poll loop or one stream per subscription, tracks cursors, and queues
delivered events in an inbox until the agent consumes them.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
from collections import OrderedDict, defaultdict
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from html import escape
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias, runtime_checkable

from mcp.shared.exceptions import MCPError
from mcp_types import HEADER_MISMATCH, TextContent

import fast_agent.trace as trace
from fast_agent.constants import MCP_EVENTS_BLOCK_META
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.background_wake import (
    DEFAULT_MAX_CONSECUTIVE_WAKES,
    EVENT_MESSAGE_PREAMBLE,
)
from fast_agent.mcp.events_extension import (
    EVENTS_FORBIDDEN,
    EVENTS_NOT_FOUND,
    EVENTS_UNSUPPORTED,
    EventDescriptor,
    EventHeaderMap,
    EventOccurrence,
    EventStreamActive,
    EventStreamError,
    EventStreamFrame,
    EventStreamHeartbeat,
    EventStreamTerminated,
    ListEventsResult,
    PollEventsResult,
)
from fast_agent.mcp.events_stream import EventStreamOverflowError
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from fast_agent.mcp.background_wake import BackgroundWake

logger = get_logger(__name__)

DEFAULT_POLL_INTERVAL_MS = 30_000
MIN_POLL_INTERVAL_MS = 1_000
MAX_ERROR_BACKOFF_MS = 300_000
MAX_SEEN_EVENT_IDS = 1_024
MAX_INBOX_ITEMS = 256
MAX_LIST_PAGES = 100
DEFAULT_MAX_MODEL_SUBSCRIPTIONS = 8

SubscriptionOrigin: TypeAlias = Literal["user", "declared", "model"]

_POLL_INTERVAL_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(ms|s|m|h)$")
_POLL_INTERVAL_UNITS_MS: dict[str, int] = {
    "ms": 1,
    "s": 1_000,
    "m": 60_000,
    "h": 3_600_000,
}

# A stream with no message for this many heartbeat intervals is reopened.
STREAM_QUIET_HEARTBEATS = 3

type SubscriptionDelivery = Literal["poll", "push"]

# Errors answered by listing event types again before giving up.
_RELIST_CODES = (EVENTS_NOT_FOUND, EVENTS_UNSUPPORTED, HEADER_MISMATCH)


def parse_poll_interval_ms(value: str | int) -> int:
    """Parse a client-side minimum poll interval into positive milliseconds.

    Accepts positive integer milliseconds or duration strings with ``ms``,
    ``s``, ``m``, or ``h`` units (for example ``"500ms"``, ``"30s"``,
    ``"5m"``, ``"1h"``).
    """
    if isinstance(value, bool):
        raise ValueError(
            "Poll interval must be a positive duration string (e.g. '30s', '5m') "
            "or positive integer milliseconds"
        )
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("Poll interval must be greater than 0")
        return value
    if not isinstance(value, str):
        raise ValueError(
            "Poll interval must be a positive duration string (e.g. '30s', '5m') "
            "or positive integer milliseconds"
        )
    match = _POLL_INTERVAL_RE.match(value.strip().lower())
    if match is None:
        raise ValueError(
            f"Invalid poll interval '{value}': expected a duration like '500ms', '30s', '5m', or '1h'"
        )
    amount = float(match.group(1))
    unit = match.group(2)
    ms = int(round(amount * _POLL_INTERVAL_UNITS_MS[unit]))
    if ms <= 0:
        raise ValueError("Poll interval must be greater than 0")
    return ms


def format_poll_interval(ms: int) -> str:
    """Format a millisecond poll interval compactly for display."""
    if ms % 3_600_000 == 0:
        return f"{ms // 3_600_000}h"
    if ms % 60_000 == 0:
        return f"{ms // 60_000}m"
    if ms % 1_000 == 0:
        return f"{ms // 1_000}s"
    return f"{ms}ms"


class OpenEventStream(Protocol):
    """An open ``events/stream`` request. Iteration ends when the server closes it."""

    def __anext__(self) -> Awaitable[EventStreamFrame]: ...

    def aclose(self) -> Awaitable[None]: ...


class EventRequests(Protocol):
    """The requests a subscription manager needs; ``MCPAggregator`` provides them."""

    async def list_events(
        self, server_name: str, cursor: str | None = None
    ) -> ListEventsResult: ...

    async def poll_events(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        cursor: str | None = None,
        max_age_ms: int | None = None,
        max_events: int | None = None,
    ) -> PollEventsResult: ...

    async def open_event_stream(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        cursor: str | None = None,
        max_age_ms: int | None = None,
    ) -> OpenEventStream: ...

    def can_hold_event_stream(self, server_name: str) -> bool: ...


@runtime_checkable
class _ServerKeyResolver(Protocol):
    def resolve_server_key(self, server_name: str) -> str: ...


@runtime_checkable
class _ServerDisplayNameResolver(Protocol):
    def server_display_name(self, server_name: str) -> str: ...


def subscription_key(server_name: str, name: str, arguments: dict[str, Any]) -> str:
    """A stable handle for one ``(server, event name, arguments)`` subscription."""
    canonical = json.dumps([server_name, name, arguments], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


@dataclass
class EventSubscription:
    server_name: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    cursor: str | None = None
    """The cursor the next poll or stream resumes from."""
    consumed_cursor: str | None = None
    """The last safe-to-persist cursor with no undelivered inbox items ahead of it."""
    delivery: SubscriptionDelivery = "poll"
    status: Literal["active", "completed", "terminated"] = "active"
    last_error: str | None = None
    delivered: int = 0
    wake: bool = False
    """Whether an arrival should start a turn in an idle agent. Off unless the user opts in."""
    once: bool = False
    """Whether to end the subscription cleanly after the first non-duplicate event arrives."""
    min_poll_ms: int | None = None
    """Optional client-side minimum poll interval in milliseconds."""
    poll_interval_ms: int | None = None
    """Effective poll interval in milliseconds from the latest poll response."""
    origin: SubscriptionOrigin = "user"
    """Who created this subscription: user command, declared config, or model tool."""
    last_received_at: datetime | None = None
    """Local receipt time of the last non-duplicate event, not the server's timestamp."""

    @property
    def key(self) -> str:
        return subscription_key(self.server_name, self.name, self.arguments)


@dataclass(frozen=True)
class EventInboxItem:
    kind: Literal["event", "gap", "terminated"]
    subscription_key: str
    server_name: str
    name: str
    occurrence: EventOccurrence | None = None
    detail: str | None = None


def _trace_event(phase: str, item: EventInboxItem) -> None:
    if not trace.enabled():
        return
    # Occurrence IDs are server-controlled. Correlate arrivals and drains without
    # copying the wire ID, cursor, payload, arguments or server error details.
    occurrence = item.occurrence
    trace.note(
        f"mcp.event.{phase}",
        subscription_id=item.subscription_key,
        event_kind=item.kind,
        event_id_hash=(
            hashlib.sha256(occurrence.event_id.encode("utf-8", "replace")).hexdigest()[:16]
            if occurrence is not None
            else None
        ),
    )


@dataclass(frozen=True, slots=True)
class EventServerSnapshot:
    """Per-server summary of SEP-3415 event subscriptions and inbox state."""

    active_push_count: int = 0
    open_push_streams: int = 0
    active_poll_count: int = 0
    completed_count: int = 0
    terminated_count: int = 0
    delivered_count: int = 0
    queued_count: int = 0
    last_error: str | None = None

    @property
    def active_count(self) -> int:
        return self.active_push_count + self.active_poll_count

    @property
    def reconnecting_push_count(self) -> int:
        return max(0, self.active_push_count - self.open_push_streams)

    @property
    def has_subscriptions(self) -> bool:
        return bool(
            self.active_count or self.completed_count or self.terminated_count or self.queued_count
        )


def format_event_messages(items: list[EventInboxItem]) -> str:
    """Render inbox items as one user message for the model."""
    blocks: list[str] = [EVENT_MESSAGE_PREAMBLE]
    for item in items:
        attributes = (
            f'server="{escape(item.server_name)}" '
            f'name="{escape(item.name)}" '
            f'subscription="{escape(item.subscription_key)}"'
        )
        if item.kind == "event" and item.occurrence is not None:
            occurrence = item.occurrence
            # Server text must not be able to close the wrapper or add attributes.
            body = json.dumps(occurrence.data, indent=2, sort_keys=True).replace("</", "<\\/")
            blocks.append(
                f'<mcp-event {attributes} id="{escape(occurrence.event_id)}" '
                f'timestamp="{escape(occurrence.timestamp)}">\n{body}\n</mcp-event>'
            )
        elif item.kind == "gap":
            blocks.append(
                f"<mcp-event-gap {attributes}>\n"
                f"{escape(item.detail or 'Some events may have been skipped.')}\n"
                "</mcp-event-gap>"
            )
        else:
            blocks.append(
                f"<mcp-event-terminated {attributes}>\n"
                f"{escape(item.detail or 'The subscription has ended.')}\n"
                "</mcp-event-terminated>"
            )
    return "\n\n".join(blocks)


def build_event_prompt_message(items: list[EventInboxItem]) -> PromptMessageExtended:
    """Wrap inbox items in a meta-tagged user message for the model."""
    metadata: dict[str, Any] = {
        "count": len(items),
        "items": [
            {
                "server": item.server_name,
                "name": item.name,
                "kind": item.kind,
                "subscription": item.subscription_key,
            }
            for item in items
        ],
    }
    return PromptMessageExtended(
        role="user",
        content=[
            TextContent(
                type="text",
                text=format_event_messages(items),
                meta={MCP_EVENTS_BLOCK_META: metadata},
            )
        ],
    )


@dataclass
class _Running:
    subscription: EventSubscription
    seen: OrderedDict[str, None] = field(default_factory=OrderedDict)
    task: asyncio.Task[None] | None = None
    stream: OpenEventStream | None = None

    def remember(self, event_id: str) -> bool:
        """Record an event id; return False when it was already seen."""
        if event_id in self.seen:
            return False
        self.seen[event_id] = None
        while len(self.seen) > MAX_SEEN_EVENT_IDS:
            self.seen.popitem(last=False)
        return True


@dataclass(slots=True)
class _EventCatalog:
    """Routing is available per page, even before a full listing has been cached."""

    descriptors: list[EventDescriptor] | None = None
    header_maps: dict[str, EventHeaderMap] = field(default_factory=dict)


class EventSubscriptionManager:
    """Run a poll loop or a stream per event subscription and queue what they deliver."""

    def __init__(
        self,
        requests: EventRequests,
        *,
        min_poll_ms: int = MIN_POLL_INTERVAL_MS,
        default_poll_ms: int = DEFAULT_POLL_INTERVAL_MS,
        max_inbox: int = MAX_INBOX_ITEMS,
        max_model_subscriptions: int = DEFAULT_MAX_MODEL_SUBSCRIPTIONS,
        max_consecutive_wakes: int = DEFAULT_MAX_CONSECUTIVE_WAKES,
        wake_budget: BackgroundWake | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self._requests = requests
        self._jitter = jitter
        self._min_poll_ms = min_poll_ms
        self._default_poll_ms = default_poll_ms
        self._max_inbox = max_inbox
        self._max_model_subscriptions = max_model_subscriptions
        self._max_consecutive_wakes = max_consecutive_wakes
        self._wake_budget = wake_budget
        self._sleep = sleep
        self._running: dict[str, _Running] = {}
        self._terminated: dict[str, EventSubscription] = {}
        self._descriptor_cache: defaultdict[str, _EventCatalog] = defaultdict(_EventCatalog)
        self._subscribe_lock = asyncio.Lock()
        self._inbox: list[EventInboxItem] = []
        # A gap notice for each subscription that lost items to a full inbox.
        self._overflow: dict[str, EventInboxItem] = {}
        self._listeners: list[Callable[[EventInboxItem], None]] = []
        self._wake = asyncio.Event()
        self._consecutive_wakes = 0
        self._wake_unpaused = asyncio.Event()
        self._wake_unpaused.set()

    def subscriptions(self) -> list[EventSubscription]:
        active = [state.subscription for state in self._running.values()]
        return [*active, *self._terminated.values()]

    def active_wake_subscriptions(self) -> list[EventSubscription]:
        """Return currently active subscriptions with ``wake=True``."""
        return [state.subscription for state in self._running.values() if state.subscription.wake]

    def persistable_subscriptions(self) -> list[EventSubscription]:
        """Return subscriptions that should be persisted in a session snapshot.

        Includes all active subscriptions plus any ``once`` subscription that
        completed after enqueueing an event not yet drained by ``take()``.
        """
        active = [state.subscription for state in self._running.values()]
        pending_once = [
            subscription
            for subscription in self._terminated.values()
            if subscription.once
            and subscription.status == "completed"
            and self._has_pending_for(subscription.key)
        ]
        return [*active, *pending_once]

    @property
    def pending_count(self) -> int:
        return len(self._inbox)

    @property
    def consecutive_wakes(self) -> int:
        if self._wake_budget is not None:
            return self._wake_budget.consecutive_wakes
        return self._consecutive_wakes

    @property
    def max_consecutive_wakes(self) -> int:
        if self._wake_budget is not None:
            return self._wake_budget.max_consecutive_wakes
        return self._max_consecutive_wakes

    @property
    def wake_paused(self) -> bool:
        if self._wake_budget is not None:
            return self._wake_budget.wake_paused
        return 0 < self._max_consecutive_wakes <= self._consecutive_wakes

    def record_wake_turn(self) -> None:
        """Count one consecutive wake turn; pause further wakes once the limit is reached."""
        if self._wake_budget is not None:
            self._wake_budget.record_wake_turn()
            return
        self._consecutive_wakes += 1
        if self.wake_paused:
            self._wake_unpaused.clear()

    def reset_wake_budget(self) -> None:
        """Reset the consecutive wake counter (for example after a human-typed turn)."""
        if self._wake_budget is not None:
            self._wake_budget.reset_wake_budget()
            return
        self._consecutive_wakes = 0
        self._wake_unpaused.set()

    def add_listener(self, listener: Callable[[EventInboxItem], None]) -> None:
        """Call ``listener`` with each item that reaches the inbox."""
        self._listeners.append(listener)

    def has_wake_ready(self) -> bool:
        """True when a wake-marked inbox item is currently waiting."""
        return self._wake.is_set()

    async def wait_for_wake_ready(self) -> None:
        """Wait until a wake-marked inbox item is waiting (ignoring wake budget)."""
        await self._wake.wait()

    async def wait_for_wake(self) -> None:
        """Return once the inbox holds an item from a subscription with ``wake`` set.

        The host decides what to do next, normally a turn that drains the inbox.
        Returns at once while such an item is still waiting, unless ``wake_paused``
        is set (in which case it waits until ``reset_wake_budget()`` is called).
        """
        while True:
            if self._wake_budget is not None:
                await self._wake_budget.wait_until_unpaused()
            else:
                await self._wake_unpaused.wait()
            await self._wake.wait()
            if not self.wake_paused:
                return

    def canonical_server_name(self, server_name: str) -> str:
        """Resolve a server display name or alias to its canonical internal key."""
        if isinstance(self._requests, _ServerKeyResolver):
            return self._requests.resolve_server_key(server_name)
        return server_name

    def display_server_name(self, server_name: str) -> str:
        """Return the user-facing display name for a canonical server key."""
        if isinstance(self._requests, _ServerDisplayNameResolver):
            return self._requests.server_display_name(server_name)
        return server_name

    def has_subscription(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> bool:
        """Return True if this canonical subscription key is active or completed once."""
        canonical = self.canonical_server_name(server_name)
        key = subscription_key(canonical, name, dict(arguments or {}))
        if key in self._running:
            return True
        terminated = self._terminated.get(key)
        return terminated is not None and terminated.once and terminated.status == "completed"

    def cached_descriptors(self, server_name: str) -> list[EventDescriptor] | None:
        """Return cached ``events/list`` descriptors for ``server_name``, or None."""
        server_name = self.canonical_server_name(server_name)
        catalog = self._descriptor_cache.get(server_name)
        if catalog is None or catalog.descriptors is None:
            return None
        return list(catalog.descriptors)

    def event_header_maps(self, server_name: str) -> dict[str, EventHeaderMap]:
        """Share routing maps across temporary connections and reconnects to this server."""
        server_name = self.canonical_server_name(server_name)
        return self._descriptor_cache[server_name].header_maps

    def clear_descriptor_cache(self, server_name: str | None = None) -> None:
        """Clear cached descriptors for one server, or all servers when ``server_name`` is None."""
        if server_name is None:
            self._descriptor_cache.clear()
        else:
            self._descriptor_cache.pop(self.canonical_server_name(server_name), None)

    async def list_descriptors(
        self, server_name: str, *, refresh: bool = False
    ) -> list[EventDescriptor]:
        """List event types for ``server_name``, caching results lazily per server."""
        server_name = self.canonical_server_name(server_name)
        if not refresh and (cached := self.cached_descriptors(server_name)) is not None:
            return cached
        descriptors: list[EventDescriptor] = []
        cursor: str | None = None
        for _ in range(MAX_LIST_PAGES):
            page = await self._requests.list_events(server_name, cursor)
            descriptors.extend(page.events)
            cursor = page.next_cursor
            if not cursor:
                break
        catalog = self._descriptor_cache[server_name]
        catalog.descriptors = descriptors
        if not cursor:
            # A completed paginated refresh also retires types no longer advertised.
            for name in catalog.header_maps.keys() - {event.name for event in descriptors}:
                del catalog.header_maps[name]
        return list(descriptors)

    async def list_event_types(
        self, server_name: str, *, refresh: bool = False
    ) -> list[EventDescriptor]:
        return await self.list_descriptors(server_name, refresh=refresh)

    async def subscribe(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        wake: bool = False,
        once: bool = False,
        min_poll_ms: int | None = None,
        origin: SubscriptionOrigin = "user",
        cursor: str | None = None,
        max_age_ms: int | None = None,
        delivery: SubscriptionDelivery | None = None,
    ) -> EventSubscription:
        """Start a subscription from now, or resume from ``cursor``.

        ``delivery`` picks the mode. Left out, push is used when the event
        type offers it, and poll otherwise.

        ``wake`` marks its arrivals for ``wait_for_wake``. ``once`` ends the
        subscription cleanly after its first non-duplicate event arrives.
        ``min_poll_ms`` sets a client-side floor on the interval between polls.
        When ``cursor`` is provided, the initial poll or stream resumes from that
        cursor and queues any missed events or truncation gap notices.
        ``max_age_ms`` applies to a resumed poll or initial resumed stream.
        Subscribing again with the same arguments updates the flags and keeps
        the mode unless a different ``delivery`` mode is explicitly requested,
        or a ``model`` call targets a user/declared subscription.

        Raises ``ValueError`` when the server does not offer the event type in
        that mode, when arguments/limits are invalid, or when a model call
        attempts to modify a user/declared subscription; raises ``MCPError``
        when the server rejects the arguments.
        """
        if min_poll_ms is not None and min_poll_ms <= 0:
            raise ValueError("min_poll_ms must be greater than 0")

        server_name = self.canonical_server_name(server_name)
        subscription = EventSubscription(
            server_name,
            name,
            dict(arguments or {}),
            cursor=cursor,
            consumed_cursor=cursor,
            wake=wake,
            once=once,
            min_poll_ms=min_poll_ms,
            origin=origin,
        )
        key = subscription.key

        async with self._subscribe_lock:
            existing = self._running.get(key)
            switching_mode = False
            request_cursor = cursor
            if existing is not None:
                if origin == "model" and existing.subscription.origin != "model":
                    raise ValueError(
                        f"Cannot modify {existing.subscription.origin}-owned subscription '{key}'"
                    )
                if cursor is None and (
                    delivery is None or delivery == existing.subscription.delivery
                ):
                    existing.subscription.wake = wake
                    existing.subscription.once = once
                    existing.subscription.min_poll_ms = min_poll_ms
                    if existing.subscription.origin == "model" and origin != "model":
                        existing.subscription.origin = origin
                    trace.note("mcp.subscription.updated", subscription_id=key)
                    self._refresh_wake_latch()
                    return existing.subscription
                if cursor is None:
                    switching_mode = True
                    request_cursor = existing.subscription.cursor

            if origin == "model" and existing is None:
                active_model = sum(
                    1 for state in self._running.values() if state.subscription.origin == "model"
                )
                if active_model >= self._max_model_subscriptions:
                    raise ValueError(
                        f"Model subscription limit reached ({self._max_model_subscriptions})"
                    )

            descriptor = await self._find_event_type(server_name, name)
            if descriptor is None:
                raise ValueError(f"Server '{server_name}' does not offer event '{name}'")
            can_stream = self._requests.can_hold_event_stream(server_name)
            if delivery is None:
                delivery = "push" if can_stream and descriptor.supports("push") else "poll"
            if delivery == "push" and not can_stream:
                raise ValueError(
                    f"Push delivery needs a persistent connection to server '{server_name}'"
                )
            if not descriptor.supports(delivery):
                offered = ", ".join(descriptor.delivery) or "no delivery modes"
                raise ValueError(
                    f"Event '{name}' on server '{server_name}' does not support {delivery} "
                    f"delivery (offers {offered})"
                )

            async def initial_request[T](send: Callable[[], Awaitable[T]]) -> T:
                # The background rediscovery loop isn't running yet. A header
                # mismatch rejected the request before delivery; retry it once.
                try:
                    return await send()
                except MCPError as exc:
                    if exc.code != HEADER_MISMATCH:
                        raise
                    current = await self._find_event_type(server_name, name, refresh=True)
                    if current is None or not current.supports(delivery):
                        raise
                    return await send()

            if delivery == "push":
                opened_stream = await initial_request(
                    lambda: self._requests.open_event_stream(
                        server_name,
                        name,
                        subscription.arguments,
                        cursor=request_cursor,
                        max_age_ms=max_age_ms if cursor is not None else None,
                    )
                )
                if (
                    switching_mode
                    and existing is not None
                    and self._running.get(key) is not existing
                ):
                    if once and existing.subscription.status == "completed":
                        await opened_stream.aclose()
                        self._refresh_wake_latch()
                        return existing.subscription
                    existing = None
                    switching_mode = False
                state = await self._prepare_subscription_state(
                    key,
                    existing,
                    subscription,
                    delivery=delivery,
                    switching_mode=switching_mode,
                )
                state.stream = opened_stream
                self._running[key] = state
                self._start(state, 0)
                if state.task is not None:
                    await asyncio.sleep(0)
                self._refresh_wake_latch()
                return state.subscription

            result = await initial_request(
                lambda: self._requests.poll_events(
                    server_name,
                    name,
                    subscription.arguments,
                    cursor=request_cursor,
                    max_age_ms=max_age_ms if cursor is not None else None,
                )
            )
            if switching_mode and existing is not None and self._running.get(key) is not existing:
                if once and existing.subscription.status == "completed":
                    self._refresh_wake_latch()
                    return existing.subscription
                existing = None
                switching_mode = False
            state = await self._prepare_subscription_state(
                key,
                existing,
                subscription,
                delivery=delivery,
                switching_mode=switching_mode,
            )
            self._running[key] = state
            delivered_now = self._accept(state, result)
            if state.subscription.once and delivered_now > 0:
                self._complete_once(state)
            else:
                self._start(state, self._next_delay_ms(state.subscription, result))
            self._refresh_wake_latch()
            return state.subscription

    async def _prepare_subscription_state(
        self,
        key: str,
        existing: _Running | None,
        fresh: EventSubscription,
        *,
        delivery: SubscriptionDelivery,
        switching_mode: bool,
    ) -> _Running:
        """Transition an in-place delivery mode switch or replace an existing subscription."""
        if switching_mode and existing is not None:
            await self._cancel(existing)
            self._terminated.pop(key, None)
            sub = existing.subscription
            sub.wake = fresh.wake
            sub.once = fresh.once
            sub.min_poll_ms = fresh.min_poll_ms
            sub.delivery = delivery
            sub.last_error = None
            if delivery == "push":
                sub.poll_interval_ms = None
            if sub.origin == "model" and fresh.origin != "model":
                sub.origin = fresh.origin
            trace.note("mcp.subscription.switched", subscription_id=key, delivery=delivery)
            return existing
        fresh.delivery = delivery
        await self._replace(key, existing)
        trace.note(
            "mcp.subscription.resumed" if fresh.cursor is not None else "mcp.subscription.created",
            subscription_id=key,
            delivery=delivery,
        )
        return _Running(fresh)

    async def _replace(self, key: str, existing: _Running | None) -> None:
        """Drop what a new subscription for ``key`` replaces, once its request has succeeded."""
        if existing is not None:
            self._running.pop(key, None)
            await self._cancel(existing)
            self._inbox = [item for item in self._inbox if item.subscription_key != key]
            self._overflow.pop(key, None)
        self._terminated.pop(key, None)

    async def unsubscribe(
        self,
        key: str,
        *,
        origin: SubscriptionOrigin | None = None,
    ) -> bool:
        """Stop polling a subscription. Items already in the inbox are kept."""
        if origin == "model":
            running_state = self._running.get(key)
            if running_state is not None and running_state.subscription.origin != "model":
                raise ValueError(
                    f"Cannot unsubscribe {running_state.subscription.origin}-owned "
                    f"subscription '{key}'"
                )
            terminated_sub = self._terminated.get(key)
            if terminated_sub is not None and terminated_sub.origin != "model":
                raise ValueError(
                    f"Cannot unsubscribe {terminated_sub.origin}-owned subscription '{key}'"
                )
        if self._terminated.pop(key, None) is None:
            state = self._running.pop(key, None)
            if state is None:
                return False
            await self._cancel(state)
        trace.note("mcp.subscription.unsubscribed", subscription_id=key)
        self._refresh_wake_latch()
        return True

    async def unsubscribe_server(self, server_name: str) -> int:
        """Unsubscribe all subscriptions for ``server_name`` and clear its descriptor cache."""
        server_name = self.canonical_server_name(server_name)
        self._descriptor_cache.pop(server_name, None)
        keys = [
            subscription.key
            for subscription in self.subscriptions()
            if subscription.server_name == server_name
        ]
        removed = 0
        for key in keys:
            if await self.unsubscribe(key):
                removed += 1
        return removed

    def subscription(self, key: str) -> EventSubscription | None:
        """Return the active or terminated subscription for ``key``, if known."""
        state = self._running.get(key)
        if state is not None:
            return state.subscription
        return self._terminated.get(key)

    def is_push_stream_open(self, key: str) -> bool:
        """Whether ``key`` currently has a live open push stream."""
        state = self._running.get(key)
        return state is not None and state.stream is not None

    def can_push(self, server_name: str) -> bool:
        """Whether ``server_name`` has a persistent connection that can hold a push stream."""
        return self._requests.can_hold_event_stream(self.canonical_server_name(server_name))

    def server_snapshot(self, server_name: str) -> EventServerSnapshot:
        """Return a summary of SEP-3415 subscription and inbox state for ``server_name``."""
        canonical = self.canonical_server_name(server_name)
        active_push_count = 0
        open_push_streams = 0
        active_poll_count = 0
        completed_count = 0
        terminated_count = 0
        delivered_count = 0
        active_error: str | None = None
        terminated_error: str | None = None

        for state in self._running.values():
            sub = state.subscription
            if sub.server_name != canonical:
                continue
            delivered_count += sub.delivered
            if sub.delivery == "push":
                active_push_count += 1
                if state.stream is not None:
                    open_push_streams += 1
            else:
                active_poll_count += 1
            if active_error is None and sub.last_error:
                active_error = sub.last_error

        for sub in self._terminated.values():
            if sub.server_name != canonical:
                continue
            delivered_count += sub.delivered
            if sub.status == "completed":
                completed_count += 1
            else:
                terminated_count += 1
            if terminated_error is None and sub.last_error:
                terminated_error = sub.last_error

        queued_count = sum(
            1 for item in (*self._overflow.values(), *self._inbox) if item.server_name == canonical
        )
        return EventServerSnapshot(
            active_push_count=active_push_count,
            open_push_streams=open_push_streams,
            active_poll_count=active_poll_count,
            completed_count=completed_count,
            terminated_count=terminated_count,
            delivered_count=delivered_count,
            queued_count=queued_count,
            last_error=active_error or terminated_error,
        )

    def poll_now(self, key: str) -> bool:
        """Poll a subscription at once, from the cursor it already holds.

        Ends the wait between polls, including an error backoff. For a push
        subscription it ends the wait before the stream is reopened. Returns
        False when no active subscription has this key.
        """
        state = self._running.get(key)
        if state is None:
            return False
        if state.stream is not None:
            return True
        if state.task is not None:
            state.task.cancel()
        self._start(state, 0)
        return True

    def take(self) -> list[EventInboxItem]:
        """Hand over everything in the inbox, after a gap for each subscription that lost items."""
        items = [*self._overflow.values(), *self._inbox]
        self._inbox = []
        self._overflow = {}
        self._wake.clear()
        if trace.enabled():
            for item in items:
                _trace_event("delivered", item)
        drained_keys = {item.subscription_key for item in items}
        for key in drained_keys:
            state = self._running.get(key)
            if state is not None and state.subscription.cursor is not None:
                state.subscription.consumed_cursor = state.subscription.cursor
            elif (
                terminated := self._terminated.get(key)
            ) is not None and terminated.cursor is not None:
                terminated.consumed_cursor = terminated.cursor
        return items

    async def reset(self) -> None:
        """Cancel non-declared subscriptions, clear queued events, and reset wake budget."""
        non_declared_keys = [
            key for key, state in self._running.items() if state.subscription.origin != "declared"
        ]
        for key in non_declared_keys:
            state = self._running.pop(key, None)
            if state is not None:
                await self._cancel(state)
        for key in [key for key, sub in self._terminated.items() if sub.origin != "declared"]:
            self._terminated.pop(key, None)
        for state in self._running.values():
            if state.subscription.cursor is not None:
                state.subscription.consumed_cursor = state.subscription.cursor
        for sub in self._terminated.values():
            if sub.cursor is not None:
                sub.consumed_cursor = sub.cursor
        self._inbox = []
        self._overflow = {}
        self._wake.clear()
        self.reset_wake_budget()

    async def aclose(self) -> None:
        states = list(self._running.values())
        for state in states:
            await self._cancel(state)
        self._descriptor_cache.clear()

    async def _find_event_type(
        self, server_name: str, name: str, *, refresh: bool = False
    ) -> EventDescriptor | None:
        for descriptor in await self.list_descriptors(server_name, refresh=refresh):
            if descriptor.name == name:
                return descriptor
        return None

    def _start(self, state: _Running, initial_delay_ms: int) -> None:
        with trace.background():
            state.task = asyncio.create_task(
                self._run(state, initial_delay_ms),
                name=f"mcp-events-{state.subscription.delivery}-{state.subscription.key}",
            )

    @staticmethod
    async def _cancel(state: _Running) -> None:
        task, state.task = state.task, None
        if task is None or task is asyncio.current_task():
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        if state.stream is not None:
            # The task was cancelled before it took over the stream that subscribe opened.
            await state.stream.aclose()
            state.stream = None

    async def _run(self, state: _Running, initial_delay_ms: int) -> None:
        subscription = state.subscription
        delay_ms = initial_delay_ms
        failures = 0
        rediscovered = False
        attempt = self._stream if subscription.delivery == "push" else self._poll
        while subscription.status == "active":
            if delay_ms > 0:
                await self._sleep(delay_ms / 1000)
            try:
                delay_ms = await attempt(state)
            except MCPError as exc:
                if exc.code in _RELIST_CODES and not rediscovered:
                    rediscovered = True
                    # A header mismatch leaves the cursor valid.
                    if await self._rediscover(state, restart=exc.code != HEADER_MISMATCH):
                        delay_ms = max(self._min_poll_ms, subscription.min_poll_ms or 0)
                        continue
                if exc.code in _RELIST_CODES or exc.code == EVENTS_FORBIDDEN:
                    self._terminate(state, exc.message)
                    return
                failures += 1
                delay_ms = self._record_failure(state, exc, failures)
                continue
            except Exception as exc:
                failures += 1
                delay_ms = self._record_failure(state, exc, failures)
                continue

            failures = 0
            rediscovered = False

    async def _poll(self, state: _Running) -> int:
        """Poll once. Return the wait before the next poll."""
        subscription = state.subscription
        result = await self._requests.poll_events(
            subscription.server_name,
            subscription.name,
            subscription.arguments,
            cursor=subscription.cursor,
        )
        subscription.last_error = None
        delivered_now = self._accept(state, result)
        if subscription.once and delivered_now > 0:
            self._complete_once(state)
        return self._next_delay_ms(subscription, result)

    async def _stream(self, state: _Running) -> int:
        """Follow one stream until it ends. Return the wait before the next is opened."""
        subscription = state.subscription
        stream = state.stream
        if stream is None:
            stream = state.stream = await self._requests.open_event_stream(
                subscription.server_name,
                subscription.name,
                subscription.arguments,
                cursor=subscription.cursor,
            )
        try:
            await self._follow(state, stream)
        except TimeoutError:
            subscription.last_error = "The event stream went quiet"
        except EventStreamOverflowError as exc:
            subscription.last_error = str(exc)
            if subscription.cursor is None:
                self._deliver(
                    state,
                    "gap",
                    detail=(
                        "The event stream buffer overflowed without a replay cursor; "
                        "some events may have been lost. Read current state with tools if it matters."
                    ),
                )
        except MCPError:
            raise
        except Exception as exc:
            subscription.last_error = str(exc) or type(exc).__name__
        finally:
            await stream.aclose()
            state.stream = None
        # Jitter, so a server restart does not bring every client back at once.
        return int(self._min_poll_ms * (1 + self._jitter()))

    async def _follow(self, state: _Running, stream: OpenEventStream) -> None:
        """Take a stream's messages until the server closes it or ends the subscription."""
        subscription = state.subscription
        quiet_after: float | None = None
        while True:
            async with asyncio.timeout(quiet_after):
                frame = await anext(stream, None)
            match frame:
                case None:
                    return
                case EventStreamActive():
                    self._note_gap(state, frame.cursor, frame.truncated)
                    self._advance_cursor(state, frame.cursor)
                    subscription.last_error = None
                    if frame.heartbeat_ms is not None:
                        quiet_after = STREAM_QUIET_HEARTBEATS * frame.heartbeat_ms / 1000
                case EventOccurrence():
                    delivered = self._accept_occurrence(state, frame)
                    if frame.cursor is not None:
                        self._advance_cursor(state, frame.cursor)
                    if subscription.once and delivered:
                        self._complete_once(state)
                        return
                case EventStreamHeartbeat():
                    if frame.cursor is not None:
                        self._advance_cursor(state, frame.cursor)
                case EventStreamError():
                    subscription.last_error = frame.error.message
                case EventStreamTerminated():
                    self._terminate(state, frame.error.message)
                    return

    def _next_delay_ms(self, subscription: EventSubscription, result: PollEventsResult) -> int:
        recommended = (
            result.next_poll_ms if result.next_poll_ms is not None else self._default_poll_ms
        )
        effective = max(self._min_poll_ms, recommended, subscription.min_poll_ms or 0)
        subscription.poll_interval_ms = effective
        if result.has_more and result.events:
            return 0
        return effective

    def _record_failure(self, state: _Running, exc: Exception, failures: int) -> int:
        state.subscription.last_error = str(exc) or type(exc).__name__
        backoff = self._default_poll_ms * (2 ** min(failures - 1, 10))
        return max(
            self._min_poll_ms,
            min(backoff, MAX_ERROR_BACKOFF_MS),
            state.subscription.min_poll_ms or 0,
        )

    async def _rediscover(self, state: _Running, *, restart: bool) -> bool:
        """Re-list after the server reports the event type gone or changed.

        ``restart`` drops the cursor, so delivery resumes from now.
        """
        subscription = state.subscription
        try:
            descriptor = await self._find_event_type(
                subscription.server_name, subscription.name, refresh=True
            )
        except Exception:
            return False
        if descriptor is None or not descriptor.supports(subscription.delivery):
            return False
        if not restart:
            return True
        subscription.cursor = None
        subscription.consumed_cursor = None
        self._deliver(
            state,
            "gap",
            detail="The event type changed on the server. Delivery restarted from now.",
        )
        return True

    def _complete_once(self, state: _Running) -> None:
        subscription = state.subscription
        subscription.status = "completed"
        key = subscription.key
        trace.note("mcp.subscription.completed", subscription_id=key)
        subscription.last_error = None
        self._running.pop(key, None)
        self._terminated[key] = subscription
        state.task = None

    def _terminate(self, state: _Running, reason: str) -> None:
        subscription = state.subscription
        subscription.status = "terminated"
        key = subscription.key
        trace.note("mcp.subscription.terminated", subscription_id=key)
        subscription.last_error = reason
        self._running.pop(key, None)
        self._terminated[key] = subscription
        state.task = None
        self._deliver(state, "terminated", detail=f"The subscription has ended: {reason}")

    def _accept(self, state: _Running, result: PollEventsResult) -> int:
        """Queue a poll result. Return how many new events it delivered."""
        if trace.enabled():
            trace.note("mcp.subscription.polled", subscription_id=state.subscription.key)
        self._note_gap(state, result.cursor, result.truncated)
        delivered_now = 0
        for occurrence in result.events:
            if self._accept_occurrence(state, occurrence):
                delivered_now += 1
                if state.subscription.once:
                    break
        self._advance_cursor(state, result.cursor)
        return delivered_now

    def _note_gap(self, state: _Running, cursor: str | None, truncated: bool) -> None:
        if truncated and cursor is not None:
            self._deliver(
                state,
                "gap",
                detail=("Some events were skipped. Read current state with tools if it matters."),
            )

    def _accept_occurrence(self, state: _Running, occurrence: EventOccurrence) -> bool:
        if not state.remember(occurrence.event_id):
            return False
        self._deliver(state, "event", occurrence=occurrence)
        state.subscription.delivered += 1
        state.subscription.last_received_at = datetime.now(UTC)
        return True

    def _advance_cursor(self, state: _Running, cursor: str | None) -> None:
        """Move the cursor, and the consumed cursor when nothing is waiting in the inbox."""
        subscription = state.subscription
        subscription.cursor = cursor
        if cursor is None or not self._has_pending_for(subscription.key):
            subscription.consumed_cursor = cursor

    def _has_pending_for(self, key: str) -> bool:
        return key in self._overflow or any(item.subscription_key == key for item in self._inbox)

    def _is_wake_subscription(self, key: str) -> bool:
        state = self._running.get(key)
        if state is not None:
            return state.subscription.wake
        terminated = self._terminated.get(key)
        return terminated.wake if terminated is not None else False

    def _refresh_wake_latch(self) -> None:
        if any(
            self._is_wake_subscription(item.subscription_key)
            for item in (*self._overflow.values(), *self._inbox)
        ):
            self._wake.set()
        else:
            self._wake.clear()

    def _deliver(
        self,
        state: _Running,
        kind: Literal["event", "gap", "terminated"],
        *,
        occurrence: EventOccurrence | None = None,
        detail: str | None = None,
    ) -> None:
        subscription = state.subscription
        item = EventInboxItem(
            kind=kind,
            subscription_key=subscription.key,
            server_name=subscription.server_name,
            name=subscription.name,
            occurrence=occurrence,
            detail=detail,
        )
        self._inbox.append(item)
        _trace_event("queued", item)
        if len(self._inbox) > self._max_inbox:
            dropped = self._inbox.pop(0)
            _trace_event("dropped", dropped)
            self._overflow[dropped.subscription_key] = replace(
                dropped,
                kind="gap",
                occurrence=None,
                detail=(
                    "The inbox was full and older events were dropped. "
                    "Read current state with tools if it matters."
                ),
            )
        if subscription.wake:
            self._wake.set()
        for listener in self._listeners:
            try:
                listener(item)
            except Exception:
                logger.warning("Event inbox listener failed", exc_info=True)
