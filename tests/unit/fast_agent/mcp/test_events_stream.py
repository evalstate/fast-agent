from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from mcp.shared.exceptions import MCPError
from mcp.shared.subscriptions import SUBSCRIPTION_ID_META_KEY
from mcp_types import ErrorData

from fast_agent.mcp.events_extension import (
    EVENTS_FORBIDDEN,
    EventOccurrence,
    EventStreamActive,
    EventStreamFrame,
    EventStreamHeartbeat,
    EventStreamTerminated,
)
from fast_agent.mcp.events_stream import EventStreamOverflowError, EventStreamRouter

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mcp_types import RequestId


def _deliver(router: EventStreamRouter, method: str, frame: EventStreamFrame) -> bool:
    return router.intercept_notification(
        f"notifications/events/{method}",
        frame.model_dump(by_alias=True, exclude_none=True),
    )


def _active(subscription_id: RequestId, cursor: str = "c0") -> EventStreamActive:
    return EventStreamActive(cursor=cursor, meta={SUBSCRIPTION_ID_META_KEY: subscription_id})


def _heartbeat(subscription_id: RequestId, cursor: str) -> EventStreamHeartbeat:
    return EventStreamHeartbeat(cursor=cursor, meta={SUBSCRIPTION_ID_META_KEY: subscription_id})


def _event(subscription_id: RequestId, event_id: str, cursor: str) -> EventOccurrence:
    return EventOccurrence(
        event_id=event_id,
        name="job.status_changed",
        timestamp="2026-11-29T00:00:00Z",
        data={"stage": event_id},
        cursor=cursor,
        meta={SUBSCRIPTION_ID_META_KEY: subscription_id},
    )


@pytest.mark.asyncio
async def test_concurrent_streams_route_by_exact_request_id() -> None:
    router = EventStreamRouter()
    server_closes = asyncio.Event()
    started_ids: list[RequestId] = []
    both_started = asyncio.Event()

    def request() -> Callable[[RequestId], Awaitable[None]]:
        async def send(request_id: RequestId) -> None:
            started_ids.append(request_id)
            if len(started_ids) == 2:
                both_started.set()
            await server_closes.wait()

        return send

    opening_one = asyncio.create_task(router.open(request()))
    opening_two = asyncio.create_task(router.open(request()))
    await asyncio.wait_for(both_started.wait(), timeout=2)
    id_one, id_two = started_ids
    assert id_one != id_two

    assert _deliver(router, "active", _active(id_two, "b0"))
    assert _deliver(router, "active", _active(id_one, "a0"))
    one = await opening_one
    two = await opening_two

    assert _deliver(router, "heartbeat", _heartbeat(id_one, "a1"))
    assert _deliver(router, "heartbeat", _heartbeat(id_two, "b1"))
    assert _deliver(router, "heartbeat", _heartbeat("unknown-99", "c3"))
    assert _deliver(router, "heartbeat", EventStreamHeartbeat(cursor="c4"))
    assert not router.intercept_notification("notifications/tools/list_changed", {})
    server_closes.set()

    assert [frame async for frame in one] == [_active(id_one, "a0"), _heartbeat(id_one, "a1")]
    assert [frame async for frame in two] == [_active(id_two, "b0"), _heartbeat(id_two, "b1")]


@pytest.mark.asyncio
async def test_late_frame_from_cancelled_open_never_claims_next_stream() -> None:
    router = EventStreamRouter()
    first_started = asyncio.Event()
    first_cancelled = asyncio.Event()
    second_started = asyncio.Event()
    server_closes = asyncio.Event()
    first_id: list[RequestId] = []
    second_id: list[RequestId] = []

    async def send_first(request_id: RequestId) -> None:
        first_id.append(request_id)
        first_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            first_cancelled.set()

    async def send_second(request_id: RequestId) -> None:
        second_id.append(request_id)
        second_started.set()
        await server_closes.wait()

    opening_a = asyncio.create_task(router.open(send_first))
    await asyncio.wait_for(first_started.wait(), timeout=2)
    opening_a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await opening_a
    assert first_cancelled.is_set()

    opening_b = asyncio.create_task(router.open(send_second))
    await asyncio.wait_for(second_started.wait(), timeout=2)

    # Late frames for cancelled stream A arrive while stream B is still awaiting its active frame.
    _deliver(router, "active", _active(first_id[0], "stale-a"))
    _deliver(router, "event", _event(first_id[0], "stale-ev", "stale-a1"))
    assert not opening_b.done()

    # Stream B receives only its own frames.
    _deliver(router, "active", _active(second_id[0], "fresh-b"))
    stream_b = await opening_b
    _deliver(router, "event", _event(second_id[0], "fresh-ev", "fresh-b1"))
    server_closes.set()

    assert [frame async for frame in stream_b] == [
        _active(second_id[0], "fresh-b"),
        _event(second_id[0], "fresh-ev", "fresh-b1"),
    ]


@pytest.mark.asyncio
async def test_open_fails_when_the_server_is_silent_or_rejects_the_request() -> None:
    router = EventStreamRouter(open_timeout_seconds=0.01)
    cancelled = asyncio.Event()

    async def silent(request_id: RequestId) -> None:
        del request_id
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    with pytest.raises(TimeoutError):
        await router.open(silent)
    assert cancelled.is_set()

    async def rejects(request_id: RequestId) -> None:
        del request_id
        raise MCPError(-32602, "InvalidParams")

    with pytest.raises(MCPError):
        await router.open(rejects)


@pytest.mark.asyncio
async def test_stream_raises_when_its_request_fails_and_closing_cancels_the_request() -> None:
    router = EventStreamRouter()
    started = asyncio.Event()
    connection_drops = asyncio.Event()
    cancelled = asyncio.Event()
    ids: list[RequestId] = []

    async def drops(request_id: RequestId) -> None:
        ids.append(request_id)
        started.set()
        await connection_drops.wait()
        raise ConnectionError("gone")

    async def held(request_id: RequestId) -> None:
        ids.append(request_id)
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    opening = asyncio.create_task(router.open(drops))
    await asyncio.wait_for(started.wait(), timeout=2)
    _deliver(router, "active", _active(ids[-1]))
    dropped = await opening
    connection_drops.set()
    assert await anext(dropped) == _active(ids[-1])
    with pytest.raises(ConnectionError):
        await anext(dropped)

    started.clear()
    opening = asyncio.create_task(router.open(held))
    await asyncio.wait_for(started.wait(), timeout=2)
    _deliver(router, "active", _active(ids[-1]))
    await (await opening).aclose()
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_multi_event_burst_before_terminated_delivers_all_events_in_wire_order() -> None:
    router = EventStreamRouter()
    started = asyncio.Event()
    server_closes = asyncio.Event()
    ids: list[RequestId] = []

    async def send(request_id: RequestId) -> None:
        ids.append(request_id)
        started.set()
        await server_closes.wait()

    opening = asyncio.create_task(router.open(send))
    await asyncio.wait_for(started.wait(), timeout=2)
    sid = ids[0]
    _deliver(router, "active", _active(sid, "c0"))
    stream = await opening
    assert await anext(stream) == _active(sid, "c0")

    burst = [_event(sid, f"ev-{i}", f"c{i}") for i in range(1, 6)]
    terminated = EventStreamTerminated(
        error=ErrorData(code=EVENTS_FORBIDDEN, message="Revoked"),
        meta={SUBSCRIPTION_ID_META_KEY: sid},
    )
    for ev in burst:
        _deliver(router, "event", ev)
    _deliver(router, "terminated", terminated)
    server_closes.set()

    assert [frame async for frame in stream] == [*burst, terminated]


@pytest.mark.asyncio
async def test_stream_overflow_preserves_accepted_prefix_then_raises_and_cancels() -> None:
    router = EventStreamRouter(max_frames=2)
    started = asyncio.Event()
    cancelled = asyncio.Event()
    ids: list[RequestId] = []

    async def held(request_id: RequestId) -> None:
        ids.append(request_id)
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    opening = asyncio.create_task(router.open(held))
    await asyncio.wait_for(started.wait(), timeout=2)
    sid = ids[0]
    active = _active(sid, "c0")
    ev1 = _event(sid, "ev-1", "c1")
    ev2 = _event(sid, "ev-2", "c2")

    _deliver(router, "active", active)
    stream = await opening
    _deliver(router, "event", ev1)
    # 3rd frame exceeds max_frames=2: preserves [active, ev1], cancels request, then raises.
    _deliver(router, "event", ev2)

    assert await anext(stream) == active
    assert await anext(stream) == ev1
    with pytest.raises(EventStreamOverflowError):
        await anext(stream)
    await asyncio.wait_for(cancelled.wait(), timeout=2)


@pytest.mark.asyncio
async def test_router_notifies_transport_hook_for_routed_non_heartbeat_frames() -> None:
    observed: list[str] = []
    router = EventStreamRouter(on_notification=observed.append)
    server_closes = asyncio.Event()
    ids: list[RequestId] = []
    started = asyncio.Event()

    async def send(request_id: RequestId) -> None:
        ids.append(request_id)
        started.set()
        await server_closes.wait()

    opening = asyncio.create_task(router.open(send))
    await asyncio.wait_for(started.wait(), timeout=2)
    sid = ids[0]

    _deliver(router, "active", _active(sid, "c0"))
    stream = await opening
    _deliver(router, "heartbeat", _heartbeat(sid, "c0"))
    _deliver(router, "event", _event(sid, "ev-1", "c1"))
    _deliver(router, "event", _event("unknown-sub", "ev-ignored", "c9"))
    _deliver(
        router,
        "terminated",
        EventStreamTerminated(
            error=ErrorData(code=EVENTS_FORBIDDEN, message="Revoked"),
            meta={SUBSCRIPTION_ID_META_KEY: sid},
        ),
    )
    server_closes.set()
    _ = [frame async for frame in stream]

    assert observed == [
        "notifications/events/active",
        "notifications/events/event",
        "notifications/events/terminated",
    ]
