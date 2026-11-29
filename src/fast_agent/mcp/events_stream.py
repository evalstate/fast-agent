"""Client-side streams for MCP Events push delivery (SEP-3415 ``events/stream``)."""

from __future__ import annotations

import asyncio
import itertools
from collections import deque
from collections.abc import Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from mcp.client.extension import ClientExtension
from mcp.shared.dispatcher import as_request_id, coerce_request_id
from mcp.shared.subscriptions import SUBSCRIPTION_ID_META_KEY
from pydantic import ValidationError

from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.events_extension import (
    EVENT_STREAM_NOTIFICATIONS,
    EVENTS_EXTENSION,
    EventStreamFrame,
    EventStreamHeartbeat,
    EventStreamTerminated,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mcp_types import RequestId

logger = get_logger(__name__)

STREAM_OPEN_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_STREAM_FRAMES = 1024


class EventStreamOverflowError(RuntimeError):
    """Raised when a push stream buffers more unread frames than its bound."""


class EventStream:
    """One open ``events/stream`` request, as an async iterator of its messages.

    Iteration ends when the server closes the stream, and raises what the
    request raised when it failed. ``aclose`` cancels the request, which ends
    the subscription on the server.
    """

    def __init__(self, *, max_frames: int = DEFAULT_MAX_STREAM_FRAMES) -> None:
        if max_frames <= 0:
            raise ValueError("max_frames must be greater than 0")
        self.request: asyncio.Future[object] | None = None
        self.frames: deque[EventStreamFrame] = deque()
        self._max_frames = max_frames
        self._overflowed = False
        self._closed = False
        self._on_close: Callable[[], None] | None = None
        self.changed = asyncio.Event()

    def attach_request(self, request: asyncio.Future[object]) -> None:
        self.request = request
        request.add_done_callback(self._on_request_done)

    def _on_request_done(self, _: asyncio.Future[object]) -> None:
        self._finish_route()
        self.changed.set()

    def set_on_close(self, callback: Callable[[], None]) -> None:
        self._on_close = callback

    def has_pending(self) -> bool:
        return bool(self.frames) or self._overflowed

    def push(self, frame: EventStreamFrame) -> None:
        if self._closed or self._overflowed:
            return
        if len(self.frames) >= self._max_frames and not isinstance(frame, EventStreamTerminated):
            self._overflowed = True
            if self.request is not None:
                self.request.cancel()
            self.changed.set()
            return
        self.frames.append(frame)
        self.changed.set()

    def _finish_route(self) -> None:
        if self._on_close is not None:
            callback, self._on_close = self._on_close, None
            callback()

    def __aiter__(self) -> EventStream:
        return self

    async def __anext__(self) -> EventStreamFrame:
        while True:
            if self.frames:
                return self.frames.popleft()
            if self._overflowed:
                self._finish_route()
                raise EventStreamOverflowError(
                    f"Event stream buffer exceeded {self._max_frames} queued frames"
                )
            if self.request is not None and self.request.done():
                self._finish_route()
                if not self.request.cancelled():
                    self.request.result()
                raise StopAsyncIteration
            self.changed.clear()
            await self.changed.wait()

    async def aclose(self) -> None:
        self._closed = True
        self._finish_route()
        if self.request is not None:
            self.request.cancel()
            await asyncio.gather(self.request, return_exceptions=True)


class EventStreamRouter(ClientExtension):
    """Advertise the Events extension and route push notifications in wire order.

    Each stream is registered under its caller-minted JSON-RPC request id
    before ``events/stream`` is sent. Incoming ``notifications/events/*``
    frames are intercepted synchronously on the dispatcher's receive loop so
    events, heartbeats, active notices, and termination stay in wire order
    with each other and with the stream's final response.
    """

    identifier = EVENTS_EXTENSION

    def __init__(
        self,
        *,
        open_timeout_seconds: float = STREAM_OPEN_TIMEOUT_SECONDS,
        max_frames: int = DEFAULT_MAX_STREAM_FRAMES,
        on_notification: Callable[[str], None] | None = None,
    ) -> None:
        self._open_timeout_seconds = open_timeout_seconds
        self._max_frames = max_frames
        self._on_notification = on_notification
        self._next_id = itertools.count(1)
        self._streams: dict[RequestId, EventStream] = {}

    def _unregister(self, subscription_id: RequestId, stream: EventStream) -> None:
        if self._streams.get(subscription_id) is stream:
            self._streams.pop(subscription_id, None)

    def intercept_notification(self, method: str, params: Mapping[str, Any] | None) -> bool:
        """Synchronously route one ``notifications/events/*`` frame in receive order."""
        frame_type = EVENT_STREAM_NOTIFICATIONS.get(method)
        if frame_type is None:
            return False
        if not isinstance(params, Mapping):
            return True
        meta = params.get("_meta")
        if not isinstance(meta, Mapping):
            return True
        raw_id = as_request_id(meta.get(SUBSCRIPTION_ID_META_KEY))
        if raw_id is None:
            return True
        subscription_id = coerce_request_id(raw_id)
        stream = self._streams.get(subscription_id)
        if stream is None:
            return True
        try:
            frame = frame_type.model_validate(params)
        except ValidationError:
            logger.debug(f"Ignoring malformed {method} notification", exc_info=True)
            return True
        stream.push(frame)
        if self._on_notification is not None and not isinstance(frame, EventStreamHeartbeat):
            with suppress(Exception):
                self._on_notification(method)
        return True

    async def open(self, send: Callable[[RequestId], Awaitable[object]]) -> EventStream:
        """Send an ``events/stream`` request and return its stream once a message arrives.

        Raises what the request raises when the server rejects it, and
        ``TimeoutError`` when the server stays silent.
        """
        request_id: RequestId = f"events-stream-{next(self._next_id)}"
        stream = EventStream(max_frames=self._max_frames)
        self._streams[request_id] = stream
        stream.set_on_close(lambda: self._unregister(request_id, stream))
        stream.attach_request(asyncio.ensure_future(send(request_id)))
        try:
            async with asyncio.timeout(self._open_timeout_seconds):
                await stream.changed.wait()
            if not stream.has_pending():
                assert stream.request is not None
                await stream.request
                raise RuntimeError("The server closed the event stream before any message")
        except BaseException:
            await stream.aclose()
            raise
        return stream
