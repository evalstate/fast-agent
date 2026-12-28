from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Self, TypeVar

from fast_agent.constants import (
    DEFAULT_GENERIC_STREAM_START_TIMEOUT,
    DEFAULT_GENERIC_STREAMING_TIMEOUT,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterable, Awaitable, Callable

    from fast_agent.llm.request_params import RequestParams

T = TypeVar("T")

STREAM_GAP_OBSERVATION_THRESHOLD_SECONDS: Final = 10.0


@dataclass(frozen=True, slots=True)
class StreamTiming:
    events_received: int
    first_event_wait_seconds: float | None
    max_inter_event_wait_seconds: float | None
    inter_event_waits_over_threshold: int
    timed_out_wait_seconds: float | None


def stream_timing_payload(
    timing: StreamTiming,
    *,
    timed_out: bool,
) -> dict[str, int | float | bool | None]:
    """Render stream timing for structured logs and diagnostics channels."""

    def milliseconds(seconds: float | None) -> float | None:
        return round(seconds * 1000.0, 2) if seconds is not None else None

    payload: dict[str, int | float | bool | None] = {
        "events_received": timing.events_received,
        "first_event_wait_ms": milliseconds(timing.first_event_wait_seconds),
        "max_inter_event_wait_ms": milliseconds(timing.max_inter_event_wait_seconds),
        "inter_event_waits_over_10s": timing.inter_event_waits_over_threshold,
        "timed_out": timed_out,
    }
    if timed_out:
        payload["timed_out_wait_ms"] = milliseconds(timing.timed_out_wait_seconds)
    return payload


class StreamIdleTimeoutError(TimeoutError):
    """Raised when an established provider stream stops producing events."""

    def __init__(self, timeout_seconds: float, *, events_received: int) -> None:
        super().__init__(f"No stream events were received for {timeout_seconds} seconds.")
        self.timeout_seconds = timeout_seconds
        self.events_received = events_received


class ToolInputRunawayError(RuntimeError):
    """Raised when one streamed tool call's input exceeds the model's delta limit.

    The attempt is abandoned and retried like other provider stream failures.
    """

    def __init__(
        self,
        *,
        tool_name: str | None,
        limit: int,
        deltas: int,
        chars: int,
        whitespace_only_deltas: int,
    ) -> None:
        super().__init__(
            f"Streamed input for tool {tool_name or '<unknown>'!r} exceeded {limit} deltas "
            f"({chars} characters, {whitespace_only_deltas} whitespace-only deltas); "
            "abandoning the runaway attempt."
        )
        self.tool_name = tool_name
        self.limit = limit
        self.deltas = deltas
        self.chars = chars
        self.whitespace_only_deltas = whitespace_only_deltas


class _IdleTimeoutAsyncStream(AsyncIterator[T]):
    """Apply an idle timeout between provider events while preserving stream helpers."""

    def __init__(
        self,
        stream: "AsyncIterable[T]",
        *,
        idle_timeout_seconds: float | None,
        first_event_timeout_seconds: float | None = None,
        is_startup_event: "Callable[[T], bool] | None" = None,
        monotonic: "Callable[[], float]" = time.monotonic,
    ) -> None:
        self._stream = stream
        self._iterator = stream.__aiter__()
        self._idle_timeout_seconds = idle_timeout_seconds
        self._startup_remaining = first_event_timeout_seconds
        self._is_startup_event = is_startup_event
        self._monotonic = monotonic
        self._events_received = 0
        self._first_event_wait_seconds: float | None = None
        self._max_inter_event_wait_seconds: float | None = None
        self._inter_event_waits_over_threshold = 0
        self._timed_out_wait_seconds: float | None = None

    def __aiter__(self) -> Self:
        return self

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    @property
    def timing(self) -> StreamTiming:
        return StreamTiming(
            events_received=self._events_received,
            first_event_wait_seconds=self._first_event_wait_seconds,
            max_inter_event_wait_seconds=self._max_inter_event_wait_seconds,
            inter_event_waits_over_threshold=self._inter_event_waits_over_threshold,
            timed_out_wait_seconds=self._timed_out_wait_seconds,
        )

    async def __anext__(self) -> T:
        wait_started = self._monotonic()
        next_event = self._iterator.__anext__()
        active_timeout = self._startup_remaining
        if active_timeout is None:
            active_timeout = self._idle_timeout_seconds
        if active_timeout is None:
            event = await next_event
        else:
            try:
                event = await asyncio.wait_for(
                    next_event,
                    timeout=active_timeout,
                )
            except asyncio.TimeoutError as exc:
                self._timed_out_wait_seconds = self._monotonic() - wait_started
                raise StreamIdleTimeoutError(
                    active_timeout,
                    events_received=self._events_received,
                ) from exc

        wait_seconds = self._monotonic() - wait_started
        if self._startup_remaining is not None:
            # Lifecycle events can precede prefill. Share one startup budget across
            # them, never shortening the ordinary per-event idle allowance.
            if (
                self._is_startup_event is not None
                and self._idle_timeout_seconds is not None
                and self._startup_remaining > self._idle_timeout_seconds
                and self._is_startup_event(event)
            ):
                self._startup_remaining = max(
                    self._idle_timeout_seconds, self._startup_remaining - wait_seconds
                )
            else:
                self._startup_remaining = None
        if self._events_received == 0:
            self._first_event_wait_seconds = wait_seconds
        else:
            self._max_inter_event_wait_seconds = max(
                self._max_inter_event_wait_seconds or 0.0,
                wait_seconds,
            )
            if wait_seconds > STREAM_GAP_OBSERVATION_THRESHOLD_SECONDS:
                self._inter_event_waits_over_threshold += 1
        self._events_received += 1
        return event


def with_stream_idle_timeout(
    stream: "AsyncIterable[T]",
    *,
    idle_timeout_seconds: float | None,
    first_event_timeout_seconds: float | None = None,
    is_startup_event: "Callable[[T], bool] | None" = None,
    monotonic: "Callable[[], float]" = time.monotonic,
) -> "_IdleTimeoutAsyncStream[T]":
    """Return a stream iterator that times out only between provider events."""

    return _IdleTimeoutAsyncStream(
        stream,
        idle_timeout_seconds=idle_timeout_seconds,
        first_event_timeout_seconds=first_event_timeout_seconds,
        is_startup_event=is_startup_event,
        monotonic=monotonic,
    )


async def await_stream_start(
    awaitable: "Awaitable[T]",
    *,
    timeout_seconds: float | None,
    timeout_message: str,
) -> T:
    """Await stream startup with the same timeout semantics as stream idleness."""

    if timeout_seconds is None:
        return await awaitable
    try:
        return await asyncio.wait_for(awaitable, timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        raise TimeoutError(timeout_message) from exc


@asynccontextmanager
async def enter_stream_with_timeout(
    stream_context: Any,
    *,
    timeout_seconds: float | None,
    timeout_message: str,
) -> "AsyncGenerator[Any]":
    """Enter an async stream context with a startup timeout."""

    stream = await await_stream_start(
        stream_context.__aenter__(),
        timeout_seconds=timeout_seconds,
        timeout_message=timeout_message,
    )
    try:
        yield stream
    except BaseException as exc:
        suppress = await stream_context.__aexit__(type(exc), exc, exc.__traceback__)
        if not suppress:
            raise
    else:
        await stream_context.__aexit__(None, None, None)


def apply_extended_stream_idle_timeout(params: "RequestParams") -> "RequestParams":
    """Apply the 300s mid-stream idle floor when ``streaming_timeout`` is unconfigured."""
    if (
        "streaming_timeout" not in params.model_fields_set
        and params.streaming_timeout is not None
        and params.streaming_timeout < DEFAULT_GENERIC_STREAMING_TIMEOUT
    ):
        updated = params.model_copy(update={"streaming_timeout": DEFAULT_GENERIC_STREAMING_TIMEOUT})
        updated.model_fields_set.discard("streaming_timeout")
        return updated
    return params


def resolve_extended_stream_start_timeout(params: "RequestParams") -> float | None:
    """Apply the 600s TTFT/stream-start floor when ``streaming_timeout`` is unconfigured."""
    timeout = params.streaming_timeout
    if (
        "streaming_timeout" not in params.model_fields_set
        and timeout is not None
        and timeout < DEFAULT_GENERIC_STREAM_START_TIMEOUT
    ):
        return DEFAULT_GENERIC_STREAM_START_TIMEOUT
    return timeout
