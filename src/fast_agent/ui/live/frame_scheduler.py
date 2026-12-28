"""Coalescing frame scheduler for live stream redraws.

Decouples high-frequency store notifications (e.g. token deltas during LLM
streaming) from synchronous TTY writes by coalescing bursts into bounded
``interval_s`` frames on the active ``asyncio`` event loop.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import contextvars
    from collections.abc import Callable


_MAX_OVERRUN_INTERVAL_S = 0.1


class FrameScheduler:
    """Coalesce rapid ``mark_dirty()`` calls into at most one render per ``interval_s``."""

    def __init__(
        self,
        render_callback: Callable[[], None],
        *,
        interval_s: float = 0.016,
        clock: Callable[[], float] = time.monotonic,
        context: contextvars.Context | None = None,
    ) -> None:
        self._render_callback = render_callback
        self._min_interval_s = max(0.0, float(interval_s))
        self._clock = clock
        self._context: contextvars.Context | None = context
        self._dirty: bool = False
        self._last_flush_at: float | None = None
        self._last_render_duration: float = 0.0
        self._handle: asyncio.Handle | None = None

    def set_context(self, context: contextvars.Context | None) -> None:
        """Bind scheduled timer callbacks to ``context`` (or ``None`` for caller context)."""
        self._context = context

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    @property
    def last_render_duration(self) -> float:
        return self._last_render_duration

    def mark_dirty(self) -> None:
        """Mark the frame dirty and schedule an async flush if a loop is running.

        Never invokes ``render_callback`` synchronously so streaming callbacks
        cannot block on TTY writes.
        """
        self._dirty = True
        if self._handle is not None and not self._handle.cancelled():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        if self._last_flush_at is None:
            delay = 0.0
        else:
            now = self._clock()
            pacing_interval = max(
                self._min_interval_s,
                min(_MAX_OVERRUN_INTERVAL_S, 2.0 * self._last_render_duration),
            )
            delay = max(0.0, (self._last_flush_at + pacing_interval) - now)

        ctx = self._context.copy() if self._context is not None else None
        if delay <= 0.0:
            self._handle = loop.call_soon(self._on_timer, context=ctx)
        else:
            self._handle = loop.call_later(delay, self._on_timer, context=ctx)

    def _invoke_render(self) -> None:
        started_at = self._clock()
        try:
            self._render_callback()
        finally:
            finished_at = self._clock()
            self._last_flush_at = finished_at
            self._last_render_duration = max(0.0, finished_at - started_at)

    def _on_timer(self) -> None:
        self._handle = None
        if not self._dirty:
            return
        self._dirty = False
        self._invoke_render()

    def flush_now(self) -> bool:
        """Cancel any pending timer, clear dirty state, and render immediately."""
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None
        self._dirty = False
        self._invoke_render()
        return True

    def note_rendered(self, duration: float = 0.0) -> None:
        """Record a synchronous external render so pending and subsequent flushes are paced."""
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None
        self._dirty = False
        self._last_flush_at = self._clock()
        self._last_render_duration = max(0.0, float(duration))

    def flush_if_dirty(self) -> bool:
        """Render immediately only if dirty; otherwise cancel any stale handle."""
        if not self._dirty:
            if self._handle is not None:
                self._handle.cancel()
                self._handle = None
            return False
        return self.flush_now()

    def close(self) -> None:
        """Cancel any pending timer handle and clear dirty state."""
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None
        self._dirty = False
