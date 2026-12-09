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
    from collections.abc import Callable


class FrameScheduler:
    """Coalesce rapid ``mark_dirty()`` calls into at most one render per ``interval_s``."""

    def __init__(
        self,
        render_callback: Callable[[], None],
        *,
        interval_s: float = 0.016,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._render_callback = render_callback
        self._interval_s = max(0.0, float(interval_s))
        self._clock = clock
        self._dirty: bool = False
        self._last_flush_at: float | None = None
        self._handle: asyncio.Handle | None = None

    @property
    def is_dirty(self) -> bool:
        return self._dirty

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
            delay = max(0.0, (self._last_flush_at + self._interval_s) - now)

        if delay <= 0.0:
            self._handle = loop.call_soon(self._on_timer)
        else:
            self._handle = loop.call_later(delay, self._on_timer)

    def _on_timer(self) -> None:
        self._handle = None
        if not self._dirty:
            return
        self._dirty = False
        self._last_flush_at = self._clock()
        self._render_callback()

    def flush_now(self) -> bool:
        """Cancel any pending timer, clear dirty state, and render immediately."""
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None
        self._dirty = False
        self._last_flush_at = self._clock()
        self._render_callback()
        return True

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
