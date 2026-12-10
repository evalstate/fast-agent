"""Unit tests for FrameScheduler pacing, overrun backoff, and note_rendered()."""

from __future__ import annotations

import asyncio

import pytest

from fast_agent.ui.live.frame_scheduler import FrameScheduler


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.asyncio
async def test_frame_scheduler_overrun_pacing_stamps_after_callback_and_caps_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overrunning frames stamp _last_flush_at after completion and back off to 2x duration (<=100ms)."""
    clock = _FakeClock(10.0)
    render_duration = 0.035
    calls = 0

    def _slow_render() -> None:
        nonlocal calls
        calls += 1
        clock.advance(render_duration)

    scheduler = FrameScheduler(_slow_render, interval_s=0.016, clock=clock)
    loop = asyncio.get_running_loop()
    scheduled_delays: list[float] = []
    orig_call_later = loop.call_later
    orig_call_soon = loop.call_soon

    def _spy_call_later(delay: float, callback, *args, **kwargs):
        if callback == scheduler._on_timer:
            scheduled_delays.append(delay)
        return orig_call_later(delay, callback, *args, **kwargs)

    def _spy_call_soon(callback, *args, **kwargs):
        if callback == scheduler._on_timer:
            scheduled_delays.append(0.0)
        return orig_call_soon(callback, *args, **kwargs)

    monkeypatch.setattr(loop, "call_later", _spy_call_later)
    monkeypatch.setattr(loop, "call_soon", _spy_call_soon)

    try:
        # First mark_dirty schedules immediately (delay 0.0) and runs on next loop turn.
        scheduler.mark_dirty()
        assert scheduled_delays == [0.0]
        await asyncio.sleep(0)
        assert calls == 1
        assert scheduler.last_render_duration == pytest.approx(0.035)

        # Immediately marking dirty after a 35ms overrun must NOT schedule at 0.0;
        # it yields 2 * 0.035 = 0.070s of idle time to the event loop.
        scheduler.mark_dirty()
        assert len(scheduled_delays) == 2
        assert scheduled_delays[-1] == pytest.approx(0.070)

        # Cancel pending timer and simulate a severe 80ms overrun -> capped at 100ms (0.1s).
        render_duration = 0.080
        scheduler.flush_now()
        assert calls == 2
        assert scheduler.last_render_duration == pytest.approx(0.080)

        scheduler.mark_dirty()
        assert scheduled_delays[-1] == pytest.approx(0.1)

        # Fast render (2ms) returns to min interval_s (16ms).
        render_duration = 0.002
        scheduler.flush_now()
        assert calls == 3
        assert scheduler.last_render_duration == pytest.approx(0.002)

        scheduler.mark_dirty()
        assert scheduled_delays[-1] == pytest.approx(0.016)
    finally:
        scheduler.close()


@pytest.mark.asyncio
async def test_frame_scheduler_note_rendered_suppresses_immediate_duplicate_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """note_rendered() cancels stale dirty timers, stamps completion, and paces subsequent dirties."""
    clock = _FakeClock(50.0)
    calls = 0

    def _on_render() -> None:
        nonlocal calls
        calls += 1

    scheduler = FrameScheduler(_on_render, interval_s=0.016, clock=clock)
    loop = asyncio.get_running_loop()
    scheduled_delays: list[float] = []
    orig_call_later = loop.call_later
    orig_call_soon = loop.call_soon

    def _spy_call_later(delay: float, callback, *args, **kwargs):
        if callback == scheduler._on_timer:
            scheduled_delays.append(delay)
        return orig_call_later(delay, callback, *args, **kwargs)

    def _spy_call_soon(callback, *args, **kwargs):
        if callback == scheduler._on_timer:
            scheduled_delays.append(0.0)
        return orig_call_soon(callback, *args, **kwargs)

    monkeypatch.setattr(loop, "call_later", _spy_call_later)
    monkeypatch.setattr(loop, "call_soon", _spy_call_soon)

    try:
        # Mark dirty, then perform an external synchronous redraw via note_rendered().
        scheduler.mark_dirty()
        assert scheduler.is_dirty is True
        scheduler.note_rendered()
        assert scheduler.is_dirty is False
        assert scheduler.last_render_duration == 0.0

        # The cancelled timer must not fire.
        await asyncio.sleep(0)
        assert calls == 0

        # Immediate mark_dirty() after note_rendered() paces at interval_s (16ms), not 0ms.
        scheduler.mark_dirty()
        assert scheduled_delays[-1] == pytest.approx(0.016)

        # note_rendered(duration=0.04) paces subsequent mark_dirty() at 2 * 0.04 = 0.08s.
        scheduler.note_rendered(duration=0.04)
        assert scheduler.last_render_duration == pytest.approx(0.04)
        scheduler.mark_dirty()
        assert scheduled_delays[-1] == pytest.approx(0.08)

        # note_rendered(duration=0.09) caps pacing at 0.1s.
        scheduler.note_rendered(duration=0.09)
        scheduler.mark_dirty()
        assert scheduled_delays[-1] == pytest.approx(0.1)
    finally:
        scheduler.close()
