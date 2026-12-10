"""The idle pump keeps the external-wake indicator in step with the agent's subscriptions."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from types import SimpleNamespace

import pytest

from fast_agent.mcp.background_wake import BackgroundWaitItem, BackgroundWake
from fast_agent.ui.live.controller import idle_cache_and_wake_status_pump
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer


class _Waits:
    def __init__(self) -> None:
        self.items: tuple[BackgroundWaitItem, ...] = ()

    def active_wait_items(self) -> tuple[BackgroundWaitItem, ...]:
        return self.items


@pytest.mark.asyncio
async def test_indicator_clears_when_subscriptions_are_reset_while_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HC_TERMINAL_ID", raising=False)
    waits = _Waits()
    waits.items = (BackgroundWaitItem(kind="event", label="playground/system.pulse"),)
    wake = BackgroundWake()
    wake.register_source(waits)  # ty: ignore[invalid-argument-type]
    agent = SimpleNamespace(background_wake=wake, llm=None)
    provider = SimpleNamespace(_agent=lambda _name: agent)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)

    pump = asyncio.create_task(
        idle_cache_and_wake_status_pump(
            prompt_provider=provider,
            reducer=reducer,
            get_agent_name=lambda: "agent",
            is_idle=lambda: True,
        )
    )
    try:
        await asyncio.sleep(0.1)
        assert store.world.external_wake_active is True
        assert store.world.external_wake_summary == "1 ev"

        waits.items = ()  # e.g. /session resume into a session without events
        await asyncio.sleep(0.6)
        assert store.world.external_wake_active is False
    finally:
        pump.cancel()
        with suppress(asyncio.CancelledError):
            await pump
