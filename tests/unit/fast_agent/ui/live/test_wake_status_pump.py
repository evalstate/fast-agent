"""The idle pump keeps the external-wake indicator in step with the agent's subscriptions."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from types import SimpleNamespace
from typing import Any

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


@pytest.mark.asyncio
async def test_finding9_wake_pump_revalidates_agent_before_draining() -> None:
    from mcp.types import TextContent

    from fast_agent.types import PromptMessageExtended
    from fast_agent.ui.live.controller import background_wake_pump

    class _Wake:
        def __init__(self, label: str) -> None:
            self.label = label
            self.ready = asyncio.Event()
            self.wait_entered = asyncio.Event()
            self.calls = 0

        async def wait_for_wake(self) -> None:
            self.wait_entered.set()
            await self.ready.wait()

        def take_wake_messages(self) -> list[PromptMessageExtended]:
            self.calls += 1
            self.ready.clear()
            return [
                PromptMessageExtended(
                    role="user",
                    content=[TextContent(type="text", text=f"{self.label}-only event data")],
                )
            ]

        def record_wake_turn(self) -> None:
            pass

    wa, wb = _Wake("A"), _Wake("B")
    agents = {name: SimpleNamespace(background_wake=w) for name, w in [("A", wa), ("B", wb)]}
    provider = SimpleNamespace(_agent=agents.__getitem__)
    active = "A"
    delivered: list[tuple[str, Any]] = []
    b_received = asyncio.Event()

    def dispatch(payload: Any) -> None:
        delivered.append((active, payload))
        if active == "B":
            b_received.set()

    pump = asyncio.create_task(
        background_wake_pump(
            prompt_provider=provider,
            get_agent_name=lambda: active,
            is_idle=lambda: True,
            dispatch_wake_payload=dispatch,
        )
    )
    try:
        await asyncio.wait_for(wa.wait_entered.wait(), timeout=2.0)
        # Switch active agent to B while pump is awaiting A's wake, then fire A's wake.
        active = "B"
        wa.ready.set()
        # Pump must NOT drain A or deliver A's message to B; it must move on to await B.
        await asyncio.wait_for(wb.wait_entered.wait(), timeout=2.0)
        assert wa.calls == 0
        assert wa.ready.is_set()
        assert delivered == []

        # B's own wake still delivers cleanly to B.
        wb.ready.set()
        await asyncio.wait_for(b_received.wait(), timeout=2.0)
        assert len(delivered) == 1
        assert delivered[0][0] == "B"
        assert delivered[0][1].first_text() == "B-only event data"
        assert wa.calls == 0
    finally:
        pump.cancel()
        with suppress(asyncio.CancelledError):
            await pump


@pytest.mark.asyncio
async def test_finding9_wake_pump_revalidates_agent_object_identity_on_replacement() -> None:
    from mcp.types import TextContent

    from fast_agent.types import PromptMessageExtended
    from fast_agent.ui.live.controller import background_wake_pump

    class _Wake:
        def __init__(self, label: str) -> None:
            self.label = label
            self.ready = asyncio.Event()
            self.wait_entered = asyncio.Event()
            self.calls = 0

        async def wait_for_wake(self) -> None:
            self.wait_entered.set()
            await self.ready.wait()

        def take_wake_messages(self) -> list[PromptMessageExtended]:
            self.calls += 1
            self.ready.clear()
            return [
                PromptMessageExtended(
                    role="user",
                    content=[TextContent(type="text", text=self.label)],
                )
            ]

        def record_wake_turn(self) -> None:
            pass

    w_old, w_new = _Wake("old"), _Wake("new")
    current_agent = SimpleNamespace(background_wake=w_old)
    provider = SimpleNamespace(_agent=lambda _name: current_agent)
    delivered: list[Any] = []

    pump = asyncio.create_task(
        background_wake_pump(
            prompt_provider=provider,
            get_agent_name=lambda: "same-name",
            is_idle=lambda: True,
            dispatch_wake_payload=delivered.append,
        )
    )
    try:
        await asyncio.wait_for(w_old.wait_entered.wait(), timeout=2.0)
        # Replace the agent object under the same name before old wake fires.
        current_agent = SimpleNamespace(background_wake=w_new)
        w_old.ready.set()
        await asyncio.wait_for(w_new.wait_entered.wait(), timeout=2.0)
        assert w_old.calls == 0
        assert delivered == []
    finally:
        pump.cancel()
        with suppress(asyncio.CancelledError):
            await pump
