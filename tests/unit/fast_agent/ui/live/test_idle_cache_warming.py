"""Exercise idle-to-foreground ownership through the live runner with no network."""

from __future__ import annotations

import asyncio
import io
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest

from fast_agent.config import CacheWarmSettings
from fast_agent.core.cache_warmer import CacheWarmer
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.ui.live import background_monitor, controller, runner, stream_session
from fast_agent.ui.live.command_io import LiveCommandIO, LiveSlashOutcome
from fast_agent.ui.live.model import BoundWakePayload, LifecycleNoticeItem, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.stream_session import StreamSession

if TYPE_CHECKING:
    from fast_agent.core.cache_warmer import WarmableAgent
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended


def _usage(cost: float, *, age_seconds: float = 0) -> TurnUsage:
    return TurnUsage(
        provider=Provider.OPENAI,
        usage_schema=UsageSchema.OPENAI_CHAT,
        model="test",
        prompt=PromptTokenUsage(total=100),
        completion=CompletionTokenUsage(total=20),
        cost_usd=cost,
        timestamp=time.time() - age_seconds,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["user", "wake_after_failed_ping", "cancel_and_retry"])
async def test_idle_ping_drains_before_foreground_stream_and_accounting(
    scenario: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    warming = asyncio.Event()
    finish_ping = asyncio.Event()
    sent = asyncio.Event()
    warm_cleared = asyncio.Event()
    turn_began = asyncio.Event()
    busy_inventory_sampled = asyncio.Event()
    warm_reports: list[str | None] = []
    heard: list[StreamChunk] = []

    class FakeLLM(PassthroughLLM):
        async def _warm_cache_request(self, *args: Any, **kwargs: Any) -> None:
            warming.set()
            await finish_ping.wait()
            self.usage_accumulator.add_turn(_usage(0.20))
            if scenario == "wake_after_failed_ping":
                raise RuntimeError("warm request failed after recording usage")

        async def _apply_prompt_provider_specific(
            self, *args: Any, **kwargs: Any
        ) -> PromptMessageExtended:
            self._notify_stream_listeners(StreamChunk(text="real delta"))
            self.usage_accumulator.add_turn(_usage(0.30))
            return await super()._apply_prompt_provider_specific(*args, **kwargs)

    llm = FakeLLM()
    llm.add_stream_listener(heard.append)
    llm.usage_accumulator.add_turn(_usage(0.10, age_seconds=120))

    async def warm(*_: Any) -> TurnUsage:
        return await llm.warm_cache([Prompt.user("idle history")])

    agent = SimpleNamespace(
        name="agent",
        context=SimpleNamespace(
            config=SimpleNamespace(cache_warm=CacheWarmSettings(interval_seconds=60))
        ),
        llm=llm,
        usage_accumulator=llm.usage_accumulator,
        warm_prompt_cache=warm,
        message_history=[],
    )
    agent.cache_warmer = CacheWarmer(cast("WarmableAgent", agent))
    agent.cache_warmer.arm(120)
    provider = SimpleNamespace(_agent=lambda _: agent, registered_agents=lambda: {"agent": agent})

    async def send(_message: Any, _agent_name: str) -> str:
        sent.set()
        await llm.generate([Prompt.user("foreground")])
        return "ok"

    def report_warm(summary: str | None) -> None:
        if summary is None and any(warm_reports):
            warm_cleared.set()
        warm_reports.append(summary)

    class FakeTTY(io.StringIO):
        def isatty(self) -> bool:
            return True

    output = FakeTTY()
    inputs: asyncio.Queue[bytes | None] = asyncio.Queue()
    hosts: list[StreamSession] = []

    def make_host(store: SessionActivityStore, **kwargs: Any) -> StreamSession:
        def on_change(_version: int) -> None:
            if store.active_turn is not None:
                turn_began.set()

        store.subscribe(on_change)
        kwargs.update(
            input_queue=inputs,
            renderer=PrimaryStreamRenderer(output, cols=90, rows=34),
            output_stream=output,
        )
        host = StreamSession(store, **kwargs)
        hosts.append(host)
        return host

    def attachments() -> background_monitor.hc.HcAttachments:
        if hosts and hosts[0].is_turn_active:
            busy_inventory_sampled.set()
        return background_monitor.hc.HcAttachments()

    monkeypatch.delenv("HC_TERMINAL_ID", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr("sys.stdout", output)
    monkeypatch.setattr(stream_session, "StreamSession", make_host)
    monkeypatch.setattr(background_monitor.hc, "refresh_hc_attachments", AsyncMock())
    monkeypatch.setattr(background_monitor.hc, "current_hc_attachments", attachments)
    monkeypatch.setattr(background_monitor, "report_session_attached", lambda _: None)
    monkeypatch.setattr(background_monitor, "report_session_warm", report_warm)

    async def drive() -> None:
        try:
            await warming.wait()
            host = hosts[0]
            if scenario == "wake_after_failed_ping":
                host.dispatch_wake_payload(
                    BoundWakePayload(payload=Prompt.user("automated"), target_agent="agent")
                )
            else:
                await inputs.put(b"user message\r")
            await turn_began.wait()
            assert not sent.is_set()
            await warm_cleared.wait()
            assert not sent.is_set()

            if scenario == "wake_after_failed_ping":
                # Keep the ping blocked until the old idle plan is retired.
                await busy_inventory_sampled.wait()
            if scenario == "cancel_and_retry":
                cancelled_turn = host._active_turn_task
                assert cancelled_turn is not None and host.cancel_active_turn()
                with pytest.raises(asyncio.CancelledError):
                    await cancelled_turn
                assert not sent.is_set()
                assert len(llm.usage_accumulator.turns) == 1
                turn_began.clear()
                await inputs.put(b"retry\r")
                await turn_began.wait()
                assert not sent.is_set()

            turn_task = host._active_turn_task
            assert turn_task is not None
            finish_ping.set()
            await turn_task
            turn = host.store.turns[-1]
            assert turn.receipt is not None and turn.receipt.cost_usd == pytest.approx(0.30)
            assert len(turn.hops) == 1 and turn.hops[0].ttft_s is not None
            assert [chunk.text for chunk in heard if chunk.event == "delta"] == ["real delta"]
            if scenario == "wake_after_failed_ping":
                assert any(
                    isinstance(item, LifecycleNoticeItem) and "warm request failed" in item.message
                    for item in turn.items
                )
        finally:
            finish_ping.set()
            await inputs.put(None)

    async with asyncio.timeout(5), asyncio.TaskGroup() as group:
        group.create_task(drive())
        result = await runner.run_live_interactive(
            prompt_provider=provider,
            send_func=send,
            default_agent="agent",
            available_agents=["agent"],
            live_mode="scrollback",
        )
        assert result == "ok"
    assert warm_reports[-1] is None
    assert len(llm.usage_accumulator.turns) == 3


@pytest.mark.asyncio
async def test_idle_slash_waits_but_immediate_control_can_run_while_warm_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatched: list[str] = []

    async def dispatch(command: str, **_: Any) -> LiveSlashOutcome:
        dispatched.append(command)
        return LiveSlashOutcome(handled=True)

    monkeypatch.setattr(controller, "dispatch_live_slash_command", dispatch)
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    live = controller.LiveSessionController(store=store, reducer=reducer)
    command_io = LiveCommandIO(store=store, reducer=reducer, agent_name=live.current_agent)
    stop = asyncio.Event()
    async with asyncio.timeout(2), asyncio.TaskGroup() as group:
        async with live.idle_cache_warming.idle(stop):
            group.create_task(
                live.dispatch_slash("/warm ping", mode="scrollback", command_io=command_io)
            )
            await stop.wait()
            assert not dispatched
            await live.dispatch_mid_turn_slash(
                "/interrupt", mode="scrollback", command_io=command_io
            )
            assert dispatched == ["/interrupt"]

    assert dispatched == ["/interrupt", "/warm ping"]
