from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.mcp.background_wake import (
    BackgroundWaitItem,
    BackgroundWake,
    is_mcp_wake_message,
)
from fast_agent.mcp.events_extension import EventOccurrence
from fast_agent.mcp.events_subscriptions import (
    EventInboxItem,
    build_event_prompt_message,
)
from fast_agent.ui.command_payloads import EventWakeCommand
from tests.unit.fast_agent.ui._interactive_prompt_stubs import (
    StubAgent,
    StubAgentApp,
    patch_prompt_inputs,
    run_prompt_loop,
)

if TYPE_CHECKING:
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended


class _StaticWakeSource:
    def __init__(self, pending: list[PromptMessageExtended]) -> None:
        self._pending = pending

    def has_wake_ready(self) -> bool:
        return bool(self._pending)

    async def wait_for_wake_ready(self) -> None:
        return None

    def take_wake_messages(self) -> list[PromptMessageExtended]:
        messages, self._pending = self._pending, []
        return messages

    def active_wait_items(self) -> tuple[BackgroundWaitItem, ...]:
        return ()

    async def start_configured(self) -> None:
        return None


class _WakeAgent(StubAgent):
    def __init__(self) -> None:
        super().__init__(name="agent1")
        self.pending_message = build_event_prompt_message(
            [
                EventInboxItem(
                    "event",
                    "k1",
                    "demo",
                    "job.status_changed",
                    occurrence=EventOccurrence(
                        event_id="ev-1",
                        name="job.status_changed",
                        timestamp="2026-11-12T10:00:00Z",
                        data={"stage": "COMPLETED"},
                    ),
                )
            ]
        )
        self.pending: list[PromptMessageExtended] = [self.pending_message]
        self._wake = BackgroundWake()
        self._wake.register_source(_StaticWakeSource(self.pending))

    @property
    def background_wake(self) -> BackgroundWake:
        return self._wake


@pytest.mark.asyncio
async def test_event_wake_starts_a_turn_and_returns_the_typed_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _WakeAgent()
    app = StubAgentApp({"agent1": agent})
    prompts = patch_prompt_inputs(monkeypatch, [EventWakeCommand(buffer_text="draft"), "STOP"])
    sent: list[Any] = []

    async def fake_send(payload: Any, _agent_name: str) -> str:
        sent.append(payload)
        return "ok"

    result = await run_prompt_loop(app, default_agent="agent1", send_func=fake_send)

    assert sent == [agent.pending_message]
    assert is_mcp_wake_message(sent[0])
    assert result == "ok"
    assert prompts[0]["wait_for_wake"] == agent.background_wake.wait_for_wake
    assert prompts[1]["pre_populate_buffer"] == "draft"
