from __future__ import annotations

import asyncio
from contextlib import suppress
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from mcp import CallToolRequest, Tool
from mcp_types import CallToolRequestParams

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.context import Context
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.mcp.background_wake import EVENT_MESSAGE_PREAMBLE, is_mcp_wake_message
from fast_agent.mcp.events_extension import EventOccurrence
from fast_agent.mcp.events_subscriptions import EventInboxItem, build_event_prompt_message
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.tasks_manager import TaskInboxItem, build_task_prompt_message
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.ui.live.command_io import LiveCommandIO
from fast_agent.ui.live.controller import (
    BoundWakePayload,
    LiveSessionController,
    background_wake_pump,
)
from fast_agent.ui.live.model import LifecycleNoticeItem, QueuedInputMessage, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer

if TYPE_CHECKING:
    from fast_agent.llm.request_params import RequestParams
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended


async def _wait_for_idle_wake(provider, agent_name: str) -> BoundWakePayload:
    deliveries: asyncio.Queue[BoundWakePayload] = asyncio.Queue()
    pump = asyncio.create_task(
        background_wake_pump(
            prompt_provider=provider,
            get_agent_name=lambda: agent_name,
            is_idle=lambda: True,
            dispatch_wake_payload=deliveries.put_nowait,
        )
    )
    try:
        return await asyncio.wait_for(deliveries.get(), timeout=10)
    finally:
        pump.cancel()
        with suppress(asyncio.CancelledError):
            await pump


def _wake_notices(store: SessionActivityStore) -> list[str]:
    return [
        item.message
        for turn in store.turns
        for item in turn.items
        if isinstance(item, LifecycleNoticeItem) and item.kind == "mcp_notice"
    ]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pushed_mcp_event_reaches_live_turn_and_history(fast_agent) -> None:
    @fast_agent.agent(name="probe", model="passthrough", servers=["job_events"])
    async def run_probe() -> None:
        async with fast_agent.run() as app:
            probe = app.probe
            subscription = await probe.aggregator.events.subscribe(
                "job_events", "job.status_changed", {"job_id": "job-1"}, wake=True
            )
            await probe.call_tool("set_job_stage", {"job_id": "job-1", "stage": "COMPLETED"})
            wake = await _wait_for_idle_wake(app, "probe")

            store = SessionActivityStore()
            reducer = ActivityReducer(store)
            controller = LiveSessionController(
                store=store,
                reducer=reducer,
                prompt_provider=app,
                send_func=app.send,
                current_agent="probe",
            )
            assert probe.background_wake.consecutive_wakes == 0
            assert (
                await controller.execute_turn(
                    wake, mode="scrollback", command_io=LiveCommandIO(reducer=reducer)
                )
                == 0
            )
            assert probe.background_wake.consecutive_wakes == 1
            assert [turn.kind for turn in store.turns] == ["wake"]
            [notice] = _wake_notices(store)
            assert notice.startswith("events · job_events/job.status_changed\n")
            assert f"subscription {subscription.key}" in notice
            assert '"stage": "COMPLETED"' in notice
            assert "<mcp-event" not in notice
            assert EVENT_MESSAGE_PREAMBLE not in notice
            [delivered] = [msg for msg in probe.message_history if is_mcp_wake_message(msg)]
            assert delivered.content == wake.payload.content

            for text, budget in [
                ('<hc from="helper">Finished</hc>', 1),
                ("Thanks for the update", 0),
            ]:
                assert (
                    await controller.execute_turn(
                        text, mode="scrollback", command_io=LiveCommandIO(reducer=reducer)
                    )
                    == 0
                )
                assert probe.background_wake.consecutive_wakes == budget

            restored = SessionActivityStore()
            ActivityReducer(restored).hydrate_from_history(
                probe.message_history, agent_name="probe"
            )
            assert [turn.kind for turn in restored.turns] == ["wake", "peer", "user"]
            assert _wake_notices(restored) == [notice]

    await run_probe()


class _WakeInbox:
    def __init__(self) -> None:
        self.ready = asyncio.Event()
        self.messages: list[PromptMessageExtended] = []

    def enqueue(self, message: PromptMessageExtended) -> None:
        self.messages.append(message)
        self.ready.set()

    def has_wake_ready(self) -> bool:
        return self.ready.is_set()

    async def wait_for_wake_ready(self) -> None:
        await self.ready.wait()

    def take_wake_messages(self) -> list[PromptMessageExtended]:
        drained, self.messages = self.messages, []
        self.ready.clear()
        return drained

    def active_wait_items(self) -> tuple[()]:
        return ()

    async def start_configured(self) -> None:
        pass


class _ToolThenReply(PassthroughLLM):
    async def _apply_prompt_provider_specific(
        self,
        multipart_messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        if any(message.tool_results for message in multipart_messages):
            return Prompt.assistant("Received updates", stop_reason=LlmStopReason.END_TURN)
        return Prompt.assistant(
            "Check updates",
            stop_reason=LlmStopReason.TOOL_USE,
            tool_calls={
                "check": CallToolRequest(
                    method="tools/call", params=CallToolRequestParams(name="check_updates")
                ),
            },
        )


def _event(job: str) -> PromptMessageExtended:
    return build_event_prompt_message(
        [
            EventInboxItem(
                kind="event",
                subscription_key="sub-1",
                server_name="jobs",
                name="job.done",
                occurrence=EventOccurrence(
                    event_id=job,
                    name="job.done",
                    timestamp="2026-12-12T00:00:00+00:00",
                    data={"job": job},
                ),
            )
        ]
    )


def _task(handle: str) -> PromptMessageExtended:
    return build_task_prompt_message(
        [
            TaskInboxItem(
                handle=handle,
                server_name="jobs",
                tool_name="run_job",
                status="input_required",
                status_message="Waiting for a destination",
                requires_input=True,
                input_keys=("destination",),
            )
        ]
    )


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steer", "source", "expected_budget"),
    [
        ("Use the latest result", "user", 0),
        ('<hc from="child">Use the latest result</hc>', "hc_peer", 1),
    ],
)
async def test_mixed_wakes_and_queued_steering_share_live_turn(
    steer, source, expected_budget
) -> None:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    events, tasks = _WakeInbox(), _WakeInbox()
    event_mid = _event("job-2")
    task_mid = _task("task-2")

    async def check_updates() -> str:
        events.enqueue(event_mid)
        tasks.enqueue(task_mid)
        reducer.enqueue_input(
            QueuedInputMessage(queue_id="q-1", text=steer, source=source, sender=None)
        )
        return "tool result"

    agent = McpAgent(
        AgentConfig("jobs"),
        connection_persistence=False,
        context=Context(),
        tools=(check_updates,),
    )
    agent._llm = _ToolThenReply()
    agent.background_wake.register_source(events)
    agent.background_wake.register_source(tasks)
    events.enqueue(_event("job-1"))
    tasks.enqueue(_task("task-1"))

    provider = SimpleNamespace(_agent=lambda _name: agent)
    wake = await _wait_for_idle_wake(provider, "jobs")

    async def send(payload: PromptMessageExtended) -> str:
        return await agent.send(payload)

    controller = LiveSessionController(
        store=store,
        reducer=reducer,
        prompt_provider=provider,
        send_func=send,
        current_agent="jobs",
    )
    assert (
        await controller.execute_turn(
            wake, mode="fullscreen", command_io=LiveCommandIO(reducer=reducer)
        )
        == 0
    )
    assert agent.background_wake.consecutive_wakes == expected_budget
    assert [turn.kind for turn in store.turns] == ["wake"]
    notices = _wake_notices(store)
    [initial_notice, event_notice, task_notice] = notices
    assert initial_notice.startswith("events · jobs/job.done · tasks · jobs/run_job\n")
    assert '"job": "job-1"' in initial_notice
    assert "task-1 · jobs/run_job · input required" in initial_notice
    assert '"job": "job-2"' in event_notice
    assert "tasks · jobs/run_job\ntask-2 · input required" in task_notice
    assert "Waiting for a destination" in task_notice
    assert "/tasks input task-2" in task_notice
    assert all("<mcp-" not in notice for notice in notices)
    assert not store.queued_inputs

    history = agent.message_history
    [initial, event, task] = [msg for msg in history if is_mcp_wake_message(msg)]
    assert initial.content == wake.payload.content
    assert event.content == event_mid.content
    assert task.content == task_mid.content
    [steering] = [msg for msg in history if msg.first_text() == steer]
    [tool_result] = [msg for msg in history if msg.tool_results]
    assert (
        history.index(tool_result)
        < history.index(steering)
        < history.index(event)
        < history.index(task)
    )

    restored = SessionActivityStore()
    ActivityReducer(restored).hydrate_from_history(history, agent_name="jobs")
    assert [turn.kind for turn in restored.turns] == ["wake"]
    assert _wake_notices(restored) == notices
