"""Unit tests for unified BackgroundWake coordination and shared wake-message helpers."""

from __future__ import annotations

import asyncio

import pytest
from mcp_types import TextContent

from fast_agent.constants import MCP_EVENTS_BLOCK_META, MCP_TASKS_BLOCK_META
from fast_agent.mcp.background_wake import (
    EVENT_MESSAGE_PREAMBLE,
    TASK_MESSAGE_PREAMBLE,
    BackgroundWaitItem,
    BackgroundWake,
    is_mcp_wake_message,
    mcp_wake_heading,
    mcp_wake_summary_text,
)
from fast_agent.types import PromptMessageExtended


class _FakeWakeSource:
    def __init__(
        self, kind: str, label: str, messages: list[PromptMessageExtended] | None = None
    ) -> None:
        self._kind = kind
        self._label = label
        self._ready = asyncio.Event()
        self._messages = list(messages or [])
        self.started = 0

    def trigger(self, message: PromptMessageExtended) -> None:
        self._messages.append(message)
        self._ready.set()

    def has_wake_ready(self) -> bool:
        return self._ready.is_set()

    async def wait_for_wake_ready(self) -> None:
        await self._ready.wait()

    def take_wake_messages(self) -> list[PromptMessageExtended]:
        items, self._messages = self._messages, []
        self._ready.clear()
        return items

    def active_wait_items(self) -> tuple[BackgroundWaitItem, ...]:
        kind = "task" if self._kind == "task" else "event"
        return (BackgroundWaitItem(kind=kind, label=self._label),)

    async def start_configured(self) -> None:
        self.started += 1


@pytest.mark.asyncio
async def test_background_wake_coordinates_multiple_sources_and_shared_budget() -> None:
    wake = BackgroundWake(max_consecutive_wakes=2)
    events_src = _FakeWakeSource("event", "demo/job.done")
    tasks_src = _FakeWakeSource("task", "demo/run_job (tsk_1)")
    wake.register_source(events_src)
    wake.register_source(tasks_src)

    items, paused = wake.wait_state()
    assert paused is False
    assert items == (
        BackgroundWaitItem(kind="event", label="demo/job.done"),
        BackgroundWaitItem(kind="task", label="demo/run_job (tsk_1)"),
    )

    msg = PromptMessageExtended(
        role="user",
        content=[TextContent(type="text", text="task finished")],
    )

    async def _fire_task_soon() -> None:
        await asyncio.sleep(0.02)
        tasks_src.trigger(msg)

    fire = asyncio.create_task(_fire_task_soon())
    await asyncio.wait_for(wake.wait_for_wake(), timeout=2.0)
    await fire

    assert events_src.started == 1
    assert tasks_src.started == 1
    assert wake.take_wake_messages() == [msg]

    # Shared consecutive wake-turn budget pauses across all sources until reset
    wake.record_wake_turn()
    assert wake.wake_paused is False
    wake.record_wake_turn()
    assert wake.wake_paused is True
    events_src.trigger(msg)

    waiter = asyncio.create_task(wake.wait_for_wake())
    await asyncio.sleep(0.03)
    assert not waiter.done()

    wake.reset_wake_budget()
    await asyncio.wait_for(waiter, timeout=2.0)


def test_shared_wake_message_helpers_recognize_both_events_and_tasks() -> None:
    event_msg = PromptMessageExtended(
        role="user",
        content=[
            TextContent(
                type="text",
                text=f"{EVENT_MESSAGE_PREAMBLE}\n\n<mcp-event>payload</mcp-event>",
                meta={
                    MCP_EVENTS_BLOCK_META: {
                        "count": 1,
                        "items": [{"server": "demo", "name": "job.done"}],
                    }
                },
            )
        ],
    )
    task_msg = PromptMessageExtended(
        role="user",
        content=[
            TextContent(
                type="text",
                text=f"{TASK_MESSAGE_PREAMBLE}\n\n<mcp-task>completed</mcp-task>",
                meta={
                    MCP_TASKS_BLOCK_META: {
                        "count": 1,
                        "items": [{"server": "demo", "tool": "run_job", "taskId": "tsk_1"}],
                    }
                },
            )
        ],
    )
    plain_msg = PromptMessageExtended(
        role="user",
        content=[TextContent(type="text", text="hello")],
    )

    assert is_mcp_wake_message(event_msg) is True
    assert is_mcp_wake_message(task_msg) is True
    assert is_mcp_wake_message(plain_msg) is False

    assert mcp_wake_heading(event_msg) == "events · demo/job.done"
    assert mcp_wake_heading(task_msg) == "tasks · demo/run_job"
    assert mcp_wake_heading(plain_msg) is None

    assert mcp_wake_summary_text(event_msg) == "<mcp-event>payload</mcp-event>"
    assert mcp_wake_summary_text(task_msg) == "<mcp-task>completed</mcp-task>"


def test_compact_events_keep_warnings_paired_with_their_sources() -> None:
    from fast_agent.mcp.events_extension import EventOccurrence
    from fast_agent.mcp.events_subscriptions import EventInboxItem, build_event_prompt_message

    message = build_event_prompt_message(
        [
            EventInboxItem(
                "event",
                "sub-1",
                "jobs",
                "job.done",
                occurrence=EventOccurrence(
                    event_id="ev-1",
                    name="job.done",
                    timestamp="2026-12-12T00:00:00Z",
                    data={"result": "finished"},
                ),
            ),
            EventInboxItem("gap", "sub-2", "inbox", "messages", detail="Missed A & B"),
            EventInboxItem("terminated", "sub-3", "news", "posts", detail="Subscription ended"),
        ]
    )
    compact = mcp_wake_summary_text(message, strip_envelopes=True, compact_events=True)
    assert "inbox/messages · subscription sub-2 · gap\nMissed A & B" in compact
    assert "news/posts · subscription sub-3 · terminated\nSubscription ended" in compact
    assert "finished" not in compact
    assert "sub-1" not in compact
    assert "<mcp-" not in compact


def test_mcp_wake_heading_combines_events_and_tasks() -> None:
    mixed_msg = PromptMessageExtended(
        role="user",
        content=[
            TextContent(
                type="text",
                text=f"{EVENT_MESSAGE_PREAMBLE}\n\n<mcp-event>payload</mcp-event>",
                meta={
                    MCP_EVENTS_BLOCK_META: {
                        "count": 1,
                        "items": [{"server": "demo", "name": "job.done"}],
                    }
                },
            ),
            TextContent(
                type="text",
                text=f"{TASK_MESSAGE_PREAMBLE}\n\n<mcp-task>completed</mcp-task>",
                meta={
                    MCP_TASKS_BLOCK_META: {
                        "count": 1,
                        "items": [{"server": "demo", "tool": "run_job", "taskId": "tsk_1"}],
                    }
                },
            ),
        ],
    )
    assert is_mcp_wake_message(mixed_msg) is True
    assert mcp_wake_heading(mixed_msg) == "events · demo/job.done · tasks · demo/run_job"
    compact = mcp_wake_summary_text(mixed_msg, strip_envelopes=True, compact_events=True)
    assert "payload" not in compact
    assert "completed" in compact
    assert "tsk_1" in compact


@pytest.mark.asyncio
async def test_dynamic_register_source_wakes_parked_wait_for_wake() -> None:
    wake = BackgroundWake()
    ready_source = _FakeWakeSource(kind="task", label="demo/run_job")
    ready_source.trigger(
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="done")])
    )

    waiter = asyncio.create_task(wake.wait_for_wake())
    await asyncio.sleep(0)
    assert not waiter.done()

    wake.register_source(ready_source)
    await asyncio.wait_for(waiter, timeout=1.0)
    assert ready_source.started == 1


def test_pending_counts_are_scoped_by_owner_and_server() -> None:
    from fast_agent.mcp.background_wake import (
        clear_mcp_event_counts,
        get_mcp_event_count_total,
        record_mcp_event_count,
    )

    record_mcp_event_count(4, owner="one", server_name="tasks")
    record_mcp_event_count(2, owner="two", server_name="tasks")
    record_mcp_event_count(1, owner="one", server_name="jobs")
    assert get_mcp_event_count_total() == 7
    assert clear_mcp_event_counts(owner="one", server_name="tasks") == 4
    assert get_mcp_event_count_total() == 3
    assert clear_mcp_event_counts(server_name="tasks") == 2
    assert get_mcp_event_count_total() == 1
