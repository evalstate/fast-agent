"""Live /mcp capability selection and per-server Events interactions."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import PromptsCapability, ServerCapabilities, ToolsCapability

from fast_agent.mcp.aggregator_status import ServerStatus
from fast_agent.mcp.events_extension import (
    EventDescriptor,
    EventOccurrence,
    ListEventsResult,
    PollEventsResult,
)
from fast_agent.mcp.events_subscriptions import EventSubscriptionManager
from fast_agent.ui.events_picker import EventsPickerController
from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
from fast_agent.ui.live.picker_sheets import EventsPickerSheet, McpServerSheet
from fast_agent.ui.live.sheet_host import KeyEvent, TextEvent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator


def test_zero_counts_do_not_imply_support_but_empty_catalogues_are_inspectable() -> None:
    unsupported = ServerStatus(
        server_name="one", server_capabilities=ServerCapabilities(), tools_count=0, prompts_count=0
    )
    supported = unsupported.model_copy(
        update={
            "server_name": "two",
            "server_capabilities": ServerCapabilities(
                tools=ToolsCapability(), prompts=PromptsCapability()
            ),
            "mcp_events_enabled": True,
        }
    )
    sheet = McpServerSheet(
        {"one": unsupported, "two": supported},
        read_tools=AsyncMock(),
        list_prompts=AsyncMock(),
        load_events=AsyncMock(),
    )
    sheet.handle(KeyEvent("enter"))
    assert [tab.key for tab in sheet.frame().tabs] == ["connection", "activity"]
    sheet.handle(TextEvent("]"))
    badges = {tab.key: tab.badge for tab in sheet.frame().tabs}
    assert badges["tools"] == badges["prompts"] == "0"
    assert badges["events"] == ""  # not loaded


async def _press(sheet: McpServerSheet, event: KeyEvent | TextEvent) -> None:
    step = sheet.handle(event)
    assert step is not None and not step.done
    if step.effect:
        await step.effect()


@pytest.mark.asyncio
async def test_events_tab_scopes_discovery_and_mutations_to_selected_registry_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("fast_agent.integrations.herdr_session.report_current_session", Mock())
    save = AsyncMock()
    offered = [
        EventDescriptor(name="heartbeat", description="Worker pulse", delivery=["poll"]),
        EventDescriptor(
            name="changed",
            delivery=["poll"],
            description="Job status",
            input_schema={"properties": {"job": {"type": "string"}}, "required": ["job"]},
            payload_schema={"properties": {"stage": {"type": "string"}}},
        ),
    ]
    listing = AsyncMock(return_value=ListEventsResult(events=offered))
    poll = AsyncMock(
        return_value=PollEventsResult(
            cursor="1",
            next_poll_ms=60_000,
            events=[
                EventOccurrence(
                    name="heartbeat", event_id="1", timestamp="2026-10-01T00:00:00Z", data={}
                )
            ],
        )
    )
    agg: Any = SimpleNamespace(
        server_names=["first", "second"],
        server_display_name=lambda key: "shared",
        list_events=listing,
        poll_events=poll,
        can_hold_event_stream=lambda key: False,
    )
    manager = agg.events = EventSubscriptionManager(agg)
    statuses = {
        key: ServerStatus(server_name="shared", server_key=key, mcp_events_enabled=True)
        for key in agg.server_names
    }
    agent = SimpleNamespace(
        name="dev", aggregator=agg, get_server_status=AsyncMock(return_value=statuses)
    )
    provider = SimpleNamespace(_agent=lambda name: agent, visible_agent_names=lambda: ["dev"])
    active = False

    async def run_sheet(sheet: McpServerSheet) -> str | None:
        nonlocal active
        await _press(sheet, KeyEvent("enter"))
        listing.assert_not_awaited()
        await _press(sheet, KeyEvent("shift_tab"))
        listing.assert_awaited_once_with("first", None)
        frame = sheet.frame()
        assert frame.tabs[frame.active_tab].badge == "2"
        assert [row.label for row in frame.rows] == ["heartbeat", "changed"]
        assert "Worker pulse" in frame.rows[0].meta
        assert not frame.rows[0].marked

        active = True
        await _press(sheet, TextEvent(" "))
        assert "wait for active turn" in sheet.frame().status
        poll.assert_not_awaited()
        active = False
        await _press(sheet, KeyEvent("space"))
        assert manager.has_subscription("first", "heartbeat")
        row = sheet.frame().rows[0]
        assert row.marked and "1 delivered" in row.meta
        await _press(sheet, KeyEvent("f1"))
        detail = sheet.frame().detail
        assert detail and "Last received:" in "".join(line.plain for line in detail.lines)
        await _press(sheet, TextEvent(" "))
        assert not manager.has_subscription("first", "heartbeat")
        assert manager.has_subscription("second", "heartbeat")

        # Leave a change to checkpoint even when the sheet closes by prefill.
        await _press(sheet, KeyEvent("space"))
        await _press(sheet, KeyEvent("down"))
        detail = sheet.frame().detail
        assert detail
        text = "".join(line.plain for line in detail.lines)
        assert "job*" in text and "stage" in text
        step = sheet.handle(KeyEvent("enter"))
        assert step and step.done
        return step.result

    try:
        await manager.subscribe("second", "heartbeat")
        listing.reset_mock()
        poll.reset_mock()
        outcome = await dispatch_live_slash_command(
            "/mcp",
            prompt_provider=provider,
            current_agent="dev",
            available_agents=["dev"],
            io=LiveCommandIO(run_sheet_callback=run_sheet, agent_name="dev"),
            is_turn_active_fn=lambda: active,
            session_manager=SimpleNamespace(current_session=SimpleNamespace(save_history=save)),
        )
        save.assert_awaited_once_with(agent, checkpoint=True)
        assert outcome.buffer_prefill == "/events subscribe first changed job="
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_failed_listing_can_be_refreshed_and_unsupported_server_falls_back() -> None:
    manager = Mock(can_push=Mock(return_value=False), subscriptions=Mock(return_value=[]))
    load = AsyncMock(
        side_effect=[
            RuntimeError("offline"),
            EventsPickerController(
                manager=manager, descriptors_by_server={"jobs": []}, server_key="jobs"
            ),
        ]
    )
    sheet = McpServerSheet(
        {
            "jobs": ServerStatus(server_name="jobs", mcp_events_enabled=True),
            "other": ServerStatus(server_name="other", mcp_events_enabled=False),
        },
        load_events=load,
    )
    await _press(sheet, KeyEvent("enter"))
    await _press(sheet, KeyEvent("shift_tab"))
    assert "offline" in sheet.frame().empty_message
    await _press(sheet, KeyEvent("ctrl_r"))
    frame = sheet.frame()
    assert frame.empty_message == "no events"
    assert frame.tabs[frame.active_tab].badge == "0"
    await _press(sheet, TextEvent("]"))
    frame = sheet.frame()
    assert frame.tabs[frame.active_tab].key == "connection"
    assert all(tab.key != "events" for tab in frame.tabs)
    assert load.await_count == 2


@asynccontextmanager
async def _open_events(
    *,
    poll: AsyncMock | None = None,
) -> AsyncGenerator[tuple[McpServerSheet, EventSubscriptionManager]]:
    descriptor = EventDescriptor(
        name="heartbeat", delivery=["poll"], input_schema={"properties": {"a": {"type": "integer"}}}
    )
    requests: Any = SimpleNamespace(
        list_events=AsyncMock(return_value=ListEventsResult(events=[descriptor])),
        poll_events=poll
        or AsyncMock(return_value=PollEventsResult(cursor="1", next_poll_ms=60_000)),
        can_hold_event_stream=lambda key: False,
    )
    manager = EventSubscriptionManager(requests)

    async def load(server: str) -> EventsPickerController:
        return EventsPickerController(
            manager=manager,
            descriptors_by_server={server: await manager.list_descriptors(server, refresh=True)},
            server_key=server,
        )

    sheet = McpServerSheet(
        {"jobs": ServerStatus(server_name="jobs", mcp_events_enabled=True)},
        load_events=load,
        reconnect_server=AsyncMock(return_value="reconnected"),
        refresh_status=AsyncMock(side_effect=RuntimeError("diagnostics unavailable")),
    )
    try:
        await _press(sheet, KeyEvent("enter"))
        await _press(sheet, KeyEvent("shift_tab"))
        yield sheet, manager
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_rejected_empty_subscription_offers_arguments_only_for_that_event() -> None:
    reason = "List clocks by name, or set all=true for every one of them."
    subscribe = AsyncMock(side_effect=MCPError(-32602, reason))
    manager = Mock(
        subscribe=subscribe,
        subscriptions=Mock(return_value=[]),
        can_push=Mock(return_value=True),
        display_server_name=lambda name: name,
    )
    clocks = EventDescriptor(
        name="clocks",
        delivery=["push"],
        input_schema={"properties": {"clocks": {"type": "array"}, "all": {"type": "boolean"}}},
    )
    other = EventDescriptor(name="heartbeat", delivery=["push"])
    sheet = EventsPickerSheet(manager=manager, descriptors_by_server={"my server": [clocks, other]})
    first = sheet.handle(KeyEvent("enter"))
    assert first and first.effect
    await first.effect()
    frame = sheet.frame()
    assert frame.status_kind == "info"
    assert "Enter" in frame.status and reason in frame.status
    assert not frame.rows[0].marked

    sheet.handle(KeyEvent("down"))
    assert reason not in sheet.frame().status
    sheet.handle(KeyEvent("up"))
    retry = sheet.handle(KeyEvent("enter"))
    assert retry and retry.done and retry.result
    assert retry.result.buffer_prefill == "/events subscribe 'my server' clocks "
    subscribe.assert_awaited_once_with("my server", "clocks", {}, wake=True, origin="user")


@pytest.mark.asyncio
async def test_server_events_invalid_params_can_prefill_without_retrying() -> None:
    poll = AsyncMock(side_effect=MCPError(-32602, "Choose a filter"))
    async with _open_events(poll=poll) as (sheet, manager):
        await _press(sheet, KeyEvent("space"))
        assert not manager.subscriptions()
        assert sheet.frame().status_kind == "info"
        assert "Choose a filter" in sheet.frame().status
        step = sheet.handle(KeyEvent("enter"))
        assert step and step.done and step.result == "@prefill:/events subscribe jobs heartbeat "
        poll.assert_awaited_once()


@pytest.mark.asyncio
async def test_server_events_other_subscription_errors_stay_errors() -> None:
    poll = AsyncMock(side_effect=MCPError(-32024, "Forbidden"))
    async with _open_events(poll=poll) as (sheet, _):
        await _press(sheet, KeyEvent("space"))
        assert sheet.frame().status_kind == "error"
        assert "Forbidden" in sheet.frame().status


@pytest.mark.asyncio
async def test_space_twice_preserves_existing_argument_subscription() -> None:
    async with _open_events() as (sheet, manager):
        original = await manager.subscribe("jobs", "heartbeat", {"a": 1})
        # Load with the parameterized subscription already in the manager.
        await _press(sheet, KeyEvent("ctrl_r"))
        await _press(sheet, KeyEvent("space"))
        frame = sheet.frame()
        assert frame.rows[frame.cursor].label == "heartbeat"
        assert frame.rows[frame.cursor].marked
        await _press(sheet, KeyEvent("space"))
        assert manager.subscriptions() == [original]


@pytest.mark.asyncio
async def test_external_changes_follow_selected_key_and_never_overwrite_model_settings() -> None:
    async with _open_events() as (sheet, manager):
        assert not sheet.frame().rows[0].marked
        sub = await manager.subscribe(
            "jobs", "heartbeat", origin="model", once=True, min_poll_ms=5000
        )
        # The offer disappeared after the last frame. Space must not take ownership.
        await _press(sheet, KeyEvent("space"))
        assert (sub.origin, sub.once, sub.min_poll_ms, sub.wake) == ("model", True, 5000, False)
        await _press(sheet, KeyEvent("shift_tab"))
        await _press(sheet, KeyEvent("tab"))
        assert sheet.frame().rows[0].marked

        first = await manager.subscribe("jobs", "heartbeat", {"a": 1})
        second = await manager.subscribe("jobs", "heartbeat", {"a": 2})
        await _press(sheet, KeyEvent("end"))
        before = sheet.frame()
        assert before.rows[before.cursor].label == "heartbeat (a=2)"
        await manager.unsubscribe(first.key)
        after = sheet.frame()
        assert after.cursor == before.cursor - 1
        assert after.rows[after.cursor].key == before.rows[before.cursor].key
        await _press(sheet, KeyEvent("space"))
        assert manager.subscription(second.key) is None
        assert manager.subscriptions() == [sub]


@pytest.mark.asyncio
async def test_refresh_during_subscribe_keeps_guard_and_updates_replacement_list() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_poll(*args: Any, **kwargs: Any) -> PollEventsResult:
        started.set()
        await release.wait()
        return PollEventsResult(cursor="1", next_poll_ms=60_000)

    async with _open_events(poll=AsyncMock(side_effect=slow_poll)) as (sheet, manager):
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(_press(sheet, KeyEvent("space")))
            await asyncio.wait_for(started.wait(), timeout=5)
            await _press(sheet, KeyEvent("ctrl_r"))
            assert not sheet.frame().rows[0].marked
            duplicate = sheet.handle(KeyEvent("space"))
            assert duplicate is not None and duplicate.effect is None
            release.set()
        assert sheet.frame().rows[0].marked
        await _press(sheet, KeyEvent("space"))
        assert not manager.subscriptions()


@pytest.mark.asyncio
async def test_failed_status_after_reconnect_offers_retry_not_phantom_loading() -> None:
    async with _open_events() as (sheet, _):
        await _press(sheet, TextEvent("r"))
        frame = sheet.frame()
        assert "diagnostics refresh failed" in frame.status
        assert "ctrl+r" in frame.empty_message
        await _press(sheet, KeyEvent("ctrl_r"))
        assert sheet.frame().rows[0].label == "heartbeat"
