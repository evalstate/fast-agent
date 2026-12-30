from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

import pytest
from mcp.shared.exceptions import MCPError

from fast_agent.commands.context import (
    CommandContext,
    NonInteractiveCommandIOBase,
    StaticAgentProvider,
)
from fast_agent.commands.handlers.events import handle_events, parse_event_arguments
from fast_agent.integrations import hc_children
from fast_agent.integrations.hc_children import HcAttachments, HcChild
from fast_agent.mcp.events_extension import (
    EventDescriptor,
    EventOccurrence,
    EventStreamActive,
    EventStreamFrame,
    ListEventsResult,
    PollEventsResult,
)
from fast_agent.mcp.events_subscriptions import EventSubscriptionManager, subscription_key
from fast_agent.ui.prompt.parser import parse_special_input

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from fast_agent.commands.results import CommandMessage, CommandOutcome


@pytest.fixture(autouse=True)
def _outside_herdr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HC_TERMINAL_SOCKET", raising=False)


class _Aggregator:
    """Offer a poll, a push and a webhook event type on ``jobs`` and none on ``plain``."""

    def __init__(self) -> None:
        self.server_names = ["jobs", "plain"]
        self.polls: list[tuple[str, str, dict[str, Any], str | None]] = []
        self.list_calls = 0
        self.next_events: list[EventOccurrence] = []
        self.events = EventSubscriptionManager(self, sleep=self._sleep)

    @staticmethod
    async def _sleep(seconds: float) -> None:
        del seconds
        await asyncio.sleep(0)

    async def supports_events(self, server_name: str) -> bool:
        return server_name == "jobs"

    def can_hold_event_stream(self, server_name: str) -> bool:
        return server_name == "jobs"

    async def list_events(self, server_name: str, cursor: str | None = None) -> ListEventsResult:
        del server_name, cursor
        self.list_calls += 1
        return ListEventsResult(
            events=[
                EventDescriptor(
                    name="job.status_changed",
                    description="Fires when a job changes stage",
                    delivery=["poll"],
                    input_schema={
                        "type": "object",
                        "properties": {"job_id": {}, "verbose": {}},
                        "required": ["job_id"],
                    },
                ),
                EventDescriptor(name="job.log_line", delivery=["push"]),
                EventDescriptor(name="job.archived", delivery=["webhook"]),
            ]
        )

    async def poll_events(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        cursor: str | None = None,
        max_age_ms: int | None = None,
        max_events: int | None = None,
    ) -> PollEventsResult:
        del max_age_ms, max_events
        arguments = arguments or {}
        if "job_id" not in arguments:
            raise MCPError(-32602, "job_id is required")
        if cursor is not None and not self.next_events:
            await asyncio.Event().wait()
        self.polls.append((server_name, name, arguments, cursor))
        events, self.next_events = self.next_events, []
        return PollEventsResult(events=events, cursor=f"c{len(self.polls)}")

    async def open_event_stream(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        cursor: str | None = None,
        max_age_ms: int | None = None,
    ) -> AsyncGenerator[EventStreamFrame]:
        del server_name, name, arguments, cursor, max_age_ms

        async def stream() -> AsyncGenerator[EventStreamFrame]:
            yield EventStreamActive(cursor="s0")
            await asyncio.Event().wait()

        return stream()


class _Agent:
    def __init__(self) -> None:
        self.aggregator = _Aggregator()


class _IO(NonInteractiveCommandIOBase):
    async def emit(self, message: CommandMessage) -> None:
        del message


def _context(agent: object) -> CommandContext:
    return CommandContext(
        agent_provider=StaticAgentProvider({"main": agent}),
        current_agent_name="main",
        io=_IO(),
        no_home=True,
    )


def _text(outcome: CommandOutcome) -> str:
    assert len(outcome.messages) == 1
    return outcome.messages[0].plain_text()


@pytest.mark.parametrize(
    ("command", "argument"),
    [
        ("/events", None),
        ("/events list jobs", "list jobs"),
        (
            "/events subscribe jobs job.status_changed job_id=abc",
            "subscribe jobs job.status_changed job_id=abc",
        ),
    ],
)
def test_parse_special_input_events_command(command: str, argument: str | None) -> None:
    from fast_agent.ui.command_payloads import EventsCommand

    actual = parse_special_input(command)

    assert isinstance(actual, EventsCommand)
    assert actual.argument == argument


def test_parse_event_arguments() -> None:
    assert parse_event_arguments([]) == {}
    assert parse_event_arguments(["job_id=abc", "limit=5", "redact=true", "q=a=b"]) == {
        "job_id": "abc",
        "limit": 5,
        "redact": True,
        "q": "a=b",
    }
    assert parse_event_arguments(['{"job_id": "abc", "tags": ["x"]}']) == {
        "job_id": "abc",
        "tags": ["x"],
    }
    with pytest.raises(ValueError, match="key=value"):
        parse_event_arguments(["job_id"])
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_event_arguments(['{"job_id": }'])


@pytest.mark.asyncio
async def test_events_list_shows_offered_types_and_arguments() -> None:
    agent = _Agent()
    context = _context(agent)

    text = _text(await handle_events(context, agent_name="main", argument="list"))
    # Explicit /events list refreshes even when descriptors are already cached.
    await handle_events(context, agent_name="main", argument="list jobs")
    assert agent.aggregator.list_calls == 2

    assert "## jobs" in text
    assert "plain" not in text
    assert "`job.status_changed` (poll): Fires when a job changes stage" in text
    assert "arguments: `job_id` (required), `verbose`" in text
    assert "`job.log_line` (push)\n" in text
    assert "`job.archived` (webhook) Not subscribable here" in text

    outcome = await handle_events(context, agent_name="main", argument="list plain")
    assert outcome.messages[0].channel == "error"
    assert "does not support the events extension" in _text(outcome)


@pytest.mark.asyncio
async def test_events_subscribe_status_and_unsubscribe() -> None:
    agent = _Agent()
    context = _context(agent)
    manager = agent.aggregator.events

    empty = _text(await handle_events(context, agent_name="main"))
    assert "No event subscriptions" in empty
    assert "herdr-core" not in empty

    key = subscription_key("jobs", "job.status_changed", {"job_id": "abc"})
    subscribed = _text(
        await handle_events(
            context,
            agent_name="main",
            argument="subscribe jobs job.status_changed job_id=abc",
        )
    )
    assert f"as `{key}`" in subscribed
    assert agent.aggregator.polls == [("jobs", "job.status_changed", {"job_id": "abc"}, None)]

    agent.aggregator.next_events = [
        EventOccurrence(
            event_id="abc:COMPLETED",
            name="job.status_changed",
            timestamp="2026-11-12T10:00:00Z",
            data={"stage": "COMPLETED"},
        )
    ]
    while not manager.pending_count:
        await asyncio.sleep(0)

    status = _text(await handle_events(context, agent_name="main", argument="status"))
    assert f"`{key}`" in status
    assert "| jobs | job.status_changed |" in status
    assert "| active | 1 |" in status
    assert "1 waiting for the next model call." in status

    removed = _text(await handle_events(context, agent_name="main", argument=f"unsubscribe {key}"))
    assert f"Removed subscription `{key}`" in removed
    assert manager.subscriptions() == []

    missing = await handle_events(context, agent_name="main", argument=f"unsubscribe {key}")
    assert missing.messages[0].channel == "error"
    await manager.aclose()


@pytest.mark.asyncio
async def test_events_subscribe_with_wake_and_poll() -> None:
    agent = _Agent()
    context = _context(agent)
    manager = agent.aggregator.events

    subscribed = _text(
        await handle_events(
            context,
            agent_name="main",
            argument="subscribe jobs job.status_changed --wake job_id=abc",
        )
    )
    assert "start a turn" in subscribed
    [subscription] = manager.subscriptions()
    assert subscription.wake
    assert subscription.arguments == {"job_id": "abc"}
    status_text = _text(await handle_events(context, agent_name="main"))
    assert "| yes | user | 30s | active |" in status_text
    assert "/events select" in status_text

    polled = _text(
        await handle_events(context, agent_name="main", argument=f"poll {subscription.key}")
    )
    assert f"Checking `{subscription.key}` now" in polled

    missing = await handle_events(context, agent_name="main", argument="poll nope")
    assert missing.messages[0].channel == "error"
    await manager.aclose()


@pytest.mark.asyncio
async def test_events_subscribe_by_push() -> None:
    agent = _Agent()
    context = _context(agent)
    manager = agent.aggregator.events

    subscribed = _text(
        await handle_events(context, agent_name="main", argument="subscribe jobs job.log_line")
    )
    assert "by push" in subscribed
    assert agent.aggregator.polls == []
    assert "| push | yes | user | - | active |" in _text(
        await handle_events(context, agent_name="main")
    )
    await manager.aclose()


@pytest.mark.asyncio
async def test_interactive_empty_subscription_reopens_argument_completion() -> None:
    from fast_agent.ui.live.command_io import LiveCommandIO

    agent = _Agent()
    context = _context(agent)
    context.io = LiveCommandIO()
    outcome = await handle_events(
        context, agent_name="main", argument="subscribe jobs job.status_changed"
    )
    assert outcome.messages[0].channel == "info"
    assert "job_id is required" in _text(outcome)
    assert outcome.buffer_prefill == "/events subscribe jobs job.status_changed "
    assert not agent.aggregator.events.subscriptions()

    invalid = await handle_events(
        context, agent_name="main", argument="subscribe jobs job.status_changed verbose=true"
    )
    assert invalid.messages[0].channel == "error"
    assert invalid.buffer_prefill is None


@pytest.mark.asyncio
async def test_events_subscribe_reports_rejections_and_bad_usage() -> None:
    agent = _Agent()
    context = _context(agent)

    for argument, expected in [
        ("subscribe jobs job.deleted", "does not offer event"),
        ("subscribe jobs job.log_line --poll", "does not support poll delivery"),
        ("subscribe jobs job.status_changed job_id=abc --push", "does not support push delivery"),
        ("subscribe jobs job.status_changed job_id=abc --poll --push", "Use one of"),
        ("subscribe jobs job.archived", "does not support poll delivery"),
        ("subscribe jobs job.status_changed", "job_id is required"),
        ("subscribe jobs job.status_changed job_id", "Expected key=value"),
        ("subscribe jobs", "Usage: /events"),
        ("frobnicate", "Usage: /events"),
    ]:
        outcome = await handle_events(context, agent_name="main", argument=argument)
        assert outcome.messages[0].channel == "error", argument
        assert expected in _text(outcome), argument

    assert agent.aggregator.events.subscriptions() == []


@pytest.mark.asyncio
async def test_events_subscribe_with_once_and_every_and_status_column() -> None:
    agent = _Agent()
    context = _context(agent)
    manager = agent.aggregator.events

    # Without --every, the status table omits the 'every' column.
    await handle_events(
        context,
        agent_name="main",
        argument="subscribe jobs job.status_changed job_id=plain",
    )
    status_without_every = _text(await handle_events(context, agent_name="main"))
    assert "| poll |" in status_without_every
    assert "| 30s |" in status_without_every

    # With --once and --every 5m, both flags are stored and 'every' appears in status.
    subscribed = _text(
        await handle_events(
            context,
            agent_name="main",
            argument="subscribe jobs job.status_changed job_id=abc --once --every 5m",
        )
    )
    assert "Stops after the first event." in subscribed
    assert "Minimum poll interval: 5m." in subscribed

    # Also supports --every=<duration> syntax.
    await handle_events(
        context,
        agent_name="main",
        argument="subscribe jobs job.status_changed job_id=def --every=30s",
    )

    subs_by_job = {sub.arguments["job_id"]: sub for sub in manager.subscriptions()}
    assert subs_by_job["abc"].once is True
    assert subs_by_job["abc"].min_poll_ms == 300_000
    assert subs_by_job["def"].once is False
    assert subs_by_job["def"].min_poll_ms == 30_000

    status_with_every = _text(await handle_events(context, agent_name="main"))
    assert "| poll |" in status_with_every
    assert "| 5m (min) |" in status_with_every
    assert "| 30s (min) |" in status_with_every
    assert "| 30s |" in status_with_every

    # Bad --every values return an error.
    for bad_cmd in (
        "subscribe jobs job.status_changed job_id=bad --every",
        "subscribe jobs job.status_changed job_id=bad --every 0s",
        "subscribe jobs job.status_changed job_id=bad --every=bogus",
    ):
        outcome = await handle_events(context, agent_name="main", argument=bad_cmd)
        assert outcome.messages[0].channel == "error", bad_cmd

    await manager.aclose()


@pytest.mark.asyncio
async def test_events_status_without_herdr_or_mcp() -> None:
    outcome = await handle_events(_context(object()), agent_name="main")

    assert outcome.messages[0].channel == "warning"
    assert "not available for this agent" in _text(outcome)


@pytest.mark.asyncio
async def test_events_status_shows_herdr_children_and_existing_wait_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HC_TERMINAL_ID", "t1")
    monkeypatch.setenv("HC_TERMINAL_SOCKET", "/unused")
    monkeypatch.setattr(hc_children, "_read_at", float("-inf"))
    monkeypatch.setattr(hc_children, "_current", HcAttachments())
    monkeypatch.setattr(hc_children, "_waiting_since", time.monotonic() - 980)
    monkeypatch.setattr(
        hc_children,
        "read_hc_attachments",
        lambda: HcAttachments(resuming=(HcChild("t2", "worker"), HcChild("t3")), services=1),
    )

    class Coordinator(_Agent):
        herdr_role = "coordinator"

    status = _text(await handle_events(_context(Coordinator()), agent_name="main"))
    assert "No event subscriptions" in status
    assert "Herdr tools: **coordinator**" in status
    assert "herdr-core children" in status
    assert "Waiting on `worker (t2)`, `t3` · 16m elapsed" in status
    assert "resumes when a child reports or exits" in status
    assert "1 service running (not counted as wake sources)" in status

    # Child status is independent of access to MCP subscriptions.
    status = _text(await handle_events(_context(object()), agent_name="main", argument="status"))
    assert "herdr-core children" in status
    assert "worker (t2)" in status


@pytest.mark.asyncio
async def test_events_select_non_tui_fallback_shows_status_and_usage() -> None:
    agent = _Agent()
    context = _context(agent)

    outcome = await handle_events(context, agent_name="main", argument="select")
    text = _text(outcome)

    assert "No event subscriptions" in text
    assert "Usage: /events" in text

    for removed_alias in ("browse", "explore"):
        bad = await handle_events(context, agent_name="main", argument=removed_alias)
        assert bad.messages[0].channel == "error"


@pytest.mark.asyncio
async def test_events_select_tui_propagates_buffer_prefill_and_refreshes() -> None:
    from fast_agent.commands.handlers.events import EventsPickerResult

    class _TuiIO(_IO):
        async def pick_events(
            self,
            *,
            manager: object,
            descriptors_by_server: object,
        ) -> EventsPickerResult:
            del manager
            assert isinstance(descriptors_by_server, dict)
            assert "jobs" in descriptors_by_server
            return EventsPickerResult(
                buffer_prefill="/events subscribe jobs job.status_changed job_id=",
            )

    agent = _Agent()
    await agent.aggregator.events.list_descriptors("jobs")
    assert agent.aggregator.list_calls == 1

    context = CommandContext(
        agent_provider=StaticAgentProvider({"main": agent}),
        current_agent_name="main",
        io=_TuiIO(),
        no_home=True,
    )
    outcome = await handle_events(context, agent_name="main", argument="select")

    assert outcome.buffer_prefill == "/events subscribe jobs job.status_changed job_id="
    assert agent.aggregator.list_calls == 2


@pytest.mark.asyncio
async def test_events_poll_reports_live_push_stream_accurately() -> None:
    agent = _Agent()
    context = _context(agent)

    sub_outcome = await handle_events(
        context, agent_name="main", argument="subscribe jobs job.log_line --push"
    )
    assert "by push" in _text(sub_outcome)
    [subscription] = agent.aggregator.events.subscriptions()

    poll_outcome = await handle_events(
        context, agent_name="main", argument=f"poll {subscription.key}"
    )
    assert "already on a live push stream" in _text(poll_outcome)
    await agent.aggregator.events.aclose()


@pytest.mark.asyncio
async def test_events_status_marks_dropped_push_stream_as_reconnecting() -> None:
    reconnect_gate = asyncio.Event()
    opens = 0

    class _DroppingAggregator(_Aggregator):
        @staticmethod
        async def _sleep(seconds: float) -> None:
            del seconds
            await reconnect_gate.wait()

        async def open_event_stream(
            self,
            server_name: str,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            cursor: str | None = None,
            max_age_ms: int | None = None,
        ) -> AsyncGenerator[EventStreamFrame]:
            del server_name, name, arguments, cursor, max_age_ms
            nonlocal opens
            opens += 1

            async def stream() -> AsyncGenerator[EventStreamFrame]:
                yield EventStreamActive(cursor="s0")
                if opens > 1:
                    await asyncio.Event().wait()

            return stream()

    agent = _Agent()
    agent.aggregator = _DroppingAggregator()
    context = _context(agent)

    await handle_events(context, agent_name="main", argument="subscribe jobs job.log_line --push")
    while agent.aggregator.events.is_push_stream_open(
        agent.aggregator.events.subscriptions()[0].key
    ):
        await asyncio.sleep(0)

    status_text = _text(await handle_events(context, agent_name="main"))
    assert "| active (reconnecting) |" in status_text
    reconnect_gate.set()
    await agent.aggregator.events.aclose()
