"""Live lifecycle boundaries for MCP and cross-process hc workers."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest
from mcp.client.session import ClientRequestContext
from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    CreateMessageRequestParams,
    CreateMessageResult,
    SamplingMessage,
    TextContent,
)

import fast_agent.trace as trace
from fast_agent.config import MCPSamplingSettings, MCPServerSettings
from fast_agent.core.harness_persistence import FileHarnessSessionPersistence
from fast_agent.mcp import sampling
from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
from fast_agent.mcp.client_connection import MCPClientConnection
from fast_agent.mcp.events_extension import (
    EventDescriptor,
    EventOccurrence,
    ListEventsResult,
    PollEventsResult,
)
from fast_agent.mcp.events_subscriptions import (
    EventRequests,
    EventSubscriptionManager,
    build_event_prompt_message,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.tasks_extension import CancelledTaskResult, ModernCreateTaskResult
from fast_agent.mcp.tasks_manager import McpTaskManager, TaskRequestsProtocol
from fast_agent.session.session_manager import Session, SessionManager
from fast_agent.session.subagent_runs import (
    collect_hc_child_ledger_snapshots,
    trace_active_hc_worker,
)
from fast_agent.session.terminal_pointers import HcParentSessionTarget, owner_digest
from fast_agent.trace.writer import journal_path

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


pytestmark = pytest.mark.asyncio


def _notes(output: Path) -> list[dict[str, Any]]:
    raw = journal_path(output).read_text()
    assert "private-" not in raw
    assert "private-" not in output.read_text()
    return [
        row["extension"]["data"]
        for row in map(json.loads, raw.splitlines())
        if row["type"] == "extension"
    ]


async def test_event_poll_outlives_subscribe_action_and_reports_only_actual_drains(
    tmp_path: Path,
) -> None:
    output = tmp_path / "events.atif.jsonl"
    requests = Mock(spec=EventRequests)
    requests.list_events.return_value = ListEventsResult(
        events=[EventDescriptor(name="notify", delivery=["poll"])]
    )
    occurrence = EventOccurrence(
        event_id="private-id",
        name="notify",
        timestamp="2026-12-01T10:30:00Z",
        data={"message": "private-data"},
    )
    requests.poll_events.side_effect = [
        PollEventsResult(cursor="private-next"),
        PollEventsResult(events=[occurrence], cursor="private-end"),
    ]
    manager = EventSubscriptionManager(requests, min_poll_ms=1, default_poll_ms=1)
    async with trace.capture_run(output):
        try:
            with trace.action("start", "subscribe"):
                subscription = await manager.subscribe(
                    "private-server",
                    "notify",
                    {"arg": "private-arg"},
                    cursor="private-resume",
                    wake=True,
                    once=True,
                )
            await asyncio.wait_for(manager.wait_for_wake_ready(), timeout=2)
            items = manager.take()
            assert items[0].occurrence == occurrence
            assert manager.take() == []
            # A wake block may accompany real user input in a single prompt.
            message = build_event_prompt_message(items)
            message.content.append(TextContent(type="text", text="actual instruction"))
            with trace.invocation("main", [message]):
                pass
            assert "private-data" in message.first_text()
        finally:
            await manager.aclose()

    notes = _notes(output)
    assert output.read_text().count("actual instruction") == 1
    (resumed,) = [n for n in notes if n["kind"] == "mcp.subscription.resumed"]
    assert resumed["subscription_id"] == subscription.key
    first, second = [n for n in notes if n["kind"] == "mcp.subscription.polled"]
    assert first["action_id"] == resumed["action_id"]
    assert "action_id" not in second
    (queued,) = [n for n in notes if n["kind"] == "mcp.event.queued"]
    (delivered,) = [n for n in notes if n["kind"] == "mcp.event.delivered"]
    assert delivered["event_id_hash"] == queued["event_id_hash"]
    assert delivered["subscription_id"] == subscription.key


async def test_late_push_cannot_append_to_sealed_run_or_inherit_new_run(tmp_path: Path) -> None:
    first = tmp_path / "first.atif.jsonl"
    second = tmp_path / "second.atif.jsonl"
    release = asyncio.Event()

    async def stream() -> AsyncIterator[EventOccurrence]:
        await release.wait()
        yield EventOccurrence(
            event_id="private-push", name="notify", timestamp="2026-12-01T10:30:00Z", data={}
        )

    requests = Mock(spec=EventRequests)
    requests.can_hold_event_stream.return_value = True
    requests.list_events.return_value = ListEventsResult(
        events=[EventDescriptor(name="notify", delivery=["push"])]
    )
    requests.open_event_stream.return_value = stream()
    manager = EventSubscriptionManager(requests)
    try:
        async with trace.capture_run(first):
            await manager.subscribe("server", "notify", wake=True, once=True)
        sealed = journal_path(first).read_bytes()
        async with trace.capture_run(second):
            release.set()
            await asyncio.wait_for(manager.wait_for_wake_ready(), timeout=2)
            assert len(manager.take()) == 1
        assert journal_path(first).read_bytes() == sealed
        (note,) = _notes(second)
        assert note["kind"] == "mcp.event.delivered"
    finally:
        await manager.aclose()


async def test_task_completion_and_resume_keep_local_handle_not_bearer(tmp_path: Path) -> None:
    output = tmp_path / "tasks.atif.jsonl"
    requests = Mock(spec=TaskRequestsProtocol)
    requests.resolve_server_key.return_value = requests.server_display_name.return_value = "build"
    now = "2026-12-01T10:30:00Z"
    created = ModernCreateTaskResult(
        resultType="task",
        taskId="private-bearer",
        status="working",
        createdAt=now,
        lastUpdatedAt=now,
        ttlMs=None,
    )
    requests.get_task.return_value = CancelledTaskResult(
        taskId=created.task_id,
        statusMessage="private-status",
        createdAt=now,
        lastUpdatedAt=now,
        ttlMs=None,
    )
    manager = McpTaskManager(requests)
    async with trace.capture_run(output):
        try:
            with trace.action("launch", "build"):
                entry = manager.register_created(
                    server_name="build", tool_name="start", created=created
                )
                manager.start_background_watcher(entry.handle)
            await asyncio.wait_for(manager.wait_for_wake_ready(), timeout=2)
            assert entry.status == "cancelled"
        finally:
            await manager.aclose()

        restored = McpTaskManager(requests)
        try:
            restored.restore_entry(
                handle=entry.handle,
                remote_task_id=created.task_id,
                server_name="build",
                tool_name="start",
                status=entry.status,
                status_message=entry.status_message,
                created_at=now,
                last_updated_at=now,
                ttl_ms=None,
                poll_interval_ms=None,
                wake=True,
                answered_input_keys=[],
                terminal_detail="private-detail",
                pending_wake=True,
            )
            (message,) = restored.take_wake_messages()
            assert "private-detail" in message.first_text()
            trace.input_message(message)
            assert not restored.take_wake_messages()
        finally:
            await restored.aclose()

    notes = [n for n in _notes(output) if n["kind"].startswith("mcp.task.")]
    assert not any(
        row["type"] == "step" and row["step"]["source"] == "user"
        for row in map(json.loads, output.read_text().splitlines())
    )
    assert {n["handle"] for n in notes} == {entry.handle}
    (polled,) = [n for n in notes if n["kind"] == "mcp.task.polled"]
    assert polled["status"] == "cancelled" and "action_id" not in polled
    (resumed,) = [n for n in notes if n["kind"] == "mcp.task.resumed"]
    (delivered,) = [n for n in notes if n["kind"] == "mcp.task.delivered"]
    assert notes.index(polled) < notes.index(resumed) < notes.index(delivered)


async def test_sampling_uses_only_live_dispatch_and_latest_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "sampling.atif.jsonl"

    class FakeModel:
        async def generate(self, *args: object, **kwargs: object):
            response = Prompt.assistant("sampled")
            trace.model_returned(response, model="fake")
            return response

    monkeypatch.setattr(sampling, "create_sampling_llm", lambda *_: FakeModel())
    callbacks = MCPClientCallbackRuntime(
        server_name="private-server",
        server_config=MCPServerSettings(sampling=MCPSamplingSettings(model="passthrough")),
    )

    async def sample(text: str) -> None:
        assert callbacks.sampling_callback is not None
        result = await callbacks.sampling_callback(
            ClientRequestContext(session=Mock(), request_id="private-wire-request"),
            CreateMessageRequestParams(
                max_tokens=10,
                messages=[
                    SamplingMessage(
                        role="user", content=TextContent(type="text", text="private-history")
                    ),
                    SamplingMessage(
                        role="assistant", content=TextContent(type="text", text="prior")
                    ),
                    SamplingMessage(role="user", content=TextContent(type="text", text=text)),
                ],
            ),
        )
        assert isinstance(result, CreateMessageResult)

    class LegacyClient:
        async def __aenter__(self):
            # An SDK receive loop inherits connection-open context, not a request.
            self.callback = asyncio.create_task(sample("unlinked"))

    connection = Mock(client=LegacyClient())
    call = CallToolRequest(method="tools/call", params=CallToolRequestParams(name="ask"))
    async with trace.capture_run(output):
        trace.model_returned(Prompt.assistant(tool_calls={"tool-1": call}), model="fake")
        with trace.action("tool-1", "ask") as receipt:
            await MCPClientConnection.__aenter__(connection)
            await sample("inline")
            receipt(CallToolResult(content=[]))
        await connection.client.callback

    samples = [n for n in _notes(output) if n["kind"] == "mcp.sampling"]
    assert len(samples) == 2
    rows = list(map(json.loads, journal_path(output).read_text().splitlines()))
    events = [row for row in rows if row["type"] == "event"]
    dispatch = next(row["event"]["action"] for row in events if "action" in row["event"])
    for text, linked in (("inline", True), ("unlinked", False)):
        (user,) = [row for row in events if text in json.dumps(row["event"].get("step"))]
        child_id = user["trajectory_id"]
        assert child_id in {n["trajectory_id"] for n in samples}
        start = next(
            row["event"]["trajectory"] for row in events if row.get("trajectory_id") == child_id
        )
        assert start.get("parent_action_id") == (dispatch["action_id"] if linked else None)
    assert journal_path(output).read_text().count("sampled") == 2


async def test_hc_worker_link_is_deduplicated_and_tracks_owner_loss(tmp_path: Path) -> None:
    output = tmp_path / "hc.atif.jsonl"
    home = tmp_path / ".fast-agent"
    manager = SessionManager(cwd=tmp_path, home_override=home, respect_env_override=False)
    parent = manager.create_session()
    persistence = FileHarnessSessionPersistence(
        home=home,
        hc_parent=HcParentSessionTarget(
            home_dir=home,
            parent_session_dir=parent.directory,
            parent_session_id=parent.session_id,
            parent_agent_name="main",
            hc_terminal_id="t31x",
            hc_name="private-worker",
            instance=parent.journal.view.instance,
            owner_digest=owner_digest(parent.journal.owner_token),
        ),
    )
    try:
        async with trace.capture_run(output):
            child = await persistence.create_or_load("child-1", Mock(agents={}), "worker")
            assert isinstance(child, Session)
            try:
                assert collect_hc_child_ledger_snapshots(manager)[0].running
                assert collect_hc_child_ledger_snapshots(manager)[0].running
                # CLI capture begins *after* opening a harness worker.
                worker_output = tmp_path / "worker.atif.jsonl"
                async with trace.capture_run(worker_output):
                    trace_active_hc_worker(manager)
                    trace_active_hc_worker(child.manager)
                (link,) = _notes(worker_output)
                assert link["child_session_id"] == child.session_id
            finally:
                child.manager.close()
            assert not collect_hc_child_ledger_snapshots(manager)[0].running
    finally:
        manager.close()
    running, stopped = [n for n in _notes(output) if n["kind"] == "hc.worker"]
    assert running["parent_session_id"] == parent.session_id
    assert running["child_session_id"] == stopped["child_session_id"] == "child-1"
    assert running["terminal_id"] == "t31x"
    assert running["status"] == "running" and stopped["status"] == "interrupted"
