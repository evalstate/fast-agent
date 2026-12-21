from __future__ import annotations

import subprocess
import sys
from unittest.mock import AsyncMock

import pytest
from mcp_types import ErrorData

from fast_agent.a2a.config import A2AAgentConfig
from fast_agent.a2a.remote_agent import A2ARemoteAgent
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.integrations.hc_children import HcAttachments, HcChild
from fast_agent.mcp.events_extension import (
    EventDescriptor,
    EventOccurrence,
    ListEventsResult,
    PollEventsResult,
)
from fast_agent.mcp.mcp_aggregator import MCPAggregator
from fast_agent.mcp.tasks_extension import (
    FailedTaskResult,
    InputRequiredTaskResult,
    ModernCreateTaskResult,
)
from fast_agent.session.history_agent import HistoryAgent
from fast_agent.ui.live.background_sources import project_sources


def test_local_projections_do_not_import_a2a() -> None:
    # Use a fresh interpreter so other tests' imports cannot mask the boundary.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

from fast_agent.ui.live.background_sources import project_sources
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.integrations.hc_children import HcAttachments
from fast_agent.session.history_agent import HistoryAgent

agent = McpAgent(AgentConfig(name="local"))
attachments = HcAttachments(task_waits=("build/check (task-1)",))
assert project_sources(agent, attachments) == ([], [])
assert project_sources(HistoryAgent(agent, []), attachments) == ([], [])
tasks, watches = project_sources(ToolAgent(AgentConfig(name="local-tool")), attachments)
assert [task.label for task in tasks] == ["build/check"] and not watches

loaded = {"fast_agent.a2a.remote_agent", "a2a", "google.protobuf"} & sys.modules.keys()
assert not loaded, loaded
""",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


def test_empty_agent_does_not_access_lazy_mcp_managers(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = McpAgent(AgentConfig(name="monitor"))

    def unexpected_manager(_aggregator: MCPAggregator) -> None:
        pytest.fail("projection must not create an unused manager")

    monkeypatch.setattr(MCPAggregator, "tasks", property(unexpected_manager))
    monkeypatch.setattr(MCPAggregator, "events", property(unexpected_manager))
    assert project_sources(agent, HcAttachments()) == ([], [])


@pytest.mark.asyncio
async def test_projection_tracks_mcp_task_state_and_acknowledgement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = McpAgent(AgentConfig(name="monitor"))
    attachments = HcAttachments()
    manager = agent.aggregator.tasks
    fields = {
        "taskId": "secret-task-bearer",
        "createdAt": "2026-12-12T00:00:00Z",
        "lastUpdatedAt": "2026-12-12T00:00:00Z",
        "ttlMs": None,
        "statusMessage": "secret-tool-data",
    }
    get_task = AsyncMock(
        side_effect=[
            InputRequiredTaskResult.model_validate(fields | {"inputRequests": {}}),
            FailedTaskResult.model_validate(
                fields | {"error": ErrorData(code=1, message="secret-rpc-error")}
            ),
        ]
    )
    monkeypatch.setattr(agent.aggregator, "get_task", get_task)
    entry = manager.register_created(
        server_name="build",
        tool_name="compile",
        created=ModernCreateTaskResult.model_validate(
            fields | {"resultType": "task", "status": "working"}
        ),
        wake=False,
    )
    try:
        (task,), _ = project_sources(agent, attachments)
        assert (task.task_id, task.label, task.state, task.wake) == (
            entry.handle,
            "build/compile",
            "running",
            False,
        )
        get_task.assert_not_awaited()
        assert "secret" not in repr(task)

        manager.set_wake(entry.handle, wake=True)
        await manager.refresh_task(entry.handle)
        (task,), _ = project_sources(agent, attachments)
        assert task.state == "blocked"
        assert task.wake is True
        assert entry.handle in task.progress_text

        await manager.refresh_task(entry.handle)
        (task,), _ = project_sources(agent, attachments)
        assert task.state == "failed"
        assert "secret" not in repr(task)
        assert not entry.consumed
        assert get_task.await_count == 2

        manager.acknowledge_terminal(entry.handle)
        assert project_sources(agent, attachments) == ([], [])
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_projection_reads_active_event_subscriptions_without_arguments_or_draining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = McpAgent(AgentConfig(name="monitor"))
    manager = agent.aggregator.events
    list_events = AsyncMock(
        return_value=ListEventsResult(events=[EventDescriptor(name="release", delivery=["poll"])])
    )

    async def poll_events(
        _server: str, _name: str, _args: object, *, cursor: str | None, **_kwargs: object
    ) -> PollEventsResult:
        if cursor == "secret-cursor":
            return PollEventsResult(
                events=[
                    EventOccurrence(
                        event_id="event-id",
                        name="release",
                        timestamp="2026-12-12T00:00:00Z",
                        data={"private": "secret-event-data"},
                        cursor="next-cursor",
                    )
                ]
            )
        return PollEventsResult(events=[])

    monkeypatch.setattr(agent.aggregator, "list_events", list_events)
    monkeypatch.setattr(agent.aggregator, "poll_events", poll_events)
    passive_args = {"key": "secret-passive"}
    try:
        passive = await manager.subscribe("build", "release", passive_args, cursor="secret-cursor")
        await manager.subscribe("build", "release", {"key": "secret-active"}, wake=True)

        assert manager.pending_count == 1
        before = list_events.await_count
        tasks, watches = project_sources(agent, HcAttachments())
        assert not tasks
        assert [(watch.label, watch.wake, watch.delivery) for watch in watches] == [
            ("build/release", False, "poll"),
            ("build/release", True, "poll"),
        ]
        assert "secret" not in repr(watches)
        assert list_events.await_count == before
        assert manager.pending_count == 1

        await manager.unsubscribe(passive.key)
        _, watches = project_sources(agent, HcAttachments())
        assert len(watches) == 1 and watches[0].wake
    finally:
        await manager.aclose()


def test_hc_snapshot_distinguishes_resuming_children_from_services() -> None:
    attachments = HcAttachments(resuming=(HcChild("t3h7", "\x1b[31mbuild\x1b[0m"),), services=2)
    tasks, watches = project_sources(None, attachments)
    assert not watches
    assert [(task.kind, task.task_id, task.label, task.wake) for task in tasks] == [
        ("hc_worker", "t3h7", "build", True),
        ("hc_worker", "services", "2 hc services", False),
    ]


def test_wake_only_fallback_does_not_expose_event_arguments() -> None:
    (task,), (watch,) = project_sources(
        None,
        HcAttachments(
            event_waits=("build/release (key=secret)",), task_waits=("build/check (task-1)",)
        ),
    )
    assert task.label == "build/check" and task.wake
    assert watch.label == "build/release" and watch.wake


@pytest.mark.parametrize("wrapped", [False, True])
def test_a2a_pending_handles_survive_completion_of_an_earlier_task(wrapped: bool) -> None:
    agent = A2ARemoteAgent(AgentConfig(name="remote"), A2AAgentConfig(url="https://example.com"))
    source = HistoryAgent(agent, []) if wrapped else agent
    attachments = HcAttachments(task_waits=("build/check (task-1)",))
    agent.task_states.update(
        {
            "secret-remote-running": "TASK_STATE_WORKING",
            "secret-remote-input": "TASK_STATE_INPUT_REQUIRED",
        }
    )

    (running, blocked), _ = project_sources(source, attachments)
    assert running.state == "running"
    assert blocked.state == "blocked"
    assert "secret" not in repr((running, blocked))
    assert running.task_id != blocked.task_id

    agent.task_states["secret-remote-running"] = "TASK_STATE_COMPLETED"
    assert project_sources(source, attachments) == ([blocked], [])
    agent.reset_a2a_state()
    assert project_sources(source, attachments) == ([], [])
