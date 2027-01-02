from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp_types import CallToolResult, TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.context import Context
from fast_agent.mcp.background_wake import BackgroundWake
from fast_agent.mcp.client_connection import MCPClientConnection
from fast_agent.mcp.tasks_extension import (
    CancelTaskResult,
    CompletedTaskResult,
    GetTaskResult,
    ModernCreateTaskResult,
    UpdateTaskResult,
    WorkingTaskResult,
)
from fast_agent.mcp.tasks_manager import McpTaskManager
from fast_agent.session.hydrator import SessionHydrator
from fast_agent.session.snapshot import (
    SessionAgentSnapshot,
    SessionContinuationSnapshot,
    SessionMcpTaskSnapshot,
    SessionSnapshot,
    _capture_mcp_tasks,
    clone_session_snapshot_for_fork,
)
from fast_agent.skills.mcp_runtime import McpSkillRuntimeManager

if TYPE_CHECKING:
    from mcp_types import InputRequests, InputResponses


class _FakeResumeAggregator:
    def __init__(self) -> None:
        self._tasks = McpTaskManager(self)
        self.mcp_skills = McpSkillRuntimeManager(cast("Any", self))
        self.background_wake = BackgroundWake()
        self.get_calls = 0
        self.identity_override: dict[str, str] = {}

    @property
    def tasks(self) -> McpTaskManager:
        return self._tasks

    def tasks_capable_servers(self) -> frozenset[str]:
        return frozenset()

    def has_tracked_tasks(self) -> bool:
        return self._tasks.has_entries()

    def task_next_handle_num(self) -> int:
        return self._tasks.next_handle_num

    def attached_server_configs(self) -> dict[str, Any]:
        return {}

    def list_active_event_subscriptions(self) -> list[Any]:
        return []

    def server_identity(self, server_name: str) -> str | None:
        return self.identity_override.get(
            server_name, f"http:https://{server_name}.example.test/mcp"
        )

    def server_display_name(self, server_name: str) -> str:
        return server_name

    def resolve_server_key(self, server_name: str) -> str:
        return server_name

    async def get_task(
        self, server_name: str, task_id: str, *, interactive: bool = True
    ) -> GetTaskResult:
        del server_name, interactive
        self.get_calls += 1
        return WorkingTaskResult(
            taskId=task_id,
            status="working",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:01Z",
            ttlMs=600_000,
            pollIntervalMs=5000,
        )

    async def update_task(
        self, server_name: str, task_id: str, input_responses: InputResponses
    ) -> UpdateTaskResult:
        del server_name, task_id, input_responses
        return UpdateTaskResult()

    async def cancel_task(self, server_name: str, task_id: str) -> CancelTaskResult:
        del server_name
        del task_id
        return CancelTaskResult()

    async def fulfill_task_input_requests(
        self, server_name: str, input_requests: InputRequests
    ) -> tuple[InputResponses, list[Any]]:
        del server_name, input_requests
        return {}, []

    async def validate_and_sanitize_task_tool_result(
        self,
        server_name: str,
        tool_name: str,
        result: CallToolResult,
        *,
        interactive: bool = False,
    ) -> CallToolResult:
        del server_name, tool_name, interactive
        content = [MCPClientConnection._sanitize_content_block(item) for item in result.content]
        return result.model_copy(update={"content": content})


class _StubMcpAgent(McpAgent):
    def __init__(self, aggregator: _FakeResumeAggregator, attached: list[str]) -> None:
        super().__init__(
            config=AgentConfig(name="main", instruction="test", servers=[]),
            context=Context(),
        )
        self._aggregator = cast("Any", aggregator)
        self._attached = attached

    def list_attached_mcp_servers(self) -> list[str]:
        return list(self._attached)


@pytest.mark.asyncio
async def test_capture_fork_clear_and_hydrate_mcp_tasks() -> None:
    agg = _FakeResumeAggregator()
    entry = agg.tasks.register_created(
        server_name="jobs",
        tool_name="run_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_live_bearer_123",
            status="working",
            statusMessage="Step 2",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:01Z",
            ttlMs=600_000,
            pollIntervalMs=5000,
        ),
    )
    entry.answered_input_keys.add("approval")

    agent = _StubMcpAgent(agg, attached=["jobs"])
    captured = _capture_mcp_tasks(cast("Any", agent))
    assert len(captured) == 1
    assert captured[0].handle == "task-1"
    assert captured[0].remote_task_id == "tsk_live_bearer_123"
    assert captured[0].answered_input_keys == ["approval"]

    # Forking MUST clear mcp_tasks so forked sessions never contend over live bearer taskIds
    now = datetime.now(timezone.utc)
    snap = SessionSnapshot(
        session_id="sess-orig",
        created_at=now,
        last_activity=now,
        continuation=SessionContinuationSnapshot(
            active_agent="main",
            agents={"main": SessionAgentSnapshot(mcp_tasks=captured)},
        ),
    )
    forked = clone_session_snapshot_for_fork(
        snap,
        new_session_id="sess-fork",
        copied_history_files={},
        cloned_at=now,
    )
    assert forked.continuation.agents["main"].mcp_tasks == []

    # Hydrating into a fresh agent restores handle + answered_input_keys and warns for missing servers
    fresh_agg = _FakeResumeAggregator()
    fresh_agent = _StubMcpAgent(fresh_agg, attached=["jobs"])
    hydrator = SessionHydrator()
    warnings: list[Any] = []
    notices: list[str] = []
    agent_snap = SessionAgentSnapshot(
        mcp_tasks=[
            captured[0],
            SessionMcpTaskSnapshot(
                handle="task-2",
                remote_task_id="tsk_missing",
                server="detached_server",
                tool_name="other_job",
                status="working",
                created_at="2026-11-29T00:00:00Z",
                last_updated_at="2026-11-29T00:00:00Z",
            ),
        ]
    )
    try:
        await hydrator._restore_mcp_tasks(
            cast("Any", fresh_agent),
            "main",
            agent_snap,
            warnings,
            notices,
        )
        restored = fresh_agg.tasks.get_entry("task-1")
        assert restored is not None
        assert restored.remote_task_id == "tsk_live_bearer_123"
        assert restored.answered_input_keys == {"approval"}
        assert notices == ["Restored 1 MCP task (1 wake-enabled)."]
        assert len(warnings) == 1
        assert warnings[0].code == "mcp-task-restore-failed"
    finally:
        await fresh_agg.tasks.aclose()


@pytest.mark.asyncio
async def test_mcp_tasks_resume_rejects_endpoint_identity_mismatch() -> None:
    agg = _FakeResumeAggregator()
    agg.tasks.register_created(
        server_name="jobs",
        tool_name="run_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_origin_a",
            status="working",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=600_000,
        ),
    )
    agent = _StubMcpAgent(agg, attached=["jobs"])
    captured = _capture_mcp_tasks(cast("Any", agent))
    assert captured[0].server_identity == "http:https://jobs.example.test/mcp"

    # Resume with 'jobs' now pointing to a different endpoint -> MUST refuse & warn
    other_agg = _FakeResumeAggregator()
    other_agg.identity_override["jobs"] = "http:https://different-host.example.test/mcp"
    other_agent = _StubMcpAgent(other_agg, attached=["jobs"])
    warnings: list[Any] = []
    notices: list[str] = []
    try:
        await SessionHydrator()._restore_mcp_tasks(
            cast("Any", other_agent),
            "main",
            SessionAgentSnapshot(mcp_tasks=captured, mcp_task_next_handle=2),
            warnings,
            notices,
        )
        assert other_agg.tasks.entries() == []
        assert other_agg.get_calls == 0
        assert len(warnings) == 1
        assert warnings[0].code == "mcp-task-restore-failed"
        assert "identity" in warnings[0].message
        # High-water mark still advanced so task-1 is not recycled
        assert other_agg.tasks.next_handle_num == 2
    finally:
        await other_agg.tasks.aclose()


@pytest.mark.asyncio
async def test_mcp_tasks_resume_preserves_pending_terminal_wake_and_handle_high_water_mark() -> (
    None
):
    agg = _FakeResumeAggregator()
    entry = agg.tasks.register_created(
        server_name="jobs",
        tool_name="build",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_done_before_drain",
            status="working",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=600_000,
        ),
    )
    await agg.tasks._apply_task_state(
        entry,
        CompletedTaskResult(
            taskId="tsk_done_before_drain",
            status="completed",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:01Z",
            ttlMs=600_000,
            result=CallToolResult(
                content=[TextContent(type="text", text="Build artifact ready")]
            ).model_dump(by_alias=True, exclude_none=True),
        ),
    )
    agg.tasks._deliver_terminal_update(entry)

    agent = _StubMcpAgent(agg, attached=["jobs"])
    captured = _capture_mcp_tasks(cast("Any", agent))
    assert len(captured) == 1
    assert captured[0].pending_wake is True
    assert captured[0].terminal_detail == "Build artifact ready"

    # Resume into a fresh agent: restores pending wake directly WITHOUT re-polling server!
    fresh_agg = _FakeResumeAggregator()
    fresh_agent = _StubMcpAgent(fresh_agg, attached=["jobs"])
    warnings: list[Any] = []
    notices: list[str] = []
    try:
        await SessionHydrator()._restore_mcp_tasks(
            cast("Any", fresh_agent),
            "main",
            SessionAgentSnapshot(mcp_tasks=captured, mcp_task_next_handle=5),
            warnings,
            notices,
        )
        assert fresh_agg.get_calls == 0
        assert fresh_agg.tasks.has_wake_ready() is True
        msgs = fresh_agg.tasks.take_wake_messages()
        assert len(msgs) == 1
        assert "Build artifact ready" in msgs[0].all_text()
        # High-water mark preserved even after clearing terminal tasks
        fresh_agg.tasks.clear_terminal()
        new_entry = fresh_agg.tasks.register_created(
            server_name="jobs",
            tool_name="next_job",
            created=ModernCreateTaskResult(
                resultType="task",
                taskId="tsk_new",
                status="working",
                createdAt="2026-11-29T00:00:02Z",
                lastUpdatedAt="2026-11-29T00:00:02Z",
                ttlMs=600_000,
            ),
        )
        assert new_entry.handle == "task-5"
    finally:
        await fresh_agg.tasks.aclose()

    # Fork clears mcp_tasks while preserving mcp_task_next_handle
    now = datetime.now(timezone.utc)
    snap = SessionSnapshot(
        session_id="sess-orig",
        created_at=now,
        last_activity=now,
        continuation=SessionContinuationSnapshot(
            active_agent="main",
            agents={"main": SessionAgentSnapshot(mcp_tasks=captured, mcp_task_next_handle=5)},
        ),
    )
    forked = clone_session_snapshot_for_fork(
        snap,
        new_session_id="sess-fork",
        copied_history_files={},
        cloned_at=now,
    )
    assert forked.continuation.agents["main"].mcp_tasks == []
    assert forked.continuation.agents["main"].mcp_task_next_handle == 5


@pytest.mark.asyncio
async def test_server_identity_is_opaque_sha256_sensitive_to_query_and_fails_closed() -> None:
    from fast_agent.config import MCPServerSettings, MCPSettings, Settings
    from fast_agent.mcp.mcp_aggregator import MCPAggregator
    from fast_agent.mcp_server_registry import ServerRegistry

    def _agg_for(cfg: MCPServerSettings) -> MCPAggregator:
        settings = Settings(mcp=MCPSettings(servers={"srv": cfg}))
        ctx = Context(config=settings)
        ctx.server_registry = ServerRegistry(config=settings)
        return MCPAggregator(server_names=["srv"], connection_persistence=False, context=ctx)

    agg_room_a = _agg_for(
        MCPServerSettings(
            name="srv",
            transport="http",
            url="https://tasks.example.test/mcp?room=alpha&token=supersecret123",
        )
    )
    agg_room_b = _agg_for(
        MCPServerSettings(
            name="srv",
            transport="http",
            url="https://tasks.example.test/mcp?room=beta&token=supersecret123",
        )
    )
    agg_stdio = _agg_for(
        MCPServerSettings(
            name="srv",
            transport="stdio",
            command="uv",
            args=["run", "--api-key=secret-arg-xyz", "server.py"],
        )
    )

    id_a = agg_room_a.server_identity("srv")
    id_b = agg_room_b.server_identity("srv")
    id_stdio = agg_stdio.server_identity("srv")

    assert id_a is not None and id_a.startswith("sha256:") and len(id_a) == len("sha256:") + 24
    assert id_b is not None and id_b != id_a
    assert id_stdio is not None and id_stdio.startswith("sha256:")
    # No raw query tokens or stdio argv secrets in the fingerprint!
    assert "supersecret123" not in id_a
    assert "secret-arg-xyz" not in id_stdio

    # Hydrator MUST fail closed when server_identity is missing on an active task!
    fresh_agg = _FakeResumeAggregator()
    fresh_agent = _StubMcpAgent(fresh_agg, attached=["jobs"])
    warnings: list[Any] = []
    notices: list[str] = []
    try:
        await SessionHydrator()._restore_mcp_tasks(
            cast("Any", fresh_agent),
            "main",
            SessionAgentSnapshot(
                mcp_tasks=[
                    SessionMcpTaskSnapshot(
                        handle="task-1",
                        remote_task_id="tsk_missing_fp",
                        server="jobs",
                        server_identity=None,
                        tool_name="run_job",
                        status="working",
                        created_at="2026-11-29T00:00:00Z",
                        last_updated_at="2026-11-29T00:00:00Z",
                    )
                ]
            ),
            warnings,
            notices,
        )
        assert fresh_agg.tasks.entries() == []
        assert len(warnings) == 1
        assert warnings[0].code == "mcp-task-restore-failed"
    finally:
        await fresh_agg.tasks.aclose()


@pytest.mark.asyncio
async def test_resume_preserves_full_image_and_structured_content_without_repolling() -> None:
    import json

    from mcp_types import ImageContent

    from fast_agent.tools.tasks_tool import execute_tasks_tool

    agg = _FakeResumeAggregator()
    entry = agg.tasks.register_created(
        server_name="jobs",
        tool_name="render_plot",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_img_resume",
            status="working",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=600_000,
        ),
    )
    img = ImageContent(type="image", data="iVBORw0KGgo=", mime_type="image/png")
    await agg.tasks._apply_task_state(
        entry,
        CompletedTaskResult(
            taskId="tsk_img_resume",
            status="completed",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:01Z",
            ttlMs=600_000,
            result=CallToolResult(
                content=[img],
                structured_content={"chart": "latency", "points": 42},
            ).model_dump(by_alias=True, exclude_none=True),
        ),
    )
    agg.tasks._deliver_terminal_update(entry)

    agent = _StubMcpAgent(agg, attached=["jobs"])
    captured = _capture_mcp_tasks(cast("Any", agent))
    assert len(captured) == 1
    assert captured[0].pending_wake is True
    assert captured[0].terminal_result is not None

    # Hydrate into a fresh agent and call tasks(status) -> ZERO network polls, full image + structured_content!
    fresh_agg = _FakeResumeAggregator()
    fresh_agent = _StubMcpAgent(fresh_agg, attached=["jobs"])
    warnings: list[Any] = []
    notices: list[str] = []
    try:
        await SessionHydrator()._restore_mcp_tasks(
            cast("Any", fresh_agent),
            "main",
            SessionAgentSnapshot(mcp_tasks=captured, mcp_task_next_handle=2),
            warnings,
            notices,
        )
        assert fresh_agg.get_calls == 0
        status_res = await execute_tasks_tool(
            fresh_agg, {"action": "status", "task_id": entry.handle}
        )
        assert fresh_agg.get_calls == 0
        assert status_res.is_error is False
        assert isinstance(status_res.content[0], TextContent)
        payload = json.loads(status_res.content[0].text)
        assert payload["status"] == "completed"
        assert payload["result"]["structured_content"] == {"chart": "latency", "points": 42}
        assert payload["result"]["non_text_content_count"] == 1
        assert len(status_res.content) == 2
        assert isinstance(status_res.content[1], ImageContent)
        assert status_res.content[1].data == "iVBORw0KGgo="
    finally:
        await fresh_agg.tasks.aclose()


@pytest.mark.asyncio
async def test_handle_fork_session_clears_live_mcp_tasks_and_preserves_handle_high_water(
    tmp_path: Any,
) -> None:
    from fast_agent.commands.context import (
        CommandContext,
        NonInteractiveCommandIOBase,
        StaticAgentProvider,
    )
    from fast_agent.commands.handlers.sessions import handle_fork_session
    from fast_agent.session.session_manager import SessionManager

    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    source = manager.create_session(metadata={"title": "source"})

    agg = _FakeResumeAggregator()
    agg.tasks.register_created(
        server_name="jobs",
        tool_name="run_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_parent_bearer_1",
            status="working",
            statusMessage="Running",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:01Z",
            ttlMs=600_000,
            pollIntervalMs=5000,
        ),
    )
    agent = _StubMcpAgent(agg, attached=["jobs"])

    try:
        await manager.save_current_session(agent, agent_registry={"main": agent}, checkpoint=True)

        ctx = CommandContext(
            agent_provider=StaticAgentProvider({"main": agent}),
            current_agent_name="main",
            io=NonInteractiveCommandIOBase(),
            session_manager=manager,
        )
        outcome = await handle_fork_session(ctx, title="forked")

        forked = manager.current_session
        assert forked is not None
        assert forked.session_id != source.session_id
        assert any(
            "Left 1 active MCP task with source session." in str(msg.text)
            for msg in outcome.messages
        )
        assert agent.aggregator.has_tracked_tasks() is False
        assert agent.aggregator.task_next_handle_num() >= 2

        # Save a checkpoint on the newly forked session and verify the live agent does not
        # write the parent session's bearer taskId back into the fork.
        await manager.save_current_session(agent, agent_registry={"main": agent}, checkpoint=True)

        source_snapshot = source.load_snapshot()
        forked_snapshot = forked.load_snapshot()
        assert len(source_snapshot.continuation.agents["main"].mcp_tasks) == 1
        assert (
            source_snapshot.continuation.agents["main"].mcp_tasks[0].remote_task_id
            == "tsk_parent_bearer_1"
        )
        assert forked_snapshot.continuation.agents["main"].mcp_tasks == []
        assert forked_snapshot.continuation.agents["main"].mcp_task_next_handle >= 2
        assert agent.aggregator.task_next_handle_num() >= 2
    finally:
        await agg.tasks.aclose()


def test_server_identity_covers_stdio_cwd_and_routing_headers_but_not_credentials(
    tmp_path: Any,
) -> None:
    from fast_agent.config import MCPServerSettings, MCPSettings, Settings
    from fast_agent.mcp.mcp_aggregator import MCPAggregator
    from fast_agent.mcp_server_registry import ServerRegistry

    def _identity(cfg: MCPServerSettings) -> str | None:
        settings = Settings(mcp=MCPSettings(servers={"srv": cfg}))
        ctx = Context(config=settings, server_registry=ServerRegistry(config=settings))
        agg = MCPAggregator(server_names=["srv"], connection_persistence=False, context=ctx)
        return agg.server_identity("srv")

    def _stdio(cwd: str) -> MCPServerSettings:
        return MCPServerSettings(
            name="srv", transport="stdio", command="python", args=["server.py"], cwd=cwd
        )

    def _http(headers: dict[str, str]) -> MCPServerSettings:
        return MCPServerSettings(
            name="srv", transport="http", url="https://tasks.example.test/mcp", headers=headers
        )

    # `python server.py` in two directories is two different programs.
    assert _identity(_stdio(str(tmp_path / "a"))) != _identity(_stdio(str(tmp_path / "b")))
    assert _identity(_stdio(str(tmp_path / "a"))) == _identity(_stdio(str(tmp_path / "a")))

    # Tenant-routing headers select the endpoint; rotating credentials do not.
    acme = _identity(_http({"X-Tenant": "acme", "Authorization": "Bearer one"}))
    assert acme == _identity(_http({"X-Tenant": "acme", "Authorization": "Bearer two"}))
    assert acme != _identity(_http({"X-Tenant": "globex", "Authorization": "Bearer one"}))


@pytest.mark.asyncio
async def test_bulk_force_reconnect_reconciles_tasks_against_server_identity() -> None:
    from mcp_types import ServerCapabilities

    from fast_agent.config import MCPServerSettings
    from fast_agent.mcp.app_integrations import AppServerConfig
    from fast_agent.mcp.mcp_aggregator import MCPAggregator, _AttachmentDiscovery
    from fast_agent.mcp_server_registry import ServerRegistry

    class _OfflineAggregator(MCPAggregator):
        async def _discover_server_attachment(
            self, server_name: str, **kwargs: Any
        ) -> _AttachmentDiscovery:
            del kwargs
            return _AttachmentDiscovery(
                tools=[],
                prompts=[],
                skill_registry=None,
                app_integration_config=AppServerConfig(server_name=server_name),
                capabilities=ServerCapabilities(),
            )

    registry = ServerRegistry()
    registry.register_central(
        "jobs", MCPServerSettings(name="jobs", transport="http", url="https://jobs-a.example/mcp")
    )
    agg = _OfflineAggregator(
        server_names=["jobs"],
        connection_persistence=False,
        context=Context(server_registry=registry),
    )
    try:
        await agg.load_servers()
        entry = agg.tasks.register_created(
            server_name="jobs",
            tool_name="run_job",
            created=ModernCreateTaskResult(
                resultType="task",
                taskId="tsk_bulk_reload",
                status="working",
                createdAt=datetime.now(timezone.utc).isoformat(),
                lastUpdatedAt=datetime.now(timezone.utc).isoformat(),
                ttlMs=600_000,
                pollIntervalMs=60_000,
            ),
        )
        agg.tasks.start_background_watcher(entry.handle)

        # Same endpoint: the task survives and its watcher resumes.
        await agg.load_servers(force_connect=True)
        assert entry.expired is False
        assert entry.watcher_task is not None

        # Endpoint changed underneath a bulk reconnect: fail closed instead of polling it.
        registry.registry["jobs"] = MCPServerSettings(
            name="jobs", transport="http", url="https://jobs-b.example/mcp"
        )
        await agg.load_servers(force_connect=True)
        assert entry.expired is True
        assert entry.watcher_task is None
    finally:
        await agg.tasks.aclose()


@pytest.mark.unit
def test_capture_mcp_tasks_unwraps_history_agent() -> None:
    """save_session_history wraps agents in HistoryAgent; snapshot capture must unwrap it."""
    from fast_agent.session.history_agent import HistoryAgent
    from fast_agent.session.snapshot import _capture_mcp_task_next_handle, _capture_mcp_tasks

    agg = _FakeResumeAggregator()
    agg.tasks.register_created(
        server_name="jobs",
        tool_name="run_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_history_wrap",
            status="working",
            createdAt=datetime.now(timezone.utc).isoformat(),
            lastUpdatedAt=datetime.now(timezone.utc).isoformat(),
            ttlMs=600_000,
            pollIntervalMs=5_000,
        ),
    )
    agent = _StubMcpAgent(agg, attached=["jobs"])
    wrapped = cast("Any", HistoryAgent(agent=agent, message_history=[]))
    captured = _capture_mcp_tasks(wrapped)
    assert len(captured) == 1
    assert captured[0].handle == "task-1"
    assert captured[0].remote_task_id == "tsk_history_wrap"
    assert _capture_mcp_task_next_handle(wrapped) == 2
