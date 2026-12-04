from __future__ import annotations

import asyncio
import json

import pytest
from mcp.shared.exceptions import MCPError
from mcp_types import (
    INVALID_PARAMS,
    CallToolResult,
    ElicitRequest,
    ElicitRequestURLParams,
    ElicitResult,
    ImageContent,
    InputRequests,
    InputResponses,
    TextContent,
)

from fast_agent.mcp.background_wake import BackgroundWake
from fast_agent.mcp.client_connection import MCPClientConnection
from fast_agent.mcp.tasks_extension import (
    CancelledTaskResult,
    CancelTaskResult,
    CompletedTaskResult,
    GetTaskResult,
    InputRequiredTaskResult,
    ModernCreateTaskResult,
    UpdateTaskResult,
    WorkingTaskResult,
)
from fast_agent.mcp.tasks_manager import McpTaskManager
from fast_agent.mcp.tool_result_metadata import url_elicitation_required_payload
from fast_agent.mcp.url_elicitation_required import URLElicitationDisplayItem
from fast_agent.tools.tasks_tool import TASKS_TOOL_NAME, build_tasks_tool, execute_tasks_tool


class _FakeTasksAggregator:
    def __init__(self) -> None:
        self._tasks = McpTaskManager(self)
        self.background_wake = BackgroundWake()
        self.next_get: GetTaskResult | Exception | None = None
        self.get_queue: list[GetTaskResult | Exception] = []
        self.url_elicitations: list[URLElicitationDisplayItem] = []

    @property
    def tasks(self) -> McpTaskManager:
        return self._tasks

    def tasks_capable_servers(self) -> frozenset[str]:
        return frozenset()

    def has_tracked_tasks(self) -> bool:
        return bool(self._tasks.entries)

    def server_display_name(self, server_name: str) -> str:
        return server_name

    def resolve_server_key(self, server_name: str) -> str:
        return server_name

    def server_identity(self, server_name: str) -> str | None:
        return f"sha256:{server_name}"

    async def get_task(
        self, server_name: str, task_id: str, *, interactive: bool = True
    ) -> GetTaskResult:
        del server_name, task_id, interactive
        nxt = self.get_queue.pop(0) if self.get_queue else self.next_get
        assert nxt is not None
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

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
    ) -> tuple[InputResponses, list[URLElicitationDisplayItem]]:
        del server_name
        return (
            {key: ElicitResult(action="accept") for key in input_requests},
            list(self.url_elicitations),
        )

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


@pytest.mark.asyncio
async def test_tasks_tool_list_status_wait_wake_cancel_never_leaks_remote_id() -> None:
    tool = build_tasks_tool()
    assert tool.name == TASKS_TOOL_NAME

    agg = _FakeTasksAggregator()
    entry = agg.tasks.register_created(
        server_name="jobs",
        tool_name="run_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_private_secret_id",
            status="working",
            statusMessage="Running step 1",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=None,
        ),
    )

    listed = await execute_tasks_tool(agg, {"action": "list"})
    assert listed.is_error is False
    assert isinstance(listed.content[0], TextContent)
    assert "tsk_private_secret_id" not in listed.content[0].text
    payload = json.loads(listed.content[0].text)
    assert payload["tasks"][0]["task_id"] == entry.handle

    wake_off = await execute_tasks_tool(
        agg, {"action": "wake", "task_id": entry.handle, "wake": False}
    )
    assert wake_off.is_error is False
    assert entry.wake is False

    agg.next_get = CompletedTaskResult(
        taskId="tsk_private_secret_id",
        status="completed",
        createdAt="2026-11-29T00:00:00Z",
        lastUpdatedAt="2026-11-29T00:00:01Z",
        ttlMs=None,
        result=CallToolResult(content=[TextContent(type="text", text="All done")]).model_dump(
            by_alias=True, exclude_none=True
        ),
    )
    waited = await execute_tasks_tool(
        agg, {"action": "wait", "task_id": entry.handle, "wait_sec": 5}
    )
    assert waited.is_error is False
    assert isinstance(waited.content[0], TextContent)
    assert "tsk_private_secret_id" not in waited.content[0].text
    waited_payload = json.loads(waited.content[0].text)
    assert waited_payload["status"] == "completed"
    assert waited_payload["result"]["text"] == "All done"

    # Cancel a second active task
    entry2 = agg.tasks.register_created(
        server_name="jobs",
        tool_name="run_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_private_secret_2",
            status="working",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=None,
        ),
    )
    # Cooperative cancel: server still working -> reported as cancellation requested
    agg.next_get = WorkingTaskResult(
        taskId="tsk_private_secret_2",
        status="working",
        createdAt="2026-11-29T00:00:00Z",
        lastUpdatedAt="2026-11-29T00:00:01Z",
        ttlMs=None,
    )
    cancel_req = await execute_tasks_tool(agg, {"action": "cancel", "task_id": entry2.handle})
    assert cancel_req.is_error is False
    assert isinstance(cancel_req.content[0], TextContent)
    cancel_req_payload = json.loads(cancel_req.content[0].text)
    assert entry2.status == "working"
    assert entry2.cancellation_requested is True
    assert cancel_req_payload["cancelled"] is False
    assert "Cancellation requested" in cancel_req_payload["message"]

    # Once server confirms cancelled, cancel reports confirmed cancellation
    agg.next_get = CancelledTaskResult(
        taskId="tsk_private_secret_2",
        status="cancelled",
        createdAt="2026-11-29T00:00:00Z",
        lastUpdatedAt="2026-11-29T00:00:02Z",
        ttlMs=None,
    )
    cancelled = await execute_tasks_tool(agg, {"action": "cancel", "task_id": entry2.handle})
    assert cancelled.is_error is False
    assert entry2.status == "cancelled"

    bad = await execute_tasks_tool(agg, {"action": "status", "task_id": "task-999"})
    assert bad.is_error is True
    await agg.tasks.aclose()


@pytest.mark.asyncio
async def test_tasks_tool_redacts_playground_unknown_task_id() -> None:
    agg = _FakeTasksAggregator()
    secret_id = "tsk_playground_secret_42"
    entry = agg.tasks.register_created(
        server_name="playground",
        tool_name="countdown",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId=secret_id,
            status="working",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=None,
        ),
    )
    agg.next_get = MCPError(INVALID_PARAMS, f"Unknown taskId: {secret_id}")
    res = await execute_tasks_tool(agg, {"action": "status", "task_id": entry.handle})
    assert res.is_error is False
    assert isinstance(res.content[0], TextContent)
    assert secret_id not in res.content[0].text
    assert entry.handle in res.content[0].text
    payload = json.loads(res.content[0].text)
    assert payload["status"] == "expired"


@pytest.mark.asyncio
async def test_tasks_tool_preserves_image_content_and_surfaces_url_elicitation() -> None:
    agg = _FakeTasksAggregator()
    entry = agg.tasks.register_created(
        server_name="media",
        tool_name="render_chart",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_media_1",
            status="input_required",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=None,
        ),
    )
    approval_token = "one-time-approval-token"
    approval_url = f"https://auth.example.test/approve?token={approval_token}"
    agg.url_elicitations = [
        URLElicitationDisplayItem(
            url=approval_url,
            message="Approve chart export",
            elicitation_id="elicit-1",
        )
    ]
    image_block = ImageContent(type="image", data="iVBORw0KGgo=", mime_type="image/png")
    agg.get_queue = [
        InputRequiredTaskResult(
            taskId="tsk_media_1",
            status="input_required",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:01Z",
            ttlMs=None,
            inputRequests={
                "auth": ElicitRequest(
                    params=ElicitRequestURLParams(
                        mode="url",
                        elicitation_id="elicit-1",
                        message="Approve chart export",
                        url=approval_url,
                    )
                )
            },
        ),
        CompletedTaskResult(
            taskId="tsk_media_1",
            status="completed",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:02Z",
            ttlMs=None,
            result=CallToolResult(content=[image_block]).model_dump(
                by_alias=True, exclude_none=True
            ),
        ),
    ]

    waited = await execute_tasks_tool(
        agg, {"action": "wait", "task_id": entry.handle, "wait_sec": 5}
    )
    assert waited.is_error is False
    assert isinstance(waited.content[0], TextContent)
    payload = json.loads(waited.content[0].text)
    assert payload["status"] == "completed"
    assert payload["result"]["non_text_content_count"] == 1
    # Non-text ImageContent is preserved alongside the JSON summary.
    assert len(waited.content) == 2
    assert isinstance(waited.content[1], ImageContent)
    assert waited.content[1].data == "iVBORw0KGgo="
    # Approval URLs are available to the human UI but not in model-visible JSON.
    url_payload = url_elicitation_required_payload(waited)
    assert url_payload is not None
    assert url_payload.elicitations[0].url == approval_url

    listed = await execute_tasks_tool(agg, {"action": "list"})
    status_res = await execute_tasks_tool(agg, {"action": "status", "task_id": entry.handle})
    assert len(status_res.content) == 2
    assert isinstance(status_res.content[1], ImageContent)

    for response in (waited, listed, status_res):
        assert response.is_error is False
        assert isinstance(response.content[0], TextContent)
        assert approval_url not in response.content[0].text
        assert approval_token not in response.content[0].text

    # Input-required keys containing remote_task_id are redacted in tasks(status)
    secret_id = "tsk_key_leak_99"
    entry_in = agg.tasks.register_created(
        server_name="media",
        tool_name="confirm_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId=secret_id,
            status="input_required",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=None,
        ),
    )
    agg.next_get = InputRequiredTaskResult(
        taskId=secret_id,
        status="input_required",
        createdAt="2026-11-29T00:00:00Z",
        lastUpdatedAt="2026-11-29T00:00:01Z",
        ttlMs=None,
        inputRequests={
            f"prompt-{secret_id}": ElicitRequest(
                params=ElicitRequestURLParams(
                    mode="url",
                    elicitation_id="el-2",
                    message="Confirm",
                    url="https://auth.example.test/confirm",
                )
            )
        },
    )
    in_status = await execute_tasks_tool(agg, {"action": "status", "task_id": entry_in.handle})
    assert isinstance(in_status.content[0], TextContent)
    assert secret_id not in in_status.content[0].text
    in_payload = json.loads(in_status.content[0].text)
    assert in_payload["input_required_keys"] == [f"prompt-{entry_in.handle}"]


@pytest.mark.asyncio
async def test_tasks_tool_status_acknowledges_terminal_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agg = _FakeTasksAggregator()
    acknowledged: list[str] = []
    original_ack = agg.tasks.acknowledge_terminal

    def _record_ack(handle: str) -> None:
        acknowledged.append(handle)
        original_ack(handle)

    monkeypatch.setattr(agg.tasks, "acknowledge_terminal", _record_ack)

    entry = agg.tasks.register_created(
        server_name="jobs",
        tool_name="run_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_ack_1",
            status="working",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=None,
        ),
    )

    try:
        agg.next_get = WorkingTaskResult(
            taskId="tsk_ack_1",
            status="working",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:01Z",
            ttlMs=None,
        )
        working_res = await execute_tasks_tool(agg, {"action": "status", "task_id": entry.handle})
        assert working_res.is_error is False
        assert acknowledged == []

        agg.next_get = CompletedTaskResult(
            taskId="tsk_ack_1",
            status="completed",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:02Z",
            ttlMs=None,
            result=CallToolResult(content=[TextContent(type="text", text="Done")]).model_dump(
                by_alias=True, exclude_none=True
            ),
        )
        done_res = await execute_tasks_tool(agg, {"action": "status", "task_id": entry.handle})
        assert done_res.is_error is False
        assert acknowledged == [entry.handle]

        expired_entry = agg.tasks.register_created(
            server_name="jobs",
            tool_name="run_job",
            created=ModernCreateTaskResult(
                resultType="task",
                taskId="tsk_ack_expired",
                status="working",
                createdAt="2026-11-29T00:00:00Z",
                lastUpdatedAt="2026-11-29T00:00:00Z",
                ttlMs=None,
            ),
        )
        agg.next_get = MCPError(INVALID_PARAMS, "Unknown taskId: tsk_ack_expired")
        exp_res = await execute_tasks_tool(
            agg, {"action": "status", "task_id": expired_entry.handle}
        )
        assert exp_res.is_error is False
        assert acknowledged == [entry.handle, expired_entry.handle]
    finally:
        await agg.tasks.aclose()


class _ScriptedWakeSource:
    def __init__(self) -> None:
        self.ready = asyncio.Event()

    def has_wake_ready(self) -> bool:
        return self.ready.is_set()

    async def wait_for_wake_ready(self) -> None:
        await self.ready.wait()

    def take_wake_messages(self) -> list:
        return []

    def active_wait_items(self) -> tuple:
        return ()

    async def start_configured(self) -> None:
        return None


@pytest.mark.asyncio
async def test_tasks_tool_wait_returns_when_another_background_update_arrives() -> None:
    agg = _FakeTasksAggregator()
    source = _ScriptedWakeSource()
    agg.background_wake.register_source(source)
    entry = agg.tasks.register_created(
        server_name="jobs",
        tool_name="run_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_long_job",
            status="working",
            statusMessage="RUNNING",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=None,
            pollIntervalMs=10_000,
        ),
    )
    agg.next_get = WorkingTaskResult(
        taskId="tsk_long_job",
        status="working",
        statusMessage="RUNNING",
        createdAt="2026-11-29T00:00:00Z",
        lastUpdatedAt="2026-11-29T00:00:00Z",
        ttlMs=None,
        pollIntervalMs=10_000,
    )
    try:
        waiting = asyncio.create_task(
            execute_tasks_tool(agg, {"action": "wait", "task_id": entry.handle, "wait_sec": 30})
        )
        await asyncio.sleep(0.05)
        assert not waiting.done()
        source.ready.set()
        async with asyncio.timeout(2):
            waited = await waiting

        assert isinstance(waited.content[0], TextContent)
        payload = json.loads(waited.content[0].text)
        assert payload["status"] == "working"
        assert payload["wait_ended"] == "background updates arrived"
    finally:
        await agg.tasks.aclose()


class _SlowPollTasksAggregator(_FakeTasksAggregator):
    async def get_task(
        self, server_name: str, task_id: str, *, interactive: bool = True
    ) -> GetTaskResult:
        await asyncio.sleep(0.05)
        return await super().get_task(server_name, task_id, interactive=interactive)


@pytest.mark.asyncio
async def test_tasks_tool_wait_returns_at_once_when_an_update_is_already_queued() -> None:
    agg = _SlowPollTasksAggregator()
    source = _ScriptedWakeSource()
    source.ready.set()
    agg.background_wake.register_source(source)
    entry = agg.tasks.register_created(
        server_name="jobs",
        tool_name="run_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_queued_update",
            status="working",
            statusMessage="RUNNING",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=None,
            pollIntervalMs=10_000,
        ),
    )
    agg.next_get = WorkingTaskResult(
        taskId="tsk_queued_update",
        status="working",
        statusMessage="RUNNING",
        createdAt="2026-11-29T00:00:00Z",
        lastUpdatedAt="2026-11-29T00:00:00Z",
        ttlMs=None,
        pollIntervalMs=10_000,
    )
    try:
        async with asyncio.timeout(2):
            waited = await execute_tasks_tool(
                agg, {"action": "wait", "task_id": entry.handle, "wait_sec": 30}
            )

        assert isinstance(waited.content[0], TextContent)
        assert json.loads(waited.content[0].text)["wait_ended"] == "background updates arrived"
    finally:
        await agg.tasks.aclose()
