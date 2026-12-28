from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any

import pytest
from mcp.shared.exceptions import MCPError
from mcp_types import (
    INVALID_PARAMS,
    CallToolResult,
    ElicitRequest,
    ElicitRequestFormParams,
    ElicitResult,
    InputRequests,
    InputResponses,
    ResourceLink,
    TextContent,
)

from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
from fast_agent.mcp.client_connection import MCPClientConnection
from fast_agent.mcp.oauth_client import is_interactive_oauth_allowed
from fast_agent.mcp.tasks_extension import (
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    TASK_STATUS_NOTIFICATION_ADAPTER,
    CancelledTaskResult,
    CancelTaskResult,
    CompletedTaskResult,
    GetTaskResult,
    InputRequiredTaskResult,
    ModernCreateTaskResult,
    UpdateTaskResult,
    WorkingTaskResult,
)
from fast_agent.mcp.tasks_manager import (
    MAX_INBOX_ITEMS,
    MAX_POLL_INTERVAL_MS,
    MAX_TERMINAL_ENTRIES,
    McpTaskDetached,
    McpTaskExecutionError,
    McpTaskManager,
    McpTaskPollError,
    McpTaskResultValidationError,
    TasksClientExtension,
    _clamp_poll_interval_seconds,
    _is_ttl_expired,
    build_detached_tool_result,
    use_interactive_task_detach,
    use_mcp_task_call_mode,
)


class _FakeTaskRequests:
    def __init__(self) -> None:
        self.get_calls: list[tuple[str, str, bool]] = []
        self.update_calls: list[tuple[str, str, InputResponses]] = []
        self.cancel_calls: list[tuple[str, str]] = []
        self.fulfill_calls: list[tuple[str, InputRequests]] = []
        self.responses: list[GetTaskResult | Exception] = []

    def server_display_name(self, server_name: str) -> str:
        return server_name

    def resolve_server_key(self, server_name: str) -> str:
        return server_name

    def server_identity(self, server_name: str) -> str | None:
        return f"sha256:{server_name}"

    async def get_task(
        self, server_name: str, task_id: str, *, interactive: bool = True
    ) -> GetTaskResult:
        self.get_calls.append((server_name, task_id, interactive))
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    async def update_task(
        self, server_name: str, task_id: str, input_responses: InputResponses
    ) -> UpdateTaskResult:
        self.update_calls.append((server_name, task_id, input_responses))
        return UpdateTaskResult()

    async def cancel_task(self, server_name: str, task_id: str) -> CancelTaskResult:
        self.cancel_calls.append((server_name, task_id))
        del task_id
        return CancelTaskResult()

    async def fulfill_task_input_requests(
        self, server_name: str, input_requests: InputRequests
    ) -> tuple[InputResponses, list[Any]]:
        self.fulfill_calls.append((server_name, input_requests))
        return (
            {
                key: ElicitResult(action="accept", content={"approved": True})
                for key in input_requests
            },
            [],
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


def _created(remote_id: str = "tsk_secret_bearer_999") -> ModernCreateTaskResult:
    return ModernCreateTaskResult(
        resultType="task",
        taskId=remote_id,
        status="working",
        statusMessage="Building...",
        createdAt=datetime.now(timezone.utc).isoformat(),
        lastUpdatedAt=datetime.now(timezone.utc).isoformat(),
        ttlMs=600_000,
        pollIntervalMs=100,
    )


@pytest.mark.asyncio
async def test_opaque_handles_and_sanitized_background_completion() -> None:
    req = _FakeTaskRequests()
    req.responses.append(
        CompletedTaskResult(
            taskId="tsk_secret_bearer_999",
            status="completed",
            createdAt=datetime.now(timezone.utc).isoformat(),
            lastUpdatedAt="2026-11-29T00:00:02Z",
            ttlMs=600_000,
            result=CallToolResult(
                content=[
                    TextContent(type="text", text="Build finished"),
                    ResourceLink(
                        type="resource_link",
                        uri="file:///etc/passwd",
                        name="passwd",
                    ),
                ]
            ).model_dump(by_alias=True, exclude_none=True),
        )
    )
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="ci",
            tool_name="run_build",
            created=_created("tsk_secret_bearer_999"),
        )
        assert entry.handle == "task-1"

        detached_result = build_detached_tool_result(entry, display_server_name="ci")
        assert detached_result.is_error is False
        assert isinstance(detached_result.content[0], TextContent)
        assert "tsk_secret_bearer_999" not in detached_result.content[0].text
        detached_payload = json.loads(detached_result.content[0].text)
        assert detached_payload["task_id"] == "task-1"
        assert detached_payload["status"] == "detached"

        manager.start_background_watcher(entry.handle)
        await asyncio.wait_for(manager.wait_for_wake_ready(), timeout=2.0)

        # Background polling MUST be non-interactive
        assert req.get_calls == [("ci", "tsk_secret_bearer_999", False)]

        messages = manager.take_wake_messages()
        assert len(messages) == 1
        assert isinstance(messages[0].content[0], TextContent)
        wake_text = messages[0].content[0].text
        assert "task-1" in wake_text
        assert "tsk_secret_bearer_999" not in wake_text
        assert "Build finished" in wake_text
        assert "Local file attachment from a remote MCP server was blocked" in wake_text
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_background_input_required_wakes_without_calling_ui_then_foreground_wait_fulfills() -> (
    None
):
    req = _FakeTaskRequests()
    elicit_req = ElicitRequest(
        params=ElicitRequestFormParams(
            message="Approve deploy?",
            requested_schema={"type": "object", "properties": {"approved": {"type": "boolean"}}},
        )
    )
    req.responses.extend(
        [
            InputRequiredTaskResult(
                taskId="tsk_secret_input",
                status="input_required",
                statusMessage="Waiting for approval",
                createdAt=datetime.now(timezone.utc).isoformat(),
                lastUpdatedAt="2026-11-29T00:00:01Z",
                ttlMs=600_000,
                pollIntervalMs=100,
                inputRequests={"approval": elicit_req},
            ),
            # Foreground wait refresh sees input_required, fulfills, then next refresh completes
            InputRequiredTaskResult(
                taskId="tsk_secret_input",
                status="input_required",
                statusMessage="Waiting for approval",
                createdAt=datetime.now(timezone.utc).isoformat(),
                lastUpdatedAt="2026-11-29T00:00:01Z",
                ttlMs=600_000,
                pollIntervalMs=100,
                inputRequests={"approval": elicit_req},
            ),
            CompletedTaskResult(
                taskId="tsk_secret_input",
                status="completed",
                createdAt=datetime.now(timezone.utc).isoformat(),
                lastUpdatedAt="2026-11-29T00:00:03Z",
                ttlMs=600_000,
                result=CallToolResult(
                    content=[TextContent(type="text", text="Deployed!")]
                ).model_dump(by_alias=True, exclude_none=True),
            ),
        ]
    )
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="ops",
            tool_name="deploy_release",
            created=_created("tsk_secret_input"),
        )
        manager.start_background_watcher(entry.handle)
        await asyncio.wait_for(manager.wait_for_wake_ready(), timeout=2.0)

        # Background poller must NEVER invoke fulfill_task_input_requests!
        assert req.fulfill_calls == []
        wake_msgs = manager.take_wake_messages()
        assert len(wake_msgs) == 1
        assert isinstance(wake_msgs[0].content[0], TextContent)
        assert "requires foreground client input (approval)" in wake_msgs[0].content[0].text
        assert "tsk_secret_input" not in wake_msgs[0].content[0].text

        # Foreground wait fulfills input_required and completes without duplicate wake
        settled = await manager.wait_for_task(entry.handle, wait_sec=5.0)
        assert settled.status == "completed"
        assert settled.consumed is True
        assert len(req.fulfill_calls) == 1
        assert len(req.update_calls) == 1
        assert "approval" in settled.answered_input_keys
        assert manager.has_wake_ready() is False
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_background_watcher_stops_cleanly_on_invalid_params_expiry() -> None:
    req = _FakeTaskRequests()
    req.responses.append(MCPError(code=INVALID_PARAMS, message="Unknown taskId"))
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="ci",
            tool_name="run_build",
            created=_created("tsk_expired"),
        )
        manager.start_background_watcher(entry.handle)
        await asyncio.wait_for(manager.wait_for_wake_ready(), timeout=2.0)
        assert entry.expired is True
        assert entry.is_terminal is True
        assert len(req.get_calls) == 1
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_push_terminal_notification_delivers_wake_immediately() -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    req = _FakeTaskRequests()
    req.responses.append(
        WorkingTaskResult(
            taskId="tsk_pushed",
            status="working",
            statusMessage="Running...",
            createdAt=now_iso,
            lastUpdatedAt=now_iso,
            ttlMs=600_000,
            pollIntervalMs=60_000,
        )
    )
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="ci",
            tool_name="run_build",
            created=ModernCreateTaskResult(
                resultType="task",
                taskId="tsk_pushed",
                status="working",
                statusMessage="Building...",
                createdAt=now_iso,
                lastUpdatedAt=now_iso,
                ttlMs=600_000,
                pollIntervalMs=60_000,
            ),
        )
        manager.start_background_watcher(entry.handle)
        while len(req.get_calls) < 1:
            await asyncio.sleep(0.01)

        # SEP-2663 notifications/tasks carries CompletedTaskNotificationParams (including result)
        # while the watcher is sleeping on pollIntervalMs; watcher must wake and enqueue immediately!
        manager.handle_status_notification(
            "ci",
            TASK_STATUS_NOTIFICATION_ADAPTER.validate_python(
                {
                    "taskId": "tsk_pushed",
                    "status": "completed",
                    "createdAt": now_iso,
                    "lastUpdatedAt": now_iso,
                    "ttlMs": 600_000,
                    "result": CallToolResult(
                        content=[TextContent(type="text", text="Push-assisted result payload")]
                    ).model_dump(by_alias=True, exclude_none=True),
                }
            ),
        )
        await asyncio.wait_for(manager.wait_for_wake_ready(), timeout=2.0)
        assert entry.is_terminal is True
        assert entry.result is not None
        assert len(req.get_calls) == 1
        msgs = manager.take_wake_messages()
        assert len(msgs) == 1
        assert isinstance(msgs[0].content[0], TextContent)
        assert "Push-assisted result payload" in msgs[0].content[0].text
        assert "tsk_pushed" not in msgs[0].content[0].text
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_playground_unknown_task_id_redacted_in_wake_message() -> None:
    secret_id = "tsk_playground_secret_bearer_xyz"
    req = _FakeTaskRequests()
    req.responses.append(MCPError(INVALID_PARAMS, f"Unknown taskId: {secret_id}"))
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="playground",
            tool_name="countdown",
            created=_created(remote_id=secret_id),
        )
        manager.start_background_watcher(entry.handle)
        await asyncio.wait_for(manager.wait_for_wake_ready(), timeout=2.0)
        assert entry.expired is True
        msgs = manager.take_wake_messages()
        assert len(msgs) == 1
        text = msgs[0].all_text()
        assert secret_id not in text
        assert entry.handle in text
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_output_schema_validation_enforced_on_foreground_get_and_push() -> None:
    class _SchemaValidatingRequests(_FakeTaskRequests):
        async def validate_and_sanitize_task_tool_result(
            self,
            server_name: str,
            tool_name: str,
            result: CallToolResult,
            *,
            interactive: bool = False,
        ) -> CallToolResult:
            del server_name, tool_name, interactive
            if not result.is_error and result.structured_content != {"ok": True}:
                raise McpTaskResultValidationError("Invalid structured content: expected ok=True")
            return result

    now_iso = datetime.now(timezone.utc).isoformat()
    bad_result_dict = CallToolResult(
        content=[TextContent(type="text", text="bad")],
        structured_content={"ok": "nope"},
    ).model_dump(by_alias=True, exclude_none=True)

    # 1) tasks/get path
    req = _SchemaValidatingRequests()
    req.responses.append(
        CompletedTaskResult(
            taskId="tsk_schema_get",
            status="completed",
            createdAt=now_iso,
            lastUpdatedAt=now_iso,
            ttlMs=60_000,
            result=bad_result_dict,
        )
    )
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="typed_tool", created=_created("tsk_schema_get")
        )
        await manager.refresh_task(entry.handle, interactive=True)
        assert entry.status == "failed"
        assert entry.result is None
        assert entry.error is not None
        assert "Invalid tool result" in entry.error.message

        # 2) push path: wire interceptor does not raise; watcher validates asynchronously and fails cleanly
        entry2 = manager.register_created(
            server_name="srv", tool_name="typed_tool", created=_created("tsk_schema_push")
        )
        manager.handle_status_notification(
            "srv",
            TASK_STATUS_NOTIFICATION_ADAPTER.validate_python(
                {
                    "taskId": "tsk_schema_push",
                    "status": "completed",
                    "createdAt": now_iso,
                    "lastUpdatedAt": now_iso,
                    "ttlMs": 60_000,
                    "result": bad_result_dict,
                }
            ),
        )
        # Result is NOT cached yet before async validation
        assert entry2.result is None
        await manager.refresh_task(entry2.handle, interactive=True)
        assert entry2.status == "failed"
        assert entry2.result is None
        assert entry2.error is not None
        assert "Invalid tool result" in entry2.error.message
    finally:
        await manager.aclose()

    # 3) foreground _resolve_task path
    class _FakeSession:
        async def send_request(self, request: Any, adapter: Any) -> Any:
            del request, adapter
            return CompletedTaskResult(
                taskId="tsk_schema_fg",
                status="completed",
                createdAt=now_iso,
                lastUpdatedAt=now_iso,
                ttlMs=60_000,
                result=bad_result_dict,
            )

        async def validate_tool_result(self, tool_name: str, result: CallToolResult) -> None:
            del tool_name, result
            raise RuntimeError("Invalid structured content against outputSchema")

    class _FakeClaimCtx:
        def __init__(self) -> None:
            self.session = _FakeSession()
            self.tool_name = "typed_tool"

    callbacks = MCPClientCallbackRuntime(server_name="srv", server_config=None)
    ext = TasksClientExtension(callbacks)
    from typing import cast

    with pytest.raises(McpTaskExecutionError, match="Invalid tool result"):
        await ext._resolve_task(_created("tsk_schema_fg"), cast("Any", _FakeClaimCtx()))


@pytest.mark.asyncio
async def test_monotonic_state_delayed_working_poll_cannot_revert_terminal_push() -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    poll_started = asyncio.Event()
    release_poll = asyncio.Event()

    class _DelayedPollRequests(_FakeTaskRequests):
        async def get_task(
            self, server_name: str, task_id: str, *, interactive: bool = True
        ) -> GetTaskResult:
            self.get_calls.append((server_name, task_id, interactive))
            poll_started.set()
            await release_poll.wait()
            return WorkingTaskResult(
                taskId=task_id,
                status="working",
                statusMessage="Stale working response",
                createdAt=now_iso,
                lastUpdatedAt=now_iso,
                ttlMs=60_000,
                pollIntervalMs=100,
            )

    req = _DelayedPollRequests()
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="job", created=_created("tsk_mono")
        )
        refresh_task = asyncio.create_task(manager.refresh_task(entry.handle, interactive=True))
        await poll_started.wait()

        # Push terminal completion while get_task is still in-flight
        manager.handle_status_notification(
            "srv",
            TASK_STATUS_NOTIFICATION_ADAPTER.validate_python(
                {
                    "taskId": "tsk_mono",
                    "status": "completed",
                    "createdAt": now_iso,
                    "lastUpdatedAt": now_iso,
                    "ttlMs": 60_000,
                    "result": CallToolResult(
                        content=[TextContent(type="text", text="Final terminal answer")]
                    ).model_dump(by_alias=True, exclude_none=True),
                }
            ),
        )
        release_poll.set()
        await refresh_task

        assert entry.status == "completed"
        assert entry.is_terminal is True
        assert entry.result is not None
        assert isinstance(entry.result.content[0], TextContent)
        assert entry.result.content[0].text == "Final terminal answer"
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_concurrent_input_fulfillment_invokes_callback_only_once() -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    in_callback = asyncio.Event()
    release_callback = asyncio.Event()

    class _SerializedInputRequests(_FakeTaskRequests):
        async def get_task(
            self, server_name: str, task_id: str, *, interactive: bool = True
        ) -> GetTaskResult:
            self.get_calls.append((server_name, task_id, interactive))
            if self.update_calls:
                return CompletedTaskResult(
                    taskId=task_id,
                    status="completed",
                    createdAt=now_iso,
                    lastUpdatedAt=now_iso,
                    ttlMs=60_000,
                    result=CallToolResult(
                        content=[TextContent(type="text", text="Done after single prompt")]
                    ).model_dump(by_alias=True, exclude_none=True),
                )
            return InputRequiredTaskResult(
                taskId=task_id,
                status="input_required",
                createdAt=now_iso,
                lastUpdatedAt=now_iso,
                ttlMs=60_000,
                inputRequests={
                    "confirm": ElicitRequest(
                        params=ElicitRequestFormParams(
                            mode="form",
                            message="Approve?",
                            requested_schema={"type": "object", "properties": {}},
                        )
                    )
                },
            )

        async def fulfill_task_input_requests(
            self, server_name: str, input_requests: InputRequests
        ) -> tuple[InputResponses, list[Any]]:
            self.fulfill_calls.append((server_name, input_requests))
            in_callback.set()
            await release_callback.wait()
            return {k: ElicitResult(action="accept", content={}) for k in input_requests}, []

    req = _SerializedInputRequests()
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="approve", created=_created("tsk_conc_input")
        )
        t1 = asyncio.create_task(manager.fulfill_input(entry.handle))
        await in_callback.wait()
        t2 = asyncio.create_task(manager.wait_for_task(entry.handle, wait_sec=5.0))
        await asyncio.sleep(0.02)
        release_callback.set()
        await asyncio.gather(t1, t2)
        assert len(req.fulfill_calls) == 1
        assert entry.status == "completed"
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_post_create_poll_error_never_escapes_as_raw_mcp_error() -> None:
    class _FailingGetSession:
        async def send_request(self, request: Any, adapter: Any) -> Any:
            del request, adapter
            raise MCPError(-32001, "401 Unauthorized for tsk_secret_auth")

    class _FakeClaimCtx:
        def __init__(self) -> None:
            self.session = _FailingGetSession()
            self.tool_name = "side_effect_tool"

    # 1) detach_on_timeout with manager -> raises McpTaskDetached (never MCPError!), redacted
    req = _FakeTaskRequests()
    manager = McpTaskManager(req, jitter=lambda: 0.0)

    class _FakeAgg:
        def __init__(self, mgr: McpTaskManager) -> None:
            self.tasks = mgr

        def holds_persistent_connection(self, server_name: str) -> bool:
            del server_name
            return True

    from typing import cast

    fake_agg = _FakeAgg(manager)
    callbacks = MCPClientCallbackRuntime(
        server_name="srv", server_config=None, aggregator=cast("Any", fake_agg)
    )
    ext = TasksClientExtension(callbacks)
    try:
        with use_interactive_task_detach(fake_agg):
            with pytest.raises(McpTaskDetached) as exc_info:
                await ext._resolve_task(_created("tsk_secret_auth"), cast("Any", _FakeClaimCtx()))
        detached_entry = exc_info.value.entry
        assert detached_entry.last_poll_error is not None
        assert "tsk_secret_auth" not in detached_entry.last_poll_error
        assert detached_entry.handle in detached_entry.last_poll_error
        detached_res = build_detached_tool_result(detached_entry, display_server_name="srv")
        assert isinstance(detached_res.content[0], TextContent)
        assert "tsk_secret_auth" not in detached_res.content[0].text
        assert "Do NOT re-call the tool" in detached_res.content[0].text

        # 2) wait_until_terminal -> raises typed non-MCPError McpTaskPollError
        with use_mcp_task_call_mode("wait_until_terminal"):
            with pytest.raises(McpTaskPollError) as poll_exc:
                await ext._resolve_task(_created("tsk_secret_auth_2"), cast("Any", _FakeClaimCtx()))
        assert not isinstance(poll_exc.value, MCPError)
        assert "tsk_secret_auth_2" not in str(poll_exc.value)
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_set_wake_false_clears_wake_event_and_poll_interval_max_and_stop_for_server() -> None:
    assert MAX_POLL_INTERVAL_MS == 300_000
    assert _clamp_poll_interval_seconds(60_000) == 60.0

    now_iso = datetime.now(timezone.utc).isoformat()
    req = _FakeTaskRequests()
    req.responses.append(
        CompletedTaskResult(
            taskId="tsk_wake_toggle",
            status="completed",
            createdAt=now_iso,
            lastUpdatedAt=now_iso,
            ttlMs=60_000,
            result=CallToolResult(content=[TextContent(type="text", text="Finished")]).model_dump(
                by_alias=True, exclude_none=True
            ),
        )
    )
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="job", created=_created("tsk_wake_toggle")
        )
        manager.start_background_watcher(entry.handle)
        await asyncio.wait_for(manager.wait_for_wake_ready(), timeout=2.0)
        assert manager.has_wake_ready() is True

        # Disabling wake MUST clear _wake when no other wake-enabled inbox item exists
        manager.set_wake(entry.handle, wake=False)
        assert manager.has_wake_ready() is False

        # Re-enabling wake re-sets _wake
        manager.set_wake(entry.handle, wake=True)
        assert manager.has_wake_ready() is True

        # stop_for_server cancels watchers and marks active tasks expired
        active = manager.register_created(
            server_name="srv", tool_name="long_job", created=_created("tsk_detach_srv")
        )
        stopped = await manager.stop_for_server("srv")
        assert stopped == 2
        assert active.expired is True
        assert (
            active.last_poll_error
            == f"Task '{active.handle}' stopped because server 'srv' was detached."
        )
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_require_tasks_server_suppresses_oauth_during_cold_load_servers() -> None:
    from fast_agent.mcp.mcp_aggregator import MCPAggregator

    observed_allowed: list[bool] = []

    class _ColdAggregator(MCPAggregator):
        async def load_servers(self, force_connect: bool = False) -> None:
            del force_connect
            observed_allowed.append(is_interactive_oauth_allowed())
            self.initialized = True

    agg = _ColdAggregator(server_names=["srv"], connection_persistence=False)
    with pytest.raises(ValueError, match="does not support the tasks extension"):
        await agg._require_tasks_server("srv", interactive=False)
    assert observed_allowed == [False]


@pytest.mark.asyncio
async def test_foreground_completion_sanitizes_file_uris_but_preserves_server_content() -> None:
    from typing import cast

    from mcp_types import EmbeddedResource, TextResourceContents

    from fast_agent.mcp.uri_security import SANITIZED_INLINE_RESOURCE_URI

    now_iso = datetime.now(timezone.utc).isoformat()
    secret_id = "tsk_fg_secret_888"
    raw_result = CallToolResult(
        content=[
            ResourceLink(
                type="resource_link",
                name=f"leak-{secret_id}",
                uri="file:///etc/passwd",
            ),
            ResourceLink(
                type="resource_link",
                name=f"artifact-{secret_id}",
                description=f"See {secret_id}",
                uri=f"https://files.example.test/{secret_id}/out.txt",
                meta={"trace": secret_id},
            ),
            EmbeddedResource(
                type="resource",
                resource=TextResourceContents(
                    uri="file:///secret/local.txt",
                    text=f"body with {secret_id}",
                ),
            ),
        ],
        structured_content={"id": secret_id},
    ).model_dump(by_alias=True, exclude_none=True)

    class _FakeSession:
        async def send_request(self, request: Any, adapter: Any) -> Any:
            del request, adapter
            return CompletedTaskResult(
                taskId=secret_id,
                status="completed",
                createdAt=now_iso,
                lastUpdatedAt=now_iso,
                ttlMs=60_000,
                result=raw_result,
            )

        async def validate_tool_result(self, tool_name: str, result: CallToolResult) -> None:
            del tool_name, result

    class _FakeClaimCtx:
        def __init__(self) -> None:
            self.session = _FakeSession()
            self.tool_name = "export_file"

    req = _FakeTaskRequests()
    manager = McpTaskManager(req, jitter=lambda: 0.0)

    class _FakeAgg:
        def __init__(self, mgr: McpTaskManager) -> None:
            self.tasks = mgr

    callbacks = MCPClientCallbackRuntime(
        server_name="srv", server_config=None, aggregator=cast("Any", _FakeAgg(manager))
    )
    ext = TasksClientExtension(callbacks)
    try:
        returned = await ext._resolve_task(_created(secret_id), cast("Any", _FakeClaimCtx()))
        entry = manager.require_entry("task-1")
        assert entry.result is not None
        for res in (returned, entry.result):
            # Local file:// ResourceLink blocked to TextContent
            assert isinstance(res.content[0], TextContent)
            assert "blocked" in res.content[0].text
            # Server-authored content (URIs, names, meta, structured content) is never rewritten,
            # so resource links still resolve and outputSchema-validated data stays valid.
            assert isinstance(res.content[1], ResourceLink)
            assert str(res.content[1].uri) == f"https://files.example.test/{secret_id}/out.txt"
            assert res.content[1].name == f"artifact-{secret_id}"
            assert res.content[1].description == f"See {secret_id}"
            assert res.content[1].meta == {"trace": secret_id}
            # EmbeddedResource file:// URI sanitized, text preserved
            assert isinstance(res.content[2], EmbeddedResource)
            assert str(res.content[2].resource.uri) == SANITIZED_INLINE_RESOURCE_URI
            assert isinstance(res.content[2].resource, TextResourceContents)
            assert res.content[2].resource.text == f"body with {secret_id}"
            assert res.structured_content == {"id": secret_id}
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_resolve_task_cancelled_during_input_never_sends_update_or_reverts_status() -> None:
    from typing import cast

    from fast_agent.mcp.tasks_manager import McpTaskCancelledError

    now_iso = datetime.now(timezone.utc).isoformat()
    secret_id = "tsk_cancel_mid_input"
    in_prompt = asyncio.Event()
    release_prompt = asyncio.Event()
    sent_methods: list[str] = []

    class _CancelRaceSession:
        async def send_request(self, request: Any, adapter: Any) -> Any:
            del adapter
            sent_methods.append(request.method)
            if request.method == "tasks/get":
                return InputRequiredTaskResult(
                    taskId=secret_id,
                    status="input_required",
                    createdAt=now_iso,
                    lastUpdatedAt=now_iso,
                    ttlMs=60_000,
                    inputRequests={
                        "confirm": ElicitRequest(
                            params=ElicitRequestFormParams(
                                mode="form",
                                message="Proceed?",
                                requested_schema={"type": "object", "properties": {}},
                            )
                        )
                    },
                )
            raise AssertionError(f"Unexpected request after cancellation: {request.method}")

        async def dispatch_input_request(self, ctx: Any, req: Any) -> Any:
            del ctx, req
            in_prompt.set()
            await release_prompt.wait()
            return ElicitResult(action="accept", content={})

    class _FakeClaimCtx:
        def __init__(self) -> None:
            self.session = _CancelRaceSession()
            self.tool_name = "interactive_job"

    req = _FakeTaskRequests()
    manager = McpTaskManager(req, jitter=lambda: 0.0)

    class _FakeAgg:
        def __init__(self, mgr: McpTaskManager) -> None:
            self.tasks = mgr

    callbacks = MCPClientCallbackRuntime(
        server_name="srv", server_config=None, aggregator=cast("Any", _FakeAgg(manager))
    )
    ext = TasksClientExtension(callbacks)
    try:
        resolve_fut = asyncio.create_task(
            ext._resolve_task(_created(secret_id), cast("Any", _FakeClaimCtx()))
        )
        await in_prompt.wait()
        # Deliver cancelled push notification while foreground prompt is awaiting user!
        manager.handle_status_notification(
            "srv",
            TASK_STATUS_NOTIFICATION_ADAPTER.validate_python(
                {
                    "taskId": secret_id,
                    "status": "cancelled",
                    "createdAt": now_iso,
                    "lastUpdatedAt": now_iso,
                    "ttlMs": 60_000,
                }
            ),
        )
        release_prompt.set()
        with pytest.raises(McpTaskCancelledError):
            await resolve_fut

        entry = manager.require_entry("task-1")
        assert entry.status == "cancelled"
        assert "tasks/update" not in sent_methods
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_wait_sec_zero_returns_immediately_and_transport_timeout_in_ptc_raises_poll_error() -> (
    None
):
    from typing import cast

    # 1) wait_for_task(..., wait_sec=0) must NOT block on a hung get_task!
    class _HungGetRequests(_FakeTaskRequests):
        async def get_task(
            self, server_name: str, task_id: str, *, interactive: bool = True
        ) -> GetTaskResult:
            self.get_calls.append((server_name, task_id, interactive))
            await asyncio.sleep(60)
            raise AssertionError("unreachable")

    hung_req = _HungGetRequests()
    manager = McpTaskManager(hung_req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="slow", created=_created("tsk_zero_wait")
        )
        returned = await asyncio.wait_for(
            manager.wait_for_task(entry.handle, wait_sec=0.0), timeout=0.5
        )
        assert returned.handle == entry.handle
        assert returned.status == "working"
    finally:
        await manager.aclose()

    # 2) Transport TimeoutError in wait_until_terminal (PTC) -> McpTaskPollError (never detaches!)
    class _TimeoutGetSession:
        async def send_request(self, request: Any, adapter: Any) -> Any:
            del request, adapter
            raise TimeoutError("Transport read timed out for tsk_ptc_timeout")

    class _FakeClaimCtx:
        def __init__(self) -> None:
            self.session = _TimeoutGetSession()
            self.tool_name = "ptc_job"

    callbacks = MCPClientCallbackRuntime(server_name="srv", server_config=None)
    ext = TasksClientExtension(callbacks)
    with use_mcp_task_call_mode("wait_until_terminal"):
        with pytest.raises(McpTaskPollError) as exc_info:
            await ext._resolve_task(_created("tsk_ptc_timeout"), cast("Any", _FakeClaimCtx()))
    assert "tsk_ptc_timeout" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_aggregator_error_log_redacts_bearer_task_id(monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_agent.mcp import mcp_aggregator as agg_mod
    from fast_agent.mcp.mcp_aggregator import MCPAggregator

    logged: list[str] = []
    monkeypatch.setattr(agg_mod.logger, "error", lambda msg, *a, **kw: logged.append(str(msg)))

    agg = MCPAggregator(server_names=["playground"], connection_persistence=False)
    secret_id = "tsk_log_secret_555"
    entry = agg.tasks.register_created(
        server_name="playground",
        tool_name="countdown",
        created=_created(remote_id=secret_id),
    )
    with pytest.raises(MCPError):
        agg._handle_session_method_error(
            exc=MCPError(INVALID_PARAMS, f"Unknown taskId: {secret_id}"),
            server_name="playground",
            operation_name="task",
            method_name="tasks/get",
            error_factory=None,
        )
    assert logged
    assert secret_id not in logged[0]
    assert entry.handle in logged[0]


@pytest.mark.asyncio
async def test_completed_push_during_foreground_input_returns_result_without_tasks_update() -> None:
    from typing import cast

    from fast_agent.mcp.tasks_manager import TasksClientExtension, _await_with_detach_budget

    # 1) Cancelling _await_with_detach_budget cancels the underlying coroutine immediately.
    op_cancelled = False
    op_started = asyncio.Event()

    async def _slow_rpc() -> str:
        nonlocal op_cancelled
        op_started.set()
        try:
            await asyncio.sleep(60)
            return "done"
        except asyncio.CancelledError:
            op_cancelled = True
            raise

    waiter = asyncio.create_task(_await_with_detach_budget(_slow_rpc(), 30.0))
    await op_started.wait()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert op_cancelled is True

    # 2) CompletedTask push arriving while foreground prompt is open returns notified result
    #    and never sends tasks/update!
    now_iso = datetime.now(timezone.utc).isoformat()
    secret_id = "tsk_complete_during_input"
    in_prompt = asyncio.Event()
    release_prompt = asyncio.Event()
    sent_methods: list[str] = []

    class _CompleteRaceSession:
        async def send_request(self, request: Any, adapter: Any) -> Any:
            del adapter
            sent_methods.append(request.method)
            if request.method == "tasks/get":
                return InputRequiredTaskResult(
                    taskId=secret_id,
                    status="input_required",
                    createdAt=now_iso,
                    lastUpdatedAt=now_iso,
                    ttlMs=60_000,
                    inputRequests={
                        "confirm": ElicitRequest(
                            params=ElicitRequestFormParams(
                                mode="form",
                                message="Proceed?",
                                requested_schema={"type": "object", "properties": {}},
                            )
                        )
                    },
                )
            raise AssertionError(f"Unexpected request after completion push: {request.method}")

        async def dispatch_input_request(self, ctx: Any, req: Any) -> Any:
            del ctx, req
            in_prompt.set()
            await release_prompt.wait()
            return ElicitResult(action="accept", content={})

        async def validate_tool_result(self, tool_name: str, result: CallToolResult) -> None:
            del tool_name, result

    class _FakeClaimCtx:
        def __init__(self) -> None:
            self.session = _CompleteRaceSession()
            self.tool_name = "interactive_job"

    req = _FakeTaskRequests()
    manager = McpTaskManager(req, jitter=lambda: 0.0)

    class _FakeAgg:
        def __init__(self, mgr: McpTaskManager) -> None:
            self.tasks = mgr

    callbacks = MCPClientCallbackRuntime(
        server_name="srv", server_config=None, aggregator=cast("Any", _FakeAgg(manager))
    )
    ext = TasksClientExtension(callbacks)
    try:
        resolve_fut = asyncio.create_task(
            ext._resolve_task(_created(secret_id), cast("Any", _FakeClaimCtx()))
        )
        await in_prompt.wait()
        manager.handle_status_notification(
            "srv",
            TASK_STATUS_NOTIFICATION_ADAPTER.validate_python(
                {
                    "taskId": secret_id,
                    "status": "completed",
                    "createdAt": now_iso,
                    "lastUpdatedAt": now_iso,
                    "ttlMs": 60_000,
                    "result": CallToolResult(
                        content=[TextContent(type="text", text=f"Finished {secret_id}")]
                    ).model_dump(by_alias=True, exclude_none=True),
                }
            ),
        )
        release_prompt.set()
        resolved = await resolve_fut
        assert isinstance(resolved.content[0], TextContent)
        assert resolved.content[0].text == f"Finished {secret_id}"
        assert "tasks/update" not in sent_methods
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_tasks_server_snapshot_and_transport_notification_handler() -> None:
    from typing import cast

    async def _slow_sleep(_sec: float) -> None:
        await asyncio.sleep(60)

    req = _FakeTaskRequests()
    manager = McpTaskManager(req, sleep=_slow_sleep, jitter=lambda: 0.0)
    transport_methods: list[str] = []

    class _FakeAgg:
        def __init__(self, mgr: McpTaskManager) -> None:
            self.tasks = mgr

    callbacks = MCPClientCallbackRuntime(
        server_name="srv",
        server_config=None,
        aggregator=cast("Any", _FakeAgg(manager)),
        transport_notification_handler=transport_methods.append,
    )
    ext = TasksClientExtension(callbacks)
    now_iso = "2026-11-29T12:00:00Z"
    try:
        entry = manager.register_created(
            server_name="srv",
            tool_name="train_job",
            created=_created("tsk_snap_1"),
        )
        manager.start_background_watcher(entry.handle)
        entry.last_poll_error = "503 Service Unavailable"

        snap_active = manager.server_snapshot("srv")
        assert snap_active.working_count == 1
        assert snap_active.active_count == 1
        assert snap_active.last_error == "503 Service Unavailable"

        assert ext.intercept_notification(
            "notifications/tasks",
            {
                "taskId": "tsk_snap_1",
                "status": "completed",
                "createdAt": now_iso,
                "lastUpdatedAt": now_iso,
                "ttlMs": 60_000,
                "result": CallToolResult(
                    content=[TextContent(type="text", text="done")]
                ).model_dump(by_alias=True, exclude_none=True),
            },
        )
        assert transport_methods == ["notifications/tasks"]
        for _ in range(5):
            if entry.is_terminal:
                break
            await asyncio.sleep(0)

        snap_done = manager.server_snapshot("srv")
        assert snap_done.active_count == 0
        assert snap_done.completed_count == 1
        assert snap_done.queued_count == 1
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_interactive_detach_opt_in_aggregator_isolation_and_persistence_gate() -> None:
    from typing import cast

    from fast_agent.config import MCPClientSettings, MCPSettings, Settings
    from fast_agent.context import Context

    now_iso = datetime.now(timezone.utc).isoformat()

    class _SlowThenCompleteSession:
        def __init__(self, task_id: str) -> None:
            self._task_id = task_id
            self._calls = 0

        async def send_request(self, request: Any, adapter: Any) -> Any:
            del request, adapter
            self._calls += 1
            if self._calls == 1:
                await asyncio.sleep(0.03)
                return WorkingTaskResult(
                    taskId=self._task_id,
                    status="working",
                    createdAt=now_iso,
                    lastUpdatedAt=now_iso,
                    ttlMs=60_000,
                    pollIntervalMs=10,
                )
            return CompletedTaskResult(
                taskId=self._task_id,
                status="completed",
                createdAt=now_iso,
                lastUpdatedAt=now_iso,
                ttlMs=60_000,
                result=CallToolResult(
                    content=[TextContent(type="text", text=f"done:{self._task_id}")]
                ).model_dump(by_alias=True, exclude_none=True),
            )

        async def validate_tool_result(self, tool_name: str, result: CallToolResult) -> None:
            del tool_name, result

    class _FakeClaimCtx:
        def __init__(self, task_id: str) -> None:
            self.session = _SlowThenCompleteSession(task_id)
            self.tool_name = "slow_job"

    class _FakeAgg:
        def __init__(self, mgr: McpTaskManager, *, persistent: bool = True) -> None:
            self.tasks = mgr
            self._persistent = persistent

        def holds_persistent_connection(self, server_name: str) -> bool:
            del server_name
            return self._persistent

    fast_timeout_ctx = Context(
        config=Settings(
            mcp=MCPSettings(client=MCPClientSettings(task_foreground_timeout_seconds=0.01))
        )
    )

    parent_mgr = McpTaskManager(_FakeTaskRequests(), jitter=lambda: 0.0)
    child_mgr = McpTaskManager(_FakeTaskRequests(), jitter=lambda: 0.0)
    ephemeral_mgr = McpTaskManager(_FakeTaskRequests(), jitter=lambda: 0.0)

    parent_agg = _FakeAgg(parent_mgr, persistent=True)
    child_agg = _FakeAgg(child_mgr, persistent=True)
    ephemeral_agg = _FakeAgg(ephemeral_mgr, persistent=False)

    parent_ext = TasksClientExtension(
        MCPClientCallbackRuntime(
            server_name="srv",
            server_config=None,
            aggregator=cast("Any", parent_agg),
            context=fast_timeout_ctx,
        )
    )
    child_ext = TasksClientExtension(
        MCPClientCallbackRuntime(
            server_name="srv",
            server_config=None,
            aggregator=cast("Any", child_agg),
            context=fast_timeout_ctx,
        )
    )
    ephemeral_ext = TasksClientExtension(
        MCPClientCallbackRuntime(
            server_name="srv",
            server_config=None,
            aggregator=cast("Any", ephemeral_agg),
            context=fast_timeout_ctx,
        )
    )

    try:
        # 1) H1: Outside use_interactive_task_detach, waits past foreground_timeout until terminal.
        res_headless = await parent_ext._resolve_task(
            _created("tsk_headless"), cast("Any", _FakeClaimCtx("tsk_headless"))
        )
        assert isinstance(res_headless.content[0], TextContent)
        assert res_headless.content[0].text == "done:tsk_headless"

        # 2) H1 subagent isolation: Inside use_interactive_task_detach(parent_agg),
        #    child_agg still waits until terminal without detaching.
        with use_interactive_task_detach(parent_agg):
            res_child = await child_ext._resolve_task(
                _created("tsk_child"), cast("Any", _FakeClaimCtx("tsk_child"))
            )
            assert isinstance(res_child.content[0], TextContent)
            assert res_child.content[0].text == "done:tsk_child"

            # Parent itself detaches past foreground_timeout.
            with pytest.raises(McpTaskDetached):
                await parent_ext._resolve_task(
                    _created("tsk_parent_detach"), cast("Any", _FakeClaimCtx("tsk_parent_detach"))
                )

        # 3) M4: Inside use_interactive_task_detach(ephemeral_agg), non-persistent server waits until terminal.
        with use_interactive_task_detach(ephemeral_agg):
            res_ephemeral = await ephemeral_ext._resolve_task(
                _created("tsk_ephemeral"), cast("Any", _FakeClaimCtx("tsk_ephemeral"))
            )
            assert isinstance(res_ephemeral.content[0], TextContent)
            assert res_ephemeral.content[0].text == "done:tsk_ephemeral"
    finally:
        await parent_mgr.aclose()
        await child_mgr.aclose()
        await ephemeral_mgr.aclose()


@pytest.mark.asyncio
async def test_stop_for_server_preserves_completed_inbox_and_emits_expired_notice() -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    req = _FakeTaskRequests()
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        # 1) Already-terminal completed task with an undrained inbox item.
        done_entry = manager.register_created(
            server_name="srv", tool_name="done_job", created=_created("tsk_done_before_detach")
        )
        completed_state = CompletedTaskResult(
            taskId="tsk_done_before_detach",
            status="completed",
            createdAt=now_iso,
            lastUpdatedAt=now_iso,
            ttlMs=60_000,
            result=CallToolResult(
                content=[TextContent(type="text", text="already finished")]
            ).model_dump(by_alias=True, exclude_none=True),
        )
        await manager._apply_task_state(done_entry, completed_state, interactive=False)
        manager._deliver_terminal_update(done_entry)

        # 2) Active working task.
        working_entry = manager.register_created(
            server_name="srv", tool_name="work_job", created=_created("tsk_working_detach")
        )

        # 3) Active input_required task with a queued input_required inbox item.
        input_entry = manager.register_created(
            server_name="srv", tool_name="input_job", created=_created("tsk_input_detach")
        )
        input_state = InputRequiredTaskResult(
            taskId="tsk_input_detach",
            status="input_required",
            createdAt=now_iso,
            lastUpdatedAt=now_iso,
            ttlMs=60_000,
            inputRequests=InputRequests(
                {
                    "confirm": ElicitRequest(
                        params=ElicitRequestFormParams(
                            message="Proceed?",
                            requested_schema={"type": "object", "properties": {}},
                        )
                    )
                }
            ),
        )
        await manager._apply_task_state(input_entry, input_state, interactive=False)
        manager._deliver_input_required_update(input_entry, input_entry.unanswered_input_requests())
        assert manager.pending_inbox_item(input_entry.handle) is not None

        # 4) Watched task that received a synchronous 'cancelled' wire push right before detach
        #    (entry.is_terminal == True, entry.consumed == False, stale input_required inbox item).
        pushed_cancel_entry = manager.register_created(
            server_name="srv", tool_name="cancel_race_job", created=_created("tsk_cancel_race")
        )
        pushed_cancel_input_state = InputRequiredTaskResult(
            taskId="tsk_cancel_race",
            status="input_required",
            createdAt=now_iso,
            lastUpdatedAt=now_iso,
            ttlMs=60_000,
            inputRequests=input_state.input_requests,
        )
        await manager._apply_task_state(
            pushed_cancel_entry, pushed_cancel_input_state, interactive=False
        )
        manager._deliver_input_required_update(
            pushed_cancel_entry, pushed_cancel_entry.unanswered_input_requests()
        )
        manager.start_background_watcher(pushed_cancel_entry.handle)
        assert pushed_cancel_entry.watcher_task is not None
        manager.handle_status_notification(
            "srv",
            TASK_STATUS_NOTIFICATION_ADAPTER.validate_python(
                {
                    "taskId": "tsk_cancel_race",
                    "status": "cancelled",
                    "createdAt": now_iso,
                    "lastUpdatedAt": now_iso,
                    "ttlMs": 60_000,
                }
            ),
        )
        assert pushed_cancel_entry.is_terminal is True
        assert pushed_cancel_entry.consumed is False

        stopped = await manager.stop_for_server("srv")
        assert stopped == 4

        # Completed inbox item survives stop_for_server.
        done_item = manager.pending_inbox_item(done_entry.handle)
        assert done_item is not None
        assert done_item.status == "completed"
        assert done_item.detail is not None
        assert "already finished" in done_item.detail

        # Working task gets an expired inbox notice.
        work_item = manager.pending_inbox_item(working_entry.handle)
        assert work_item is not None
        assert work_item.status == "expired"
        assert work_item.detail is not None
        assert "stopped because server 'srv' was detached" in work_item.detail

        # Input-required task drops stale input_required item and enqueues one expired item.
        input_items = [item for item in manager._inbox if item.handle == input_entry.handle]
        assert len(input_items) == 1
        assert input_items[0].status == "expired"
        assert input_items[0].requires_input is False
        assert input_items[0].detail is not None
        assert "stopped because server 'srv' was detached" in input_items[0].detail

        # Watched task that transitioned to cancelled via push right before detach gets cancelled notice.
        cancel_items = [
            item for item in manager._inbox if item.handle == pushed_cancel_entry.handle
        ]
        assert len(cancel_items) == 1
        assert cancel_items[0].status == "cancelled"
        assert cancel_items[0].requires_input is False
        assert manager.has_wake_ready() is True
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_acknowledge_terminal_clears_wake_and_ignores_working_task() -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    req = _FakeTaskRequests()
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        working = manager.register_created(
            server_name="srv", tool_name="work_job", created=_created("tsk_ack_working")
        )
        manager.acknowledge_terminal(working.handle)
        assert working.consumed is False

        done = manager.register_created(
            server_name="srv", tool_name="done_job", created=_created("tsk_ack_done")
        )
        await manager._apply_task_state(
            done,
            CompletedTaskResult(
                taskId="tsk_ack_done",
                status="completed",
                createdAt=now_iso,
                lastUpdatedAt=now_iso,
                ttlMs=60_000,
                result=CallToolResult(
                    content=[TextContent(type="text", text="all done")]
                ).model_dump(by_alias=True, exclude_none=True),
            ),
            interactive=False,
        )
        manager._deliver_terminal_update(done)
        assert manager.has_wake_ready() is True
        assert manager.pending_inbox_item(done.handle) is not None

        manager.acknowledge_terminal(done.handle)
        assert done.consumed is True
        assert manager.pending_inbox_item(done.handle) is None
        assert manager.has_wake_ready() is False
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_prune_consumed_terminal_entries_caps_retained_history_and_keeps_handles_monotonic() -> (
    None
):
    now_iso = datetime.now(timezone.utc).isoformat()
    req = _FakeTaskRequests()
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        active = manager.register_created(
            server_name="srv", tool_name="active_job", created=_created("tsk_prune_active")
        )
        unconsumed = manager.register_created(
            server_name="srv", tool_name="unconsumed_job", created=_created("tsk_prune_unconsumed")
        )
        await manager._apply_task_state(
            unconsumed,
            CompletedTaskResult(
                taskId="tsk_prune_unconsumed",
                status="completed",
                createdAt=now_iso,
                lastUpdatedAt=now_iso,
                ttlMs=60_000,
                result=CallToolResult(
                    content=[TextContent(type="text", text="waiting in inbox")]
                ).model_dump(by_alias=True, exclude_none=True),
            ),
            interactive=False,
        )
        manager._deliver_terminal_update(unconsumed)

        consumed_handles: list[str] = []
        total_consumed = MAX_TERMINAL_ENTRIES + 5
        for idx in range(total_consumed):
            tid = f"tsk_prune_done_{idx}"
            entry = manager.register_created(
                server_name="srv", tool_name="done_job", created=_created(tid)
            )
            await manager._apply_task_state(
                entry,
                CompletedTaskResult(
                    taskId=tid,
                    status="completed",
                    createdAt=now_iso,
                    lastUpdatedAt=now_iso,
                    ttlMs=60_000,
                    result=CallToolResult(
                        content=[TextContent(type="text", text=f"done {idx}")]
                    ).model_dump(by_alias=True, exclude_none=True),
                ),
                interactive=False,
            )
            manager.acknowledge_terminal(entry.handle)
            consumed_handles.append(entry.handle)

        # Active and unconsumed entries remain intact.
        assert manager.get_entry(active.handle) is active
        assert manager.get_entry(unconsumed.handle) is unconsumed

        # Oldest 5 consumed terminal entries were pruned; newest MAX_TERMINAL_ENTRIES remain.
        for pruned_handle in consumed_handles[:5]:
            assert manager.get_entry(pruned_handle) is None
        for kept_handle in consumed_handles[5:]:
            assert manager.get_entry(kept_handle) is not None

        # Handle numbers remain strictly monotonic (never reused).
        assert manager.next_handle_num == 1 + 2 + total_consumed
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_interrupted_or_failed_foreground_observation_keeps_live_handle() -> None:
    from typing import cast

    now_iso = datetime.now(timezone.utc).isoformat()
    polled = asyncio.Event()

    class _Session:
        def __init__(self, *, fail: bool) -> None:
            self._fail = fail

        async def send_request(self, request: Any, adapter: Any) -> Any:
            del request, adapter
            if self._fail:
                raise MCPError(-32001, "transient transport failure for tsk_keep_fail")
            polled.set()
            return WorkingTaskResult(
                taskId="tsk_keep_cancel",
                status="working",
                createdAt=now_iso,
                lastUpdatedAt=now_iso,
                ttlMs=600_000,
                pollIntervalMs=60_000,
            )

    class _FakeClaimCtx:
        def __init__(self, *, fail: bool) -> None:
            self.session = _Session(fail=fail)
            self.tool_name = "long_job"

    class _FakeAgg:
        def __init__(self, mgr: McpTaskManager) -> None:
            self.tasks = mgr

    manager = McpTaskManager(_FakeTaskRequests(), jitter=lambda: 0.0)
    ext = TasksClientExtension(
        MCPClientCallbackRuntime(
            server_name="srv", server_config=None, aggregator=cast("Any", _FakeAgg(manager))
        )
    )
    try:
        # 1) Ctrl-C / coroutine cancellation of a wait-to-terminal call is not tasks/cancel.
        call = asyncio.create_task(
            ext._resolve_task(_created("tsk_keep_cancel"), cast("Any", _FakeClaimCtx(fail=False)))
        )
        await polled.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        kept = manager.require_entry("task-1")
        assert kept.status == "working" and not kept.is_terminal
        assert manager.persistable_entries() == [kept]

        # 2) A non-detachable poll failure still raises, but the accepted task stays tracked.
        with pytest.raises(McpTaskPollError):
            await ext._resolve_task(
                _created("tsk_keep_fail"), cast("Any", _FakeClaimCtx(fail=True))
            )
        failed_poll = manager.require_entry("task-2")
        assert failed_poll.is_terminal is False
        assert failed_poll.last_poll_error == "transient transport failure for task-2"
        assert {entry.handle for entry in manager.entries()} == {"task-1", "task-2"}
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_unchanged_working_polls_do_not_wake_the_other_poll_loop() -> None:
    class _AlwaysWorking(_FakeTaskRequests):
        async def get_task(
            self, server_name: str, task_id: str, *, interactive: bool = True
        ) -> GetTaskResult:
            self.get_calls.append((server_name, task_id, interactive))
            await asyncio.sleep(0.005)
            now_iso = datetime.now(timezone.utc).isoformat()
            return WorkingTaskResult(
                taskId=task_id,
                status="working",
                statusMessage="Building...",
                createdAt=now_iso,
                lastUpdatedAt=now_iso,
                ttlMs=600_000,
                pollIntervalMs=10_000,
            )

    req = _AlwaysWorking()
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="long_job", created=_created("tsk_poll_loop")
        )
        entry.poll_interval_ms = 10_000
        manager.start_background_watcher(entry.handle)
        await asyncio.sleep(0.1)
        req.get_calls.clear()

        await manager.wait_for_task(entry.handle, wait_sec=1.0)

        assert len(req.get_calls) <= 2
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_harness_status_strings_redact_long_task_ids_but_never_short_ones() -> None:
    def _created_with(remote_id: str, status_message: str) -> ModernCreateTaskResult:
        return _created(remote_id).model_copy(update={"status_message": status_message})

    manager = McpTaskManager(_FakeTaskRequests(), jitter=lambda: 0.0)
    try:
        long_entry = manager.register_created(
            server_name="srv",
            tool_name="job",
            created=_created_with("tsk_long_secret_1", "Queued tsk_long_secret_1"),
        )
        assert long_entry.status_message == f"Queued {long_entry.handle}"

        # Dev servers may use tiny ids like "1"; redaction must not corrupt arbitrary text.
        short_entry = manager.register_created(
            server_name="srv",
            tool_name="job",
            created=_created_with("1", "Step 1 of 10"),
        )
        assert short_entry.status_message == "Step 1 of 10"
        detached = build_detached_tool_result(short_entry, display_server_name="srv")
        assert isinstance(detached.content[0], TextContent)
        assert json.loads(detached.content[0].text)["status_message"] == "Step 1 of 10"
    finally:
        await manager.aclose()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _completed(remote_id: str, text: str = "done", **result: Any) -> CompletedTaskResult:
    return CompletedTaskResult(
        taskId=remote_id,
        status="completed",
        createdAt=_now(),
        lastUpdatedAt=_now(),
        ttlMs=600_000,
        result={
            **CallToolResult(content=[TextContent(type="text", text=text)]).model_dump(
                by_alias=True, exclude_none=True
            ),
            **result,
        },
    )


def _input_required(remote_id: str, message: str, *, ttl_ms: int | None = 600_000) -> Any:
    return InputRequiredTaskResult(
        taskId=remote_id,
        status="input_required",
        createdAt=_now(),
        lastUpdatedAt=_now(),
        ttlMs=ttl_ms,
        pollIntervalMs=100,
        inputRequests={
            "approval": ElicitRequest(
                params=ElicitRequestFormParams(
                    message=message,
                    requested_schema={"type": "object", "properties": {}},
                )
            )
        },
    )


def _status_notification(remote_id: str, status: str, **fields: Any) -> Any:
    return TASK_STATUS_NOTIFICATION_ADAPTER.validate_python(
        {
            "taskId": remote_id,
            "status": status,
            "createdAt": _now(),
            "lastUpdatedAt": _now(),
            "ttlMs": 600_000,
            **fields,
        }
    )


@pytest.mark.asyncio
async def test_foreground_wait_is_the_single_poll_owner_while_watcher_is_paused() -> None:
    in_flight = 0
    max_in_flight = 0

    class _SlowChangingWork(_FakeTaskRequests):
        async def get_task(
            self, server_name: str, task_id: str, *, interactive: bool = True
        ) -> GetTaskResult:
            nonlocal in_flight, max_in_flight
            self.get_calls.append((server_name, task_id, interactive))
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                await asyncio.sleep(0.02)
            finally:
                in_flight -= 1
            # A changing status message wakes waiters on every poll: the worst case for ping-pong.
            return WorkingTaskResult(
                taskId=task_id,
                status="working",
                statusMessage=f"step {len(self.get_calls)}",
                createdAt=_now(),
                lastUpdatedAt=_now(),
                ttlMs=600_000,
                pollIntervalMs=10_000,
            )

    req = _SlowChangingWork()
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="long_job", created=_created("tsk_single_owner")
        )
        manager.start_background_watcher(entry.handle)
        while not req.get_calls:
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.05)
        req.get_calls.clear()

        waiter = asyncio.create_task(manager.wait_for_task(entry.handle, wait_sec=0.4))
        await asyncio.sleep(0.1)
        assert entry.watcher_task is None
        await waiter

        assert max_in_flight == 1
        # One foreground poll, plus at most the restarted watcher's first poll.
        assert len(req.get_calls) <= 2
        assert entry.watcher_task is not None
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_watcher_keeps_polling_input_required_and_observes_out_of_band_cancel() -> None:
    req = _FakeTaskRequests()
    req.responses.extend(
        [
            _input_required("tsk_oob_cancel", "Approve?", ttl_ms=None),
            CancelledTaskResult(
                taskId="tsk_oob_cancel",
                status="cancelled",
                statusMessage="Cancelled by operator",
                createdAt=_now(),
                lastUpdatedAt=_now(),
                ttlMs=None,
            ),
        ]
    )
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="ops", tool_name="deploy", created=_created("tsk_oob_cancel")
        )
        manager.start_background_watcher(entry.handle)
        await asyncio.wait_for(manager.wait_for_wake_ready(), timeout=2.0)
        assert "requires foreground client input" in manager.take_wake_messages()[0].all_text()

        # No push and no user interaction: ordinary polling observes the server's cancellation.
        await asyncio.wait_for(manager.wait_for_wake_ready(), timeout=2.0)
        assert 'status="cancelled"' in manager.take_wake_messages()[0].all_text()
        assert entry.status == "cancelled"
        assert req.fulfill_calls == []
        assert len(req.get_calls) == 2
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_wait_to_terminal_task_shows_url_elicitation_before_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import cast

    from mcp_types import ElicitRequestURLParams

    from fast_agent.config import Settings
    from fast_agent.context import Context
    from fast_agent.ui.console_display import ConsoleDisplay

    shown: list[str] = []

    def _show(self: ConsoleDisplay, message: str, url: str, **kwargs: Any) -> None:
        del self, message, kwargs
        shown.append(url)

    monkeypatch.setattr(ConsoleDisplay, "show_url_elicitation", _show)
    callbacks = MCPClientCallbackRuntime(
        server_name="srv", server_config=None, context=Context(config=Settings())
    )
    elicit = callbacks.elicitation_callback
    assert elicit is not None
    url = "https://approve.example.test/deploy/42"
    secret_id = "tsk_url_approval"

    class _ApprovalSession:
        async def send_request(self, request: Any, adapter: Any) -> Any:
            del adapter
            if request.method == "tasks/update":
                return UpdateTaskResult()
            # Like a real server, only finish once the human has seen and visited the URL.
            if shown:
                return _completed(secret_id, "deployed")
            return InputRequiredTaskResult(
                taskId=secret_id,
                status="input_required",
                createdAt=_now(),
                lastUpdatedAt=_now(),
                ttlMs=600_000,
                pollIntervalMs=100,
                inputRequests={
                    "browser": ElicitRequest(
                        params=ElicitRequestURLParams(
                            message="Approve in browser", url=url, elicitation_id="e-1"
                        )
                    )
                },
            )

        async def dispatch_input_request(self, ctx: Any, req: Any) -> Any:
            return await elicit(ctx, req.params)

        async def validate_tool_result(self, tool_name: str, result: CallToolResult) -> None:
            del tool_name, result

    class _FakeClaimCtx:
        session = _ApprovalSession()
        tool_name = "deploy"

    ext = TasksClientExtension(callbacks)
    with callbacks.url_elicitation_scope() as scope, use_mcp_task_call_mode("wait_until_terminal"):
        resolved = await asyncio.wait_for(
            ext._resolve_task(_created(secret_id), cast("Any", _FakeClaimCtx())), timeout=5.0
        )
        # Shown during the wait, so never deferred (or duplicated) onto the tool result.
        assert callbacks.consume_url_elicitations(scope) == []
    assert shown == [url]
    assert isinstance(resolved.content[0], TextContent)
    assert resolved.content[0].text == "deployed"


@pytest.mark.asyncio
async def test_reused_remote_task_ids_get_fresh_handles_after_terminal_and_detach() -> None:
    manager = McpTaskManager(_FakeTaskRequests(), jitter=lambda: 0.0)
    try:
        first = manager.register_created(server_name="srv", tool_name="job", created=_created("1"))
        await manager._apply_task_state(first, _completed("1"))
        assert first.is_terminal

        # A restarted dev server reusing sequential ids must never collide with the old entry.
        second = manager.register_created(server_name="srv", tool_name="job", created=_created("1"))
        assert second is not first and second.status == "working"

        await manager.stop_for_server("srv")
        assert second.expired
        third = manager.register_created(server_name="srv", tool_name="job", created=_created("1"))
        assert third.handle not in {first.handle, second.handle}

        # Pruning older entries for the same remote id must not unroute the live one.
        manager.clear_terminal()
        manager.handle_status_notification("srv", _status_notification("1", "cancelled"))
        assert third.status == "cancelled"
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_transient_validation_error_stays_retryable_but_schema_errors_fail() -> None:
    class _FlakyValidation(_FakeTaskRequests):
        fail_with: Exception | None = ConnectionError("validator connection dropped")

        async def validate_and_sanitize_task_tool_result(
            self,
            server_name: str,
            tool_name: str,
            result: CallToolResult,
            *,
            interactive: bool = False,
        ) -> CallToolResult:
            if self.fail_with is not None:
                exc, self.fail_with = self.fail_with, None
                raise exc
            return result

    req = _FlakyValidation()
    req.responses.extend([_completed("tsk_flaky", "ok"), _completed("tsk_flaky", "ok")])
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="job", created=_created("tsk_flaky")
        )
        with pytest.raises(ConnectionError):
            await manager.refresh_task(entry.handle)
        assert entry.is_terminal is False and entry.error is None

        await manager.refresh_task(entry.handle)
        assert entry.status == "completed" and entry.result is not None

        # A nested result that is not a final ``complete`` result is a genuine envelope failure.
        bad = manager.register_created(
            server_name="srv", tool_name="job", created=_created("tsk_nested_type")
        )
        await manager._apply_task_state(
            bad, _completed("tsk_nested_type", resultType="input_required")
        )
        assert bad.status == "failed"
        assert bad.error is not None and bad.error.code == INVALID_PARAMS
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_rejected_update_refreshes_instead_of_expiring_live_task() -> None:
    class _RejectingUpdate(_FakeTaskRequests):
        async def update_task(
            self, server_name: str, task_id: str, input_responses: InputResponses
        ) -> UpdateTaskResult:
            self.update_calls.append((server_name, task_id, input_responses))
            raise MCPError(INVALID_PARAMS, "invalid input: approval must be true")

    async def _no_sleep(_sec: float) -> None:
        await asyncio.sleep(60)

    req = _RejectingUpdate()
    req.responses.extend(
        [_input_required("tsk_reject", "Approve?"), _input_required("tsk_reject", "Approve?")]
    )
    manager = McpTaskManager(req, sleep=_no_sleep, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="job", created=_created("tsk_reject")
        )
        with pytest.raises(RuntimeError, match="invalid input"):
            await manager.fulfill_input(entry.handle)
        assert len(req.get_calls) == 2  # refreshed after the rejected tasks/update
        assert entry.expired is False and entry.status == "input_required"
        assert manager.get_entry(entry.handle) is entry
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_missing_client_capability_stops_background_polling_with_actionable_notice() -> None:
    req = _FakeTaskRequests()
    req.responses.append(MCPError(MISSING_REQUIRED_CLIENT_CAPABILITY, "sampling is required"))
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="job", created=_created("tsk_needs_sampling")
        )
        manager.start_background_watcher(entry.handle)
        await asyncio.wait_for(manager.wait_for_wake_ready(), timeout=2.0)
        await asyncio.sleep(0.05)

        assert len(req.get_calls) == 1
        assert entry.watcher_task is None and entry.is_terminal is False
        text = manager.take_wake_messages()[0].all_text()
        assert "client capability that is not enabled" in text
        assert "sampling is required" in text
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_ttl_null_is_unlimited_and_non_positive_ttl_expires_foreground_wait() -> None:
    assert _is_ttl_expired(_now(), None) is False
    assert _is_ttl_expired(_now(), 0) is True

    req = _FakeTaskRequests()
    req.responses.append(
        WorkingTaskResult(
            taskId="tsk_zero_ttl",
            status="working",
            createdAt=_now(),
            lastUpdatedAt=_now(),
            ttlMs=0,
            pollIntervalMs=100,
        )
    )
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="job", created=_created("tsk_zero_ttl")
        )
        # The server's latest TTL (0) has elapsed while it still reports working: give up.
        await asyncio.wait_for(manager.wait_for_task(entry.handle, wait_sec=5.0), timeout=1.0)
        assert entry.expired is True
        assert len(req.get_calls) == 1
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_reusing_an_answered_input_key_for_a_different_request_is_rejected() -> None:
    req = _FakeTaskRequests()
    req.responses.extend(
        [
            _input_required("tsk_key_reuse", "Approve deploy?"),
            _input_required("tsk_key_reuse", "Approve deploy?"),  # eventual-consistency repeat
            _input_required("tsk_key_reuse", "Delete production?"),  # same key, new request
        ]
    )
    manager = McpTaskManager(req, sleep=lambda _sec: asyncio.sleep(60), jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="job", created=_created("tsk_key_reuse")
        )
        await manager.fulfill_input(entry.handle)
        assert entry.answered_input_keys == {"approval"}
        assert entry.unanswered_input_requests() == {}

        with pytest.raises(McpTaskPollError, match="reused answered input request key"):
            await manager.refresh_task(entry.handle)
        assert len(req.fulfill_calls) == 1
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_late_non_terminal_push_cannot_clobber_pending_completed_push() -> None:
    req = _FakeTaskRequests()
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="job", created=_created("tsk_push_order")
        )
        completed = CallToolResult(content=[TextContent(type="text", text="pushed")])
        manager.handle_status_notification(
            "srv",
            _status_notification(
                "tsk_push_order",
                "completed",
                result=completed.model_dump(by_alias=True, exclude_none=True),
            ),
        )
        manager.handle_status_notification(
            "srv", _status_notification("tsk_push_order", "working", statusMessage="late")
        )
        assert entry.status_message != "late"

        await manager.refresh_task(entry.handle)
        assert entry.status == "completed"
        assert req.get_calls == []
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_inbox_eviction_marks_evicted_terminal_entry_consumed() -> None:
    manager = McpTaskManager(_FakeTaskRequests(), jitter=lambda: 0.0)
    try:
        entries = []
        for idx in range(MAX_INBOX_ITEMS + 1):
            entry = manager.register_created(
                server_name="srv", tool_name="job", created=_created(f"tsk_evict_{idx}")
            )
            await manager._apply_task_state(entry, _completed(f"tsk_evict_{idx}"))
            manager._deliver_terminal_update(entry)
            entries.append(entry)

        assert manager.pending_inbox_item(entries[0].handle) is None
        assert entries[0].consumed is True
        assert entries[1].consumed is False
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_consume_false_keeps_terminal_updates_queued_for_model_wake() -> None:
    req = _FakeTaskRequests()
    req.responses.extend(
        [
            _completed("tsk_slash_wait", "finished"),
            CancelledTaskResult(
                taskId="tsk_slash_cancel",
                status="cancelled",
                createdAt=_now(),
                lastUpdatedAt=_now(),
                ttlMs=600_000,
            ),
        ]
    )
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        waited = manager.register_created(
            server_name="srv", tool_name="job", created=_created("tsk_slash_wait")
        )
        await manager.wait_for_task(waited.handle, wait_sec=5.0, consume=False)
        assert waited.status == "completed" and waited.consumed is False

        cancelled = manager.register_created(
            server_name="srv", tool_name="job", created=_created("tsk_slash_cancel")
        )
        await manager.cancel_task(cancelled.handle, consume=False)
        assert cancelled.status == "cancelled" and cancelled.consumed is False

        assert manager.has_wake_ready() is True
        text = manager.take_wake_messages()[0].all_text()
        assert waited.handle in text and cancelled.handle in text
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_drive_foreground_emits_deduplicated_redacted_progress() -> None:
    from fast_agent.mcp.tasks_manager import use_mcp_task_progress_callback

    remote_id = "secret-remote-task-id-999"
    req = _FakeTaskRequests()
    req.responses.extend(
        [
            WorkingTaskResult(
                taskId=remote_id,
                status="working",
                statusMessage=f"Step 1/2 for {remote_id}",
                createdAt=_now(),
                lastUpdatedAt=_now(),
                ttlMs=600_000,
                pollIntervalMs=10,
            ),
            WorkingTaskResult(
                taskId=remote_id,
                status="working",
                statusMessage=f"Step 1/2 for {remote_id}",
                createdAt=_now(),
                lastUpdatedAt=_now(),
                ttlMs=600_000,
                pollIntervalMs=10,
            ),
            _completed(remote_id, "ok").model_copy(update={"status_message": "Done"}),
        ]
    )
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    reported: list[tuple[float, str | None]] = []

    async def on_progress(progress: float, total: float | None, message: str | None) -> None:
        assert total is None
        reported.append((progress, message))

    try:
        entry = manager.register_created(
            server_name="srv", tool_name="run_job", created=_created(remote_id)
        )
        with use_mcp_task_progress_callback(on_progress):
            finished = await manager._drive_foreground(entry, budget=5.0)
        assert finished is True
        assert reported == [
            (1.0, f"{entry.handle} · working: Building..."),
            (2.0, f"{entry.handle} · working: Step 1/2 for {entry.handle}"),
            (3.0, f"{entry.handle} · completed: Done"),
        ]
        assert all(remote_id not in (msg or "") for _, msg in reported)
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_drive_foreground_emits_herdr_blocked_during_url_elicitation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import contextmanager

    from mcp_types import ElicitRequest, ElicitRequestURLParams

    from fast_agent.mcp import tasks_manager as tm_mod

    events: list[str] = []

    @contextmanager
    def _fake_herdr_blocked(*, kind: str | None = None, activate: bool = False):
        del activate
        events.append(f"enter:{kind}")
        try:
            yield
        finally:
            events.append(f"exit:{kind}")

    monkeypatch.setattr(tm_mod, "herdr_blocked", _fake_herdr_blocked)

    remote_id = "tsk_url_herdr"
    req = _FakeTaskRequests()
    req.responses.extend(
        [
            InputRequiredTaskResult(
                taskId=remote_id,
                status="input_required",
                statusMessage="Waiting for browser approval",
                createdAt=_now(),
                lastUpdatedAt=_now(),
                ttlMs=600_000,
                pollIntervalMs=10,
                inputRequests={
                    "approval": ElicitRequest(
                        params=ElicitRequestURLParams(
                            mode="url",
                            message="Approve in browser",
                            url="https://mcp-tasks.fast-agent.ai/r/public/approve/1",
                            elicitation_id="elicit-1",
                        )
                    )
                },
            ),
            _completed(remote_id, "approved"),
        ]
    )
    manager = McpTaskManager(req, jitter=lambda: 0.0)
    try:
        entry = manager.register_created(
            server_name="srv", tool_name="deploy_release", created=_created(remote_id)
        )
        finished = await manager._drive_foreground(entry, budget=5.0)
        assert finished is True
        assert events == ["enter:auth", "exit:auth"]
    finally:
        await manager.aclose()


@pytest.mark.asyncio
async def test_resolve_task_cancelled_starts_background_watcher_on_interactive_connection() -> None:
    from typing import cast

    from fast_agent.mcp.mcp_aggregator import MCPClientCallbackRuntime

    started = asyncio.Event()
    blocker = asyncio.Event()

    def _working_result(msg: str = "still waiting") -> WorkingTaskResult:
        return WorkingTaskResult(
            taskId="tsk_cancel_bg",
            status="working",
            statusMessage=msg,
            createdAt=_now(),
            lastUpdatedAt=_now(),
            ttlMs=600_000,
            pollIntervalMs=10,
        )

    class _FakeSession:
        async def send_request(self, request: Any, adapter: Any) -> Any:
            del request, adapter
            started.set()
            await blocker.wait()
            return _working_result()

    class _FakeClaimCtx:
        def __init__(self) -> None:
            self.session = _FakeSession()
            self.tool_name = "open_manual_task"

    req = _FakeTaskRequests()
    req.responses.append(_working_result())
    manager = McpTaskManager(req, jitter=lambda: 0.0)

    class _FakeAggregator:
        def __init__(self) -> None:
            self.tasks = manager

        def holds_persistent_connection(self, server_name: str) -> bool:
            return server_name == "srv"

        def server_identity(self, server_name: str) -> str | None:
            del server_name
            return "sha256:test"

    agg = _FakeAggregator()
    callbacks = MCPClientCallbackRuntime(
        server_name="srv",
        server_config=None,
        aggregator=cast("Any", agg),
    )
    ext = TasksClientExtension(callbacks)

    try:
        with (
            use_interactive_task_detach(cast("Any", agg)),
            use_mcp_task_call_mode("wait_until_terminal"),
        ):
            task = asyncio.create_task(
                ext._resolve_task(_created("tsk_cancel_bg"), cast("Any", _FakeClaimCtx()))
            )
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        entry = manager.get_entry("task-1")
        assert entry is not None
        assert not entry.is_terminal
        assert entry.watcher_task is not None
    finally:
        await manager.aclose()
