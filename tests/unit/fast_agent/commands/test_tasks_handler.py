from __future__ import annotations

from typing import Any, cast
from unittest.mock import patch

import pytest
from mcp.shared.exceptions import MCPError
from mcp_types import (
    INVALID_PARAMS,
    CallToolResult,
    ElicitRequest,
    ElicitRequestFormParams,
    ElicitRequestURLParams,
    ElicitResult,
    InputRequests,
    InputResponses,
    TextContent,
)
from prompt_toolkit.document import Document

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.commands.context import CommandContext
from fast_agent.commands.handlers.tasks import handle_tasks
from fast_agent.context import Context
from fast_agent.mcp.client_connection import MCPClientConnection
from fast_agent.mcp.tasks_extension import (
    CancelTaskResult,
    CompletedTaskResult,
    GetTaskResult,
    InputRequiredTaskResult,
    ModernCreateTaskResult,
    UpdateTaskResult,
    WorkingTaskResult,
)
from fast_agent.mcp.tasks_manager import McpTaskManager
from fast_agent.mcp.url_elicitation_required import URLElicitationDisplayItem
from fast_agent.ui.prompt.completer import AgentCompleter


class _FakeAggregator:
    def __init__(self) -> None:
        self._tasks = McpTaskManager(self)
        self.responses: list[GetTaskResult | Exception] = []
        self.fulfilled = 0
        self.url_elicitations: list[URLElicitationDisplayItem] = []

    @property
    def tasks(self) -> McpTaskManager:
        return self._tasks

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
        nxt = self.responses.pop(0)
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
        self.fulfilled += 1
        return (
            {key: ElicitResult(action="accept", content={"ok": True}) for key in input_requests},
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


def _make_mcp_agent(aggregator: _FakeAggregator) -> McpAgent:
    agent = McpAgent(
        config=AgentConfig(name="main", instruction="test", servers=[]),
        context=Context(),
    )
    agent._aggregator = cast("Any", aggregator)
    return agent


class _FakeProvider:
    def __init__(self, agent: Any) -> None:
        self._agent_obj = agent

    def _agent(self, name: str | None) -> Any:
        del name
        return self._agent_obj

    def agent_names(self) -> list[str]:
        return ["main"]


class _FakeIO:
    async def emit(self, message: Any) -> None:
        del message


@pytest.mark.asyncio
async def test_tasks_slash_handler_and_completer() -> None:
    agg = _FakeAggregator()
    entry = agg.tasks.register_created(
        server_name="ops",
        tool_name="deploy_release",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_secret_cmd",
            status="input_required",
            statusMessage="Needs approval",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=None,
        ),
    )
    elicit_req = ElicitRequest(
        params=ElicitRequestFormParams(
            message="Approve?",
            requested_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
        )
    )
    agg.responses.extend(
        [
            InputRequiredTaskResult(
                taskId="tsk_secret_cmd",
                status="input_required",
                statusMessage="Needs approval",
                createdAt="2026-11-29T00:00:00Z",
                lastUpdatedAt="2026-11-29T00:00:01Z",
                ttlMs=None,
                inputRequests={"approval": elicit_req},
            ),
            CompletedTaskResult(
                taskId="tsk_secret_cmd",
                status="completed",
                createdAt="2026-11-29T00:00:00Z",
                lastUpdatedAt="2026-11-29T00:00:02Z",
                ttlMs=None,
                result=CallToolResult(
                    content=[TextContent(type="text", text="Released v1")]
                ).model_dump(by_alias=True, exclude_none=True),
            ),
        ]
    )

    agent = _make_mcp_agent(agg)
    provider = _FakeProvider(agent)
    ctx = CommandContext(
        agent_provider=cast("Any", provider),
        current_agent_name="main",
        io=cast("Any", _FakeIO()),
    )

    # /tasks list
    list_outcome = await handle_tasks(ctx, agent_name="main", argument="")
    assert list_outcome.messages
    assert "task-1" in str(list_outcome.messages[0].text)
    assert "tsk_secret_cmd" not in str(list_outcome.messages[0].text)

    # Completer suggests subcommands and opaque task handles
    completer = AgentCompleter(
        agents=["main"],
        agent_provider=cast("Any", provider),
        current_agent="main",
    )
    sub_completions = [
        c.text
        for c in completer.get_completions(Document("/tasks "), None)  # type: ignore[arg-type]
    ]
    assert {"list", "status", "wait", "input", "cancel", "wake", "clear"}.issubset(
        set(sub_completions)
    )
    handle_completions = [
        c.text
        for c in completer.get_completions(Document("/tasks input "), None)  # type: ignore[arg-type]
    ]
    assert handle_completions == [entry.handle]

    # /tasks wake task-1 off
    wake_outcome = await handle_tasks(ctx, agent_name="main", argument=f"wake {entry.handle} off")
    assert "off" in str(wake_outcome.messages[0].text)
    assert entry.wake is False

    # /tasks wait fulfills input without consuming the terminal model wake.
    with patch.object(agg.tasks, "wait_for_task", wraps=agg.tasks.wait_for_task) as wait:
        wait_outcome = await handle_tasks(ctx, agent_name="main", argument=f"wait {entry.handle} 5")
        wait.assert_awaited_once_with(entry.handle, wait_sec=5.0, consume=False)
    assert agg.fulfilled == 1
    assert "completed" in str(wait_outcome.messages[0].text)

    # /tasks clear removes finished task
    clear_outcome = await handle_tasks(ctx, agent_name="main", argument="clear")
    assert "Cleared 1 finished MCP task." in str(clear_outcome.messages[0].text)
    assert agg.tasks.entries() == []


@pytest.mark.asyncio
async def test_tasks_handler_redacts_unknown_task_surfaces_url_and_honest_cancel() -> None:
    agg = _FakeAggregator()
    secret_id = "tsk_cmd_secret_bearer_77"
    entry = agg.tasks.register_created(
        server_name="playground",
        tool_name="oauth_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId=secret_id,
            status="input_required",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=None,
        ),
    )
    agg.url_elicitations = [
        URLElicitationDisplayItem(
            url="https://auth.example.test/login",
            message="Complete sign-in",
            elicitation_id="el-url-1",
        )
    ]
    agg.responses.extend(
        [
            InputRequiredTaskResult(
                taskId=secret_id,
                status="input_required",
                createdAt="2026-11-29T00:00:00Z",
                lastUpdatedAt="2026-11-29T00:00:01Z",
                ttlMs=None,
                inputRequests={
                    "login": ElicitRequest(
                        params=ElicitRequestURLParams(
                            mode="url",
                            elicitation_id="el-url-1",
                            message="Complete sign-in",
                            url="https://auth.example.test/login",
                        )
                    )
                },
            ),
            WorkingTaskResult(
                taskId=secret_id,
                status="working",
                createdAt="2026-11-29T00:00:00Z",
                lastUpdatedAt="2026-11-29T00:00:02Z",
                ttlMs=None,
            ),
            # Cooperative cancel refresh still shows working
            WorkingTaskResult(
                taskId=secret_id,
                status="working",
                createdAt="2026-11-29T00:00:00Z",
                lastUpdatedAt="2026-11-29T00:00:03Z",
                ttlMs=None,
            ),
            # Playground unknown taskId error
            MCPError(INVALID_PARAMS, f"Unknown taskId: {secret_id}"),
        ]
    )

    agent = _make_mcp_agent(agg)
    ctx = CommandContext(
        agent_provider=cast("Any", _FakeProvider(agent)),
        current_agent_name="main",
        io=cast("Any", _FakeIO()),
    )

    input_outcome = await handle_tasks(ctx, agent_name="main", argument=f"input {entry.handle}")
    input_text = str(input_outcome.messages[0].text)
    assert "https://auth.example.test/login" in input_text
    assert "Complete sign-in" in input_text
    assert secret_id not in input_text

    with patch.object(agg.tasks, "cancel_task", wraps=agg.tasks.cancel_task) as cancel:
        cancel_outcome = await handle_tasks(
            ctx, agent_name="main", argument=f"cancel {entry.handle}"
        )
        cancel.assert_awaited_once_with(entry.handle, consume=False)
    cancel_text = str(cancel_outcome.messages[0].text)
    assert "Cancellation requested" in cancel_text
    assert entry.status == "working"

    status_outcome = await handle_tasks(ctx, agent_name="main", argument=f"status {entry.handle}")
    status_text = str(status_outcome.messages[0].text)
    assert secret_id not in status_text
    assert entry.handle in status_text

    # Pending input key containing remote_task_id is redacted in /tasks status
    entry2 = agg.tasks.register_created(
        server_name="playground",
        tool_name="key_job",
        created=ModernCreateTaskResult(
            resultType="task",
            taskId="tsk_cmd_key_secret",
            status="input_required",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:00Z",
            ttlMs=None,
        ),
    )
    agg.responses.append(
        InputRequiredTaskResult(
            taskId="tsk_cmd_key_secret",
            status="input_required",
            createdAt="2026-11-29T00:00:00Z",
            lastUpdatedAt="2026-11-29T00:00:01Z",
            ttlMs=None,
            inputRequests={
                "step-tsk_cmd_key_secret": ElicitRequest(
                    params=ElicitRequestFormParams(
                        mode="form",
                        message="Approve",
                        requested_schema={"type": "object", "properties": {}},
                    )
                )
            },
        )
    )
    key_status = await handle_tasks(ctx, agent_name="main", argument=f"status {entry2.handle}")
    key_text = str(key_status.messages[0].text)
    assert "tsk_cmd_key_secret" not in key_text
    assert f"step-{entry2.handle}" in key_text

    list_redacted = await handle_tasks(ctx, agent_name="main", argument="list")
    list_redacted_text = str(list_redacted.messages[0].text)
    assert "tsk_cmd_key_secret" not in list_redacted_text
    assert f"step-{entry2.handle}" in list_redacted_text

    entry2.pending_input_requests = None
    entry2.status = "working"
    entry2.status_message = "Epoch 2/5"
    entry2.last_poll_error = "503 Service Unavailable"
    retry_table = await handle_tasks(ctx, agent_name="main", argument="list")
    retry_text = str(retry_table.messages[0].text)
    assert "working (retrying)" in retry_text
    assert "Epoch 2/5 (poll error: 503 Service Unavailable)" in retry_text

    help_outcome = await handle_tasks(ctx, agent_name="main", argument="help")
    assert help_outcome.messages[0].channel == "info"
    assert "/tasks" in str(help_outcome.messages[0].text)
    await agg.tasks.aclose()
