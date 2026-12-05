from __future__ import annotations

from typing import Any

import pytest
from mcp.shared.inbound import MCP_NAME_HEADER, encode_header_value
from mcp_types import (
    ElicitRequest,
    ElicitRequestFormParams,
    ElicitResult,
    ErrorData,
    ServerCapabilities,
)
from pydantic import ValidationError

from fast_agent.mcp.tasks_extension import (
    CANCEL_TASK_RESULT_ADAPTER,
    DETAILED_TASK_ADAPTER,
    GET_TASK_RESULT_ADAPTER,
    TASK_STATUS_NOTIFICATION_ADAPTER,
    TASKS_EXTENSION,
    TERMINAL_TASK_STATUSES,
    UPDATE_TASK_RESULT_ADAPTER,
    CancelledTask,
    CancelledTaskResult,
    CancelTaskRequest,
    CancelTaskRequestParams,
    CompletedTask,
    CompletedTaskResult,
    FailedTask,
    FailedTaskResult,
    GetTaskRequest,
    GetTaskRequestParams,
    InputRequiredTask,
    InputRequiredTaskResult,
    ModernCreateTaskResult,
    UpdateTaskRequest,
    UpdateTaskRequestParams,
    WorkingTask,
    WorkingTaskResult,
    dump_task_wire,
    server_supports_tasks,
)

BASE_WIRE: dict[str, Any] = {
    "taskId": "tsk_abc123",
    "createdAt": "2026-11-29T12:00:00Z",
    "lastUpdatedAt": "2026-11-29T12:00:01Z",
    "ttlMs": None,
    "pollIntervalMs": 1000,
}


def _form_elicit_wire() -> dict[str, Any]:
    return ElicitRequest(
        params=ElicitRequestFormParams(
            message="Approve deploy?",
            requested_schema={
                "type": "object",
                "properties": {"confirm": {"type": "boolean"}},
                "required": ["confirm"],
            },
        )
    ).model_dump(by_alias=True, mode="json", exclude_none=True)


def test_server_supports_tasks_checks_extension_capability() -> None:
    assert not server_supports_tasks(None)
    assert not server_supports_tasks(ServerCapabilities())
    assert not server_supports_tasks(ServerCapabilities(extensions={"other/ext": {}}))
    assert server_supports_tasks(ServerCapabilities(extensions={TASKS_EXTENSION: {}}))
    assert TERMINAL_TASK_STATUSES == frozenset({"completed", "failed", "cancelled"})


def test_dump_task_wire_preserves_null_ttl_ms() -> None:
    created = ModernCreateTaskResult.model_validate(
        {**BASE_WIRE, "status": "working", "resultType": "task"}
    )
    assert created.ttl_ms is None
    assert created.result_type == "task"

    wire = dump_task_wire(created)
    assert "ttlMs" in wire
    assert wire["ttlMs"] is None
    assert wire["resultType"] == "task"
    assert wire["taskId"] == "tsk_abc123"
    assert "statusMessage" not in wire

    round_tripped = ModernCreateTaskResult.model_validate(wire)
    assert round_tripped.ttl_ms is None
    assert round_tripped.task_id == "tsk_abc123"


def test_detailed_task_and_get_task_result_validate_all_five_variants() -> None:
    working = DETAILED_TASK_ADAPTER.validate_python({**BASE_WIRE, "status": "working"})
    assert isinstance(working, WorkingTask)

    input_req = DETAILED_TASK_ADAPTER.validate_python(
        {
            **BASE_WIRE,
            "status": "input_required",
            "inputRequests": {"req-1": _form_elicit_wire()},
        }
    )
    assert isinstance(input_req, InputRequiredTask)
    assert "req-1" in input_req.input_requests

    completed = DETAILED_TASK_ADAPTER.validate_python(
        {
            **BASE_WIRE,
            "status": "completed",
            "result": {"content": [{"type": "text", "text": "ok"}], "resultType": "complete"},
        }
    )
    assert isinstance(completed, CompletedTask)
    assert completed.result["resultType"] == "complete"

    failed = DETAILED_TASK_ADAPTER.validate_python(
        {
            **BASE_WIRE,
            "status": "failed",
            "error": {"code": -32603, "message": "boom"},
        }
    )
    assert isinstance(failed, FailedTask)
    assert failed.error == ErrorData(code=-32603, message="boom")

    cancelled = DETAILED_TASK_ADAPTER.validate_python({**BASE_WIRE, "status": "cancelled"})
    assert isinstance(cancelled, CancelledTask)

    assert isinstance(
        GET_TASK_RESULT_ADAPTER.validate_python(
            {**BASE_WIRE, "status": "working", "resultType": "complete"}
        ),
        WorkingTaskResult,
    )
    assert isinstance(
        GET_TASK_RESULT_ADAPTER.validate_python(
            {
                **BASE_WIRE,
                "status": "input_required",
                "inputRequests": {"req-1": _form_elicit_wire()},
                "resultType": "complete",
            }
        ),
        InputRequiredTaskResult,
    )
    assert isinstance(
        GET_TASK_RESULT_ADAPTER.validate_python(
            {**BASE_WIRE, "status": "completed", "result": {"ok": True}, "resultType": "complete"}
        ),
        CompletedTaskResult,
    )
    assert isinstance(
        GET_TASK_RESULT_ADAPTER.validate_python(
            {
                **BASE_WIRE,
                "status": "failed",
                "error": {"code": -32603, "message": "boom"},
                "resultType": "complete",
            }
        ),
        FailedTaskResult,
    )
    assert isinstance(
        GET_TASK_RESULT_ADAPTER.validate_python(
            {**BASE_WIRE, "status": "cancelled", "resultType": "complete"}
        ),
        CancelledTaskResult,
    )

    notif = TASK_STATUS_NOTIFICATION_ADAPTER.validate_python(
        {**BASE_WIRE, "status": "working", "_meta": {"source": "playground"}}
    )
    assert notif.task_id == "tsk_abc123"
    assert notif.meta == {"source": "playground"}


def test_invalid_task_variants_reject_missing_required_fields() -> None:
    # Missing ttlMs (required nullable per SEP-2663)
    without_ttl = {k: v for k, v in BASE_WIRE.items() if k != "ttlMs"}
    with pytest.raises(ValidationError):
        DETAILED_TASK_ADAPTER.validate_python({**without_ttl, "status": "working"})

    # input_required without inputRequests
    with pytest.raises(ValidationError):
        GET_TASK_RESULT_ADAPTER.validate_python(
            {**BASE_WIRE, "status": "input_required", "resultType": "complete"}
        )

    # completed without result
    with pytest.raises(ValidationError):
        GET_TASK_RESULT_ADAPTER.validate_python(
            {**BASE_WIRE, "status": "completed", "resultType": "complete"}
        )

    # failed without error
    with pytest.raises(ValidationError):
        GET_TASK_RESULT_ADAPTER.validate_python(
            {**BASE_WIRE, "status": "failed", "resultType": "complete"}
        )

    # ModernCreateTaskResult MUST reject payloads missing explicit "resultType": "task"
    with pytest.raises(ValidationError):
        ModernCreateTaskResult.model_validate({**BASE_WIRE, "status": "working"})
    with pytest.raises(ValidationError):
        ModernCreateTaskResult.model_validate(
            {**BASE_WIRE, "status": "working", "resultType": "complete"}
        )


def test_task_requests_declare_wire_alias_name_param_for_mcp_name_header() -> None:
    requests = [
        GetTaskRequest(params=GetTaskRequestParams(task_id="tsk_1")),
        UpdateTaskRequest(
            params=UpdateTaskRequestParams(
                task_id="tsk_1",
                input_responses={"req-1": ElicitResult(action="accept", content={"confirm": True})},
            )
        ),
        CancelTaskRequest(params=CancelTaskRequestParams(task_id="tsk_1")),
    ]
    for req in requests:
        assert type(req).name_param == "taskId"
        dumped = req.model_dump(by_alias=True, mode="json", exclude_none=True)
        params = dumped["params"]
        key = type(req).name_param
        assert key in params
        assert params[key] == "tsk_1"
        assert {MCP_NAME_HEADER: encode_header_value(params[key])} == {MCP_NAME_HEADER: "tsk_1"}


def test_inbound_task_rpc_results_require_complete_result_type() -> None:
    working = {**BASE_WIRE, "status": "working"}
    for payload in (working, {**working, "resultType": "task"}):
        with pytest.raises(ValidationError):
            GET_TASK_RESULT_ADAPTER.validate_python(payload, by_name=False)
    for adapter in (UPDATE_TASK_RESULT_ADAPTER, CANCEL_TASK_RESULT_ADAPTER):
        for payload in ({}, {"resultType": "task"}):
            with pytest.raises(ValidationError):
                adapter.validate_python(payload, by_name=False)
        assert adapter.validate_python({"resultType": "complete"}, by_name=False)

    # notifications/tasks carries no resultType, but must use the wire aliases.
    with pytest.raises(ValidationError):
        TASK_STATUS_NOTIFICATION_ADAPTER.validate_python(
            {
                "task_id": "tsk_abc123",
                "status": "working",
                "created_at": "2026-11-29T12:00:00Z",
                "last_updated_at": "2026-11-29T12:00:01Z",
                "ttl_ms": None,
            },
            by_name=False,
        )
