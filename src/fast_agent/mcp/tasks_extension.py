"""Wire models for the modern MCP Tasks extension (SEP-2663, 2026-07-28).

These models target the ``io.modelcontextprotocol/tasks`` extension (SEP-2663)
and intentionally do not import frozen 2025-11-25 ``mcp_types.Task`` or
``mcp_types.CreateTaskResult`` shapes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from mcp_types import (
    ErrorData,
    InputRequest,
    InputRequests,
    InputResponse,
    InputResponses,
    NotificationParams,
    Request,
    RequestParams,
    Result,
    ServerCapabilities,
)
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter

__all__ = [
    "TASKS_EXTENSION",
    "TASK_STATUS_NOTIFICATION",
    "MISSING_REQUIRED_CLIENT_CAPABILITY",
    "TERMINAL_TASK_STATUSES",
    "TaskStatus",
    "TaskBase",
    "WorkingTask",
    "InputRequiredTask",
    "CompletedTask",
    "FailedTask",
    "CancelledTask",
    "DetailedTask",
    "DETAILED_TASK_ADAPTER",
    "ModernCreateTaskResult",
    "GetTaskRequestParams",
    "GetTaskRequest",
    "WorkingTaskResult",
    "InputRequiredTaskResult",
    "CompletedTaskResult",
    "FailedTaskResult",
    "CancelledTaskResult",
    "GetTaskResult",
    "GET_TASK_RESULT_ADAPTER",
    "UpdateTaskRequestParams",
    "UpdateTaskRequest",
    "UpdateTaskResult",
    "UPDATE_TASK_RESULT_ADAPTER",
    "CancelTaskRequestParams",
    "CancelTaskRequest",
    "CancelTaskResult",
    "CANCEL_TASK_RESULT_ADAPTER",
    "WorkingTaskNotificationParams",
    "InputRequiredTaskNotificationParams",
    "CompletedTaskNotificationParams",
    "FailedTaskNotificationParams",
    "CancelledTaskNotificationParams",
    "TaskStatusNotificationParams",
    "TASK_STATUS_NOTIFICATION_ADAPTER",
    "InputRequest",
    "InputRequests",
    "InputResponse",
    "InputResponses",
    "server_supports_tasks",
    "dump_task_wire",
]

TASKS_EXTENSION = "io.modelcontextprotocol/tasks"
TASK_STATUS_NOTIFICATION = "notifications/tasks"
MISSING_REQUIRED_CLIENT_CAPABILITY = -32021

type TaskStatus = Literal["working", "input_required", "completed", "failed", "cancelled"]
TERMINAL_TASK_STATUSES: frozenset[TaskStatus] = frozenset({"completed", "failed", "cancelled"})


def server_supports_tasks(capabilities: ServerCapabilities | None) -> bool:
    """Whether the server declared the modern MCP Tasks extension."""
    if capabilities is None or not isinstance(capabilities.extensions, Mapping):
        return False
    return isinstance(capabilities.extensions.get(TASKS_EXTENSION), Mapping)


class TaskBase(BaseModel):
    """Common fields carried by every SEP-2663 task representation."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    task_id: str = Field(alias="taskId")
    status: TaskStatus
    status_message: str | None = Field(default=None, alias="statusMessage")
    created_at: str = Field(alias="createdAt")
    last_updated_at: str = Field(alias="lastUpdatedAt")
    ttl_ms: int | None = Field(alias="ttlMs")
    poll_interval_ms: int | None = Field(default=None, alias="pollIntervalMs")


class WorkingTask(TaskBase):
    """A task currently being processed."""

    status: Literal["working"] = "working"


class InputRequiredTask(TaskBase):
    """A task blocked waiting for client input responses."""

    status: Literal["input_required"] = "input_required"
    input_requests: InputRequests = Field(alias="inputRequests")


class CompletedTask(TaskBase):
    """A task that finished execution and carries its final request result."""

    status: Literal["completed"] = "completed"
    result: dict[str, Any]


class FailedTask(TaskBase):
    """A task that failed with a JSON-RPC error during execution."""

    status: Literal["failed"] = "failed"
    error: ErrorData


class CancelledTask(TaskBase):
    """A task cancelled before completion."""

    status: Literal["cancelled"] = "cancelled"


type DetailedTask = Annotated[
    WorkingTask | InputRequiredTask | CompletedTask | FailedTask | CancelledTask,
    Field(discriminator="status"),
]

DETAILED_TASK_ADAPTER: TypeAdapter[DetailedTask] = TypeAdapter(DetailedTask)


class ModernCreateTaskResult(Result, TaskBase):
    """Flat SEP-2663 ``CreateTaskResult`` (``resultType: "task"``)."""

    result_type: Literal["task"] = Field(alias="resultType")


class GetTaskRequestParams(RequestParams):
    """Parameters for ``tasks/get``."""

    task_id: str = Field(alias="taskId")


class GetTaskRequest(Request[GetTaskRequestParams, Literal["tasks/get"]]):
    """Retrieve the current detailed state of a task."""

    method: Literal["tasks/get"] = "tasks/get"
    params: GetTaskRequestParams
    # Matches the JSON wire alias inspected by ClientSession.send_request for Mcp-Name.
    name_param = "taskId"


class WorkingTaskResult(Result, WorkingTask):
    """``tasks/get`` response for a ``working`` task."""

    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


class InputRequiredTaskResult(Result, InputRequiredTask):
    """``tasks/get`` response for an ``input_required`` task."""

    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


class CompletedTaskResult(Result, CompletedTask):
    """``tasks/get`` response for a ``completed`` task."""

    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


class FailedTaskResult(Result, FailedTask):
    """``tasks/get`` response for a ``failed`` task."""

    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


class CancelledTaskResult(Result, CancelledTask):
    """``tasks/get`` response for a ``cancelled`` task."""

    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


type GetTaskResult = Annotated[
    WorkingTaskResult
    | InputRequiredTaskResult
    | CompletedTaskResult
    | FailedTaskResult
    | CancelledTaskResult,
    Field(discriminator="status"),
]


def _require_complete_result_type(value: Any) -> Any:
    """Reject inbound task RPC results that omit ``resultType: "complete"`` (no silent default)."""
    if isinstance(value, Mapping) and value.get("resultType") != "complete":
        raise ValueError('Task RPC results MUST set resultType to "complete"')
    return value


# Inbound wire adapters require the discriminator; model defaults only ease local construction.
GET_TASK_RESULT_ADAPTER: TypeAdapter[GetTaskResult] = TypeAdapter(
    Annotated[GetTaskResult, BeforeValidator(_require_complete_result_type)]
)


class UpdateTaskRequestParams(RequestParams):
    """Parameters for ``tasks/update``."""

    task_id: str = Field(alias="taskId")
    input_responses: InputResponses = Field(alias="inputResponses")


class UpdateTaskRequest(Request[UpdateTaskRequestParams, Literal["tasks/update"]]):
    """Deliver client responses to outstanding ``inputRequests`` on a task."""

    method: Literal["tasks/update"] = "tasks/update"
    params: UpdateTaskRequestParams
    name_param = "taskId"


class UpdateTaskResult(Result):
    """Empty acknowledgement for ``tasks/update``."""

    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


class CancelTaskRequestParams(RequestParams):
    """Parameters for ``tasks/cancel``."""

    task_id: str = Field(alias="taskId")


class CancelTaskRequest(Request[CancelTaskRequestParams, Literal["tasks/cancel"]]):
    """Cooperatively request cancellation of a task."""

    method: Literal["tasks/cancel"] = "tasks/cancel"
    params: CancelTaskRequestParams
    name_param = "taskId"


class CancelTaskResult(Result):
    """Empty acknowledgement for ``tasks/cancel``."""

    result_type: Literal["complete"] = Field(default="complete", alias="resultType")


UPDATE_TASK_RESULT_ADAPTER: TypeAdapter[UpdateTaskResult] = TypeAdapter(
    Annotated[UpdateTaskResult, BeforeValidator(_require_complete_result_type)]
)
CANCEL_TASK_RESULT_ADAPTER: TypeAdapter[CancelTaskResult] = TypeAdapter(
    Annotated[CancelTaskResult, BeforeValidator(_require_complete_result_type)]
)


class WorkingTaskNotificationParams(NotificationParams, WorkingTask):
    """``notifications/tasks`` payload for a ``working`` task."""


class InputRequiredTaskNotificationParams(NotificationParams, InputRequiredTask):
    """``notifications/tasks`` payload for an ``input_required`` task."""


class CompletedTaskNotificationParams(NotificationParams, CompletedTask):
    """``notifications/tasks`` payload for a ``completed`` task."""


class FailedTaskNotificationParams(NotificationParams, FailedTask):
    """``notifications/tasks`` payload for a ``failed`` task."""


class CancelledTaskNotificationParams(NotificationParams, CancelledTask):
    """``notifications/tasks`` payload for a ``cancelled`` task."""


type TaskStatusNotificationParams = Annotated[
    WorkingTaskNotificationParams
    | InputRequiredTaskNotificationParams
    | CompletedTaskNotificationParams
    | FailedTaskNotificationParams
    | CancelledTaskNotificationParams,
    Field(discriminator="status"),
]

TASK_STATUS_NOTIFICATION_ADAPTER: TypeAdapter[TaskStatusNotificationParams] = TypeAdapter(
    TaskStatusNotificationParams
)


def dump_task_wire(model: TaskBase) -> dict[str, Any]:
    """Serialize a task model to SEP-2663 JSON wire format, always preserving ``ttlMs``."""
    payload = model.model_dump(by_alias=True, mode="json", exclude_none=True)
    payload["ttlMs"] = model.ttl_ms
    return payload
