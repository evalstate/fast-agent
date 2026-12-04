"""Model-controlled built-in tool for MCP Tasks (SEP-2663) management."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

from mcp.shared.exceptions import MCPError
from mcp_types import CallToolResult, ContentBlock, TextContent, Tool

from fast_agent.mcp.tool_result_metadata import set_url_elicitation_required_payload
from fast_agent.mcp.url_elicitation_required import URLElicitationRequiredDisplayPayload

if TYPE_CHECKING:
    from fast_agent.mcp.background_wake import BackgroundWake
    from fast_agent.mcp.tasks_manager import McpTaskManager, TaskEntry

TASKS_TOOL_NAME: Final = "tasks"
TASKS_TOOL_METADATA: Final[dict[str, Any]] = {"fast_agent": {"builtin": "harness"}}

_VALID_ACTIONS: Final = frozenset({"list", "status", "wait", "cancel", "wake"})

_TASKS_TOOL_DESCRIPTION: Final = (
    "Inspect, wait on, cancel, or configure wake notifications for detached MCP tasks "
    "(SEP-2663).\n"
    "Actions:\n"
    "- `list`: list active and recent MCP tasks (opaque `task_id` handles, server/tool, status).\n"
    "- `status`: refresh and show detailed status/result for `task_id`.\n"
    "- `wait`: wait in the foreground for `task_id` (up to `wait_sec`, default 30s), fulfilling "
    "any interactive `input_required` prompts while pausing the wait clock. Returns early "
    "when another background update, such as an event or another task, arrives.\n"
    "- `cancel`: cooperatively cancel `task_id`.\n"
    "- `wake`: toggle automatic idle-prompt wakeups for `task_id` (`wake: true|false`).\n"
    'Detached tasks also deliver `<mcp-task task="...">` blocks automatically when they finish '
    "or require input."
)

_TASKS_INPUT_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["list", "status", "wait", "cancel", "wake"],
            "description": (
                "Action to perform: 'list' tasks, 'status' of one task, 'wait' in the foreground "
                "(fulfilling input_required if needed), 'cancel' a task, or toggle 'wake'."
            ),
        },
        "task_id": {
            "type": "string",
            "description": "Opaque local task handle (e.g. 'task-1'). Required for status, wait, cancel, and wake.",
        },
        "wait_sec": {
            "type": "number",
            "default": 30.0,
            "description": "Foreground wait budget in seconds for action='wait' (default: 30).",
        },
        "wake": {
            "type": "boolean",
            "description": "Whether to wake an idle turn when the task completes or needs input (required for action='wake').",
        },
    },
    "required": ["action"],
    "additionalProperties": False,
}


class TasksAggregatorProtocol(Protocol):
    """Minimal aggregator surface required by ``execute_tasks_tool``."""

    @property
    def tasks(self) -> McpTaskManager: ...

    @property
    def background_wake(self) -> BackgroundWake: ...

    def tasks_capable_servers(self) -> frozenset[str]: ...

    def has_tracked_tasks(self) -> bool: ...

    def server_display_name(self, server_name: str) -> str: ...


@dataclass(frozen=True, slots=True)
class TasksToolRuntime:
    """Runtime adapter exposing the built-in ``tasks`` tool when an aggregator supports it."""

    aggregator: TasksAggregatorProtocol

    def _enabled(self) -> bool:
        return bool(self.aggregator.tasks_capable_servers() or self.aggregator.has_tracked_tasks())

    @property
    def tools(self) -> list[Tool]:
        return [build_tasks_tool()] if self._enabled() else []

    def owns_tool(self, name: str) -> bool:
        return name == TASKS_TOOL_NAME and self._enabled()

    async def call_tool(self, name: str, arguments: Mapping[str, Any] | None) -> CallToolResult:
        del name
        return await execute_tasks_tool(self.aggregator, arguments)


def build_tasks_tool() -> Tool:
    """Build the static, prompt-cache-friendly built-in ``tasks`` MCP tool."""
    return Tool(
        name=TASKS_TOOL_NAME,
        description=_TASKS_TOOL_DESCRIPTION,
        input_schema=_TASKS_INPUT_SCHEMA,
        meta=TASKS_TOOL_METADATA,
    )


def _ok_result(
    payload: dict[str, Any],
    *,
    extra_blocks: list[ContentBlock] | None = None,
) -> CallToolResult:
    blocks: list[ContentBlock] = [TextContent(type="text", text=json.dumps(payload, indent=2))]
    if extra_blocks:
        blocks.extend(extra_blocks)
    return CallToolResult(content=blocks, is_error=False)


def _error_result(message: str) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=message)],
        is_error=True,
    )


def _require_task_id(payload: Mapping[str, Any]) -> str:
    value = payload.get("task_id")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Parameter 'task_id' is required and must be a non-empty string.")
    return value.strip()


def _serialize_entry(
    entry: TaskEntry,
    *,
    server_display_name: str,
    include_result: bool = False,
) -> dict[str, Any]:
    """Serialize a TaskEntry for model/tool output using ONLY the opaque local handle."""
    status_value = "expired" if entry.expired else entry.status
    data: dict[str, Any] = {
        "task_id": entry.handle,
        "server": server_display_name,
        "tool": entry.tool_name,
        "status": status_value,
        "wake": entry.wake,
        "created_at": entry.created_at,
        "last_updated_at": entry.last_updated_at,
    }
    if entry.status_message is not None:
        data["status_message"] = entry.status_message
    display_keys = entry.display_input_keys()
    if display_keys:
        data["input_required_keys"] = display_keys
    if entry.cancellation_requested:
        data["cancellation_requested"] = True
    if entry.last_poll_error is not None:
        data["last_error"] = entry.last_poll_error
    if entry.last_url_elicitations:
        data["url_elicitations"] = [
            {"url": item.url, "message": item.message} for item in entry.last_url_elicitations
        ]
    if include_result:
        if entry.result is not None:
            texts = [
                block.text
                for block in entry.result.content
                if isinstance(block, TextContent) and block.text
            ]
            non_text_count = sum(
                1 for block in entry.result.content if not isinstance(block, TextContent)
            )
            result_data: dict[str, Any] = {
                "is_error": bool(entry.result.is_error),
                "text": "\n".join(texts) if texts else None,
                "structured_content": entry.result.structured_content,
            }
            if non_text_count > 0:
                result_data["non_text_content_count"] = non_text_count
            data["result"] = result_data
        elif entry.error is not None:
            data["error"] = {
                "code": entry.error.code,
                "message": entry.error.message,
            }
    return data


def _non_text_blocks(entry: TaskEntry) -> list[ContentBlock]:
    if entry.result is None:
        return []
    return [block for block in entry.result.content if not isinstance(block, TextContent)]


def _attach_url_elicitations(
    result: CallToolResult,
    entry: TaskEntry,
    *,
    server_display_name: str,
) -> CallToolResult:
    if not entry.last_url_elicitations:
        return result
    payload = URLElicitationRequiredDisplayPayload(
        server_name=server_display_name,
        request_method="tasks/wait",
        elicitations=list(entry.last_url_elicitations),
        issues=[],
    )
    set_url_elicitation_required_payload(result, payload)
    return result


def _interrupt_on_wake(
    wake: BackgroundWake, status_event: asyncio.Event, interrupt: asyncio.Event
) -> asyncio.Task[None] | None:
    """Set ``interrupt`` and wake the wait when any background wake source has an update."""
    sources = wake.sources
    if not sources:
        return None

    async def watch() -> None:
        waits = [asyncio.create_task(source.wait_for_wake_ready()) for source in sources]
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in waits:
                task.cancel()
            await asyncio.gather(*waits, return_exceptions=True)
        interrupt.set()
        status_event.set()

    return asyncio.create_task(watch())


async def execute_tasks_tool(
    aggregator: TasksAggregatorProtocol,
    arguments: Mapping[str, Any] | None = None,
) -> CallToolResult:
    """Execute the built-in ``tasks`` tool against ``aggregator``."""
    if arguments is None:
        payload: Mapping[str, Any] = {}
    elif isinstance(arguments, Mapping):
        payload = arguments
    else:
        return _error_result("Arguments must be an object.")

    action = payload.get("action")
    if not isinstance(action, str) or action not in _VALID_ACTIONS:
        return _error_result(
            "Parameter 'action' is required and must be one of: list, status, wait, cancel, wake."
        )

    manager = aggregator.tasks
    try:
        if action == "list":
            tasks_list = [
                _serialize_entry(
                    entry,
                    server_display_name=aggregator.server_display_name(entry.server_name),
                )
                for entry in manager.entries()
            ]
            return _ok_result({"tasks": tasks_list})

        task_id = _require_task_id(payload)
        if action == "status":
            entry = await manager.refresh_task(task_id, interactive=True)
            if entry.is_terminal:
                manager.acknowledge_terminal(entry.handle)
            display_server = aggregator.server_display_name(entry.server_name)
            return _ok_result(
                _serialize_entry(entry, server_display_name=display_server, include_result=True),
                extra_blocks=_non_text_blocks(entry),
            )
        if action == "wait":
            raw_wait = payload.get("wait_sec", 30.0)
            if isinstance(raw_wait, bool) or not isinstance(raw_wait, (int, float)):
                raise ValueError("Parameter 'wait_sec' must be a number.")
            if raw_wait < 0:
                raise ValueError("Parameter 'wait_sec' must be non-negative.")
            entry = manager.require_entry(task_id)
            interrupt = asyncio.Event()
            watcher = _interrupt_on_wake(aggregator.background_wake, entry.status_event, interrupt)
            try:
                entry = await manager.wait_for_task(
                    task_id, wait_sec=float(raw_wait), interrupt=interrupt
                )
            finally:
                if watcher is not None:
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)
            display_server = aggregator.server_display_name(entry.server_name)
            serialized = _serialize_entry(
                entry, server_display_name=display_server, include_result=True
            )
            if interrupt.is_set() and entry.status == "working":
                serialized["wait_ended"] = "background updates arrived"
            result = _ok_result(serialized, extra_blocks=_non_text_blocks(entry))
            return _attach_url_elicitations(result, entry, server_display_name=display_server)
        if action == "cancel":
            entry = await manager.cancel_task(task_id)
            display_server = aggregator.server_display_name(entry.server_name)
            serialized = _serialize_entry(entry, server_display_name=display_server)
            serialized["cancelled"] = entry.status == "cancelled"
            if entry.status == "cancelled":
                serialized["message"] = f"Task '{entry.handle}' cancelled."
            elif entry.is_terminal:
                serialized["message"] = (
                    f"Task '{entry.handle}' already finished (status: {serialized['status']})."
                )
            else:
                serialized["message"] = (
                    f"Cancellation requested for task '{entry.handle}' (current status: {entry.status})."
                )
            return _ok_result(serialized)
        # action == "wake"
        raw_wake = payload.get("wake")
        if not isinstance(raw_wake, bool):
            raise ValueError("Parameter 'wake' is required and must be a boolean.")
        entry = manager.set_wake(task_id, wake=raw_wake)
        return _ok_result(
            _serialize_entry(
                entry,
                server_display_name=aggregator.server_display_name(entry.server_name),
            )
        )
    except (ValueError, LookupError, RuntimeError, MCPError) as exc:
        return _error_result(manager.redact_all(str(exc)))
