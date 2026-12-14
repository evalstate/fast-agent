"""Normalize tool-like activity across standard and provider-native encodings."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from mcp_types import CallToolResult, ContentBlock, TextContent

from fast_agent.constants import (
    ANTHROPIC_ASSISTANT_RAW_CONTENT,
    ANTHROPIC_SERVER_TOOLS_CHANNEL,
    FAST_AGENT_PTC_CALLS,
)
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.tool_activity_presentation import (
    ToolActivityFamily,
    build_tool_activity_presentation,
)

if TYPE_CHECKING:
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended


ToolActivityKind = Literal["call", "result"]


@dataclass(slots=True)
class ToolActivity:
    kind: ToolActivityKind
    tool_use_id: str
    tool_name: str
    order: int
    arguments: dict[str, Any] | None = None
    result: CallToolResult | None = None
    is_remote: bool = False
    family: ToolActivityFamily = "tool"
    server_name: str | None = None

    @property
    def type_label(self) -> str:
        presentation = build_tool_activity_presentation(
            tool_name=self.tool_name,
            phase=self.kind,
            family=self.family,
            remote=self.is_remote,
            server_name=self.server_name,
        )
        return presentation.type_label or f"tool {self.kind}"

    @property
    def is_error(self) -> bool:
        return bool(self.result.is_error) if self.result is not None else False


def tool_activities_for_message(
    message: "PromptMessageExtended",
    *,
    tool_name_lookup: Mapping[str, str] | None = None,
) -> list[ToolActivity]:
    activities: list[ToolActivity] = []
    order = 0

    for tool_use_id, call in (message.tool_calls or {}).items():
        tool_name = call.params.name or tool_use_id
        arguments = call.params.arguments or {}
        activities.append(
            ToolActivity(
                kind="call",
                tool_use_id=tool_use_id,
                tool_name=str(tool_name),
                order=order,
                arguments=dict(arguments),
            )
        )
        order += 1

    for tool_use_id, result in (message.tool_results or {}).items():
        tool_name = (
            tool_name_lookup.get(tool_use_id, tool_use_id) if tool_name_lookup else tool_use_id
        )
        activities.append(
            ToolActivity(
                kind="result",
                tool_use_id=tool_use_id,
                tool_name=str(tool_name),
                order=order,
                result=result,
            )
        )
        order += 1

    for remote_activity in remote_tool_activities(message):
        remote_activity.order = order
        activities.append(remote_activity)
        order += 1

    return activities


def remote_tool_activities(message: "PromptMessageExtended") -> list[ToolActivity]:
    payloads = _remote_tool_payloads(message)
    if not payloads:
        return []

    activities: list[ToolActivity] = []
    tool_names_by_id: dict[str, str] = {}

    for order, payload in enumerate(payloads):
        activity = _activity_from_remote_payload(
            payload,
            order=order,
            tool_names_by_id=tool_names_by_id,
        )
        if activity is not None:
            activities.append(activity)

    return activities


def tool_invocation_counts(messages: Sequence[PromptMessageExtended]) -> Counter[str]:
    """Count recorded requests and PTC invocations in retained non-template history.

    Direct calls keep the requested name: history does not record the resolved MCP alias
    destination. PTC calls use the dispatch name from the parent result's ledger.
    """
    counts: Counter[str] = Counter()
    direct_ids: set[str] = set()
    nested_ids_by_parent: dict[str, set[str]] = {}
    for message in messages:
        if message.is_template:
            continue
        if message.tool_calls or not message.tool_results or message.role == "assistant":
            # IDs correlate requests and results within a batch, not across the whole
            # conversation. Later requests can legitimately reuse them.
            requests = message.tool_calls or {}
            direct_ids = set(requests)
            nested_ids_by_parent.clear()
            counts.update(request.params.name for request in requests.values())

        for parent_id, result in (message.tool_results or {}).items():
            records = (result.meta or {}).get(FAST_AGENT_PTC_CALLS)
            if not isinstance(records, list):
                continue
            # A parentless ledger can still survive in trimmed history. Deduplicate it
            # internally, without assuming other results with the same ID are copies.
            parent_in_batch = parent_id in direct_ids
            seen_ids = (
                nested_ids_by_parent.setdefault(parent_id, set()) if parent_in_batch else set()
            )
            for record in records:
                if not isinstance(record, dict):
                    continue
                tool_name = record.get("tool")
                if not isinstance(tool_name, str) or not tool_name:
                    continue
                call_id = record.get("id")
                if isinstance(call_id, str) and call_id:
                    if call_id in seen_ids or (parent_in_batch and call_id in direct_ids):
                        continue
                    seen_ids.add(call_id)
                counts[tool_name] += 1
    return counts


def message_tool_call_count(message: "PromptMessageExtended") -> int:
    return sum(1 for activity in tool_activities_for_message(message) if activity.kind == "call")


def message_tool_error_count(
    message: "PromptMessageExtended",
    *,
    tool_name_lookup: Mapping[str, str] | None = None,
) -> int:
    return sum(
        1
        for activity in tool_activities_for_message(message, tool_name_lookup=tool_name_lookup)
        if activity.kind == "result" and activity.is_error
    )


def display_remote_tool_activities(
    display: Any,
    message: "PromptMessageExtended",
    *,
    name: str | None = None,
    truncate_content: bool = True,
) -> bool:
    activities = remote_tool_activities(message)
    if not activities:
        return False

    for activity in activities:
        if activity.kind == "call":
            display.show_tool_call(
                tool_name=activity.tool_name,
                tool_args=activity.arguments or {},
                name=name,
                tool_call_id=activity.tool_use_id,
                type_label=activity.type_label,
            )
            continue

        if activity.result is None:
            continue
        display.show_tool_result(
            result=activity.result,
            name=name,
            tool_name=activity.tool_name,
            tool_call_id=activity.tool_use_id,
            type_label=activity.type_label,
            truncate_content=truncate_content,
        )

    return True


def _remote_tool_name(payload: Mapping[str, Any]) -> tuple[str | None, str | None]:
    raw_name = payload.get("name")
    if not isinstance(raw_name, str):
        return None, None
    raw_server_name = payload.get("server_name")
    if isinstance(raw_server_name, str) and raw_server_name:
        return f"{raw_server_name}/{raw_name}", raw_server_name
    return raw_name, None


def _activity_from_remote_payload(
    payload: Mapping[str, Any],
    *,
    order: int,
    tool_names_by_id: dict[str, str],
) -> ToolActivity | None:
    block_type = payload.get("type")
    if block_type == "mcp_tool_use":
        return _mcp_tool_use_activity(
            payload,
            order=order,
            tool_names_by_id=tool_names_by_id,
        )
    if block_type == "mcp_tool_result":
        return _mcp_tool_result_activity(
            payload,
            order=order,
            tool_names_by_id=tool_names_by_id,
        )
    if block_type == "server_tool_use":
        return _server_tool_use_activity(payload, order=order)
    return None


def _mcp_tool_use_activity(
    payload: Mapping[str, Any],
    *,
    order: int,
    tool_names_by_id: dict[str, str],
) -> ToolActivity | None:
    tool_use_id = payload.get("id")
    tool_name, server_name = _remote_tool_name(payload)
    if not isinstance(tool_use_id, str) or tool_name is None:
        return None

    arguments = payload.get("input")
    if not isinstance(arguments, Mapping):
        arguments = {}

    tool_names_by_id[tool_use_id] = tool_name
    return ToolActivity(
        kind="call",
        tool_use_id=tool_use_id,
        tool_name=tool_name,
        order=order,
        arguments=dict(arguments),
        is_remote=True,
        family="remote_tool",
        server_name=server_name,
    )


def _mcp_tool_result_activity(
    payload: Mapping[str, Any],
    *,
    order: int,
    tool_names_by_id: Mapping[str, str],
) -> ToolActivity | None:
    tool_use_id = payload.get("tool_use_id")
    if not isinstance(tool_use_id, str):
        return None

    tool_name = tool_names_by_id.get(tool_use_id, tool_use_id)
    server_name = tool_name.split("/", 1)[0] if "/" in tool_name else None
    return ToolActivity(
        kind="result",
        tool_use_id=tool_use_id,
        tool_name=tool_name,
        order=order,
        result=_result_from_payload(payload),
        is_remote=True,
        family="remote_tool",
        server_name=server_name,
    )


def _server_tool_use_activity(
    payload: Mapping[str, Any],
    *,
    order: int,
) -> ToolActivity | None:
    if payload.get("provider_tool_type") != "x_search_call":
        return None

    tool_use_id = payload.get("id")
    raw_name = payload.get("name")
    if not isinstance(tool_use_id, str) or not isinstance(raw_name, str):
        return None

    return ToolActivity(
        kind="call",
        tool_use_id=tool_use_id,
        tool_name=raw_name,
        order=order,
        arguments=_arguments_from_payload(payload),
        is_remote=True,
        family="remote_tool",
    )


def _remote_tool_payloads(message: "PromptMessageExtended") -> list[dict[str, Any]]:
    channels = message.channels
    if channels is None:
        return []

    raw_payloads = _decode_channel_payloads(channels.get(ANTHROPIC_ASSISTANT_RAW_CONTENT))
    raw_remote_payloads = [
        payload for payload in raw_payloads if _is_remote_activity_payload(payload)
    ]
    if raw_remote_payloads:
        return raw_remote_payloads

    fallback_payloads = _decode_channel_payloads(channels.get(ANTHROPIC_SERVER_TOOLS_CHANNEL))
    return [payload for payload in fallback_payloads if _is_remote_activity_payload(payload)]


def _decode_channel_payloads(blocks: Sequence[Any] | None) -> list[dict[str, Any]]:
    if not blocks:
        return []

    payloads: list[dict[str, Any]] = []
    for block in blocks:
        raw_text = get_text(block)
        if not raw_text:
            continue
        try:
            payload = json.loads(raw_text)
        except Exception:
            continue
        if isinstance(payload, dict):
            payloads.append(payload)
    return payloads


def _is_mcp_payload(payload: Mapping[str, Any]) -> bool:
    block_type = payload.get("type")
    return block_type in ("mcp_tool_use", "mcp_tool_result")


def _is_remote_activity_payload(payload: Mapping[str, Any]) -> bool:
    if _is_mcp_payload(payload):
        return True
    return (
        payload.get("type") == "server_tool_use"
        and payload.get("provider_tool_type") == "x_search_call"
    )


def _arguments_from_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw_input = payload.get("input")
    if isinstance(raw_input, Mapping):
        return {key: value for key, value in raw_input.items() if isinstance(key, str)}

    raw_arguments = payload.get("arguments")
    if isinstance(raw_arguments, str) and raw_arguments:
        try:
            parsed = json.loads(raw_arguments)
        except json.JSONDecodeError:
            return {"arguments": raw_arguments}
        if isinstance(parsed, Mapping):
            return {key: value for key, value in parsed.items() if isinstance(key, str)}
    return {}


def _result_from_payload(payload: Mapping[str, Any]) -> CallToolResult:
    raw_content = payload.get("content")
    content: list[ContentBlock] = []
    if isinstance(raw_content, Sequence) and not isinstance(raw_content, (str, bytes)):
        content.extend(_content_from_payload(item) for item in raw_content)

    raw_is_error = payload.get("isError")
    if not isinstance(raw_is_error, bool):
        raw_is_error = payload.get("is_error")

    return CallToolResult(content=content, is_error=bool(raw_is_error))


def _content_from_payload(payload: object) -> ContentBlock:
    if isinstance(payload, Mapping):
        payload_map = {key: value for key, value in payload.items() if isinstance(key, str)}
        block_type = payload_map.get("type")
        if block_type == "text":
            text = payload_map.get("text")
            if isinstance(text, str):
                return TextContent(type="text", text=text)
    try:
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    except Exception:
        text = str(payload)
    return TextContent(type="text", text=text)
