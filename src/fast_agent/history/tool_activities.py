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
    hosted_tool_outcome,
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

    calls, results = _history_tool_payloads(message)
    for activity in _provider_activities([*calls, *results.values()]):
        activity.order = len(activities)
        activities.append(activity)

    return activities


def remote_tool_activities(message: "PromptMessageExtended") -> list[ToolActivity]:
    """Runtime cards for remote tools. Web calls already have a dedicated renderer."""
    return _provider_activities(
        [p for p in _provider_tool_payloads(message) if _is_remote_activity_payload(p)]
    )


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


def _history_tool_payloads(
    message: PromptMessageExtended,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Pair terminal outcomes with calls, even when a provider omits a result block."""
    calls: list[dict[str, Any]] = []
    results: dict[str, dict[str, Any]] = {}
    for block in _provider_tool_payloads(message):
        if block.get("provider_tool_type") == "tool_search_output":
            tool_id = block.get("call_id")
            block = {
                "type": "tool_search_output",
                "tool_use_id": tool_id,
                "status": block.get("status"),
            }
        elif block["type"] in ("server_tool_use", "mcp_tool_use"):
            if isinstance(block.get("name"), str) and block["name"]:
                calls.append(block)
            continue
        else:
            tool_id = block.get("tool_use_id")
        if isinstance(tool_id, str):
            results[tool_id] = block

    # These are decoded copies. Never rewrite the original provider replay channel.
    for order, call in enumerate(calls):
        tool_id = _provider_call_id(call, order)
        result = results.get(tool_id)
        # Older traces omitted the status of final MCP listings, which are their own result.
        if call.get("provider_tool_type") == "mcp_list_tools" and call.get("status") is None:
            call["status"] = "failed" if call.get("error") else "completed"
        outcome = hosted_tool_outcome(call)
        if result is not None and outcome != "failed":
            outcome = hosted_tool_outcome(result)
        elif result is None and outcome == "completed" and call.get("status") != "completed":
            continue  # A call without a result or terminal status is still pending.
        if result is None:
            result = results[tool_id] = {"type": "tool_result", "tool_use_id": tool_id}
        call["status"] = result["status"] = outcome
    return calls, results


def _provider_call_id(call: dict[str, Any], order: int) -> str:
    tool_id = call.get("id")
    if call.get("provider_tool_type") == "tool_search_call":
        tool_id = call.get("call_id") or tool_id
    return tool_id if isinstance(tool_id, str) and tool_id else f"provider-{call['name']}-{order}"


@dataclass(frozen=True, slots=True)
class ProviderToolUse:
    """One hosted step, including any result returned in the same response."""

    name: str
    tool_use_id: str | None
    status: str | None
    arguments: dict[str, Any]
    result: CallToolResult | None


def provider_tool_uses(message: PromptMessageExtended) -> list[ProviderToolUse]:
    calls, results = _history_tool_payloads(message)
    uses = []
    for order, call in enumerate(calls):
        name, _ = _remote_tool_name(call)
        assert name is not None
        key = _provider_call_id(call, order)
        result = results.get(key)
        arguments = _arguments_from_payload(call)
        queries = call.get("queries")
        if isinstance(queries, list):
            query = "\n".join(q for q in queries if isinstance(q, str))
            if query:
                arguments["query"] = query
        uses.append(
            ProviderToolUse(
                name=name,
                tool_use_id=key if call.get("id") or call.get("call_id") else None,
                status=call.get("status"),
                arguments=arguments,
                result=_result_from_payload(result) if result else None,
            )
        )
    return uses


def provider_tool_usage(message: PromptMessageExtended) -> tuple[list[dict[str, Any]], int]:
    """Count each hosted call and failed result once, including trimmed history."""
    calls, results = _history_tool_payloads(message)
    return calls, sum(hosted_tool_outcome(result) != "completed" for result in results.values())


def message_tool_counts(message: PromptMessageExtended) -> tuple[int, int]:
    """Count both local and provider calls, including failed results in trimmed history."""
    hosted, errors = provider_tool_usage(message)
    errors += sum(bool(result.is_error) for result in (message.tool_results or {}).values())
    return len(message.tool_calls or {}) + len(hosted), errors


def message_tool_call_count(message: PromptMessageExtended) -> int:
    return message_tool_counts(message)[0]


def message_tool_error_count(message: PromptMessageExtended) -> int:
    return message_tool_counts(message)[1]


def display_remote_tool_activities(
    display: Any,
    message: "PromptMessageExtended",
    *,
    name: str | None = None,
    truncate_content: bool = True,
) -> bool:
    # Live projects all hosted activities together in provider order with the message.
    if getattr(display, "consumes_streamed_assistant_message", False):
        return False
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


def _provider_activities(payloads: list[dict[str, Any]]) -> list[ToolActivity]:
    activities: list[ToolActivity] = []
    names: dict[str, str] = {}
    for order, payload in enumerate(payloads):
        is_call = payload["type"] in ("mcp_tool_use", "server_tool_use")
        if is_call:
            tool_name, server_name = _remote_tool_name(payload)
            if tool_name is None:
                continue
            tool_use_id = _provider_call_id(payload, order)
            names[tool_use_id] = tool_name
        else:
            tool_use_id = payload.get("tool_use_id")
            if not isinstance(tool_use_id, str):
                continue
            tool_name = names.get(tool_use_id, tool_use_id)
            server_name = tool_name.split("/", 1)[0] if "/" in tool_name else None
        activities.append(
            ToolActivity(
                kind="call" if is_call else "result",
                tool_use_id=tool_use_id,
                tool_name=tool_name,
                order=order,
                arguments=_arguments_from_payload(payload) if is_call else None,
                result=None if is_call else _result_from_payload(payload),
                is_remote=True,
                family="remote_tool",
                server_name=server_name,
            )
        )
    return activities


def is_server_tool_trace_payload(payload: Mapping[str, Any] | None) -> bool:
    """Recognize provider calls and their result blocks for replay and display."""
    kind = payload.get("type") if payload else None
    return kind in ("server_tool_use", "mcp_tool_use") or (
        isinstance(kind, str) and kind.endswith("_tool_result")
    )


def _provider_tool_payloads(message: PromptMessageExtended) -> list[dict[str, Any]]:
    """Pick one representation of each response, preferring the original block order."""
    channels = message.channels
    if not channels:
        return []
    for name in (ANTHROPIC_ASSISTANT_RAW_CONTENT, ANTHROPIC_SERVER_TOOLS_CHANNEL):
        blocks = [
            p for p in channel_payloads(channels.get(name)) if is_server_tool_trace_payload(p)
        ]
        if blocks:
            return blocks
    return []


def channel_payloads(blocks: Sequence[object] | None) -> list[dict[str, Any]]:
    """Read JSON objects or arrays of objects from provider metadata blocks."""
    payloads: list[dict[str, Any]] = []
    for block in blocks or ():
        raw_text = getattr(block, "text", None) or get_text(block)
        if not isinstance(raw_text, str):
            continue
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            payloads.append(payload)
        elif isinstance(payload, list):
            payloads.extend(item for item in payload if isinstance(item, dict))
    return payloads


def _is_remote_activity_payload(payload: Mapping[str, Any]) -> bool:
    return payload.get("type") in ("mcp_tool_use", "mcp_tool_result") or (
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


def _result_from_payload(payload: dict[str, Any]) -> CallToolResult:
    # Web and code execution result blocks can contain encrypted provider state.
    raw_content = payload.get("content") if payload.get("type") == "mcp_tool_result" else None
    content: list[ContentBlock] = []
    if isinstance(raw_content, Sequence) and not isinstance(raw_content, (str, bytes)):
        content.extend(_content_from_payload(item) for item in raw_content)

    return CallToolResult(content=content, is_error=hosted_tool_outcome(payload) != "completed")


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
