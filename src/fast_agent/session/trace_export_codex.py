"""Codex JSONL trace writer for persisted sessions."""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import cast
from urllib.parse import parse_qsl, urlencode

from mcp_types import (
    AudioContent,
    CallToolRequest,
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
)

from fast_agent.constants import (
    ANTHROPIC_SERVER_TOOLS_CHANNEL,
    FAST_AGENT_TIMING,
    OPENAI_ASSISTANT_MESSAGE_ITEMS,
    REASONING,
)
from fast_agent.history.turns import is_user_prompt
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.usage_tracking import TurnUsage, UsageAccumulator, UsageSummary
from fast_agent.mcp.helpers.content_helpers import (
    canonicalize_tool_result_content_for_llm,
    get_image_data,
    get_text,
    is_resource_content,
    is_resource_link,
    is_text_content,
)
from fast_agent.mcp.mime_utils import is_image_mime_type, is_text_mime_type
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.privacy.sanitizer import RedactionSummary, TraceSanitizer
from fast_agent.session.snapshot import SessionAgentSnapshot
from fast_agent.session.trace_export_common import (
    TextSanitizer,
    TraceSanitization,
    TraceSanitizationPlan,
    base64_data_url,
    channel_texts,
    content_filename,
    content_mime_type,
    elapsed_ms,
    first_json_channel_object,
    image_data_url,
    json_arguments,
    json_channel_payloads,
    message_usage_report,
    milliseconds_field,
    normalize_utc,
    object_mapping,
    resolve_package_version,
    sanitize_text_with,
    string_field,
    string_list_field,
    text_block_strings,
    unix_timestamp_or_none,
    utc_timestamp_millis,
)
from fast_agent.session.trace_export_models import ExportResult, ResolvedSessionExport


@dataclass(frozen=True, slots=True)
class _WebSearchFields:
    action: str | None
    query: str | None
    queries: list[str]
    url: str | None
    pattern: str | None


def _record(
    record_type: str,
    payload: dict[str, object],
    *,
    timestamp: datetime | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "type": record_type,
        "payload": payload,
    }
    if timestamp is not None:
        record["timestamp"] = utc_timestamp_millis(timestamp)
    return record


def _user_images(blocks: Iterable[ContentBlock]) -> list[str]:
    return [image_data_url(block) for block in blocks if isinstance(block, ImageContent)]


def _embedded_text_item(
    block: EmbeddedResource,
    *,
    output_text: bool,
    sanitization: TextSanitizer | None = None,
) -> dict[str, object] | None:
    resource = block.resource
    if not isinstance(resource, TextResourceContents):
        return None

    mime_type = resource.mime_type or "text/plain"
    if not is_text_mime_type(mime_type):
        return None

    filename = content_filename(block) or "resource"
    item_type = "output_text" if output_text else "input_text"
    text = (
        f'<fastagent:file title="{filename}" mimetype="{mime_type}">\n'
        f"{resource.text}\n"
        "</fastagent:file>"
    )
    return {"type": item_type, "text": sanitize_text_with(sanitization, text)}


def _text_item(
    text: str,
    *,
    output_text: bool,
    sanitization: TextSanitizer | None = None,
) -> dict[str, object]:
    return {
        "type": "output_text" if output_text else "input_text",
        "text": sanitize_text_with(sanitization, text),
    }


def _resource_link_summary(block: ResourceLink, mime_type: str | None) -> str:
    resource_uri = str(block.uri)
    filename = block.name or content_filename(block) or resource_uri
    if mime_type:
        return f"Attached resource: {filename} ({mime_type}) — {resource_uri}"
    return f"Attached resource: {filename} — {resource_uri}"


def _file_summary(filename: str | None, mime_type: str | None) -> str | None:
    if filename and mime_type:
        return f"Attached file: {filename} ({mime_type})"
    if filename:
        return f"Attached file: {filename}"
    if mime_type:
        return f"Attached file ({mime_type})"
    return None


def _attachment_summary_text(block: ContentBlock) -> str | None:
    mime_type = content_mime_type(block)

    if isinstance(block, ResourceLink):
        return _resource_link_summary(block, mime_type)

    if isinstance(block, AudioContent):
        return f"Attached audio ({mime_type})" if mime_type else "Attached audio"

    return _file_summary(content_filename(block), mime_type)


def _file_data_item(block: ContentBlock, data: str) -> dict[str, object]:
    item: dict[str, object] = {"type": "input_file", "file_data": data}
    filename = content_filename(block)
    if filename is not None:
        item["filename"] = filename
    return item


def _uri_attachment_item(
    resource_uri: str,
    mime_type: str | None,
) -> dict[str, object]:
    if mime_type and is_image_mime_type(mime_type):
        return {"type": "input_image", "image_url": resource_uri}
    return {"type": "input_file", "file_url": resource_uri}


def _tool_attachment_item(block: ContentBlock) -> dict[str, object] | None:
    if isinstance(block, AudioContent):
        return {"type": "input_file", "file_data": block.data}

    mime_type = content_mime_type(block)
    data = get_image_data(block)
    if data is not None:
        if mime_type and is_image_mime_type(mime_type):
            return {"type": "input_image", "image_url": base64_data_url(mime_type, data)}
        return _file_data_item(block, data)

    if is_resource_content(block):
        return _uri_attachment_item(str(block.resource.uri), mime_type)

    if is_resource_link(block):
        return _uri_attachment_item(str(block.uri), mime_type)

    return None


def _message_attachment_item(
    block: ContentBlock,
    *,
    output_text: bool,
    sanitization: TextSanitizer | None = None,
) -> dict[str, object] | None:
    attachment = _tool_attachment_item(block)
    if attachment is None:
        return None
    if attachment.get("type") == "input_image":
        return attachment

    summary = _attachment_summary_text(block)
    if summary is None:
        return None
    return _text_item(summary, output_text=output_text, sanitization=sanitization)


def _message_content_items(
    message: PromptMessageExtended,
    sanitization: TextSanitizer | None = None,
) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    output_text = message.role != "user"
    for block in message.content:
        if is_text_content(block):
            text = get_text(block) or ""
            items.append(_text_item(text, output_text=output_text, sanitization=sanitization))
            continue

        if isinstance(block, EmbeddedResource):
            text_item = _embedded_text_item(
                block,
                output_text=output_text,
                sanitization=sanitization,
            )
            if text_item is not None:
                items.append(text_item)
                continue

        input_item = _message_attachment_item(
            block,
            output_text=output_text,
            sanitization=sanitization,
        )
        if input_item is not None:
            items.append(input_item)
    return items


def _reasoning_item(
    message: PromptMessageExtended,
    sanitization: TextSanitizer | None = None,
) -> dict[str, object] | None:
    texts = channel_texts(message, REASONING)
    if not texts:
        return None
    return {
        "type": "reasoning",
        "summary": [
            {"type": "summary_text", "text": sanitize_text_with(sanitization, text)}
            for text in texts
        ],
    }


def _developer_message_item(
    system_prompt: str,
    sanitization: TextSanitizer | None = None,
) -> dict[str, object]:
    return {
        "type": "message",
        "role": "developer",
        "content": [
            {"type": "input_text", "text": sanitize_text_with(sanitization, system_prompt)}
        ],
    }


def _content_item_from_mapping(
    item: dict[str, object],
    *,
    output_text: bool,
    sanitization: TextSanitizer | None = None,
) -> dict[str, object] | None:
    item_type = string_field(item, "type")
    if item_type in {"input_text", "output_text"}:
        text = string_field(item, "text")
        if text is None:
            return None
        normalized_type = "output_text" if output_text else "input_text"
        content_item: dict[str, object] = {
            "type": normalized_type,
            "text": sanitize_text_with(sanitization, text),
        }
        annotations = item.get("annotations")
        if isinstance(annotations, list):
            content_item["annotations"] = annotations
        return content_item

    if item_type == "input_image":
        image_url = string_field(item, "image_url")
        if image_url is None:
            return None
        content_item = {"type": "input_image", "image_url": image_url}
        detail = string_field(item, "detail")
        if detail is not None:
            content_item["detail"] = detail
        return content_item

    return None


def _raw_assistant_message_items(
    message: PromptMessageExtended,
    sanitization: TextSanitizer | None = None,
) -> list[dict[str, object]]:
    """Return provider-captured assistant message items in Codex-compatible shape.

    OpenAI Responses can emit multiple assistant message items in one fast-agent history
    message (for example commentary followed by final_answer). The channel preserves that
    item boundary and phase metadata; prefer it over reconstructing a single collapsed item.
    """

    items: list[dict[str, object]] = []
    for payload in json_channel_payloads(message, OPENAI_ASSISTANT_MESSAGE_ITEMS):
        if payload.get("type") != "message":
            continue

        role = string_field(payload, "role") or "assistant"
        if role != "assistant":
            continue

        content_items: list[dict[str, object]] = []
        content = payload.get("content")
        if isinstance(content, list):
            for raw_content_item in content:
                content_item = _content_item_from_mapping(
                    object_mapping(raw_content_item) or {},
                    output_text=True,
                    sanitization=sanitization,
                )
                if content_item is not None:
                    content_items.append(content_item)

        if not content_items:
            continue

        item: dict[str, object] = {
            "type": "message",
            "role": "assistant",
            "content": content_items,
        }
        phase = string_field(payload, "phase")
        if phase is not None:
            item["phase"] = phase
        items.append(item)

    return items


def _server_tool_input(payload: dict[str, object]) -> dict[str, object] | None:
    input_payload = object_mapping(payload.get("input"))
    if input_payload is not None:
        return input_payload
    return payload


def _web_search_fields(
    payload: dict[str, object],
    sanitization: TextSanitizer | None,
) -> _WebSearchFields:
    tool_input = _server_tool_input(payload)
    query = string_field(tool_input, "query") or string_field(payload, "query")
    pattern = string_field(tool_input, "pattern") or string_field(payload, "pattern")
    return _WebSearchFields(
        action=string_field(payload, "action"),
        query=sanitize_text_with(sanitization, query) if query is not None else None,
        queries=[
            sanitize_text_with(sanitization, item)
            for item in (
                string_list_field(tool_input, "queries") or string_list_field(payload, "queries")
            )
        ],
        url=string_field(tool_input, "url") or string_field(payload, "url"),
        pattern=sanitize_text_with(sanitization, pattern) if pattern is not None else None,
    )


def _open_page_action(fields: _WebSearchFields) -> dict[str, object] | None:
    if fields.action not in {"open_page", "open_url", "fetch"} and (
        fields.url is None or fields.query or fields.queries
    ):
        return None
    result: dict[str, object] = {"type": "open_page"}
    if fields.url is not None:
        result["url"] = fields.url
    return result


def _find_in_page_action(fields: _WebSearchFields) -> dict[str, object] | None:
    if fields.action not in {"find_in_page", "find"} and (
        fields.url is None or fields.pattern is None
    ):
        return None
    result: dict[str, object] = {"type": "find_in_page"}
    if fields.url is not None:
        result["url"] = fields.url
    if fields.pattern is not None:
        result["pattern"] = fields.pattern
    return result


def _search_action(fields: _WebSearchFields) -> dict[str, object] | None:
    if fields.query is None and not fields.queries:
        return None
    result: dict[str, object] = {"type": "search"}
    if fields.query is not None:
        result["query"] = fields.query
    if fields.queries:
        result["queries"] = fields.queries
    return result


def _web_search_action(
    payload: dict[str, object],
    sanitization: TextSanitizer | None = None,
) -> dict[str, object] | None:
    fields = _web_search_fields(payload, sanitization)
    return _open_page_action(fields) or _find_in_page_action(fields) or _search_action(fields)


def _server_tool_response_items(
    message: PromptMessageExtended,
    sanitization: TextSanitizer | None = None,
) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []

    for payload in json_channel_payloads(message, ANTHROPIC_SERVER_TOOLS_CHANNEL):
        if payload.get("type") != "server_tool_use":
            continue

        tool_name = string_field(payload, "name")
        if tool_name not in {"web_search", "web_fetch", "web_search_call"}:
            continue

        item: dict[str, object] = {"type": "web_search_call"}
        item_id = string_field(payload, "id")
        if item_id is not None:
            item["id"] = item_id
        status = string_field(payload, "status")
        if status is not None:
            item["status"] = status
        action = _web_search_action(payload, sanitization=sanitization)
        if action is not None:
            item["action"] = action
        items.append(item)

    return items


def _assistant_message_item(
    message: PromptMessageExtended,
    sanitization: TextSanitizer | None = None,
) -> dict[str, object] | None:
    content = _message_content_items(message, sanitization=sanitization)
    if not content:
        return None

    payload: dict[str, object] = {
        "type": "message",
        "role": "assistant",
        "content": content,
    }
    if message.stop_reason == "endTurn":
        payload["end_turn"] = True
    if message.phase is not None:
        payload["phase"] = message.phase
    return payload


def _user_message_item(
    message: PromptMessageExtended,
    sanitization: TextSanitizer | None = None,
) -> dict[str, object] | None:
    content = _message_content_items(message, sanitization=sanitization)
    if not content:
        return None
    return {
        "type": "message",
        "role": "user",
        "content": content,
    }


def _function_call_items(
    message: PromptMessageExtended,
    sanitization: TextSanitizer | None = None,
) -> list[dict[str, object]]:
    if message.tool_calls is None:
        return []

    items: list[dict[str, object]] = []
    for call_id, call in message.tool_calls.items():
        items.append(_function_call_item(call_id, call, sanitization=sanitization))
    return items


def _function_call_item(
    call_id: str,
    call: CallToolRequest,
    sanitization: TextSanitizer | None = None,
) -> dict[str, object]:
    return {
        "type": "function_call",
        "name": call.params.name,
        "arguments": sanitize_text_with(sanitization, json_arguments(call.params.arguments)),
        "call_id": call_id,
    }


def _flush_tool_text_parts(
    items: list[dict[str, object]],
    text_parts: list[str],
    sanitization: TextSanitizer | None,
) -> None:
    if not text_parts:
        return
    text = sanitize_text_with(sanitization, "\n".join(text_parts))
    items.append({"type": "input_text", "text": text})
    text_parts.clear()


def _tool_result_block_item(
    block: ContentBlock,
    sanitization: TextSanitizer | None,
) -> dict[str, object] | None:
    if isinstance(block, EmbeddedResource):
        text_item = _embedded_text_item(
            block,
            output_text=False,
            sanitization=sanitization,
        )
        if text_item is not None:
            return text_item
    return _tool_attachment_item(block)


def _collapse_tool_result_items(items: list[dict[str, object]]) -> object:
    if not items:
        return ""
    if len(items) == 1 and items[0].get("type") == "input_text":
        text = items[0].get("text")
        if isinstance(text, str):
            return text
    return items


def _tool_result_output(
    result: CallToolResult,
    sanitization: TextSanitizer | None = None,
) -> object:
    items: list[dict[str, object]] = []
    text_parts: list[str] = []

    for block in canonicalize_tool_result_content_for_llm(result):
        if isinstance(block, TextContent):
            text_parts.append(block.text)
            continue

        _flush_tool_text_parts(items, text_parts, sanitization)

        item = _tool_result_block_item(block, sanitization)
        if item is not None:
            items.append(item)

    _flush_tool_text_parts(items, text_parts, sanitization)
    return _collapse_tool_result_items(items)


def _tool_result_status(result: CallToolResult) -> str:
    return "error" if result.is_error else "success"


def _turn_usage(message: PromptMessageExtended) -> TurnUsage | None:
    report = message_usage_report(message)
    return report.final_attempt if report is not None else None


@dataclass(frozen=True, slots=True)
class _TraceMeta:
    model: str | None
    model_spec: str | None
    provider: str | None
    model_context_window: int | None


def _service_tier_model_spec(
    model_spec: str | None,
    agent_snapshot: SessionAgentSnapshot,
) -> str | None:
    if model_spec is None:
        return None
    request_settings = agent_snapshot.request_settings
    service_tier = None if request_settings is None else request_settings.service_tier
    if service_tier is None:
        return model_spec

    base_model_spec, _, query = model_spec.partition("?")
    query_params = dict(parse_qsl(query, keep_blank_values=True))
    query_params["service_tier"] = service_tier
    encoded_query = urlencode(query_params)
    if not encoded_query:
        return base_model_spec
    return f"{base_model_spec}?{encoded_query}"


def _full_model_spec(agent_snapshot: SessionAgentSnapshot) -> str | None:
    model_spec = agent_snapshot.model_spec
    if model_spec is not None:
        stripped = model_spec.strip()
        model_spec = stripped or None
    model = agent_snapshot.model
    if model_spec is None and model is not None:
        stripped = model.strip()
        if stripped:
            model_spec = stripped
    return _service_tier_model_spec(model_spec, agent_snapshot)


def _model_context_window(model_spec: str | None, model: str | None) -> int | None:
    if model_spec is not None:
        context_window = ModelDatabase.get_context_window(model_spec)
        if context_window is not None:
            return context_window
    if model is not None:
        return ModelDatabase.get_context_window(model)
    return None


def _trace_meta(resolved: ResolvedSessionExport) -> _TraceMeta:
    agent_snapshot = resolved.snapshot.continuation.agents[resolved.agent_name]
    model = agent_snapshot.model
    model_spec = _full_model_spec(agent_snapshot)
    provider = agent_snapshot.provider
    model_context_window = _model_context_window(model_spec, model)

    for message in resolved.history:
        turn = _turn_usage(message)
        if model is None:
            model = turn.model if turn is not None else None
        if model_spec is None:
            model_spec = turn.model if turn is not None else None
        if provider is None:
            provider = turn.provider.value if turn is not None else None
        if model_context_window is None:
            model_context_window = _model_context_window(model_spec, model)
        if (
            model is not None
            and model_spec is not None
            and provider is not None
            and model_context_window is not None
        ):
            break

    model_spec = _service_tier_model_spec(model_spec or model, agent_snapshot)

    return _TraceMeta(
        model=model,
        model_spec=model_spec,
        provider=provider,
        model_context_window=model_context_window,
    )


def _token_usage_from_summary(summary: UsageSummary) -> dict[str, object] | None:
    token_usage: dict[str, object] = {}

    if summary.prompt.total is not None:
        token_usage["input_tokens"] = summary.prompt.total
    if summary.prompt.cache_read is not None:
        token_usage["cached_input_tokens"] = summary.prompt.cache_read
    if summary.completion.total is not None:
        token_usage["output_tokens"] = summary.completion.total
    if summary.completion.reasoning is not None:
        token_usage["reasoning_output_tokens"] = summary.completion.reasoning
    if summary.total is not None:
        token_usage["total_tokens"] = summary.total

    if not token_usage:
        return None

    return token_usage


def _token_count_payload(
    message: PromptMessageExtended,
    *,
    model_context_window: int | None,
    usage_accumulator: UsageAccumulator,
) -> dict[str, object] | None:
    report = message_usage_report(message)
    if report is None:
        return None
    for attempt in report.provider_attempts:
        usage_accumulator.add_turn(attempt)

    last_token_usage = _token_usage_from_summary(report.consumed)
    if last_token_usage is None:
        return None

    total_token_usage = _token_usage_from_summary(usage_accumulator.summary)
    if total_token_usage is None:
        total_token_usage = dict(last_token_usage)

    info: dict[str, object] = {
        "total_token_usage": total_token_usage,
        "last_token_usage": last_token_usage,
    }
    if model_context_window is not None:
        info["model_context_window"] = model_context_window

    return {
        "type": "token_count",
        "info": info,
    }


def _function_call_output_items(
    message: PromptMessageExtended,
    sanitization: TextSanitizer | None = None,
) -> list[dict[str, object]]:
    if message.tool_results is None:
        return []

    items: list[dict[str, object]] = []
    for call_id, result in message.tool_results.items():
        items.append(
            {
                "type": "function_call_output",
                "call_id": call_id,
                "output": _tool_result_output(result, sanitization=sanitization),
                "status": _tool_result_status(result),
            }
        )
    return items


def _session_cwd(resolved: ResolvedSessionExport) -> str:
    cwd = resolved.snapshot.continuation.cwd
    return cwd if isinstance(cwd, str) and cwd else "."


def _session_meta_payload(
    resolved: ResolvedSessionExport,
    meta: _TraceMeta,
    sanitization: TextSanitizer | None = None,
) -> dict[str, object]:
    agent_snapshot = resolved.snapshot.continuation.agents[resolved.agent_name]
    payload: dict[str, object] = {
        "id": resolved.session_id,
        "timestamp": utc_timestamp_millis(resolved.snapshot.created_at),
        "cwd": _session_cwd(resolved),
        "originator": "fast-agent",
        "cli_version": resolve_package_version(),
        "source": "cli",
    }
    if meta.provider is not None:
        payload["model_provider"] = meta.provider
    if meta.model_spec is not None:
        payload["model_spec"] = meta.model_spec
    if resolved.snapshot.continuation.git is not None:
        payload["git"] = resolved.snapshot.continuation.git.model_dump(
            mode="json",
            exclude_none=True,
        )
    if agent_snapshot.resolved_prompt:
        payload["base_instructions"] = {
            "text": sanitize_text_with(sanitization, agent_snapshot.resolved_prompt)
        }
    return payload


def _turn_context_payload(
    resolved: ResolvedSessionExport,
    *,
    turn_id: str,
    meta: _TraceMeta,
    turn_timestamp: datetime | None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "turn_id": turn_id,
        "cwd": _session_cwd(resolved),
        "timezone": "UTC",
        "summary": "auto",
    }
    if turn_timestamp is not None:
        payload["current_date"] = normalize_utc(turn_timestamp).date().isoformat()
    if meta.model is not None:
        payload["model"] = meta.model
    if meta.model_spec is not None:
        payload["model_spec"] = meta.model_spec
    return payload


def _turn_started_payload(
    turn_id: str,
    *,
    model_context_window: int | None,
    started_at: datetime | None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "type": "task_started",
        "turn_id": turn_id,
        "collaboration_mode_kind": "default",
    }
    started_at_timestamp = unix_timestamp_or_none(started_at)
    if started_at_timestamp is not None:
        payload["started_at"] = started_at_timestamp
    if model_context_window is not None:
        payload["model_context_window"] = model_context_window
    return payload


def _user_event_payload(
    message: PromptMessageExtended,
    sanitization: TextSanitizer | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "type": "user_message",
        "message": sanitize_text_with(sanitization, "\n".join(text_block_strings(message.content))),
        "local_images": [],
        "text_elements": [],
    }
    images = _user_images(message.content)
    if images:
        payload["images"] = images
    return payload


def _turn_complete_payload(
    turn_id: str,
    last_agent_message: str | None,
    *,
    completed_at: datetime | None = None,
    duration_ms: int | None = None,
    time_to_first_token_ms: int | None = None,
    sanitization: TextSanitizer | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "type": "task_complete",
        "turn_id": turn_id,
        "last_agent_message": (
            None
            if last_agent_message is None
            else sanitize_text_with(sanitization, last_agent_message)
        ),
    }
    completed_at_timestamp = unix_timestamp_or_none(completed_at)
    if completed_at_timestamp is not None:
        payload["completed_at"] = completed_at_timestamp
    if duration_ms is not None:
        payload["duration_ms"] = duration_ms
    if time_to_first_token_ms is not None:
        payload["time_to_first_token_ms"] = time_to_first_token_ms
    return payload


def _response_items(
    message: PromptMessageExtended,
    sanitization: TextSanitizer | None = None,
) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []

    if message.role == "user":
        user_item = _user_message_item(message, sanitization=sanitization)
        if user_item is not None:
            items.append(user_item)
        items.extend(_function_call_output_items(message, sanitization=sanitization))
        return items

    reasoning_item = _reasoning_item(message, sanitization=sanitization)
    if reasoning_item is not None:
        items.append(reasoning_item)

    items.extend(_server_tool_response_items(message, sanitization=sanitization))

    raw_assistant_items = _raw_assistant_message_items(message, sanitization=sanitization)
    if raw_assistant_items:
        items.extend(raw_assistant_items)
    else:
        assistant_item = _assistant_message_item(message, sanitization=sanitization)
        if assistant_item is not None:
            items.append(assistant_item)

    items.extend(_function_call_items(message, sanitization=sanitization))
    return items


def _message_time_to_first_token_ms(message: PromptMessageExtended) -> int | None:
    timing_payload = first_json_channel_object(message, FAST_AGENT_TIMING)
    for key in (
        "ttft_ms",
        "time_to_first_token_ms",
        "first_token_ms",
        "first_token_latency_ms",
        "time_to_response_ms",
    ):
        value = milliseconds_field(timing_payload, key)
        if value is not None:
            return value
    return None


@dataclass(slots=True)
class _TurnState:
    turn_id: str
    started_at: datetime | None = None
    completed_at: datetime | None = None
    llm_duration_ms: int = 0
    time_to_first_token_ms: int | None = None
    last_agent_message: str | None = None

    def observe_assistant_message(
        self,
        message: PromptMessageExtended,
        message_timestamp: datetime | None,
    ) -> None:
        if message_timestamp is not None:
            self.completed_at = message_timestamp

        timing_payload = first_json_channel_object(message, FAST_AGENT_TIMING)
        duration_ms = milliseconds_field(timing_payload, "duration_ms")
        if duration_ms is not None:
            self.llm_duration_ms += duration_ms

        if self.time_to_first_token_ms is None:
            self.time_to_first_token_ms = _message_time_to_first_token_ms(message)

    def duration_ms(self) -> int | None:
        turn_duration_ms = elapsed_ms(self.started_at, self.completed_at)
        if turn_duration_ms is not None:
            return turn_duration_ms
        return self.llm_duration_ms if self.llm_duration_ms > 0 else None


def _initial_session_records(
    resolved: ResolvedSessionExport,
    meta: _TraceMeta,
    sanitization: TextSanitizer | None,
) -> list[dict[str, object]]:
    records = [
        _record(
            "session_meta",
            _session_meta_payload(resolved, meta, sanitization=sanitization),
            timestamp=resolved.snapshot.created_at,
        )
    ]
    agent_snapshot = resolved.snapshot.continuation.agents[resolved.agent_name]
    if agent_snapshot.resolved_prompt:
        records.append(
            _record(
                "response_item",
                _developer_message_item(
                    agent_snapshot.resolved_prompt,
                    sanitization=sanitization,
                ),
            )
        )
    return records


def _start_turn_records(
    resolved: ResolvedSessionExport,
    meta: _TraceMeta,
    turn: _TurnState,
    user_message: PromptMessageExtended | None,
    sanitization: TextSanitizer | None,
) -> list[dict[str, object]]:
    records = [
        _record(
            "event_msg",
            _turn_started_payload(
                turn.turn_id,
                model_context_window=meta.model_context_window,
                started_at=turn.started_at,
            ),
            timestamp=turn.started_at,
        )
    ]
    if user_message is not None:
        records.append(
            _record(
                "event_msg",
                _user_event_payload(user_message, sanitization=sanitization),
                timestamp=turn.started_at,
            )
        )
    records.append(
        _record(
            "turn_context",
            _turn_context_payload(
                resolved,
                turn_id=turn.turn_id,
                meta=meta,
                turn_timestamp=turn.started_at,
            ),
        )
    )
    return records


def _finish_turn_record(
    turn: _TurnState,
    sanitization: TextSanitizer | None,
) -> dict[str, object]:
    completed_at = turn.completed_at
    return _record(
        "event_msg",
        _turn_complete_payload(
            turn.turn_id,
            turn.last_agent_message,
            completed_at=completed_at,
            duration_ms=turn.duration_ms(),
            time_to_first_token_ms=turn.time_to_first_token_ms,
            sanitization=sanitization,
        ),
        timestamp=completed_at,
    )


def _observe_turn_message(
    turn: _TurnState,
    message: PromptMessageExtended,
    message_timestamp: datetime | None,
) -> None:
    if message.role != "assistant":
        return
    turn.observe_assistant_message(message, message_timestamp)
    texts = text_block_strings(message.content)
    if texts:
        turn.last_agent_message = texts[-1]


def _message_records(
    message: PromptMessageExtended,
    message_timestamp: datetime | None,
    meta: _TraceMeta,
    sanitization: TextSanitizer | None,
    usage_accumulator: UsageAccumulator,
) -> list[dict[str, object]]:
    records = [
        _record(
            "response_item",
            item,
            timestamp=message_timestamp,
        )
        for item in _response_items(message, sanitization=sanitization)
    ]
    if message.role != "assistant":
        return records

    token_count = _token_count_payload(
        message,
        model_context_window=meta.model_context_window,
        usage_accumulator=usage_accumulator,
    )
    if token_count is not None:
        records.append(
            _record(
                "event_msg",
                token_count,
                timestamp=message_timestamp,
            )
        )
    return records


_PRIVACY_FILTER_LIMITATIONS = [
    "file_paths_not_redacted",
    "directory_names_not_redacted",
    "filenames_not_redacted",
    "resource_urls_not_redacted",
    "binary_payloads_not_redacted",
    "images_audio_not_redacted",
]


def _privacy_filter_metadata(summary: RedactionSummary) -> dict[str, object]:
    redactions: dict[str, object] = {
        "total": summary.total,
        "by_label": summary.by_label,
    }
    if summary.elapsed is not None:
        redactions["elapsed_seconds"] = round(summary.elapsed.total_seconds(), 3)
    metadata: dict[str, object] = {
        "applied": True,
        "mode": "content-only",
        "redactions": redactions,
        "limitations": list(_PRIVACY_FILTER_LIMITATIONS),
    }
    if summary.model is not None:
        metadata["backend"] = summary.model.backend
        model: dict[str, object] = {}
        if summary.model.repo_id is not None:
            model["repo_id"] = summary.model.repo_id
        if summary.model.revision is not None:
            model["revision"] = summary.model.revision
        if summary.model.variant is not None:
            model["variant"] = summary.model.variant
        if model:
            metadata["model"] = model
    return metadata


def _add_privacy_filter_metadata(
    records: list[dict[str, object]],
    summary: RedactionSummary,
) -> None:
    if not records:
        return
    payload = records[0].get("payload")
    if isinstance(payload, dict):
        payload_map = cast("dict[str, object]", payload)
        payload_map["privacy_filter"] = _privacy_filter_metadata(summary)


def _turn_timestamps(resolved: ResolvedSessionExport) -> list[datetime | None]:
    turn_timestamps: list[datetime | None] = []
    for message, message_timestamp in zip(
        resolved.history, resolved.message_timestamps, strict=True
    ):
        if is_user_prompt(message) or not turn_timestamps:
            turn_timestamps.append(message_timestamp)
            continue
        if turn_timestamps[-1] is None and message_timestamp is not None:
            turn_timestamps[-1] = message_timestamp
    return turn_timestamps


class CodexTraceWriter:
    """Write a resolved session export as native Codex rollout JSONL."""

    def __init__(
        self,
        sanitizer: TraceSanitizer | None = None,
        *,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        self._sanitizer = sanitizer
        self._progress_callback = progress_callback

    def write(self, resolved: ResolvedSessionExport, output_path: Path) -> ExportResult:
        sanitization = None
        if self._sanitizer is not None:
            plan = TraceSanitizationPlan()
            self._records(resolved, sanitization=plan)
            sanitization = TraceSanitization(
                self._sanitizer,
                total_texts=plan.unique_text_count,
                total_characters=plan.total_characters,
                progress_callback=self._progress_callback,
            )
        records = list(self._records(resolved, sanitization=sanitization))
        redaction = sanitization.summary() if sanitization is not None else None
        if redaction is not None:
            _add_privacy_filter_metadata(records, redaction)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False))
                handle.write("\n")
        return ExportResult(
            session_id=resolved.session_id,
            agent_name=resolved.agent_name,
            format="codex",
            output_path=output_path,
            record_count=len(records),
            redaction=redaction,
        )

    def _records(
        self,
        resolved: ResolvedSessionExport,
        *,
        sanitization: TextSanitizer | None = None,
    ) -> list[dict[str, object]]:
        meta = _trace_meta(resolved)
        turn_timestamps = _turn_timestamps(resolved)
        records = _initial_session_records(resolved, meta, sanitization)

        turn_counter = 0
        current_turn: _TurnState | None = None

        def start_turn(user_message: PromptMessageExtended | None) -> None:
            nonlocal turn_counter, current_turn
            turn_timestamp = (
                turn_timestamps[turn_counter] if turn_counter < len(turn_timestamps) else None
            )
            turn_counter += 1
            current_turn = _TurnState(
                turn_id=f"turn-{turn_counter}",
                started_at=turn_timestamp,
            )
            records.extend(
                _start_turn_records(
                    resolved,
                    meta,
                    current_turn,
                    user_message,
                    sanitization,
                )
            )

        def finish_turn() -> None:
            nonlocal current_turn
            if current_turn is None:
                return
            records.append(_finish_turn_record(current_turn, sanitization))
            current_turn = None

        usage_accumulator = UsageAccumulator()
        for message, message_timestamp in zip(
            resolved.history, resolved.message_timestamps, strict=True
        ):
            if is_user_prompt(message):
                finish_turn()
                start_turn(message)
            elif current_turn is None:
                start_turn(None)

            if current_turn is not None:
                _observe_turn_message(current_turn, message, message_timestamp)
            records.extend(
                _message_records(
                    message,
                    message_timestamp,
                    meta,
                    sanitization,
                    usage_accumulator,
                )
            )

        finish_turn()
        return records
