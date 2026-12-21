"""Project accepted fast-agent messages into ATIF v2 event payloads, not envelopes.

Only public content, tool inputs/outputs and explicitly selected metadata cross
this boundary. In particular, replay channels are not a source of content.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import math
import re
from typing import TYPE_CHECKING, Any, Literal

from mcp_types import (
    AudioContent,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
)

from fast_agent.constants import (
    FAST_AGENT_ERROR_CHANNEL,
    FAST_AGENT_PROVIDER_ERROR,
    FAST_AGENT_RETRY,
    REASONING,
)
from fast_agent.llm.provider.streaming_timeouts import StreamIdleTimeoutError
from fast_agent.llm.repetition import RepetitionDetected
from fast_agent.llm.usage_tracking import UsageSchema
from fast_agent.session.trace_export_common import (
    base64_data_url,
    channel_texts,
    compact_dict,
    last_json_channel_object,
    message_usage_report,
)
from fast_agent.types import LlmStopReason

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mcp_types import CallToolResult

    from fast_agent.llm.usage_tracking import InferenceTiming, TurnUsage
    from fast_agent.types import PromptMessageExtended


_STOP_REASON = {
    LlmStopReason.END_TURN: "completed",
    LlmStopReason.STOP_SEQUENCE: "completed",
    LlmStopReason.TOOL_USE: "tools",
    LlmStopReason.MAX_TOKENS: "max_tokens",
    LlmStopReason.TIMEOUT: "timed_out",
    LlmStopReason.SAFETY: "refused",
    LlmStopReason.ERROR: "errored",
    LlmStopReason.MAX_ITERATIONS: "max_iterations",
}

_SECRET_KEY = re.compile(
    r"authorization|cookie|password|secret|api[-_]?key|private[-_]?key|"
    r"access[-_]?token|refresh[-_]?token|^token$|^auth$",
    re.IGNORECASE,
)

_MIME_TYPE = re.compile(
    r"(?:application|audio|font|haptics|image|message|model|multipart|text|video)"
    r"/[a-z0-9][a-z0-9!#$&^_.+-]{0,126}",
    re.IGNORECASE | re.ASCII,
)


def media_observation(block: object) -> dict[str, object] | None:
    """Describe a media occurrence without serializing its URI, name, or contents."""
    if isinstance(block, ResourceLink):
        fields: dict[str, object] = {"source_kind": "url"}
        mime = block.mime_type
        if block.size is not None and block.size >= 0:
            fields["size_bytes"] = block.size
    else:
        fields = {"source_kind": "inline"}
        try:
            if isinstance(block, (ImageContent, AudioContent)):
                mime = block.mime_type
                raw = base64.b64decode(block.data, validate=True)
            elif isinstance(block, EmbeddedResource):
                resource = block.resource
                if isinstance(resource, TextResourceContents):
                    mime = resource.mime_type or "text/plain"
                    raw = resource.text.encode()
                else:
                    mime = resource.mime_type or "application/octet-stream"
                    raw = base64.b64decode(resource.blob, validate=True)
            else:
                return None
        except ValueError:
            # Malformed media is still an occurrence, but has no decoded digest or size.
            pass
        else:
            fields.update(sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw))
    if mime and _MIME_TYPE.fullmatch(mime):
        fields["mime_type"] = mime
    return fields


def _extensions(**fields: object) -> dict[str, Any]:
    return {"ai.fast-agent": {"version": 1, **compact_dict(fields)}}


def tool_json(value: object) -> object:
    """Copy JSON tool data without serializing arbitrary objects or auth fields."""
    if isinstance(value, dict):
        return {
            key: "[redacted]" if _SECRET_KEY.search(key) else tool_json(item)
            for key, item in value.items()
            if isinstance(key, str)
        }
    if isinstance(value, list):
        return [tool_json(item) for item in value]
    if isinstance(value, (str, int)) or (isinstance(value, float) and math.isfinite(value)):
        return value
    return None


def content_parts(blocks: Iterable[object]) -> list[dict[str, Any]]:
    """Preserve MCP block order without forwarding metadata or resource URLs."""
    return _project_content(blocks)[0]


def _project_content(blocks: Iterable[object]) -> tuple[list[dict[str, Any]], int]:
    parts: list[dict[str, Any]] = []
    omitted = 0
    for block in blocks:
        if isinstance(block, TextContent):
            parts.append({"type": "text", "text": block.text})
        elif isinstance(block, (ImageContent, AudioContent)):
            mime = block.mime_type
            if mime.lower().startswith(f"{block.type}/"):
                parts.append(
                    {
                        "type": block.type,
                        "source": {"media_type": mime, "uri": base64_data_url(mime, block.data)},
                    }
                )
            else:
                omitted += 1
        elif isinstance(block, EmbeddedResource):
            resource = block.resource
            if isinstance(resource, TextResourceContents):
                parts.append({"type": "text", "text": resource.text})
            else:
                mime = resource.mime_type or "application/octet-stream"
                parts.append(
                    {
                        "type": "document",
                        "source": {"media_type": mime, "uri": base64_data_url(mime, resource.blob)},
                    }
                )
        elif isinstance(block, ResourceLink):
            omitted += 1
    return parts, omitted


def _omissions(key: str, count: int | None = None) -> dict[str, Any]:
    redaction = compact_dict({"strategy": "omitted", "reason": "policy", "count": count})
    return {key: {"redactions": [redaction]}}


def user_step(message: PromptMessageExtended | str) -> dict[str, Any]:
    """A newly delivered user input, never history, tool results or channels."""
    if isinstance(message, str):
        return {"source": "user", "content": [{"type": "text", "text": message}]}
    parts, omitted = _project_content(message.content)
    step: dict[str, Any] = {"source": "user", "content": parts}
    if omitted:
        step["modified_fields"] = _omissions("content", omitted)
    return step


def action_result(result: CallToolResult, *, exclude_tool_errors: bool = False) -> dict[str, Any]:
    """Map returned tool content, never a caught exception or the result envelope."""
    patch: dict[str, Any] = {"errored": bool(result.is_error)}
    if result.is_error:
        patch["error"] = {"code": "tool_error"}
        if exclude_tool_errors:
            if result.content or result.structured_content is not None:
                patch["modified_fields"] = _omissions("output")
            return patch

    output, omitted = _project_content(result.content)
    if result.structured_content is not None:
        data = tool_json(result.structured_content)
        if data is not None:
            output.append(
                {"type": "data", "data": data if isinstance(data, dict) else {"value": data}}
            )
    patch["output"] = output
    if omitted:
        patch["modified_fields"] = _omissions("output", omitted)
    return patch


type RejectionReason = Literal["unavailable", "review"]


def action_rejection(
    call_id: str,
    reason: RejectionReason,
    result: CallToolResult,
    *,
    exclude_tool_errors: bool,
) -> dict[str, Any]:
    """Project the model-facing rejection without rewriting the requested name or arguments."""
    patch = action_result(result, exclude_tool_errors=exclude_tool_errors)
    patch["error"] = {
        "code": "tool_unavailable" if reason == "unavailable" else "tool_review_denied"
    }
    patch["extensions"] = _extensions(
        provider_call_id=call_id, dispatch_status="rejected", reason=reason
    )
    return patch


def usage_status(turn: TurnUsage | None, *, partial: bool) -> str:
    if turn is None:
        return "unknown"
    if partial or turn.prompt.total is None or turn.completion.total is None:
        return "partial"
    return "reported"


def usage_metrics(turn: TurnUsage, *, partial: bool) -> dict[str, Any]:
    """The normalized totals already include cache and reasoning tokens."""
    prompt, completion = turn.prompt, turn.completion
    metrics: dict[str, Any] = compact_dict(
        {
            "input_tokens": prompt.total,
            "output_tokens": completion.total,
            "cost_usd": turn.cost_usd if not partial else None,
            "cost_source": "reported" if turn.cost_usd is not None and not partial else None,
        }
    )
    cache = compact_dict(
        {
            "cache_read_tokens": prompt.cache_read,
            "cache_write_tokens": prompt.cache_write,
        }
    )
    # ATIF requires known parent totals and disjoint cache buckets. Keep
    # conflicting observations out of native metrics without inventing totals.
    excluded: dict[str, Any] = {}
    if cache and (prompt.total is None or sum(cache.values()) > prompt.total):
        excluded["cache"] = {
            **cache,
            "reason": "missing_input" if prompt.total is None else "exceeds_input",
        }
    else:
        metrics.update(cache)
    if completion.reasoning is not None:
        if completion.total is None:
            excluded["reasoning"] = {
                "reasoning_tokens": completion.reasoning,
                "reason": "missing_output",
            }
        else:
            metrics["reasoning_tokens"] = completion.reasoning
    metrics["extensions"] = _extensions(
        usage_schema=turn.usage_schema.value,
        observed_cost_usd_lower_bound=turn.cost_usd if partial else None,
        upstream_provider=turn.upstream_provider,
        requested_service_tier=turn.requested_service_tier,
        service_tier=turn.service_tier,
        tool_use_prompt_tokens=prompt.tool_use,
        excluded_subsets=excluded or None,
    )
    return metrics


def progress_step(
    response_id: str, model: str | None, turn: TurnUsage | None, *, partial: bool
) -> dict[str, Any]:
    # R5 replaces non-null scalars but cannot retract a stale subset. Keep
    # cache/reasoning breakdowns in the replaceable extension until the end.
    snapshot = usage_metrics(turn, partial=partial) if turn else {}
    metrics: dict[str, Any] = {"response_id": response_id}
    for key in ("input_tokens", "output_tokens", "cost_usd", "cost_source"):
        if key in snapshot:
            metrics[key] = snapshot.pop(key)
    return compact_dict(
        {
            "source": "agent",
            "model": (
                {"name": turn.model, "provider": turn.provider.value}
                if turn
                else {"name": model}
                if model
                else None
            ),
            "metrics": metrics,
            "extensions": _extensions(
                in_progress=True,
                usage_status=usage_status(turn, partial=partial),
                receipt=snapshot or None,
            ),
        }
    )


def _transport_retries(message: PromptMessageExtended) -> int | None:
    payload = last_json_channel_object(message, FAST_AGENT_RETRY)
    retries = payload.get("retries") if payload else None
    if not isinstance(retries, list):
        return None
    # Empty completions have their own inference steps.
    return sum(
        1
        for retry in retries
        if isinstance(retry, dict) and retry.get("reason") in ("stream_idle", "provider_error")
    )


def is_error_response(message: PromptMessageExtended) -> bool:
    """A provider failure can put exception text in ordinary assistant content."""
    channels = message.channels or {}
    return (
        message.stop_reason in (LlmStopReason.ERROR, LlmStopReason.TIMEOUT, LlmStopReason.SAFETY)
        or FAST_AGENT_ERROR_CHANNEL in channels
        or FAST_AGENT_PROVIDER_ERROR in channels
    )


def agent_step(
    message: PromptMessageExtended,
    action_ids: dict[str, str],
    model: str | None,
    *,
    live: bool = False,
    attempt_timing: InferenceTiming | None = None,
    request_duration_ms: float | None = None,
    turn: TurnUsage | None = None,
    partial: bool = False,
    failure: BaseException | None = None,
) -> dict[str, Any]:
    """Live attempts own their usage; only standalone messages need history channels."""
    if not live:
        report = message_usage_report(message, require_last_payload_object=True)
        turn = report.final_attempt if report else None
        request_duration_ms = turn.timing.duration_ms if turn and turn.timing else None
    metrics = usage_metrics(turn, partial=partial) if turn else {}
    if attempt_timing is not None:
        metrics["duration_ms"] = attempt_timing.duration_ms
        if attempt_timing.ttft_ms is not None:
            metrics["time_to_first_token_ms"] = attempt_timing.ttft_ms
        timing = metrics.setdefault("extensions", _extensions())["ai.fast-agent"]
        timing["timing_scope"] = "attempt"
        if attempt_timing.time_to_response_ms is not None:
            timing["time_to_response_ms"] = attempt_timing.time_to_response_ms
    if not live and (retries := _transport_retries(message)) is not None:
        metrics["retry_count"] = retries
    model_info = compact_dict(
        {
            "name": turn.model if turn else model,
            "provider": turn.provider.value if turn else None,
            "reasoning_effort": turn.reasoning_effort if turn else None,
        }
    )

    reason = message.stop_reason
    failed = failure is not None or is_error_response(message)
    error_code = "model_error"
    idle = isinstance(failure, StreamIdleTimeoutError)
    if isinstance(failure, TimeoutError):
        reason = LlmStopReason.TIMEOUT
        error_code = "stream_idle" if idle else "timeout"
    elif isinstance(failure, asyncio.CancelledError):
        reason = LlmStopReason.CANCELLED
        error_code = "cancelled"
    elif isinstance(failure, RepetitionDetected):
        reason = LlmStopReason.ERROR
        error_code = "repetition"
    elif failure is not None:
        reason = LlmStopReason.ERROR
        error_code = (
            "request_too_large"
            if getattr(failure, "status_code", None) == 413
            else "provider_error"
        )
    thoughts = channel_texts(message, REASONING)
    if failed:
        # Count suppressed content without projecting it. A transport failure may
        # have only the empty assistant placeholder, not an actual response.
        omitted = sum(
            not isinstance(block, TextContent) or bool(block.text) for block in message.content
        )
        omitted += sum(bool(text) for text in thoughts) + len(message.tool_calls or {})
        thoughts, parts = [], []
    else:
        parts, omitted = _project_content(message.content)
    content: list[dict[str, Any]] = []
    for text in thoughts:
        reasoning: dict[str, Any] = {"text": text}
        if turn and turn.usage_schema == UsageSchema.OPENAI_RESPONSES:
            reasoning["summarized"] = True
        content.append({"type": "reasoning", "reasoning": reasoning})
    content.extend(parts)

    actions = []
    calls = {} if failed else message.tool_calls or {}
    order_inferred = sum(map(bool, (thoughts, parts, calls))) > 1
    for call_id, call in calls.items():
        uid = action_ids[call_id]
        actions.append(
            compact_dict(
                {
                    "action_id": uid,
                    "type": "tool",
                    "name": call.params.name,
                    "arguments": tool_json(call.params.arguments),
                    "extensions": _extensions(provider_call_id=call_id),
                }
            )
        )
        content.append({"type": "action", "action_id": uid})

    # A real empty return must not become a late metrics patch (ATIF R9) or
    # merge into the next inference (R7). Record the outcome, not synthetic text.
    stop = _STOP_REASON.get(reason, reason.value) if reason else "unknown"
    return compact_dict(
        {
            "source": "agent",
            "model": model_info or None,
            "content": content,
            "modified_fields": (
                _omissions("content")
                if isinstance(failure, RepetitionDetected)
                else _omissions("content", omitted)
                if omitted
                else None
            ),
            "actions": actions or None,
            "metrics": metrics or None,
            "stop_reason": stop,
            "error": {"code": error_code} if failed else None,
            "extensions": _extensions(
                stop_reason=reason.value if reason else None,
                phase=message.phase,
                request_duration_ms=request_duration_ms,
                stream_events_received=failure.events_received if idle else None,
                timeout_seconds=failure.timeout_seconds if idle else None,
                usage_status=usage_status(turn, partial=partial),
                empty_response=True if not content and not failed else None,
                error_content_omitted=True if failed else None,
                # The normalized message separates these channels; it cannot
                # establish their original interleaving.
                order_inferred=True if order_inferred else None,
            ),
        }
    )
