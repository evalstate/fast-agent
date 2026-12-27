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
from email.message import Message
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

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
from fast_agent.llm.provider.tls_errors import PROVIDER_TLS_REMEDIATION, ProviderTLSError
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

    from mcp_types import CallToolResult, ContentBlock

    from fast_agent.llm.usage_tracking import InferenceTiming, TurnUsage
    from fast_agent.trace.occurrences import MediaBindings
    from fast_agent.trace.staging import StagedMedia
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


def staged_media(block: ContentBlock, staging: StagedMedia) -> dict[str, object] | None:
    """Offer only registered, prepared attachments to the journal's blob store.

    Called after the batch exclusion check. Never read the original URI or
    mutate the sidecar: transform descriptors may share its source object.
    """
    observation = staging.lookup(block)
    if observation is None:
        return media_observation(block)
    source = observation.get("source")
    if not isinstance(source, dict):
        return observation
    if isinstance(block, ImageContent):
        encoded = block.data
    elif isinstance(block, EmbeddedResource) and not isinstance(
        block.resource, TextResourceContents
    ):
        encoded = block.resource.blob
    else:
        return observation
    return {
        **observation,
        "retention": "inline",
        "source": {**source, "uri": base64_data_url(source["media_type"], encoded)},
    }


def media_observation(block: object) -> dict[str, object] | None:
    """Describe a media occurrence without serializing its URI, name, or contents."""
    source = None
    if isinstance(block, ResourceLink):
        fields: dict[str, object] = {"source_kind": "url"}
        media_type = normalize_media_type(block.mime_type) if block.mime_type else None
        if block.size is not None and block.size >= 0:
            fields["size_bytes"] = block.size
    else:
        fields = {"source_kind": "inline"}
        if isinstance(block, (ImageContent, AudioContent)):
            media_type = normalize_media_type(block.mime_type)
            source = _binary_source(media_type, block.data, expected_family=block.type)
        elif isinstance(block, EmbeddedResource):
            resource = block.resource
            if isinstance(resource, TextResourceContents):
                media_type = normalize_media_type(resource.mime_type or "text/plain")
                if media_type is not None:
                    try:
                        source = _media_source(media_type, resource.text.encode())
                    except UnicodeEncodeError:
                        pass
            else:
                mime = resource.mime_type
                media_type = normalize_media_type(
                    mime if mime is not None else "application/octet-stream"
                )
                source = _binary_source(media_type, resource.blob)
        else:
            return None

    if media_type is not None:
        fields["mime_type"] = media_type
    if source is not None:
        fields.update(
            source=source,
            retention="digest_only",
            sha256=source["digest"].removeprefix("urn:sha256:"),
            size_bytes=source["size_bytes"],
        )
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


type _ActionMediaOrigin = Literal["mcp", "local_tool"]
type _MediaOrigin = Literal["user", "model"] | _ActionMediaOrigin


def normalize_media_type(mime: str) -> str | None:
    """Validate the base media type; do not expose arbitrary MIME parameters."""
    if re.search(r"[\x00-\x08\x0a-\x1f\x7f]", mime):
        return None
    base = mime.partition(";")[0].strip(" \t")
    return base.lower() if _MIME_TYPE.fullmatch(base) else None


def describe_media_bytes(mime: str, raw: bytes) -> dict[str, Any] | None:
    """Build a source descriptor over the exact supplied bytes, with no URI."""
    if (normalized := normalize_media_type(mime)) is None:
        return None
    return _media_source(normalized, raw)


def _media_source(media_type: str, raw: bytes) -> dict[str, Any]:
    return {
        "media_type": media_type,
        "digest": f"urn:sha256:{hashlib.sha256(raw).hexdigest()}",
        "size_bytes": len(raw),
    }


def _audio_parameters(mime: str) -> dict[str, int]:
    header = Message()
    header["content-type"] = mime
    try:
        fields = header.get_params(failobj=[])
    except (TypeError, ValueError):
        # Broken RFC 2231 continuations do not make the bytes unavailable.
        return {}
    parameters: dict[str, int] = {}
    for key, value in fields:
        name = key.lower()
        if (
            name in {"rate", "channels"}
            and isinstance(value, str)
            and re.fullmatch(r"[0-9]{1,6}", value)
            and (number := int(value))
        ):
            parameters.setdefault(name, number)
    return parameters


def _binary_source(
    media_type: str | None, encoded: str, *, expected_family: str | None = None
) -> dict[str, Any] | None:
    if media_type is None or (
        expected_family is not None and not media_type.startswith(f"{expected_family}/")
    ):
        return None
    try:
        raw = base64.b64decode(encoded, validate=True)
    except ValueError:
        return None
    # b64decode's strict mode can still accept redundant padding and nonzero
    # pad bits on supported Python versions. Only the final quantum needs
    # re-encoding to check canonical padding.
    tail = len(raw) % 3
    if len(encoded) != ((len(raw) + 2) // 3) * 4 or (
        tail and not encoded.endswith(base64.b64encode(raw[-tail:]).decode("ascii"))
    ):
        return None

    return _media_source(media_type, raw)


def _binary_part(
    mime: str,
    encoded: str,
    *,
    origin: _MediaOrigin | None,
    expected_family: str | None = None,
) -> dict[str, Any] | None:
    source = _binary_source(normalize_media_type(mime), encoded, expected_family=expected_family)
    if source is None:
        return None
    media_type = source["media_type"]
    family = media_type.partition("/")[0]
    audio_parameters = _audio_parameters(mime) if family == "audio" and ";" in mime else None
    if origin is not None:
        source["uri"] = base64_data_url(media_type, encoded)
    return {
        "type": family if family in {"image", "audio", "video"} else "document",
        "source": source,
        "extensions": _extensions(
            media_version=1,
            occurrence_id=uuid4().hex if origin is not None else None,
            origin=origin,
            retention="inline" if origin is not None else "digest_only",
            audio_parameters=audio_parameters or None,
        ),
    }


def observation_content_parts(blocks: Iterable[object]) -> list[dict[str, Any]]:
    """Snapshot visible content without retaining binary bytes, URLs, or occurrence IDs."""
    return _project_content(blocks, origin=None)[0]


type _Fields = dict[str, Any]


def _project_content(
    blocks: Iterable[object], *, origin: _MediaOrigin | None
) -> tuple[list[_Fields], list[_Fields], list[tuple[int, _Fields]]]:
    parts: list[_Fields] = []
    indexed_media: list[tuple[int, _Fields]] = []
    withheld = malformed = 0
    for index, block in enumerate(blocks):
        if isinstance(block, TextContent):
            parts.append({"type": "text", "text": block.text})
            continue

        if isinstance(block, (ImageContent, AudioContent)):
            part = _binary_part(
                block.mime_type, block.data, origin=origin, expected_family=block.type
            )
        elif isinstance(block, EmbeddedResource):
            resource = block.resource
            if isinstance(resource, TextResourceContents):
                parts.append({"type": "text", "text": resource.text})
                continue
            mime = (
                resource.mime_type if resource.mime_type is not None else "application/octet-stream"
            )
            part = _binary_part(mime, resource.blob, origin=origin)
        elif isinstance(block, ResourceLink):
            withheld += 1
            continue
        else:
            continue

        if part is None:
            malformed += 1
        else:
            parts.append(part)
            indexed_media.append((index, part))

    redactions = []
    if withheld:
        redactions.append(_policy_omission(withheld))
    if malformed:
        redactions.append(
            {
                "strategy": "omitted",
                "reason": "other",
                "code": "malformed_media",
                "count": malformed,
            }
        )
    return parts, redactions, indexed_media


def _owner_content(
    owner: CallToolResult | PromptMessageExtended,
    origin: _MediaOrigin | None,
    media: MediaBindings | None,
) -> tuple[list[_Fields], list[_Fields]]:
    parts, redactions, indexed_media = _project_content(owner.content, origin=origin)
    if media is not None:
        media.bind(owner, indexed_media)
    return parts, redactions


def _policy_omission(count: int | None = None) -> dict[str, Any]:
    return compact_dict({"strategy": "omitted", "reason": "policy", "count": count})


def user_step(
    message: PromptMessageExtended | str, *, media: MediaBindings | None = None
) -> dict[str, Any]:
    """A newly delivered user input, never history, tool results or channels."""
    if isinstance(message, str):
        return {"source": "user", "content": [{"type": "text", "text": message}]}
    parts, redactions = _owner_content(message, "user", media)
    step: dict[str, Any] = {"source": "user", "content": parts}
    if redactions:
        step["modified_fields"] = {"content": {"redactions": redactions}}
    return step


def action_result(
    result: CallToolResult,
    *,
    exclude_tool_errors: bool = False,
    origin: _ActionMediaOrigin = "mcp",
    media: MediaBindings | None = None,
) -> dict[str, Any]:
    """Map returned tool content, never a caught exception or the result envelope."""
    return _project_action_result(
        result, exclude_tool_errors=exclude_tool_errors, origin=origin, media=media
    )


def observation_action_result(
    result: CallToolResult, *, exclude_tool_errors: bool = False
) -> dict[str, Any]:
    """Describe a tool result snapshot without archiving media or reintroducing occurrences."""
    return _project_action_result(result, exclude_tool_errors=exclude_tool_errors, origin=None)


def _project_action_result(
    result: CallToolResult,
    *,
    exclude_tool_errors: bool,
    origin: _ActionMediaOrigin | None,
    media: MediaBindings | None = None,
) -> dict[str, Any]:
    patch: dict[str, Any] = {"errored": bool(result.is_error)}
    if result.is_error:
        patch["error"] = {"code": "tool_error"}
        if exclude_tool_errors:
            if result.content or result.structured_content is not None:
                patch["modified_fields"] = {"output": {"redactions": [_policy_omission()]}}
            return patch

    output, redactions = _owner_content(result, origin, media)
    if result.structured_content is not None:
        data = tool_json(result.structured_content)
        if data is not None:
            output.append(
                {"type": "data", "data": data if isinstance(data, dict) else {"value": data}}
            )
    patch["output"] = output
    if redactions:
        patch["modified_fields"] = {"output": {"redactions": redactions}}
    return patch


type RejectionReason = Literal["unavailable", "review"]


def action_rejection(
    call_id: str,
    reason: RejectionReason,
    result: CallToolResult,
    *,
    exclude_tool_errors: bool,
    media: MediaBindings | None = None,
) -> dict[str, Any]:
    """Project the model-facing rejection without rewriting the requested name or arguments."""
    patch = action_result(result, exclude_tool_errors=exclude_tool_errors, media=media)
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
    media: MediaBindings | None = None,
    live: bool = False,
    attempt_timing: InferenceTiming | None = None,
    request_duration_ms: float | None = None,
    turn: TurnUsage | None = None,
    partial: bool = False,
    failure: BaseException | None = None,
    repetition_guard: dict[str, object] | None = None,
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
    if isinstance(failure, ProviderTLSError):
        tls_category = failure.category
    elif failed and failure is None:
        provider_error = last_json_channel_object(message, FAST_AGENT_PROVIDER_ERROR)
        tls_category = provider_error.get("category") if provider_error else None
    else:
        tls_category = None
    remediation = (
        PROVIDER_TLS_REMEDIATION.get(tls_category) if isinstance(tls_category, str) else None
    )
    idle = isinstance(failure, StreamIdleTimeoutError)
    if isinstance(tls_category, str) and remediation is not None:
        reason = LlmStopReason.ERROR
        error_code = tls_category
    elif isinstance(failure, TimeoutError):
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
    discarded = bool(repetition_guard and repetition_guard.get("discarded"))
    if failed or discarded:
        # Count suppressed content without projecting it. A transport failure may
        # have only the empty assistant placeholder, not an actual response.
        omitted = sum(
            not isinstance(block, TextContent) or bool(block.text) for block in message.content
        )
        omitted += sum(bool(text) for text in thoughts) + len(message.tool_calls or {})
        thoughts, parts = [], []
        redactions = (
            [_policy_omission()]
            if discarded or isinstance(failure, RepetitionDetected)
            else [_policy_omission(omitted)]
            if omitted
            else []
        )
    else:
        parts, redactions = _owner_content(message, "model", media)
    content: list[dict[str, Any]] = []
    for text in thoughts:
        reasoning: dict[str, Any] = {"text": text}
        if turn and turn.usage_schema == UsageSchema.OPENAI_RESPONSES:
            reasoning["summarized"] = True
        content.append({"type": "reasoning", "reasoning": reasoning})
    content.extend(parts)

    actions = []
    calls = {} if failed or discarded else message.tool_calls or {}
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
            "modified_fields": ({"content": {"redactions": redactions}} if redactions else None),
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
                repetition_guard=repetition_guard,
                empty_response=True if not content and not failed and not discarded else None,
                error_content_omitted=True if failed else None,
                remediation=remediation,
                # The normalized message separates these channels; it cannot
                # establish their original interleaving.
                order_inferred=True if order_inferred else None,
            ),
        }
    )
