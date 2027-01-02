"""ATIF v1.8 writer for persisted Fast-Agent sessions."""

import json
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cache
from importlib.metadata import version
from pathlib import Path
from typing import Literal, TypedDict
from urllib.parse import parse_qs, urlparse

from mcp_types import AudioContent, CallToolResult, ContentBlock, ImageContent, TextContent
from pydantic import ValidationError

from fast_agent.constants import (
    FAST_AGENT_COMPACTION_CHANNEL,
    FAST_AGENT_PENDING_MEDIA_ATTACHMENTS,
    FAST_AGENT_PROCESS_POLL_FOLD,
    FAST_AGENT_PROVIDER_ERROR,
    FAST_AGENT_PTC_CALLS,
    FAST_AGENT_RETRY,
    FAST_AGENT_SHELL_PROCESS_METADATA,
    FAST_AGENT_SUBAGENT_RESULT_METADATA,
    FAST_AGENT_SYNTHETIC_FINAL_CHANNEL,
    FAST_AGENT_TIMING,
    FAST_AGENT_TOOL_MEDIA_MESSAGE,
    FAST_AGENT_TOOL_METADATA,
    FAST_AGENT_TOOL_TIMING,
    REASONING,
)
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.core.logging.logger import get_logger
from fast_agent.history.atif_reconstruction import (
    COMPACTION_BOUNDARY,
    COPIED_CONTEXT,
    has_context_step,
    is_export_marker,
    reconcile_transient,
    reconstruct_history,
)
from fast_agent.history.process_poll_fold_audit import (
    ArchivedContextRewrite,
    HistoryMessage,
    ProcessPollFoldAudit,
    expand_process_poll_folds,
)
from fast_agent.llm.compaction_support import CompactionStrategy
from fast_agent.llm.usage_tracking import UsageReport, UsageSummary
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import load_messages
from fast_agent.privacy.sanitizer import RedactionSummary, TraceSanitizer
from fast_agent.ptc.session_helpers import HELPERS_META, helper_trace
from fast_agent.ptc.vocabulary import PTC_VOCABULARY_META
from fast_agent.session.atif_models import (
    AtifAgent,
    AtifAudioSource,
    AtifContent,
    AtifContentPart,
    AtifFinalMetrics,
    AtifImageSource,
    AtifMetrics,
    AtifObservation,
    AtifObservationResult,
    AtifStep,
    AtifSubagentTrajectoryRef,
    AtifToolCall,
    AtifTrajectory,
    atif_audio_media_type,
    atif_image_media_type,
)
from fast_agent.session.atomic_io import atomic_write_bytes
from fast_agent.session.format import in_journal_store, is_journal
from fast_agent.session.snapshot import load_session_snapshot
from fast_agent.session.trace_export_common import (
    TraceSanitization,
    base64_data_url,
    channel_text,
    compact_dict,
    int_field,
    iso_timestamp_or_none,
    last_json_channel_object,
    message_usage_report,
    object_mapping,
    resolve_package_version,
)
from fast_agent.session.trace_export_models import ExportResult, ResolvedSessionExport
from fast_agent.session.trajectory import TrajectoryRecord
from fast_agent.tools.invocation_context import outer_tool_call_id


@dataclass(frozen=True, slots=True)
class AtifRunSource:
    """Provider-independent input used by both live and persisted exports."""

    session_id: str
    agent_name: str
    model_name: str | None
    provider: str | None
    history: list[PromptMessageExtended]
    message_timestamps: tuple[datetime | None, ...]
    parent_session_dir: Path | None = None
    child_trajectory_dir: Path | None = None
    tool_definitions: list[dict[str, object]] | None = None
    extra: dict[str, object] | None = None
    notes: str | None = None
    system_prompt: str | None = None
    reasoning_effort: str | None = None
    transient_child_trajectories: tuple[TrajectoryRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class _AuditMessage:
    message: PromptMessageExtended
    timestamp: datetime | None


@dataclass(frozen=True, slots=True)
class _ContextRewrite:
    timestamp: datetime | None
    summary: str
    fold: dict[str, object]
    removed_call_ids: tuple[str, ...]
    retained_call_ids: tuple[str, ...]


type _AuditHistoryItem = _AuditMessage | _ContextRewrite


@cache
def _package_version() -> str:
    return resolve_package_version(version)


def _usage_report(message: PromptMessageExtended) -> UsageReport | None:
    return message_usage_report(message, require_last_payload_object=True)


class ObservedAccounting(TypedDict):
    schema: Literal["fast-agent.accounting/v1"]
    scope: Literal["observed"]
    provider_usage_complete: bool
    observed_token_availability: dict[str, bool]


def _accounting(complete: bool, availability: dict[str, bool]) -> ObservedAccounting:
    return {
        "schema": "fast-agent.accounting/v1",
        "scope": "observed",
        "provider_usage_complete": complete,
        "observed_token_availability": availability,
    }


def _usage(message: PromptMessageExtended) -> AtifMetrics | None:
    report = _usage_report(message)
    if report is None:
        return None
    turn = report.final_attempt
    usage = report.consumed
    costs = [attempt.cost_usd for attempt in report.provider_attempts]
    cost_usd = (
        sum(cost for cost in costs if cost is not None)
        if all(cost is not None for cost in costs)
        else None
    )
    observed = {
        "prompt_tokens": _sum_known_optional_int(a.prompt.total for a in report.provider_attempts),
        "completion_tokens": _sum_known_optional_int(
            a.completion.total for a in report.provider_attempts
        ),
        "cached_tokens": _sum_known_optional_int(
            a.prompt.cache_read for a in report.provider_attempts
        ),
        "reasoning_tokens": _sum_known_optional_int(
            a.completion.reasoning for a in report.provider_attempts
        ),
        "tool_use_prompt_tokens": _sum_known_optional_int(
            a.prompt.tool_use for a in report.provider_attempts
        ),
        "cost_usd": _sum_known_optional_float(costs),
    }
    metric_extra = compact_dict(
        {
            **{f"observed_{key}_lower_bound": value for key, value in observed.items()},
            "provider": turn.provider.value,
            "upstream_provider": turn.upstream_provider,
            "usage_schema": turn.usage_schema.value,
            "model": turn.model,
            "cache_write_tokens": usage.prompt.cache_write,
            "reasoning_tokens": usage.completion.reasoning,
            "tool_use_prompt_tokens": usage.prompt.tool_use,
            "tool_calls": usage.tool_calls,
            "reasoning_effort": turn.reasoning_effort,
            "requested_service_tier": turn.requested_service_tier,
            "service_tier": turn.service_tier,
            "usage_provider_attempt_count": len(report.provider_attempts),
            "raw_usage": [attempt.raw_usage for attempt in report.provider_attempts],
        }
    )
    return AtifMetrics(
        prompt_tokens=usage.prompt.total,
        completion_tokens=usage.completion.total,
        cached_tokens=usage.prompt.cache_read,
        cost_usd=cost_usd,
        extra=metric_extra or None,
    )


def _tool_calls(message: PromptMessageExtended) -> list[AtifToolCall] | None:
    calls = []
    for call_id, request in (message.tool_calls or {}).items():
        arguments = request.params.arguments or {}
        calls.append(
            AtifToolCall(
                tool_call_id=call_id,
                function_name=request.params.name,
                arguments=arguments,
            )
        )
    return calls or None


def _reasoning_effort(model_name: str | None) -> str | None:
    if model_name is None:
        return None
    query = parse_qs(urlparse(model_name).query)
    for key in ("reasoning_effort", "reasoning"):
        values = query.get(key)
        if values:
            return values[-1]
    return None


def _atif_media_part(block: object) -> AtifContentPart | None:
    if isinstance(block, ImageContent):
        image_type = atif_image_media_type(block.mime_type)
        if image_type is None:
            return None
        return AtifContentPart(
            type="image",
            source=AtifImageSource(
                media_type=image_type,
                path=base64_data_url(image_type, block.data),
            ),
        )
    if isinstance(block, AudioContent):
        audio_type = atif_audio_media_type(block.mime_type)
        if audio_type is None:
            return None
        return AtifContentPart(
            type="audio",
            source=AtifAudioSource(
                media_type=audio_type,
                path=base64_data_url(audio_type, block.data),
            ),
        )
    return None


def _atif_content(blocks: Iterable[object]) -> AtifContent:
    # Keep plain text as a string, promoting it to ordered parts at the first media block.
    texts: list[str] = []
    parts: list[AtifContentPart] = []
    for block in blocks:
        if isinstance(block, TextContent):
            if parts:
                parts.append(AtifContentPart(type="text", text=block.text))
            else:
                texts.append(block.text)
        elif (media := _atif_media_part(block)) is not None:
            if not parts:
                parts.extend(AtifContentPart(type="text", text=text) for text in texts)
            parts.append(media)
    return parts or "\n".join(texts)


def _result_content(result: CallToolResult) -> AtifContent:
    return _atif_content(result.content)


@dataclass(slots=True)
class _PendingCall:
    # Once declarations overlap, no individual result can be attributed by ID.
    step: AtifStep | None
    outstanding: int = 1


def _attach_tool_results(
    pending: dict[str, _PendingCall],
    message: PromptMessageExtended,
) -> list[AtifObservationResult]:
    """Attach unambiguous results and return unattached evidence for the audit log."""
    unmatched: list[AtifObservationResult] = []
    for call_id, result in (message.tool_results or {}).items():
        call = pending.get(call_id)
        if call is not None:
            call.outstanding -= 1
            if not call.outstanding:
                del pending[call_id]
        if call is None or call.step is None:
            # ATIF permits a source_call_id only on the declaring step.
            unmatched.append(
                AtifObservationResult(
                    content=_result_content(result),
                    extra={
                        "unmatched_tool_call_id": call_id,
                        "reason": "no_pending_call" if call is None else "ambiguous_call",
                        "is_error": bool(result.is_error),
                    },
                )
            )
            continue
        step = call.step
        observation = AtifObservationResult(
            source_call_id=call_id,
            content=_result_content(result),
            extra=_tool_result_extra(message, call_id, result),
        )
        if step.observation is None:
            step.observation = AtifObservation(results=[observation])
        else:
            step.observation.results.append(observation)
    return unmatched


def _tool_result_extra(
    message: PromptMessageExtended,
    call_id: str,
    result: CallToolResult,
) -> dict[str, object]:
    extra: dict[str, object] = {"is_error": bool(result.is_error)}
    timing = (last_json_channel_object(message, FAST_AGENT_TOOL_TIMING) or {}).get(call_id)
    timing_mapping = object_mapping(timing)
    if timing_mapping is not None:
        for key in ("timing_ms", "transport_channel"):
            value = timing_mapping.get(key)
            if value is not None:
                extra[key] = value
    elif isinstance(timing, int | float) and not isinstance(timing, bool):
        extra["timing_ms"] = timing
    metadata = (last_json_channel_object(message, FAST_AGENT_TOOL_METADATA) or {}).get(call_id)
    if isinstance(metadata, dict):
        extra["tool_metadata"] = metadata
    vocabulary = (result.meta or {}).get(PTC_VOCABULARY_META)
    if isinstance(vocabulary, int):
        extra["ptc_vocabulary"] = vocabulary
    if helpers := helper_trace((result.meta or {}).get(HELPERS_META)):
        extra["ptc_helpers"] = helpers
    ptc_calls = (result.meta or {}).get(FAST_AGENT_PTC_CALLS)
    if isinstance(ptc_calls, list):
        extra["ptc_calls"] = ptc_calls
        extra["ptc_calls_schema"] = "fast-agent.ptc-calls/v1"
    subagent_metadata = (result.meta or {}).get(FAST_AGENT_SUBAGENT_RESULT_METADATA)
    if isinstance(subagent_metadata, dict):
        label = subagent_metadata.get("label")
        if isinstance(label, str):
            extra["subagent_label"] = label
    process_metadata = (
        last_json_channel_object(message, FAST_AGENT_SHELL_PROCESS_METADATA) or {}
    ).get(call_id)
    if isinstance(process_metadata, dict):
        extra["process_metadata"] = process_metadata
    fold_metadata = last_json_channel_object(message, FAST_AGENT_PROCESS_POLL_FOLD)
    if fold_metadata:
        extra["process_poll_fold"] = fold_metadata
    return extra


def _step_timing_extra(message: PromptMessageExtended) -> dict[str, object]:
    timing = last_json_channel_object(message, FAST_AGENT_TIMING) or {}
    extra = {
        key: value
        for key in ("duration_ms", "ttft_ms", "time_to_response_ms")
        if (value := timing.get(key)) is not None
    }
    retry = last_json_channel_object(message, FAST_AGENT_RETRY)
    if retry:
        extra["retry"] = retry
    provider_error = last_json_channel_object(message, FAST_AGENT_PROVIDER_ERROR)
    if provider_error:
        extra["provider_error"] = provider_error
    return extra


def _llm_call_count(message: PromptMessageExtended) -> int:
    retry = last_json_channel_object(message, FAST_AGENT_RETRY)
    retry_attempts = int_field(retry, "provider_attempts")
    usage = _usage_report(message)
    usage_attempts = len(usage.provider_attempts) if usage is not None else None
    return max(
        retry_attempts if retry_attempts is not None and retry_attempts > 0 else 1,
        usage_attempts or 1,
    )


def _process_poll_folds(
    history: list[PromptMessageExtended],
) -> list[dict[str, object]]:
    return [
        metadata
        for message in history
        if (metadata := last_json_channel_object(message, FAST_AGENT_PROCESS_POLL_FOLD))
    ]


def _context_rewrite(
    rewrite: ArchivedContextRewrite,
    *,
    timestamp: datetime | None,
) -> _ContextRewrite:
    return _ContextRewrite(
        timestamp=timestamp,
        summary=rewrite.summary,
        fold=rewrite.fold,
        removed_call_ids=tuple(rewrite.removed_call_ids),
        retained_call_ids=tuple(rewrite.retained_call_ids),
    )


def _reconstruct_process_poll_audit_items(
    audit: ProcessPollFoldAudit,
    *,
    fallback_timestamp: datetime | None,
) -> list[_AuditHistoryItem]:
    items: list[_AuditHistoryItem] = []
    rewrite_index = 0
    exchanges = audit.exchanges
    for index, exchange in enumerate(exchanges):
        next_request_timestamp = (
            exchanges[index + 1].request.timestamp if index + 1 < len(exchanges) else None
        )
        request_timestamp = exchange.request.timestamp or fallback_timestamp
        result_timestamp = (
            exchange.result.timestamp
            or next_request_timestamp
            or fallback_timestamp
            or request_timestamp
        )
        items.append(
            _AuditMessage(
                message=exchange.request,
                timestamp=request_timestamp,
            )
        )
        items.append(
            _AuditMessage(
                message=exchange.result,
                timestamp=result_timestamp,
            )
        )
        if rewrite_index < len(audit.context_rewrites) and audit.context_rewrites[
            rewrite_index
        ].after_call_id in (exchange.result.tool_results or {}):
            items.append(
                _context_rewrite(
                    audit.context_rewrites[rewrite_index],
                    timestamp=result_timestamp,
                )
            )
            rewrite_index += 1
    if rewrite_index != len(audit.context_rewrites):
        raise ValueError("Managed-process poll fold context rewrite placement is inconsistent")
    return items


def _expand_process_poll_folds(
    source: AtifRunSource,
) -> list[_AuditHistoryItem]:
    items: list[_AuditHistoryItem] = []
    for segment in expand_process_poll_folds(source.history):
        if isinstance(segment, HistoryMessage):
            timestamp = source.message_timestamps[segment.index]
            items.append(_AuditMessage(message=segment.message, timestamp=timestamp))
            continue
        result_message = source.history[segment.index]
        items.extend(
            _reconstruct_process_poll_audit_items(
                segment.audit,
                fallback_timestamp=(
                    result_message.timestamp or source.message_timestamps[segment.index]
                ),
            )
        )
    return items


def live_export_history(
    history: list[PromptMessageExtended],
    transient: list[PromptMessageExtended] | None,
    session_dir: Path | None,
    agent_name: str,
) -> list[PromptMessageExtended]:
    """Keep no-history turn exports and reconstruct v8 compactions from their archives."""
    # A live journal turn can include work not saved yet. Never interpret an
    # archive filename from a transcript as part of the selected lineage.
    if (session_dir is not None and is_journal(session_dir)) or not any(
        FAST_AGENT_COMPACTION_CHANNEL in (message.channels or {}) for message in history
    ):
        return _expand_pending_tool_media(list(transient or history))
    restored = reconstruct_history(history, session_dir, agent_name)
    if not transient:
        return _expand_pending_tool_media(restored)
    # Compare the lossless original poll messages to the raw ToolRunner turn,
    # not its rewritten/folded prompt representation. Keep the folded form in
    # the result so the normal writer still emits every poll context boundary.
    audit = _expand_process_poll_folds(
        AtifRunSource(
            session_id="",
            agent_name=agent_name,
            model_name=None,
            provider=None,
            history=restored,
            message_timestamps=tuple(message.timestamp for message in restored),
        )
    )
    originals = [
        item.message
        for item in audit
        if isinstance(item, _AuditMessage) and not is_export_marker(item.message)
    ]
    if any(
        FAST_AGENT_PENDING_MEDIA_ATTACHMENTS in (message.channels or {}) for message in transient
    ):
        originals = _raw_tool_turn_messages(originals)
    joined = reconcile_transient(
        restored,
        transient,
        overlap_history=originals,
        allow_missing_input_timestamps=True,
    )
    return _expand_pending_tool_media(joined)


def _raw_tool_turn_messages(
    history: list[PromptMessageExtended],
) -> list[PromptMessageExtended]:
    """Undo media staging for overlap comparison only; exported history stays canonical."""
    result: list[PromptMessageExtended] = []
    for message in history:
        if (
            FAST_AGENT_TOOL_MEDIA_MESSAGE in (message.channels or {})
            and result
            and result[-1].tool_results
            and FAST_AGENT_PENDING_MEDIA_ATTACHMENTS not in (result[-1].channels or {})
        ):
            previous = result[-1]
            result[-1] = previous.model_copy(
                update={
                    "channels": {
                        **(previous.channels or {}),
                        FAST_AGENT_PENDING_MEDIA_ATTACHMENTS: list(message.content),
                    }
                }
            )
        else:
            result.append(message)
    return result


def _expand_pending_tool_media(
    history: list[PromptMessageExtended],
) -> list[PromptMessageExtended]:
    """Surface attachments from completed tool results whose next LLM call failed."""
    result: list[PromptMessageExtended] = []
    for message in history:
        channels = dict(message.channels or {})
        pending = channels.pop(FAST_AGENT_PENDING_MEDIA_ATTACHMENTS, None)
        if not message.tool_results or not pending:
            result.append(message)
            continue
        result.append(message.model_copy(update={"channels": channels or None}))
        media_channels: dict[str, list[ContentBlock]] = {
            FAST_AGENT_TOOL_MEDIA_MESSAGE: [
                TextContent(type="text", text="Tool media continuation")
            ]
        }
        if COPIED_CONTEXT in channels:
            media_channels[COPIED_CONTEXT] = list(channels[COPIED_CONTEXT])
        result.append(
            PromptMessageExtended(
                role="user",
                content=list(pending),
                channels=media_channels,
                timestamp=message.timestamp,
                is_template=message.is_template,
            )
        )
    return result


def _resolve_call_step_ids(
    call_ids: tuple[str, ...],
    call_step_ids: dict[str, int],
) -> list[int]:
    missing = [call_id for call_id in call_ids if call_id not in call_step_ids]
    if missing:
        raise ValueError(
            "Managed-process context rewrite references unknown tool calls: " + ", ".join(missing)
        )
    return [call_step_ids[call_id] for call_id in call_ids]


def _copied_role(message: PromptMessageExtended) -> object:
    return (last_json_channel_object(message, COPIED_CONTEXT) or {}).get("role")


def _summary_call_trajectory(
    source: AtifRunSource,
    summary_call: dict[str, object],
    *,
    trajectory_id: str,
    parent_step_id: int,
    input_step_ids: list[int],
) -> AtifTrajectory:
    request = summary_call.get("summary_request")
    if not isinstance(request, str):
        raise ValueError("Compaction summary request is malformed")
    response = PromptMessageExtended.model_validate(summary_call.get("summary_response"))
    history = [Prompt.user(request), response]
    report = _usage_report(response)
    child = build_atif_trajectory(
        AtifRunSource(
            session_id=source.session_id,
            agent_name=source.agent_name,
            model_name=report.final_attempt.model if report else source.model_name,
            provider=source.provider,
            history=history,
            message_timestamps=(None, response.timestamp),
        )
    )
    child.trajectory_id = trajectory_id
    child.extra = {
        "role": "context_compaction_summary",
        "parent_step_id": parent_step_id,
        # The summarizer saw these parent steps followed by this request; they are
        # referenced rather than copied to avoid duplicating the compacted region.
        "input_step_ids": input_step_ids,
    }
    return child


def build_atif_trajectory(source: AtifRunSource) -> AtifTrajectory:
    if source.parent_session_dir is not None and is_journal(source.parent_session_dir):
        # Live v9 exports have the in-memory run, not a v8 archive tree.
        # Neither a child directory nor a reused call ID proves branch origin.
        source = replace(source, parent_session_dir=None, child_trajectory_dir=None)
        history = source.history
    else:
        history = reconstruct_history(source.history, source.parent_session_dir, source.agent_name)
    if history != source.history:
        source = replace(
            source,
            history=history,
            message_timestamps=tuple(message.timestamp for message in history),
        )
    model_name = source.model_name
    steps: list[AtifStep] = []
    call_step_ids: dict[str, int] = {}
    pending_calls: dict[str, _PendingCall] = {}
    # Step IDs the model can see, in model order. Summary boundaries use it to
    # name the steps they remove and retain.
    context_step_ids: list[int] = []
    compaction_children: list[AtifTrajectory] = []
    summary_boundaries_with_usage = 0
    provider_checkpoint_boundaries = 0
    audit_items = _expand_process_poll_folds(source)
    context_boundary_count = 0

    def append_message(
        message: PromptMessageExtended,
        timestamp: datetime | None,
        *,
        copied_from_step_id: int | None = None,
    ) -> int | None:
        timestamp_text = iso_timestamp_or_none(timestamp)
        channels = message.channels or {}
        copied = COPIED_CONTEXT in channels
        if message.tool_results:
            unmatched = _attach_tool_results(pending_calls, message)
            if unmatched:
                steps.append(
                    AtifStep(
                        step_id=len(steps) + 1,
                        timestamp=timestamp_text,
                        source="system",
                        message="Incomplete history: tool results without a unique pending call",
                        observation=AtifObservation(results=unmatched),
                        is_copied_context=True if copied else None,
                    )
                )
            if not has_context_step(message):
                return None
        step_source = "agent" if message.role == "assistant" else "user"
        calls = _tool_calls(message) if step_source == "agent" else None
        # ToolRunner copies timing and usage to its synthetic passthrough final.
        # Like copied context, this restates earlier work rather than making a call.
        synthetic = step_source == "agent" and FAST_AGENT_SYNTHETIC_FINAL_CHANNEL in channels
        inference = step_source == "agent" and not copied and not synthetic
        llm_call_count = _llm_call_count(message) if inference else 0
        step_extra = _step_timing_extra(message) if inference else {}
        if synthetic:
            step_extra["synthetic_final"] = True
        if step_source == "agent" and message.stop_reason is not None:
            step_extra["stop_reason"] = str(message.stop_reason)
        if step_source == "agent" and message.phase is not None:
            step_extra["phase"] = str(message.phase)
        if copied_from_step_id is not None:
            step_extra["copied_from_step_id"] = copied_from_step_id
        steps.append(
            AtifStep(
                step_id=len(steps) + 1,
                timestamp=timestamp_text,
                source=step_source,
                model_name=model_name if step_source == "agent" else None,
                reasoning_effort=(
                    source.reasoning_effort or _reasoning_effort(model_name)
                    if step_source == "agent"
                    else None
                ),
                message=_atif_content(message.content),
                reasoning_content=channel_text(message, REASONING) if inference else None,
                tool_calls=calls,
                metrics=_usage(message) if inference else None,
                llm_call_count=llm_call_count if step_source == "agent" else None,
                is_copied_context=True if copied else None,
                extra=step_extra or None,
            )
        )
        for call in calls or ():
            call_id = call.tool_call_id
            call_step_ids[call_id] = steps[-1].step_id
            # A context copy restates an earlier declaration, not another invocation.
            pending = pending_calls.get(call_id)
            if pending is None or copied:
                pending_calls[call_id] = _PendingCall(steps[-1])
            else:
                pending.step = None
                pending.outstanding += 1
        return steps[-1].step_id

    def append_copies(
        copies: list[PromptMessageExtended],
        original_step_ids: list[int],
        timestamp: datetime | None,
    ) -> list[int]:
        originals = iter(original_step_ids)
        copy_ids: list[int] = []
        for message in copies:
            original = next(originals) if has_context_step(message) else None
            step_id = append_message(message, timestamp, copied_from_step_id=original)
            if step_id is not None:
                copy_ids.append(step_id)
        return copy_ids

    if source.system_prompt:
        steps.append(
            AtifStep(
                step_id=1,
                source="system",
                message=source.system_prompt,
            )
        )
        context_step_ids.append(1)
    index = 0
    while index < len(audit_items):
        item = audit_items[index]
        index += 1
        if isinstance(item, _ContextRewrite):
            removed_step_ids = _resolve_call_step_ids(
                item.removed_call_ids,
                call_step_ids,
            )
            retained_step_ids = _resolve_call_step_ids(
                item.retained_call_ids,
                call_step_ids,
            )
            context_management: dict[str, object] = {
                "type": "compaction",
                "boundary": "truncate",
                "scope": "step_ids",
                "removed_step_ids": removed_step_ids,
                "replacement_source": "observation",
                "replacement_position": "prepend_to_retained_observation",
                "strategy": "managed_process_poll_fold",
            }
            if retained_step_ids:
                context_management["retained_step_ids"] = retained_step_ids
            timestamp_text = iso_timestamp_or_none(item.timestamp)
            context_boundary_count += 1
            context_step_ids = [
                step_id for step_id in context_step_ids if step_id not in removed_step_ids
            ]
            steps.append(
                AtifStep(
                    step_id=len(steps) + 1,
                    timestamp=timestamp_text,
                    source="system",
                    message="Managed process polling context rewritten",
                    observation=AtifObservation(
                        results=[
                            AtifObservationResult(
                                content=item.summary,
                            )
                        ]
                    ),
                    extra={
                        "context_management": context_management,
                        "process_poll_fold": item.fold,
                    },
                )
            )
            continue

        message = item.message
        boundary = last_json_channel_object(message, COMPACTION_BOUNDARY)
        if boundary is None:
            step_id = append_message(message, item.timestamp)
            if step_id is not None:
                context_step_ids.append(step_id)
            continue

        copies: list[PromptMessageExtended] = []
        while index < len(audit_items):
            candidate = audit_items[index]
            if not isinstance(candidate, _AuditMessage):
                break
            if COPIED_CONTEXT not in (candidate.message.channels or {}):
                break
            copies.append(candidate.message)
            index += 1
        template_copies = [m for m in copies if _copied_role(m) == "template"]
        tail_copies = [m for m in copies if _copied_role(m) == "retained_tail"]
        if len(template_copies) + len(tail_copies) != len(copies):
            raise ValueError("Compaction copied context is malformed")
        system_ids = context_step_ids[:1] if source.system_prompt else []
        body = context_step_ids[len(system_ids) :]
        template_count = sum(has_context_step(m) for m in template_copies)
        tail_count = sum(has_context_step(m) for m in tail_copies)
        retained_indices = boundary.pop("retained_step_indices", None)
        summary_count = boundary.pop("summary_input_step_count", None)
        if (
            not isinstance(retained_indices, list)
            or len(retained_indices) != template_count + tail_count
            or any(type(i) is not int or not 0 <= i < len(body) for i in retained_indices)
            or type(summary_count) is not int
            or not 0 <= summary_count <= len(body)
        ):
            raise ValueError("Compaction boundary does not match the exported context")
        retained_ids = [body[i] for i in retained_indices]
        template_ids = retained_ids[:template_count]
        tail_ids = retained_ids[template_count:]
        retained_set = set(retained_ids)
        removed_ids = [step_id for step_id in body if step_id not in retained_set]

        summary_call = boundary.pop("summary_call", None)
        if boundary.get("strategy") != CompactionStrategy.SUMMARY.value:
            provider_checkpoint_boundaries += 1
        boundary_step_id = len(steps) + 1
        timestamp = item.timestamp
        summary_ref: list[AtifSubagentTrajectoryRef] | None = None
        if isinstance(summary_call, dict):
            child = _summary_call_trajectory(
                source,
                summary_call,
                trajectory_id=f"compaction-step-{boundary_step_id}",
                parent_step_id=boundary_step_id,
                input_step_ids=[*system_ids, *body[:summary_count]],
            )
            compaction_children.append(child)
            summary_boundaries_with_usage += 1
            summary_ref = [
                AtifSubagentTrajectoryRef(
                    trajectory_id=child.trajectory_id,
                    session_id=child.session_id,
                    extra={"role": "context_compaction_summary"},
                )
            ]
        steps.append(
            AtifStep(
                step_id=boundary_step_id,
                timestamp=iso_timestamp_or_none(timestamp),
                source="system",
                message="Context compaction performed",
                observation=AtifObservation(
                    results=[
                        AtifObservationResult(
                            content=_atif_content(list(message.content)),
                            subagent_trajectory_ref=summary_ref,
                        )
                    ]
                ),
                extra={"context_management": boundary},
            )
        )
        system_copy_ids: list[int] = []
        if source.system_prompt:
            steps.append(
                AtifStep(
                    step_id=len(steps) + 1,
                    timestamp=steps[-1].timestamp,
                    source="system",
                    message=source.system_prompt,
                    is_copied_context=True,
                    extra={"copied_from_step_id": system_ids[0]},
                )
            )
            system_copy_ids.append(steps[-1].step_id)
        template_copy_ids = append_copies(template_copies, template_ids, timestamp)
        tail_copy_ids = append_copies(tail_copies, tail_ids, timestamp)
        boundary.update(
            {
                "removed_step_ids": removed_ids,
                "retained_step_ids": [*system_ids, *retained_ids],
                "copied_step_ids": [*system_copy_ids, *template_copy_ids, *tail_copy_ids],
                "replacement_source": "observation",
            }
        )
        context_step_ids = [
            *system_copy_ids,
            *template_copy_ids,
            boundary_step_id,
            *tail_copy_ids,
        ]
    if not steps:
        raise ValueError("ATIF trajectories require at least one interaction step")
    metrics = [
        step.metrics for step in steps if step.source == "agent" and step.llm_call_count != 0
    ]
    usage_coverage = _usage_coverage_extra(steps)
    usage_calls_complete = usage_coverage["llm_usage_calls_complete"]
    summary_boundaries = sum(
        COMPACTION_BOUNDARY in (message.channels or {}) for message in source.history
    )
    summary_usage_complete = summary_boundaries_with_usage == summary_boundaries
    total_reasoning_tokens = _sum_optional_int(
        _metric_extra_int(item, "reasoning_tokens") if item is not None else None
        for item in metrics
    )
    total_tool_use_tokens = _sum_optional_int(
        _metric_extra_int(item, "tool_use_prompt_tokens") if item is not None else None
        for item in metrics
    )
    folds = _process_poll_folds(source.history)
    folded_polls = sum(
        value for fold in folds if (value := int_field(fold, "polls_folded")) is not None
    )
    total_prompt_tokens = _sum_optional_int(
        item.prompt_tokens if item is not None else None for item in metrics
    )
    total_completion_tokens = _sum_optional_int(
        item.completion_tokens if item is not None else None for item in metrics
    )
    total_cached_tokens = _sum_optional_int(
        item.cached_tokens if item is not None else None for item in metrics
    )
    total = AtifFinalMetrics(
        total_prompt_tokens=total_prompt_tokens if usage_calls_complete else None,
        total_completion_tokens=(total_completion_tokens if usage_calls_complete else None),
        total_cached_tokens=total_cached_tokens if usage_calls_complete else None,
        total_cost_usd=(
            _sum_optional_float(item.cost_usd if item is not None else None for item in metrics)
            if usage_calls_complete
            else None
        ),
        total_steps=len(steps),
        extra=compact_dict(
            {
                "total_reasoning_tokens": (
                    total_reasoning_tokens if usage_calls_complete else None
                ),
                "total_tool_use_tokens": (total_tool_use_tokens if usage_calls_complete else None),
                "folded_process_poll_steps": folded_polls or None,
                "process_poll_context_rewrites": context_boundary_count or None,
                **usage_coverage,
                "accounting": _accounting(bool(usage_calls_complete), _token_availability(steps)),
                **(
                    {
                        "summary_compactions": summary_boundaries,
                        "provider_checkpoint_compactions": (provider_checkpoint_boundaries or None),
                        "summary_compaction_usage_complete": summary_usage_complete,
                        "accounting_scope": (
                            None
                            if summary_usage_complete
                            else "original_assistant_messages_excluding_summary_calls"
                        ),
                    }
                    if summary_boundaries
                    else {}
                ),
            }
        )
        or None,
    )
    trajectory = AtifTrajectory(
        session_id=source.session_id,
        trajectory_id=f"traj_{uuid.uuid4().hex}",
        agent=AtifAgent(
            name="fast-agent",
            version=_package_version(),
            model_name=model_name,
            tool_definitions=source.tool_definitions,
            extra=compact_dict(
                {
                    "target_agent": source.agent_name,
                    "provider": source.provider,
                }
            ),
        ),
        steps=steps,
        final_metrics=total,
        subagent_trajectories=compaction_children or None,
        extra=source.extra,
        notes=_atif_notes(
            source.notes,
            context_boundary_count=context_boundary_count,
            summary_boundary_count=summary_boundaries,
            provider_checkpoint_count=provider_checkpoint_boundaries,
            summary_usage_complete=summary_usage_complete,
        ),
    )
    _embed_subagent_trajectories(trajectory, source)
    return AtifTrajectory.model_validate(trajectory.model_dump())


def _atif_notes(
    notes: str | None,
    *,
    context_boundary_count: int,
    summary_boundary_count: int = 0,
    summary_usage_complete: bool = True,
    provider_checkpoint_count: int = 0,
) -> str | None:
    additions: list[str] = []
    if summary_boundary_count:
        additions.append(
            "Summary compaction archives restore the audit history before each "
            "context_management replace boundary. The boundary observation holds the "
            "summary; the system prompt, templates, and retained tail that stay visible "
            "to the model follow it as is_copied_context steps, which carry no usage."
        )
        additions.append(
            "Summary-generation calls are embedded as subagent trajectories referenced "
            "from each boundary observation and included in final metrics."
            if summary_usage_complete
            else "Some summary-generation calls were not persisted: accounting excludes "
            "them, so these totals are not complete run spend."
        )
    if provider_checkpoint_count:
        additions.append(
            "Boundaries with a provider-native strategy (for example openai_compaction) "
            "replaced the compacted region with an opaque, encrypted provider checkpoint: "
            "their observation describes the checkpoint rather than quoting a readable "
            "summary, and the embedded call is the provider's compaction request."
        )
    if context_boundary_count:
        additions.append(
            "Managed-process polling folds preserve every original LLM/tool step for "
            "auditability. System context-management steps identify the exact prior "
            "step IDs removed from subsequent model context; their observation summary "
            "is prepended to the retained poll observation."
        )
    if not additions:
        return notes
    addition = "\n\n".join(additions)
    return f"{notes}\n\n{addition}" if notes else addition


def _sum_optional_int(values: Iterable[int | None]) -> int | None:
    observations = list(values)
    if not observations or any(value is None for value in observations):
        return None
    return sum(value for value in observations if value is not None)


def _sum_known_optional_int(values: Iterable[int | None]) -> int | None:
    observations = [value for value in values if value is not None]
    return sum(observations) if observations else None


def _metric_extra_int(metrics: AtifMetrics, key: str) -> int | None:
    return int_field(metrics.extra, key)


def _usage_coverage_extra(steps: Iterable[AtifStep]) -> dict[str, int | float | bool]:
    llm_steps = [
        step for step in steps if step.source == "agent" and (step.llm_call_count or 0) > 0
    ]
    expected_calls = sum(step.llm_call_count or 0 for step in llm_steps)
    observed_calls = sum(_metrics_observed_call_count(step.metrics) for step in llm_steps)
    usage_complete = observed_calls == expected_calls
    coverage_ratio = observed_calls / expected_calls if expected_calls else 1.0
    metrics = [step.metrics for step in llm_steps if step.metrics is not None]
    return {
        "llm_usage_expected_call_count": expected_calls,
        "llm_usage_observed_call_count": observed_calls,
        "llm_usage_call_coverage_ratio": coverage_ratio,
        "llm_usage_calls_complete": usage_complete,
        **{
            f"observed_{key}_lower_bound": sum(_observed_metric(item, key) or 0 for item in metrics)
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "cached_tokens",
                "cost_usd",
                "reasoning_tokens",
                "tool_use_prompt_tokens",
            )
        },
    }


def _observed_metric(metrics: AtifMetrics, key: str) -> int | float | None:
    observed = (metrics.extra or {}).get(f"observed_{key}_lower_bound")
    if isinstance(observed, (int, float)) and not isinstance(observed, bool):
        return observed
    canonical = {
        "prompt_tokens": metrics.prompt_tokens,
        "completion_tokens": metrics.completion_tokens,
        "cached_tokens": metrics.cached_tokens,
        "cost_usd": metrics.cost_usd,
        "reasoning_tokens": _metric_extra_int(metrics, "reasoning_tokens"),
        "tool_use_prompt_tokens": _metric_extra_int(metrics, "tool_use_prompt_tokens"),
    }
    return canonical[key]


def _token_availability(steps: Iterable[AtifStep]) -> dict[str, bool]:
    metrics = [
        step.metrics
        for step in steps
        if step.source == "agent" and (step.llm_call_count or 0) > 0 and step.metrics is not None
    ]
    return {
        key: any(_observed_metric(item, key) is not None for item in metrics)
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens")
    }


def _trajectory_token_availability(trajectory: AtifTrajectory) -> dict[str, bool]:
    extra = (trajectory.final_metrics.extra if trajectory.final_metrics else None) or {}
    accounting = extra.get("accounting")
    if isinstance(accounting, dict):
        availability = accounting.get("observed_token_availability")
        if isinstance(availability, dict):
            return {
                key: availability.get(key) is True
                for key in ("prompt_tokens", "completion_tokens", "cached_tokens")
            }
    return _token_availability(trajectory.steps)


def _metrics_observed_call_count(metrics: AtifMetrics | None) -> int:
    if metrics is None:
        return 0
    value = _metric_extra_int(metrics, "usage_provider_attempt_count")
    return value if value is not None and value > 0 else 1


def _sum_optional_float(values: Iterable[float | None]) -> float | None:
    observations = list(values)
    if not observations or any(value is None for value in observations):
        return None
    return sum(value for value in observations if value is not None)


def _sum_known_optional_float(values: Iterable[float | None]) -> float | None:
    observations = [value for value in values if value is not None]
    return sum(observations) if observations else None


def build_atif_fanout_trajectory(
    *,
    session_id: str,
    sources: list[AtifRunSource],
) -> AtifTrajectory:
    """Build one Harbor artifact for a multi-model comparison run."""

    children = [build_atif_trajectory(source) for source in sources]
    calls = [
        AtifToolCall(
            tool_call_id=f"model_{index}",
            function_name="fast_agent_model",
            arguments={"agent_name": source.agent_name, "model_name": source.model_name},
        )
        for index, source in enumerate(sources, start=1)
    ]
    results = [
        AtifObservationResult(
            source_call_id=call.tool_call_id,
            content=child.steps[-1].message,
            subagent_trajectory_ref=[
                AtifSubagentTrajectoryRef(
                    trajectory_id=child.trajectory_id,
                    session_id=session_id,
                    extra={"agent_name": source.agent_name},
                )
            ],
        )
        for call, child, source in zip(calls, children, sources, strict=True)
    ]
    first_message = sources[0].history[0]
    root = AtifTrajectory(
        session_id=session_id,
        trajectory_id=f"traj_{uuid.uuid4().hex}",
        agent=AtifAgent(
            name="fast-agent",
            version=_package_version(),
            extra={"mode": "multi_model", "models": [source.model_name for source in sources]},
        ),
        steps=[
            AtifStep(
                step_id=1,
                source="user",
                message=_atif_content(first_message.content),
                timestamp=iso_timestamp_or_none(first_message.timestamp),
            ),
            AtifStep(
                step_id=2,
                source="agent",
                message="Dispatched the request to multiple model routes.",
                tool_calls=calls,
                observation=AtifObservation(results=results),
                llm_call_count=0,
                extra={"dispatch": "multi_model"},
            ),
        ],
        final_metrics=AtifFinalMetrics(
            total_prompt_tokens=0,
            total_completion_tokens=0,
            total_cached_tokens=0,
            total_cost_usd=0.0,
            total_steps=2,
            extra={
                "total_reasoning_tokens": 0,
                "total_tool_use_tokens": 0,
            },
        ),
        subagent_trajectories=children,
    )
    _include_subagent_metrics(root, children)
    return AtifTrajectory.model_validate(root.model_dump())


def _embed_subagent_trajectories(
    root: AtifTrajectory,
    source: AtifRunSource,
) -> None:
    # Compaction summary calls are embedded while their boundary steps are built.
    embedded: list[AtifTrajectory] = list(root.subagent_trajectories or ())
    embedded_session_ids: set[str] = set()
    embedded_call_ids: set[str] = set()
    exported_call_ids = {
        call.tool_call_id for step in root.steps for call in (step.tool_calls or ())
    }

    def _is_exported(parent_call_id: str) -> bool:
        # Children of calls made from PTC code hang off the exported exec_sandbox call.
        return outer_tool_call_id(parent_call_id) in exported_call_ids

    logger = get_logger(__name__)
    parent_session_dir = source.parent_session_dir
    parent_root_resolved = parent_session_dir.resolve() if parent_session_dir is not None else None
    if parent_session_dir is not None and parent_root_resolved is not None:
        children_dir = parent_session_dir / "children"
        if (
            not children_dir.is_symlink()
            and children_dir.is_dir()
            and children_dir.resolve().is_relative_to(parent_root_resolved)
        ):
            for child_dir in sorted(children_dir.iterdir()):
                if child_dir.is_symlink() or not child_dir.resolve().is_relative_to(
                    parent_root_resolved
                ):
                    logger.warning(
                        "Skipping symlinked or escaping child session directory during ATIF export",
                        data={"path": str(child_dir)},
                    )
                    continue
                child = _load_child_session_trajectory(
                    source,
                    child_dir,
                    session_root_resolved=parent_root_resolved,
                )
                if child is None or child.session_id is None:
                    continue
                if child.session_id in embedded_session_ids:
                    continue
                parent_call_id = _child_parent_call_id(child)
                if parent_call_id is not None and not _is_exported(parent_call_id):
                    continue
                embedded.append(child)
                embedded_session_ids.add(child.session_id)
                if parent_call_id is not None:
                    embedded_call_ids.add(parent_call_id)
                    _attach_subagent_ref(root, outer_tool_call_id(parent_call_id), child)

    for record in source.transient_child_trajectories:
        parent_call_id = record.parent_tool_call_id
        if parent_call_id is not None and not _is_exported(parent_call_id):
            continue
        if parent_call_id is not None and parent_call_id in embedded_call_ids:
            continue
        child = _trajectory_record_to_atif(source, record, persistence="transient")
        embedded.append(child)
        if parent_call_id is not None:
            embedded_call_ids.add(parent_call_id)
            _attach_subagent_ref(root, outer_tool_call_id(parent_call_id), child)

    directory = source.child_trajectory_dir
    derived_from_parent = False
    if directory is None and parent_session_dir is not None:
        directory = parent_session_dir / "trajectories"
        derived_from_parent = True
    if (
        directory is None
        or directory.is_symlink()
        or not directory.is_dir()
        or in_journal_store(directory)
        or (
            derived_from_parent
            and parent_root_resolved is not None
            and not directory.resolve().is_relative_to(parent_root_resolved)
        )
    ):
        if embedded:
            root.subagent_trajectories = embedded
            _include_subagent_metrics(root, embedded)
        return

    trajectory_root_resolved = directory.resolve()
    for path in sorted(directory.glob("*.json")):
        if path.is_symlink() or not path.resolve().is_relative_to(trajectory_root_resolved):
            logger.warning(
                "Skipping symlinked or escaping subagent trajectory during ATIF export",
                data={"path": str(path)},
            )
            continue
        if (
            derived_from_parent
            and parent_root_resolved is not None
            and not path.resolve().is_relative_to(parent_root_resolved)
        ):
            logger.warning(
                "Skipping subagent trajectory escaping session root during ATIF export",
                data={"path": str(path)},
            )
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("session_id") != source.session_id:
                continue
            parent_agent_name = payload.get("parent_agent_name")
            if isinstance(parent_agent_name, str) and parent_agent_name != source.agent_name:
                continue
            parent_call_id = payload.get("parent_tool_call_id")
            child_session_id = payload.get("child_session_id")
            if isinstance(parent_call_id, str) and not _is_exported(parent_call_id):
                continue
            if (
                isinstance(child_session_id, str)
                and child_session_id in embedded_session_ids
                or isinstance(parent_call_id, str)
                and parent_call_id in embedded_call_ids
            ):
                continue
            record = _trajectory_record_from_payload(payload)
            if record is None:
                continue
            child = _trajectory_record_to_atif(source, record, persistence=None)
        except (
            OSError,
            json.JSONDecodeError,
            ValidationError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            logger.warning(
                "Skipping unreadable subagent trajectory during ATIF export",
                data={"path": str(path), "error": str(exc)},
            )
            continue
        embedded.append(child)
        if isinstance(parent_call_id, str) and child.trajectory_id is not None:
            embedded_call_ids.add(parent_call_id)
            _attach_subagent_ref(root, outer_tool_call_id(parent_call_id), child)
    if embedded:
        root.subagent_trajectories = embedded
        _include_subagent_metrics(root, embedded)


def _trajectory_record_to_atif(
    source: AtifRunSource,
    record: TrajectoryRecord,
    *,
    persistence: str | None,
) -> AtifTrajectory:
    child = build_atif_trajectory(
        AtifRunSource(
            session_id=source.session_id,
            agent_name=record.agent_name,
            model_name=record.model_name,
            provider=record.provider,
            history=[message.model_copy(deep=True) for message in record.messages],
            message_timestamps=tuple(message.timestamp for message in record.messages),
        )
    )
    child.trajectory_id = record.trajectory_id
    child.agent.name = record.agent_name
    child.extra = compact_dict(
        {
            "parent_agent_name": record.parent_agent_name,
            "parent_tool_call_id": record.parent_tool_call_id,
            "tool_name": record.tool_name,
            "use_history": record.use_history,
            "started_at": record.started_at,
            "completed_at": record.completed_at,
            "model": record.model_name,
            "provider": record.provider,
            "persistence": persistence,
        }
    )
    if record.usage_summary is not None:
        child.final_metrics = _final_metrics_from_usage_summary(
            record.usage_summary,
            total_steps=len(child.steps),
            steps=child.steps,
        )
    return child


def _trajectory_record_from_payload(
    payload: dict[object, object],
) -> TrajectoryRecord | None:
    from fast_agent.session.trajectory import new_trajectory_id

    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        return None
    messages = [PromptMessageExtended.model_validate(message) for message in raw_messages]

    def optional_str(key: str) -> str | None:
        value = payload.get(key)
        return value if isinstance(value, str) else None

    def optional_dict(key: str) -> dict[str, object] | None:
        return object_mapping(payload.get(key))

    use_history = payload.get("use_history")
    return TrajectoryRecord(
        trajectory_id=optional_str("trajectory_id") or new_trajectory_id(),
        session_id=optional_str("session_id") or "",
        parent_agent_name=optional_str("parent_agent_name"),
        agent_name=optional_str("agent_name") or "subagent",
        template_agent_name=optional_str("template_agent_name"),
        tool_name=optional_str("tool_name"),
        parent_tool_call_id=optional_str("parent_tool_call_id"),
        use_history=use_history if isinstance(use_history, bool) else False,
        started_at=optional_str("started_at") or "",
        completed_at=optional_str("completed_at") or "",
        tool_input_schema=optional_dict("tool_input_schema"),
        tool_arguments=optional_dict("tool_arguments"),
        effective_tool_arguments=optional_dict("effective_tool_arguments"),
        rendered_child_input=optional_str("rendered_child_input"),
        messages=messages,
        usage_summary=optional_dict("usage_summary"),
        model_name=optional_str("model_name"),
        provider=optional_str("provider"),
    )


def _has_symlink_component(root_dir: Path, rel_path: Path) -> bool:
    current = root_dir
    for part in rel_path.parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _load_child_session_trajectory(
    source: AtifRunSource,
    child_dir: Path,
    *,
    session_root_resolved: Path | None = None,
) -> AtifTrajectory | None:
    """Load a direct built-in subagent child after validating its typed backlink."""
    if child_dir.is_symlink() or not child_dir.is_dir():
        return None
    resolved_child_dir = child_dir.resolve()
    if session_root_resolved is not None and not resolved_child_dir.is_relative_to(
        session_root_resolved
    ):
        return None
    metadata_path = child_dir / "session.json"
    if (
        metadata_path.is_symlink()
        or not metadata_path.is_file()
        or not metadata_path.resolve().is_relative_to(resolved_child_dir)
    ):
        return None
    try:
        snapshot = load_session_snapshot(json.loads(metadata_path.read_text(encoding="utf-8")))
    except (AgentConfigError, OSError, ValueError):
        return None

    child_link = snapshot.execution.child_link
    if (
        snapshot.execution.resumable
        or child_link is None
        or child_link.parent_session_id != source.session_id
        or child_link.parent_agent_name != source.agent_name
    ):
        return None

    active_agent_name = snapshot.continuation.active_agent
    if active_agent_name is None:
        return None
    active_agent = snapshot.continuation.agents.get(active_agent_name)
    if active_agent is None or active_agent.history_file is None:
        return None

    rel_history = Path(active_agent.history_file)
    if (
        rel_history.is_absolute()
        or any(part in {"", ".", ".."} for part in rel_history.parts)
        or _has_symlink_component(child_dir, rel_history)
    ):
        return None
    history_path = (child_dir / rel_history).resolve()
    if not history_path.is_relative_to(resolved_child_dir) or not history_path.is_file():
        return None
    if session_root_resolved is not None and not history_path.is_relative_to(session_root_resolved):
        return None
    try:
        history = load_messages(str(history_path))
    except (AgentConfigError, OSError, ValueError):
        return None
    if not history:
        return None

    usage_summary = snapshot.analysis.usage_summary
    child = build_atif_trajectory(
        AtifRunSource(
            session_id=snapshot.session_id,
            agent_name=active_agent_name,
            model_name=active_agent.model_spec or active_agent.model,
            provider=active_agent.provider,
            history=history,
            message_timestamps=tuple(message.timestamp for message in history),
            parent_session_dir=child_dir,
            extra=compact_dict(
                {
                    "parent_session_id": child_link.parent_session_id,
                    "parent_agent_name": child_link.parent_agent_name,
                    "parent_tool_call_id": child_link.parent_tool_call_id,
                    "tool_name": child_link.tool_name,
                    "resumable": snapshot.execution.resumable,
                    "status": snapshot.execution.status,
                    "started_at": iso_timestamp_or_none(snapshot.execution.started_at),
                    "completed_at": iso_timestamp_or_none(snapshot.execution.completed_at),
                    "model": active_agent.model_spec or active_agent.model,
                    "provider": active_agent.provider,
                    "usage_summary": (
                        usage_summary.model_dump(mode="json", exclude_none=True)
                        if usage_summary is not None
                        else None
                    ),
                }
            ),
            system_prompt=active_agent.resolved_prompt,
        )
    )
    child.agent.name = active_agent_name
    return child


def _child_parent_call_id(child: AtifTrajectory) -> str | None:
    value = (child.extra or {}).get("parent_tool_call_id")
    return value if isinstance(value, str) else None


def _final_metrics_from_usage_summary(
    summary: Mapping[str, object],
    *,
    total_steps: int,
    steps: list[AtifStep],
) -> AtifFinalMetrics:
    usage = UsageSummary.model_validate(summary)
    coverage = _usage_coverage_extra(steps)
    observed_calls = max(
        int(coverage["llm_usage_observed_call_count"]),
        usage.provider_attempts or 0,
    )
    expected_calls = max(
        int(coverage["llm_usage_expected_call_count"]),
        observed_calls,
    )
    usage_complete = observed_calls == expected_calls
    availability = _token_availability(steps)
    summary_tokens = {
        "prompt_tokens": usage.prompt.total,
        "completion_tokens": usage.completion.total,
        "cached_tokens": usage.prompt.cache_read,
        "reasoning_tokens": usage.completion.reasoning,
        "tool_use_prompt_tokens": usage.prompt.tool_use,
    }
    # The summary covers the same calls, not additional consumption. Complete
    # summary fields supersede step sums; absent fields must not erase evidence.
    for key, value in summary_tokens.items():
        if value is not None:
            coverage[f"observed_{key}_lower_bound"] = value
            if key in availability:
                availability[key] = True
    coverage.update(
        {
            "llm_usage_expected_call_count": expected_calls,
            "llm_usage_observed_call_count": observed_calls,
            "llm_usage_call_coverage_ratio": (
                observed_calls / expected_calls if expected_calls else 1.0
            ),
            "llm_usage_calls_complete": usage_complete,
        }
    )
    return AtifFinalMetrics(
        total_prompt_tokens=usage.prompt.total if usage_complete else None,
        total_completion_tokens=usage.completion.total if usage_complete else None,
        total_cached_tokens=usage.prompt.cache_read if usage_complete else None,
        total_steps=total_steps,
        extra=compact_dict(
            {
                "total_reasoning_tokens": (usage.completion.reasoning if usage_complete else None),
                "total_tool_use_tokens": (usage.prompt.tool_use if usage_complete else None),
                **coverage,
                "accounting": _accounting(usage_complete, availability),
            }
        ),
    )


def _include_subagent_metrics(
    root: AtifTrajectory,
    embedded: list[AtifTrajectory],
) -> None:
    root_metrics = root.final_metrics or AtifFinalMetrics(total_steps=len(root.steps))
    child_metrics = [child.final_metrics for child in embedded if child.final_metrics is not None]
    root_prompt_tokens = root_metrics.total_prompt_tokens
    root_completion_tokens = root_metrics.total_completion_tokens
    root_cached_tokens = root_metrics.total_cached_tokens
    root_cost_usd = root_metrics.total_cost_usd
    root_reasoning_tokens = _final_metric_extra_int(
        root_metrics,
        "total_reasoning_tokens",
    )
    root_tool_use_tokens = _final_metric_extra_int(
        root_metrics,
        "total_tool_use_tokens",
    )
    subagent_prompt_tokens = _sum_known_optional_int(
        item.total_prompt_tokens for item in child_metrics
    )
    subagent_completion_tokens = _sum_known_optional_int(
        item.total_completion_tokens for item in child_metrics
    )
    subagent_cached_tokens = _sum_known_optional_int(
        item.total_cached_tokens for item in child_metrics
    )
    subagent_cost_usd = _sum_known_optional_float(item.total_cost_usd for item in child_metrics)
    subagent_reasoning_tokens = _sum_known_optional_int(
        _final_metric_extra_int(item, "total_reasoning_tokens") for item in child_metrics
    )
    subagent_tool_use_tokens = _sum_known_optional_int(
        _final_metric_extra_int(item, "total_tool_use_tokens") for item in child_metrics
    )
    prompt_complete = all(item.total_prompt_tokens is not None for item in child_metrics)
    completion_complete = all(item.total_completion_tokens is not None for item in child_metrics)
    cache_complete = all(item.total_cached_tokens is not None for item in child_metrics)
    cost_complete = all(item.total_cost_usd is not None for item in child_metrics)
    reasoning_complete = all(
        _final_metric_extra_int(item, "total_reasoning_tokens") is not None
        for item in child_metrics
    )
    tool_use_complete = all(
        _final_metric_extra_int(item, "total_tool_use_tokens") is not None for item in child_metrics
    )
    root_usage = _trajectory_usage_coverage(root)
    child_usage = [_trajectory_usage_coverage(child) for child in embedded]
    expected_calls = int(root_usage["llm_usage_expected_call_count"]) + sum(
        int(item["llm_usage_expected_call_count"]) for item in child_usage
    )
    observed_calls = int(root_usage["llm_usage_observed_call_count"]) + sum(
        int(item["llm_usage_observed_call_count"]) for item in child_usage
    )
    usage_complete = observed_calls == expected_calls
    root_metrics.total_prompt_tokens = _sum_optional_int(
        (root_prompt_tokens, subagent_prompt_tokens if prompt_complete else None)
    )
    root_metrics.total_completion_tokens = _sum_optional_int(
        (root_completion_tokens, subagent_completion_tokens if completion_complete else None)
    )
    root_metrics.total_cached_tokens = _sum_optional_int(
        (root_cached_tokens, subagent_cached_tokens if cache_complete else None)
    )
    root_metrics.total_cost_usd = _sum_optional_float(
        (root_cost_usd, subagent_cost_usd if cost_complete else None)
    )
    if not usage_complete:
        root_metrics.total_prompt_tokens = None
        root_metrics.total_completion_tokens = None
        root_metrics.total_cached_tokens = None
        root_metrics.total_cost_usd = None
    total_reasoning_tokens = _sum_optional_int(
        (
            root_reasoning_tokens,
            subagent_reasoning_tokens if reasoning_complete else None,
        )
    )
    total_tool_use_tokens = _sum_optional_int(
        (
            root_tool_use_tokens,
            subagent_tool_use_tokens if tool_use_complete else None,
        )
    )
    if not usage_complete:
        total_reasoning_tokens = None
        total_tool_use_tokens = None
    availability = _trajectory_token_availability(root)
    for child in embedded:
        for key, observed in _trajectory_token_availability(child).items():
            availability[key] |= observed
    root_metrics.extra = compact_dict(
        {
            **(root_metrics.extra or {}),
            "accounting": _accounting(usage_complete, availability),
            "total_reasoning_tokens": total_reasoning_tokens,
            "total_tool_use_tokens": total_tool_use_tokens,
            "root_prompt_tokens": root_prompt_tokens,
            "root_completion_tokens": root_completion_tokens,
            "root_cached_tokens": root_cached_tokens,
            "subagent_prompt_tokens": subagent_prompt_tokens,
            "subagent_completion_tokens": subagent_completion_tokens,
            "subagent_cached_tokens": subagent_cached_tokens,
            "llm_usage_expected_call_count": expected_calls,
            "llm_usage_observed_call_count": observed_calls,
            "llm_usage_call_coverage_ratio": (
                observed_calls / expected_calls if expected_calls else 1.0
            ),
            "llm_usage_calls_complete": usage_complete,
            "observed_prompt_tokens_lower_bound": _sum_usage_lower_bounds(
                root_usage,
                child_usage,
                "observed_prompt_tokens_lower_bound",
            ),
            "observed_completion_tokens_lower_bound": _sum_usage_lower_bounds(
                root_usage,
                child_usage,
                "observed_completion_tokens_lower_bound",
            ),
            "observed_cached_tokens_lower_bound": _sum_usage_lower_bounds(
                root_usage,
                child_usage,
                "observed_cached_tokens_lower_bound",
            ),
            "observed_cost_usd_lower_bound": _sum_usage_lower_bounds(
                root_usage,
                child_usage,
                "observed_cost_usd_lower_bound",
            ),
            "observed_reasoning_tokens_lower_bound": _sum_usage_lower_bounds(
                root_usage,
                child_usage,
                "observed_reasoning_tokens_lower_bound",
            ),
            "observed_tool_use_prompt_tokens_lower_bound": _sum_usage_lower_bounds(
                root_usage,
                child_usage,
                "observed_tool_use_prompt_tokens_lower_bound",
            ),
        }
    )
    root.final_metrics = root_metrics


def _final_metric_extra_int(metrics: AtifFinalMetrics, key: str) -> int | None:
    return int_field(metrics.extra, key)


def _trajectory_usage_coverage(
    trajectory: AtifTrajectory,
) -> dict[str, int | float | bool]:
    computed = _usage_coverage_extra(trajectory.steps)
    extra = (trajectory.final_metrics.extra if trajectory.final_metrics else None) or {}
    return {key: extra.get(key, value) for key, value in computed.items()}


def _sum_usage_lower_bounds(
    root: dict[str, int | float | bool],
    children: list[dict[str, int | float | bool]],
    key: str,
) -> int | float:
    return sum(value for usage in (root, *children) if not isinstance((value := usage[key]), bool))


def _attach_subagent_ref(
    root: AtifTrajectory,
    parent_call_id: str,
    child: AtifTrajectory,
) -> None:
    reference_extra: dict[str, object] = {"agent_name": child.agent.name}
    reference = AtifSubagentTrajectoryRef(
        trajectory_id=child.trajectory_id,
        session_id=child.session_id,
        extra=reference_extra,
    )
    for step in root.steps:
        if parent_call_id not in {call.tool_call_id for call in step.tool_calls or []}:
            continue
        if step.observation is None:
            step.observation = AtifObservation(results=[])
        for result in step.observation.results:
            if result.source_call_id == parent_call_id:
                label = (result.extra or {}).get("subagent_label")
                if isinstance(label, str):
                    reference.extra = {
                        **(reference.extra or {}),
                        "subagent_label": label,
                    }
                    child.extra = {**(child.extra or {}), "subagent_label": label}
                refs = result.subagent_trajectory_ref or []
                refs.append(reference)
                result.subagent_trajectory_ref = refs
                return
        step.observation.results.append(
            AtifObservationResult(
                source_call_id=parent_call_id,
                subagent_trajectory_ref=[reference],
            )
        )
        return


class AtifTraceWriter:
    def __init__(self, sanitizer: TraceSanitizer | None = None) -> None:
        self._sanitizer = sanitizer

    def write(self, resolved: ResolvedSessionExport, output_path: Path) -> ExportResult:
        snapshot_agent = resolved.snapshot.continuation.agents[resolved.agent_name]
        trajectory = build_atif_trajectory(
            AtifRunSource(
                session_id=resolved.session_id,
                agent_name=resolved.agent_name,
                model_name=snapshot_agent.model_spec or snapshot_agent.model,
                provider=snapshot_agent.provider,
                history=resolved.history,
                message_timestamps=resolved.message_timestamps,
                parent_session_dir=resolved.session_dir,
                notes=(
                    "Converted from persisted Fast-Agent history; execution-only "
                    "metadata unavailable in older sessions may be omitted."
                ),
                system_prompt=snapshot_agent.resolved_prompt,
            )
        )
        redaction = _sanitize_trajectory(trajectory, self._sanitizer)
        write_atif_trajectory(trajectory, output_path)
        return ExportResult(
            session_id=resolved.session_id,
            agent_name=resolved.agent_name,
            format="atif",
            output_path=output_path,
            record_count=len(trajectory.steps),
            redaction=redaction,
        )


def _sanitize_content(
    content: AtifContent,
    sanitization: TraceSanitization,
) -> AtifContent:
    if isinstance(content, str):
        return sanitization.text(content)
    for part in content:
        if part.type == "text" and part.text is not None:
            part.text = sanitization.text(part.text)
    return content


def _sanitize_trajectory_in_place(
    trajectory: AtifTrajectory,
    sanitization: TraceSanitization,
) -> None:
    for step in trajectory.steps:
        step.message = _sanitize_content(step.message, sanitization)
        if step.reasoning_content is not None:
            step.reasoning_content = sanitization.text(step.reasoning_content)
        for call in step.tool_calls or []:
            call.arguments = {
                key: sanitization.value(value) for key, value in call.arguments.items()
            }
        for result in step.observation.results if step.observation else []:
            if result.content is not None:
                result.content = _sanitize_content(result.content, sanitization)
            ptc_calls = (result.extra or {}).get("ptc_calls")
            if result.extra is not None and isinstance(ptc_calls, list):
                result.extra["ptc_calls"] = [
                    {**call, "arguments": sanitization.value(call["arguments"])}
                    if isinstance(call, dict) and "arguments" in call
                    else call
                    for call in ptc_calls
                ]
    for child in trajectory.subagent_trajectories or []:
        _sanitize_trajectory_in_place(child, sanitization)


def _sanitize_trajectory(
    trajectory: AtifTrajectory,
    sanitizer: TraceSanitizer | None,
) -> RedactionSummary | None:
    if sanitizer is None:
        return None
    sanitization = TraceSanitization(sanitizer)
    _sanitize_trajectory_in_place(trajectory, sanitization)
    return sanitization.summary(include_elapsed=False)


def write_atif_trajectory(trajectory: AtifTrajectory, output_path: Path) -> None:
    """Atomically write one self-contained ATIF document."""

    if in_journal_store(output_path):
        raise ValueError("Export destination must be outside the journal store.")
    payload = json.dumps(trajectory.to_json_dict(), ensure_ascii=False, indent=2) + "\n"
    atomic_write_bytes(output_path, payload.encode("utf-8"))
