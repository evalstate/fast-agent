from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path  # noqa: TC003 - runtime type hints on _process_stream
from typing import TYPE_CHECKING, Any, Literal

import httpx2
from openai import APIError
from openai.types.responses import (
    Response,
    ResponseError,
    ResponseErrorEvent,
    ResponseFailedEvent,
    ResponseReasoningSummaryTextDeltaEvent,
    ResponseReasoningTextDeltaEvent,
)

from fast_agent.core.logging.json_serializer import snapshot_json_value
from fast_agent.event_progress import ProgressAction
from fast_agent.llm.provider.openai.responses_events import (
    is_responses_failure_event,
    is_responses_reasoning_delta_event,
)
from fast_agent.llm.provider.openai.streaming_utils import (
    ResponsesStreamingBaseMixin,
    ResponsesStreamState,
)
from fast_agent.llm.provider.openai.tool_event_helpers import (
    ResponsesLifecycleEventInfo,
    item_is_responses_tool,
    responses_event_item_id,
    responses_item_tool_use_id,
    responses_item_type,
    responses_lifecycle_event_info,
    responses_tool_name,
    responses_tool_use_id,
    tool_event_payload,
)
from fast_agent.llm.provider.openai.tool_stream_state import OpenAIToolStreamState  # noqa: TC001
from fast_agent.llm.provider.streaming_timeouts import ToolInputRunawayError
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.tool_activity_presentation import (
    ToolActivityFamily,
    build_tool_activity_presentation,
    tool_activity_status_text,
)
from fast_agent.utils.reasoning_chunk_join import (
    ReasoningTextAccumulator,
    join_reasoning_summary_parts,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fast_agent.llm.tool_tracking import ToolKind

_ARGUMENT_DELTA_EVENT_TYPES = {
    "response.function_call_arguments.delta",
    "response.custom_tool_call_input.delta",
    "response.mcp_call_arguments.delta",
}
type _ResponsesToolKind = Literal["tool", "server_tool", "web_search"]
_DEFAULT_TOOL_KIND: _ResponsesToolKind = "tool"
_SAFETY_BUFFERING_NOTICE = (
    "Codex is safety-buffering this request. Waiting for the original stream to continue.\n\n"
)
_TOOL_KIND_BY_ACTIVITY_FAMILY: dict[ToolActivityFamily, _ResponsesToolKind] = {
    "web_search": "web_search",
    "remote_tool": "server_tool",
    "remote_tool_listing": "server_tool",
    "remote_tool_search": "server_tool",
}


@dataclass(slots=True)
class _ResponsesStreamState(ResponsesStreamState):
    reasoning_summary_parts: dict[tuple[int | str, int], ReasoningTextAccumulator] = field(
        default_factory=dict
    )
    tool_input_limit: int | None = None
    tool_input_deltas: dict[object, list[int]] = field(default_factory=dict)
    safety_buffered: bool = False


def _preview_json_like(value: Any) -> str | None:
    normalized = snapshot_json_value(value)
    if normalized is None:
        return None
    if normalized in ({}, []):
        return None
    preview = normalized.strip() if isinstance(normalized, str) else json.dumps(normalized)
    if not preview:
        return None
    if len(preview) > 120:
        return f"{preview[:117]}..."
    return preview


def _mcp_call_output_chunk(output: Any) -> str | None:
    return _preview_json_like(output)


def _tool_search_arguments_chunk(arguments: Any) -> str | None:
    return _preview_json_like(arguments)


def _tool_progress_chunk(item: Any, *, family: ToolActivityFamily) -> str | None:
    item_type = responses_item_type(item)
    if item_type == "tool_search_call":
        return _tool_search_arguments_chunk(getattr(item, "arguments", None)) or (
            tool_activity_status_text(family=family, status="in_progress")
        )
    if item_type in {"web_search_call", "mcp_list_tools"}:
        return tool_activity_status_text(family=family, status="in_progress")
    if item_type == "mcp_call":
        arguments = getattr(item, "arguments", None)
        return arguments if isinstance(arguments, str) and arguments else None
    return None


def _responses_stream_failure(event: object) -> APIError:
    body: dict[str, object] = {}
    match event:
        case ResponseFailedEvent(response=Response(error=ResponseError() as error)):
            body = {
                "message": error.message,
                "code": error.code,
                "param": error.param,
                "type": error.type,
            }
        case ResponseErrorEvent():
            # A flat event's type is the event discriminator, not an API error type.
            body = {"message": event.message, "code": event.code, "param": event.param}
    body = {key: value for key, value in body.items() if value}
    message = str(body.setdefault("message", "Responses stream failed."))
    return APIError(
        message,
        request=httpx2.Request("POST", "https://responses.invalid/responses"),
        body=body,
    )


class ResponsesStreamingMixin(ResponsesStreamingBaseMixin):
    if TYPE_CHECKING:
        verb: str | ProgressAction | None

        def _get_model_params(self, model_name: str | None) -> Any: ...

    def _tool_input_stream_delta_limit(self, model: str) -> int | None:
        get_params = getattr(self, "_get_model_params", None)
        params = get_params(model) if callable(get_params) else None
        limit = getattr(params, "tool_input_stream_delta_limit", None)
        return limit if isinstance(limit, int) else None

    def _observe_response_headers(self, headers: Mapping[str, str]) -> None:
        """Response headers from HTTP, or relayed in WebSocket metadata events."""
        del headers

    def _handle_safety_buffering_event(
        self,
        event: Any,
        *,
        model: str,
    ) -> bool:
        """Log and announce safety buffering; return True when the event carried it."""
        buffering = snapshot_json_value(getattr(event, "safety_buffering", None))
        if not isinstance(buffering, dict) or not buffering:
            return False

        reasons = buffering.get("reasons")
        use_cases = buffering.get("use_cases")
        retry_model = buffering.get("retry_model") or buffering.get("faster_model")
        normalized_reasons = (
            [reason for reason in reasons if isinstance(reason, str)]
            if isinstance(reasons, list)
            else None
        )
        normalized_use_cases = (
            [use_case for use_case in use_cases if isinstance(use_case, str)]
            if isinstance(use_cases, list)
            else None
        )
        self.logger.warning(
            "Codex response is safety buffered",
            data={
                "model": model,
                "agent_name": self.name,
                "chat_turn": self.chat_turn(),
                "reasons": normalized_reasons,
                "use_cases": normalized_use_cases,
                "retry_model": retry_model if isinstance(retry_model, str) else None,
            },
        )
        self._notify_stream_listeners(StreamChunk(text=_SAFETY_BUFFERING_NOTICE, is_reasoning=True))
        return True

    def _tool_kind_for_responses_item(
        self,
        *,
        item_type: str | None,
        tool_name: str,
    ) -> ToolKind:
        family = self._tool_family_for_responses_item(
            item_type=item_type,
            tool_name=tool_name,
        )
        return _TOOL_KIND_BY_ACTIVITY_FAMILY.get(family, _DEFAULT_TOOL_KIND)

    def _handle_responses_output_item_added(
        self,
        *,
        event: Any,
        tool_state: OpenAIToolStreamState,
        notified_tool_indices: set[int],
        model: str,
        notified_tool_use_ids: set[str] | None = None,
    ) -> bool:
        item = getattr(event, "item", None)
        if not item_is_responses_tool(item):
            return False
        item_type = responses_item_type(item) or "tool"
        tool_name = responses_tool_name(item)

        index = getattr(event, "output_index", None)
        item_id = responses_event_item_id(event, item)

        tool_info = tool_state.register(
            tool_use_id=responses_tool_use_id(item, index, item_id),
            name=tool_name,
            index=index,
            item_id=item_id,
            item_type=item_type,
            kind=self._tool_kind_for_responses_item(
                item_type=item_type,
                tool_name=tool_name,
            ),
        )
        tool_info.argument_snapshot_present = (
            item_type == "mcp_call"
            and isinstance(getattr(item, "arguments", None), str)
            and bool(getattr(item, "arguments", None))
        )
        family = self._tool_family_for_responses_item(
            item_type=item_type,
            tool_name=tool_name,
        )
        display_chunk = _tool_progress_chunk(item, family=family)
        display_name = build_tool_activity_presentation(
            tool_name=tool_name,
            family=family,
            phase="call",
        ).display_name
        payload = tool_event_payload(
            tool_name=tool_info.tool_name,
            tool_use_id=tool_info.tool_use_id,
            index=index if index is not None else -1,
            family=family,
            phase="call",
            chunk=display_chunk,
        )
        if index is None:
            payload["index"] = None
        payload["tool_display_name"] = display_name
        self._emit_tool_lifecycle_notification(
            event_type="start",
            payload=payload,
            tool_info=tool_info,
            model=model,
            notified_tool_indices=notified_tool_indices,
            notified_tool_use_ids=notified_tool_use_ids,
            index=index,
        )
        return True

    def _handle_responses_argument_delta(
        self,
        *,
        event: Any,
        tool_state: OpenAIToolStreamState,
    ) -> bool:
        index = getattr(event, "output_index", None)
        item_id = responses_event_item_id(event)
        tool_info = tool_state.resolve_open(index=index, item_id=item_id)
        if tool_info is not None and tool_info.item_type == "mcp_call":
            event_name = (
                "replace"
                if (
                    not tool_info.argument_delta_received
                    and not tool_info.argument_snapshot_present
                )
                else "delta"
            )
            tool_info.argument_delta_received = True
        else:
            event_name = "delta"

        if tool_info is None:
            payload = {
                "tool_name": None,
                "tool_use_id": None,
                "index": index if index is not None else -1,
                "chunk": getattr(event, "delta", None),
            }
            if index is None:
                payload["index"] = None
        else:
            payload = tool_event_payload(
                tool_name=tool_info.tool_name,
                tool_use_id=tool_info.tool_use_id,
                index=index if index is not None else -1,
                family=self._tool_family_for_responses_item(
                    item_type=tool_info.item_type,
                    tool_name=tool_info.tool_name,
                ),
                phase="call",
                chunk=getattr(event, "delta", None),
            )
            if index is None:
                payload["index"] = None
        self._notify_tool_stream_listeners(event_name, payload)
        return True

    def _resolve_lifecycle_tool_info(
        self,
        *,
        event_info: ResponsesLifecycleEventInfo,
        event_index: int | None,
        event_item_id: str | None,
        tool_state: OpenAIToolStreamState,
    ) -> Any:
        tool_info = tool_state.resolve_open(index=event_index, item_id=event_item_id)
        if tool_info is not None:
            return tool_info
        if tool_state.is_completed(index=event_index, item_id=event_item_id):
            return None

        fallback_index = event_index if event_index is not None else -1
        return tool_state.register(
            tool_use_id=event_item_id or f"{event_info.tool_name}-{fallback_index}",
            name=event_info.tool_name,
            index=fallback_index,
            item_id=event_item_id,
            item_type=event_info.item_type,
            kind=self._tool_kind_for_responses_item(
                item_type=event_info.item_type,
                tool_name=event_info.tool_name,
            ),
        )

    def _handle_responses_tool_lifecycle_event(
        self,
        *,
        event: Any,
        event_info: ResponsesLifecycleEventInfo,
        tool_state: OpenAIToolStreamState,
        notified_tool_indices: set[int],
        model: str,
        notified_tool_use_ids: set[str] | None = None,
    ) -> bool:
        event_index = getattr(event, "output_index", None)
        event_item_id = responses_event_item_id(event)
        tool_info = self._resolve_lifecycle_tool_info(
            event_info=event_info,
            event_index=event_index,
            event_item_id=event_item_id,
            tool_state=tool_state,
        )
        if tool_info is None:
            return True

        index = tool_info.index if tool_info.index is not None else -1
        tool_use_id = tool_info.tool_use_id
        tool_name = tool_info.tool_name or event_info.tool_name
        status = event_info.status
        family = self._tool_family_for_responses_item(
            item_type=tool_info.item_type,
            tool_name=tool_name,
        )
        payload = tool_event_payload(
            tool_name=tool_name,
            tool_use_id=tool_use_id,
            index=index,
            family=family,
            phase="call",
            status=status,
            chunk=tool_activity_status_text(family=family, status=status) or None,
        )
        self._notify_tool_stream_listeners("status", payload)

        if event_info.lifecycle == "start" and not tool_info.start_notified:
            self._emit_tool_lifecycle_notification(
                event_type="start",
                payload=payload,
                tool_info=tool_info,
                model=model,
                notified_tool_indices=notified_tool_indices,
                notified_tool_use_ids=notified_tool_use_ids,
                index=index,
            )

        if event_info.lifecycle != "stop":
            return True

        if tool_info.item_type == "mcp_call":
            tool_info.awaiting_output_item_done = True
            tool_state.close(
                index=index,
                tool_use_id=tool_use_id,
                item_id=event_item_id,
            )
            return True

        self._emit_tool_lifecycle_notification(
            event_type="stop",
            payload=payload,
            tool_info=tool_info,
            model=model,
            notified_tool_indices=notified_tool_indices,
            notified_tool_use_ids=notified_tool_use_ids,
            index=index,
        )
        tool_state.close(index=index, tool_use_id=tool_use_id, item_id=event_item_id)
        return True

    def _handle_responses_output_item_done(
        self,
        *,
        event: Any,
        tool_state: OpenAIToolStreamState,
        notified_tool_indices: set[int],
        model: str,
        notified_tool_use_ids: set[str] | None = None,
    ) -> bool:
        item = getattr(event, "item", None)
        if not item_is_responses_tool(item):
            return False

        index = getattr(event, "output_index", None)
        item_id = responses_event_item_id(event, item)
        tool_use_id = responses_item_tool_use_id(item)
        tool_info = tool_state.resolve(
            index=index,
            tool_use_id=tool_use_id,
            item_id=item_id,
        )
        was_already_completed = tool_info is not None and tool_state.is_completed(
            index=index,
            tool_use_id=tool_use_id,
            item_id=item_id,
        )
        tool_info = (
            tool_state.close(
                index=index,
                tool_use_id=tool_use_id,
                item_id=item_id,
            )
            or tool_info
        )
        if tool_info is None:
            return True

        tool_name = responses_tool_name(item)
        tool_use_id = tool_use_id or tool_info.tool_use_id
        if index is None:
            index = tool_info.index if tool_info.index is not None else -1
        item_type = tool_info.item_type if tool_info else responses_item_type(item)
        family = self._tool_family_for_responses_item(
            item_type=item_type if isinstance(item_type, str) else None,
            tool_name=tool_name,
        )
        stop_payload = tool_event_payload(
            tool_name=tool_name,
            tool_use_id=tool_use_id,
            index=index,
            family=family,
            phase="result" if family == "remote_tool" else "call",
        )
        if item_type == "tool_search_call":
            self._notify_tool_stream_listeners(
                "replace",
                {
                    **stop_payload,
                    "chunk": tool_activity_status_text(
                        family=family,
                        status=str(getattr(item, "status", None) or "completed"),
                    ),
                },
            )
        elif item_type == "mcp_call":
            tool_info.awaiting_output_item_done = False
            result_chunk = _mcp_call_output_chunk(getattr(item, "output", None))
            if result_chunk is not None:
                self._notify_tool_stream_listeners(
                    "replace",
                    {
                        **stop_payload,
                        "chunk": result_chunk,
                    },
                )

        if was_already_completed and tool_info.stop_notified:
            return True

        self._emit_tool_lifecycle_notification(
            event_type="stop",
            payload=stop_payload,
            tool_info=tool_info,
            model=model,
            notified_tool_indices=notified_tool_indices,
            notified_tool_use_ids=notified_tool_use_ids,
            index=index,
        )
        return True

    async def _handle_responses_reasoning_delta(
        self,
        *,
        event: object,
        event_type: str | None,
        reasoning_segments: ReasoningTextAccumulator,
        reasoning_summary_parts: dict[tuple[int | str, int], ReasoningTextAccumulator],
        reasoning_chars: int,
        model: str,
    ) -> tuple[bool, int]:
        if isinstance(event, ResponseReasoningSummaryTextDeltaEvent):
            delta = event.delta
            output_index = event.output_index
            item_id = event.item_id
            summary_index = event.summary_index
        elif isinstance(event, ResponseReasoningTextDeltaEvent):
            delta = event.delta
            output_index = item_id = summary_index = None
        elif is_responses_reasoning_delta_event(event_type):
            # Legacy aliases and untyped provider events may omit the indexes.
            payload = snapshot_json_value(event)
            if not isinstance(payload, dict):
                return True, reasoning_chars
            delta = payload.get("delta")
            output_index = payload.get("output_index")
            item_id = payload.get("item_id")
            summary_index = payload.get("summary_index")
        else:
            return False, reasoning_chars

        if not isinstance(delta, str) or not delta:
            return True, reasoning_chars

        # Output positions identify items within this stream. Some gateways rotate
        # item_id on every delta, which must not create artificial summary parts.
        # Keep the string ID fallback separate from integer output positions.
        item_key = output_index if isinstance(output_index, int) else item_id
        starts_new_part = False
        if isinstance(item_key, (int, str)) and isinstance(summary_index, int):
            part_key = (item_key, summary_index)
            part = reasoning_summary_parts.get(part_key)
            if part is None:
                part = ReasoningTextAccumulator()
                reasoning_summary_parts[part_key] = part
                starts_new_part = bool(reasoning_segments.text())
            part.append(delta)

        stream_delta = f"\n\n{delta.lstrip('\r\n')}" if starts_new_part else delta
        reasoning_chars = await self._emit_reasoning_delta(
            stream_delta,
            progress_model=f"{model} (summary)",
            reasoning_segments=reasoning_segments,
            reasoning_chars=reasoning_chars,
        )
        return True, reasoning_chars

    def _handle_responses_tool_stream_event(
        self,
        *,
        event: Any,
        event_type: str | None,
        tool_state: OpenAIToolStreamState,
        notified_tool_indices: set[int],
        notified_tool_use_ids: set[str],
        model: str,
    ) -> bool:
        if event_type == "response.output_item.added":
            self._handle_responses_output_item_added(
                event=event,
                tool_state=tool_state,
                notified_tool_indices=notified_tool_indices,
                notified_tool_use_ids=notified_tool_use_ids,
                model=model,
            )
            return True

        if event_type in _ARGUMENT_DELTA_EVENT_TYPES:
            self._handle_responses_argument_delta(
                event=event,
                tool_state=tool_state,
            )
            return True

        lifecycle_event_info = responses_lifecycle_event_info(event_type)
        if lifecycle_event_info is not None:
            self._handle_responses_tool_lifecycle_event(
                event=event,
                event_info=lifecycle_event_info,
                tool_state=tool_state,
                notified_tool_indices=notified_tool_indices,
                notified_tool_use_ids=notified_tool_use_ids,
                model=model,
            )
            return True

        if event_type == "response.output_item.done":
            self._handle_responses_output_item_done(
                event=event,
                tool_state=tool_state,
                notified_tool_indices=notified_tool_indices,
                notified_tool_use_ids=notified_tool_use_ids,
                model=model,
            )
            return True

        return False

    def _check_tool_input_runaway(
        self,
        event: Any,
        *,
        tool_state: OpenAIToolStreamState,
        counters: dict[object, list[int]],
        limit: int,
    ) -> None:
        """Count one tool-input delta and raise once a single call exceeds ``limit``."""
        index = getattr(event, "output_index", None)
        item_id = responses_event_item_id(event)
        key: object = item_id if item_id is not None else index
        delta = getattr(event, "delta", None)
        text = delta if isinstance(delta, str) else ""
        counts = counters.setdefault(key, [0, 0, 0])  # deltas, chars, whitespace-only
        counts[0] += 1
        counts[1] += len(text)
        counts[2] += bool(text) and not text.strip()
        if counts[0] <= limit:
            return
        tool_info = tool_state.resolve_open(index=index, item_id=item_id)
        tool_name = tool_info.tool_name if tool_info is not None else None
        error = ToolInputRunawayError(
            tool_name=tool_name,
            limit=limit,
            deltas=counts[0],
            chars=counts[1],
            whitespace_only_deltas=counts[2],
        )
        self.logger.error(
            "Runaway tool input stream abandoned",
            data={
                "tool_name": tool_name,
                "event_type": getattr(event, "type", None),
                "limit": limit,
                "deltas": counts[0],
                "chars": counts[1],
                "whitespace_only_deltas": counts[2],
                "tail_whitespace_only": not text.strip(),
            },
        )
        raise error

    async def _handle_responses_stream_event(
        self,
        event: Any,
        model: str,
        state: _ResponsesStreamState,
    ) -> None:
        event_type = getattr(event, "type", None)
        if state.tool_input_limit is not None and event_type in _ARGUMENT_DELTA_EVENT_TYPES:
            self._check_tool_input_runaway(
                event,
                tool_state=state.tool_state,
                counters=state.tool_input_deltas,
                limit=state.tool_input_limit,
            )
        # Buffered streams repeat ``safety_buffering`` on every event; announce once.
        if not state.safety_buffered:
            state.safety_buffered = self._handle_safety_buffering_event(event, model=model)
        if event_type == "codex.response.metadata":
            # Codex relays HTTP response headers (e.g. turn state) over WebSockets.
            headers = snapshot_json_value(getattr(event, "headers", None))
            if isinstance(headers, dict):
                self._observe_response_headers(
                    {name: value for name, value in headers.items() if isinstance(value, str)}
                )
        state.record_stream_event(event, event_type)
        if event_type == "response.compaction.compacting" or (
            event_type == "response.output_item.added"
            and responses_item_type(getattr(event, "item", None)) == "compaction"
        ):
            # Compaction emits no text deltas; surface it as COMPACTING progress.
            await self._emit_streaming_progress(
                model,
                state.estimated_tokens,
                type=(
                    ProgressAction.COMPACTING_CHECKPOINT
                    if self.verb == ProgressAction.COMPACTING_CHECKPOINT
                    else ProgressAction.COMPACTING_IN_REQUEST
                ),
            )

        handled, state.reasoning_chars = await self._handle_responses_reasoning_delta(
            event=event,
            event_type=event_type,
            reasoning_segments=state.reasoning_segments,
            reasoning_summary_parts=state.reasoning_summary_parts,
            reasoning_chars=state.reasoning_chars,
            model=model,
        )
        if handled:
            return
        if self._handle_stream_text_delta_event(event, event_type, model, state):
            return
        if self._handle_stream_terminal_event(event, event_type, state):
            return
        if is_responses_failure_event(event_type):
            raise _responses_stream_failure(event)
        self._handle_responses_tool_stream_event(
            event=event,
            event_type=event_type,
            tool_state=state.tool_state,
            notified_tool_indices=state.notified_tool_indices,
            notified_tool_use_ids=state.notified_tool_use_ids,
            model=model,
        )

    async def _process_stream(
        self, stream: Any, model: str, capture_filename: Path | None
    ) -> tuple[Any, list[str]]:
        state = _ResponsesStreamState(tool_input_limit=self._tool_input_stream_delta_limit(model))
        await self._consume_responses_stream(
            state=state,
            stream=stream,
            capture_filename=capture_filename,
            model=model,
            handle_event=lambda event: self._handle_responses_stream_event(event, model, state),
        )
        final_response = await self._finalize_responses_stream(
            stream=stream,
            state=state,
            model=model,
            fetch_failure_message="Failed to fetch final Responses payload",
            use_exc_info_on_fetch_failure=True,
        )
        self._emit_deferred_mcp_result_notifications(
            final_response=final_response,
            tool_state=state.tool_state,
            model=model,
        )
        reasoning_parts = [
            part.text() for part in state.reasoning_summary_parts.values() if part.text()
        ]
        if reasoning_parts:
            summary_text = join_reasoning_summary_parts(reasoning_parts)
            return final_response, [summary_text] if summary_text else []
        return final_response, state.reasoning_segments.parts()

    def _emit_deferred_mcp_result_notifications(
        self,
        *,
        final_response: Any,
        tool_state: OpenAIToolStreamState,
        model: str,
    ) -> None:
        for index, item in enumerate(getattr(final_response, "output", []) or []):
            if responses_item_type(item) != "mcp_call":
                continue
            tool_use_id = responses_item_tool_use_id(item)
            item_id = responses_event_item_id(None, item)
            tool_info = tool_state.resolve(
                index=index,
                tool_use_id=tool_use_id,
                item_id=item_id,
            )
            if (
                tool_info is None
                or not tool_info.awaiting_output_item_done
                or tool_info.stop_notified
            ):
                continue
            tool_name = responses_tool_name(item)
            stop_payload = tool_event_payload(
                tool_name=tool_name,
                tool_use_id=tool_use_id,
                index=index,
                family="remote_tool",
                phase="result",
            )
            result_chunk = _mcp_call_output_chunk(getattr(item, "output", None))
            if result_chunk is not None:
                self._notify_tool_stream_listeners(
                    "replace",
                    {
                        **stop_payload,
                        "chunk": result_chunk,
                    },
                )
            self._emit_tool_lifecycle_notification(
                event_type="stop",
                payload=stop_payload,
                tool_info=tool_info,
                model=model,
            )
            tool_info.awaiting_output_item_done = False
