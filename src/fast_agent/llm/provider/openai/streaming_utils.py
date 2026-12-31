from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path  # noqa: TC003 - runtime type hints on streaming mixin
from typing import TYPE_CHECKING, Any, Protocol

from openai.types.responses import ResponseTextDeltaEvent

from fast_agent.event_progress import ProgressAction
from fast_agent.llm.provider.openai._stream_capture import (
    save_stream_chunk as _save_stream_chunk,
)
from fast_agent.llm.provider.openai.responses_events import (
    is_responses_terminal_event,
    is_responses_text_delta_event,
)
from fast_agent.llm.provider.openai.tool_event_helpers import (
    ToolStreamLifecycleEvent,
    fallback_tool_spec,
    item_is_responses_tool,
    item_type_is_responses_function_tool_call,
    responses_item_tool_use_id,
    responses_item_type,
    responses_tool_name,
    tool_event_payload,
    tool_family_for_item_type,
    tool_stream_log_record,
)
from fast_agent.llm.provider.openai.tool_notifications import OpenAIToolNotificationMixin
from fast_agent.llm.provider.openai.tool_stream_state import (
    OpenAIToolStreamEntry,
    OpenAIToolStreamState,
)
from fast_agent.llm.stream_types import StreamChunk
from fast_agent.llm.tool_call_errors import format_incomplete_tool_call_error
from fast_agent.llm.usage_tracking import current_inference
from fast_agent.tool_activity_presentation import ToolActivityFamily  # noqa: TC001
from fast_agent.utils.reasoning_chunk_join import (
    ReasoningTextAccumulator,
    normalize_reasoning_delta,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from fast_agent.core.logging.logger import Logger
    from fast_agent.llm.provider.openai.responses_repetition import ResponsesRepetitionMonitor

CompletedOutputItem = tuple[int | None, int, Any]
"""An item observed on ``response.output_item.done``: (output_index, sequence, item)."""


@dataclass(slots=True)
class ResponsesStreamState:
    """Shared per-stream state across Responses and OpenResponses streaming loops."""

    estimated_tokens: int = 0
    reasoning_chars: int = 0
    reasoning_segments: ReasoningTextAccumulator = field(
        default_factory=lambda: ReasoningTextAccumulator(normalizer=normalize_reasoning_delta)
    )
    tool_state: OpenAIToolStreamState = field(default_factory=OpenAIToolStreamState)
    notified_tool_indices: set[int] = field(default_factory=set)
    notified_tool_use_ids: set[str] = field(default_factory=set)
    final_response: Any | None = None
    completed_output_items: list[CompletedOutputItem] = field(default_factory=list)
    stream_event_index: int = 0
    monitor: ResponsesRepetitionMonitor | None = None

    def record_stream_event(self, event: Any, event_type: object) -> None:
        if event_type == "response.output_item.done":
            record_completed_output_item(
                self.completed_output_items,
                event,
                fallback_sequence=self.stream_event_index,
            )
        self.stream_event_index += 1


def record_completed_output_item(
    completed_output_items: list[CompletedOutputItem],
    event: Any,
    *,
    fallback_sequence: int,
) -> None:
    """Remember a completed output item so an empty terminal payload can be rebuilt.

    ``output_index`` and ``sequence_number`` are both optional on the wire, so
    ``fallback_sequence`` (a stream-position counter) keeps ordering deterministic
    when the provider omits them.
    """
    item = getattr(event, "item", None)
    if item is None:
        return

    output_index = getattr(event, "output_index", None)
    sequence_number = getattr(event, "sequence_number", None)
    completed_output_items.append(
        (
            output_index if isinstance(output_index, int) else None,
            sequence_number if isinstance(sequence_number, int) else fallback_sequence,
            item,
        )
    )


def _reconstruct_empty_response_output(
    final_response: Any,
    completed_output_items: Sequence[CompletedOutputItem],
) -> tuple[Any, bool]:
    """Rebuild ``output`` from streamed items when the terminal payload arrives empty.

    Returns the (possibly copied) response and whether reconstruction happened.
    """
    if getattr(final_response, "output", None) or not completed_output_items:
        return final_response, False

    reconstructed = copy.copy(final_response)
    reconstructed.output = [
        item
        for _output_index, _sequence, item in sorted(
            completed_output_items,
            key=lambda entry: (entry[0] is None, entry[0] or 0, entry[1]),
        )
    ]
    return reconstructed, True


class ToolFallbackEmitter(Protocol):
    def __call__(
        self,
        output_items: list[Any],
        notified_indices: set[int],
        *,
        model: str,
    ) -> None: ...


class IncompleteToolEntry(Protocol):
    @property
    def tool_name(self) -> str: ...

    @property
    def tool_use_id(self) -> str: ...


def finalize_stream_response(
    *,
    final_response: Any,
    model: str,
    agent_name: str | None,
    chat_turn: Callable[[], int],
    logger: Logger,
    notified_tool_indices: set[int],
    emit_tool_fallback: ToolFallbackEmitter,
) -> None:
    usage = getattr(final_response, "usage", None)
    if usage:
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
        token_str = str(output_tokens).rjust(5)
        data = {
            "progress_action": ProgressAction.STREAMING,
            "model": model,
            "agent_name": agent_name,
            "chat_turn": chat_turn(),
            "details": token_str.strip(),
        }
        logger.info("Streaming progress", data=data)
        logger.info(
            f"Streaming complete - Model: {model}, Input tokens: {input_tokens}, Output tokens: {output_tokens}"
        )

    output_items = list(getattr(final_response, "output", []) or [])
    emit_tool_fallback(output_items, notified_tool_indices, model=model)


def validate_incomplete_tool_entries(
    *,
    incomplete_entries: Sequence[IncompleteToolEntry],
    final_response: Any,
    logger: Logger,
) -> None:
    if not incomplete_entries:
        return

    incomplete_tools = [f"{entry.tool_name}:{entry.tool_use_id}" for entry in incomplete_entries]
    response_status = getattr(final_response, "status", None)
    log_method = logger.warning if response_status == "incomplete" else logger.error
    log_method(
        "Tool call streaming incomplete - started but never finished",
        data={
            "incomplete_tools": incomplete_tools,
            "tool_count": len(incomplete_entries),
            "response_status": response_status,
        },
    )
    if response_status != "incomplete":
        raise RuntimeError(format_incomplete_tool_call_error(incomplete_tools))


async def fetch_and_finalize_stream_response(
    *,
    stream: Any,
    final_response: Any | None,
    fetch_failure_message: str,
    use_exc_info_on_fetch_failure: bool,
    incomplete_entries: Sequence[IncompleteToolEntry],
    model: str,
    agent_name: str | None,
    chat_turn: Callable[[], int],
    logger: Logger,
    notified_tool_indices: set[int],
    emit_tool_fallback: ToolFallbackEmitter,
    completed_output_items: Sequence[CompletedOutputItem] = (),
) -> Any:
    if final_response is None:
        try:
            final_response = await stream.get_final_response()
        except Exception as exc:
            if use_exc_info_on_fetch_failure:
                logger.warning(fetch_failure_message, exc_info=exc)
            else:
                logger.warning(fetch_failure_message, data={"error": str(exc)})
            raise

    final_response, reconstructed_output = _reconstruct_empty_response_output(
        final_response, completed_output_items
    )
    if reconstructed_output:
        logger.warning(
            "Reconstructed empty terminal Responses output from completed stream items",
            data={
                "model": model,
                "terminal_status": getattr(final_response, "status", None),
                "completed_output_item_count": len(completed_output_items),
                "completed_output_item_types": sorted(
                    {
                        str(getattr(item, "type", "unknown"))
                        for _output_index, _sequence, item in completed_output_items
                    }
                ),
            },
        )

    validate_incomplete_tool_entries(
        incomplete_entries=incomplete_entries,
        final_response=final_response,
        logger=logger,
    )
    finalize_stream_response(
        final_response=final_response,
        model=model,
        agent_name=agent_name,
        chat_turn=chat_turn,
        logger=logger,
        notified_tool_indices=notified_tool_indices,
        emit_tool_fallback=emit_tool_fallback,
    )
    return final_response


class ResponsesStreamingBaseMixin(OpenAIToolNotificationMixin):
    """Shared streaming mechanics for OpenAI Responses and OpenResponses providers."""

    if TYPE_CHECKING:
        logger: Logger
        name: str

        def _notify_stream_listeners(self, chunk: StreamChunk) -> None: ...

        def _notify_tool_stream_listeners(
            self, event_type: str, payload: dict[str, Any] | None = None
        ) -> None: ...

        def _update_streaming_progress(
            self, content: str, model: str, estimated_tokens: int
        ) -> int: ...

        def _emit_stream_text_delta(
            self,
            *,
            text: str,
            model: str,
            estimated_tokens: int,
        ) -> int: ...

        def chat_turn(self) -> int: ...

    def _is_tool_item(self, item: Any) -> bool:
        return item_is_responses_tool(item)

    def _tool_name_from_item(self, item: Any) -> str:
        return responses_tool_name(item)

    def _tool_use_id_from_item(self, item: Any) -> str | None:
        return responses_item_tool_use_id(item)

    def _is_provider_managed_function_call(self, name: str) -> bool:
        del name
        return False

    def _tool_family_for_responses_item(
        self,
        *,
        item_type: str | None,
        tool_name: str,
    ) -> ToolActivityFamily:
        del tool_name
        return tool_family_for_item_type(item_type)

    def _log_tool_stream_event(
        self,
        *,
        model: str,
        tool_name: str | None,
        tool_use_id: str | None,
        event_type: ToolStreamLifecycleEvent,
        fallback: bool = False,
    ) -> None:
        message, data = tool_stream_log_record(
            agent_name=self.name,
            model=model,
            tool_name=tool_name,
            tool_use_id=tool_use_id,
            event_type=event_type,
            fallback=fallback,
        )
        self.logger.info(message, data=data)

    @staticmethod
    def _mark_tool_notified(
        *,
        notified_tool_indices: set[int],
        notified_tool_use_ids: set[str] | None,
        index: int | None,
        tool_use_id: str | None,
    ) -> None:
        if index is not None and index >= 0:
            notified_tool_indices.add(index)
        if notified_tool_use_ids is not None and tool_use_id:
            notified_tool_use_ids.add(tool_use_id)

    def _emit_tool_lifecycle_notification(
        self,
        *,
        event_type: ToolStreamLifecycleEvent,
        payload: dict[str, Any],
        tool_info: OpenAIToolStreamEntry,
        model: str,
        state: ResponsesStreamState | None = None,
        notified_tool_indices: set[int] | None = None,
        notified_tool_use_ids: set[str] | None = None,
        index: int | None = None,
    ) -> None:
        raw_name = payload.get("tool_name")
        raw_id = payload.get("tool_use_id")
        self._notify_tool_stream_listeners(event_type, payload)
        self._log_tool_stream_event(
            model=model,
            tool_name=raw_name if isinstance(raw_name, str) else None,
            tool_use_id=raw_id if isinstance(raw_id, str) else None,
            event_type=event_type,
        )
        if event_type == "start":
            tool_info.start_notified = True
        else:
            tool_info.stop_notified = True
        indices = state.notified_tool_indices if state is not None else notified_tool_indices
        ids = state.notified_tool_use_ids if state is not None else notified_tool_use_ids
        if indices is not None:
            self._mark_tool_notified(
                notified_tool_indices=indices,
                notified_tool_use_ids=ids,
                index=index,
                tool_use_id=raw_id if isinstance(raw_id, str) else tool_info.tool_use_id,
            )

    async def _emit_streaming_progress(
        self,
        model: str,
        new_total: int,
        type: ProgressAction = ProgressAction.STREAMING,
    ) -> None:
        """Emit a streaming progress event."""
        token_str = str(new_total).rjust(5)
        data = {
            "progress_action": type,
            "model": model,
            "agent_name": self.name,
            "chat_turn": self.chat_turn(),
            "details": token_str.strip(),
        }
        self.logger.info("Streaming progress", data=data)

    async def _emit_reasoning_delta(
        self,
        delta_text: str,
        *,
        progress_model: str,
        reasoning_segments: ReasoningTextAccumulator,
        reasoning_chars: int,
    ) -> int:
        normalized_delta = reasoning_segments.append(delta_text)
        if not normalized_delta:
            return reasoning_chars
        self._notify_stream_listeners(StreamChunk(text=normalized_delta, is_reasoning=True))
        new_total = reasoning_chars + len(normalized_delta)
        await self._emit_streaming_progress(
            model=progress_model,
            new_total=new_total,
            type=ProgressAction.THINKING,
        )
        return new_total

    def _handle_stream_text_delta_event(
        self,
        event: Any,
        event_type: object,
        model: str,
        state: ResponsesStreamState,
    ) -> bool:
        if not (
            isinstance(event, ResponseTextDeltaEvent) or is_responses_text_delta_event(event_type)
        ):
            return False
        delta = getattr(event, "delta", None)
        if isinstance(delta, str) and delta:
            state.estimated_tokens = self._emit_stream_text_delta(
                text=delta,
                model=model,
                estimated_tokens=state.estimated_tokens,
            )
        return True

    @staticmethod
    def _handle_stream_terminal_event(
        event: Any,
        event_type: object,
        state: ResponsesStreamState,
    ) -> bool:
        if not is_responses_terminal_event(event_type):
            return False
        state.final_response = getattr(event, "response", None) or state.final_response
        return True

    async def _consume_responses_stream(
        self,
        *,
        stream: Any,
        capture_filename: Path | None,
        handle_event: Callable[[Any], Awaitable[None]],
        model: str,
        state: ResponsesStreamState,
    ) -> None:
        usage = current_inference()
        guard = usage.guard if usage else None
        if guard and guard.dispatched:
            from fast_agent.llm.provider.openai.responses_repetition import (
                ResponsesRepetitionMonitor,
            )

            state.monitor = ResponsesRepetitionMonitor(structured=guard.structured)
        # The streaming mixins also run without a Responses output processor.
        observe_usage = getattr(self, "_observe_responses_stream_event_usage", None)
        async for event in stream:
            if observe_usage is not None:
                observe_usage(event, model)
            if state.monitor:
                state.monitor.observe(event)
            _save_stream_chunk(capture_filename, event)
            await handle_event(event)

    async def _finalize_responses_stream(
        self,
        *,
        stream: Any,
        state: ResponsesStreamState,
        model: str,
        fetch_failure_message: str,
        use_exc_info_on_fetch_failure: bool,
    ) -> Any:
        def emit_tool_fallback(
            output_items: list[Any],
            notified_indices: set[int],
            *,
            model: str,
        ) -> None:
            self._emit_tool_notification_fallback(
                output_items,
                notified_indices,
                model=model,
                notified_tool_use_ids=state.notified_tool_use_ids,
            )

        response = await fetch_and_finalize_stream_response(
            stream=stream,
            final_response=state.final_response,
            fetch_failure_message=fetch_failure_message,
            use_exc_info_on_fetch_failure=use_exc_info_on_fetch_failure,
            incomplete_entries=state.tool_state.incomplete(),
            model=model,
            agent_name=self.name,
            chat_turn=self.chat_turn,
            logger=self.logger,
            notified_tool_indices=state.notified_tool_indices,
            emit_tool_fallback=emit_tool_fallback,
            completed_output_items=state.completed_output_items,
        )
        if monitor := state.monitor:
            monitor.finish(response)
            usage = current_inference()
            if usage and usage.guard:
                usage.guard.visible_match = monitor.visible_match
                usage.guard.stream_veto = monitor.stream_veto
                usage.guard.unsafe_replay |= monitor.unsafe_replay
        return response

    def _emit_tool_notification_fallback(
        self,
        output_items: list[Any],
        notified_indices: set[int],
        *,
        model: str,
        notified_tool_use_ids: set[str] | None = None,
    ) -> None:
        """Emit start/stop notifications when streaming metadata was missing."""
        if not output_items:
            return

        for index, item in enumerate(output_items):
            if index in notified_indices:
                continue
            if not self._is_tool_item(item):
                continue

            tool_name, tool_use_id, family = fallback_tool_spec(item, index)
            if notified_tool_use_ids is not None and tool_use_id in notified_tool_use_ids:
                continue
            item_type = responses_item_type(item)
            if item_type_is_responses_function_tool_call(
                item_type
            ) and self._is_provider_managed_function_call(tool_name):
                family = self._tool_family_for_responses_item(
                    item_type=item_type,
                    tool_name=tool_name,
                )
            payload = tool_event_payload(
                tool_name=tool_name,
                tool_use_id=tool_use_id,
                index=index,
                family=family,
                phase="call",
            )
            self._emit_fallback_tool_notification_event(
                tool_name=tool_name,
                tool_use_id=tool_use_id,
                index=index,
                model=model,
                payload=payload,
            )
