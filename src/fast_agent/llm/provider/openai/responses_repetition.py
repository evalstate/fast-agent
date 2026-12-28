"""Observe raw Responses events without using display text or SDK accumulators."""

from dataclasses import dataclass
from typing import Any

from fast_agent.llm.provider.openai.responses_events import (
    RESPONSES_TERMINAL_EVENT_TYPES,
    RESPONSES_TEXT_DELTA_EVENT_TYPES,
)
from fast_agent.llm.provider.openai.responses_output import raw_response_output_text
from fast_agent.llm.provider.openai.responses_websocket import is_responses_websocket_headers_frame
from fast_agent.llm.repetition import RepetitionDetected
from fast_agent.llm.repetition_detector import RepetitionDetector, RepetitionMatch

_REASONING_DELTA = "response.reasoning_text.delta"
_TEXT_DONE = ("response.output_text.done", "response.text.done")
_NEUTRAL_EVENTS = (
    "ping",
    "heartbeat",
    "response.usage",
    "codex.response.metadata",
    "response.created",
    "response.in_progress",
    "response.queued",
)
_BOUNDARIES = (
    "response.output_item.added",
    "response.output_item.done",
    "response.content_part.added",
    "response.content_part.done",
    "response.reasoning_text.done",
)
_REASONING_PARTS = ("reasoning", "reasoning_text", "summary_text", "encrypted_reasoning")


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _incomplete_reason(response: Any) -> Any:
    return _get(_get(response, "incomplete_details"), "reason")


def _unsafe_payload(obj: Any) -> bool:
    moderation = _get(obj, "moderation")
    return (
        any(
            _get(obj, key)
            for key in ("error", "error_message", "refusal", "tool_calls", "function_call")
        )
        or _get(obj, "status") in ("failed", "cancelled", "canceled")
        or _incomplete_reason(obj) in ("content_filter", "safety", "steered")
        or any(
            _get(result, "flagged") or _get(result, "type") == "error"
            for result in (_get(moderation, "input"), _get(moderation, "output"))
        )
    )


@dataclass(slots=True)
class _Run:
    key: tuple[bool, int | None, str | None, int]
    detector: RepetitionDetector
    received: int = 0


class ResponsesRepetitionMonitor:
    """Monitor a single dispatch. Only genuine deltas enter the detector."""

    def __init__(self, *, structured: bool) -> None:
        self._structured = structured
        self._run: _Run | None = None
        self._visible = False
        self._terminal = False
        self._length = False
        self.unsafe_replay = False
        self.visible_match: dict[str, int] | None = None

    @property
    def stream_veto(self) -> str | None:
        if self.unsafe_replay:
            return "unsafe_replay"
        if self._visible:
            return "visible_content"
        return None if self._length else "not_max_output_tokens"

    def observe(self, event: Any) -> None:
        if self.unsafe_replay:
            return

        # The whole event must be safe before a delta or a pending tail can match.
        event_type = _get(event, "type")
        if not isinstance(event_type, str) and is_responses_websocket_headers_frame(event):
            return
        if (response := _get(event, "response")) is not None:
            self._inspect_response(response)
        self._inspect_item(_get(event, "item"))
        self._inspect_part(_get(event, "part"))
        if self.unsafe_replay or _unsafe_payload(event) or not isinstance(event_type, str):
            self._disable_replay()
            return

        if event_type in RESPONSES_TERMINAL_EVENT_TYPES:
            # Defer the tail check until finish can check the final response too.
            self._terminal = True
        elif event_type in _NEUTRAL_EVENTS:
            return
        elif event_type.startswith("response.reasoning_summary") or event_type == (
            "response.reasoning.delta"
        ):
            # Summaries and aliases are neither deltas nor proof of a normal run end.
            if not self._terminal:
                self._run = None
        elif event_type == _REASONING_DELTA:
            if not self._terminal:
                self._feed(event, reasoning=True)
        elif event_type in RESPONSES_TEXT_DELTA_EVENT_TYPES:
            self._visible |= bool(_get(event, "delta"))
            if not self._terminal:
                self._feed(event, reasoning=False)
        elif event_type in _TEXT_DONE or event_type == "response.output_text.annotation.added":
            self._visible |= bool(_get(event, "text")) or event_type.endswith(".added")
            if not self._terminal:
                self._end()
        elif event_type.startswith("response.audio."):
            self._visible = True
            if not self._terminal:
                self._end()
        elif event_type in _BOUNDARIES:
            if not self._terminal:
                self._end()
        else:
            # Tool lifecycle events, refusals, failures, and unknown extensions
            # are not evidence that it is safe to discard this attempt.
            self._disable_replay()

    def finish(self, response: Any) -> None:
        """Check final output before flushing the last genuine delta run."""
        self._terminal = True
        self._inspect_response(response)
        self._length = (
            _get(response, "status") == "incomplete"
            and _incomplete_reason(response) == "max_output_tokens"
        )
        if not self.unsafe_replay:
            self._end()

    def _disable_replay(self) -> None:
        self.unsafe_replay = True
        self._run = None

    def _inspect_response(self, response: Any) -> None:
        if _unsafe_payload(response):
            self._disable_replay()
            return
        self._visible |= bool(raw_response_output_text(response))
        output = _get(response, "output")
        if isinstance(output, (list, tuple)):
            for item in output:
                self._inspect_item(item)
        elif output is not None:
            self._disable_replay()

    def _inspect_item(self, item: Any) -> None:
        if item is None or self.unsafe_replay:
            return
        kind = _get(item, "type")
        if _unsafe_payload(item) or kind not in ("reasoning", "message"):
            # Any other output item may represent a call or a hosted action.
            self._disable_replay()
            return
        content = _get(item, "content")
        if isinstance(content, (list, tuple)):
            for part in content:
                self._inspect_part(part)
        elif kind == "message" and content:
            self._visible = True

    def _inspect_part(self, part: Any) -> None:
        if part is None or self.unsafe_replay:
            return
        kind = _get(part, "type")
        if _unsafe_payload(part):
            self._disable_replay()
        elif kind in _REASONING_PARTS:
            return
        elif kind in ("output_text", "text"):
            self._visible |= bool(_get(part, "text") or _get(part, "annotations"))
        elif kind in ("output_audio", "audio", "output_image", "image", "output_file", "file"):
            self._visible = True
        else:
            self._disable_replay()

    def _feed(self, event: Any, *, reasoning: bool) -> None:
        text = _get(event, "delta")
        if text == "":
            return
        output = _get(event, "output_index")
        item = _get(event, "item_id")
        part = _get(event, "content_index")
        index = output if type(output) is int and output >= 0 else None
        item_id = item if isinstance(item, str) and item else None
        if (
            not isinstance(text, str)
            or type(part) is not int
            or part < 0
            or (index is None and item_id is None)
        ):
            # Opaque or unattributable fragments cannot extend a genuine run.
            self._run = None
            return
        key = (reasoning, index, item_id, part)
        if self._run and self._run.key != key:
            self._end()
        if not reasoning and (self._structured or self.visible_match is not None):
            return
        if self._run is None:
            self._run = _Run(key, RepetitionDetector(long_cycles=reasoning))
        run = self._run
        run.received += len(text)
        if match := run.detector.feed(text):
            self._record(run, match)

    def _end(self) -> None:
        run, self._run = self._run, None
        if run and (match := run.detector.finish()):
            self._record(run, match)

    def _record(self, run: _Run, match: RepetitionMatch) -> None:
        reasoning, index, _, _ = run.key
        details = dict(
            choice=index if index is not None else 0,
            offset=match.offset,
            period=match.period,
            received=run.received,
        )
        if reasoning:
            hit = RepetitionDetected(**details)
            hit.output_complete = self._terminal
            raise hit
        self.visible_match = details
