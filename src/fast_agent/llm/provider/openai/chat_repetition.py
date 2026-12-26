"""Observe raw OpenAI-compatible Chat text, independent of display and history."""

from dataclasses import dataclass
from typing import Any

from fast_agent.llm.repetition import RepetitionDetected
from fast_agent.llm.repetition_detector import RepetitionDetector, RepetitionMatch

_NORMAL_FINISH = (None, "", "stop", "length", "tool_calls", "function_call")


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _interrupted(obj: Any) -> bool:
    return bool(_get(obj, "refusal") or _get(obj, "error_message") or _get(obj, "error"))


def _reasoning(payload: Any) -> str | None:
    # Same alias priority as Chat display. None denotes opaque data (a run
    # boundary); "" is an empty delta. Never stringify provider objects.
    fallback = ""
    opaque = False
    for key in ("reasoning", "reasoning_content", "reasoning_text"):
        value = _get(payload, key)
        if not value:
            continue
        if not isinstance(value, str):
            opaque = True
        elif key == "reasoning" and value.isspace():
            fallback = value
        else:
            return value
    return fallback or (None if opaque else "")


@dataclass(slots=True)
class _Run:
    reasoning: bool
    detector: RepetitionDetector
    received: int = 0


class ChatRepetitionMonitor:
    """One dispatch, one contiguous channel run per choice.

    Chat deltas are appends, even if identical. A provider sending cumulative
    text *in delta* cannot be distinguished by prefix matching. Never feed a
    streamed message snapshot or the SDK's accumulated completion as a delta.
    """

    def __init__(self, *, structured: bool, detect_repetition: bool = True) -> None:
        self._structured = structured
        self._detect_repetition = detect_repetition
        self._runs: dict[int, _Run] = {}
        self._interrupted = False
        # Manual Chat accumulation can drop refusals, audio and extra choices.
        # Preserve negative evidence from the wire before considering a length retry.
        self._veto: str | None = None
        self._saw_reasoning = False
        self._length = False
        self.length_trailer: str | None = None
        self.visible_match: dict[str, int] | None = None

    @property
    def stream_veto(self) -> str | None:
        if self._interrupted:
            return "interrupted"
        if self._veto:
            return self._veto
        if not self._length:
            return "missing_length"
        return None if self._saw_reasoning else "no_reasoning"

    def observe(self, chunk: Any, *, streaming: bool = True) -> None:
        if self._interrupted:
            return
        choices = _get(chunk, "choices") or ()
        # A refusal/error on any choice outranks even an earlier choice's hit.
        if _interrupted(chunk) or any(
            _interrupted(choice)
            or _interrupted(_get(choice, "delta"))
            or _interrupted(_get(choice, "message"))
            or _get(choice, "finish_reason") not in _NORMAL_FINISH
            for choice in choices
        ):
            self._interrupted = True
            self._runs.clear()
            return

        if not streaming:
            # A final message is a complete source, never a continuation.
            self._runs.clear()
        for position, choice in enumerate(choices):
            index = _get(choice, "index")
            if index is None:
                index = position
            if type(index) is not int or index < 0:
                self._veto = "invalid_index"
                continue
            payload = _get(choice, "delta" if streaming else "message")
            finish = _get(choice, "finish_reason")
            content = _get(payload, "content")
            other_output = (
                _get(payload, "tool_calls")
                or _get(payload, "function_call")
                or _get(payload, "audio")
            )
            text = _reasoning(payload)
            if not self._veto:
                if len(choices) != 1 or index != 0:
                    self._veto = "multiple_choices"
                elif not streaming or _get(choice, "message"):
                    self._veto = "message_snapshot"
                elif finish not in (None, "", "length"):
                    self._veto = "conflicting_finish"
                elif content:
                    self._veto = "visible_content"
                elif other_output:
                    self._veto = "tool_or_audio"
                elif text is None:
                    self._veto = "opaque_reasoning"
                elif self._length and text:
                    self._veto = "reasoning_after_finish"
                elif self._length and self.length_trailer is None:
                    self.length_trailer = "repeated_length" if finish == "length" else "empty_delta"
            # A usage trailer may repeat the finish marker on an empty delta.
            self._length = self._length or finish == "length"
            if text is None:
                self._end(index)
            elif text:
                self._saw_reasoning = self._saw_reasoning or bool(text.strip())
                self._feed(index, text, reasoning=True)
            if isinstance(content, str) and content:
                self._feed(index, content, reasoning=False)
            elif content:
                self._end(index)
            if other_output or finish or not streaming:
                self._end(index)

    def finish(self) -> None:
        """Flush pending tails on normal EOF only."""
        for index in list(self._runs):
            self._end(index)

    def _feed(self, index: int, text: str, *, reasoning: bool) -> None:
        if not self._detect_repetition:
            return
        run = self._runs.get(index)
        if run and run.reasoning != reasoning:
            self._end(index)
            run = None
        if not reasoning and (self._structured or self.visible_match is not None):
            return
        if run is None:
            run = self._runs[index] = _Run(reasoning, RepetitionDetector(long_cycles=reasoning))
        run.received += len(text)
        if match := run.detector.feed(text):
            self._record(index, run, match)

    def _end(self, index: int) -> None:
        run = self._runs.pop(index, None)
        if run and (match := run.detector.finish()):
            self._record(index, run, match)

    def _record(self, index: int, run: _Run, match: RepetitionMatch) -> None:
        details = dict(
            choice=index, offset=match.offset, period=match.period, received=run.received
        )
        if run.reasoning:
            raise RepetitionDetected(**details)
        if self.visible_match is None:
            self.visible_match = details
