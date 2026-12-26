"""Request-local recovery policy. Never retain generated text in audit metadata."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator

    from fast_agent.llm.usage_tracking import RequestUsage

_REPLAY_ALLOWED = ContextVar("repetition_replay_allowed", default=True)
_HINTS = (
    (
        "The previous generation repeated itself. Start fresh from the existing task "
        "and make progress without repetition."
    ),
    "Try a different approach. Focus on the next concrete step and keep it concise.",
)


@contextmanager
def prevent_repetition_replay() -> Generator[None]:
    """For sinks that cannot roll back already delivered streaming events."""
    token = _REPLAY_ALLOWED.set(False)
    try:
        yield
    finally:
        _REPLAY_ALLOWED.reset(token)


def repetition_replay_allowed() -> bool:
    return _REPLAY_ALLOWED.get()


class RepetitionDetected(Exception):
    """Internal intervention, not a provider failure or a transport retry."""

    def __init__(self, *, choice: int, offset: int, period: int, received: int) -> None:
        super().__init__("Repetitive reasoning detected")
        self.choice = choice
        self.offset = offset
        self.period = period
        self.received = received
        self.output_complete = False


class RepetitionError(RuntimeError):
    """Terminal: the interrupted decision cannot be regenerated safely or is exhausted."""

    def __init__(self, code: str, reason: str) -> None:
        super().__init__(f"{code}: repetitive reasoning; {reason}")
        self.code = code
        self.reason = reason


@dataclass(slots=True)
class RepetitionGuard:
    max_replacements: int
    structured: bool
    generation: int = 1
    cause: str = "original"
    last_rejected_id: str | None = None
    visible_match: dict[str, int] | None = None
    dispatched: bool = False
    empty_retry_used: bool = False
    nonstream_fallback_used: bool = False
    stream_veto: str | None = "unobserved_stream"
    length_recovery_skip: str | None = None
    length_trailer: str | None = None
    recover_reasoning_exhaustion: bool = True  # Configured policy for this request.
    exhaustion_recovery: bool = False  # The one replacement has been selected.

    prevent_transport_retry: bool = False
    # Responses classifies the actual request after transport planning.
    unsafe_replay: bool = False
    length_request_skip: str | None = None
    catalog_output_limit: int | None = None

    def length_exclusion(
        self, usage: RequestUsage, *, request_skip: str | None = None
    ) -> str | None:
        """Require an uninterrupted first attempt with a complete, metered receipt."""
        if self.stream_veto:
            return self.stream_veto
        if self.exhaustion_recovery:
            return "recovery_exhausted"
        if not self.max_replacements:
            return "no_budget"
        if usage.attempt != 1:
            return "prior_attempt"
        if self.structured:
            return "structured"
        if request_skip:
            return request_skip
        if not usage.pending or usage.pending.prompt.total is None or usage.partial:
            return "incomplete_receipt"
        tokens = usage.pending.completion
        if tokens.total is None or tokens.reasoning is None:
            return "missing_token_counts"
        # Allow a small framing margin, not an unaccounted partial answer.
        if tokens.total < 65_536 or not 0 <= tokens.total - tokens.reasoning <= 16:
            return "token_threshold"
        return None

    @property
    def hint_index(self) -> int:
        if self.exhaustion_recovery and self.generation > 1:
            return 1
        # One unchanged retry before the two distinct hints.
        return max(0, self.generation - 2)

    @property
    def hint(self) -> str | None:
        if self.exhaustion_recovery:
            return (
                "[Runtime recovery note] The previous generation reached its output limit "
                "before taking an action. Keep planning brief. Take one small, concrete "
                "step with an available tool if appropriate, respecting the original instructions."
            )
        if not self.hint_index:
            return None
        return "[Runtime recovery note] " + _HINTS[self.hint_index - 1]

    def metadata(
        self,
        request_id: str,
        attempt: int,
        *,
        failure: BaseException | None = None,
        opening: bool = False,
    ) -> dict[str, object]:
        from fast_agent.llm.repetition_detector import STRIDE, window_for_period

        result: dict[str, object] = {
            "version": 1,
            "request_id": request_id,
            "attempt": attempt,
            "response_id_source": "local",
            "generation": self.generation,
            "max_replacements": self.max_replacements,
            "hint_index": self.hint_index,
            "cause": self.cause,
        }
        if not opening:
            result["discarded"] = isinstance(failure, RepetitionDetected)
            if self.length_trailer:
                result["length_trailer"] = self.length_trailer
            if self.length_recovery_skip:
                result["length_recovery_skip"] = self.length_recovery_skip
        if self.exhaustion_recovery:
            if self.generation == 1:
                result.update(
                    discarded=True, discard_reason="reasoning_exhaustion", output_complete=True
                )
            else:
                result.update(
                    hint_kind="reasoning_exhaustion", hint_version=1, hint_placement="trailing_user"
                )
        elif self.hint_index:
            result.update(hint_version=1, hint_placement="trailing_user")
        if self.last_rejected_id:
            result["last_rejected_id"] = self.last_rejected_id
        if self.visible_match:
            result["visible_observation"] = self.visible_match
        if isinstance(failure, RepetitionDetected):
            result.update(
                channel="reasoning",
                choice=failure.choice,
                offset=failure.offset,
                received=failure.received,
                period=failure.period,
                window=window_for_period(failure.period),
                stride=STRIDE,
                output_complete=failure.output_complete,
            )
        return result
