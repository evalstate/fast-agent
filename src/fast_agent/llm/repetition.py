"""Request-local recovery policy. Never retain generated text in audit metadata."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator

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

    @property
    def hint_index(self) -> int:
        # One unchanged retry before the two distinct hints.
        return max(0, self.generation - 2)

    @property
    def hint(self) -> str | None:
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
        if self.hint_index:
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
