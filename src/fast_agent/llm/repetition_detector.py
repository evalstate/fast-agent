"""Exact repetition detection for one contiguous run of decoded text."""

from dataclasses import dataclass

WINDOW = 4096
LONG_WINDOW = 32_768
STRIDE = 128
_SHORT_MAX_PERIOD = 64
_LONG_MAX_PERIOD = 4096


@dataclass(frozen=True, slots=True)
class RepetitionMatch:
    """The smallest period and the exclusive run-local end offset in code points."""

    period: int
    offset: int


def window_for_period(period: int) -> int:
    return WINDOW if period <= _SHORT_MAX_PERIOD else LONG_WINDOW


def _period(window: str, max_period: int) -> int | None:
    # A period must repeat the prefix. Only the first occurrence needs checking:
    # for any valid period p, this prefix covers a full cycle of p characters,
    # so an earlier recurrence would itself be a period of the entire window.
    candidate = window.find(window[:max_period], 1, 2 * max_period)
    if candidate != -1 and window[candidate:] == window[:-candidate]:
        return candidate
    return None


class RepetitionDetector:
    """Consume append-only deltas and report the first match once per run."""

    def __init__(self, *, long_cycles: bool = True) -> None:
        self._capacity = LONG_WINDOW if long_cycles else WINDOW
        self._window = ""
        self._pending = ""
        self._offset = 0
        self._done = False

    def feed(self, text: str) -> RepetitionMatch | None:
        """Check every crossed checkpoint, regardless of delta size."""
        if self._done:
            return None

        # Buffer at most one stride to avoid copying the window per character.
        start = 0
        while start < len(text):
            end = start + STRIDE - len(self._pending)
            self._pending += text[start:end]
            if len(self._pending) < STRIDE:
                break
            if match := self._check():
                self._done = True
                return match
            start = end
        return None

    def finish(self) -> RepetitionMatch | None:
        """Check an off-stride tail only at a normal end of the run."""
        if self._done:
            return None
        self._done = True
        return self._check() if self._pending else None

    def _check(self) -> RepetitionMatch | None:
        self._offset += len(self._pending)
        self._window = (self._window + self._pending)[-self._capacity :]
        self._pending = ""
        if len(self._window) < WINDOW:
            return None
        if period := _period(self._window[-WINDOW:], _SHORT_MAX_PERIOD):
            return RepetitionMatch(period, self._offset)
        if len(self._window) == LONG_WINDOW and (period := _period(self._window, _LONG_MAX_PERIOD)):
            return RepetitionMatch(period, self._offset)
        return None
