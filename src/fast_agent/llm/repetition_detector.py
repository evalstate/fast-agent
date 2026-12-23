"""Exact repetition detection for one contiguous run of decoded text."""

from dataclasses import dataclass

WINDOW = 4096
LONG_WINDOW = 32_768
STRIDE = 128
_SHORT_MAX_PERIOD = 64
_LONG_MAX_PERIOD = 8192
_MIN_REPEATS = 24


@dataclass(frozen=True, slots=True)
class RepetitionMatch:
    """The smallest period and the exclusive run-local end offset in code points."""

    period: int
    offset: int


def window_for_period(period: int) -> int:
    """Minimum exact span required, independent of the rolling buffer size."""
    if period <= _SHORT_MAX_PERIOD:
        return WINDOW
    return max(LONG_WINDOW, _MIN_REPEATS * period)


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
        self._long_period: int | None = None
        self._verified = 0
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
        added = len(self._pending)
        self._offset += added
        buffer = self._window + self._pending
        self._window = buffer[-self._capacity :]
        self._pending = ""
        if len(self._window) < WINDOW:
            return None
        if period := _period(self._window[-WINDOW:], _SHORT_MAX_PERIOD):
            return RepetitionMatch(period, self._offset)
        if len(self._window) < LONG_WINDOW:
            return None

        period = _period(self._window, _LONG_MAX_PERIOD)
        if period is None:
            self._long_period = None
            return None
        if period == self._long_period:
            # Consecutive windows overlap by more than a full cycle, so
            # the same period proves continuity without retaining the run.
            self._verified += added
        else:
            # Recover the exact onset within the stride about to be dropped.
            start = len(buffer) - LONG_WINDOW
            while start and buffer[start - 1] == buffer[start - 1 + period]:
                start -= 1
            self._verified = len(buffer) - start
            self._long_period = period
        if self._verified >= window_for_period(period):
            return RepetitionMatch(period, self._offset)
        return None
