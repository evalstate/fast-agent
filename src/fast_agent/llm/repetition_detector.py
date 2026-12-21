"""Exact short-period detection for one contiguous run of decoded text."""

from dataclasses import dataclass

WINDOW = 4096
STRIDE = 128
_MAX_PERIOD = 64


@dataclass(frozen=True, slots=True)
class RepetitionMatch:
    """The smallest period and the exclusive run-local end offset in code points."""

    period: int
    offset: int


def _period(window: str) -> int | None:
    # Every possible period repeats the prefix. Skip full-window comparisons
    # on ordinary text, but verify each candidate, including partial last cycles.
    prefix = window[:_MAX_PERIOD]
    candidate = window.find(prefix, 1, 2 * _MAX_PERIOD)
    while candidate != -1:
        if window[candidate:] == window[:-candidate]:
            return candidate
        candidate = window.find(prefix, candidate + 1, 2 * _MAX_PERIOD)
    return None


class RepetitionDetector:
    """Consume append-only deltas and report the first match once per run."""

    def __init__(self) -> None:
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
        self._window = (self._window + self._pending)[-WINDOW:]
        self._pending = ""
        if len(self._window) == WINDOW and (period := _period(self._window)):
            return RepetitionMatch(period, self._offset)
        return None
