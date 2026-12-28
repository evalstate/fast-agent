from itertools import cycle
from random import Random

import pytest

from fast_agent.llm.repetition_detector import (
    LONG_WINDOW,
    STRIDE,
    WINDOW,
    RepetitionDetector,
    RepetitionMatch,
)


def _reference(text: str) -> RepetitionMatch | None:
    """Exhaustively check all periods at each checkpoint and at normal end."""
    if len(text) < 4096:
        return None
    for end in (*range(4096, len(text), 128), len(text)):
        window = text[end - 4096 : end]
        for period in range(1, 65):
            if window[period:] == window[:-period]:
                return RepetitionMatch(period, end)
    return None


def _stream(text: str, sizes: tuple[int, ...]) -> RepetitionMatch | None:
    detector = RepetitionDetector()
    start = 0
    for size in cycle(sizes):
        if start >= len(text):
            return detector.finish()
        if match := detector.feed(text[start : start + size]):
            return match
        start += size


@pytest.mark.parametrize(
    ("prefix_length", "pattern", "expected"),
    [
        pytest.param(2954, "abc123", RepetitionMatch(6, 7168), id="glimmer"),
        pytest.param(16884, "abc12", RepetitionMatch(5, 20992), id="glm"),
    ],
)
def test_synthetic_incident_offsets(
    prefix_length: int, pattern: str, expected: RepetitionMatch
) -> None:
    prefix = "".join(f"{i:05}" for i in range(prefix_length // 5 + 1))[:prefix_length]
    # Include non-periodic text after the loop, all in the same frame.
    text = prefix + pattern * 1000 + prefix
    assert RepetitionDetector().feed(text) == expected


@pytest.mark.parametrize("sizes", [(1,), (3, 0, 130, 17, 4129, 1), (100_000,)])
def test_chunking_matches_reference(sizes: tuple[int, ...]) -> None:
    rng = Random(42)
    for period in (1, 2, 3, 5, 7, 17, 31, 63, 64, 65):
        pattern = "".join(chr(0x1F600 + i) for i in range(period))
        for length in (4095, 4096, 4223, 5000):
            prefix = "".join(rng.choices("abc \n", k=rng.randrange(5000))) + "!"
            text = prefix + (pattern * (length // period + 1))[:length]
            assert _stream(text, sizes) == _reference(text)


@pytest.mark.parametrize("period", [65, 82, 256, 270, 1365])
@pytest.mark.parametrize("sizes", [(1,), (79, 0, 257), (100_000,)])
def test_long_cycle_checkpoints(period: int, sizes: tuple[int, ...]) -> None:
    pattern = "🐾" + "a" * (period - 1)
    loop = (pattern * (33000 // period + 1))[:33000]
    assert _stream(loop[:32767], sizes) is None
    assert _stream(loop, sizes) == RepetitionMatch(period, 32768)
    assert _stream("!" + loop[:32768], sizes) == RepetitionMatch(period, 32769)
    assert _stream("!" + loop + "!", sizes) == RepetitionMatch(period, 32896)


def _pattern(length: int) -> str:
    # A unique marker and no short-period stretch inside a long cycle.
    return "🐾" + "".join(f"{i:04}" for i in range(length // 4 + 1))[: length - 1]


@pytest.mark.parametrize("period", [1366, 2170, 4096, 4713, 8192])
@pytest.mark.parametrize("sizes", [(79, 0, 257), (300_000,)])
def test_long_patterns_need_24_full_cycles(period: int, sizes: tuple[int, ...]) -> None:
    pattern = _pattern(period)
    text = "!" + pattern * 24
    assert _stream(text[:-1], sizes) is None
    assert _stream(text, sizes) == RepetitionMatch(period, len(text))
    checkpoint = ((len(text) + 127) // 128) * 128
    assert _stream(text + pattern, sizes) == RepetitionMatch(period, checkpoint)


def test_long_cycle_evidence_resets_after_an_edit() -> None:
    pattern = _pattern(4096)
    broken = pattern * 20 + "!" + pattern * 23
    detector = RepetitionDetector()
    assert detector.feed(broken) is None
    assert detector.feed(pattern) is None
    assert detector.finish() == RepetitionMatch(4096, len(broken) + len(pattern))
    assert len(detector._window) <= LONG_WINDOW


def test_long_cycle_requires_exact_repeat_within_period_limit() -> None:
    assert _stream(_pattern(8193) * 25, (79,)) is None


def test_off_stride_tail_requires_normal_end() -> None:
    detector = RepetitionDetector()
    assert detector.feed("!" + "x" * WINDOW) is None
    assert detector.feed("") is None
    assert detector.finish() == RepetitionMatch(1, WINDOW + 1)
    assert detector.finish() is None


def test_first_match_only() -> None:
    detector = RepetitionDetector()
    assert detector.feed("x" * (WINDOW - 1)) is None
    assert detector.feed("") is None
    assert detector.feed("x" + "yz" * WINDOW) == RepetitionMatch(1, WINDOW)
    assert detector.feed("yz" * WINDOW) is None
    assert detector.finish() is None


def test_stride_phase_and_transient_loop() -> None:
    # For every phase, 4,223 characters guarantee a hit before a run ends.
    for phase in range(STRIDE):
        detector = RepetitionDetector()
        expected_end = WINDOW + (STRIDE if phase else 0)
        assert detector.feed("!" * phase + "x" * 4223) == RepetitionMatch(1, expected_end)

    # A shorter loop between two checkpoints may pass unobserved.
    assert _stream("!" + "x" * 4222 + "!", (5000,)) is None


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param(" " * 4095, id="short"),
        pytest.param(("a" * 64 + "b") * 100, id="period-65"),
        pytest.param("ab" * 2047 + "ac" + "ab" * 2047, id="interrupted"),
        pytest.param("abc" * 1365 + "A", id="case"),
        pytest.param("x " * 2047 + "x\t", id="whitespace"),
        pytest.param("é" * 4095 + "e\u0301", id="no-normalization"),
    ],
)
def test_near_matches_do_not_trigger(text: str) -> None:
    assert _stream(text, (432, 13, 81)) is None


@pytest.mark.parametrize("pattern", [" ", "\r\n", "region,22,0\n", "🧬ACGT", "e\u0301"])
def test_legitimate_exact_repeats_also_match(pattern: str) -> None:
    text = pattern * (WINDOW // len(pattern) + 1)
    assert RepetitionDetector().feed(text) == RepetitionMatch(len(pattern), WINDOW)


def test_long_nonperiodic_run_uses_bounded_storage() -> None:
    detector = RepetitionDetector()
    frame = "".join(f"line {i}\n" for i in range(150_000))
    assert detector.feed(frame) is None
    assert len(detector._window) <= LONG_WINDOW
    assert len(detector._pending) < STRIDE
    assert detector.finish() is None
