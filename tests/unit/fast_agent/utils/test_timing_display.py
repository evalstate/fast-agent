import pytest

from fast_agent.utils.timing_display import format_duration_ms, format_rate_per_second

_INVALID = [None, float("nan"), float("inf"), True, "123"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        *((value, "-") for value in [-1, *_INVALID]),
        (120.4, "120ms"),
        # Rounded milliseconds that reach one second switch to seconds.
        (999.6, "1.0s"),
        (1150, "1.1s"),
    ],
)
def test_format_duration_ms(value: object, expected: str) -> None:
    assert format_duration_ms(value) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "expected"),
    [*((value, "-") for value in [-0.1, *_INVALID]), (26.96, "27.0")],
)
def test_format_rate_per_second(value: object, expected: str) -> None:
    assert format_rate_per_second(value) == expected  # type: ignore[arg-type]
