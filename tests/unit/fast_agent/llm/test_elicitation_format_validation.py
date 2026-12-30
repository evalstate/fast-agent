"""Typed form validation does not require a terminal or widget toolkit."""

import pytest

from fast_agent.human_input.elicitation_validation import ElicitationFieldSpec, validate_field


@pytest.mark.parametrize(
    ("format_name", "values", "invalid"),
    [
        (
            "email",
            [
                "test@example.com",
                "user.name@domain.co.uk",
                "firstname+lastname@example.org",
                "test123@test-domain.com",
            ],
            False,
        ),
        (
            "email",
            ["notanemail", "@example.com", "test@", "test..test@example.com", "test@.com"],
            True,
        ),
        (
            "uri",
            [
                "https://example.com",
                "http://test.org/path",
                "ftp://files.example.com",
                "https://sub.domain.com:8080/path?query=value",
                "mailto:test@example.com",
            ],
            False,
        ),
        ("uri", ["not-a-uri-at-all", "://missing-scheme"], True),
        ("date", ["2023-12-25", "2024-01-01", "2024-02-29", "1990-06-15"], False),
        (
            "date",
            [
                "2023-13-01",
                "2023-02-30",
                "23-12-25",
                "2023/12/25",
                "December 25, 2023",
                "not-a-date",
            ],
            True,
        ),
        (
            "date-time",
            [
                "2023-12-25T10:30:00",
                "2024-01-01T00:00:00Z",
                "2024-02-29T23:59:59+00:00",
                "2023-06-15T14:30:45.123456",
            ],
            False,
        ),
        ("date-time", ["2023-12-25T25:00:00", "2023-12-25T10:60:00", "not-a-datetime"], True),
    ],
)
def test_human_input_formats(format_name: str, values: list[str], invalid: bool) -> None:
    spec = ElicitationFieldSpec(name="value", title="Value", kind="string", format=format_name)
    for value in values:
        result = validate_field(spec, value)
        if invalid:
            assert result.error and "invalid" in result.error.lower(), value
        else:
            assert result.error is None and result.value == value
    assert validate_field(spec, "").omit
