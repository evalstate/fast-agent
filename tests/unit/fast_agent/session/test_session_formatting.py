from datetime import UTC, datetime

import pytest

from fast_agent.session.formatting import (
    SessionEntrySummary,
    SessionListMode,
    extract_session_title,
    format_history_summary,
    format_session_agent_label,
    format_session_entries,
    format_session_reference,
)
from fast_agent.session.snapshot import (
    SessionAgentSnapshot,
    SessionContinuationSnapshot,
    SessionMetadataSnapshot,
    SessionSnapshot,
)


def _snapshot(
    session_id: str,
    *,
    now: datetime,
    title: str | None = None,
    pinned: bool = False,
    agents: dict[str, SessionAgentSnapshot] | None = None,
) -> SessionSnapshot:
    return SessionSnapshot(
        session_id=session_id,
        created_at=now,
        last_activity=now,
        metadata=SessionMetadataSnapshot(title=title, pinned=pinned),
        continuation=SessionContinuationSnapshot(agents=agents or {}),
    )


def test_format_session_entries_strips_timestamp_prefix() -> None:
    now = datetime(2026, 1, 18, 12, 0, tzinfo=UTC)
    session = _snapshot("2601181200-AbCd12", now=now)

    compact = format_session_entries([session], None, mode="compact")
    assert compact
    assert "AbCd12" in compact[0]
    assert "2601181200" not in compact[0]

    verbose = format_session_entries([session], None, mode="verbose")
    assert verbose
    assert "AbCd12" in verbose[0]
    assert "2601181200" not in verbose[0]


def test_extract_session_title_uses_first_nonblank_metadata_value() -> None:
    assert extract_session_title({"title": "  ", "label": " Review session "}) == ("Review session")
    assert extract_session_title({"title": "\n\t", "first_user_preview": " First prompt "}) == (
        "First prompt"
    )
    assert extract_session_title({"title": " \n "}) is None


def test_extract_session_title_ignores_structured_metadata_values() -> None:
    assert extract_session_title({"title": {"text": "Review"}, "label": ["fallback"]}) is None
    assert extract_session_title({"title": 123, "first_user_preview": " Review "}) == "Review"


def test_format_session_reference_uses_short_id_and_title() -> None:
    now = datetime(2026, 8, 25, 12, 0, tzinfo=UTC)
    session = _snapshot("2608251200-AbCdEf", now=now, title="Process work")

    assert format_session_reference(session) == "AbCdEf · Process work"


def test_format_session_entries_marks_pinned() -> None:
    now = datetime(2026, 1, 18, 12, 0, tzinfo=UTC)
    session = _snapshot("2601181200-AbCd12", now=now, pinned=True)

    compact = format_session_entries([session], None, mode="compact")
    assert compact
    assert "pin" in compact[0].lower()

    verbose = format_session_entries([session], None, mode="verbose")
    assert verbose
    assert "\U0001f4cc" in verbose[0]


def test_format_session_entries_marks_empty() -> None:
    now = datetime(2026, 1, 18, 12, 0, tzinfo=UTC)
    session = _snapshot("2601181200-AbCd12", now=now)

    compact = format_session_entries([session], None, mode="compact")

    assert compact
    assert "empty" in compact[0]


def test_format_session_entries_accepts_named_mode() -> None:
    now = datetime(2026, 1, 18, 12, 0, tzinfo=UTC)
    session = _snapshot("2601181200-AbCd12", now=now)

    compact = format_session_entries([session], None, mode=SessionListMode.COMPACT)

    assert compact == format_session_entries([session], None, mode="compact")


def test_format_session_entries_normalizes_and_skips_blank_agent_names() -> None:
    now = datetime(2026, 1, 18, 12, 0, tzinfo=UTC)
    session = _snapshot(
        "2601181200-AbCd12",
        now=now,
        agents={
            "alpha": SessionAgentSnapshot(history_file="history_alpha.json"),
            "   ": SessionAgentSnapshot(history_file="history_blank.json"),
            " beta ": SessionAgentSnapshot(history_file="history_beta.json"),
            "no_history": SessionAgentSnapshot(),
        },
    )

    compact = format_session_entries([session], None, mode="compact")

    assert compact
    assert "2 agents: alpha, beta" in compact[0]
    assert "no_history" not in compact[0]


def test_format_session_entries_rejects_unknown_mode() -> None:
    now = datetime(2026, 1, 18, 12, 0, tzinfo=UTC)
    session = _snapshot("2601181200-AbCd12", now=now)

    with pytest.raises(ValueError, match="typo"):
        format_session_entries([session], None, mode="typo")  # ty: ignore[invalid-argument-type]


def test_format_history_summary_pluralizes_message_counts() -> None:
    assert format_history_summary({"alpha": 1, "beta": 2}) == "alpha (1 message), beta (2 messages)"


def test_format_session_agent_label_pluralizes_agent_count() -> None:
    assert (
        format_session_agent_label(
            SessionEntrySummary(
                index=1,
                display_name="session",
                is_current=False,
                is_pinned=False,
                timestamp="Jan 18 12:00",
                agent_count=1,
                agent_label="alpha",
            )
        )
        == "1 agent: alpha"
    )
    assert (
        format_session_agent_label(
            SessionEntrySummary(
                index=1,
                display_name="session",
                is_current=False,
                is_pinned=False,
                timestamp="Jan 18 12:00",
                agent_count=2,
                agent_label="alpha, beta",
            )
        )
        == "2 agents: alpha, beta"
    )
