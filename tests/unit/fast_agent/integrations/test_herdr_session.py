from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from fast_agent.integrations import herdr_lifecycle, herdr_session
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageAccumulator,
    UsageSchema,
)

if TYPE_CHECKING:
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session import Session, SessionManager


def test_report_session_maps_persisted_and_active_metadata(monkeypatch) -> None:
    from fast_agent.session.snapshot import (
        SessionContinuationSnapshot,
        SessionLineageSnapshot,
        SessionMetadataSnapshot,
        SessionSnapshot,
    )

    reports: list[dict[str, object]] = []
    now = datetime.now(timezone.utc)
    session = SimpleNamespace(
        session_id="session-1",
        snapshot=SessionSnapshot(
            session_id="session-1",
            created_at=now,
            last_activity=now,
            continuation=SessionContinuationSnapshot(
                active_agent="saved-agent",
                lineage=SessionLineageSnapshot(forked_from="session-0"),
            ),
            metadata=SessionMetadataSnapshot(
                title="Review auth",
                pinned=True,
                last_user_prompt="Check the latest auth changes",
            ),
        ),
        directory=Path("/tmp/sessions/session-1"),
    )
    usage = UsageAccumulator(
        turns=[
            TurnUsage(
                provider=Provider.RESPONSES,
                usage_schema=UsageSchema.OPENAI_RESPONSES,
                model="model",
                prompt=PromptTokenUsage(total=300),
                completion=CompletionTokenUsage(total=50),
                cost_usd=0.0123,
            )
        ]
    )
    usage.set_context_window_size(1_000)
    agent = SimpleNamespace(
        name="active-agent",
        config=SimpleNamespace(model="codexresponses.gpt-5.6-sol?reasoning=high"),
        context=None,
        llm=SimpleNamespace(
            resolved_model=SimpleNamespace(wire_model_name="should-not-replace-direct-spec")
        ),
        usage_accumulator=usage,
    )
    monkeypatch.setattr(
        herdr_session,
        "report_session_metadata",
        lambda **kwargs: reports.append(kwargs),
    )
    monkeypatch.setattr(herdr_lifecycle, "program_status_enabled", lambda: True)

    herdr_session.report_session(
        cast("Session", session),
        agent=cast("AgentProtocol", agent),
    )

    assert reports == [
        {
            "session_id": "session-1",
            "title": "Review auth",
            "model": "codexresponses.gpt-5.6-sol?reasoning=high",
            "agent_name": "saved-agent",
            "pinned": True,
            "forked_from": "session-0",
            "context_usage": "35.0% - gpt-5.6-sol",
            "token_usage": "$0.0123",
            "prompt": "Check the latest auth changes",
        }
    ]


def test_report_session_resolves_model_reference_for_herdr(monkeypatch) -> None:
    from fast_agent.session.snapshot import SessionSnapshot

    reports: list[dict[str, object]] = []
    now = datetime.now(timezone.utc)
    session = SimpleNamespace(
        session_id="session-1",
        snapshot=SessionSnapshot(session_id="session-1", created_at=now, last_activity=now),
        directory=Path("/tmp/sessions/session-1"),
    )
    agent = SimpleNamespace(
        name="active-agent",
        config=SimpleNamespace(model="$system.fast"),
        context=None,
        llm=SimpleNamespace(resolved_model=SimpleNamespace(wire_model_name="claude-haiku-4-5")),
        usage_accumulator=None,
    )
    monkeypatch.setattr(
        herdr_session,
        "report_session_metadata",
        lambda **kwargs: reports.append(kwargs),
    )
    monkeypatch.setattr(herdr_lifecycle, "program_status_enabled", lambda: True)

    herdr_session.report_session(
        cast("Session", session),
        agent=cast("AgentProtocol", agent),
    )

    assert reports[0]["model"] == "claude-haiku-4-5"
    assert reports[0]["context_usage"] == "claude-haiku-4-5"


def test_usage_metadata_falls_back_to_tokens_when_any_cost_is_unavailable() -> None:
    usage = UsageAccumulator(
        turns=[
            TurnUsage(
                provider=Provider.RESPONSES,
                usage_schema=UsageSchema.OPENAI_RESPONSES,
                model="model",
                prompt=PromptTokenUsage(total=300),
                completion=CompletionTokenUsage(total=50),
                cost_usd=0.0123,
            ),
            TurnUsage(
                provider=Provider.RESPONSES,
                usage_schema=UsageSchema.OPENAI_RESPONSES,
                model="model",
                prompt=PromptTokenUsage(total=200),
                completion=CompletionTokenUsage(total=25),
            ),
        ]
    )
    agent = SimpleNamespace(usage_accumulator=usage)

    context_usage, token_usage = herdr_session._usage_metadata(
        cast("AgentProtocol", agent),
        model=None,
    )

    assert context_usage is None
    assert token_usage == "500 in · 75 out"


def test_report_current_session_clears_metadata_without_a_session(monkeypatch) -> None:
    reports: list[dict[str, object]] = []
    monkeypatch.setattr(
        herdr_session,
        "report_session_metadata",
        lambda **kwargs: reports.append(kwargs),
    )
    monkeypatch.setattr(herdr_lifecycle, "program_status_enabled", lambda: True)
    manager = SimpleNamespace(current_session=None)

    herdr_session.report_current_session(cast("SessionManager", manager))

    assert reports == [
        {
            "session_id": None,
            "title": None,
            "model": None,
            "agent_name": None,
            "pinned": False,
            "forked_from": None,
            "context_usage": None,
            "token_usage": None,
            "prompt": None,
        }
    ]


def _make_snapshot(
    *,
    title: str | None = None,
    last_user_prompt: str | None = None,
    first_user_preview: str | None = None,
):
    from datetime import datetime, timezone

    from fast_agent.session.snapshot import SessionMetadataSnapshot, SessionSnapshot

    now = datetime.now(timezone.utc)
    return SessionSnapshot(
        session_id="test-session",
        created_at=now,
        last_activity=now,
        metadata=SessionMetadataSnapshot(
            title=title,
            last_user_prompt=last_user_prompt,
            first_user_preview=first_user_preview,
        ),
    )


def test_session_presentation_prefers_manual_title_over_latest_prompt() -> None:
    prompt = "latest prompt"

    assert herdr_session._session_presentation(
        _make_snapshot(
            title="  Manual session title ",
            last_user_prompt=prompt,
            first_user_preview="first prompt",
        )
    ) == ("Manual session title", prompt)


def test_session_presentation_uses_normalized_capped_latest_prompt() -> None:
    prompt = "Please review\n\n" + ("the latest changes " * 20)
    normalized = " ".join(prompt.split())[:200]

    assert herdr_session._session_presentation(
        _make_snapshot(
            last_user_prompt=prompt,
            first_user_preview="first prompt",
        )
    ) == (normalized, normalized)


def test_session_presentation_falls_back_for_older_sessions() -> None:
    assert herdr_session._session_presentation(
        _make_snapshot(first_user_preview=" Original prompt ")
    ) == (
        "Original prompt",
        None,
    )


def test_report_current_session_does_not_resolve_agent_when_inactive(monkeypatch) -> None:
    monkeypatch.setattr(herdr_lifecycle, "program_status_enabled", lambda: False)

    herdr_session.report_current_session(
        cast("SessionManager", SimpleNamespace(current_session=None)),
        agent_lookup=lambda: (_ for _ in ()).throw(AssertionError("unexpected lookup")),
    )


def test_session_presentation_omits_hc_message_envelopes() -> None:
    # herdr-core wraps messages typed by another terminal; truncation can drop the close.
    prompt = '<hc from="t17" reach="hc send t17 when done">Review x.rs\nthen report</hc>'
    assert herdr_session._session_presentation(_make_snapshot(last_user_prompt=prompt)) == (
        "Review x.rs then report",
        "Review x.rs then report",
    )
    truncated = '<hc from="t17">' + "word " * 60
    title, _ = herdr_session._session_presentation(_make_snapshot(last_user_prompt=truncated))
    assert title is not None and not title.startswith("<hc")
    assert herdr_session._session_presentation(_make_snapshot(last_user_prompt="<hc></hc>")) == (
        None,
        None,
    )
    assert herdr_session._session_presentation(
        _make_snapshot(last_user_prompt="use <html> tags")
    ) == (
        "use <html> tags",
        "use <html> tags",
    )
