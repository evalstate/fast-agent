"""Publish session presentation to terminal status and the legacy Herdr integration."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from fast_agent.integrations.herdr_lifecycle import (
    report_session_metadata,
    session_reporting_enabled,
)
from fast_agent.integrations.program_resume import (
    program_resume_configured,
    report_program_resume_session,
)
from fast_agent.llm.model_display_name import format_model_display_name
from fast_agent.llm.pricing import aggregate_priced_attempts
from fast_agent.session import extract_session_title
from fast_agent.ui.context_usage_display import format_compact_context_usage_percent
from fast_agent.ui.cost_display import format_cost
from fast_agent.utils.count_display import format_compact_count

if TYPE_CHECKING:
    from collections.abc import Callable

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.llm.usage_tracking import UsageAccumulator
    from fast_agent.session import Session, SessionManager, SessionSnapshot

_PROMPT_LIMIT = 200
# herdr-core wraps messages typed by another terminal: <hc from="t7">...</hc>.
# Truncated prompts may lose the closing tag, so remove each tag on its own.
_HC_ENVELOPE_TAG = re.compile(r"</?hc\b[^>]*>")


def _without_hc_envelope(text: str | None) -> str | None:
    if text is None or "<hc" not in text and "</hc" not in text:
        return text
    return " ".join(_HC_ENVELOPE_TAG.sub(" ", text).split()) or None


def _normalize_text(value: object, *, limit: int | None = None) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split())
    if not normalized:
        return None
    return normalized[:limit] if limit is not None else normalized


def _session_presentation(snapshot: "SessionSnapshot | None") -> tuple[str | None, str | None]:
    if snapshot is None:
        return None, None
    metadata = snapshot.metadata
    prompt = _normalize_text(metadata.last_user_prompt, limit=_PROMPT_LIMIT)
    manual_title = _normalize_text(metadata.title) or _normalize_text(metadata.label)
    prompt = _without_hc_envelope(prompt)
    display_title = manual_title or prompt or _without_hc_envelope(extract_session_title(snapshot))
    return display_title, prompt


def _reported_model(agent: "AgentProtocol | None", configured_model: object) -> str | None:
    if agent is not None:
        agent_model = agent.config.model
        if agent_model and agent_model.startswith("$") and agent.llm is not None:
            return agent.llm.resolved_model.wire_model_name
        if agent_model:
            return agent_model
    return configured_model if isinstance(configured_model, str) and configured_model else None


def _usage_metadata(
    usage: "UsageAccumulator | None",
    *,
    model: str | None,
) -> tuple[str | None, str | None]:
    context_percentage = (
        format_compact_context_usage_percent(usage.context_usage_percentage)
        if usage is not None
        else None
    )
    context_parts = [
        part for part in (context_percentage, format_model_display_name(model)) if part is not None
    ]
    context_usage = " - ".join(context_parts) or None

    if usage is None:
        return context_usage, None
    # The sidebar has room for one total; don't present a partial price as the full cost.
    price = aggregate_priced_attempts(usage.turns)
    if price.cost_usd is not None and not price.unpriced_calls:
        return context_usage, format_cost(price.cost_usd, price.status, price.is_approx)

    summary = usage.summary
    token_parts: list[str] = []
    if summary.prompt.total is not None:
        token_parts.append(f"{format_compact_count(summary.prompt.total)} in")
    if summary.completion.total is not None:
        token_parts.append(f"{format_compact_count(summary.completion.total)} out")
    return context_usage, " · ".join(token_parts) or None


@runtime_checkable
class _SnapshotReadableSession(Protocol):
    def load_snapshot_unlocked(self) -> "SessionSnapshot": ...


def _has_persisted_event_subscriptions(session: "Session") -> bool:
    if not isinstance(session, _SnapshotReadableSession):
        return False
    try:
        snapshot = session.load_snapshot_unlocked()
    except Exception:
        return False
    return any(
        bool(agent_snapshot.event_subscriptions)
        for agent_snapshot in snapshot.continuation.agents.values()
    )


def _resumable_session_id(session: "Session | None") -> str | None:
    # argv alone cannot tell us about implicit keys or /model switches.
    if (
        session is None
        or not session.snapshot.execution.resumable
        or session.snapshot.requires_endpoint_options
    ):
        return None
    if (
        not session.snapshot.history_files
        and not any(agent.journal for agent in session.snapshot.continuation.agents.values())
        and not _has_persisted_event_subscriptions(session)
    ):
        return None
    return session.session_id or None


def report_session(
    session: "Session | None",
    *,
    agent: "AgentProtocol | None" = None,
) -> None:
    if program_resume_configured():
        report_program_resume_session(
            _resumable_session_id(session),
            session_format=session.snapshot.schema_version if session is not None else None,
            session_instance=(
                session.journal.view.instance
                if session is not None and session.snapshot.schema_version == 9 and session.journal
                else None
            ),
        )
    if not session_reporting_enabled():
        return
    snapshot = session.snapshot if session is not None else None
    extras = snapshot.metadata.extras if snapshot is not None else {}
    configured_agent_name = (
        snapshot.continuation.active_agent or extras.get("agent_name")
        if snapshot is not None
        else None
    )
    agent_name = (
        configured_agent_name
        if isinstance(configured_agent_name, str) and configured_agent_name
        else agent.name
        if agent is not None
        else None
    )
    model = _reported_model(agent, extras.get("model"))
    forked_from = snapshot.continuation.lineage.forked_from if snapshot is not None else None
    display_title, prompt = _session_presentation(snapshot)
    usage = agent.usage_accumulator if agent is not None else None
    context_usage, token_usage = _usage_metadata(usage, model=model)
    report_session_metadata(
        session_id=session.session_id if session is not None else None,
        title=display_title,
        model=model,
        agent_name=agent_name,
        pinned=snapshot.is_pinned if snapshot is not None else False,
        forked_from=forked_from if isinstance(forked_from, str) else None,
        context_usage=context_usage,
        token_usage=token_usage,
        provider_attempts=len(usage.turns) if usage is not None else None,
        prompt=prompt,
    )


def report_current_session(
    manager: "SessionManager | None",
    *,
    agent: "AgentProtocol | None" = None,
    agent_lookup: "Callable[[], AgentProtocol | None] | None" = None,
) -> None:
    if (not session_reporting_enabled() and not program_resume_configured()) or manager is None:
        return
    if agent is None and agent_lookup is not None:
        agent = agent_lookup()
    report_session(manager.current_session, agent=agent)
