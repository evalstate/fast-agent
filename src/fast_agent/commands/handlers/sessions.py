"""Shared session command handlers."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from rich.text import Text

from fast_agent.commands.handlers._text_formatting import indexed_row, resolve_terminal_width
from fast_agent.commands.handlers.shared import clear_agent_histories
from fast_agent.commands.results import CommandOutcome
from fast_agent.mcp.types import McpAgentProtocol
from fast_agent.session import (
    SessionBusyError,
    SessionCheckpointBusyError,
    SessionClosedError,
    StoredSession,
    display_session_name,
    format_session_agent_label,
)
from fast_agent.session.preview import find_last_assistant_preview_text
from fast_agent.ui.shell_notice import format_shell_notice
from fast_agent.utils.action_normalization import normalize_action_token
from fast_agent.utils.count_display import format_count
from fast_agent.utils.text import strip_to_none

if TYPE_CHECKING:
    from fast_agent.commands.context import CommandContext, SessionCommandRuntime
    from fast_agent.core.logging.logger import Logger
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session import (
        ResumeSessionAgentsResult,
        Session,
        SessionEntrySummary,
        SessionSnapshot,
    )
    from fast_agent.session.session_manager import SessionManager


NOENV_SESSION_MESSAGE = "Session commands are disabled in --no-home mode."
SESSION_UNAVAILABLE_MESSAGE = "Session commands are unavailable in this context."
_PIN_USAGE = "Usage: /session pin <title>"


def _no_home_outcome() -> CommandOutcome:
    outcome = CommandOutcome()
    outcome.add_message(NOENV_SESSION_MESSAGE, channel="warning", right_info="session")
    return outcome


def _unavailable_outcome() -> CommandOutcome:
    outcome = CommandOutcome()
    outcome.add_message(SESSION_UNAVAILABLE_MESSAGE, channel="warning", right_info="session")
    return outcome


def _session_runtime(ctx: CommandContext):
    if ctx.no_home:
        return None, _no_home_outcome()
    if ctx.session_runtime is None:
        return None, _unavailable_outcome()
    return ctx.session_runtime, None


async def _drain_outgoing_saves(
    runtime: object,
    *,
    target_session_id: str | None = None,
) -> None:
    from fast_agent.commands.session_runtime import SessionManagerCommandRuntime
    from fast_agent.session.session_manager import SessionManager as ConcreteSessionManager

    if isinstance(runtime, SessionManagerCommandRuntime):
        manager = runtime.resolve_manager()
        if isinstance(manager, ConcreteSessionManager):
            if target_session_id is not None:
                await manager.wait_for_session_saves(target_session_id)
            else:
                await manager.drain_current_session_saves()


def _append_session_metadata(line: Text, items: list[tuple[str, str]]) -> None:
    for value, style in items:
        line.append(" \u2022 ", style="dim")
        line.append(value, style=style)


def _truncate_summary(summary: str, available: int) -> str | None:
    if available <= 0:
        return None
    if len(summary) <= available:
        return summary
    if available == 1:
        return summary[:available]
    return summary[: max(0, available - 1)].rstrip() + "…"


def _strip_wrapping_quotes(value: str | None) -> str | None:
    text = strip_to_none(value)
    if text is None:
        return None
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = strip_to_none(text[1:-1]) or ""
    return strip_to_none(text)


def _session_for_pin(
    manager: "SessionManager",
    outcome: CommandOutcome,
    *,
    target: str | None,
    acp_session_id: str | None = None,
    verb: str = "pin",
) -> "Session | StoredSession | None":
    target = strip_to_none(target)
    if target:
        resolved = manager.resolve_session_name(target)
        session: Session | StoredSession | None = (
            (manager.get_owned_session(resolved) or manager.read_session(resolved))
            if resolved
            else None
        )
        if session is None:
            outcome.add_message(
                f"Session not found: {target}",
                channel="error",
                right_info="session",
            )
        return session

    acp_id = strip_to_none(acp_session_id)
    if acp_id:
        acp_session: Session | StoredSession | None = manager.get_owned_session(
            acp_id
        ) or manager.read_session(acp_id)
        if acp_session is not None:
            return acp_session
        outcome.add_message(
            "Session not found or not yet saved.",
            channel="warning",
            right_info="session",
        )
        return None

    session = manager.current_session
    if session is not None:
        return session

    sessions = manager.list_sessions()
    if sessions:
        first_id = sessions[0].session_id
        return manager.get_owned_session(first_id) or sessions[0]

    outcome.add_message(
        f"No session available to {verb}.",
        channel="warning",
        right_info="session",
    )
    return None


def _build_session_entries(entries: list[SessionEntrySummary], *, usage: str) -> Text:
    content = Text()
    content.append_text(Text("Sessions:", style="bold"))
    content.append("\n\n")
    terminal_width = resolve_terminal_width()
    bullet_sep = " • "
    for entry in entries:
        line = indexed_row(entry.index)
        name_style = "bold yellow" if entry.is_pinned else "bright_blue bold"
        line.append(entry.display_name, style=name_style)

        if entry.is_current:
            line.append(" ", style="dim")
            line.append("▶", style="bright_green")
            line.append(" ", style="dim")
            line.append(entry.timestamp, style="dim")
        else:
            line.append(bullet_sep, style="dim")
            line.append(entry.timestamp, style="dim")

        metadata_items: list[tuple[str, str]] = []
        agent_label = format_session_agent_label(entry)
        if agent_label:
            metadata_items.append((agent_label, "dim"))
        if entry.is_empty:
            metadata_items.append(("empty", "dim"))

        if entry.is_pinned:
            line.append(bullet_sep, style="dim")
            line.append("(pin)", style="dim")

        if metadata_items:
            _append_session_metadata(line, metadata_items)

        if entry.summary:
            summary_sep = " " if entry.is_pinned and not metadata_items else bullet_sep
            remaining = terminal_width - line.cell_len - len(summary_sep)
            summary_text = _truncate_summary(entry.summary, remaining)
            if summary_text:
                line.append(summary_sep, style="dim")
                line.append(summary_text, style="white")

        content.append_text(line)
        content.append("\n")

    content.append("\n")
    content.append_text(Text(usage, style="dim"))
    return content


async def handle_create_session(
    ctx: CommandContext,
    *,
    session_name: str | None,
    session_id: str | None = None,
    replace_existing: bool = False,
) -> CommandOutcome:
    if ctx.no_home:
        outcome = _no_home_outcome()
        outcome.reset_session = False
        return outcome

    runtime, unavailable = _session_runtime(ctx)
    if unavailable is not None:
        unavailable.reset_session = False
        return unavailable
    assert runtime is not None

    outcome = CommandOutcome()
    drain_target = strip_to_none(session_id) or strip_to_none(ctx.acp_session_id)
    await _drain_outgoing_saves(runtime, target_session_id=drain_target)
    session_name = _strip_wrapping_quotes(session_name)
    metadata = {"title": session_name} if session_name else None
    try:
        session = runtime.create_session(
            session_name=session_name,
            session_id=session_id,
            replace_existing=replace_existing,
            metadata=metadata,
        )
    except (SessionBusyError, SessionCheckpointBusyError, SessionClosedError, OSError) as exc:
        outcome.reset_session = False
        outcome.add_message(str(exc), channel="error", right_info="session")
        return outcome
    label = session.snapshot.metadata.title or display_session_name(
        session.session_id, session_format=session.snapshot.schema_version
    )
    outcome.add_message(f"Created session: {label}", channel="info", right_info="session")
    return outcome


async def apply_session_new_history_reset(
    ctx: CommandContext,
    outcome: CommandOutcome,
    *,
    logger: "Logger | None" = None,
) -> None:
    """Clear in-memory histories after starting a new conversation session."""
    if not outcome.reset_session or any(msg.channel == "error" for msg in outcome.messages):
        return
    cleared = await clear_agent_histories(ctx.agent_provider.registered_agents(), logger)
    if cleared:
        outcome.add_message(
            f"Cleared agent history: {', '.join(sorted(cleared))}",
            channel="info",
        )


async def handle_list_sessions(
    ctx: CommandContext,
    *,
    show_help: bool = False,
) -> CommandOutcome:
    if ctx.no_home:
        return _no_home_outcome()

    runtime, unavailable = _session_runtime(ctx)
    if unavailable is not None:
        return unavailable
    assert runtime is not None

    outcome = CommandOutcome()
    summary = runtime.build_list_summary(show_help=show_help)
    if not summary.entries:
        outcome.add_message("No sessions found.", channel="warning", right_info="session")
        if show_help:
            outcome.add_message(Text(summary.usage, style="dim"), right_info="session")
        return outcome

    outcome.add_message(
        _build_session_entries(summary.entry_summaries, usage=summary.usage),
        right_info="session",
    )
    return outcome


async def handle_pin_session(
    ctx: CommandContext,
    *,
    title: str | None,
) -> CommandOutcome:
    if ctx.no_home:
        return _no_home_outcome()

    outcome = CommandOutcome()
    runtime, unavailable = _session_runtime(ctx)
    if unavailable is not None:
        return unavailable
    assert runtime is not None

    manager = runtime.resolve_manager()
    acp_id = strip_to_none(ctx.acp_session_id)
    title = _strip_wrapping_quotes(title)
    if acp_id:
        session: Session | StoredSession | None = manager.get_owned_session(
            acp_id
        ) or manager.read_session(acp_id)
        if not title:
            outcome.add_message(_PIN_USAGE, channel="warning", right_info="session")
            return outcome
        if session is None:
            try:
                activate = not manager.retain_multiple or manager.current_session is None
                session, _created = manager.acquire_session_for_id(acp_id, activate=activate)
            except (SessionBusyError, SessionCheckpointBusyError, SessionClosedError) as exc:
                outcome.add_message(str(exc), channel="warning", right_info="session")
                return outcome
    else:
        session = _session_for_pin(
            manager,
            outcome,
            target=None,
            acp_session_id=None,
            verb="pin",
        )
        if session is None:
            return outcome
        if not title:
            outcome.add_message(_PIN_USAGE, channel="warning", right_info="session")
            return outcome

    def _apply_pin(snap: "SessionSnapshot") -> None:
        snap.metadata.title = title
        snap.metadata.pinned = True
        snap.last_activity = datetime.now(UTC)

    try:
        if isinstance(session, StoredSession):
            manager.patch_unowned(session.session_id, _apply_pin)
        else:
            session.patch_snapshot(_apply_pin)
    except (SessionBusyError, SessionCheckpointBusyError, SessionClosedError) as exc:
        outcome.add_message(str(exc), channel="warning", right_info="session")
        return outcome
    outcome.add_message(
        f"Pinned session: {title}",
        channel="info",
        right_info="session",
    )
    return outcome


async def handle_unpin_session(ctx: CommandContext) -> CommandOutcome:
    if ctx.no_home:
        return _no_home_outcome()

    outcome = CommandOutcome()
    runtime, unavailable = _session_runtime(ctx)
    if unavailable is not None:
        return unavailable
    assert runtime is not None

    manager = runtime.resolve_manager()
    session = _session_for_pin(
        manager,
        outcome,
        target=None,
        acp_session_id=ctx.acp_session_id,
        verb="unpin",
    )
    if session is None:
        return outcome

    def _apply_unpin(snap: "SessionSnapshot") -> None:
        snap.metadata.pinned = False

    try:
        if isinstance(session, StoredSession):
            manager.patch_unowned(session.session_id, _apply_unpin)
        else:
            session.patch_snapshot(_apply_unpin)
    except (SessionBusyError, SessionCheckpointBusyError, SessionClosedError) as exc:
        outcome.add_message(str(exc), channel="warning", right_info="session")
        return outcome
    label = display_session_name(session.session_id, session_format=session.snapshot.schema_version)
    outcome.add_message(
        f"Unpinned session: {label}",
        channel="info",
        right_info="session",
    )
    return outcome


async def handle_clear_sessions(
    ctx: CommandContext,
    *,
    target: str | None,
) -> CommandOutcome:
    if ctx.no_home:
        return _no_home_outcome()

    outcome = CommandOutcome()
    from fast_agent.session import apply_session_window

    target = strip_to_none(target)
    if not target:
        outcome.add_message(
            "Usage: /session delete <id|number|all>",
            channel="warning",
            right_info="session",
        )
        return outcome

    runtime, unavailable = _session_runtime(ctx)
    if unavailable is not None:
        return unavailable
    assert runtime is not None

    if normalize_action_token(target) == "all":
        all_sessions = runtime.list_sessions()
        if not all_sessions:
            outcome.add_message("No sessions found.", channel="warning", right_info="session")
            return outcome
        deleted = 0
        busy = 0
        for stored_session in all_sessions:
            result = runtime.delete_session_result(stored_session.session_id)
            if result.deleted:
                deleted += 1
            elif result.status == "busy":
                busy += 1
        outcome.add_message(
            f"Deleted {format_count(deleted, 'session')}.",
            channel="info",
            right_info="session",
        )
        if busy:
            outcome.add_message(
                f"Skipped {format_count(busy, 'active session')}. Close it before deleting.",
                channel="warning",
                right_info="session",
            )
        return outcome

    sessions = apply_session_window(runtime.resolve_manager().list_sessions(include_empty=False))
    target_name = target
    if target.isdigit():
        ordinal = int(target)
        if ordinal <= 0 or ordinal > len(sessions):
            outcome.add_message(f"Session not found: {target}", channel="error")
            return outcome
        target_name = sessions[ordinal - 1].session_id

    delete_result = runtime.delete_session_result(target_name)
    if delete_result.deleted:
        outcome.add_message(f"Deleted session: {target_name}", channel="info")
    elif delete_result.status == "busy":
        owner = delete_result.owner
        detail = f" ({owner.describe()})" if owner is not None else ""
        outcome.add_message(
            f"Session is active and was not deleted: {target_name}{detail}",
            channel="warning",
            right_info="session",
        )
    else:
        outcome.add_message(f"Session not found: {target}", channel="error")
    return outcome


def _add_resume_result_messages(
    outcome: CommandOutcome,
    result: ResumeSessionAgentsResult,
) -> None:
    from fast_agent.session import format_session_reference

    loaded = result.loaded
    session = result.session
    session_reference = format_session_reference(session)
    if loaded:
        loaded_list = ", ".join(sorted(loaded.keys()))
        outcome.add_message(
            Text(f"Resumed session: {session_reference} ({loaded_list})"),
            channel="info",
            right_info="session",
        )
    else:
        outcome.add_message(
            Text(f"Resumed session: {session_reference} (no history yet)"),
            channel="warning",
            right_info="session",
        )

    if result.missing_agents:
        missing_list = ", ".join(sorted(result.missing_agents))
        outcome.add_message(
            f"Missing agents from session: {missing_list}",
            channel="warning",
            right_info="session",
        )

    for warning in result.warnings:
        if warning.code != "missing-agent":
            outcome.add_message(
                warning.message,
                channel="warning",
                right_info="session",
            )

    for usage_notice in result.usage_notices:
        outcome.add_message(
            usage_notice,
            channel="warning",
            right_info="session",
        )


def _add_resumed_process_messages(
    outcome: CommandOutcome,
    result: ResumeSessionAgentsResult,
    *,
    attached_process_ids: tuple[str, ...],
    unavailable_process_ids: tuple[str, ...],
    unattached_process_ids: tuple[str, ...],
) -> None:
    from fast_agent.session import format_session_reference

    session_reference = format_session_reference(result.session)
    if attached_process_ids:
        count = len(attached_process_ids)
        outcome.add_message(
            Text(
                f"Reattached {count} durable process{'es' if count != 1 else ''} "
                f"for resumed session {session_reference}."
            ),
            channel="info",
            right_info="process resume",
        )
    if unavailable_process_ids:
        count = len(unavailable_process_ids)
        process_ids = ", ".join(unavailable_process_ids)
        outcome.add_message(
            Text(
                f"{count} durable process record{'s are' if count != 1 else ' is'} "
                f"unavailable for resumed session {session_reference}: {process_ids}. "
                "Run /process --history to inspect."
            ),
            channel="warning",
            right_info="process resume",
        )
    if unattached_process_ids:
        count = len(unattached_process_ids)
        process_ids = ", ".join(unattached_process_ids)
        outcome.add_message(
            Text(
                f"Could not reattach {count} active durable process"
                f"{'es' if count != 1 else ''} because no compatible agent runtime is "
                f"available: {process_ids}. Run /process to inspect."
            ),
            channel="warning",
            right_info="process resume",
        )


def _add_available_history_summary(
    outcome: CommandOutcome,
    result: ResumeSessionAgentsResult,
) -> None:
    if not result.missing_agents and result.loaded:
        return

    from fast_agent.session import (
        format_history_summary,
        summarize_session_histories,
    )

    summary = summarize_session_histories(result.session)
    summary_text = format_history_summary(summary)
    if summary_text:
        outcome.add_message(
            Text(f"Available histories: {summary_text}", style="dim"),
            right_info="session",
        )


def _active_resume_agent(
    ctx: CommandContext,
    outcome: CommandOutcome,
    *,
    requested_agent_name: str,
    active_agent_name: str,
) -> AgentProtocol:
    if active_agent_name == requested_agent_name:
        return cast("AgentProtocol", ctx.agent_provider._agent(requested_agent_name))

    outcome.switch_agent = active_agent_name
    outcome.add_message(
        f"Switched to agent: {active_agent_name}",
        channel="info",
        right_info="session",
    )
    return cast("AgentProtocol", ctx.agent_provider._agent(active_agent_name))


def _add_shell_notice(outcome: CommandOutcome, agent_obj: AgentProtocol) -> None:
    if isinstance(agent_obj, McpAgentProtocol) and agent_obj.shell_runtime_enabled:
        notice = format_shell_notice(agent_obj.shell_access_modes, agent_obj.shell_runtime)
        outcome.add_message(notice, right_info="session")


def _ensure_usage_model(agent_obj: AgentProtocol) -> None:
    usage = agent_obj.usage_accumulator
    if not usage or usage.model is not None:
        return

    llm = agent_obj.llm
    model_name = llm.model_name if llm is not None else None
    if not model_name:
        model_name = agent_obj.config.model
    if model_name:
        usage.model = model_name


async def _display_resumed_history(
    ctx: CommandContext,
    outcome: CommandOutcome,
    agent_obj: AgentProtocol,
) -> None:
    usage = agent_obj.usage_accumulator
    history = list(agent_obj.message_history)
    await ctx.io.display_history_overview(agent_obj.name, history, usage)

    assistant_text = find_last_assistant_preview_text(history)
    if assistant_text:
        outcome.add_message(
            Text(assistant_text),
            title="Last assistant message",
            right_info="session",
            agent_name=agent_obj.name,
            render_markdown=True,
        )


class _ACPResumeMismatch(ValueError):
    """An ACP tab cannot change its journal identity through a slash command."""


async def _resume_acp_scoped_agents(
    runtime: "SessionCommandRuntime",
    agents_map: Mapping[str, "AgentProtocol"],
    *,
    acp_session_id: str,
    session_id: str | None,
    fallback_agent_name: str | None,
) -> "ResumeSessionAgentsResult | None":
    import inspect

    from fast_agent.commands.session_runtime import SessionManagerCommandRuntime
    from fast_agent.session import ResumeSessionAgentsResult
    from fast_agent.session.hydrator import SessionHydrationPolicy, SessionHydrator
    from fast_agent.session.session_manager import SessionManager as ConcreteSessionManager

    if not isinstance(runtime, SessionManagerCommandRuntime):
        return await runtime.resume_agents(
            agents_map,
            session_id,
            fallback_agent_name=fallback_agent_name,
        )

    manager = runtime.resolve_manager()
    if not isinstance(manager, ConcreteSessionManager) or (
        manager.format_version != 9 and not manager.retain_multiple
    ):
        return await runtime.resume_agents(
            agents_map,
            session_id,
            fallback_agent_name=fallback_agent_name,
        )

    if session_id is not None:
        resolved_id = manager.resolve_session_name(session_id)
    else:
        resolved_id = None
        for stored in manager.list_sessions(include_empty=False):
            if stored.session_id != acp_session_id and manager.is_session_owned(stored.directory):
                continue
            resolved_id = stored.session_id
            break

    if resolved_id is None:
        return None

    if manager.format_version == 9:
        if resolved_id != acp_session_id:
            raise _ACPResumeMismatch(
                "Use your ACP client's Load Session command to open a different journal session."
            )
        # Bind to this exact writer. Resolving a numeric ID again could select an ordinal.
        target = manager.get_owned_session(acp_session_id)
        if target is None:
            return None
        await target.wait_for_history_save()
    elif resolved_id == acp_session_id:
        return await manager.resume_session_agents_async(
            agents_map,
            resolved_id,
            fallback_agent_name=fallback_agent_name,
            activate=False,
        )
    elif manager.is_session_owned(resolved_id):
        owned_sibling = manager.get_owned_session(resolved_id)
        owner = (
            owned_sibling._lease.owner
            if owned_sibling is not None and owned_sibling._lease is not None
            else None
        )
        raise SessionBusyError(resolved_id, owner)
    else:
        target = manager.read_session(resolved_id)
        if target is None:
            return None

    hydration = SessionHydrator().hydrate_session(
        session=target,
        agents=agents_map,
        fallback_agent_name=fallback_agent_name,
        policy=SessionHydrationPolicy(reset_missing=manager.format_version == 9),
    )
    resolved_hydration = await hydration if inspect.isawaitable(hydration) else hydration
    return ResumeSessionAgentsResult(
        session=target,
        loaded=dict(resolved_hydration.loaded_agents),
        missing_agents=list(resolved_hydration.skipped_agents),
        usage_notices=list(resolved_hydration.usage_notices),
        warnings=list(resolved_hydration.warnings),
        active_agent=resolved_hydration.active_agent,
    )


async def handle_resume_session(
    ctx: CommandContext,
    *,
    agent_name: str,
    session_id: str | None,
) -> CommandOutcome:
    if ctx.no_home:
        return _no_home_outcome()

    outcome = CommandOutcome()
    runtime, unavailable = _session_runtime(ctx)
    if unavailable is not None:
        return unavailable
    assert runtime is not None

    agents_map = cast("Mapping[str, AgentProtocol]", ctx.agent_provider.registered_agents())
    if not isinstance(agents_map, Mapping):
        outcome.add_message(
            "Session resume is unavailable in this context.",
            channel="error",
            right_info="session",
        )
        return outcome

    fallback_agent_name = ctx.agent_provider.resolve_target_agent_name(agent_name)

    try:
        acp_id = strip_to_none(ctx.acp_session_id)
        if acp_id is not None:
            result = await _resume_acp_scoped_agents(
                runtime,
                agents_map,
                acp_session_id=acp_id,
                session_id=session_id,
                fallback_agent_name=fallback_agent_name,
            )
        else:
            result = await runtime.resume_agents(
                agents_map,
                session_id,
                fallback_agent_name=fallback_agent_name,
            )
    except (
        SessionBusyError,
        SessionCheckpointBusyError,
        SessionClosedError,
        _ACPResumeMismatch,
    ) as exc:
        outcome.add_message(str(exc), channel="error", right_info="session")
        return outcome
    except ValueError:
        outcome.add_message(
            "Could not verify the saved conversation. Check the session and its helper key.",
            channel="error",
            right_info="session",
        )
        return outcome

    if not result:
        if session_id:
            outcome.add_message(f"Session not found: {session_id}", channel="error")
        else:
            outcome.add_message("No sessions found.", channel="warning")
        return outcome

    active_agent_name = result.active_agent or agent_name
    from fast_agent.session import resume_durable_processes

    process_resume = await resume_durable_processes(
        agents_map,
        session_id=result.session.session_id,
        fallback_agent_name=active_agent_name,
    )
    _add_resume_result_messages(outcome, result)
    _add_resumed_process_messages(
        outcome,
        result,
        attached_process_ids=tuple(
            snapshot.spec.process_id for snapshot in process_resume.attached
        ),
        unavailable_process_ids=tuple(
            snapshot.spec.process_id for snapshot in process_resume.unavailable
        ),
        unattached_process_ids=tuple(
            snapshot.spec.process_id for snapshot in process_resume.unattached
        ),
    )
    _add_available_history_summary(outcome, result)

    agent_obj = _active_resume_agent(
        ctx,
        outcome,
        requested_agent_name=agent_name,
        active_agent_name=active_agent_name,
    )
    _add_shell_notice(outcome, agent_obj)
    _ensure_usage_model(agent_obj)
    await _display_resumed_history(ctx, outcome, agent_obj)
    return outcome


async def handle_title_session(
    ctx: CommandContext,
    *,
    title: str | None,
    session_id: str | None = None,
) -> CommandOutcome:
    if ctx.no_home:
        return _no_home_outcome()

    outcome = CommandOutcome()
    title = _strip_wrapping_quotes(title)
    if not title:
        outcome.add_message("Usage: /session title <text> (or /rename <text>)", channel="error")
        return outcome

    runtime, unavailable = _session_runtime(ctx)
    if unavailable is not None:
        return unavailable
    assert runtime is not None

    try:
        session = runtime.title_session(title, session_id=session_id)
    except (SessionBusyError, SessionCheckpointBusyError, SessionClosedError) as exc:
        outcome.add_message(str(exc), channel="warning", right_info="session")
        return outcome
    if session is None:
        outcome.add_message(
            "No session available to title.", channel="warning", right_info="session"
        )
        return outcome
    outcome.add_message(f"Session title set: {title}", channel="info", right_info="session")
    return outcome


async def _reset_fork_tasks(agents: Mapping[str, object]) -> int:
    active_dropped = 0
    for agent in agents.values():
        if not isinstance(agent, McpAgentProtocol) or not agent.aggregator.has_tracked_tasks():
            continue
        active_dropped += sum(
            1 for entry in agent.aggregator.tasks.entries() if not entry.is_terminal
        )
        await agent.aggregator.tasks.reset()
    return active_dropped


async def _install_journal_fork(
    ctx: CommandContext, forked: Session, outcome: CommandOutcome
) -> int:
    from fast_agent.session.hydrator import SessionHydrationPolicy, SessionHydrator

    try:
        agents = cast("Mapping[str, AgentProtocol]", ctx.agent_provider.registered_agents())
        active_dropped = await _reset_fork_tasks(agents)
        restored = await SessionHydrator().hydrate_session(
            session=forked,
            agents=agents,
            fallback_agent_name=ctx.current_agent_name,
            policy=SessionHydrationPolicy.for_fork(),
        )
    except BaseException:
        # Never let the next turn publish the source's live state to this fork.
        forked.abort()
        raise

    for warning in restored.warnings:
        outcome.add_message(warning.message, channel="warning", right_info="session")
    return active_dropped


async def handle_fork_session(
    ctx: CommandContext,
    *,
    title: str | None,
) -> CommandOutcome:
    if ctx.no_home:
        return _no_home_outcome()

    outcome = CommandOutcome()
    runtime, unavailable = _session_runtime(ctx)
    if unavailable is not None:
        return unavailable
    assert runtime is not None

    title = _strip_wrapping_quotes(title)
    acp_id = strip_to_none(ctx.acp_session_id)
    await _drain_outgoing_saves(runtime, target_session_id=acp_id)
    release_unactivated_fork = False
    try:
        if acp_id:
            manager = runtime.resolve_manager()
            acp_source = manager.get_owned_session(acp_id) or manager.read_session(acp_id)
            if acp_source is None:
                outcome.add_message(
                    "No persisted session to fork yet.",
                    channel="warning",
                    right_info="session",
                )
                return outcome
            activate = not manager.retain_multiple and manager.format_version != 9
            forked = manager.fork_session(acp_source, title=title, activate=activate)
            release_unactivated_fork = not activate
        else:
            forked = runtime.fork_current_session(title=title)
    except SessionCheckpointBusyError as exc:
        outcome.add_message(str(exc), channel="warning", right_info="session")
        return outcome
    if forked is None:
        outcome.add_message(
            "No session available to fork.", channel="warning", right_info="session"
        )
        return outcome

    active_dropped = 0
    label = forked.snapshot.metadata.title or forked.session_id
    if release_unactivated_fork:
        await forked.close_cleanly()
    elif forked.journal is not None:
        from fast_agent.session.journal.runtime import fence

        # The writer is already active. Block new turns until its live state agrees.
        forked._journal_moving = True
        try:
            active_dropped = await fence(_install_journal_fork(ctx, forked, outcome))
        except ValueError:
            outcome.add_message(
                "Could not restore the forked conversation. Reopen the session before continuing.",
                channel="error",
                right_info="session",
            )
            return outcome
        finally:
            forked._journal_moving = False
    else:
        active_dropped = await _reset_fork_tasks(ctx.agent_provider.registered_agents())
    outcome.add_message(f"Forked session: {label}", channel="info", right_info="session")
    if active_dropped > 0:
        outcome.add_message(
            f"Left {active_dropped} active MCP {'task' if active_dropped == 1 else 'tasks'} with source session.",
            channel="info",
            right_info="session",
        )
    return outcome
