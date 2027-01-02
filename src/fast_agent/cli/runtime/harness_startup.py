"""Harness-backed startup helpers for local CLI sessions."""

from __future__ import annotations

import asyncio
from contextlib import closing
from typing import TYPE_CHECKING, Protocol

from fast_agent.core.exceptions import (
    AgentConfigError,
    CircularDependencyError,
    EnvironmentStartupError,
    ModelConfigError,
    PromptExitError,
    ProviderKeyError,
    ServerConfigError,
    ServerInitializationError,
)
from fast_agent.core.harness_app import AppOpenRequest
from fast_agent.session.locking import SessionBusyError
from fast_agent.tools.environment_registry import UnknownEnvironmentError
from fast_agent.ui.usage_display import collect_agents_from_provider, finalize_usage_report
from fast_agent.utils.text import strip_to_none

from .one_shot import cli_runtime_quiet
from .session_resume import resume_not_found_message, resume_session_id

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from contextlib import AbstractAsyncContextManager

    from fast_agent.cli.runtime.run_request import AgentRunRequest
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.core.harness import AgentHarness, HarnessSession
    from fast_agent.core.harness_app import HarnessAppSession
    from fast_agent.session.hydrator import SessionHydrationPolicy
    from fast_agent.session.session_manager import Session, SessionManager
    from fast_agent.session.snapshot import SessionAgentSnapshot, SessionSnapshot, StoredSession
    from fast_agent.session.terminal_pointers import HcParentSessionTarget
    from fast_agent.tools.environment_registry import EnvironmentSelection


class HarnessProvider(Protocol):
    def harness(
        self,
        *,
        environment: EnvironmentSelection = None,
        hc_parent: HcParentSessionTarget | None = None,
        hydration_policy: SessionHydrationPolicy | None = None,
    ) -> AbstractAsyncContextManager[AgentHarness]: ...

    def _handle_error(self, e: Exception, error_type: str | None = None) -> None: ...


class CliRuntimeProvider(HarnessProvider, Protocol):
    def run(
        self,
        *,
        environment: EnvironmentSelection = None,
    ) -> AbstractAsyncContextManager[AgentApp]: ...


class CliFlow(Protocol):
    async def __call__(
        self,
        agent_app: AgentApp,
        request: AgentRunRequest,
        *,
        session_manager: SessionManager | None = None,
        harness_session: HarnessSession | None = None,
    ) -> None: ...


class ParallelCliFlow(Protocol):
    async def __call__(
        self,
        agent_app: AgentApp,
        request: AgentRunRequest,
        fan_out_agent_names: list[str],
        *,
        session_manager: SessionManager | None = None,
        harness_session: HarnessSession | None = None,
    ) -> None: ...


def _display_cli_usage_report(
    agent_app: object,
    *,
    quiet: bool,
    session_manager: SessionManager | None = None,
) -> None:
    """Display usage before a harness-backed CLI session disposes its agents."""
    from fast_agent.session.session_manager import SessionManager
    from fast_agent.session.subagent_runs import collect_hc_child_usage_rollups
    from fast_agent.ui.usage_display import usage_rows_from_hc_rollups

    extra_rows = (
        usage_rows_from_hc_rollups(collect_hc_child_usage_rollups(session_manager))
        if isinstance(session_manager, SessionManager)
        else ()
    )
    finalize_usage_report(
        collect_agents_from_provider(agent_app),
        show=not quiet,
        extra_rows=extra_rows,
    )


async def _run_flow_with_usage_report(
    operation: Awaitable[None],
    *,
    agent_app: object,
    quiet: bool,
    session_manager: SessionManager | None = None,
) -> None:
    """Render usage for normal and user-requested exits, but not failures."""
    try:
        await operation
    except PromptExitError:
        _display_cli_usage_report(agent_app, quiet=quiet, session_manager=session_manager)
        raise
    _display_cli_usage_report(agent_app, quiet=quiet, session_manager=session_manager)


def should_use_harness_startup(request: AgentRunRequest) -> bool:
    return request.mode == "interactive" and request.allow_sessions


def _session_has_assistant_preview(session: "Session | StoredSession") -> bool:
    from fast_agent.session.journal.application import has_assistant_preview

    journal_agents = [
        name for name, agent in session.snapshot.continuation.agents.items() if agent.journal
    ]
    return bool(journal_agents) and has_assistant_preview(session.directory, journal_agents)


def _stored_session_has_persisted_content(stored: "StoredSession") -> bool:
    if any(agent.journal for agent in stored.snapshot.continuation.agents.values()):
        return True
    trajectory_dir = stored.directory / "trajectories"
    if trajectory_dir.is_dir() and any(trajectory_dir.iterdir()):
        return True
    children_dir = stored.directory / "children"
    if children_dir.is_dir() and any(children_dir.iterdir()):
        return True
    return False


def latest_resumable_session(
    manager: SessionManager,
    *,
    eligible: Callable[[StoredSession], bool] | None = None,
    include_busy: bool = False,
) -> StoredSession | None:
    """Match --resume latest without activating or leasing the displayed session."""
    fallback = None
    for stored in manager.list_sessions():
        if not stored.snapshot.execution.resumable:
            continue
        if eligible is not None and not eligible(stored):
            continue
        if not include_busy and manager.owned_elsewhere(stored.session_id):
            continue
        if _session_has_assistant_preview(stored):
            return stored
        if fallback is None and _stored_session_has_persisted_content(stored):
            fallback = stored
    return fallback


def initial_harness_session_id(
    request: AgentRunRequest, *, hc_parent: HcParentSessionTarget | None = None
) -> str:
    from fast_agent.utils.async_utils import run_sync

    session_id = run_sync(_initial_harness_session_id, request, hc_parent=hc_parent)
    assert session_id is not None
    return session_id


def _resume_manager(request: AgentRunRequest) -> SessionManager:
    from fast_agent.session.session_manager import SessionManager

    home = request.home
    if home is None and request.resume is not None and request.config_path is not None:
        from .model_bootstrap import load_request_settings

        # An explicit config can choose a different home than cwd discovery.
        return SessionManager(home_override=load_request_settings(request).home)
    return SessionManager(home_override=home)


async def _initial_harness_session_id(
    request: AgentRunRequest, *, hc_parent: HcParentSessionTarget | None
) -> str:
    from fast_agent.session.session_manager import SessionManager
    from fast_agent.ui.console import error_console

    try:
        if hc_parent is not None:
            # The parent manager creates children/<id> exclusively on attachment.
            return SessionManager.generate_child_session_id()
        with closing(_resume_manager(request)) as manager:
            stored = await _select_harness_resume_session(request, manager)
            return stored.session_id if stored is not None else manager.generate_session_id()
    except AgentConfigError as exc:
        error_console.print(str(exc), markup=False, highlight=False)
        raise SystemExit(1) from exc


def _resolve_harness_resume_session(
    request: AgentRunRequest,
    manager: SessionManager,
) -> StoredSession | None:
    from fast_agent.core.harness import HARNESS_SESSION_ID_PATTERN
    from fast_agent.session.journal.projection import Conflict

    if request.resume is None:
        return None
    stored = None
    if request.resume_instance is not None:
        # A pin names an exact journal, never an ordinal, alias or a new "latest".
        session_id = request.resume
    else:
        requested_id = resume_session_id(request)
        if requested_id is None:
            return latest_resumable_session(manager)
        # Bind model bootstrap to the journal the selector actually found.
        session_id, stored = manager.resolve_session_selection(requested_id)
    if session_id is None or HARNESS_SESSION_ID_PATTERN.fullmatch(session_id) is None:
        return None
    try:
        if stored is None:
            stored = manager.read_session(session_id)
    except FileNotFoundError:
        return None
    except Conflict as exc:
        raise AgentConfigError(f"Cannot resume session {session_id!r}: {exc}.") from exc
    except (OSError, ValueError) as exc:
        raise AgentConfigError(f"Cannot resume session {session_id!r}: invalid journal.") from exc
    if stored is None or stored.session_id != session_id:
        return None
    if request.resume_instance is not None and stored.instance != request.resume_instance:
        return None
    return stored


def _bind_harness_resume_session(
    request: AgentRunRequest, stored: StoredSession | None
) -> StoredSession | None:
    """Bind the route lookup and subsequent harness open to one journal lifetime."""
    if stored is None:
        if request.resume_instance is not None:
            raise AgentConfigError(
                f"Cannot resume session {request.resume!r}: removed or replaced."
            )
        if request.resume is not None:
            raise AgentConfigError(resume_not_found_message(resume_session_id(request) or "latest"))
        return None
    if stored.instance is None:
        raise AgentConfigError(f"Missing journal identity for session {stored.session_id!r}.")
    if not stored.snapshot.execution.resumable:
        raise AgentConfigError(
            f"Cannot resume session {stored.session_id!r}: non-resumable session."
        )
    request.resume = stored.session_id
    request.resume_instance = stored.instance
    return stored


async def _select_harness_resume_session(
    request: AgentRunRequest, manager: SessionManager
) -> StoredSession | None:
    stored = _resolve_harness_resume_session(request, manager)
    if (
        stored is None
        and request.resume is not None
        and request.resume_instance is None
        and should_use_harness_startup(request)
    ):
        stored = await _upgrade_harness_resume_session(request, manager)
    return _bind_harness_resume_session(request, stored)


async def _upgrade_harness_resume_session(
    request: AgentRunRequest, manager: SessionManager
) -> StoredSession | None:
    import typer

    from fast_agent.core.harness import HARNESS_SESSION_ID_PATTERN
    from fast_agent.session.journal.bulk import nested_summary
    from fast_agent.session.journal.migrate import MigrationDetails
    from fast_agent.session.journal.upgrade import LegacyUpgradeError, upgrade_legacy_session

    from .model_bootstrap import load_request_settings

    if not load_request_settings(request).session_history:
        raise AgentConfigError(
            "Cannot resume with session history disabled. Set session_history: true to resume."
        )
    selector = resume_session_id(request)
    if selector is None:
        latest = latest_resumable_session(manager, include_busy=True)
        if latest is not None:
            if manager.owned_elsewhere(latest.session_id):
                raise AgentConfigError(
                    "Cannot resume latest journal: busy; close the session and retry."
                )
            return latest

    details = MigrationDetails()
    try:
        manifest = await upgrade_legacy_session(
            manager.home_dir,
            selector.strip() if selector is not None else None,
            workspace=manager.workspace_dir,
            accepts_id=lambda name: HARNESS_SESSION_ID_PATTERN.fullmatch(name) is not None,
            migration_details=details,
        )
    except LegacyUpgradeError as exc:
        target = exc.session_id or selector
        subject = f"legacy session {target!r}" if target else "the latest legacy session"
        hint = ""
        if exc.recovery == "preview":
            hint = "Run fast-agent session migrate to preview older sessions."
        elif exc.recovery == "import_parent":
            hint = (
                "To start a separate copy of the parent conversation without its children, "
                "run in the same workspace and home:\n"
                f"  fast-agent session journal import {exc.session_id} --start"
            )
        raise AgentConfigError(f"Cannot upgrade {subject}: {exc}.", hint) from exc
    if manifest is None:
        return None

    typer.echo(
        f"Upgraded legacy session {manifest.session_id!r} to v9"
        f"{nested_summary(details.children)}; kept the original checkpoint.",
        err=True,
    )
    request.resume = manifest.session_id
    request.resume_instance = manifest.instance
    return _resolve_harness_resume_session(request, manager)


async def resume_bootstrap_model(request: AgentRunRequest) -> str | None:
    """Resolve the saved route before constructing a resumed agent instance."""
    with closing(_resume_manager(request)) as manager:
        stored = await _select_harness_resume_session(request, manager)
    if stored is None:
        if request.resume_endpoint:
            raise AgentConfigError(f"No session found to reconnect: {request.resume!r}.")
        return request.model

    agents = stored.snapshot.continuation.agents
    if (
        stored.instance
        and len(agents) == 1
        and not request.agent_cards
        and not request.card_tools
        and request.agent_name in (None, "agent")
    ):
        # A single-agent import can have a non-default name. Register that
        # conversation, not a new empty "agent" alongside it.
        name, saved = next(iter(agents.items()))
        if saved.journal and not saved.card_provenance:
            request.agent_name = name

    agent = _startup_agent(stored.snapshot)
    if agent and agent.model_overlay_refs:
        ref = agent.model_overlay_refs[0]
        if ref.ephemeral_source:
            from .resume_endpoint import reconnect_endpoint

            # Discovery may take time. Hydrate the same session we probed.
            request.resume = stored.session_id
            return await reconnect_endpoint(request, agent, ref)
    if request.resume_endpoint:
        raise AgentConfigError(
            "Cannot reconnect: the requested session has no --local or --model-url model."
        )
    if stored.instance and request.model:
        # A CLI replacement must survive hydration as well as bootstrap.
        request.resume_model_override = request.model
    return request.model or _agent_model_spec(agent)


def _startup_agent(snapshot: SessionSnapshot) -> SessionAgentSnapshot | None:
    continuation = snapshot.continuation
    snapshots = continuation.agents
    active = snapshots.get(continuation.active_agent or "")
    for agent in (active, *snapshots.values()):
        if agent and (strip_to_none(agent.model_spec) or strip_to_none(agent.model)):
            return agent
    return None


def snapshot_model_spec(snapshot: SessionSnapshot) -> str | None:
    """Return a runnable model spec from a persisted session snapshot."""
    return _agent_model_spec(_startup_agent(snapshot))


def _agent_model_spec(agent: SessionAgentSnapshot | None) -> str | None:
    if agent is None:
        return None
    if model_spec := strip_to_none(agent.model_spec):
        return model_spec
    model = strip_to_none(agent.model)
    provider = strip_to_none(agent.provider)
    if model and provider and not model.startswith(f"{provider}."):
        return f"{provider}.{model}"
    return model


def _disable_core_resume_for_harness_startup(fast: HarnessProvider) -> tuple[bool, object | None]:
    """Let harness persistence own initial session hydration for interactive runs."""
    args = getattr(fast, "args", None)
    if args is None:
        return False, None
    original = getattr(args, "resume_requested", None)
    if original is not True:
        return False, original
    args.resume_requested = False
    return True, original


def _restore_core_resume_flag(
    fast: HarnessProvider, disabled: bool, original: object | None
) -> None:
    if not disabled:
        return
    args = getattr(fast, "args", None)
    if args is not None:
        args.resume_requested = original


async def _close_hc_terminal_binding(session_manager: "SessionManager | None") -> None:
    from fast_agent.session.session_manager import SessionManager as ConcreteSessionManager

    if isinstance(session_manager, ConcreteSessionManager):
        await session_manager.close_terminal_binding_after_saves()


async def _bind_hc_terminal_session(
    request: AgentRunRequest,
    session: HarnessAppSession,
) -> None:
    from fast_agent.session.session_manager import SessionManager as ConcreteSessionManager

    session_manager = session.env.session_manager
    if (
        not request.is_repl
        or request.no_home
        or not isinstance(session_manager, ConcreteSessionManager)
    ):
        return
    from fast_agent.integrations.hc_children import hc_environment, read_hc_core_id

    env = hc_environment()
    if env is None:
        return
    core_id = await asyncio.to_thread(read_hc_core_id)
    session_manager.bind_terminal(
        env.terminal_id,
        core_id=core_id,
        default_agent=session.agent_app.resolve_target_agent_name(request.target_agent_name),
    )


def _inherit_worker_capture(
    request: AgentRunRequest,
    parent: HcParentSessionTarget | None,
    manager: SessionManager | None,
) -> None:
    # The lease can disappear between discovery and app.open(). Never start an
    # implicit recording if persistence fell back to a standalone session.
    if parent is None or parent.trace_context is None or manager is None:
        return
    child = manager.current_session
    link = child.snapshot.execution.child_link if child else None
    if link is None or link.tool_name != "hc" or link.parent_session_id != parent.parent_session_id:
        return
    request.atif_parent = parent.trace_context
    if request.atif2_output is None:
        from fast_agent.trace.writer import child_output

        request.atif2_output = child_output(parent.trace_context.output)


async def _run_harness_session(
    fast: HarnessProvider,
    request: AgentRunRequest,
    *,
    invoke_flow: Callable[[HarnessAppSession], Awaitable[None]],
    prepare: Callable[[], None] | None = None,
) -> None:
    from fast_agent.cli.runtime.hc_recovery import resolve_hc_parent_session
    from fast_agent.session.journal.sandbox import SandboxPolicyError

    hc_parent = await asyncio.to_thread(resolve_hc_parent_session, request)
    session_id = await _initial_harness_session_id(request, hc_parent=hc_parent)
    disabled_resume, original_resume = _disable_core_resume_for_harness_startup(fast)
    try:
        if request.resume_model_override or request.resume_instance is not None:
            from fast_agent.session.hydrator import SessionHydrationPolicy

            harness_cm = fast.harness(
                environment=request.environment,
                hydration_policy=SessionHydrationPolicy(
                    active_model_override=request.resume_model_override,
                    expected_instance=request.resume_instance,
                ),
            )
        elif hc_parent is not None:
            harness_cm = fast.harness(environment=request.environment, hc_parent=hc_parent)
        else:
            harness_cm = fast.harness(environment=request.environment)
        async with harness_cm as harness:
            if prepare is not None:
                prepare()
            app = harness.app()
            async with app.open(
                AppOpenRequest(session_id=session_id, agent=request.target_agent_name)
            ) as session:
                from fast_agent.cli.runtime.session_resume import resume_session_if_requested

                await resume_session_if_requested(session.agent_app, request)
                _inherit_worker_capture(request, hc_parent, session.env.session_manager)
                await _bind_hc_terminal_session(request, session)
                try:
                    await _run_flow_with_usage_report(
                        invoke_flow(session),
                        agent_app=session.agent_app,
                        quiet=cli_runtime_quiet(request),
                        session_manager=session.env.session_manager,
                    )
                except PromptExitError:
                    await _close_hc_terminal_binding(session.env.session_manager)
                    raise
                else:
                    await _close_hc_terminal_binding(session.env.session_manager)
    except PromptExitError as exc:
        raise SystemExit(0) from exc
    except SandboxPolicyError as exc:
        raise AgentConfigError(
            f"Cannot restore the saved sandbox: {exc}. "
            "Retry with the original provider and PTC settings. "
            "Saved helpers require checked, canonical PTC with @persist enabled."
        ) from exc
    except (
        ServerConfigError,
        ProviderKeyError,
        AgentConfigError,
        ServerInitializationError,
        EnvironmentStartupError,
        ModelConfigError,
        CircularDependencyError,
        UnknownEnvironmentError,
        SessionBusyError,
    ) as exc:
        fast._handle_error(exc)
        raise SystemExit(1) from exc
    finally:
        _restore_core_resume_flag(fast, disabled_resume, original_resume)


async def run_harness_cli_flow(
    fast: HarnessProvider,
    request: AgentRunRequest,
    *,
    flow: CliFlow,
    prepare: Callable[[], None] | None = None,
) -> None:
    await _run_harness_session(
        fast,
        request,
        prepare=prepare,
        invoke_flow=lambda session: flow(
            session.agent_app,
            request,
            session_manager=session.env.session_manager,
            harness_session=session.env.harness_session,
        ),
    )


async def run_cli_flow(
    fast: CliRuntimeProvider,
    request: AgentRunRequest,
    *,
    flow: CliFlow,
    prepare: Callable[[], None] | None = None,
) -> None:
    if should_use_harness_startup(request):
        await run_harness_cli_flow(fast, request, flow=flow, prepare=prepare)
        return

    if prepare is not None:
        prepare()
    try:
        async with fast.run(environment=request.environment) as agent_app:
            await flow(agent_app, request)
    except SessionBusyError as exc:
        fast._handle_error(exc)
        raise SystemExit(1) from exc


async def run_harness_parallel_cli_flow(
    fast: HarnessProvider,
    request: AgentRunRequest,
    fan_out_agent_names: list[str],
    *,
    flow: ParallelCliFlow,
) -> None:
    await _run_harness_session(
        fast,
        request,
        invoke_flow=lambda session: flow(
            session.agent_app,
            request,
            fan_out_agent_names,
            session_manager=session.env.session_manager,
            harness_session=session.env.harness_session,
        ),
    )


async def run_parallel_cli_flow(
    fast: CliRuntimeProvider,
    request: AgentRunRequest,
    fan_out_agent_names: list[str],
    *,
    flow: ParallelCliFlow,
) -> None:
    if should_use_harness_startup(request):
        await run_harness_parallel_cli_flow(
            fast,
            request,
            fan_out_agent_names,
            flow=flow,
        )
        return

    try:
        async with fast.run(environment=request.environment) as agent_app:
            await flow(agent_app, request, fan_out_agent_names)
    except SessionBusyError as exc:
        fast._handle_error(exc)
        raise SystemExit(1) from exc
