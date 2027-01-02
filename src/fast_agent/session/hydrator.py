from __future__ import annotations

import asyncio
import inspect
import json
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from fast_agent.core.exceptions import AgentConfigError
from fast_agent.interfaces import AgentBackedToolProvider
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompts.prompt_load import (
    load_prompt,
    load_transcript_into_agent,
    rehydrate_usage_from_history,
)
from fast_agent.mcp.server_lifecycle import server_inventory_for
from fast_agent.ptc.catalog import PtcBindings

from .format import is_journal
from .ptc_checkpoint import HelperScope, read_store
from .snapshot import (
    ImageGenSessionAgent,
    PtcBindingsRestorer,
    PtcSessionAgent,
    PtcStoreProvider,
    SessionAgentSnapshot,
    SessionAttachmentRef,
    SessionHttpMcpServerSnapshot,
    SessionRequestSettingsSnapshot,
    SessionSnapshot,
    StoredSession,
    is_credential_free_http_mcp_url,
    load_session_snapshot,
    set_session_receipt_watermark,
)
from .subagent_runs import restore_subagent_usage

if TYPE_CHECKING:
    from fast_agent.config import MCPServerSettings
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session.git_metadata import GitMetadata
    from fast_agent.session.snapshot import SessionGitSnapshot

    from .journal.conversation import Conversation
    from .journal.wire import Manifest
    from .session_manager import Session

type HydratableSession = Session | StoredSession


DEFAULT_RESTORE_EVENT_MAX_AGE_MS = 24 * 60 * 60 * 1000


def _report_missing_bindings(
    agent_name: str, unresolved: frozenset[str], warnings: list[SessionHydrationWarning]
) -> None:
    if not unresolved:
        return
    examples = ", ".join(sorted(unresolved)[:5])
    if len(unresolved) > 5:
        examples += f", and {len(unresolved) - 5} more"
    warnings.append(
        SessionHydrationWarning(
            code="ptc-bindings-unresolved",
            message=f"Unavailable PTC bindings for {agent_name!r} ({examples}).",
            agent_name=agent_name,
        )
    )


@dataclass(slots=True, frozen=True)
class SessionHydrationPolicy:
    restore_transcript: bool = True
    restore_usage: bool = True
    restore_prompt: bool = True
    restore_runtime_state: bool = True
    active_model_override: str | None = None
    expected_instance: str | None = None
    restore_journal_sandbox: bool = False
    reset_missing: bool = False

    @classmethod
    def for_fork(cls) -> "SessionHydrationPolicy":
        """Install only the fork's conversations; leave runtime resources alone."""
        return cls(
            restore_prompt=False,
            restore_runtime_state=False,
            restore_journal_sandbox=True,
            reset_missing=True,
        )

    @classmethod
    def for_refresh(cls) -> "SessionHydrationPolicy":
        return cls(
            restore_transcript=True,
            restore_usage=True,
            restore_prompt=False,
            restore_runtime_state=False,
        )


@dataclass(slots=True)
class SessionHydrationWarning:
    code: str
    message: str
    agent_name: str | None = None
    ref: str | None = None


@dataclass(slots=True)
class SessionHydrationResult:
    session: HydratableSession
    snapshot: SessionSnapshot
    loaded_agents: dict[str, Path]
    restored_prompts: dict[str, str]
    skipped_agents: list[str]
    missing_history_files: list[str]
    warnings: list[SessionHydrationWarning] = field(default_factory=list)
    usage_notices: list[str] = field(default_factory=list)
    active_agent: str | None = None


class NonResumableSessionError(RuntimeError):
    """Raised when attempting to hydrate an execution-only session."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"Session {session_id!r} is not resumable")


@dataclass(slots=True)
class _JournalRestore:
    """One verified selection for every agent, before any live state changes."""

    manifest: Manifest
    profile: SessionSnapshot
    conversations: dict[str, Conversation]

    @classmethod
    def read(cls, session: HydratableSession) -> _JournalRestore:
        from .journal import local, retention
        from .journal.application import check_workspace, profile
        from .journal.conversation import read_revision

        with retention.reading(session.directory):
            if isinstance(session, StoredSession):
                workspace = None
                snapshot = local.recover(session.directory)
                if session.instance is not None and snapshot.view.instance != session.instance:
                    raise ValueError("Journal session instance changed")
            else:
                # The lease already recovered and verified this prefix. Recheck
                # its publication before loading the selected objects, not the log.
                assert session.journal is not None
                workspace = session.manager.workspace_dir
                snapshot = session.journal.snapshot
                with local.directory(session.directory) as folder:
                    if local.read_manifest(folder, session.session_id) != snapshot.manifest:
                        raise ValueError("Journal publication changed before hydration")
                check_workspace(snapshot.manifest, workspace)
            metadata = profile(snapshot)
            if metadata.session_id != session.session_id:
                raise ValueError("Journal session identity changed")
            conversations: dict[str, Conversation] = {}
            for name, history in snapshot.view.agents.items():
                head = history.head()
                if head.in_progress:
                    raise ValueError(
                        f"Interrupted turn for {name!r}; run fast-agent session journal repair "
                        f"{shlex.quote(session.session_id)} --agent {shlex.quote(name)} "
                        "before resuming"
                    )
                if workspace is None and head.root.registry is not None:
                    raise ValueError("Restoring journal helpers requires an owned session")
                # An unowned read has no trusted workspace and cannot load a registry.
                conversations[name] = read_revision(
                    snapshot, workspace or session.directory, name, snapshot.view.cursor(name).tip
                )
        return cls(snapshot.manifest, metadata, conversations)

    def preflight(
        self, agents: Mapping[str, AgentProtocol], policy: SessionHydrationPolicy
    ) -> None:
        """Reject incompatible peers before resetting any live conversation."""
        from fast_agent.agents.mcp_agent import McpAgent

        from .journal.sandbox import SandboxPolicyError

        for name, conversation in self.conversations.items():
            agent = agents.get(name)
            if agent is None:
                continue
            image = conversation.sandbox
            if not isinstance(agent, McpAgent):
                if image.store is not None and (
                    not isinstance(agent, PtcStoreProvider)
                    or agent.ptc_store is None
                    or image.store.function_state is not None
                ):
                    raise ValueError(f"Cannot restore journal sandbox for {name!r}")
                if image.bindings not in (None, PtcBindings({}, {})) and not isinstance(
                    agent, PtcBindingsRestorer
                ):
                    raise ValueError(f"Cannot restore journal bindings for {name!r}")
                continue
            saved = self.profile.continuation.agents[name]
            if policy.restore_runtime_state and saved.ptc_enabled:
                # Resume can enable PTC or attach a different provider. Check immutable
                # host restrictions now and the selected runtime again at installation.
                if image.store is not None and image.store.function_state is not None:
                    context = agent.context
                    settings = context.config.ptc if context and context.config else None
                    if (
                        not settings
                        or settings.function_persistence != "session"
                        or not settings.type_check
                    ):
                        raise SandboxPolicyError(
                            "session helpers unavailable under current PTC policy"
                        )
                if not agent.ptc_enabled or (
                    saved.provider
                    and agent.llm
                    and saved.provider != agent.llm.provider.config_name
                ):
                    continue
            image.check_policy(agent)

    def check_owner(self, session: HydratableSession) -> None:
        if isinstance(session, StoredSession):
            return
        if (
            session.manager.get_owned_session(session) is not session
            or session.journal is None
            or session.journal.snapshot.manifest != self.manifest
        ):
            raise ValueError("Journal ownership or selection changed during hydration")


@dataclass(slots=True)
class _HydrationState:
    journal: _JournalRestore | None = None
    loaded_agents: dict[str, Path] = field(default_factory=dict)
    restored_prompts: dict[str, str] = field(default_factory=dict)
    skipped_agents: list[str] = field(default_factory=list)
    missing_history_files: list[str] = field(default_factory=list)
    warnings: list[SessionHydrationWarning] = field(default_factory=list)
    usage_notices: list[str] = field(default_factory=list)


@runtime_checkable
class _McpAttachCapable(Protocol):
    async def attach_mcp_server(
        self,
        *,
        server_name: str,
        server_config: object | None = None,
        options: object | None = None,
    ) -> object: ...

    def list_attached_mcp_servers(self) -> list[str]: ...


def _git_state_changes(persisted: "SessionGitSnapshot", captured: "GitMetadata") -> list[str]:
    changes: list[str] = []
    if persisted.repository_root != captured.repository_root:
        changes.append(f"repository {persisted.repository_root} -> {captured.repository_root}")
    if persisted.branch != captured.branch:
        changes.append(
            f"branch {_git_display(persisted.branch)} -> {_git_display(captured.branch)}"
        )
    if persisted.commit != captured.commit:
        changes.append(f"commit {persisted.commit[:7]} -> {captured.commit[:7]}")
    if persisted.dirty != captured.dirty:
        changes.append(
            "working tree "
            f"{_git_dirty_display(persisted.dirty)} -> {_git_dirty_display(captured.dirty)}"
        )
    return changes


def _git_display(value: str | None) -> str:
    return value or "(detached)"


def _git_dirty_display(value: bool) -> str:
    return "dirty" if value else "clean"


class SessionHydrator:
    async def hydrate_session(
        self,
        *,
        session: HydratableSession,
        agents: Mapping[str, AgentProtocol],
        fallback_agent_name: str | None,
        policy: SessionHydrationPolicy | None = None,
        switch_from: Session | None = None,
    ) -> SessionHydrationResult:
        warnings: list[SessionHydrationWarning] = []
        state = _HydrationState(warnings=warnings)
        journal = (
            is_journal(session.directory)
            if isinstance(session, StoredSession)
            else session.journal is not None
        )
        if journal:
            state.journal = await asyncio.to_thread(_JournalRestore.read, session)
            snapshot = state.journal.profile
        else:
            snapshot = self._load_snapshot(session=session, warnings=warnings)
        if not snapshot.execution.resumable:
            raise NonResumableSessionError(snapshot.session_id)
        warnings.extend(await asyncio.to_thread(self._git_state_warnings, snapshot))
        if state.journal is not None:
            state.journal.check_owner(session)
            agent_snapshots = snapshot.continuation.agents
        else:
            agent_snapshots = self._select_agent_snapshots(
                session=session,
                snapshot=snapshot,
                agents=agents,
                fallback_agent_name=fallback_agent_name,
            )
        effective_policy = policy or SessionHydrationPolicy()
        if state.journal is not None and effective_policy.reset_missing:
            state.journal.preflight(agents, effective_policy)
        try:
            return await self._install_session(
                session,
                agents,
                fallback_agent_name,
                effective_policy,
                snapshot,
                agent_snapshots,
                state,
            )
        except BaseException:
            # A runtime attachment or binding can still fail after a peer was
            # replaced. Never let those partially installed agents save to the source.
            if switch_from is not None:
                try:
                    await self.hydrate_session(
                        session=switch_from,
                        agents=agents,
                        fallback_agent_name=fallback_agent_name,
                        policy=effective_policy,
                    )
                except BaseException:
                    switch_from.abort()
                    raise
            raise

    async def _install_session(
        self,
        session: HydratableSession,
        agents: Mapping[str, AgentProtocol],
        fallback_agent_name: str | None,
        effective_policy: SessionHydrationPolicy,
        snapshot: SessionSnapshot,
        agent_snapshots: Mapping[str, SessionAgentSnapshot],
        state: _HydrationState,
    ) -> SessionHydrationResult:
        warnings = state.warnings
        # hc child usage already attributed to sealed receipts must stay attributed.
        if not isinstance(session, StoredSession):
            set_session_receipt_watermark(session, snapshot.analysis.receipt_watermark)

        if effective_policy.restore_runtime_state:
            for name, agent in agents.items():
                if name not in agent_snapshots and isinstance(agent, PtcSessionAgent):
                    await agent.clear_session_ptc(refresh_instruction=False)
                reset_events = getattr(agent, "reset_events", None)
                if callable(reset_events):
                    try:
                        result = reset_events()
                        if inspect.isawaitable(result):
                            await result
                    except Exception as exc:
                        warnings.append(
                            SessionHydrationWarning(
                                code="event-subscription-reset-failed",
                                message=(
                                    f"Failed to reset previous event subscriptions for agent "
                                    f"'{name}': {exc}"
                                ),
                                agent_name=name,
                            )
                        )
                else:
                    from fast_agent.mcp.types import McpAgentProtocol

                    if isinstance(agent, McpAgentProtocol):
                        aggregator = getattr(agent, "aggregator", None)
                        has_tracked_tasks = getattr(aggregator, "has_tracked_tasks", None)
                        if (
                            aggregator is not None
                            and callable(has_tracked_tasks)
                            and has_tracked_tasks()
                        ):
                            try:
                                task_reset = aggregator.tasks.reset()
                                if inspect.isawaitable(task_reset):
                                    await task_reset
                            except Exception as exc:
                                warnings.append(
                                    SessionHydrationWarning(
                                        code="mcp-task-reset-failed",
                                        message=(
                                            f"Failed to reset tracked MCP tasks for agent "
                                            f"'{name}': {exc}"
                                        ),
                                        agent_name=name,
                                    )
                                )

        active_name = snapshot.continuation.active_agent or fallback_agent_name
        for agent_name, agent_snapshot in agent_snapshots.items():
            if effective_policy.active_model_override and agent_name == active_name:
                # Restore history and tools, but not the previous provider's
                # route or sampling defaults. Leave the checkpoint untouched.
                agent_snapshot = agent_snapshot.model_copy(
                    update={
                        "model_spec": effective_policy.active_model_override,
                        "model_overlay_refs": [],
                        "request_settings": None,
                    }
                )
            await self._hydrate_agent(
                session=session,
                snapshot=snapshot,
                agent_name=agent_name,
                agent_snapshot=agent_snapshot,
                agents=agents,
                policy=effective_policy,
                state=state,
            )

        if effective_policy.reset_missing:
            # Metadata-only agents have no conversation either. Do not carry
            # the source into a new root on the next send.
            for name, agent in agents.items():
                if name not in state.loaded_agents:
                    load_transcript_into_agent(agent, [])
                    if agent.usage_accumulator is not None:
                        agent.usage_accumulator.reset()
                if state.journal is None or name not in state.loaded_agents:
                    self._clear_last_turn(agent)
        if effective_policy.restore_usage and not isinstance(session, StoredSession):
            await self._restore_subagent_usage(session, agents, state)

        active_agent = self._resolve_active_agent(
            snapshot=snapshot,
            agents=agents,
            loaded_agents=state.loaded_agents,
            fallback_agent_name=fallback_agent_name,
            warnings=state.warnings,
        )
        return SessionHydrationResult(
            session=session,
            snapshot=snapshot,
            loaded_agents=state.loaded_agents,
            restored_prompts=state.restored_prompts,
            skipped_agents=state.skipped_agents,
            missing_history_files=state.missing_history_files,
            warnings=state.warnings,
            usage_notices=state.usage_notices,
            active_agent=active_agent,
        )

    @staticmethod
    def _git_state_warnings(snapshot: SessionSnapshot) -> list[SessionHydrationWarning]:
        git_state = snapshot.continuation.git
        if git_state is None:
            return []

        persisted = git_state.current or git_state.started
        if persisted is None:
            return []

        from fast_agent.session.git_metadata import capture_git_metadata

        captured = capture_git_metadata(Path(persisted.cwd))
        if captured is None:
            return []

        changes = _git_state_changes(persisted, captured)
        if not changes:
            return []

        return [
            SessionHydrationWarning(
                code="git-state-changed",
                message=f"Git state changed since session save: {'; '.join(changes)}.",
                ref=persisted.repository_root,
            )
        ]

    async def _hydrate_agent(
        self,
        *,
        session: HydratableSession,
        snapshot: SessionSnapshot,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        agents: Mapping[str, AgentProtocol],
        policy: SessionHydrationPolicy,
        state: _HydrationState,
    ) -> None:
        agent = agents.get(agent_name)
        if agent is None:
            self._record_missing_agent(agent_name, state)
            return

        if policy.restore_runtime_state:
            self._restore_agent_shell(
                session, snapshot, agent, agent_name, agent_snapshot, state.warnings
            )
            await self._restore_runtime_state(
                agent=agent,
                agent_name=agent_name,
                agent_snapshot=agent_snapshot,
                agents=agents,
                warnings=state.warnings,
                usage_notices=state.usage_notices,
            )
        if state.journal is not None:
            if conversation := state.journal.conversations.get(agent_name):
                state.journal.check_owner(session)
                await self._restore_journal_agent(
                    session, agent_name, agent, conversation, policy, state
                )
        else:
            if policy.restore_transcript:
                await self._restore_agent_transcript(
                    session, agent_name, agent, agent_snapshot, policy, state
                )
            if policy.restore_runtime_state:
                # History replacement clears the store. Reserve verified helper names
                # before reconciling newly connected tools, so they cannot claim one.
                self._restore_agent_ptc_store(
                    session, agent, agent_name, agent_snapshot, state.warnings
                )
            if policy.restore_runtime_state or agent_name in state.loaded_agents:
                await self._restore_ptc_bindings(agent, agent_name, agent_snapshot, state.warnings)
        if policy.restore_prompt:
            self._restore_agent_prompt(agent_name, agent, agent_snapshot, state)

    @staticmethod
    def _clear_last_turn(agent: AgentProtocol) -> None:
        from fast_agent.agents.llm_agent import LlmAgent
        from fast_agent.agents.tool_agent import ToolAgent

        if isinstance(agent, LlmAgent):
            agent.clear_last_turn_cancellation()
        if isinstance(agent, ToolAgent):
            agent.last_turn_messages = []

    @staticmethod
    async def _restore_journal_agent(
        session: HydratableSession,
        agent_name: str,
        agent: AgentProtocol,
        conversation: Conversation,
        policy: SessionHydrationPolicy,
        state: _HydrationState,
    ) -> None:
        from fast_agent.agents.mcp_agent import McpAgent

        image = conversation.sandbox
        restore_sandbox = policy.restore_runtime_state or policy.restore_journal_sandbox
        if restore_sandbox and isinstance(agent, McpAgent):
            image.check_policy(agent)
        if policy.restore_transcript:
            load_transcript_into_agent(agent, conversation.messages)
            SessionHydrator._clear_last_turn(agent)
            # This is the published source, not a standalone transcript file.
            state.loaded_agents[agent_name] = session.directory / "session.json"
            if policy.restore_usage:
                conversation.install_usage(agent)

        # History replacement clears the store. Install only the verified root,
        # never PTC hints from a profile or neighboring legacy checkpoint.
        if restore_sandbox:
            if isinstance(agent, McpAgent):
                unresolved = await image.install(agent)
                _report_missing_bindings(agent_name, unresolved, state.warnings)
                return
            target = agent.ptc_store if isinstance(agent, PtcStoreProvider) else None
            if image.store is not None:
                if target is None or image.store.function_state is not None:
                    raise ValueError(f"Cannot restore journal sandbox for {agent_name!r}")
                target.copy_values_from(image.store)
            elif target is not None:
                target.clear()
        if (restore_sandbox or policy.restore_transcript) and image.bindings is not None:
            if isinstance(agent, PtcBindingsRestorer):
                unresolved = await agent.restore_ptc_bindings(image.bindings)
                _report_missing_bindings(agent_name, unresolved, state.warnings)
            elif image.bindings != PtcBindings({}, {}):
                raise ValueError(f"Cannot restore journal bindings for {agent_name!r}")

    @staticmethod
    def _record_missing_agent(agent_name: str, state: _HydrationState) -> None:
        state.skipped_agents.append(agent_name)
        state.warnings.append(
            SessionHydrationWarning(
                code="missing-agent",
                message=f"Persisted agent {agent_name!r} is not available in this runtime",
                agent_name=agent_name,
            )
        )

    @staticmethod
    def _restore_agent_shell(
        session: HydratableSession,
        snapshot: SessionSnapshot,
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        warnings: list[SessionHydrationWarning],
    ) -> None:
        if agent_snapshot.shell_enabled is not True:
            return

        from fast_agent.agents.mcp_agent import McpAgent

        if not isinstance(agent, McpAgent) or agent.shell_runtime_enabled:
            return
        context = agent.context
        if context is not None and context.no_shell:
            reason = "shell access was explicitly disabled"
        elif snapshot.continuation.lineage.acp_session_id is not None or (
            context is not None and context.acp is not None
        ):
            reason = "ACP sessions require current client authorization"
        elif (
            isinstance(session, StoredSession)
            or (saved_cwd := snapshot.continuation.cwd) is None
            or Path(saved_cwd).expanduser().resolve() != session.manager.workspace_dir
        ):
            reason = "the saved workspace does not match the current workspace"
        else:
            try:
                agent.enable_shell(access_mode="resumed")
            except (OSError, ValueError) as exc:
                reason = f"shell runtime could not be started ({exc})"
            else:
                return

        warnings.append(
            SessionHydrationWarning(
                code="shell-restore-skipped",
                message=f"Did not restore shell access for agent {agent_name!r}: {reason}.",
                agent_name=agent_name,
            )
        )

    @staticmethod
    async def _restore_ptc_bindings(
        agent: AgentProtocol,
        agent_name: str,
        snapshot: SessionAgentSnapshot,
        warnings: list[SessionHydrationWarning],
    ) -> None:
        if not isinstance(agent, PtcBindingsRestorer):
            return
        if snapshot.ptc_bindings is None:
            if snapshot.ptc_enabled:
                warnings.append(
                    SessionHydrationWarning(
                        code="ptc-bindings-missing",
                        message=(
                            f"The session has no saved PTC bindings for {agent_name!r}. "
                            "Check current tool names before reusing old calls."
                        ),
                        agent_name=agent_name,
                    )
                )
            return
        try:
            unresolved = await agent.restore_ptc_bindings(snapshot.ptc_bindings)
        except ValueError:
            # Drop any earlier names too: runtime-only hydration keeps the agent's ledger.
            await agent.restore_ptc_bindings(PtcBindings({}, {}))
            warnings.append(
                SessionHydrationWarning(
                    code="ptc-bindings-invalid",
                    message=(
                        f"The session's saved PTC bindings for {agent_name!r} are invalid. "
                        "Check current tool names before reusing old calls."
                    ),
                    agent_name=agent_name,
                )
            )
            return
        _report_missing_bindings(agent_name, unresolved, warnings)

    @staticmethod
    def _restore_agent_ptc_store(
        session: HydratableSession,
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        warnings: list[SessionHydrationWarning],
    ) -> None:
        from .session_manager import ptc_store_filename

        filename = agent_snapshot.ptc_store_file
        if filename is None:
            return
        store = agent.ptc_store if isinstance(agent, PtcStoreProvider) else None
        if store is None:
            reason = "programmatic tool calling is not enabled"
        else:
            try:
                if filename != ptc_store_filename(agent_name):
                    raise ValueError("unexpected PTC filename")
                document = json.loads(read_store(session.directory / filename))
                store.restore_values(document)
            except (OSError, ValueError, RecursionError) as exc:
                store.clear()
                reason = f"could not read the PTC checkpoint ({type(exc).__name__})"
            else:
                if "functions" not in document:
                    return
                try:
                    if (
                        isinstance(session, StoredSession)
                        or session.manager.get_owned_session(session) is not session
                    ):
                        raise ValueError("not an owned session")
                    scope = HelperScope(
                        session.manager.workspace_dir, session.directory, agent_name
                    )
                    store.restore_verified_functions(scope.verify(document))
                except (OSError, ValueError, RuntimeError):
                    warnings.append(
                        SessionHydrationWarning(
                            code="ptc-helpers-restore-skipped",
                            message=(
                                f"Could not verify saved PTC helpers for {agent_name!r}. "
                                "Stored data was restored. Re-declare trusted helpers with @persist."
                            ),
                            agent_name=agent_name,
                        )
                    )
                return
        warnings.append(
            SessionHydrationWarning(
                code="ptc-store-restore-skipped",
                message=f"Did not restore stored PTC values for agent {agent_name!r}: {reason}.",
                agent_name=agent_name,
            )
        )

    async def _restore_agent_transcript(
        self,
        session: HydratableSession,
        agent_name: str,
        agent: AgentProtocol,
        agent_snapshot: SessionAgentSnapshot,
        policy: SessionHydrationPolicy,
        state: _HydrationState,
    ) -> None:
        history_file = agent_snapshot.history_file
        if history_file is None:
            return

        history_path = session.directory / history_file
        if not history_path.exists():
            state.missing_history_files.append(history_file)
            state.warnings.append(
                SessionHydrationWarning(
                    code="missing-history-file",
                    message=(
                        f"Persisted history file {history_file!r} is missing for agent"
                        f" {agent_name!r}"
                    ),
                    agent_name=agent_name,
                    ref=history_file,
                )
            )
            return

        try:
            notice = await self._load_agent_transcript(agent, history_path, policy)
        except Exception as exc:
            state.warnings.append(
                SessionHydrationWarning(
                    code="history-load-failed",
                    message=f"Failed to restore history for agent {agent_name!r}: {exc}",
                    agent_name=agent_name,
                    ref=history_file,
                )
            )
            return

        state.loaded_agents[agent_name] = history_path
        if notice:
            state.usage_notices.append(notice)

    @staticmethod
    async def _load_agent_transcript(
        agent: AgentProtocol,
        history_path: Path,
        policy: SessionHydrationPolicy,
    ) -> str | None:
        messages = await asyncio.to_thread(load_prompt, history_path)
        load_transcript_into_agent(agent, messages)
        if policy.restore_usage and agent.usage_accumulator is not None:
            agent.usage_accumulator.reset()
        if policy.restore_usage:
            return rehydrate_usage_from_history(agent, messages)
        return None

    @staticmethod
    async def _restore_subagent_usage(
        session: Session, agents: Mapping[str, AgentProtocol], state: _HydrationState
    ) -> None:
        try:
            await restore_subagent_usage(
                session, {name: agents[name] for name in state.loaded_agents}
            )
        except OSError as exc:
            state.warnings.append(
                SessionHydrationWarning(
                    code="subagent-usage-load-failed",
                    message=f"Failed to restore subagent usage: {exc}",
                )
            )

    @staticmethod
    def _restore_agent_prompt(
        agent_name: str,
        agent: AgentProtocol,
        agent_snapshot: SessionAgentSnapshot,
        state: _HydrationState,
    ) -> None:
        resolved_prompt = agent_snapshot.resolved_prompt
        if resolved_prompt is None:
            return
        try:
            agent.set_instruction(resolved_prompt)
        except Exception as exc:
            state.warnings.append(
                SessionHydrationWarning(
                    code="prompt-restore-failed",
                    message=f"Failed to restore prompt for agent {agent_name!r}: {exc}",
                    agent_name=agent_name,
                )
            )
        else:
            restored_instruction = agent.instruction
            state.restored_prompts[agent_name] = restored_instruction
            default_params = getattr(getattr(agent, "config", None), "default_request_params", None)
            if default_params is not None:
                default_params.system_prompt = restored_instruction
            llm = getattr(agent, "llm", None)
            llm_params = getattr(llm, "default_request_params", None) if llm is not None else None
            if llm_params is not None:
                llm_params.system_prompt = restored_instruction

    async def _restore_runtime_state(
        self,
        *,
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        agents: Mapping[str, AgentProtocol],
        warnings: list[SessionHydrationWarning],
        usage_notices: list[str],
    ) -> None:
        # Before the model, whose attachment decides PTC with the session's own setting.
        restored_ptc = agent_snapshot.ptc_enabled
        if isinstance(agent, PtcSessionAgent):
            if restored_ptc is None:
                await agent.clear_session_ptc(refresh_instruction=False)
            else:
                agent.restore_ptc(restored_ptc)
        await self._restore_agent_model(
            agent=agent,
            agent_name=agent_name,
            agent_snapshot=agent_snapshot,
            warnings=warnings,
        )
        if restored_ptc and isinstance(agent, PtcSessionAgent) and not agent.ptc_enabled:
            warnings.append(
                SessionHydrationWarning(
                    code="ptc-restore-fallback",
                    message=(
                        f"Agent {agent_name!r} used programmatic tool calling, which this "
                        "environment cannot serve; it resumes with direct tools."
                    ),
                    agent_name=agent_name,
                )
            )
        self._restore_image_gen(agent, agent_name, agent_snapshot, warnings)
        self._restore_agent_request_settings(agent, agent_name, agent_snapshot, warnings)
        self._restore_agent_capability_mode(agent, agent_name, agent_snapshot, warnings)
        await self._restore_mcp_attachments(agent, agent_name, agent_snapshot, warnings)
        await self._restore_event_subscriptions(
            agent, agent_name, agent_snapshot, warnings, usage_notices
        )
        await self._restore_mcp_tasks(agent, agent_name, agent_snapshot, warnings, usage_notices)
        self._restore_agent_tool_attachments(agent, agent_name, agent_snapshot, agents, warnings)

    @staticmethod
    def _restore_image_gen(
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        warnings: list[SessionHydrationWarning],
    ) -> None:
        """Re-apply an image generation choice made with /image-gen, after the model is restored."""
        saved = agent_snapshot.image_gen
        if saved is None or not isinstance(agent, ImageGenSessionAgent):
            return
        try:
            agent.set_image_gen(None if saved == "off" else saved)
        except Exception as exc:
            warnings.append(
                SessionHydrationWarning(
                    code="image-gen-restore-failed",
                    message=(
                        f"Agent {agent_name!r} used image generation ({saved}), which could not "
                        f"be restored: {exc}"
                    ),
                    agent_name=agent_name,
                )
            )

    async def _restore_agent_model(
        self,
        *,
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        warnings: list[SessionHydrationWarning],
    ) -> None:
        model_spec = self._resolve_model_spec(
            agent=agent,
            agent_name=agent_name,
            agent_snapshot=agent_snapshot,
            warnings=warnings,
        )
        if model_spec is None:
            return
        try:
            model_result = agent.set_model(model_spec)
            if inspect.isawaitable(model_result):
                await model_result
        except Exception as exc:
            warnings.append(
                SessionHydrationWarning(
                    code="model-restore-failed",
                    message=f"Failed to restore model for agent {agent_name!r}: {exc}",
                    agent_name=agent_name,
                    ref=model_spec,
                )
            )

    def _restore_agent_request_settings(
        self,
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        warnings: list[SessionHydrationWarning],
    ) -> None:
        request_settings = agent_snapshot.request_settings
        if request_settings is None:
            return
        llm = agent.llm
        if (
            request_settings.max_tokens is not None
            and llm is not None
            and llm.provider == Provider.CODEX_RESPONSES
        ):
            warnings.append(
                SessionHydrationWarning(
                    code="unsupported-max-tokens-discarded",
                    message=(
                        f"Discarded persisted max_tokens for Codex Responses agent "
                        f"{agent_name!r}; the endpoint does not support output token limits."
                    ),
                    agent_name=agent_name,
                )
            )
            request_settings = request_settings.model_copy(update={"max_tokens": None})
        try:
            self._apply_request_settings(agent, request_settings)
        except Exception as exc:
            warnings.append(
                SessionHydrationWarning(
                    code="request-settings-restore-failed",
                    message=f"Failed to restore request settings for agent {agent_name!r}: {exc}",
                    agent_name=agent_name,
                )
            )

    @staticmethod
    def _restore_agent_capability_mode(
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        warnings: list[SessionHydrationWarning],
    ) -> None:
        capability_mode = agent_snapshot.capability_mode
        if capability_mode is None:
            return

        from fast_agent.core.agent_capabilities import (
            AgentCapabilityMode,
            set_agent_capability_mode,
        )

        try:
            set_agent_capability_mode(agent, AgentCapabilityMode(capability_mode))
        except AgentConfigError as exc:
            warnings.append(
                SessionHydrationWarning(
                    code="capability-mode-restore-conflict",
                    message=(
                        f"Could not restore capability mode {capability_mode!r} for agent "
                        f"{agent_name!r}: {exc}"
                    ),
                    agent_name=agent_name,
                )
            )

    async def _restore_mcp_attachments(
        self,
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        warnings: list[SessionHydrationWarning],
    ) -> None:
        server_names = self._persisted_attached_mcp_servers(agent_snapshot.attachment_refs)
        if not server_names or not isinstance(agent, _McpAttachCapable):
            return

        persisted_http_servers = {entry.name: entry for entry in agent_snapshot.http_mcp_servers}
        attached = set(agent.list_attached_mcp_servers())
        # Do not spend a second startup budget on a target awaiting manual retry.
        inventory = server_inventory_for(agent)
        for server_name in server_names:
            if server_name in attached or (inventory and inventory.awaiting_retry(server_name)):
                continue
            fallback_config = self._validated_persisted_http_server_config(
                persisted_http_servers.get(server_name)
            )
            try:
                registered = self._is_registered_mcp_server(agent, server_name)
                if registered is False and fallback_config is not None:
                    await agent.attach_mcp_server(
                        server_name=server_name,
                        server_config=fallback_config,
                    )
                else:
                    try:
                        await agent.attach_mcp_server(server_name=server_name)
                    except ValueError as exc:
                        if (
                            registered is None
                            and fallback_config is not None
                            and "not found in registry" in str(exc)
                        ):
                            await agent.attach_mcp_server(
                                server_name=server_name,
                                server_config=fallback_config,
                            )
                        else:
                            raise
            except Exception as exc:
                warnings.append(
                    SessionHydrationWarning(
                        code="attachment-restore-failed",
                        message=(
                            f"Failed to restore MCP attachment {server_name!r} for agent"
                            f" {agent_name!r}: {exc}"
                        ),
                        agent_name=agent_name,
                        ref=server_name,
                    )
                )
            else:
                attached.add(server_name)

    def _is_registered_mcp_server(
        self,
        agent: AgentProtocol,
        server_name: str,
    ) -> bool | None:
        context = getattr(agent, "context", None)
        server_registry = getattr(context, "server_registry", None)
        registry = getattr(server_registry, "registry", None)
        if not isinstance(registry, Mapping):
            return None
        return server_name in registry

    def _validated_persisted_http_server_config(
        self,
        entry: SessionHttpMcpServerSnapshot | None,
    ) -> MCPServerSettings | None:
        if entry is None:
            return None
        if entry.transport not in ("http", "sse"):
            return None
        url = entry.url.strip()
        if not is_credential_free_http_mcp_url(url):
            return None

        from fast_agent.config import MCPServerSettings
        from fast_agent.mcp.hf_auth import add_hf_auth_header

        return MCPServerSettings(
            name=entry.name,
            transport=entry.transport,
            url=url,
            headers=add_hf_auth_header(url, None),
            protocol_mode=entry.protocol_mode,
        )

    async def _restore_mcp_tasks(
        self,
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        warnings: list[SessionHydrationWarning],
        usage_notices: list[str],
    ) -> None:
        from fast_agent.mcp.types import McpAgentProtocol

        if not isinstance(agent, McpAgentProtocol):
            return

        if agent_snapshot.mcp_task_next_handle > 1:
            agent.aggregator.tasks.advance_next_handle_num(agent_snapshot.mcp_task_next_handle)

        if not agent_snapshot.mcp_tasks:
            return

        attached = set(agent.list_attached_mcp_servers())
        restored_count = 0
        wake_count = 0
        for entry in agent_snapshot.mcp_tasks:
            is_pending_terminal = entry.pending_wake and (
                entry.expired or entry.status in {"completed", "failed", "cancelled"}
            )
            if not is_pending_terminal:
                if entry.server not in attached:
                    warnings.append(
                        SessionHydrationWarning(
                            code="mcp-task-restore-failed",
                            message=(
                                f"Could not restore MCP task '{entry.handle}' ({entry.tool_name}) on "
                                f"server '{entry.server}' for agent '{agent_name}': server is not attached."
                            ),
                            agent_name=agent_name,
                            ref=f"{entry.server}/{entry.tool_name}",
                        )
                    )
                    continue
                current_identity = agent.aggregator.server_identity(entry.server)
                if (
                    entry.server_identity is None
                    or current_identity is None
                    or current_identity != entry.server_identity
                ):
                    warnings.append(
                        SessionHydrationWarning(
                            code="mcp-task-restore-failed",
                            message=(
                                f"Could not restore MCP task '{entry.handle}' ({entry.tool_name}) on "
                                f"server '{entry.server}' for agent '{agent_name}': "
                                "attached server endpoint does not match saved task identity."
                            ),
                            agent_name=agent_name,
                            ref=f"{entry.server}/{entry.tool_name}",
                        )
                    )
                    continue
            try:
                agent.aggregator.tasks.restore_entry(
                    handle=entry.handle,
                    remote_task_id=entry.remote_task_id,
                    server_name=entry.server,
                    tool_name=entry.tool_name,
                    status=entry.status,
                    status_message=entry.status_message,
                    created_at=entry.created_at,
                    last_updated_at=entry.last_updated_at,
                    ttl_ms=entry.ttl_ms,
                    poll_interval_ms=entry.poll_interval_ms,
                    wake=entry.wake,
                    answered_input_keys=entry.answered_input_keys,
                    server_identity=entry.server_identity,
                    expired=entry.expired,
                    terminal_detail=entry.terminal_detail,
                    terminal_is_error=entry.terminal_is_error,
                    terminal_result=entry.terminal_result,
                    terminal_error=entry.terminal_error,
                    pending_wake=entry.pending_wake,
                )
            except Exception as exc:
                warnings.append(
                    SessionHydrationWarning(
                        code="mcp-task-restore-failed",
                        message=(
                            f"Failed to restore MCP task '{entry.handle}' ({entry.tool_name}) on "
                            f"server '{entry.server}' for agent '{agent_name}': {exc}"
                        ),
                        agent_name=agent_name,
                        ref=f"{entry.server}/{entry.tool_name}",
                    )
                )
                continue
            restored_count += 1
            if entry.wake:
                wake_count += 1

        if restored_count > 0:
            noun = "task" if restored_count == 1 else "tasks"
            wake_note = f" ({wake_count} wake-enabled)" if wake_count > 0 else ""
            usage_notices.append(f"Restored {restored_count} MCP {noun}{wake_note}.")

    async def _restore_event_subscriptions(
        self,
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        warnings: list[SessionHydrationWarning],
        usage_notices: list[str],
    ) -> None:
        from fast_agent.mcp.types import McpAgentProtocol

        if not agent_snapshot.event_subscriptions or not isinstance(agent, McpAgentProtocol):
            return

        attached = set(agent.list_attached_mcp_servers())
        restored_count = 0
        wake_count = 0
        for entry in agent_snapshot.event_subscriptions:
            if entry.server not in attached:
                warnings.append(
                    SessionHydrationWarning(
                        code="event-subscription-restore-failed",
                        message=(
                            f"Could not restore event subscription '{entry.name}' on server "
                            f"'{entry.server}' for agent '{agent_name}': server is not attached."
                        ),
                        agent_name=agent_name,
                        ref=f"{entry.server}/{entry.name}",
                    )
                )
                continue
            arguments = dict(entry.arguments)
            origin = entry.origin
            if agent.aggregator.is_declared_event(entry.server, entry.name, arguments):
                origin = "declared"
            elif origin == "declared":
                origin = "user"
            try:
                await agent.aggregator.restore_event_subscription(
                    entry.server,
                    entry.name,
                    arguments,
                    wake=entry.wake,
                    once=entry.once,
                    min_poll_ms=entry.min_poll_ms,
                    origin=origin,
                    cursor=entry.cursor,
                    max_age_ms=(
                        DEFAULT_RESTORE_EVENT_MAX_AGE_MS if entry.cursor is not None else None
                    ),
                    delivery=entry.delivery,
                )
            except Exception as exc:
                warnings.append(
                    SessionHydrationWarning(
                        code="event-subscription-restore-failed",
                        message=(
                            f"Failed to restore event subscription '{entry.name}' on server "
                            f"'{entry.server}' for agent '{agent_name}': {exc}"
                        ),
                        agent_name=agent_name,
                        ref=f"{entry.server}/{entry.name}",
                    )
                )
            else:
                restored_count += 1
                if entry.wake:
                    wake_count += 1

        if restored_count > 0:
            noun = "subscription" if restored_count == 1 else "subscriptions"
            wake_suffix = f" ({wake_count} wakes)" if wake_count > 0 else ""
            usage_notices.append(f"Restored {restored_count} event {noun}{wake_suffix}")

    def _restore_agent_tool_attachments(
        self,
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        agents: Mapping[str, AgentProtocol],
        warnings: list[SessionHydrationWarning],
    ) -> None:
        tool_names = self._persisted_attached_agent_tools(agent_snapshot.attachment_refs)
        add_agent_tool = getattr(agent, "add_agent_tool", None)
        if not tool_names or not callable(add_agent_tool):
            return

        attached_tool_names = self._attached_agent_tool_names(agent)
        for child_name in tool_names:
            if child_name in attached_tool_names:
                continue

            child_agent = agents.get(child_name)
            if child_agent is None:
                warnings.append(
                    SessionHydrationWarning(
                        code="attachment-restore-missing-agent",
                        message=(
                            f"Persisted agent tool {child_name!r} for agent {agent_name!r}"
                            " is not available in this runtime"
                        ),
                        agent_name=agent_name,
                        ref=child_name,
                    )
                )
                continue

            try:
                add_agent_tool(child_agent)
            except Exception as exc:
                warnings.append(
                    SessionHydrationWarning(
                        code="attachment-restore-failed",
                        message=(
                            f"Failed to restore agent tool {child_name!r} for agent"
                            f" {agent_name!r}: {exc}"
                        ),
                        agent_name=agent_name,
                        ref=child_name,
                    )
                )
            else:
                attached_tool_names.add(child_name)

    def _resolve_model_spec(
        self,
        *,
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        warnings: list[SessionHydrationWarning],
    ) -> str | None:
        overlay_spec = self._resolve_overlay_model_spec(
            agent=agent,
            agent_name=agent_name,
            agent_snapshot=agent_snapshot,
            warnings=warnings,
        )
        if overlay_spec is not None:
            return overlay_spec

        model_spec = agent_snapshot.model_spec
        if model_spec is not None:
            stripped_model_spec = model_spec.strip()
            if stripped_model_spec:
                return stripped_model_spec

        model_name = agent_snapshot.model
        if model_name is None:
            return None
        provider_name = agent_snapshot.provider
        if provider_name is not None and not model_name.startswith(f"{provider_name}."):
            return f"{provider_name}.{model_name}"
        return model_name

    def _resolve_overlay_model_spec(
        self,
        *,
        agent: AgentProtocol,
        agent_name: str,
        agent_snapshot: SessionAgentSnapshot,
        warnings: list[SessionHydrationWarning],
    ) -> str | None:
        if not agent_snapshot.model_overlay_refs:
            return None

        ref = agent_snapshot.model_overlay_refs[0]
        if ref.ephemeral_source:
            # All ephemeral overlays from a connector share the same pseudo-path.
            # Resolve by the saved alias, never the first overlay with this marker.
            return agent_snapshot.model_spec
        overlay_ref = ref.ref
        overlay_path = Path(overlay_ref).expanduser().resolve()
        source_path = agent.config.source_path
        start_path = source_path.parent if source_path is not None else Path.cwd()

        try:
            from fast_agent.llm.model_overlays import load_model_overlay_registry

            registry = load_model_overlay_registry(start_path=start_path)
        except Exception as exc:
            warnings.append(
                SessionHydrationWarning(
                    code="overlay-restore-failed",
                    message=f"Failed to load model overlays for agent {agent_name!r}: {exc}",
                    agent_name=agent_name,
                    ref=overlay_ref,
                )
            )
            return None

        for overlay in registry.overlays:
            if overlay.manifest_path.expanduser().resolve() == overlay_path:
                if agent_snapshot.model_spec:
                    _, sep, query = agent_snapshot.model_spec.strip().partition("?")
                    if sep and query:
                        return f"{overlay.name}?{query}"
                return overlay.name

        warnings.append(
            SessionHydrationWarning(
                code="overlay-restore-missing",
                message=(
                    f"Persisted model overlay {overlay_ref!r} is not available for agent"
                    f" {agent_name!r}"
                ),
                agent_name=agent_name,
                ref=overlay_ref,
            )
        )
        return None

    def _apply_request_settings(
        self,
        agent: AgentProtocol,
        request_settings: SessionRequestSettingsSnapshot,
    ) -> None:
        params = self._base_request_params(agent)
        if request_settings.max_tokens is not None:
            params.max_tokens = request_settings.max_tokens
        params.temperature = request_settings.temperature
        params.top_p = request_settings.top_p
        params.top_k = request_settings.top_k
        params.min_p = request_settings.min_p
        params.presence_penalty = request_settings.presence_penalty
        params.frequency_penalty = request_settings.frequency_penalty
        params.repetition_penalty = request_settings.repetition_penalty
        params.use_history = (
            request_settings.use_history
            if request_settings.use_history is not None
            else params.use_history
        )
        params.parallel_tool_calls = (
            request_settings.parallel_tool_calls
            if request_settings.parallel_tool_calls is not None
            else params.parallel_tool_calls
        )
        params.max_iterations = (
            request_settings.max_iterations
            if request_settings.max_iterations is not None
            else params.max_iterations
        )
        params.tool_result_mode = (
            request_settings.tool_result_mode
            if request_settings.tool_result_mode is not None
            else params.tool_result_mode
        )
        params.streaming_timeout = request_settings.streaming_timeout
        if request_settings.streaming_timeout_configured is False:
            params.model_fields_set.discard("streaming_timeout")
        params.service_tier = request_settings.service_tier
        params.system_prompt = agent.instruction

        from fast_agent.agents.llm_decorator import LlmDecorator

        if isinstance(agent, LlmDecorator):
            agent.restore_request_params(params)
        else:
            agent.config.use_history = params.use_history
            agent.config.default_request_params = params.model_copy(deep=True)
            if agent.llm is not None:
                agent.llm.default_request_params = params.model_copy(deep=True)

    def _base_request_params(self, agent: AgentProtocol) -> RequestParams:
        llm = agent.llm
        if llm is not None:
            return llm.default_request_params.model_copy(deep=True)

        default_params = agent.config.default_request_params
        if default_params is not None:
            return default_params.model_copy(deep=True)

        return RequestParams(use_history=agent.config.use_history, system_prompt=agent.instruction)

    def _persisted_attached_mcp_servers(
        self,
        attachment_refs: list[SessionAttachmentRef],
    ) -> list[str]:
        server_names: list[str] = []
        for attachment_ref in attachment_refs:
            ref = attachment_ref.ref
            if not ref.startswith("mcp_server:"):
                continue
            server_name = ref.split(":", 1)[1]
            if server_name and server_name not in server_names:
                server_names.append(server_name)
        return server_names

    def _persisted_attached_agent_tools(
        self,
        attachment_refs: list[SessionAttachmentRef],
    ) -> list[str]:
        tool_names: list[str] = []
        for attachment_ref in attachment_refs:
            ref = attachment_ref.ref
            if not ref.startswith("agent_tool:"):
                continue
            child_name = ref.split(":", 1)[1]
            if child_name and child_name not in tool_names:
                tool_names.append(child_name)
        return tool_names

    def _attached_agent_tool_names(self, agent: AgentProtocol) -> set[str]:
        if not isinstance(agent, AgentBackedToolProvider):
            return set()

        attached: set[str] = set()
        for tool_name, child_agent in agent.agent_backed_tools.items():
            if tool_name.startswith("agent__"):
                attached.add(tool_name.split("__", 1)[1])
            child_name = getattr(child_agent, "name", None)
            if isinstance(child_name, str):
                attached.add(child_name)
        return attached

    def _load_snapshot(
        self,
        *,
        session: HydratableSession,
        warnings: list[SessionHydrationWarning],
    ) -> SessionSnapshot:
        del warnings
        snapshot_path = session.directory / "session.json"
        with snapshot_path.open(encoding="utf-8") as handle:
            return load_session_snapshot(json.load(handle))

    def _select_agent_snapshots(
        self,
        *,
        session: HydratableSession,
        snapshot: SessionSnapshot,
        agents: Mapping[str, AgentProtocol],
        fallback_agent_name: str | None,
    ) -> dict[str, SessionAgentSnapshot]:
        if snapshot.continuation.agents:
            return snapshot.continuation.agents

        fallback_name = fallback_agent_name if fallback_agent_name in agents else None
        if fallback_name is None:
            fallback_name = next(iter(agents), None)
        if fallback_name is None:
            return {}

        history_path = self._fallback_history_path(session, fallback_name)
        if history_path is None or not history_path.exists():
            return {}
        return {fallback_name: SessionAgentSnapshot(history_file=history_path.name)}

    @staticmethod
    def _fallback_history_path(
        session: HydratableSession,
        agent_name: str,
    ) -> Path | None:
        from .session_manager import latest_history_path_for_session

        return latest_history_path_for_session(session.directory, session.snapshot, agent_name)

    def _resolve_active_agent(
        self,
        *,
        snapshot: SessionSnapshot,
        agents: Mapping[str, AgentProtocol],
        loaded_agents: Mapping[str, Path],
        fallback_agent_name: str | None,
        warnings: list[SessionHydrationWarning],
    ) -> str | None:
        persisted_active_agent = snapshot.continuation.active_agent
        if persisted_active_agent is not None:
            if persisted_active_agent in agents:
                return persisted_active_agent
            warnings.append(
                SessionHydrationWarning(
                    code="missing-active-agent",
                    message=(
                        f"Persisted active agent {persisted_active_agent!r} is not available in"
                        " this runtime"
                    ),
                    agent_name=persisted_active_agent,
                )
            )

        if len(loaded_agents) == 1:
            return next(iter(loaded_agents))
        if fallback_agent_name is not None and fallback_agent_name in agents:
            return fallback_agent_name
        return next(iter(agents), None)
