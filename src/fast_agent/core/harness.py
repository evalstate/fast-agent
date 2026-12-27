"""Headless, session-oriented harness API for fast-agent."""

from __future__ import annotations

import asyncio
import re
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar

from mcp_types import PromptMessage
from pydantic import BaseModel

from fast_agent.core.agent_instance_factory import (
    AgentInstanceFactory,
    CallableAgentInstanceFactory,
)
from fast_agent.core.exceptions import PromptExitError
from fast_agent.core.exit_status import block_fast_exit, exit_status, mark_exit_ready
from fast_agent.core.harness_persistence import (
    CallbackHarnessSessionPersistence,
    FileHarnessSessionPersistence,
    HarnessSessionPersistence,
)
from fast_agent.core.live_session_registry import InMemoryLiveSessionRegistry
from fast_agent.core.run_lifecycle import FastAgentRunLifecycle, FastAgentRunLifecycleState
from fast_agent.core.shutdown import (
    TUI_SHUTDOWN_TIMEOUT_SECONDS,
    ShutdownBudget,
    suppress_shutdown_error,
)
from fast_agent.tools.environment_registry import environment_name
from fast_agent.types import (
    AgentAuth,
    AgentRequest,
    AgentResponse,
    PromptMessageExtended,
    RequestParams,
)

if TYPE_CHECKING:
    from pathlib import Path
    from types import TracebackType

    from fast_agent.a2a.task_api import A2ATaskHandle
    from fast_agent.config import CompactionSettings
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.core.fastagent import AgentInstance, FastAgent, RunRuntime, RunSettings
    from fast_agent.core.harness_app import HarnessApp
    from fast_agent.history.compaction import CompactionResult
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session.hydrator import SessionHydrationPolicy
    from fast_agent.session.session_manager import Session, SessionManager
    from fast_agent.session.terminal_pointers import HcParentSessionTarget
    from fast_agent.tools.environment_registry import EnvironmentSelection
    from fast_agent.tools.execution_environment import ShellEnvironment, ShellExecutionResult
    from fast_agent.tools.local_shell_executor import LocalEnvironment

ModelT = TypeVar("ModelT", bound=BaseModel)
HARNESS_SESSION_ID_MAX_LENGTH = 128
HARNESS_SESSION_ID_PATTERN = re.compile(
    rf"^[A-Za-z0-9](?:[A-Za-z0-9_-]{{0,{HARNESS_SESSION_ID_MAX_LENGTH - 2}}}[A-Za-z0-9])?$"
)
MessageParam: TypeAlias = (
    str
    | PromptMessage
    | PromptMessageExtended
    | Sequence[str | PromptMessage | PromptMessageExtended]
)


@dataclass(slots=True)
class _HarnessSessionRecord:
    session_id: str
    default_agent_name: str | None
    instance: AgentInstance
    session: HarnessSession | None = None
    persistence_handle: object | None = None
    active_operation: str | None = None
    closed: bool = False


class HarnessSession:
    """A stable conversation session backed by one owned ``AgentInstance``."""

    def __init__(self, manager: HarnessSessions, record: _HarnessSessionRecord) -> None:
        self._manager = manager
        self._record = record

    @property
    def id(self) -> str:
        """Normalized session ID."""
        return self._record.session_id

    @property
    def default_agent_name(self) -> str | None:
        """Default agent used when calls omit ``agent_name``."""
        return self._record.default_agent_name

    @property
    def agent_app(self) -> "AgentApp":
        """AgentApp owned by this session."""
        return self._record.instance.app

    @property
    def session_manager(self) -> "SessionManager | None":
        """Persisted session manager when this session has file-backed state."""
        from fast_agent.session.session_manager import Session

        handle = self._record.persistence_handle
        if isinstance(handle, Session):
            return handle.manager
        return None

    async def send(
        self,
        message: MessageParam,
        *,
        agent_name: str | None = None,
        request_params: RequestParams | None = None,
    ) -> str:
        """Send a message and return assistant text."""
        async with self._persisted_operation("send", agent_name) as agent:
            return await agent.send(message, request_params)

    async def generate(
        self,
        messages: MessageParam,
        *,
        agent_name: str | None = None,
        request_params: RequestParams | None = None,
    ) -> PromptMessageExtended:
        """Generate a message and return the full assistant message."""
        async with self._persisted_operation("generate", agent_name) as agent:
            return await agent.generate(messages, request_params)

    async def invoke(self, request: AgentRequest) -> AgentResponse:
        """Invoke the session's target agent using an AgentRequest envelope."""
        with _agent_auth_context(request.auth):
            message = await self.generate(
                request.message,
                agent_name=request.agent,
                request_params=request.params,
            )
        return AgentResponse(message=message, metadata=dict(request.metadata))

    async def structured(
        self,
        messages: MessageParam,
        model: type[ModelT],
        *,
        agent_name: str | None = None,
        request_params: RequestParams | None = None,
    ) -> tuple[ModelT | None, PromptMessageExtended]:
        """Generate structured output parsed as a Pydantic model."""
        async with self._persisted_operation("structured", agent_name) as agent:
            return await agent.structured(messages, model, request_params)

    async def structured_schema(
        self,
        messages: MessageParam,
        schema: dict[str, Any],
        *,
        agent_name: str | None = None,
        request_params: RequestParams | None = None,
    ) -> tuple[Any | None, PromptMessageExtended]:
        """Generate structured JSON validated against a raw schema."""
        async with self._persisted_operation("structured_schema", agent_name) as agent:
            return await agent.structured_schema(messages, schema, request_params)

    async def clear(
        self,
        *,
        agent_name: str | None = None,
        clear_prompts: bool = False,
    ) -> None:
        """Clear conversation state for the resolved target agent."""
        async with self._persisted_operation("clear", agent_name) as agent:
            agent.clear(clear_prompts=clear_prompts)

    async def compact(
        self,
        *,
        agent_name: str | None = None,
        instructions: str | None = None,
    ) -> "CompactionResult":
        """Compact the resolved agent's history into a checkpoint summary.

        Mirrors the ``/compact`` command: summarizes older turns via the agent's
        own model, keeps recent turns verbatim, and persists the compacted
        history. Honors ``compaction.keep_turns`` and ``compaction.prompt`` from
        config. ``instructions`` adds one-off focus for this summary.

        Raises ``CompactionSkipped`` when there is nothing worth compacting and
        ``CompactionError`` when the summarization call fails (history is left
        untouched in both cases).
        """
        from typing import cast

        from fast_agent.history.compaction import (
            CompactableAgent,
            compact_conversation,
        )

        async with self._persisted_operation("compact", agent_name) as agent:
            return await compact_conversation(
                cast("CompactableAgent", agent),
                settings=self._compaction_settings(agent),
                instructions=instructions,
            )

    async def shell(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> ShellExecutionResult:
        """Run a shell command for this session without adding it to chat history."""
        await self._begin_session_operation("shell")
        try:
            return await self._manager._execute_shell(
                command,
                cwd=cwd,
                env=env,
                timeout=timeout,
            )
        finally:
            await self._end_operation("shell")

    async def delete(self) -> None:
        """Delete this session and dispose its owned instance."""
        await self._manager.delete(self.id)

    @asynccontextmanager
    async def _persisted_operation(
        self, operation: str, agent_name: str | None
    ) -> AsyncGenerator[AgentProtocol]:
        agent = await self._begin_operation(operation, agent_name)
        try:
            yield agent
            await self._save_persisted_history(agent)
        finally:
            await self._end_operation(operation)

    async def _begin_operation(
        self,
        operation: str,
        agent_name: str | None,
    ) -> AgentProtocol:
        await self._begin_session_operation(operation)
        try:
            return self._resolve_agent(agent_name)
        except Exception:
            await self._end_operation(operation)
            raise

    async def _begin_session_operation(self, operation: str) -> None:
        async with self._manager._lock:
            self._raise_if_closed()
            if self._manager._closing:
                raise RuntimeError("Harness sessions are closing.")
            if self._record.active_operation is not None:
                raise RuntimeError(
                    f"Session '{self.id}' is already running {self._record.active_operation}; "
                    "start another session for parallel conversation branches."
                )
            self._record.active_operation = operation

    async def _end_operation(self, operation: str) -> None:
        async with self._manager._lock:
            if self._record.active_operation == operation:
                self._record.active_operation = None

    def _resolve_agent(self, agent_name: str | None) -> AgentProtocol:
        target_name = agent_name or self.default_agent_name
        resolved_name = self._record.instance.app.resolve_target_agent_name(target_name)
        if resolved_name is None:
            raise ValueError("No agents provided!")
        agent = self._record.instance.app.get_agent(resolved_name)
        if agent is None:
            raise ValueError(f"Agent '{resolved_name}' not found")
        return agent

    def _raise_if_closed(self) -> None:
        if self._record.closed:
            raise RuntimeError(f"Session '{self.id}' is closed.")

    def _compaction_settings(self, agent: AgentProtocol) -> "CompactionSettings":
        from fast_agent.config import CompactionSettings

        context = getattr(agent, "context", None)
        config = context.config if context is not None else None
        if config is not None and config.compaction is not None:
            return config.compaction
        return CompactionSettings()

    async def _save_persisted_history(self, agent: AgentProtocol) -> None:
        persistence_handle = self._record.persistence_handle
        persistence = self._manager._persistence
        if persistence_handle is None or persistence is None:
            return
        from fast_agent.session.session_manager import Session

        if isinstance(persistence_handle, Session):
            manager = persistence_handle.manager
            current_session = manager.current_session if manager is not None else None
            if current_session is not None and current_session is not persistence_handle:
                persistence_handle = current_session
                self._record.persistence_handle = current_session
        await persistence.save(
            persistence_handle,
            agent,
            agent_registry=self._record.instance.agents,
        )


class HarnessSessions:
    """Manager for in-memory harness sessions."""

    def __init__(
        self,
        *,
        instance_factory: AgentInstanceFactory | None = None,
        create_instance: Callable[[], Awaitable[AgentInstance]] | None = None,
        dispose_instance: Callable[[AgentInstance], Awaitable[None]] | None = None,
        persistence: HarnessSessionPersistence | None = None,
        create_persisted_session: Callable[
            [str, AgentInstance, str | None],
            Awaitable[tuple[SessionManager, Session] | None],
        ]
        | None = None,
        delete_persisted_session: Callable[[str], Awaitable[None]] | None = None,
        shell_environment: ShellEnvironment | None = None,
        validate_instance: Callable[[AgentInstance], None] | None = None,
    ) -> None:
        instance_factory = _resolve_instance_factory(
            instance_factory=instance_factory,
            create_instance=create_instance,
            dispose_instance=dispose_instance,
        )
        self._persistence = _resolve_persistence(
            persistence=persistence,
            create_persisted_session=create_persisted_session,
            delete_persisted_session=delete_persisted_session,
        )
        self._shell_environment = shell_environment
        self._validate_instance = validate_instance
        self._registry: InMemoryLiveSessionRegistry[_HarnessSessionRecord, str | None] = (
            InMemoryLiveSessionRegistry(
                instance_factory=instance_factory,
                create_record=self._create_record,
                record_instance=lambda record: record.instance,
                close_record=self._close_record,
            )
        )
        self._lock = self._registry.lock
        self._closing = False

    async def get(self, session_id: str | None = None) -> HarnessSession:
        """Return an existing session."""
        normalized_id = _normalize_session_id(session_id)
        record = await self._registry.get(normalized_id, guard=self._raise_if_closing)
        return _session_from_record(record)

    async def create(
        self,
        session_id: str | None = None,
        *,
        agent_name: str | None = None,
    ) -> HarnessSession:
        """Create a new session and its owned ``AgentInstance``."""
        normalized_id = _normalize_session_id(session_id)
        record = await self._registry.create(
            normalized_id,
            context=agent_name,
            guard=self._raise_if_closing,
        )
        return _session_from_record(record)

    async def get_or_create(
        self,
        session_id: str | None = None,
        *,
        agent_name: str | None = None,
    ) -> HarnessSession:
        """Return an existing session or create one."""
        normalized_id = _normalize_session_id(session_id)
        record = await self._registry.get_or_create(
            normalized_id,
            context=agent_name,
            guard=self._raise_if_closing,
        )
        return _session_from_record(record)

    async def delete(self, session_id: str | None = None) -> None:
        """Delete a session if present; deleting a missing session is a no-op."""
        normalized_id = _normalize_session_id(session_id)
        record = await self._registry.delete(
            normalized_id,
            before_delete=self._raise_if_active,
            after_dispose=self._delete_persisted_record,
        )
        if record is None:
            return

    async def close(self, session_id: str | None = None) -> None:
        """Release a live session's instance, keeping any persisted history."""
        await self._registry.delete(
            _normalize_session_id(session_id),
            before_delete=self._raise_if_active,
        )

    async def _delete_persisted_record(self, record: _HarnessSessionRecord) -> None:
        if self._persistence is None:
            return
        deleted = await self._persistence.delete_owned(record.session_id, record.persistence_handle)
        if not deleted:
            raise RuntimeError(f"Persisted session '{record.session_id}' could not be deleted.")
        record.persistence_handle = None

    async def _execute_shell(
        self,
        command: str,
        *,
        cwd: str | Path | None,
        env: Mapping[str, str] | None,
        timeout: float | None,
    ) -> ShellExecutionResult:
        if self._shell_environment is None:
            raise RuntimeError("Harness shell environment is not configured.")
        from fast_agent.tools.execution_environment import execute_shell

        return await execute_shell(
            self._shell_environment,
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
        )

    async def _close_all(self) -> None:
        async with self._lock:
            self._closing = True
        while any(record.active_operation is not None for record in await self._registry.records()):
            await asyncio.sleep(0)
        await self._registry.close_all()

    async def close_all(self) -> None:
        """Close all live harness sessions and dispose their instances."""
        await self._close_all()

    def _raise_if_closing(self) -> None:
        if self._closing:
            raise RuntimeError("Harness sessions are closing.")

    async def _create_record(
        self,
        session_id: str,
        instance: AgentInstance,
        default_agent_name: str | None,
    ) -> _HarnessSessionRecord:
        record = _HarnessSessionRecord(
            session_id=session_id,
            default_agent_name=default_agent_name,
            instance=instance,
        )
        session = HarnessSession(self, record)
        record.session = session
        try:
            if default_agent_name is not None:
                session._resolve_agent(default_agent_name)

            if self._persistence is not None:
                record.persistence_handle = await self._persistence.create_or_load(
                    session_id,
                    instance,
                    default_agent_name,
                )
            if self._validate_instance is not None:
                self._validate_instance(instance)
            return record
        except Exception:
            self._close_record(record)
            raise

    @staticmethod
    def _close_record(record: _HarnessSessionRecord) -> None:
        record.closed = True
        persistence_handle = record.persistence_handle
        if persistence_handle is None:
            return
        from fast_agent.session.session_manager import Session

        if isinstance(persistence_handle, Session):
            manager = persistence_handle.manager
            persistence_handle.delete_if_empty()
            if manager is not None:
                manager.release_session(persistence_handle.session_id)

    @staticmethod
    def _raise_if_active(record: _HarnessSessionRecord) -> None:
        operation = record.active_operation
        if operation is not None:
            raise RuntimeError(
                f"Session '{record.session_id}' is running {operation}; wait before deleting it."
            )


class AgentHarness:
    """Async context manager for headless fast-agent sessions."""

    def __init__(
        self,
        fast_agent: FastAgent,
        *,
        model: str | None = None,
        environment: EnvironmentSelection = None,
        hc_parent: HcParentSessionTarget | None = None,
        hydration_policy: SessionHydrationPolicy | None = None,
    ) -> None:
        self._fast_agent = fast_agent
        self._model = model
        self._environment_selection = environment
        self._hc_parent = hc_parent
        self._hydration_policy = hydration_policy
        self._sessions: HarnessSessions | None = None
        self._runtime: RunRuntime | None = None
        self._settings: RunSettings | None = None
        self._lifecycle: FastAgentRunLifecycle | None = None
        self._lifecycle_state: FastAgentRunLifecycleState | None = None
        self._shell_environment: ShellEnvironment | None = None
        self._local_environment: LocalEnvironment | None = None

    @property
    def sessions(self) -> HarnessSessions:
        """Session manager for this harness."""
        if self._sessions is None:
            raise RuntimeError("Harness is not running.")
        return self._sessions

    @property
    def environment(self) -> ShellEnvironment:
        """Shell environment used by this harness."""
        if self._shell_environment is None:
            raise RuntimeError("Harness is not running.")
        return self._shell_environment

    @property
    def local(self) -> LocalEnvironment:
        """Host-side local environment available to harness code."""
        if self._local_environment is None:
            raise RuntimeError("Harness is not running.")
        return self._local_environment

    async def __aenter__(self) -> AgentHarness:
        self._lifecycle = FastAgentRunLifecycle(self._fast_agent)
        try:
            self._lifecycle_state = await self._lifecycle.enter(
                model_override=self._model,
                force_headless=True,
                before_apply_skills=self._load_environment_agent_cards,
            )
            self._settings = self._lifecycle_state.settings
            self._runtime = self._lifecycle_state.runtime
            self._runtime.shell_environment = self._fast_agent.environments.resolve(
                self._environment_selection
            )
            self._shell_environment = self._runtime.shell_environment
            if self._runtime.global_prompt_context is not None:
                from fast_agent.core.prompt_templates import refresh_execution_environment_context

                refresh_execution_environment_context(
                    self._runtime.global_prompt_context,
                    self._shell_environment,
                )
            self._local_environment = self._build_local_environment()
            from fast_agent.core.environment_lifecycle import open_environment_with_progress
            from fast_agent.core.logging.logger import get_logger

            await open_environment_with_progress(
                self._shell_environment,
                logger=get_logger(__name__),
            )
            await self._fast_agent._apply_environment_skills(self._shell_environment)
            if self._runtime.global_prompt_context is not None:
                self._fast_agent._refresh_prompt_context_skills(self._runtime.global_prompt_context)
            await self._local_environment.open()
            self._sessions = HarnessSessions(
                instance_factory=CallableAgentInstanceFactory(
                    create=self._create_instance,
                    dispose=self._dispose_instance,
                ),
                persistence=self._harness_persistence(),
                shell_environment=self._shell_environment,
                validate_instance=(
                    None
                    if self._runtime.is_acp_server_mode
                    else self._validate_instance_provider_state
                ),
            )
            return self
        except Exception:
            await self.__aexit__(*sys.exc_info())
            raise

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is not None and not isinstance(exc, PromptExitError):
            block_fast_exit("harness.error")
        # __aenter__ calls us on partial initialization, too.
        if (
            self._sessions is None
            or self._runtime is None
            or self._local_environment is None
            or self._lifecycle is None
            or self._lifecycle_state is None
        ):
            block_fast_exit("harness.incomplete")

        shutdown_budget = (
            ShutdownBudget(TUI_SHUTDOWN_TIMEOUT_SECONDS, reason="interactive_exit")
            if isinstance(exc, PromptExitError)
            else None
        )

        if self._sessions is not None:

            async def close_sessions() -> None:
                assert self._sessions is not None
                await self._sessions._close_all()

            if shutdown_budget is None:
                await close_sessions()
            else:
                await shutdown_budget.run("harness.sessions", close_sessions)
            self._sessions = None

        if self._runtime is not None:

            async def close_runtime() -> None:
                assert self._runtime is not None
                for instance in list(self._runtime.managed_instances):
                    with suppress_shutdown_error("instance.shutdown"):
                        await self._dispose_instance(instance)
                if (
                    self._shell_environment is not None
                    and environment_name(self._shell_environment) is not None
                ):
                    with suppress_shutdown_error("environment"):
                        await self._shell_environment.close()
                else:
                    block_fast_exit("environment.unmanaged")
                if self._local_environment is not None:
                    with suppress_shutdown_error("harness.local"):
                        await self._local_environment.close()

            if shutdown_budget is None:
                await close_runtime()
            else:
                await shutdown_budget.run("harness.runtime", close_runtime)
            self._runtime = None
            self._shell_environment = None
            self._local_environment = None

        if self._lifecycle is not None and self._lifecycle_state is not None:
            await self._lifecycle.exit(
                self._lifecycle_state,
                None,
                {},
                had_error=exc_type is not None,
                shutdown_budget=shutdown_budget,
                exc_type=exc_type,
                exc=exc,
                traceback=traceback,
            )
            self._lifecycle_state = None
            self._lifecycle = None
            self._settings = None

        if shutdown_budget is not None:
            shutdown_budget.complete()

        if (status := exit_status.get()) is not None and not status.blockers:
            mark_exit_ready("runtime")

    async def session(
        self,
        session_id: str | None = None,
        *,
        agent_name: str | None = None,
    ) -> HarnessSession:
        """Return an existing session or create it."""
        return await self.sessions.get_or_create(session_id, agent_name=agent_name)

    def app(self, *, entrypoint: str | None = None) -> "HarnessApp":
        """Return the configured harness app for this running harness."""
        from fast_agent.core.harness_app import load_harness_app

        return load_harness_app(
            session_provider=self,
            settings=self._fast_agent.context.config,
            entrypoint=entrypoint,
        )

    @contextmanager
    def request_context(
        self,
        request: AgentRequest | None = None,
        *,
        auth: AgentAuth | None = None,
        bearer_token: str | None = None,
    ):
        """Set request-scoped auth for provider and MCP pass-through calls."""
        resolved_auth = auth if auth is not None else request.auth if request is not None else None
        if bearer_token is not None:
            resolved_auth = AgentAuth.bearer(bearer_token)
        with _agent_auth_context(resolved_auth):
            yield

    async def invoke(self, request: AgentRequest) -> AgentResponse:
        """Invoke an agent through the harness session manager."""
        session = await self.session(request.session_id, agent_name=request.agent)
        return await session.invoke(request)

    async def shell(
        self,
        command: str,
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> ShellExecutionResult:
        """Run a shell command and return structured stdout/stderr/exit code."""
        from fast_agent.tools.execution_environment import execute_shell

        return await execute_shell(
            self.environment,
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
        )

    def _build_local_environment(self) -> LocalEnvironment:
        from fast_agent.core.logging.logger import get_logger
        from fast_agent.tools.local_shell_executor import LocalEnvironment

        settings = self._fast_agent.context.config
        shell_settings = settings.shell_execution if settings is not None else None
        return LocalEnvironment(
            logger=get_logger(__name__),
            timeout_seconds=shell_settings.timeout_seconds if shell_settings is not None else 90,
            warning_interval_seconds=(
                shell_settings.warning_interval_seconds if shell_settings is not None else 30
            ),
            working_directory=self._fast_agent.workspace_root,
            config=settings,
        )

    async def start_task(self, message: str = "fast-agent is working") -> A2ATaskHandle:
        """Publish an A2A task working update when the harness is used inside A2A serving."""
        from fast_agent.a2a.task_api import start_task

        return await start_task(message)

    async def return_artifact(
        self,
        text: str,
        *,
        name: str = "response",
        artifact_id: str | None = None,
        append: bool = False,
        last_chunk: bool = True,
    ) -> A2ATaskHandle:
        """Publish an A2A task artifact when the harness is used inside A2A serving."""
        from fast_agent.a2a.task_api import return_artifact

        return await return_artifact(
            text,
            name=name,
            artifact_id=artifact_id,
            append=append,
            last_chunk=last_chunk,
        )

    async def return_message(self, text: str) -> A2ATaskHandle:
        """Publish a standalone A2A message when the harness is used inside A2A serving."""
        from fast_agent.a2a.task_api import return_message

        return await return_message(text)

    def _load_environment_agent_cards(self) -> None:
        from fast_agent.core.agent_card_paths import is_agent_card_path
        from fast_agent.paths import resolve_home_paths

        settings = self._fast_agent.context.config
        if settings is None:
            return

        agent_cards_dir = resolve_home_paths(settings).agent_cards
        if not agent_cards_dir.is_dir():
            return
        if not any(
            entry.is_file() and is_agent_card_path(entry) for entry in agent_cards_dir.iterdir()
        ):
            return
        self._fast_agent.load_agents(agent_cards_dir)

    def _harness_persistence(self) -> HarnessSessionPersistence | None:
        settings = self._fast_agent.context.config
        if settings is None or settings._fast_agent_no_home or not settings.session_history:
            return None
        return FileHarnessSessionPersistence(
            settings.home, hc_parent=self._hc_parent, hydration_policy=self._hydration_policy
        )

    async def _create_instance(self) -> AgentInstance:
        if self._runtime is None:
            raise RuntimeError("Harness is not running.")
        if self._settings is None:
            raise RuntimeError("Harness run settings are not initialized.")

        config_settings = self._fast_agent.context.config
        original_session_history = (
            config_settings.session_history if config_settings is not None else None
        )
        if config_settings is not None:
            config_settings.session_history = False
        try:
            instance = await self._fast_agent._instantiate_agent_instance(self._runtime)
        finally:
            if config_settings is not None and original_session_history is not None:
                config_settings.session_history = original_session_history

        from fast_agent.core.fastagent import ManagedRunState

        refresh_result = await self._fast_agent._finalize_initial_agent_instance(
            self._runtime,
            instance,
            validate_provider_state=False,
        )
        instance.app.set_refresh_result(refresh_result)
        state = ManagedRunState(
            runtime=self._runtime,
            primary_instance=instance,
            wrapper=instance.app,
            active_agents=instance.agents,
        )
        callbacks = self._fast_agent._build_runtime_callbacks(state, self._settings)
        self._fast_agent._configure_wrapper_callbacks(state, callbacks, self._settings)
        await self._fast_agent._apply_card_tool_cli_option(
            state,
            callbacks.refresh_shared_instance,
        )
        self._fast_agent._configure_streaming_for_run(instance.agents)
        return instance

    @staticmethod
    def _validate_instance_provider_state(instance: AgentInstance) -> None:
        from fast_agent.core.runtime_finalization import validate_final_provider_state

        validate_final_provider_state(instance.agents)

    async def _dispose_instance(self, instance: AgentInstance) -> None:
        if self._runtime is None:
            await instance.shutdown()
            return
        # The session registry suppresses disposal errors to keep closing other sessions.
        try:
            await self._fast_agent._dispose_agent_instance(self._runtime, instance)
        except Exception:
            block_fast_exit("instance.shutdown.failed")
            raise


def _resolve_instance_factory(
    *,
    instance_factory: AgentInstanceFactory | None,
    create_instance: Callable[[], Awaitable[AgentInstance]] | None,
    dispose_instance: Callable[[AgentInstance], Awaitable[None]] | None,
) -> AgentInstanceFactory:
    if instance_factory is not None:
        if create_instance is not None or dispose_instance is not None:
            raise ValueError(
                "Pass either instance_factory or create_instance/dispose_instance, not both"
            )
        return instance_factory

    if create_instance is None or dispose_instance is None:
        raise ValueError("create_instance and dispose_instance are required")

    return CallableAgentInstanceFactory(
        create=create_instance,
        dispose=dispose_instance,
    )


def _session_from_record(record: _HarnessSessionRecord) -> HarnessSession:
    session = record.session
    if session is None:
        raise RuntimeError(f"Session '{record.session_id}' is missing its facade")
    return session


def _resolve_persistence(
    *,
    persistence: HarnessSessionPersistence | None,
    create_persisted_session: Callable[
        [str, AgentInstance, str | None],
        Awaitable[tuple[SessionManager, Session] | None],
    ]
    | None,
    delete_persisted_session: Callable[[str], Awaitable[None]] | None,
) -> HarnessSessionPersistence | None:
    if persistence is not None:
        if create_persisted_session is not None or delete_persisted_session is not None:
            raise ValueError(
                "Pass either persistence or create_persisted_session/delete_persisted_session, not both"
            )
        return persistence

    if create_persisted_session is None:
        if delete_persisted_session is not None:
            raise ValueError("delete_persisted_session requires create_persisted_session")
        return None

    return CallbackHarnessSessionPersistence(
        create_persisted_session=create_persisted_session,
        delete_persisted_session=delete_persisted_session,
    )


@contextmanager
def _agent_auth_context(auth: AgentAuth | None):
    from fast_agent.mcp.auth.context import request_bearer_token

    if auth is None:
        yield
        return

    saved_token = request_bearer_token.set(auth.token)
    try:
        yield
    finally:
        request_bearer_token.reset(saved_token)


def _normalize_session_id(session_id: str | None) -> str:
    if session_id is None:
        return "default"
    normalized_id = session_id.strip()
    if not normalized_id:
        raise ValueError("Session ID must not be empty")
    if HARNESS_SESSION_ID_PATTERN.fullmatch(normalized_id) is None:
        raise ValueError(
            f"Session ID must be 1-{HARNESS_SESSION_ID_MAX_LENGTH} characters, start and end "
            "with a letter or digit, and contain only letters, digits, dashes, or underscores"
        )
    return normalized_id


__all__ = [
    "AgentHarness",
    "HarnessSessions",
    "HarnessSession",
    "HARNESS_SESSION_ID_MAX_LENGTH",
    "HARNESS_SESSION_ID_PATTERN",
]
