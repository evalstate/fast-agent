from __future__ import annotations

import asyncio
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from acp.schema import (
    AcpMcpServer,
    AgentMessageChunk,
    HttpMcpServer,
    McpServerStdio,
    SessionMode,
    SessionModeState,
    SseMcpServer,
    TextContentBlock,
)

from fast_agent.acp.acp_context import ACPContext, ClientInfo
from fast_agent.acp.acp_context import ClientCapabilities as FAClientCapabilities
from fast_agent.acp.filesystem_runtime import ACPFilesystemRuntime
from fast_agent.acp.protocols import (
    FilesystemRuntimeCapable,
    InstructionContextCapable,
    PlanTelemetryCapable,
    SessionWorkingDirectoryCapable,
    ShellRuntimeCapable,
    WorkflowTelemetryCapable,
)
from fast_agent.acp.server.common import (
    format_agent_name_as_title,
    truncate_description,
)
from fast_agent.acp.server.mcp_server_conversion import (
    ACPConfiguredMCPServer,
    convert_acp_mcp_server_configs,
)
from fast_agent.acp.server.models import (
    ACPSessionState,
    SessionMCPServerState,
    SessionStateInitialization,
)
from fast_agent.acp.terminal_runtime import ACPTerminalRuntime
from fast_agent.acp.tool_permission_adapter import ACPToolPermissionAdapter
from fast_agent.acp.tool_progress import ACPToolProgressManager
from fast_agent.agents.tool_runner import ToolRunnerHooks
from fast_agent.context import Context
from fast_agent.core.instruction_refresh import (
    McpInstructionCapable,
    RenderedInstructionProcessor,
    build_instruction,
    lists_server_tools,
    resolve_instruction_skill_manifests,
)
from fast_agent.core.instruction_utils import (
    build_agent_instruction_context,
    get_instruction_template,
)
from fast_agent.core.logging.logger import get_logger
from fast_agent.core.prompt_templates import enrich_with_environment_context
from fast_agent.interfaces import ACPAwareProtocol, AgentProtocol, LlmCapableProtocol
from fast_agent.llm.usage_tracking import last_turn_usage
from fast_agent.mcp.mcp_aggregator import MCPAttachOptions
from fast_agent.mcp.prompts.prompt_load import load_transcript_into_agent
from fast_agent.mcp.types import McpAgentProtocol
from fast_agent.session.context import attach_session_manager
from fast_agent.tools.file_read_access import SKILL_READER_FILE_READS, FileReadAccess
from fast_agent.types import RequestParams
from fast_agent.workflow_telemetry import ACPPlanTelemetryProvider, ToolHandlerWorkflowTelemetry

if TYPE_CHECKING:
    from collections.abc import Sequence
    from contextlib import AbstractAsyncContextManager

    from fast_agent.acp.server.live_session_registry import ACPLiveSessionRegistry
    from fast_agent.config import MCPServerSettings
    from fast_agent.core.agent_instance_factory import AgentInstanceFactory
    from fast_agent.core.fastagent import AgentInstance
    from fast_agent.core.instruction_refresh import ConfiguredMcpInstructionCapable
    from fast_agent.mcp.mcp_aggregator import MCPAttachResult, MCPDetachResult
    from fast_agent.mcp.server_lifecycle import ServerInventory

logger = get_logger(__name__)


def _effective_session_mcp_servers(
    session: ACPSessionState, agent_name: str
) -> dict[str, SessionMCPServerState]:
    effective = session.session_mcp_servers.copy()
    for key, override in session.agent_mcp_servers.get(agent_name, {}).items():
        inherited = effective.get(key)
        effective[key] = (
            replace(override, server_config=inherited.server_config)
            if override.server_config is None and inherited is not None
            else override
        )
    return effective


class ACPSessionMcpRuntime:
    """Keep session definitions and reload intent; the live agent owns attachment state."""

    def __init__(self, session: ACPSessionState) -> None:
        self._session = session

    async def inventory(self, agent_name: str) -> ServerInventory:
        base = await self._session.instance.app.mcp_runtime.inventory(agent_name)
        return base.with_available(
            {
                key: config.name or key
                for key, state in _effective_session_mcp_servers(self._session, agent_name).items()
                if (config := state.server_config) is not None
            }
        )

    async def attach(
        self,
        agent_name: str,
        server_key: str,
        config: MCPServerSettings | None = None,
        options: MCPAttachOptions | None = None,
    ) -> MCPAttachResult:
        existing = _effective_session_mcp_servers(self._session, agent_name).get(server_key)
        if config is None and existing is not None:
            config = existing.server_config
        if existing and existing.attached and existing.server_config != config:
            options = replace(options or MCPAttachOptions(), force_reconnect=True)
        result = await self._session.instance.app.mcp_runtime.attach(
            agent_name, server_key, deepcopy(config), options
        )
        if result.attached:
            await self._remember(agent_name, server_key, config, attached=True)
        return result

    async def detach(self, agent_name: str, server_key: str) -> MCPDetachResult:
        existing = _effective_session_mcp_servers(self._session, agent_name).get(server_key)
        result = await self._session.instance.app.mcp_runtime.detach(agent_name, server_key)
        if result.detached:
            await self._remember(
                agent_name, server_key, existing.server_config if existing else None, attached=False
            )
        return result

    async def _remember(
        self,
        agent_name: str,
        server_key: str,
        config: MCPServerSettings | None,
        *,
        attached: bool,
    ) -> None:
        session = self._session
        session.agent_mcp_servers.setdefault(agent_name, {})[server_key] = SessionMCPServerState(
            server_name=server_key,
            server_config=deepcopy(config),
            attached=attached,
        )
        if session.acp_context is not None:
            agent = session.instance.agents.get(agent_name)
            instruction = (
                agent.instruction if isinstance(agent, InstructionContextCapable) else None
            )
            await session.acp_context.invalidate_instruction_cache(agent_name, instruction)
            await session.acp_context.send_available_commands_update()


@dataclass(slots=True)
class _SessionInitialization:
    session_state: ACPSessionState
    instance: AgentInstance
    removed_session_mcp_servers: list[tuple[str, str]]
    created: bool
    tool_handler_created: bool = False
    permission_handler_created: bool = False
    terminal_runtime_created: bool = False
    filesystem_runtime_created: bool = False


class SessionRuntimeHost(Protocol):
    _instance_factory: AgentInstanceFactory
    server_name: str
    server_version: str
    _live_sessions: ACPLiveSessionRegistry
    _session_lock: asyncio.Lock
    _connection: Any
    _client_supports_terminal: bool
    _client_supports_fs_read: bool
    _client_supports_fs_write: bool
    _client_info: dict[str, Any] | None
    _skills_directory_override: Sequence[str] | str | None
    _parsed_client_capabilities: FAClientCapabilities | None
    _parsed_client_info: ClientInfo | None
    _protocol_version: int | None
    primary_agent_name: str | None
    _permissions_enabled: bool
    _use_client_tools: bool

    def _resolve_primary_agent_name(self, instance: AgentInstance) -> str | None: ...

    def _create_slash_handler(
        self,
        session_state: ACPSessionState,
        instance: AgentInstance,
    ) -> Any: ...

    def _stage_session_persisted_history(
        self, candidate: ACPSessionState
    ) -> AbstractAsyncContextManager[bool]: ...

    async def _rollback_session_initialization(self, session_id: str) -> None: ...

    async def _send_available_commands_update(self, session_id: str) -> None: ...


class ACPServerSessionRuntime:
    def __init__(self, host: SessionRuntimeHost) -> None:
        self._host = host
        self._background_tasks: set[asyncio.Task[None]] = set()

    def _create_background_task(self, awaitable: Any, *, name: str) -> None:
        task = asyncio.create_task(awaitable, name=name)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        task.add_done_callback(self._log_background_task_result)

    def _log_background_task_result(self, task: asyncio.Task[None]) -> None:
        try:
            task.result()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.warning(
                "ACP session background task failed",
                name="acp_session_background_task_failed",
                task_name=task.get_name(),
                error=str(exc),
                exc_info=True,
            )

    def _prompt_client_info(self) -> dict[str, str]:
        client_info = {
            "name": "fast-agent",
            "version": self._host.server_version,
        }
        acp_client = self._host._client_info
        if acp_client:
            name = acp_client.get("name")
            version = acp_client.get("version")
            title = acp_client.get("title")
            if isinstance(name, str):
                client_info["viaName"] = name
            if isinstance(version, str):
                client_info["viaVersion"] = version
            if isinstance(title, str):
                client_info["viaTitle"] = title
        return client_info

    async def _rebuild_agent_instructions_for_filesystem(
        self,
        instance: AgentInstance,
    ) -> None:
        from fast_agent.core.instruction_refresh import rebuild_agent_instruction

        for agent in instance.agents.values():
            await rebuild_agent_instruction(agent)

    @staticmethod
    def _copy_requested_mcp_servers(
        mcp_servers: Sequence[ACPConfiguredMCPServer],
        *,
        cwd: str | None = None,
    ) -> dict[str, SessionMCPServerState]:
        return {
            name: SessionMCPServerState(server_name=name, server_config=config)
            for name, config in convert_acp_mcp_server_configs(mcp_servers, cwd=cwd).items()
        }

    def _removed_requested_session_mcp_servers(
        self,
        session_state: ACPSessionState,
        requested_mcp_servers: dict[str, SessionMCPServerState],
    ) -> list[tuple[str, str]]:
        # Runtime overlays created by /mcp connect or /mcp detach survive reloads.
        return [
            (agent_name, server_name)
            for agent_name, _agent in self._mcp_capable_agents(session_state.instance)
            for server_name, current_state in session_state.session_mcp_servers.items()
            if current_state.attached
            and server_name not in requested_mcp_servers
            and server_name not in session_state.agent_mcp_servers.get(agent_name, {})
        ]

    @staticmethod
    def _mcp_capable_agents(
        instance: AgentInstance,
    ) -> list[tuple[str, McpAgentProtocol]]:
        return [
            (agent_name, agent)
            for agent_name, agent in instance.agents.items()
            if isinstance(agent, McpAgentProtocol)
        ]

    async def _apply_session_mcp_overlay(
        self,
        session_state: ACPSessionState,
        instance: AgentInstance,
    ) -> None:
        mcp_agents = self._mcp_capable_agents(instance)
        if not mcp_agents:
            if session_state.session_mcp_servers or session_state.agent_mcp_servers:
                raise RuntimeError(
                    "ACP session requested MCP servers but no MCP-capable agents exist."
                )
            return

        runtime = instance.app.mcp_runtime
        for agent_name, _agent in mcp_agents:
            effective_states = _effective_session_mcp_servers(session_state, agent_name)
            for server_state in effective_states.values():
                if not server_state.attached:
                    await runtime.detach(agent_name, server_state.server_name)
                    continue

                result = await runtime.attach(
                    agent_name, server_state.server_name, deepcopy(server_state.server_config)
                )
                logger.info(
                    "ACP session MCP server attached",
                    name="acp_session_mcp_server_attached",
                    agent_name=agent_name,
                    server_name=server_state.server_name,
                    transport=result.transport,
                    already_attached=result.already_attached,
                    tools_total=result.tools_total,
                    prompts_total=result.prompts_total,
                )

    def build_session_modes(
        self, instance: AgentInstance, session_state: ACPSessionState | None = None
    ) -> SessionModeState:
        available_modes: list[SessionMode] = []
        resolved_cache = session_state.resolved_instructions if session_state else {}
        force_include = session_state.current_agent_name if session_state else None
        visible_agent_names = instance.app.visible_agent_names(force_include=force_include)

        for agent_name in visible_agent_names:
            agent = instance.agents[agent_name]

            instruction = resolved_cache.get(agent_name) or agent.instruction
            description = truncate_description(instruction) if instruction else None
            display_name = format_agent_name_as_title(agent_name)

            if isinstance(agent, ACPAwareProtocol):
                try:
                    mode_info = agent.acp_mode_info()
                except Exception:
                    logger.warning(
                        "Error getting acp_mode_info from agent",
                        name="acp_mode_info_error",
                        agent_name=agent_name,
                        exc_info=True,
                    )
                    mode_info = None

                if mode_info:
                    if mode_info.name:
                        display_name = mode_info.name
                    if mode_info.description:
                        description = mode_info.description

            if description:
                description = truncate_description(description)

            available_modes.append(
                SessionMode(
                    id=agent_name,
                    name=display_name,
                    description=description,
                )
            )

        current_mode_id = (
            self._host._resolve_primary_agent_name(instance)
            or next(iter(visible_agent_names), None)
            or next(iter(instance.agents), "default")
        )
        return SessionModeState(
            available_modes=available_modes,
            current_mode_id=current_mode_id,
        )

    async def build_session_request_params(
        self, agent: object, session_state: ACPSessionState | None
    ) -> RequestParams | None:
        if not isinstance(agent, LlmCapableProtocol) or agent.llm is None:
            return None

        resolved_cache = session_state.resolved_instructions if session_state else {}
        agent_name = agent.name if isinstance(agent, AgentProtocol) else ""
        resolved = resolved_cache.get(agent_name, None)
        if isinstance(agent, McpInstructionCapable) or resolved is None:
            context = session_state.prompt_context if session_state else None
            if not context:
                return None
            resolved = await self.resolve_instruction_for_session(agent, context)
            if not resolved:
                return None
            if session_state is not None:
                session_state.resolved_instructions[agent_name] = resolved
        return RequestParams(system_prompt=resolved)

    async def resolve_instruction_for_session(
        self,
        agent: object,
        context: dict[str, str],
    ) -> str | None:
        try:
            template = get_instruction_template(cast("Any", agent))
        except AttributeError:
            return None
        if not template:
            return None

        aggregator = None
        tool_filters = None
        skill_manifests = None
        skill_read_access: FileReadAccess = SKILL_READER_FILE_READS
        effective_context = dict(context)
        if isinstance(agent, McpInstructionCapable):
            configured_agent = cast("ConfiguredMcpInstructionCapable", agent)
            aggregator = agent.aggregator
            tool_filters = configured_agent.config.tools
            skill_manifests = resolve_instruction_skill_manifests(
                configured_agent,
                configured_agent.skill_manifests,
            )
            skill_read_access = configured_agent.skill_read_access
            if agent.instruction_context:
                effective_context = dict(agent.instruction_context)

        try:
            effective_context = build_agent_instruction_context(
                cast("Any", agent),
                effective_context,
            )
        except AttributeError:
            return None
        resolved = await build_instruction(
            template,
            aggregator=aggregator,
            tool_filters=tool_filters,
            skill_manifests=skill_manifests,
            skill_read_access=skill_read_access,
            context=effective_context,
            source=agent.name if isinstance(agent, AgentProtocol) else None,
            include_tool_names=lists_server_tools(agent),
        )
        if isinstance(agent, RenderedInstructionProcessor):
            resolved = agent.process_rendered_instruction(resolved)
        return resolved

    async def replace_instance_for_session(
        self,
        session_state: ACPSessionState,
        *,
        dispose_error_name: str,
    ) -> ACPSessionState:
        old_instance = session_state.instance
        original_mode = session_state.current_agent_name
        instance = await self._host._instance_factory.create_instance()
        if instance is old_instance:
            raise RuntimeError("Session replacement requires a fresh agent instance.")

        candidate = replace(
            session_state,
            instance=instance,
            acp_context=None,
            slash_handler=None,
            prompt_context=session_state.prompt_context.copy(),
            resolved_instructions={},
            session_mcp_servers=session_state.session_mcp_servers.copy(),
            agent_mcp_servers={
                name: overrides.copy()
                for name, overrides in session_state.agent_mcp_servers.items()
            },
        )
        try:
            self._bind_session_working_directory(candidate, instance)
            await self._refresh_replacement(candidate)
            async with self._host._stage_session_persisted_history(candidate) as restored:
                for name, agent in instance.agents.items():
                    previous_agent = old_instance.agents.get(name)
                    if (
                        (not restored or not agent.message_history)
                        and previous_agent is not None
                        and previous_agent.message_history
                    ):
                        load_transcript_into_agent(agent, previous_agent.message_history)

                current_agent = candidate.current_agent_name
                modes = self._build_session_modes_for_current_agent(
                    candidate, instance, current_agent
                )
                self._publish_acp_modes(candidate, modes, current_agent)
                primary_agent = self._host._resolve_primary_agent_name(instance)

                async with self._host._session_lock:
                    registry = self._host._live_sessions
                    if (
                        registry.session_state.get(candidate.session_id) is not session_state
                        or session_state.current_agent_name != original_mode
                    ):
                        raise RuntimeError(
                            "Session changed during replacement; retry the operation."
                        )
                    registry.session_state[candidate.session_id] = candidate
                    registry.sessions[candidate.session_id] = instance
                    self._host.primary_agent_name = primary_agent
        except BaseException:
            with suppress(Exception):
                await self._host._instance_factory.dispose_instance(instance)
            raise

        # Publication is the commit point. Old callers may already see the
        # replacement, so cancellation during shutdown cannot roll it back.
        disposal = asyncio.create_task(
            self._dispose_replaced_instance(old_instance, candidate.session_id, dispose_error_name)
        )
        try:
            await asyncio.shield(disposal)
        except asyncio.CancelledError:
            await asyncio.shield(disposal)
            raise
        await self._host._send_available_commands_update(candidate.session_id)
        return candidate

    async def _dispose_replaced_instance(
        self, old_instance: AgentInstance, session_id: str, dispose_error_name: str
    ) -> None:
        try:
            await self._host._instance_factory.dispose_instance(old_instance)
        except Exception as exc:
            logger.warning(
                "Failed to dispose old session instance",
                name=dispose_error_name,
                session_id=session_id,
                error=str(exc),
            )

    async def _refresh_replacement(self, candidate: ACPSessionState) -> None:
        instance = candidate.instance
        await self._apply_session_mcp_overlay(candidate, instance)
        self._apply_session_agent_bindings(
            candidate,
            instance,
            bind_tool_handler=candidate.progress_manager is not None,
            bind_permission_handler=candidate.permission_handler is not None,
            bind_runtimes=True,
            register_stream_listeners=candidate.progress_manager is not None,
        )
        if candidate.filesystem_runtime:
            await self._rebuild_agent_instructions_for_filesystem(instance)
        await self._finalize_session_instance_state(
            candidate,
            instance,
            session_cwd=candidate.session_cwd,
            prompt_context=candidate.prompt_context,
            send_available_commands=False,
        )

    def _apply_session_agent_bindings(
        self,
        session_state: ACPSessionState,
        instance: AgentInstance,
        *,
        bind_tool_handler: bool,
        bind_permission_handler: bool,
        bind_runtimes: bool,
        register_stream_listeners: bool,
    ) -> None:
        if session_state.session_manager is not None:
            attach_session_manager(instance, session_state.session_manager)

        tool_handler = session_state.progress_manager
        permission_handler = session_state.permission_handler
        workflow_telemetry = (
            ToolHandlerWorkflowTelemetry(tool_handler, server_name=self._host.server_name)
            if tool_handler and bind_tool_handler
            else None
        )

        for agent in instance.agents.values():
            if isinstance(agent, McpAgentProtocol):
                self._bind_mcp_handlers(
                    agent,
                    tool_handler=tool_handler if bind_tool_handler else None,
                    permission_handler=permission_handler if bind_permission_handler else None,
                )

            self._bind_agent_telemetry(
                agent,
                session_id=session_state.session_id,
                workflow_telemetry=workflow_telemetry,
                bind_plan_telemetry=bind_tool_handler,
            )
            self._register_tool_stream_listener(
                agent,
                tool_handler=tool_handler if register_stream_listeners else None,
            )

            if bind_runtimes:
                self._bind_agent_runtimes(session_state, agent)

    @staticmethod
    def _bind_mcp_handlers(
        agent: McpAgentProtocol,
        *,
        tool_handler: ACPToolProgressManager | None,
        permission_handler: ACPToolPermissionAdapter | None,
    ) -> None:
        if tool_handler and agent.aggregator.tool_execution_handler is not tool_handler:
            agent.aggregator.set_tool_execution_handler(tool_handler)

        if permission_handler and agent.aggregator.permission_handler is not permission_handler:
            agent.aggregator.set_permission_handler(permission_handler)

    def _bind_agent_telemetry(
        self,
        agent: AgentProtocol,
        *,
        session_id: str,
        workflow_telemetry: ToolHandlerWorkflowTelemetry | None,
        bind_plan_telemetry: bool,
    ) -> None:
        if workflow_telemetry and isinstance(agent, WorkflowTelemetryCapable):
            agent.workflow_telemetry = workflow_telemetry

        if (
            bind_plan_telemetry
            and isinstance(agent, PlanTelemetryCapable)
            and self._host._connection
        ):
            agent.plan_telemetry = ACPPlanTelemetryProvider(
                self._host._connection,
                session_id,
            )

    @staticmethod
    def _register_tool_stream_listener(
        agent: AgentProtocol,
        *,
        tool_handler: ACPToolProgressManager | None,
    ) -> None:
        llm = agent.llm if isinstance(agent, LlmCapableProtocol) else None
        if tool_handler and llm is not None:
            with suppress(Exception):
                llm.add_tool_stream_listener(tool_handler.handle_tool_stream_event)

    @staticmethod
    def _bind_session_working_directory(
        session_state: ACPSessionState, instance: AgentInstance
    ) -> None:
        if session_state.session_cwd is not None:
            cwd = Path(session_state.session_cwd)
            for agent in instance.agents.values():
                if isinstance(agent, SessionWorkingDirectoryCapable):
                    agent.bind_session_working_directory(cwd)

    @staticmethod
    def _uses_local_execution_environment(agent: AgentProtocol) -> bool:
        return (
            not isinstance(agent, SessionWorkingDirectoryCapable)
            or agent.uses_local_execution_environment
        )

    def _bind_agent_runtimes(self, session_state: ACPSessionState, agent: AgentProtocol) -> None:
        if not self._uses_local_execution_environment(agent):
            return
        if (
            session_state.terminal_runtime
            and isinstance(agent, ShellRuntimeCapable)
            and agent.shell_runtime_enabled
        ):
            shell_runtime = agent.shell_runtime
            if shell_runtime is not None and not shell_runtime.prefer_local_shell:
                agent.set_external_runtime(session_state.terminal_runtime)

        if session_state.filesystem_runtime and isinstance(agent, FilesystemRuntimeCapable):
            agent.set_filesystem_runtime(session_state.filesystem_runtime)

    async def _resolve_session_instructions(
        self,
        instance: AgentInstance,
        prompt_context: dict[str, str],
    ) -> dict[str, str]:
        resolved_for_session: dict[str, str] = {}
        for agent_name, agent in instance.agents.items():
            resolved = await self.resolve_instruction_for_session(agent, prompt_context)
            if resolved:
                resolved_for_session[agent_name] = resolved
        return resolved_for_session

    def _apply_instruction_context(
        self,
        session_state: ACPSessionState,
        instance: AgentInstance,
        prompt_context: dict[str, str],
    ) -> None:
        for agent_name, agent in instance.agents.items():
            if isinstance(agent, InstructionContextCapable):
                try:
                    context_with_agent = build_agent_instruction_context(agent, prompt_context)
                    agent.set_instruction_context(context_with_agent)
                except Exception as exc:
                    logger.warning(
                        "Failed to set instruction context on agent",
                        name="acp_instruction_context_failed",
                        session_id=session_state.session_id,
                        agent_name=agent_name,
                        error=str(exc),
                    )

    def _ensure_session_acp_context(
        self,
        session_state: ACPSessionState,
        *,
        session_cwd: str | None,
    ) -> ACPContext | None:
        if not self._host._connection:
            return None

        acp_context = session_state.acp_context
        if acp_context is None:
            acp_context = ACPContext(
                connection=self._host._connection,
                session_id=session_state.session_id,
                session_cwd=session_cwd,
                session_store_scope=session_state.session_store_scope,
                session_store_cwd=session_state.session_store_cwd,
                client_capabilities=self._host._parsed_client_capabilities,
                client_info=self._host._parsed_client_info,
                protocol_version=self._host._protocol_version,
                set_current_mode_callback=session_state.set_current_agent,
            )
            session_state.acp_context = acp_context
        else:
            acp_context.set_session_cwd(session_cwd)
            acp_context.set_session_store(
                session_state.session_store_scope,
                session_state.session_store_cwd,
            )

        if session_state.terminal_runtime:
            acp_context.set_terminal_runtime(session_state.terminal_runtime)
        if session_state.filesystem_runtime:
            acp_context.set_filesystem_runtime(session_state.filesystem_runtime)
        if session_state.permission_handler:
            acp_context.set_permission_handler(session_state.permission_handler)
        if session_state.progress_manager:
            acp_context.set_progress_manager(session_state.progress_manager)
        return acp_context

    async def _finalize_session_instance_state(
        self,
        session_state: ACPSessionState,
        instance: AgentInstance,
        *,
        session_cwd: str | None,
        prompt_context: dict[str, str],
        send_available_commands: bool = True,
    ) -> SessionModeState:
        primary_agent_name = self._host._resolve_primary_agent_name(instance)
        session_state.prompt_context = prompt_context
        session_state.resolved_instructions = await self._resolve_session_instructions(
            instance,
            prompt_context,
        )
        self._apply_instruction_context(session_state, instance, prompt_context)

        slash_handler = self._host._create_slash_handler(session_state, instance)
        session_state.slash_handler = slash_handler

        acp_context = self._ensure_session_acp_context(
            session_state,
            session_cwd=session_cwd,
        )
        if acp_context is not None:
            self._attach_acp_context_to_session(
                session_state,
                instance,
                slash_handler,
                acp_context,
            )

        current_agent = self._resolve_current_session_agent(
            session_state,
            instance,
            primary_agent_name,
        )

        session_modes = self._build_session_modes_for_current_agent(
            session_state,
            instance,
            current_agent,
        )
        if acp_context is not None:
            self._publish_acp_modes(session_state, session_modes, current_agent)
        if send_available_commands and self._host._connection:
            self._create_background_task(
                self._host._send_available_commands_update(session_state.session_id),
                name=f"acp-send-available-commands:{session_state.session_id}",
            )
        return session_modes

    def _attach_acp_context_to_session(
        self,
        session_state: ACPSessionState,
        instance: AgentInstance,
        slash_handler: Any,
        acp_context: ACPContext,
    ) -> None:
        slash_handler.set_acp_context(acp_context)
        acp_context.set_slash_handler(slash_handler)
        acp_context.set_resolved_instructions(session_state.resolved_instructions)
        self._attach_acp_context_to_agents(session_state, instance, acp_context)
        logger.info(
            "ACPContext created for session",
            name="acp_context_created",
            session_id=session_state.session_id,
            has_terminal=acp_context.terminal_runtime is not None,
            has_filesystem=acp_context.filesystem_runtime is not None,
            has_permissions=acp_context.permission_handler is not None,
        )

    @staticmethod
    def _attach_acp_context_to_agents(
        session_state: ACPSessionState,
        instance: AgentInstance,
        acp_context: ACPContext,
    ) -> None:
        for agent_name, agent in instance.agents.items():
            try:
                context = agent.context
            except AttributeError:
                continue
            if isinstance(context, Context):
                context.acp = acp_context
                logger.debug(
                    "ACPContext set on agent",
                    name="acp_context_set",
                    session_id=session_state.session_id,
                    agent_name=agent_name,
                )

    @staticmethod
    def _resolve_current_session_agent(
        session_state: ACPSessionState,
        instance: AgentInstance,
        primary_agent_name: str | None,
    ) -> str | None:
        current_agent = session_state.current_agent_name
        if current_agent and current_agent in instance.agents:
            return current_agent
        current_agent = primary_agent_name or next(iter(instance.agents), None)
        if current_agent:
            session_state.set_current_agent(current_agent, sync_context=False)
        return current_agent

    def _build_session_modes_for_current_agent(
        self,
        session_state: ACPSessionState,
        instance: AgentInstance,
        current_agent: str | None,
    ) -> SessionModeState:
        session_modes = self.build_session_modes(instance, session_state)
        if not current_agent or current_agent not in instance.agents:
            return session_modes
        return SessionModeState(
            available_modes=session_modes.available_modes,
            current_mode_id=current_agent,
        )

    @staticmethod
    def _publish_acp_modes(
        session_state: ACPSessionState,
        session_modes: SessionModeState,
        current_agent: str | None,
    ) -> None:
        acp_context = session_state.acp_context
        if acp_context is None:
            return
        acp_context.set_available_modes(session_modes.available_modes)
        if current_agent:
            session_state.set_current_agent(current_agent)

    async def _prepare_session_initialization(
        self,
        session_id: str,
        *,
        cwd: str,
        requested_mcp_servers: dict[str, SessionMCPServerState],
    ) -> _SessionInitialization:
        live_sessions = self._host._live_sessions
        session_state = live_sessions.session_state.get(session_id)
        removed_session_mcp_servers: list[tuple[str, str]] = []

        if session_state:
            if session_state.session_mcp_servers != requested_mcp_servers:
                removed_session_mcp_servers = self._removed_requested_session_mcp_servers(
                    session_state, requested_mcp_servers
                )
                session_state.session_mcp_servers = requested_mcp_servers
            instance = session_state.instance
            created = False
        else:
            instance = await self._host._instance_factory.create_instance()
            live_sessions.sessions[session_id] = instance
            session_state = ACPSessionState(session_id=session_id, instance=instance)
            session_state.session_mcp_servers = requested_mcp_servers
            live_sessions.session_state[session_id] = session_state
            created = True

        session_state.session_cwd = cwd
        if session_state.session_store_scope == "workspace":
            session_state.session_store_cwd = cwd

        return _SessionInitialization(
            session_state=session_state,
            instance=instance,
            removed_session_mcp_servers=removed_session_mcp_servers,
            created=created,
        )

    def _ensure_progress_manager(
        self,
        initialization: _SessionInitialization,
        *,
        session_id: str,
    ) -> ACPToolProgressManager | None:
        tool_handler = initialization.session_state.progress_manager
        if self._host._connection and tool_handler is None:
            tool_handler = ACPToolProgressManager(self._host._connection, session_id)
            initialization.session_state.progress_manager = tool_handler
            initialization.tool_handler_created = True
            logger.info(
                "ACP tool progress manager created for session",
                name="acp_tool_progress_init",
                session_id=session_id,
            )
        return tool_handler

    def _ensure_permission_handler(
        self,
        initialization: _SessionInitialization,
        *,
        session_id: str,
        cwd: str,
        tool_handler: ACPToolProgressManager | None,
    ) -> None:
        session_state = initialization.session_state
        if (
            not self._host._connection
            or not self._host._permissions_enabled
            or session_state.permission_handler is not None
        ):
            return

        session_cwd = cwd or "."
        permission_handler = ACPToolPermissionAdapter(
            connection=self._host._connection,
            session_id=session_id,
            cwd=session_cwd,
            tool_handler=tool_handler,
            persist=not initialization.instance.app.no_home_mode,
        )
        session_state.permission_handler = permission_handler
        initialization.permission_handler_created = True

        for agent_name, agent in initialization.instance.agents.items():
            if isinstance(agent, McpAgentProtocol):
                agent.aggregator.set_permission_handler(permission_handler)
                logger.info(
                    "ACP permission handler registered",
                    name="acp_permission_handler_registered",
                    session_id=session_id,
                    agent_name=agent_name,
                )

        logger.info(
            "ACP tool permissions enabled for session",
            name="acp_permissions_init",
            session_id=session_id,
            cwd=cwd,
        )

    def _ensure_terminal_runtime(
        self,
        initialization: _SessionInitialization,
        *,
        session_id: str,
        tool_handler: ACPToolProgressManager | None,
    ) -> None:
        session_state = initialization.session_state
        if (
            not self._host._use_client_tools
            or not self._host._connection
            or not self._host._client_supports_terminal
            or session_state.terminal_runtime is not None
        ):
            return

        for agent_name, agent in initialization.instance.agents.items():
            if (
                not self._uses_local_execution_environment(agent)
                or not isinstance(agent, ShellRuntimeCapable)
                or not agent.shell_runtime_enabled
            ):
                continue
            shell_runtime = agent.shell_runtime
            if shell_runtime is None:
                continue
            if shell_runtime.prefer_local_shell:
                logger.info(
                    "ACP terminal runtime injection skipped; local shell preferred",
                    name="acp_terminal_local_shell_preferred",
                    session_id=session_id,
                    agent_name=agent_name,
                )
                continue
            default_limit = shell_runtime.output_byte_limit
            terminal_runtime = ACPTerminalRuntime(
                connection=self._host._connection,
                session_id=session_id,
                activation_reason="via ACP terminal support",
                session_cwd=session_state.session_cwd,
                timeout_seconds=shell_runtime.timeout_seconds,
                tool_handler=tool_handler,
                default_output_byte_limit=default_limit,
                permission_handler=session_state.permission_handler,
            )
            agent.set_external_runtime(terminal_runtime)
            session_state.terminal_runtime = terminal_runtime
            initialization.terminal_runtime_created = True

            logger.info(
                "ACP terminal runtime injected",
                name="acp_terminal_injected",
                session_id=session_id,
                agent_name=agent_name,
                default_output_limit=default_limit,
            )

    def _ensure_filesystem_runtime(
        self,
        initialization: _SessionInitialization,
        *,
        session_id: str,
        tool_handler: ACPToolProgressManager | None,
    ) -> None:
        session_state = initialization.session_state
        if (
            not self._host._use_client_tools
            or not self._host._connection
            or not (self._host._client_supports_fs_read or self._host._client_supports_fs_write)
            or session_state.filesystem_runtime is not None
        ):
            return

        filesystem_runtime = ACPFilesystemRuntime(
            connection=self._host._connection,
            session_id=session_id,
            activation_reason="via ACP filesystem support",
            session_cwd=session_state.session_cwd,
            enable_read=self._host._client_supports_fs_read,
            enable_write=self._host._client_supports_fs_write,
            tool_handler=tool_handler,
            permission_handler=session_state.permission_handler,
        )
        session_state.filesystem_runtime = filesystem_runtime
        initialization.filesystem_runtime_created = True

        for agent_name, agent in initialization.instance.agents.items():
            if self._uses_local_execution_environment(agent) and isinstance(
                agent, FilesystemRuntimeCapable
            ):
                agent.set_filesystem_runtime(filesystem_runtime)
                logger.info(
                    "ACP filesystem runtime injected",
                    name="acp_filesystem_injected",
                    session_id=session_id,
                    agent_name=agent_name,
                    read_enabled=self._host._client_supports_fs_read,
                    write_enabled=self._host._client_supports_fs_write,
                )

    async def initialize_session_state(
        self,
        session_id: str,
        *,
        cwd: str,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio],
        send_available_commands: bool = True,
    ) -> SessionStateInitialization:
        requested_mcp_servers = self._copy_requested_mcp_servers(mcp_servers, cwd=cwd)

        async with self._host._session_lock:
            initialization: _SessionInitialization | None = None
            try:
                initialization = await self._prepare_session_initialization(
                    session_id,
                    cwd=cwd,
                    requested_mcp_servers=requested_mcp_servers,
                )
                self._bind_session_working_directory(
                    initialization.session_state, initialization.instance
                )
                tool_handler = self._ensure_progress_manager(initialization, session_id=session_id)
                self._ensure_permission_handler(
                    initialization,
                    session_id=session_id,
                    cwd=cwd,
                    tool_handler=tool_handler,
                )
                self._ensure_terminal_runtime(
                    initialization,
                    session_id=session_id,
                    tool_handler=tool_handler,
                )
                self._ensure_filesystem_runtime(
                    initialization,
                    session_id=session_id,
                    tool_handler=tool_handler,
                )

                session_state = initialization.session_state
                instance = initialization.instance
                for agent_name, server_name in initialization.removed_session_mcp_servers:
                    await instance.app.mcp_runtime.detach(agent_name, server_name)
                await self._apply_session_mcp_overlay(session_state, instance)

                session_context: dict[str, str] = {}
                enrich_with_environment_context(
                    session_context,
                    cwd,
                    self._prompt_client_info(),
                    self._host._skills_directory_override,
                    no_home=instance.app.no_home_mode,
                )
                self._apply_session_agent_bindings(
                    session_state,
                    instance,
                    bind_tool_handler=initialization.tool_handler_created,
                    bind_permission_handler=initialization.permission_handler_created,
                    bind_runtimes=(
                        initialization.terminal_runtime_created
                        or initialization.filesystem_runtime_created
                    ),
                    register_stream_listeners=initialization.tool_handler_created,
                )
                if initialization.filesystem_runtime_created:
                    await self._rebuild_agent_instructions_for_filesystem(instance)
                session_modes = await self._finalize_session_instance_state(
                    session_state,
                    instance,
                    session_cwd=cwd,
                    prompt_context=session_context,
                    send_available_commands=send_available_commands,
                )
                self._host.primary_agent_name = self._host._resolve_primary_agent_name(instance)
            except BaseException:
                if initialization is not None and initialization.created:
                    await self._host._rollback_session_initialization(session_id)
                raise

            logger.info(
                "Session modes initialized",
                name="acp_session_modes_init",
                session_id=session_id,
                current_mode=session_modes.current_mode_id,
                mode_count=len(session_modes.available_modes),
            )

            return SessionStateInitialization(
                session_state=session_state,
                session_modes=session_modes,
                created=initialization.created,
            )

    def build_status_line_meta(
        self, agent: AgentProtocol | None, turn_start_index: int | None
    ) -> dict[str, Any] | None:
        if agent is None or agent.usage_accumulator is None:
            return None

        totals = last_turn_usage(agent.usage_accumulator, turn_start_index)
        if not totals:
            return None

        input_tokens = totals["prompt_tokens"]
        output_tokens = totals["completion_tokens"]
        tool_calls = totals["tool_calls"]
        tool_info = f", {tool_calls} tools" if tool_calls > 0 else ""
        context_pct = agent.usage_accumulator.context_usage_percentage
        context_info = f" ({context_pct:.1f}%)" if context_pct is not None else ""
        status_line = f"{input_tokens:,} in, {output_tokens:,} out{tool_info}{context_info}"
        return {"field_meta": {"openhands.dev/metrics": {"status_line": status_line}}}

    @staticmethod
    def merge_tool_runner_hooks(
        base: ToolRunnerHooks | None, extra: ToolRunnerHooks | None
    ) -> ToolRunnerHooks | None:
        if base is None:
            return extra
        if extra is None:
            return base

        def merge(one: Any, two: Any) -> Any:
            if one is None:
                return two
            if two is None:
                return one

            async def merged(*args: Any, **kwargs: Any) -> None:
                await one(*args, **kwargs)
                await two(*args, **kwargs)

            return merged

        return ToolRunnerHooks(
            before_llm_call=merge(base.before_llm_call, extra.before_llm_call),
            after_llm_call=merge(base.after_llm_call, extra.after_llm_call),
            before_tool_call=merge(base.before_tool_call, extra.before_tool_call),
            after_tool_call=merge(base.after_tool_call, extra.after_tool_call),
            after_turn_complete=merge(base.after_turn_complete, extra.after_turn_complete),
        )

    async def send_status_line_update(
        self, session_id: str, agent: AgentProtocol | None, turn_start_index: int | None
    ) -> None:
        if not self._host._connection:
            return
        status_line_meta = self.build_status_line_meta(agent, turn_start_index)
        if not status_line_meta:
            return
        try:
            message_chunk = AgentMessageChunk(content=TextContentBlock(text=""))
            await self._host._connection.session_update(
                session_id=session_id,
                update=message_chunk,
                **status_line_meta,
            )
        except Exception as exc:
            logger.error(
                f"Error sending status line update: {exc}",
                name="acp_status_line_update_error",
                exc_info=True,
            )
