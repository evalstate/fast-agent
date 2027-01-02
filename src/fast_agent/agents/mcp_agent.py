"""
Base Agent class that implements the AgentProtocol interface.

This class provides default implementations of the standard agent methods
and delegates operations to an attached FastAgentLLMProtocol instance.
"""

from __future__ import annotations

import asyncio
import fnmatch
import time
from abc import ABC
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeVar,
    cast,
)

import mcp_types
from mcp_types import (
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    GetPromptResult,
    ListToolsResult,
    PromptMessage,
    ReadResourceResult,
    TextContent,
    Tool,
)
from pydantic import BaseModel

from fast_agent import trace
from fast_agent.agents.agent_types import AgentConfig, AgentType
from fast_agent.agents.mcp_ptc_coordinator import McpPtcCoordinator
from fast_agent.agents.mcp_shell_controller import (
    McpShellController,
)
from fast_agent.agents.mcp_shell_controller import (
    ShellEditToolFlags as ShellEditToolFlags,
)
from fast_agent.agents.mcp_shell_controller import (
    ShellEditToolMode as ShellEditToolMode,
)
from fast_agent.agents.mcp_tool_planning import (
    PlannedMcpToolCall,
    build_mcp_tool_route,
    listed_tool_names,
)
from fast_agent.agents.mcp_tool_presentation import (
    attach_read_text_file_display_metadata,
    build_mcp_tool_presentation,
    tool_result_type_label,
    unique_preserving_order,
)
from fast_agent.agents.subagent_directive import resolve_subagent_directive
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.agents.tool_call_planning import PlannedToolCall, plan_tool_calls
from fast_agent.agents.tool_loop_progress import notify_tool_start
from fast_agent.command_actions.runtime import PluginRuntime, PluginRuntimeFacade
from fast_agent.constants import (
    HUMAN_INPUT_TOOL_NAME,
    should_parallelize_tool_calls,
)
from fast_agent.core.exceptions import AgentConfigError, PromptExitError
from fast_agent.core.logging.logger import get_logger
from fast_agent.core.turn_scope import record_tool_completion
from fast_agent.interfaces import FastAgentLLMProtocol
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.aggregator_status import visible_server_status
from fast_agent.mcp.common import (
    create_namespaced_name,
    get_resource_name,
    get_server_name,
    is_namespaced_name,
    matches_server_filter,
)
from fast_agent.mcp.definition_tags import has_prepared_tool_catalog
from fast_agent.mcp.helpers.content_helpers import canonicalize_tool_result_content_for_llm
from fast_agent.mcp.mcp_aggregator import (
    MCPAggregator,
    MCPAttachOptions,
    MCPAttachResult,
    MCPDetachResult,
    MCPToolCatalog,
    ServerStatus,
    canonical_resource_uri,
)
from fast_agent.mcp.prompt_metadata import prompt_display_name
from fast_agent.mcp.provider_management import (
    ProviderManagedMCPState,
    build_provider_managed_mcp_state,
    split_managed_server_names,
)
from fast_agent.mcp.runtime import AgentMcpRuntime
from fast_agent.mcp.tool_permission_handler import correlate_tool_use_id
from fast_agent.mcp.tool_result_metadata import (
    ProcessPreviewResult,
    ToolResultDisplayMetadata,
    tool_result_display_metadata,
)
from fast_agent.mcp.tool_result_spool import spool_tool_result
from fast_agent.mcp.tool_result_truncation import (
    bound_tool_result_for_llm,
    page_read_text_file_result,
    tool_result_budget_text,
)
from fast_agent.plugins.models import PluginToolContext, PluginToolSpec
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.ptc.catalog import (
    PtcBindings,
    ToolRoute,
    unavailable_tool_message,
)
from fast_agent.ptc.literals import LITERAL_PREFIX
from fast_agent.ptc.store import SandboxStore  # noqa: TC001 - runtime type hints
from fast_agent.ptc.vocabulary import is_builtin_function_metadata, is_builtin_tool
from fast_agent.skills import SKILLS_DEFAULT, SkillManifest
from fast_agent.skills.mcp_prompt import with_mcp_skills_notice
from fast_agent.skills.registry import SkillRegistry
from fast_agent.tools.codex_web_search import CodexWebSearchAdapter
from fast_agent.tools.composite_filesystem_runtime import (
    CompositeFilesystemRuntime,
    unsupported_filesystem_tool_result,
)
from fast_agent.tools.elicitation import (
    get_elicitation_tool,
    run_elicitation_form,
    set_elicitation_input_callback,
)
from fast_agent.tools.events_tool import EventsToolRuntime
from fast_agent.tools.file_read_access import (
    SKILL_READER_FILE_READS,
    TOOL_FILE_READS,
    FileReadAccess,
)
from fast_agent.tools.filesystem_runtime_base import text_result
from fast_agent.tools.image_gen import (
    IMAGE_GEN_AUTO_SPEC,
    ImageGenModelOption,
    ImageGenRuntime,
    ResolvedImageGenModel,
    image_gen_model_options,
    resolve_image_gen_model,
)
from fast_agent.tools.invocation_context import model_output_budget
from fast_agent.tools.mcp_skills_tool import McpSkillsToolRuntime
from fast_agent.tools.skill_reader import READ_SKILL_TOOL_NAME, SkillReader
from fast_agent.tools.tasks_tool import TasksToolRuntime
from fast_agent.tools.tool_sources import ACP_TERMINAL_TOOL_SOURCE
from fast_agent.tools.tool_surface import SurfaceTool, ToolContextCounts, ToolSurface
from fast_agent.types import (
    PromptMessageExtended,
    RequestParams,
    ToolTimingInfo,
)
from fast_agent.ui.tool_display import ToolCallDisplayRequest, ToolResultDisplayRequest
from fast_agent.utils.async_utils import gather_with_cancel
from fast_agent.utils.tool_names import is_read_text_file_tool_name

# Define a TypeVar for models
ModelT = TypeVar("ModelT", bound=BaseModel)
ItemT = TypeVar("ItemT")

LLM = TypeVar("LLM", bound=FastAgentLLMProtocol)

# Display name overrides for tools shown in the bottom bar
TOOL_DISPLAY_NAMES: dict[str, str] = {
    READ_SKILL_TOOL_NAME: "skill",
}


def _may_contain_ptc_literals(arguments: Mapping[str, object]) -> bool:
    raw = arguments.get("input")
    return "literals" in arguments or (
        isinstance(raw, str) and (raw.startswith(LITERAL_PREFIX) or "\n" + LITERAL_PREFIX in raw)
    )


@dataclass(frozen=True, slots=True)
class _ManagedMcpSetup:
    provider_state: ProviderManagedMCPState
    client_managed_servers: list[str]
    provider_managed_servers: list[str]


if TYPE_CHECKING:
    from collections.abc import Generator

    from a2a.types import AgentCard, AgentSkill
    from fastmcp.tools import FunctionTool
    from rich.text import Text

    from fast_agent.agents.llm_decorator import LlmDecorator
    from fast_agent.config import MCPServerSettings
    from fast_agent.context import Context
    from fast_agent.core.logging.logger import Logger
    from fast_agent.mcp.app_integrations import AppServerConfig
    from fast_agent.mcp.background_wake import BackgroundWake
    from fast_agent.mcp.definition_tags import PreparedToolTagContext
    from fast_agent.mcp.server_lifecycle import ServerInventory
    from fast_agent.skills.mcp_registry import McpSkillRegistry
    from fast_agent.tools.execution_environment import (
        EnvironmentTemporaryArtifacts,
        ShellEnvironment,
    )
    from fast_agent.tools.external_runtime_protocol import ExternalRuntime
    from fast_agent.tools.filesystem_runtime_protocol import FilesystemRuntime
    from fast_agent.tools.shell_runtime import ShellRuntime
else:
    Context = Any
    MCPServerSettings = Any
    EnvironmentTemporaryArtifacts = Any
    ShellEnvironment = Any
    ExternalRuntime = Any
    FilesystemRuntime = Any
    ShellRuntime = Any


def _effective_configured_servers(
    config: AgentConfig,
    context: "Context | None",
) -> tuple[str, ...]:
    runtime_servers = (
        context.runtime_mcp_server_names.get(config.name, ()) if context is not None else ()
    )
    return tuple(dict.fromkeys((*config.servers, *runtime_servers)))


class McpAgent(ABC, ToolAgent):
    """
    A base Agent class that implements the AgentProtocol interface.

    This class provides default implementations of the standard agent methods
    and delegates LLM operations to an attached FastAgentLLMProtocol instance.
    """

    def __init__(
        self,
        config: AgentConfig,
        connection_persistence: bool = True,
        context: "Context | None" = None,
        shell_environment: "ShellEnvironment | None" = None,
        **kwargs,
    ) -> None:
        super().__init__(
            config=config,
            context=context,
            **kwargs,
        )

        configured_servers = _effective_configured_servers(self.config, context)
        managed_mcp = self._managed_mcp_setup(configured_servers, context)
        self._provider_managed_mcp_state = managed_mcp.provider_state

        # Create aggregator with composition
        self._aggregator = MCPAggregator(
            server_names=managed_mcp.client_managed_servers,
            connection_persistence=connection_persistence,
            name=self.config.name,
            context=context,
            config=self.config,  # Pass the full config for access to elicitation_handler
            **kwargs,
            agent_sampling_target_resolver=self._active_sampling_target,
        )
        self._aggregator.display = self.display
        self.mcp_config = self._aggregator.mcp_config
        self._aggregator.set_supplemental_attached_servers(managed_mcp.provider_managed_servers)

        # Store the original template - resolved instruction set after build()
        self._instruction_template = self.config.instruction
        self._instruction = self.config.instruction  # Will be replaced by builder output
        self._subagent_directive_found = False
        self.executor = context.executor if context else None
        self.logger = get_logger(f"{__name__}.{self._name}")
        manifests = self._initial_skill_manifests(context)

        self._show_shell_tool_call_id = False
        self._defer_shell_display_to_tool_result = False
        self._external_runtime: ExternalRuntime | None = None
        self._warnings: list[str] = []
        self._warning_messages_seen: set[str] = set()
        # Store instruction context for template resolution
        self._instruction_context: dict[str, str] = {}
        # Store the default request params from config
        self._default_request_params = self.config.default_request_params
        # set with the "attach" method
        self._llm: FastAgentLLMProtocol | None = None
        self._shell = McpShellController(
            name=self._name,
            config=self.config,
            context=context,
            logger=self.logger,
            host=self,
            record_warning=self._record_warning,
            session_id_provider=lambda: self._current_shell_session_id(),
            tool_output_byte_limit_provider=lambda llm=None: self._model_tool_output_byte_limit(
                llm
            ),
            shell_environment=shell_environment,
        )
        self._codex_web_search = CodexWebSearchAdapter(self)
        # A task-local clock preserves call_tool overrides and isolates parallel invocations.
        self._planned_tool_start: ContextVar[tuple[str, float] | None] = ContextVar(
            "planned_tool_start", default=None
        )
        self._legacy_cells: ContextVar[dict[str, object] | None] = ContextVar(
            "legacy_cells", default=None
        )
        self._ptc = McpPtcCoordinator(
            name=self._name,
            config=self.config,
            context=context,
            logger=self.logger,
            execution_tools=self._execution_tools,
            displace_local_tool=self._displace_local_tool,
            call_tool_route=self._call_tool_route,
            call_unrouted_tool=self._call_unrouted_tool,
            llm_provider=lambda: self._llm,
            environment_supported=lambda: self._ptc_environment_supported(),
            allow_direct_file_io=lambda: (
                not getattr(
                    self._aggregator.permission_handler, "requires_routed_file_access", False
                )
            ),
            on_canonical_changed=lambda llm, canonical: self._shell.configure_for_llm(
                llm, canonical_ptc=canonical
            ),
            working_directory_provider=lambda: self._shell.effective_working_directory(),
            display_provider=lambda: self.display,
            tool_handler_lookup=self.tool_handler_for,
        )
        self._update_skill_data(manifests)
        self.skill_registry = self._resolve_skill_registry(context)
        if self._shell.needs_initial_activation(skills_configured=bool(self._skill_manifests)):
            self._shell.configure_initial(
                skills_configured=bool(self._skill_manifests),
                canonical_ptc=self._ptc.canonical,
                llm=self._llm,
            )
        self._shell.allow_shell_notice = True
        self._image_gen_runtime: ImageGenRuntime | None = None
        self._image_gen_override: str | None = None

        # Instantiate human input tool once if enabled in config
        self._human_input_tool = self._initial_human_input_tool()

        # Register the interactive elicitation handler so local tools can call it
        # without importing MCP types. This avoids circular imports and ensures the callback is ready.
        self._register_mcp_elicitation_adapter()

        self._herdr_tools_cache: tuple[FunctionTool, ...] | None = None
        self._discovery_tools_override: bool | None = None
        self._discovery_tools_cache: tuple[FunctionTool, ...] | None = None
        self._plugin_tools_override: tuple[PluginToolSpec, ...] | None = None
        self._plugin_config_override: dict[str, dict[str, Any]] | None = None
        self._plugin_tool_sources: dict[str, str] = {}
        # declared manifest tool name -> (currently installed tool name, FunctionTool)
        self._owned_plugin_tools: dict[str, tuple[str, FunctionTool]] = {}
        self._owned_plugin_specs: dict[str, PluginToolSpec] = {}
        self._plugin_tool_runtime: PluginRuntime = self._build_plugin_tool_runtime()
        self._sync_runtime_tools()

    def _managed_mcp_setup(
        self,
        configured_servers: tuple[str, ...],
        context: "Context | None",
    ) -> _ManagedMcpSetup:
        server_settings_by_name = None
        if context and context.config and context.config.mcp:
            server_settings_by_name = context.config.mcp.servers

        if server_settings_by_name is None:
            return _ManagedMcpSetup(
                provider_state=ProviderManagedMCPState(),
                client_managed_servers=list(configured_servers),
                provider_managed_servers=[],
            )

        managed_server_names = split_managed_server_names(
            configured_servers,
            server_settings_by_name,
        )
        return _ManagedMcpSetup(
            provider_state=build_provider_managed_mcp_state(
                agent_config=self.config,
                server_settings_by_name=server_settings_by_name,
            ),
            client_managed_servers=managed_server_names.client_managed,
            provider_managed_servers=managed_server_names.provider_managed,
        )

    def _initial_skill_manifests(self, context: "Context | None") -> list[SkillManifest]:
        manifests: list[SkillManifest] = list(self.config.skill_manifests or [])
        if self.config.skills_resolved_for_run:
            return manifests
        if self.config.skills is not SKILLS_DEFAULT or manifests:
            return manifests
        if not context or not context.skill_registry:
            return []

        try:
            return list(context.skill_registry.load_manifests())
        except Exception:
            return []

    def _resolve_skill_registry(self, context: "Context | None") -> SkillRegistry | None:
        if isinstance(self.config.skills, SkillRegistry):
            return self.config.skills
        if self.config.skills is SKILLS_DEFAULT and context and context.skill_registry:
            return context.skill_registry
        return None

    def _initial_human_input_tool(self) -> Tool | None:
        if not self.config.human_input:
            return None
        try:
            return get_elicitation_tool()
        except Exception:
            return None

    @staticmethod
    def _register_mcp_elicitation_adapter() -> None:
        try:

            async def _mcp_elicitation_adapter(
                request_payload: dict,
                agent_name: str | None = None,
                server_name: str | None = None,
                server_info: dict | None = None,
            ) -> str:
                from fast_agent.human_input.elicitation_handler import elicitation_input_callback
                from fast_agent.human_input.types import HumanInputRequest

                req = HumanInputRequest(**request_payload)
                resp = await elicitation_input_callback(
                    request=req,
                    agent_name=agent_name,
                    server_name=server_name,
                    server_info=server_info,
                )
                return resp.response if isinstance(resp.response, str) else str(resp.response)

            set_elicitation_input_callback(_mcp_elicitation_adapter)
        except Exception:
            # If UI handler import fails, leave callback unset; tool will error with a clear message
            pass

    async def __aenter__(self):
        """Initialize the agent and its MCP aggregator."""
        self._ptc.runtime()
        await self._aggregator.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Clean up the agent and its MCP aggregator."""
        await self._close_transient_artifact_store()
        await self._shell.close()
        await self._ptc.close()
        await self._aggregator.__aexit__(exc_type, exc_val, exc_tb)

    async def initialize(self) -> None:
        """
        Initialize the agent and connect to the MCP servers.
        NOTE: This method is called automatically when the agent is used as an async context manager.
        """
        await self.__aenter__()

        # Apply template substitution to the instruction with server instructions
        await self._apply_instruction_templates()

        await super().initialize()

    async def shutdown(self) -> None:
        """
        Shutdown the agent and close all MCP server connections.
        NOTE: This method is called automatically when the agent is used as an async context manager.
        """
        if self._shutdown_complete:
            return
        await self._run_lifecycle_hook("on_shutdown")
        await self._close_transient_artifact_store()
        await self._shell.close()
        await self._ptc.close()
        await self._aggregator.close()
        await self._finalize_shutdown(run_hook=False)

    def enable_shell(
        self, working_directory: Path | None = None, *, access_mode: str = "direct"
    ) -> None:
        """
        Enable shell runtime on this agent after creation.

        This allows adding shell access to agents loaded from cards or created dynamically.

        Args:
            working_directory: Optional custom working directory for shell commands.
                              If not specified, uses the current working directory.
            access_mode: Label shown in the shell notice describing how access was granted.
        """
        if not self._shell.shell_runtime_enabled and self._external_runtime is not None:
            return
        self._shell.enable_shell(
            working_directory,
            access_mode=access_mode,
            external_runtime=self._external_runtime,
            canonical_ptc=self._ptc.canonical,
            llm=self._llm,
        )
        self._sync_runtime_tools()

    @property
    def background_wake(self) -> BackgroundWake:
        """Unified background wake coordinator across MCP Events and MCP Tasks."""
        return self._aggregator.background_wake

    async def reset_events(self) -> None:
        """Reset session-scoped event subscriptions, inbox, wake budget, and toolbar notices."""
        await self._aggregator.reset_events()

    async def get_server_status(self) -> dict[str, ServerStatus]:
        """Expose server status details for UI and diagnostics consumers."""
        return await self._get_server_status(initialize=True)

    async def get_local_server_status(self) -> dict[str, ServerStatus]:
        """Inspect full local diagnostics without connecting to or reloading servers."""
        return await self._get_server_status(initialize=False)

    async def _get_server_status(self, *, initialize: bool) -> dict[str, ServerStatus]:
        if not self._aggregator:
            return {}
        status_map = await self._aggregator.collect_server_status(initialize=initialize)

        mcp = self._context.config.mcp if self._context and self._context.config else None
        server_settings_by_name = mcp.servers if mcp else {}
        auto_sampling = mcp.client.auto_sampling if mcp else True

        for server_name in self._aggregator.provider_server_keys:
            if server_name in status_map:
                continue
            server_cfg = server_settings_by_name.get(server_name)
            if server_cfg is None:
                continue

            roots = server_cfg.roots
            elicitation = server_cfg.elicitation
            sampling_cfg = server_cfg.sampling
            status_map[server_name] = ServerStatus(
                server_name=server_name,
                transport=server_cfg.transport,
                is_connected=True,
                instructions_enabled=server_cfg.include_instructions,
                roots_configured=bool(roots),
                roots_count=len(roots) if roots else 0,
                elicitation_mode=elicitation.mode if elicitation else None,
                sampling_mode=(
                    "configured"
                    if sampling_cfg is not None
                    else ("auto" if auto_sampling else "off")
                ),
            )

        return visible_server_status(status_map, self.mcp_server_inventory())

    def mcp_server_inventory(self) -> ServerInventory:
        return self._aggregator.mcp_server_inventory()

    async def attach_mcp_server(
        self,
        *,
        server_name: str,
        server_config: MCPServerSettings | None = None,
        options: MCPAttachOptions | None = None,
    ) -> MCPAttachResult:
        resolved_server_config = server_config
        if (
            resolved_server_config is None
            and self._context
            and self._context.config
            and self._context.config.mcp
        ):
            resolved_server_config = self._context.config.mcp.servers.get(server_name)
        if resolved_server_config is not None and resolved_server_config.management == "provider":
            raise AgentConfigError(
                f"Provider-managed MCP server '{server_name}' cannot be attached locally."
            )
        return await self._aggregator.attach_server(
            server_name=server_name,
            server_config=server_config,
            options=options,
        )

    async def detach_mcp_server(self, server_name: str) -> MCPDetachResult:
        return await self._aggregator.detach_server(server_name)

    def list_attached_mcp_servers(self) -> list[str]:
        return self._aggregator.list_attached_servers()

    def list_attached_mcp_server_configs(self) -> dict[str, MCPServerSettings]:
        return self._aggregator.attached_server_configs()

    async def list_servers(self) -> list[str]:
        keys = (*self._aggregator.server_names, *self._aggregator.provider_server_keys)
        return unique_preserving_order(self._aggregator.server_display_name(key) for key in keys)

    @property
    def aggregator(self) -> MCPAggregator:
        """Expose the MCP aggregator for UI integrations."""
        return self._aggregator

    @property
    def instruction_template(self) -> str:
        """The original instruction template with placeholders."""
        return self._instruction_template or ""

    def set_instruction_template(self, instruction: str) -> None:
        """Replace this instance's source instruction template."""
        self._instruction_template = instruction

    @property
    def subagent_directive_found(self) -> bool:
        return self._subagent_directive_found

    def process_rendered_instruction(self, instruction: str) -> str:
        """Resolve subagent directives and append guidance for enabled runtime tools."""
        directive = resolve_subagent_directive(instruction)
        self._subagent_directive_found |= directive.found
        instruction = (
            directive.subagent_instruction if self.config.subagent_child else directive.instruction
        )
        # Subagent installation can process an already-rendered instruction again.
        return self._ptc.with_batching_instruction(instruction)

    def _clone_config(self) -> AgentConfig:
        config = super()._clone_config()
        config.instruction = self.instruction_template
        # Detached agents share the parent's terminal, not its right to manage children.
        config.herdr = False
        return config

    def _clone_constructor_kwargs(self) -> dict[str, Any]:
        kwargs = super()._clone_constructor_kwargs()
        kwargs["shell_environment"] = self._shell.shell_environment
        return kwargs

    def _temporary_artifact_environment(self) -> EnvironmentTemporaryArtifacts | None:
        return self._shell.temporary_artifact_environment(external_runtime=self._external_runtime)

    async def _configure_cloned_instance(self, clone: "LlmDecorator") -> None:
        await super()._configure_cloned_instance(clone)
        mcp_clone = cast("McpAgent", clone)
        # Tool invocations can share names and context, but not search references.
        mcp_clone._codex_web_search.detached = True
        if (cwd := self._shell.session_working_directory) is not None:
            mcp_clone.bind_session_working_directory(cwd)
            mcp_clone.aggregator.set_permission_handler(self.aggregator.permission_handler)
            # Inherit the parent's actual delegation choices, not just client capabilities.
            # Let the clone build its own local fallback rather than sharing the parent's.
            if self._external_runtime is not None:
                mcp_clone.set_external_runtime(self._external_runtime)
            acp = self._context.acp if self._context else None
            if acp and acp.filesystem_runtime and self.uses_local_execution_environment:
                mcp_clone.set_filesystem_runtime(acp.filesystem_runtime)
        # Never replay a display alias as a registry key, or automatically retry
        # a server that already failed during the clone's own initialization.
        existing = {s.key for s in mcp_clone.mcp_server_inventory().reconnectable}
        for key in self._aggregator.attached_server_keys:
            if key not in existing:
                await mcp_clone.attach_mcp_server(server_name=key)
        if self._discovery_tools_override is not None:
            mcp_clone.set_discovery_tools_enabled(self._discovery_tools_override)
        mcp_clone.set_plugin_tools(
            self._active_plugin_tool_specs(),
            config=self._active_plugin_config(),
        )

    @property
    def instruction_context(self) -> dict[str, str]:
        """Context values for instruction template resolution."""
        return self._instruction_context

    @property
    def skill_manifests(self) -> list[SkillManifest]:
        """List of skill manifests configured for this agent."""
        return self._skill_manifests

    def _consume_pending_media_attachments(self) -> list[ContentBlock]:
        return self._shell.consume_pending_media_attachments()

    @property
    def has_filesystem_read_text_file_tool(self) -> bool:
        """Whether the active filesystem runtime currently exposes read_text_file."""
        return self._shell.has_filesystem_read_text_file_tool

    @property
    def file_read_access(self) -> FileReadAccess:
        """How the model reads files: sandbox ``open()`` under canonical PTC, else the tool."""
        return (
            self._ptc.sandbox_file_reads(shell_runtime_enabled=self._shell.shell_runtime_enabled)
            or TOOL_FILE_READS
        )

    @property
    def skill_read_access(self) -> FileReadAccess:
        """How the model loads skills; ``read_skill`` is the fallback without a file reader."""
        if (
            sandbox := self._ptc.sandbox_file_reads(
                shell_runtime_enabled=self._shell.shell_runtime_enabled
            )
        ) is not None:
            return sandbox
        return (
            TOOL_FILE_READS if self.has_filesystem_read_text_file_tool else SKILL_READER_FILE_READS
        )

    @property
    def initialized(self) -> bool:
        """Check if both the agent and aggregator are initialized."""
        return self._initialized and self._aggregator.initialized

    @initialized.setter
    def initialized(self, value: bool) -> None:
        """Set the initialized state of both agent and aggregator."""
        self._initialized = value
        self._aggregator.initialized = value

    async def _apply_instruction_templates(self) -> None:
        """
        Apply template substitution to the instruction, including server instructions.
        This is called during initialization after servers are connected.
        """
        from fast_agent.core.instruction_refresh import (
            build_instruction,
            format_agent_skills,
            resolve_instruction_skill_manifests,
        )

        if not self._instruction_template:
            self.set_instruction(self.process_rendered_instruction(""))
            return

        # Build the instruction using the central helper
        new_instruction = await build_instruction(
            self._instruction_template,
            aggregator=self._aggregator,
            tool_filters=self.config.tools,
            skill_manifests=resolve_instruction_skill_manifests(self, self._skill_manifests),
            skill_read_access=self.skill_read_access,
            context={**self._instruction_context, "ptcInstructions": self.ptc_instructions},
            source=self._name,
            include_tool_names=not self.ptc_search_enabled,
        )
        new_instruction = self.process_rendered_instruction(new_instruction)
        self.set_instruction(new_instruction)

        # Warn when skills are configured but not surfaced in the final instruction.
        # This check must use the rendered instruction to account for internal
        # internal templates may include {{agentSkills}}.
        if self._skill_manifests and "{{agentSkills}}" not in self._instruction_template:
            formatted_skills = format_agent_skills(
                self._skill_manifests,
                self.skill_read_access,
            )
            if formatted_skills and formatted_skills not in new_instruction:
                warning_message = f"[dim]Agent '{self._name}' skills are configured but no {{{{agentSkills}}}} in system prompt.[/dim]"
                self._record_warning(warning_message)

        self.logger.debug(f"Applied instruction templates for agent {self._name}")

    def set_skill_manifests(self, manifests: Sequence[SkillManifest]) -> None:
        self._update_skill_data(manifests)
        if self._skill_manifests and self._shell.needs_skills_activation(
            external_runtime=self._external_runtime
        ):
            self._shell.ensure_for_skills(
                external_runtime=self._external_runtime,
                canonical_ptc=self._ptc.canonical,
                llm=self._llm,
            )
            self._sync_runtime_tools()

    def _update_skill_data(self, manifests: Sequence[SkillManifest]) -> None:
        self._skill_manifests = list(manifests)
        self._skill_map = {manifest.name: manifest for manifest in self._skill_manifests}
        self._skill_reader = SkillReader(self._skill_manifests, self.logger) if manifests else None

    def _validate_llm_attachment(
        self, llm: FastAgentLLMProtocol, *, for_new_session: bool = False
    ) -> None:
        super()._validate_llm_attachment(llm, for_new_session=for_new_session)
        self._resolve_image_gen_for_llm(llm)
        self._ptc.decide(llm, for_new_session=for_new_session)
        if self._provider_managed_mcp_state.has_servers():
            if (
                self._provider_managed_mcp_state.has_connectors()
                and llm.provider != Provider.RESPONSES
            ):
                raise AgentConfigError(
                    "Provider-managed connectors are only supported for the OpenAI Responses provider."
                )
            if llm.provider not in {Provider.ANTHROPIC, Provider.RESPONSES}:
                raise AgentConfigError(
                    "Provider-managed MCP is only supported for Anthropic Messages "
                    "and the OpenAI Responses provider."
                )
        self._shell.validate_llm_poll_period(llm)

    def _on_llm_attached(self, llm: FastAgentLLMProtocol) -> None:
        super()._on_llm_attached(llm)

        if self._provider_managed_mcp_state.has_servers():
            llm.set_provider_managed_mcp_state(self._provider_managed_mcp_state)

        self._ptc.on_llm_attached(llm)
        self._configure_image_gen_runtime(llm)

    def _current_llm_supports_vision(self) -> bool:
        if self._llm is None or self._llm.model_info is None:
            return True
        return self._llm.model_info.supports_vision

    def _resolve_image_gen_for_llm(
        self, llm: FastAgentLLMProtocol | None
    ) -> ResolvedImageGenModel | None:
        image_gen_cfg = self.config.image_gen
        if not image_gen_cfg or not self.image_gen_supported:
            return None
        if self._shell.shell_environment is not None:
            from fast_agent.tools.local_shell_executor import LocalEnvironment

            if not isinstance(self._shell.shell_environment, LocalEnvironment):
                raise AgentConfigError(
                    "Built-in image generation is only supported in local environments."
                )
        spec = image_gen_cfg if isinstance(image_gen_cfg, str) else None
        settings = self._context.config if self._context is not None else None
        return resolve_image_gen_model(
            spec,
            settings=settings,
            main_provider=llm.provider if llm is not None else None,
        )

    def _configure_image_gen_runtime(self, llm: FastAgentLLMProtocol | None) -> None:
        resolved = self._resolve_image_gen_for_llm(llm)
        if resolved is None:
            self._image_gen_runtime = None
            return
        settings = self._context.config if self._context is not None else None
        self._image_gen_runtime = ImageGenRuntime(
            resolved,
            settings=settings,
            working_dir=self._image_gen_working_dir,
            supports_vision=self._current_llm_supports_vision,
            agent_name=self.name,
        )
        self.logger.info(f"Image generation: {resolved.spec}")

    def _image_gen_working_dir(self) -> Path:
        if self._shell.shell_environment is not None:
            from fast_agent.tools.local_shell_executor import LocalEnvironment

            if isinstance(self._shell.shell_environment, LocalEnvironment):
                return self._shell.shell_environment.working_directory()
        if (
            self._context is not None
            and self._context.acp is not None
            and self._context.acp.session_cwd
        ):
            return Path(self._context.acp.session_cwd).expanduser().resolve()
        return (self.config.cwd or Path.cwd()).resolve()

    @property
    def image_gen_model(self) -> str | None:
        return (
            self._image_gen_runtime.resolved.spec if self._image_gen_runtime is not None else None
        )

    @property
    def image_gen_supported(self) -> bool:
        """Whether this agent can offer the built-in image tools at all."""
        return not (self.config.tool_only or self.config.subagent_child)

    @property
    def image_gen_override(self) -> str | None:
        """The image generation setting chosen at runtime: a model spec, ``off``, or ``None``."""
        return self._image_gen_override

    def image_gen_model_options(self) -> list[ImageGenModelOption]:
        """``auto`` and the known image models with their availability for this agent.

        May refresh stored OAuth tokens; UI callers should run it off the event loop.
        """
        return image_gen_model_options(
            settings=self._context.config if self._context is not None else None,
            main_provider=self._llm.provider if self._llm is not None else None,
        )

    def set_image_gen(self, spec: str | None) -> ResolvedImageGenModel | None:
        """Enable image generation with ``spec`` (``auto`` or a model spec), or disable it with ``None``.

        The model is resolved and its credentials checked before anything changes, so a failure
        (``ProviderKeyError``, ``ValueError``, ``AgentConfigError``) leaves the current setting.
        An automatic choice is pinned to the model it resolves to now, so a later model switch
        does not move image generation to another backend.
        """
        if spec is None:
            self.config.image_gen = False
            self._image_gen_runtime = None
            self._image_gen_override = "off"
            return None
        if not self.image_gen_supported:
            raise AgentConfigError(f"Image generation is not available for agent '{self.name}'.")
        requested = spec.strip()
        previous = self.config.image_gen
        self.config.image_gen = True if requested in {"", IMAGE_GEN_AUTO_SPEC} else requested
        try:
            resolved = self._resolve_image_gen_for_llm(self._llm)
        except BaseException:
            self.config.image_gen = previous
            raise
        assert resolved is not None
        if self.config.image_gen is True:
            self.config.image_gen = resolved.spec
        self._configure_image_gen_runtime(self._llm)
        self._image_gen_override = str(self.config.image_gen)
        return resolved

    def _model_tool_output_byte_limit(
        self,
        llm: FastAgentLLMProtocol | None = None,
    ) -> int:
        return self._shell.model_tool_output_byte_limit(llm or self._llm)

    def _current_shell_session_id(self) -> str | None:
        return self._shell.current_shell_session_id()

    @property
    def shell_runtime_enabled(self) -> bool:
        return self._shell.shell_runtime_enabled

    @property
    def shell_access_modes(self) -> tuple[str, ...]:
        return self._shell.shell_access_modes

    @property
    def shell_runtime(self) -> ShellRuntime | None:
        return self._shell.shell_runtime

    @property
    def _shell_environment(self) -> ShellEnvironment | None:
        return self._shell.shell_environment

    @property
    def _shell_runtime(self) -> ShellRuntime | None:
        return self._shell.shell_runtime

    @_shell_runtime.setter
    def _shell_runtime(self, runtime: ShellRuntime | None) -> None:
        self._shell.shell_runtime = runtime

    @property
    def _shell_runtime_enabled(self) -> bool:
        return self._shell.shell_runtime_enabled

    @_shell_runtime_enabled.setter
    def _shell_runtime_enabled(self, enabled: bool) -> None:
        self._shell.shell_runtime_enabled = enabled

    @property
    def _filesystem_runtime(self) -> FilesystemRuntime | None:
        return self._shell.filesystem_runtime

    @_filesystem_runtime.setter
    def _filesystem_runtime(self, runtime: FilesystemRuntime | None) -> None:
        self._shell.filesystem_runtime = runtime

    def _record_warning(self, message: str) -> None:
        if message in self._warning_messages_seen:
            return
        self._warning_messages_seen.add(message)
        self._warnings.append(message)
        self.logger.warning(message)

    @property
    def warnings(self) -> list[str]:
        return list(self._warnings)

    def set_instruction_context(self, context: dict[str, str]) -> None:
        """
        Set session-level context variables for instruction template resolution.

        This should be called when an ACP session is established to provide
        variables like {{env}}, {{workspaceRoot}} etc. that are resolved per-session.

        Args:
            context: Dict mapping placeholder names to values (e.g., {"env": "...", "workspaceRoot": "/path"})
        """
        self._instruction_context.update(context)
        self.logger.debug(f"Set instruction context for agent {self._name}: {list(context.keys())}")

    def _matches_pattern(self, name: str, pattern: str) -> bool:
        """
        Check if a name matches a pattern for a specific server.

        Args:
            name: The name to match (could be tool name, resource URI, or prompt name)
            pattern: The pattern to match against (e.g., "add", "math*", "resource://math/*")

        Returns:
            True if the name matches the pattern
        """

        # For resources and prompts, match directly against the pattern
        return fnmatch.fnmatch(name, pattern)

    def _filter_namespaced_tools(self, tools: Sequence[Tool] | None) -> list[Tool]:
        """
        Apply configuration-based filtering to a collection of tools.
        """
        if not tools:
            return []

        return [
            tool
            for tool in tools
            if is_namespaced_name(tool.name) and self._tool_matches_filter(tool.name)
        ]

    def _filter_server_collections(
        self,
        items_by_server: Mapping[str, Sequence[ItemT]],
        filters: Mapping[str, Sequence[str]] | None,
        value_getter: Callable[[ItemT], str],
    ) -> dict[str, list[ItemT]]:
        """
        Apply server-specific filters to a mapping of collections.
        """
        if not items_by_server:
            return {}

        if not filters:
            return {server: list(items) for server, items in items_by_server.items()}

        filtered: dict[str, list[ItemT]] = {}
        for server, items in items_by_server.items():
            patterns = filters.get(server)
            if patterns is None:
                filtered[server] = list(items)
                continue

            matches = [
                item
                for item in items
                if any(self._matches_pattern(value_getter(item), pattern) for pattern in patterns)
            ]
            if matches:
                filtered[server] = matches

        return filtered

    def _filter_server_tools(self, tools: list[Tool] | None, namespace: str) -> list[Tool]:
        """
        Filter items for a Server (not namespaced)
        """
        if not tools:
            return []

        filters = self.config.tools
        if not filters:
            return list(tools)

        if namespace not in filters:
            return list(tools)

        filtered = self._filter_server_collections(
            {namespace: tools}, filters, lambda tool: tool.name
        )
        return filtered.get(namespace, [])

    async def _get_filtered_mcp_tools(self) -> list[Tool]:
        """
        Get the list of tools available to this agent, applying configured filters.

        Returns:
            List of Tool objects
        """
        aggregator_result = await self._aggregator.list_tools()
        return self._filter_namespaced_tools(aggregator_result.tools)

    def _tool_matches_filter(self, packed_name: str) -> bool:
        """
        Check if a tool name matches the agent's tool configuration.

        Args:
            tool_name: The name of the tool to check (namespaced)
        """
        return matches_server_filter(
            self.config.tools, get_server_name(packed_name), get_resource_name(packed_name)
        )

    @property
    def uses_local_execution_environment(self) -> bool:
        return self._shell.shell_targets_host(external_runtime=None)

    def bind_session_working_directory(self, cwd: Path) -> None:
        self._shell.bind_session_working_directory(cwd)

    def set_external_runtime(self, runtime: ExternalRuntime | None) -> None:
        """
        Set an external runtime (e.g., ACPTerminalRuntime) to replace ShellRuntime.

        This allows ACP mode to inject terminal support that uses the client's
        terminal capabilities instead of local process execution.

        Args:
            runtime: Runtime instance with tool and execute() method
        """
        self._external_runtime = runtime
        self.logger.info(
            f"External runtime injected: {type(runtime).__name__}",
            runtime_type=type(runtime).__name__,
        )
        self._ptc.environment_bound()
        self._sync_runtime_tools()

    def set_filesystem_runtime(self, runtime: FilesystemRuntime) -> None:
        """
        Set a filesystem runtime (e.g., ACPFilesystemRuntime) to add filesystem tools.

        This allows ACP mode to inject filesystem support that uses the client's
        filesystem capabilities for reading and writing files while preserving
        local shell edit tools when shell mode is enabled.

        Args:
            runtime: Runtime instance with tools property and read_text_file/write_text_file methods
        """
        self._shell.set_filesystem_runtime(runtime)
        self._ptc.environment_bound()

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
        *,
        request_params: RequestParams | None = None,
    ) -> CallToolResult:
        """
        Call a tool by name with the given arguments.

        Args:
            name: Name of the tool to call
            arguments: Arguments to pass to the tool
            tool_use_id: LLM's tool use ID (for matching with stream events)

        Returns:
            Result of the tool call
        """
        ptc_runtime = self._ptc.runtime()
        if ptc_runtime is not None and name == ptc_runtime.tool_name:
            invocation_start = self._planned_tool_start.get()
            return await self._ptc.call_tool(
                ptc_runtime,
                arguments or {},
                tool_use_id,
                request_params=request_params,
                parent_call_started_at=(
                    invocation_start[1]
                    if invocation_start is not None and invocation_start[0] == tool_use_id
                    else None
                ),
            )
        return await self._dispatch_tool_call(
            name, arguments, tool_use_id, request_params=request_params
        )

    async def _dispatch_tool_call(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
        *,
        request_params: RequestParams | None = None,
    ) -> CallToolResult:
        tool_use_id = correlate_tool_use_id(tool_use_id, self._aggregator.permission_handler)
        if (route := self._ptc.alias_route(name)) is not None:
            return await self._call_tool_route(
                name,
                route,
                arguments,
                tool_use_id,
                request_params=request_params,
            )
        return await self._call_unrouted_tool(
            name, arguments, tool_use_id, request_params=request_params
        )

    async def _call_tool_route(
        self,
        name: str,
        route: ToolRoute,
        arguments: dict[str, Any] | None,
        tool_use_id: str | None,
        request_params: RequestParams | None = None,
    ) -> CallToolResult:
        """Call exactly the tool ``route`` names; never a tool of the other origin."""
        if route.origin == "builtin":
            result = await self._call_local_tool(
                route.name, arguments, tool_use_id, request_params=request_params, builtin_only=True
            )
            if result is not None:
                return result
        elif route.origin == "local":
            with self._codex_web_search.turn(request_params):
                self._codex_web_search.sync()
                tool = self._ptc.local_function(route.name)
                if tool is not None:
                    return await self._call_local_function(
                        tool, arguments, tool_use_id, request_params
                    )
        elif route.destination is not None and self._mcp_tool_listed(route):
            return await self._aggregator.call_tool(
                route.name,
                arguments,
                tool_use_id,
                request_tool_handler=(
                    request_params.tool_execution_handler if request_params else None
                ),
                destination=route.destination,
            )
        return CallToolResult(
            content=[TextContent(type="text", text=unavailable_tool_message(name))],
            is_error=True,
        )

    def _mcp_tool_listed(self, route: ToolRoute) -> bool:
        """Whether the agent's MCP tools still list ``route``'s exact destination."""
        tool = self._aggregator.tool_catalog().namespaced_tool(route.name)
        return (
            tool is not None
            and tool.destination == route.destination
            and self._tool_matches_filter(route.name)
        )

    async def _call_unrouted_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None,
        tool_use_id: str | None,
        request_params: RequestParams | None = None,
    ) -> CallToolResult:
        """Call ``name`` as a local tool, or else through the MCP router."""
        with self._codex_web_search.turn(request_params):
            self._codex_web_search.sync()
            local_result = await self._call_local_tool(
                name,
                arguments,
                tool_use_id,
                request_params=request_params,
            )
        if local_result is not None:
            return local_result

        request_tool_handler = None
        if request_params and request_params.tool_execution_handler:
            request_tool_handler = request_params.tool_execution_handler
        return await self._aggregator.call_tool(
            name,
            arguments,
            tool_use_id,
            request_tool_handler=request_tool_handler,
        )

    @property
    def ptc_enabled(self) -> bool:
        """Whether this session uses programmatic tool calling."""
        return self._ptc.enabled

    def restore_ptc(self, enabled: bool) -> None:
        """Start restoring this session, even if it falls back to direct tools."""
        # Runtime-only hydration need not replace the transcript. Don't carry
        # values or callable definitions across sessions, even in a dormant runtime.
        self._ptc.reset_conversation()
        self._ptc.restore(enabled)

    async def clear_session_ptc(self, *, refresh_instruction: bool) -> None:
        """Drop the previous session's PTC state when starting a new conversation."""
        self._ptc.reset_conversation()
        if not self._ptc.clear_session_override():
            return
        if refresh_instruction:
            from fast_agent.core.instruction_utils import apply_instruction_context

            await apply_instruction_context([self], self.instruction_context)

    @property
    def ptc_mention_names(self) -> frozenset[str] | None:
        """Names ``^tool:`` mentions resolve, from the latest catalogue (see ``ToolMentionNamesProvider``)."""
        return self._ptc.mention_names

    @property
    def ptc_instructions(self) -> str:
        """Resolve {{ptcInstructions}} against the current session's PTC policy."""
        return self._ptc.batching_instruction

    @property
    def ptc_session_helpers_enabled(self) -> bool:
        """Whether @persist is available for the current model and session."""
        runtime = self._ptc.runtime()
        return runtime is not None and runtime.session_helpers

    @property
    def ptc_search_enabled(self) -> bool:
        """Whether PTC may defer function definitions behind ``search_tools``.

        Server instructions then omit per-server tool lists, so the system prompt neither
        lists deferred functions nor changes when servers' tools change.
        """
        return self._ptc.search_enabled

    def _ptc_environment_supported(self) -> bool:
        """Do not route another environment's paths into the local PTC pass-through."""
        return self._shell.supports_local_posix_ptc(external_runtime=self._external_runtime)

    @property
    def ptc_bindings(self) -> PtcBindings:
        """Saved Python and listed names mapped to their original destinations."""
        return self._ptc.bindings

    async def restore_ptc_bindings(self, bindings: PtcBindings) -> frozenset[str]:
        """Apply the saved assignments and return unresolved Python names."""
        return await self._ptc.restore_bindings(
            bindings,
            reconcile_tools=lambda: self._list_tools(discover_mcp=False),
        )

    @property
    def ptc_store(self) -> SandboxStore | None:
        """Values PTC code kept with ``store()``; sessions save and restore them."""
        return self._ptc.store

    def _resolve_namespaced_mcp_tool_name(self, name: str) -> str | None:
        tool = self._aggregator.tool_catalog().resolve_tool(name)
        return tool.namespaced_tool_name if tool is not None else None

    def _model_call_blocked(self, name: str) -> bool:
        """Check the final MCP destination without restricting trusted host calls."""
        if self._handles_tool_locally(name) or self._ptc.has_alias(name):
            return False
        tool = self._aggregator.tool_catalog().resolve_tool(name)
        return tool is not None and not self._tool_matches_filter(tool.namespaced_tool_name)

    def _unavailable_tool_hint(self, name: str) -> str | None:
        return self._ptc.unavailable_tool_hint(
            name,
            handles_locally=self._handles_tool_locally(name),
            resolve_namespaced_mcp_name=self._resolve_namespaced_mcp_tool_name,
        )

    @staticmethod
    def _filesystem_permission_source(runtime: FilesystemRuntime) -> str:
        """Keep remembered environment approvals separate from host access."""
        from fast_agent.tools.environment_filesystem_runtime import EnvironmentFilesystemRuntime
        from fast_agent.tools.local_shell_executor import LocalEnvironment

        if (
            isinstance(runtime, EnvironmentFilesystemRuntime)
            and type(runtime.filesystem) is LocalEnvironment
        ):
            return "local_filesystem"
        return runtime.metadata().get("type") or "local_filesystem"

    async def _local_permission_denial(
        self,
        name: str,
        source: str,
        arguments: dict[str, Any] | None,
        tool_use_id: str | None,
        request_params: RequestParams | None,
        *,
        runtime: ExternalRuntime | FilesystemRuntime | None = None,
    ) -> CallToolResult | None:
        """Gate a built-in tool unless its runtime already checks this handler."""
        if getattr(runtime, "permission_handler", None) is self._aggregator.permission_handler:
            return None
        return await self._aggregator.tool_permission_error_result(
            local_tool_name=name,
            server_name=source,
            namespaced_tool_name=create_namespaced_name(source, name),
            arguments=arguments,
            tool_use_id=tool_use_id,
            active_tool_handler=self.tool_handler_for(request_params)
            or self._aggregator.tool_execution_handler,
        )

    async def _call_local_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
        *,
        request_params: RequestParams | None = None,
        builtin_only: bool = False,
    ) -> CallToolResult | None:
        external_runtime = self._external_runtime
        if external_runtime is not None and name == external_runtime.tool.name:
            denial = await self._local_permission_denial(
                name,
                ACP_TERMINAL_TOOL_SOURCE,
                arguments,
                tool_use_id,
                request_params,
                runtime=external_runtime,
            )
            if denial is not None:
                return denial
            return await external_runtime.execute(arguments or {}, tool_use_id)

        filesystem_runtime = self._shell.filesystem_runtime
        if filesystem_runtime and self._shell.is_filesystem_runtime_tool(name):
            target = (
                filesystem_runtime.runtime_for_tool(name)
                if isinstance(filesystem_runtime, CompositeFilesystemRuntime)
                else filesystem_runtime
            )
            if target is None:
                return unsupported_filesystem_tool_result(name)
            try:
                arguments, permission_arguments = self._shell.filesystem_call_arguments(
                    target, name, arguments
                )
            except (OSError, RuntimeError, ValueError) as exc:
                return text_result(f"Error resolving file path: {exc}", is_error=True)
            source = self._filesystem_permission_source(target)
            denial = await self._local_permission_denial(
                name, source, permission_arguments, tool_use_id, request_params, runtime=target
            )
            if denial is not None:
                return denial
            return await target.call_tool(
                name,
                arguments,
                tool_use_id,
                request_params=request_params,
            )

        if self._skill_reader and name == READ_SKILL_TOOL_NAME:
            if builtin_only and self._skill_reader_fallback_tool() is None:
                return None
            return await self._skill_reader.execute(arguments)

        shell_runtime = self._shell.shell_runtime
        if shell_runtime and shell_runtime.owns_tool(name):
            source = (
                "local_shell"
                if self._shell.shell_targets_host(external_runtime=None)
                else "environment_shell"
            )
            permission_arguments = arguments
            if self._shell.session_working_directory is not None:
                try:
                    permission_arguments = shell_runtime.permission_arguments(
                        name, arguments, tool_use_id
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    return text_result(f"Error resolving shell cwd: {exc}", is_error=True)
            denial = await self._local_permission_denial(
                name, source, permission_arguments, tool_use_id, request_params
            )
            if denial is not None:
                return denial
            acp_context = self._context.acp if self._context else None
            tool_handler = acp_context.progress_manager if acp_context else None
            tool_call_id = (
                await notify_tool_start(
                    tool_handler, name, source, permission_arguments, tool_use_id
                )
                if tool_handler is not None
                else None
            )
            try:
                result = await shell_runtime.call_tool(
                    name,
                    arguments,
                    tool_use_id,
                    show_tool_call_id=self._show_shell_tool_call_id,
                    defer_display_to_tool_result=self._defer_shell_display_to_tool_result,
                )
            except (Exception, asyncio.CancelledError) as exc:
                if tool_handler is not None and tool_call_id is not None:
                    await tool_handler.on_tool_complete(
                        tool_call_id, False, error=str(exc) or "Shell execution cancelled"
                    )
                raise

            if tool_handler is not None and tool_call_id is not None:
                await tool_handler.on_tool_complete(
                    tool_call_id, not result.is_error, content=result.content
                )
            return result

        image_gen_runtime = self._image_gen_runtime
        if image_gen_runtime and image_gen_runtime.owns_tool(name):
            denial = await self._local_permission_denial(
                name, "local_image_gen", arguments, tool_use_id, request_params
            )
            if denial is not None:
                return denial
            return await image_gen_runtime.call_tool(
                name,
                arguments,
                tool_use_id=tool_use_id,
                tool_handler=self.tool_handler_for(request_params),
            )

        for runtime in self._extension_tool_runtimes():
            if runtime.owns_tool(name) and (builtin_only or name not in self._execution_tools):
                return await runtime.call_tool(name, arguments)

        if name == HUMAN_INPUT_TOOL_NAME:
            if builtin_only and self._human_input_runtime_tool() is None:
                return None
            return await self._call_human_input_tool(arguments)

        tool = self._execution_tools.get(name)
        if tool is not None and (not builtin_only or is_builtin_function_metadata(tool.meta)):
            return await self._call_local_function(tool, arguments, tool_use_id, request_params)
        return None

    async def _call_local_function(
        self,
        tool: FunctionTool,
        arguments: dict[str, Any] | None,
        tool_use_id: str | None,
        request_params: RequestParams | None,
    ) -> CallToolResult:
        """Check the selected function once, whether called directly or through a PTC route."""
        name = tool.name
        if tool is self._codex_web_search.tool:
            denial = await self._codex_web_search.permission_error(name, arguments, tool_use_id)
        else:
            denial = await self._local_permission_denial(
                name, "local", arguments, tool_use_id, request_params
            )
        if denial is not None:
            return denial
        # An approval belongs to this function, not a replacement registered while waiting.
        if self._execution_tools.get(name) is not tool:
            return CallToolResult(
                content=[TextContent(type="text", text=unavailable_tool_message(name))],
                is_error=True,
            )
        return await super().call_tool(name, arguments, tool_use_id, request_params=request_params)

    async def _call_human_input_tool(
        self, arguments: dict[str, Any] | None = None
    ) -> CallToolResult:
        """
        Handle human input via an elicitation form.

        Expected inputs:
        - Either an object with optional 'message' and a 'schema' JSON Schema (object), or
        - The JSON Schema (object) itself as the arguments.

        Constraints:
        - No more than 7 top-level properties are allowed in the schema.
        """
        try:
            # Run via shared tool runner
            resp_text = await run_elicitation_form(arguments or {}, agent_name=self._name)
            if resp_text == "__DECLINED__":
                return CallToolResult(
                    is_error=False,
                    content=[TextContent(type="text", text="The Human declined the input request")],
                )
            if resp_text in ("__CANCELLED__", "__DISABLE_SERVER__"):
                return CallToolResult(
                    is_error=False,
                    content=[
                        TextContent(type="text", text="The Human cancelled the input request")
                    ],
                )
            # Success path: return the (JSON) response as-is
            return CallToolResult(
                is_error=False,
                content=[TextContent(type="text", text=resp_text)],
            )

        except PromptExitError:
            raise
        except asyncio.TimeoutError as e:
            return CallToolResult(
                is_error=True,
                content=[
                    TextContent(
                        type="text",
                        text=f"Error: Human input request timed out: {e!s}",
                    )
                ],
            )
        except Exception as e:
            self.logger.error("Error in _call_human_input_tool", exc_info=True)
            return CallToolResult(
                is_error=True,
                content=[TextContent(type="text", text=f"Error requesting human input: {e!s}")],
            )

    async def get_prompt(
        self,
        prompt_name: str,
        arguments: dict[str, str] | None = None,
        namespace: str | None = None,
        server_name: str | None = None,
    ) -> GetPromptResult:
        """
        Get a prompt from a server.

        Args:
            prompt_name: Name of the prompt, optionally namespaced
            arguments: Optional dictionary of arguments to pass to the prompt template
            namespace: Optional namespace (server) to get the prompt from

        Returns:
            GetPromptResult containing the prompt information
        """
        target = namespace if namespace is not None else server_name
        return await self._aggregator.get_prompt(prompt_name, arguments, target)

    async def apply_prompt(
        self,
        prompt: str | GetPromptResult,
        arguments: dict[str, str] | None = None,
        as_template: bool = False,
        namespace: str | None = None,
        **_: Any,
    ) -> str:
        """
        Apply an MCP Server Prompt by name or GetPromptResult and return the assistant's response.
        Will search all available servers for the prompt if not namespaced and no server_name provided.

        If the last message in the prompt is from a user, this will automatically
        generate an assistant response to ensure we always end with an assistant message.

        Args:
            prompt: The name of the prompt to apply OR a GetPromptResult object
            arguments: Optional dictionary of string arguments to pass to the prompt template
            as_template: If True, store as persistent template (always included in context)
            namespace: Optional namespace/server to resolve the prompt from

        Returns:
            The assistant's response or error message
        """

        # Handle both string and GetPromptResult inputs
        if isinstance(prompt, str):
            prompt_name = prompt
            # Get the prompt - this will search all servers if needed
            self.logger.debug(f"Loading prompt '{prompt_name}'")
            prompt_result: GetPromptResult = await self.get_prompt(
                prompt_name, arguments, namespace
            )

            if not prompt_result or not prompt_result.messages:
                error_msg = f"Prompt '{prompt_name}' could not be found or contains no messages"
                self.logger.warning(error_msg)
                return error_msg

            # Get the display name (namespaced version)
            namespaced_name = prompt_display_name(prompt_result, prompt_name)
        else:
            # prompt is a GetPromptResult object
            prompt_result = prompt
            if not prompt_result or not prompt_result.messages:
                error_msg = "Provided GetPromptResult contains no messages"
                self.logger.warning(error_msg)
                return error_msg

            # Use a reasonable display name
            namespaced_name = prompt_display_name(prompt_result, "provided_prompt")

        self.logger.debug(f"Using prompt '{namespaced_name}'")

        # Convert prompt messages to multipart format using the safer method
        multipart_messages = PromptMessageExtended.from_get_prompt_result(prompt_result)

        if as_template:
            # Use apply_prompt_template to store as persistent prompt messages
            return await self.apply_prompt_template(prompt_result, namespaced_name)

        # Always call generate to ensure LLM implementations can handle prompt templates
        # This is critical for stateful LLMs like PlaybackLLM
        response = await self.generate(multipart_messages, None)
        return response.first_text()

    async def get_embedded_resources(
        self, resource_uri: str, server_name: str | None = None
    ) -> list[EmbeddedResource]:
        """
        Get a resource from an MCP server and return it as a list of embedded resources ready for use in prompts.

        Args:
            resource_uri: URI of the resource to retrieve
            server_name: Optional name of the MCP server to retrieve the resource from

        Returns:
            List of EmbeddedResource objects ready to use in a PromptMessageExtended

        Raises:
            ValueError: If the server doesn't exist or the resource couldn't be found
        """
        # Get the raw resource result
        result: ReadResourceResult = await self._aggregator.get_resource(resource_uri, server_name)

        # Convert each resource content to an EmbeddedResource
        embedded_resources: list[EmbeddedResource] = []
        for resource_content in result.contents:
            embedded_resource = EmbeddedResource(
                type="resource", resource=resource_content, annotations=None
            )
            embedded_resources.append(embedded_resource)

        return embedded_resources

    async def get_resource(
        self, resource_uri: str, namespace: str | None = None, server_name: str | None = None
    ) -> ReadResourceResult:
        """
        Get a resource from an MCP server.

        Args:
            resource_uri: URI of the resource to retrieve
            namespace: Optional namespace (server) to retrieve the resource from

        Returns:
            ReadResourceResult containing the resource data

        Raises:
            ValueError: If the server doesn't exist or the resource couldn't be found
        """
        # Get the raw resource result
        target = namespace if namespace is not None else server_name
        result: ReadResourceResult = await self._aggregator.get_resource(resource_uri, target)
        return result

    def _resource_matches_filter(self, server_name: str, resource_uri: str) -> bool:
        """Apply the listing filter: server-keyed globs matched against the resource URI."""
        return matches_server_filter(
            self.config.resources, self._aggregator.server_display_name(server_name), resource_uri
        )

    async def get_model_resource(
        self, resource_uri: str, server_name: str | None = None
    ) -> ReadResourceResult:
        """Read a resource for the model; unlike host get_resource, apply resources:."""
        if not self.config.resources:
            return await self.get_resource(resource_uri, namespace=server_name)
        # Check and dispatch the canonical URI the server receives, so dot segments
        # or backslashes cannot move an allowed-looking URI onto a denied one.
        try:
            uri = canonical_resource_uri(resource_uri)
        except ValueError as exc:
            raise ValueError(f"Invalid resource URI: {resource_uri}. Error: {exc}") from exc
        servers = [server_name] if server_name is not None else self._aggregator.server_names
        allowed = [name for name in servers if self._resource_matches_filter(name, uri)]
        if allowed == servers:
            return await self.get_resource(uri, namespace=server_name)
        # Search only servers whose filter allows this URI, so a denied server is never read.
        for name in allowed:
            try:
                return await self.get_resource(uri, namespace=name)
            except Exception:
                continue
        raise ValueError(f"Resource '{resource_uri}' is not available")

    async def with_resource(
        self,
        prompt_content: str | PromptMessage | PromptMessageExtended,
        resource_uri: str,
        namespace: str | None = None,
        server_name: str | None = None,
    ) -> str:
        """
        Create a prompt with the given content and resource, then send it to the agent.

        Args:
            prompt_content: Content in various formats:
                - String: Converted to a user message with the text
                - PromptMessage: Converted to PromptMessageExtended
                - PromptMessageExtended: Used directly
            resource_uri: URI of the resource to retrieve
            namespace: Optional namespace (server) to retrieve the resource from

        Returns:
            The agent's response as a string
        """
        # Get the embedded resources
        embedded_resources: list[EmbeddedResource] = await self.get_embedded_resources(
            resource_uri, namespace if namespace is not None else server_name
        )

        # Create or update the prompt message
        prompt: PromptMessageExtended
        if isinstance(prompt_content, str):
            # Create a new prompt with the text and resources
            content: list[ContentBlock] = [TextContent(type="text", text=prompt_content)]
            content.extend(embedded_resources)
            prompt = PromptMessageExtended(role="user", content=content)
        elif isinstance(prompt_content, PromptMessage):
            # Convert PromptMessage to PromptMessageExtended and add resources
            content = [prompt_content.content]
            content.extend(embedded_resources)
            prompt = PromptMessageExtended(role=prompt_content.role, content=content)
        elif isinstance(prompt_content, PromptMessageExtended):
            # Add resources to the existing prompt
            prompt = prompt_content
            prompt.content.extend(embedded_resources)
        else:
            raise TypeError(
                "prompt_content must be a string, PromptMessage, or PromptMessageExtended"
            )

        response: PromptMessageExtended = await self.generate([prompt], None)
        return response.first_text()

    async def run_tools(
        self,
        request: PromptMessageExtended,
        request_params: RequestParams | None = None,
    ) -> PromptMessageExtended:
        with self._codex_web_search.turn(request_params):
            return await self._run_mcp_tools(request, request_params)

    async def _run_mcp_tools(
        self,
        request: PromptMessageExtended,
        request_params: RequestParams | None = None,
    ) -> PromptMessageExtended:
        """Override ToolAgent's run_tools to use MCP tools via aggregator."""
        if not request.tool_calls:
            self.logger.warning("No tool calls found in request", data=request)
            return PromptMessageExtended(role="user", tool_results={})

        tool_results: dict[str, CallToolResult] = {}
        tool_timings: dict[str, ToolTimingInfo] = {}
        tool_metadata: dict[str, dict[str, Any]] = {}

        available_tools, tool_catalog, known_tool_names = await self._run_tool_names()

        tool_call_items = list(request.tool_calls.items())
        should_parallel = should_parallelize_tool_calls(len(tool_call_items))
        self._close_streaming_for_parallel_subagents(
            tool_call_items, should_parallel=should_parallel
        )
        resolved_calls = self._plan_tool_calls(
            tool_call_items,
            known_tool_names=known_tool_names,
            case_insensitive_tool_names=available_tools,
            available_tools=available_tools,
            should_parallel=should_parallel,
            tool_results=tool_results,
        )
        planned_calls = [
            self._plan_mcp_tool_call(
                call,
                tool_catalog=tool_catalog,
                available_tools=available_tools,
            )
            for call in resolved_calls
        ]
        allowed_ids = {
            call.correlation_id
            for call in await self._review_planned_tool_calls(
                request,
                [self._reviewed_tool_call(call, tool_catalog) for call in planned_calls],
                should_parallel=should_parallel,
                tool_results=tool_results,
            )
        }
        planned_calls = [call for call in planned_calls if call.correlation_id in allowed_ids]
        for call in planned_calls:
            if call.metadata:
                tool_metadata[call.correlation_id] = call.metadata

        if should_parallel and planned_calls:
            self.display.show_parallel_tool_calls(
                [
                    request
                    for call in planned_calls
                    if (request := self._planned_mcp_tool_call_display_request(call)) is not None
                ]
            )
            await self._run_parallel_planned_tool_calls(
                planned_calls,
                request_params=request_params,
                tool_results=tool_results,
                tool_timings=tool_timings,
            )

            return self._finalize_tool_results(
                tool_results,
                tool_timings=tool_timings,
                tool_metadata=tool_metadata,
            )

        for call in planned_calls:
            display_request = self._planned_mcp_tool_call_display_request(call)
            if display_request is not None:
                self.display.show_tool_call(
                    display_request.tool_name,
                    display_request.tool_args,
                    bottom_items=display_request.bottom_items,
                    highlight_indexes=display_request.highlight_indexes,
                    max_item_length=display_request.max_item_length,
                    name=display_request.name,
                    metadata=display_request.metadata,
                    tool_call_id=display_request.tool_call_id,
                    source_label=display_request.source_label,
                    server_name=display_request.server_name,
                    show_hook_indicator=display_request.show_hook_indicator,
                )
        await self._run_sequential_planned_tool_calls(
            planned_calls,
            request_params=request_params,
            tool_results=tool_results,
            tool_timings=tool_timings,
        )

        return self._finalize_tool_results(
            tool_results,
            tool_timings=tool_timings,
            tool_metadata=tool_metadata,
        )

    async def _available_tool_names_for_run_tools(self) -> list[str]:
        if (
            has_prepared_tool_catalog(self)
            and self._aggregator.initialized
            and self._uses_default_mcp_tool_listing()
        ):
            # Listing for the model step already applied the refresh policy. Read
            # current routes and local tools, not the potentially stale advertised
            # schemas: tools can disappear, attach, or change via notifications.
            return listed_tool_names(await self._list_cached_tools())
        return listed_tool_names(await self.list_tools())

    async def _run_tool_names(self) -> tuple[list[str], MCPToolCatalog, set[str]]:
        """Return advertised tools and filter-allowed routes, including MCP aliases."""
        available_tools = await self._available_tool_names_for_run_tools()
        tool_catalog = self._aggregator.tool_catalog()
        # Check the alias's actual destination, not whether some server exposes that name.
        # Keep allowed code-only tools here so the PTC direct-call guard can explain them.
        routable_tools = tool_catalog.routable_tool_names(
            self._tool_matches_filter if self.config.tools else None
        )
        known_tool_names = {
            HUMAN_INPUT_TOOL_NAME,
            *available_tools,
            *routable_tools,
        }
        return available_tools, tool_catalog, known_tool_names

    async def _resolve_tool_calls_for_review(
        self, tool_call_items: list[tuple[str, Any]]
    ) -> list[PlannedToolCall]:
        """Resolve calls as ``run_tools`` would, leaving unavailable calls out."""
        available_tools, tool_catalog, known_tool_names = await self._run_tool_names()
        resolved_calls = plan_tool_calls(
            tool_call_items,
            known_tool_names=known_tool_names,
            case_insensitive_tool_names=available_tools,
        ).planned_calls
        return [
            self._reviewed_tool_call(
                self._plan_mcp_tool_call(
                    call, tool_catalog=tool_catalog, available_tools=available_tools
                ),
                tool_catalog,
            )
            for call in resolved_calls
        ]

    def _reviewed_tool_call(
        self, call: PlannedMcpToolCall, tool_catalog: MCPToolCatalog
    ) -> PlannedToolCall:
        """Name a call for review by the tool that will run, so aliases share one identity.

        Unprefixed MCP aliases (``delete_file`` for ``docs__delete_file``) are resolved by
        the aggregator at call time; reviewers see the advertised namespaced name instead.
        """
        name = call.execution_tool_name
        if not self._handles_tool_locally(name) and (mcp_tool := tool_catalog.resolve_tool(name)):
            name = mcp_tool.namespaced_tool_name
        return PlannedToolCall(call.correlation_id, name, call.tool_args)

    def _handles_tool_locally(self, name: str) -> bool:
        """Whether ``call_tool`` serves ``name`` itself rather than through the aggregator.

        Mirrors the dispatch order in ``call_tool`` and ``_call_local_tool``.
        """
        return (
            self._ptc.owns_tool(name)
            or self._is_external_runtime_tool(name)
            or self._shell.is_filesystem_runtime_tool(name)
            or (self._skill_reader is not None and name == READ_SKILL_TOOL_NAME)
            or self._shell.owns_shell_tool(name)
            or any(runtime.owns_tool(name) for runtime in self._extension_tool_runtimes())
            or name == HUMAN_INPUT_TOOL_NAME
            or name in self._execution_tools
        )

    def _parallel_subagent_log_context(self) -> tuple[Logger, str]:
        return self.logger, self._name

    async def _run_parallel_planned_tool_calls(
        self,
        planned_calls: list[PlannedMcpToolCall],
        *,
        request_params: RequestParams | None,
        tool_results: dict[str, CallToolResult],
        tool_timings: dict[str, ToolTimingInfo],
    ) -> None:
        previous_shell_tool_call_id_setting = self._show_shell_tool_call_id
        previous_shell_display_setting = self._defer_shell_display_to_tool_result
        self._show_shell_tool_call_id = True
        self._defer_shell_display_to_tool_result = True

        async def run_one(
            call: PlannedMcpToolCall,
        ) -> tuple[
            str,
            CallToolResult,
            float,
            ToolResultDisplayMetadata,
            ToolResultDisplayRequest | None,
            Exception | None,
        ]:
            correlation_id = call.correlation_id
            result, duration_ms, rejected = await self._execute_mcp_planned_tool_call(
                call,
                request_params=request_params,
            )
            result, display_metadata = await self._prepare_planned_tool_result(
                call, result, rejected=rejected
            )
            try:
                display_request = await self._planned_tool_result_display_request(
                    call,
                    result,
                    duration_ms=duration_ms,
                    display_metadata=display_metadata,
                )
            except Exception as exc:
                return correlation_id, result, duration_ms, display_metadata, None, exc
            return correlation_id, result, duration_ms, display_metadata, display_request, None

        try:
            results = await gather_with_cancel(run_one(call) for call in planned_calls)
        finally:
            self._show_shell_tool_call_id = previous_shell_tool_call_id_setting
            self._defer_shell_display_to_tool_result = previous_shell_display_setting

        display_requests: list[ToolResultDisplayRequest] = []
        presentation_errors: list[Exception] = []
        for call, item in zip(planned_calls, results, strict=True):
            if isinstance(item, BaseException):
                self.logger.error(f"MCP tool {call.display_tool_name} failed: {item}")
                result = CallToolResult(
                    content=[TextContent(type="text", text=f"Error: {item!s}")],
                    is_error=True,
                )
                duration_ms = 0.0
                display_request = await self._record_planned_tool_result(
                    call,
                    result,
                    duration_ms=duration_ms,
                    tool_results=tool_results,
                    tool_timings=tool_timings,
                )
            else:
                (
                    _,
                    result,
                    duration_ms,
                    display_metadata,
                    display_request,
                    presentation_error,
                ) = item
                self._store_planned_tool_result(
                    call,
                    result,
                    duration_ms=duration_ms,
                    display_metadata=display_metadata,
                    tool_results=tool_results,
                    tool_timings=tool_timings,
                )
                if presentation_error is not None:
                    presentation_errors.append(presentation_error)
            if display_request is not None:
                display_requests.append(display_request)
        if presentation_errors:
            raise presentation_errors[0]
        self.display.show_parallel_tool_results(display_requests)

    async def _run_sequential_planned_tool_calls(
        self,
        planned_calls: list[PlannedMcpToolCall],
        *,
        request_params: RequestParams | None,
        tool_results: dict[str, CallToolResult],
        tool_timings: dict[str, ToolTimingInfo],
    ) -> None:
        for call in planned_calls:
            try:
                result, duration_ms, rejected = await self._execute_mcp_planned_tool_call(
                    call,
                    request_params=request_params,
                )
                display_request = await self._record_planned_tool_result(
                    call,
                    result,
                    rejected=rejected,
                    duration_ms=duration_ms,
                    tool_results=tool_results,
                    tool_timings=tool_timings,
                )
                if display_request is not None:
                    self._show_tool_result_display_request(display_request)
                self.logger.debug(f"MCP tool {call.display_tool_name} executed successfully")
            except Exception as e:
                self.logger.error(f"MCP tool {call.display_tool_name} failed: {e}")
                error_result = CallToolResult(
                    content=[TextContent(type="text", text=f"Error: {e!s}")],
                    is_error=True,
                )
                display_request = await self._record_planned_tool_result(
                    call,
                    error_result,
                    duration_ms=0.0,
                    tool_results=tool_results,
                    tool_timings=tool_timings,
                )
                if display_request is not None:
                    self._show_tool_result_display_request(display_request)

    def _unsafe_literal_replay(self, call: PlannedMcpToolCall, *, dispatch: bool = False) -> bool:
        if call.execution_tool_name != PTC_TOOL_NAME:
            return False
        runtime = self._ptc.runtime()
        if runtime is None or runtime.catalog.literal_blocks:
            return False
        # A raw block body can itself be valid Python. Only the exact live call
        # may use legacy semantics, never a deserialized or copied request.
        fresh = self._legacy_cells.get()
        if fresh is not None and fresh.get(call.correlation_id) is call.tool_args:
            if dispatch:
                del fresh[call.correlation_id]
            return False
        return _may_contain_ptc_literals(call.tool_args)

    async def _execute_mcp_planned_tool_call(
        self,
        call: PlannedMcpToolCall,
        *,
        request_params: RequestParams | None,
    ) -> tuple[CallToolResult, float, bool]:
        start_time = time.perf_counter()
        # Only model-originated calls are constrained by tools: and the PTC surface.
        # run_tools refreshed both; host calls stay unrestricted and PTC builds its
        # nested functions from the filtered tool list.
        if self._model_call_blocked(call.execution_tool_name):
            hint = f"Tool '{call.tool_name}' is not available."
        elif self._unsafe_literal_replay(call, dispatch=True):
            hint = "Cannot replay a sandbox call with possible literal data while literals are off."
        else:
            hint = self._unavailable_tool_hint(call.execution_tool_name)

        if hint:
            result = CallToolResult(content=[TextContent(type="text", text=hint)], is_error=True)
            end_time = time.perf_counter()
        else:
            with (
                trace.action(
                    call.correlation_id,
                    call.execution_tool_name,
                    local=trace.enabled() and self._handles_tool_locally(call.execution_tool_name),
                ) as receipt,
                model_output_budget(call.correlation_id, self._model_tool_output_byte_limit())
                if self._is_local_process_call(call)
                else nullcontext(),
            ):
                start_time = time.perf_counter()
                token = self._planned_tool_start.set((call.correlation_id, start_time))
                try:
                    result = await self.call_tool(
                        call.execution_tool_name,
                        call.tool_args,
                        call.correlation_id,
                        request_params=request_params,
                    )
                    end_time = time.perf_counter()
                finally:
                    self._planned_tool_start.reset(token)
                receipt(result)
        return result, round((end_time - start_time) * 1000, 2), bool(hint)

    async def _record_planned_tool_result(
        self,
        call: PlannedMcpToolCall,
        result: CallToolResult,
        *,
        duration_ms: float,
        tool_results: dict[str, CallToolResult],
        tool_timings: dict[str, ToolTimingInfo],
        rejected: bool = False,
    ) -> ToolResultDisplayRequest | None:
        result, display_metadata = await self._prepare_planned_tool_result(
            call, result, rejected=rejected
        )
        self._store_planned_tool_result(
            call,
            result,
            duration_ms=duration_ms,
            display_metadata=display_metadata,
            tool_results=tool_results,
            tool_timings=tool_timings,
        )
        return await self._planned_tool_result_display_request(
            call,
            result,
            duration_ms=duration_ms,
            display_metadata=display_metadata,
        )

    async def _prepare_planned_tool_result(
        self,
        call: PlannedMcpToolCall,
        result: CallToolResult,
        *,
        rejected: bool,
    ) -> tuple[CallToolResult, ToolResultDisplayMetadata]:
        is_process_preview = isinstance(
            result, ProcessPreviewResult
        ) and self._is_local_process_call(call)
        if not call.is_local_shell and not is_process_preview:
            byte_limit = (
                self._ptc.output_byte_limit()
                if self._is_ptc_tool_call(call)
                else self._model_tool_output_byte_limit()
            )
            paged = (
                page_read_text_file_result(result, tool_args=call.tool_args, byte_limit=byte_limit)
                if self._is_runtime_read_text_file_call(call)
                else None
            )
            original = result
            recovery: dict[str, str] = {}

            async def retain() -> str | None:
                guidance = await self._retain_full_tool_result(call, original)
                if guidance:
                    recovery["recovery_kind"] = "retained_result"
                return guidance

            if paged is not None:
                result = paged
                recovery["recovery_kind"] = "file_line"
            else:
                result = await bound_tool_result_for_llm(
                    original, byte_limit=byte_limit, retain=retain
                )

            if result is not original and trace.enabled():
                trace.note(
                    "model.input_transform",
                    stage="tool_result",
                    call_id=call.correlation_id,
                    reason="file_paging" if paged is not None else "text_truncation",
                    before_bytes=self._canonical_tool_result_text_bytes(original),
                    after_bytes=self._canonical_tool_result_text_bytes(result),
                    **recovery,
                )
        if rejected:
            # Record the actual feedback, including any output-budget adjustment above.
            trace.reject_action(call.correlation_id, call.tool_name, result, reason="unavailable")
        attach_read_text_file_display_metadata(
            result,
            display_tool_name=call.display_tool_name,
            tool_args=call.tool_args,
        )
        record_tool_completion(self, call.correlation_id, result)
        return result, tool_result_display_metadata(result)

    @staticmethod
    def _canonical_tool_result_text_bytes(result: CallToolResult) -> int:
        canonical = canonicalize_tool_result_content_for_llm(result)
        text = "\n".join(
            text for block in canonical if (text := tool_result_budget_text(block)) is not None
        )
        return len(text.encode("utf-8"))

    def _is_local_process_call(self, call: PlannedMcpToolCall) -> bool:
        # Primary execution already owns its per-command budget. Lifecycle tools
        # may be reading output from a command launched under a different limit.
        return (
            not call.is_local_shell
            and call.namespaced_tool is None
            and self._shell.owns_shell_tool(call.execution_tool_name)
        )

    def _is_ptc_tool_call(self, call: PlannedMcpToolCall) -> bool:
        return call.namespaced_tool is None and self._ptc.owns_tool(call.tool_name)

    def _is_runtime_read_text_file_call(self, call: PlannedMcpToolCall) -> bool:
        return (
            call.namespaced_tool is None
            and is_read_text_file_tool_name(call.tool_name)
            and self._shell.is_filesystem_runtime_tool(call.tool_name)
        )

    async def _retain_full_tool_result(
        self,
        call: PlannedMcpToolCall,
        result: CallToolResult,
    ) -> str | None:
        store = self.transient_artifact_store()
        if store is not None:
            try:
                return await spool_tool_result(store, result, tool_name=call.display_tool_name)
            except Exception as exc:
                self.logger.warning(
                    "Failed to retain full tool result",
                    data={"tool_name": call.display_tool_name, "error": str(exc)},
                )
                return None

        return self._ptc.retain_tool_result(result, display_tool_name=call.display_tool_name)

    @staticmethod
    def _store_planned_tool_result(
        call: PlannedMcpToolCall,
        result: CallToolResult,
        *,
        duration_ms: float,
        display_metadata: ToolResultDisplayMetadata,
        tool_results: dict[str, CallToolResult],
        tool_timings: dict[str, ToolTimingInfo],
    ) -> None:
        tool_results[call.correlation_id] = result
        tool_timings[call.correlation_id] = ToolTimingInfo(
            timing_ms=duration_ms,
            transport_channel=display_metadata.get("transport_channel"),
        )

    async def _planned_tool_result_display_request(
        self,
        call: PlannedMcpToolCall,
        result: CallToolResult,
        *,
        duration_ms: float,
        display_metadata: ToolResultDisplayMetadata,
    ) -> ToolResultDisplayRequest | None:
        if display_metadata.get("suppress_display", False):
            return None
        if self._is_builtin_subagent_tool(call.metadata) and not getattr(
            self.display, "manages_terminal_viewport", False
        ):
            await self._show_subagent_result(result)
            return None

        return ToolResultDisplayRequest(
            result=result,
            name=self._name,
            tool_name=call.display_tool_name,
            app_integration_config=await self._app_integration_config_for_planned_tool(call),
            timing_ms=duration_ms,
            tool_call_id=call.correlation_id,
            type_label=tool_result_type_label(call.display_tool_name),
            source_label=call.source_label,
            server_name=call.server_name,
            show_hook_indicator=self.has_after_tool_call_hook,
        )

    def _show_tool_result_display_request(self, request: ToolResultDisplayRequest) -> None:
        self.display.show_tool_result(
            request.result,
            name=request.name,
            tool_name=request.tool_name,
            app_integration_config=request.app_integration_config,
            timing_ms=request.timing_ms,
            tool_call_id=request.tool_call_id,
            type_label=request.type_label,
            source_label=request.source_label,
            server_name=request.server_name,
            show_hook_indicator=request.show_hook_indicator,
        )

    async def _app_integration_config_for_planned_tool(
        self,
        call: PlannedMcpToolCall,
    ) -> AppServerConfig | None:
        namespaced_tool = call.namespaced_tool or call.candidate_namespaced_tool
        if namespaced_tool is None:
            return None
        try:
            return await self._aggregator.get_app_integration_config(namespaced_tool.server_name)
        except Exception:
            return None

    def _plan_mcp_tool_call(
        self,
        call: PlannedToolCall,
        *,
        tool_catalog: MCPToolCatalog,
        available_tools: list[str],
    ) -> PlannedMcpToolCall:
        tool_name = call.name
        tool_args = call.arguments
        local_tool = self._execution_tools.get(tool_name)
        is_external_runtime_tool = self._is_external_runtime_tool(tool_name)
        is_filesystem_runtime_tool = self._shell.is_filesystem_runtime_tool(tool_name)
        route = build_mcp_tool_route(
            requested_name=tool_name,
            catalog=tool_catalog,
            local_tool_exists=local_tool is not None,
            is_filesystem_runtime_tool=is_filesystem_runtime_tool,
            tool_matches_filter=self._tool_matches_filter,
        )

        metadata = self._metadata_for_planned_tool(
            tool_name=tool_name,
            tool_args=tool_args,
            local_tool=local_tool,
            is_external_runtime_tool=is_external_runtime_tool,
            is_filesystem_runtime_tool=is_filesystem_runtime_tool,
            route_to_namespaced_candidate=route.route_to_namespaced_candidate,
        )
        presentation = build_mcp_tool_presentation(
            route,
            tool_catalog,
            local_tool_names=self._execution_tools if local_tool is not None else None,
            fallback_order=available_tools,
            display_name_overrides=TOOL_DISPLAY_NAMES,
        )
        active_namespaced = route.active_namespaced_tool
        planned = PlannedMcpToolCall(
            correlation_id=call.correlation_id,
            route=route,
            tool_args=tool_args,
            bottom_items=presentation.bottom_items,
            highlight_indexes=presentation.highlight_indexes,
            source_label=(
                "MCP"
                if active_namespaced is not None
                else self._tool_display_source_label(presentation.display_name, metadata)
            ),
            server_name=active_namespaced.server_name if active_namespaced is not None else None,
            is_local_shell=(
                self._shell.is_primary_shell_tool(tool_name) and route.namespaced_tool is None
            ),
            metadata=metadata,
        )
        # Don't label a replay with today's legacy display policy: text from
        # another session must not become copyable Python even if we refuse it.
        if self._unsafe_literal_replay(planned):
            return replace(planned, metadata=None)
        return planned

    def _is_external_runtime_tool(self, tool_name: str) -> bool:
        return self._external_runtime is not None and tool_name == self._external_runtime.tool.name

    def _metadata_for_planned_tool(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        local_tool: Any | None,
        is_external_runtime_tool: bool,
        is_filesystem_runtime_tool: bool,
        route_to_namespaced_candidate: bool,
    ) -> dict[str, Any] | None:
        if (ptc_metadata := self._ptc.tool_metadata(tool_name)) is not None:
            return ptc_metadata
        if (shell_metadata := self._shell.shell_tool_metadata(tool_name, tool_args)) is not None:
            return shell_metadata
        if is_external_runtime_tool and self._external_runtime is not None:
            return self._external_runtime.metadata()
        filesystem_runtime = self._shell.filesystem_runtime
        if is_filesystem_runtime_tool and filesystem_runtime and not route_to_namespaced_candidate:
            return filesystem_runtime.metadata()
        if local_tool is not None:
            return self._jsonable_tool_metadata(self._tool_display_metadata(tool_name))
        return None

    def _planned_mcp_tool_call_display_request(
        self,
        call: PlannedMcpToolCall,
    ) -> ToolCallDisplayRequest | None:
        if is_read_text_file_tool_name(call.display_tool_name) and not getattr(
            self.display, "manages_terminal_viewport", False
        ):
            return None
        if self._is_builtin_subagent_tool(call.metadata) and not getattr(
            self.display, "manages_terminal_viewport", False
        ):
            self._show_subagent_message(call.tool_args)
            return None
        return ToolCallDisplayRequest(
            tool_name=call.display_tool_name,
            tool_args=call.tool_args,
            bottom_items=call.bottom_items,
            highlight_indexes=call.highlight_indexes,
            max_item_length=12,
            name=self._name,
            metadata=call.metadata,
            tool_call_id=call.correlation_id,
            source_label=call.source_label,
            server_name=call.server_name,
            show_hook_indicator=self.has_before_tool_call_hook,
        )

    def resolve_stream_tool_metadata(self, tool_name: str) -> Mapping[str, Any] | None:
        metadata = super().resolve_stream_tool_metadata(tool_name)
        if metadata:
            return metadata

        lookup_name = tool_name.strip()
        if not lookup_name:
            return None
        if (ptc_metadata := self._ptc.tool_metadata(lookup_name)) is not None:
            return ptc_metadata
        if (shell_metadata := self._shell.shell_tool_metadata(lookup_name, {})) is not None:
            return shell_metadata

        if not is_namespaced_name(lookup_name) and "/" in lookup_name:
            server_name, base_tool_name = lookup_name.split("/", 1)
            if server_name and base_tool_name:
                lookup_name = create_namespaced_name(server_name, base_tool_name)

        namespaced_tool = self._aggregator.tool_catalog().namespaced_tool(lookup_name)
        if namespaced_tool is None or not isinstance(namespaced_tool.tool.meta, Mapping):
            return None

        metadata = dict(namespaced_tool.tool.meta)
        return self._jsonable_tool_metadata(metadata)

    async def apply_prompt_template(self, prompt_result: GetPromptResult, prompt_name: str) -> str:
        """
        Apply a prompt template as persistent context that will be included in all future conversations.
        Delegates to the attached LLM.

        Args:
            prompt_result: The GetPromptResult containing prompt messages
            prompt_name: The name of the prompt being applied

        Returns:
            String representation of the assistant's response if generated
        """
        with self._tracer.start_as_current_span(f"Agent: '{self._name}' apply_prompt_template"):
            return await self._require_llm().apply_prompt_template(prompt_result, prompt_name)

    async def apply_prompt_messages(
        self, prompts: list[PromptMessageExtended], request_params: RequestParams | None = None
    ) -> str:
        """
        Apply a list of prompt messages and return the result.

        Args:
            prompts: List of PromptMessageExtended messages
            request_params: Optional request parameters

        Returns:
            The text response from the LLM
        """

        response = await self.generate(prompts, request_params)
        return response.first_text()

    async def list_prompts(
        self, namespace: str | None = None, server_name: str | None = None
    ) -> Mapping[str, list[mcp_types.Prompt]]:
        """
        List all prompts available to this agent, filtered by configuration.

        Args:
            namespace: Optional namespace (server) to list prompts from

        Returns:
            Dictionary mapping server names to lists of Prompt objects
        """
        # Get all prompts from the aggregator
        target = namespace if namespace is not None else server_name
        result = await self._aggregator.list_prompts(target)

        return self._filter_server_collections(
            result,
            self.config.prompts,
            lambda prompt: prompt.name,
        )

    async def list_resources(
        self, namespace: str | None = None, server_name: str | None = None
    ) -> dict[str, list[str]]:
        """
        List all resources available to this agent, filtered by configuration.

        Args:
            namespace: Optional namespace (server) to list resources from

        Returns:
            Dictionary mapping server names to lists of resource URIs
        """
        # Get all resources from the aggregator
        target = namespace if namespace is not None else server_name
        result = await self._aggregator.list_resources(target)

        return self._filter_server_collections(
            result,
            self.config.resources,
            lambda resource: resource,
        )

    async def list_mcp_tools(self, namespace: str | None = None) -> Mapping[str, list[Tool]]:
        """
        List all tools available to this agent, grouped by server and filtered by configuration.

        Args:
            namespace: Optional namespace (server) to list tools from

        Returns:
            Dictionary mapping server names to lists of Tool objects (with original names, not namespaced)
        """
        # Get all tools from the aggregator
        result = await self._aggregator.list_mcp_tools(namespace)
        filtered_result: dict[str, list[Tool]] = {}

        for server, server_tools in result.items():
            filtered_result[server] = self._filter_server_tools(server_tools, server)

        # Add elicitation-backed human input tool to a special server if enabled and available
        if self.config.human_input and self._human_input_tool:
            special_server_name = "__human_input__"
            filtered_result.setdefault(special_server_name, []).append(self._human_input_tool)

        return filtered_result

    async def _with_turn_context_notices(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None,
        *,
        tools: list[Tool] | None,
        allow_tool_results: bool = False,
    ) -> list[PromptMessageExtended]:
        ptc_runtime = self._ptc.runtime()
        if (
            ptc_runtime is not None
            and tools is not None
            and any(tool.name == ptc_runtime.tool_name for tool in tools)
        ):
            messages = self._ptc.with_tool_sources_notice(
                ptc_runtime,
                messages,
                request_params,
                history=self.message_history,
                allow_tool_results=allow_tool_results,
            )
        if self._mcp_skills_enabled():
            await self._aggregator.mcp_skills.ensure_fresh_registries()
            registries = self._aggregator.mcp_skills.runtime_skill_registries()
            server_display_names = {
                registry.server_name: self._aggregator.server_display_name(registry.server_name)
                for registry in registries
            }
            messages = with_mcp_skills_notice(
                messages,
                request_params,
                history=self.message_history,
                registries=registries,
                server_display_names=server_display_names,
                local_manifests=self.config.skill_manifests,
                default_use_history=self.config.use_history,
                allow_tool_results=allow_tool_results,
            )
        return messages

    async def _generate_tool_turn_impl(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
        *,
        refresh_tools: bool = False,
        prepared_tool_tags: Mapping[str, PreparedToolTagContext] | None = None,
    ) -> PromptMessageExtended:
        with (
            self._codex_web_search.turn(request_params),
            self._aggregator.model_catalog_turn()
            if tools is None or refresh_tools
            else nullcontext(),
        ):
            ptc_runtime = self._ptc.runtime()
            refresh_tools = refresh_tools or tools is None
            if ptc_runtime is not None and tools is None:
                # Refresh the catalogue so the source roster reflects this turn's tools,
                # and keep the matching prepared-tag sidecar from the same read.
                list_result, prepared_tool_tags = await self.list_tools_with_prepared_tags()
                tools = list_result.tools
            messages = await self._with_turn_context_notices(
                messages,
                request_params,
                tools=tools,
                allow_tool_results=False,
            )
            return await super()._generate_tool_turn_impl(
                messages,
                request_params,
                tools,
                refresh_tools=refresh_tools,
                prepared_tool_tags=prepared_tool_tags,
            )

    async def _tool_runner_llm_step(
        self,
        messages: list[PromptMessageExtended],
        request_params: RequestParams | None = None,
        tools: list[Tool] | None = None,
    ) -> PromptMessageExtended:
        messages = await self._with_turn_context_notices(
            messages,
            request_params,
            tools=tools,
            allow_tool_results=True,
        )
        ptc_runtime = self._ptc.runtime()
        if (
            ptc_runtime is not None
            and tools is not None
            and any(tool.name == ptc_runtime.tool_name for tool in tools)
        ):
            self._ptc.mark_description_sent()
        return await super()._tool_runner_llm_step(
            messages,
            request_params=request_params,
            tools=tools,
        )

    def _fresh_tool_scope(
        self, reply: PromptMessageExtended, tools: list[Tool]
    ) -> AbstractContextManager[None] | None:
        """Only fresh legacy replies may treat literal-looking blocks as Python."""
        runtime = self._ptc.current_runtime
        if runtime is None or runtime.catalog.literal_blocks:
            return None
        cells: dict[str, object] = {
            cid: args
            for cid, call in (reply.tool_calls or {}).items()
            if call.params.name.casefold() == PTC_TOOL_NAME
            and (args := call.params.arguments)
            and _may_contain_ptc_literals(args)
        }
        if not cells:
            return None
        sandbox = next((tool for tool in tools if tool.name == PTC_TOOL_NAME), None)
        if sandbox is None or (sandbox.meta or {}).get("literal_blocks"):
            return None

        @contextmanager
        def scope() -> Generator[None]:
            token = self._legacy_cells.set(cells)
            try:
                yield
            finally:
                cells.clear()  # Invalidate inherited task contexts too.
                self._legacy_cells.reset(token)

        return scope()

    def clear(self, *, clear_prompts: bool = False) -> None:
        super().clear(clear_prompts=clear_prompts)
        self._ptc.reset_conversation()
        self._aggregator.mcp_skills.clear_active_windows()
        self._codex_web_search.history_loaded(None)

    def load_message_history(
        self, messages: list[PromptMessageExtended] | None, *, clear_state: bool = False
    ) -> None:
        if clear_state:
            # Reset provider/agent state without overwriting persisted search identity.
            super().clear(clear_prompts=True)
            self._ptc.reset_conversation()
            self._aggregator.mcp_skills.clear_active_windows()
        super().load_message_history(messages)
        self._codex_web_search.history_loaded(messages)

    async def list_tools(self) -> ListToolsResult:
        """List all tools available to this agent, filtered by configuration."""
        result, _ = await self._list_tools_with_prepared_tags(discover_mcp=True)
        return result

    async def list_tools_with_prepared_tags(
        self,
    ) -> tuple[ListToolsResult, Mapping[str, PreparedToolTagContext]]:
        """List tools and capture an immutable prepared-tag sidecar from the same catalog read."""
        return await self._list_tools_with_prepared_tags(discover_mcp=True)

    async def _list_tools(self, *, discover_mcp: bool, refresh_mcp: bool = True) -> ListToolsResult:
        result, _ = await self._list_tools_with_prepared_tags(
            discover_mcp=discover_mcp,
            refresh_mcp=refresh_mcp,
        )
        return result

    def _uses_default_mcp_tool_listing(self) -> bool:
        return (
            "_get_filtered_mcp_tools" not in self.__dict__
            and type(self)._get_filtered_mcp_tools is McpAgent._get_filtered_mcp_tools
            and "list_tools" not in self._aggregator.__dict__
            and type(self._aggregator).list_tools is MCPAggregator.list_tools
        )

    async def _list_tools_with_prepared_tags(
        self,
        *,
        discover_mcp: bool,
        refresh_mcp: bool = True,
    ) -> tuple[ListToolsResult, Mapping[str, PreparedToolTagContext]]:
        self._codex_web_search.sync()
        ptc_runtime = self._ptc.runtime()
        use_aggregator_prepared_tags = self._uses_default_mcp_tool_listing()
        if not refresh_mcp:
            if use_aggregator_prepared_tags:
                (
                    aggregator_result,
                    raw_prepared_tags,
                ) = await self._aggregator.list_tools_with_prepared_tags(refresh=False)
                mcp_tools = self._filter_namespaced_tools(aggregator_result.tools)
            else:
                raw_prepared_tags = MappingProxyType({})
                mcp_tools = []
        elif discover_mcp or self._aggregator.initialized:
            if use_aggregator_prepared_tags:
                (
                    aggregator_result,
                    raw_prepared_tags,
                ) = await self._aggregator.list_tools_with_prepared_tags()
                mcp_tools = self._filter_namespaced_tools(aggregator_result.tools)
            else:
                raw_prepared_tags = MappingProxyType({})
                mcp_tools = await self._get_filtered_mcp_tools()
        else:
            raw_prepared_tags = MappingProxyType({})
            mcp_tools = []
        # Resolve listed names to destinations and prepared tags before any await lets a refresh replace them.
        mcp_catalog = self._aggregator.tool_catalog()
        mcp_routes = [
            ToolRoute(
                "mcp",
                tool.name,
                entry.destination if (entry := mcp_catalog.namespaced_tool(tool.name)) else None,
            )
            for tool in mcp_tools
        ]
        prepared_tags: dict[str, PreparedToolTagContext] = {
            tool.name: raw_prepared_tags[tool.name]
            for tool in mcp_tools
            if tool.name in raw_prepared_tags
        }
        local_tools = await self._additional_runtime_tools()
        if ptc_runtime is None:
            builtin_by_name = {tool.name: tool for tool in local_tools if is_builtin_tool(tool)}
            effective_local_tools = [builtin_by_name.get(tool.name, tool) for tool in local_tools]
            merged_tools = list(mcp_tools)
            self._append_unique_tools(
                merged_tools, {tool.name for tool in merged_tools}, effective_local_tools
            )
            return ListToolsResult(tools=merged_tools), MappingProxyType(prepared_tags)

        tools = self._ptc.build_model_tools(
            ptc_runtime,
            mcp_tools=mcp_tools,
            mcp_routes=mcp_routes,
            local_tools=local_tools,
            aggregator=self._aggregator,
            card_tool_names=self.card_tool_names,
            agent_tool_names=self.agent_backed_tools.keys(),
            events_sources=self.events_capable_servers(),
            skills_sources=self.skills_capable_servers(),
            plugin_tool_sources=self._plugin_tool_sources,
            model_params=self._shell.resolve_shell_model_params(self._llm),
            shell_runtime_enabled=self._shell.shell_runtime_enabled,
            filesystem_tools=self._shell.filesystem_tool_names(),
            has_read_text_file_tool=self.has_filesystem_read_text_file_tool,
        )
        for tool in tools:
            route = self._ptc.alias_route(tool.name)
            if route is not None and route.origin == "mcp" and route.name in raw_prepared_tags:
                prepared_tags[tool.name] = raw_prepared_tags[route.name]
        return ListToolsResult(tools=tools), MappingProxyType(prepared_tags)

    async def _list_cached_tools(self) -> ListToolsResult:
        return await self._list_tools(discover_mcp=False, refresh_mcp=False)

    async def tool_surface(self) -> ToolSurface:
        """Describe every tool the model can reach, including those only callable from PTC code."""
        model_tools = (await self.list_tools()).tools
        return self._ptc.tool_surface(model_tools, history=self.message_history)

    async def cached_tool_surface(self) -> ToolSurface:
        """Describe reachable tools from the in-memory catalog without triggering MCP refreshes."""
        model_tools = (await self._list_cached_tools()).tools
        return self._ptc.tool_surface(model_tools, history=self.message_history)

    async def cached_mcp_tool_surfaces(self) -> dict[str, ToolSurface]:
        """Group reachable MCP tools by registry key, resolving aliases without discovery."""
        surface = await self.cached_tool_surface()
        catalog = self._aggregator.tool_catalog()
        runtime = self._ptc.runtime()
        routes = runtime.catalog.routes if runtime is not None else {}
        grouped: dict[str, list[SurfaceTool]] = {}
        for item in surface.tools:
            name = item.tool.name
            route = routes.get(name) or self._ptc.alias_route(name)
            if route is not None and route.origin != "mcp":
                continue
            entry = catalog.namespaced_tool(route.name if route else name)
            if entry is None:
                continue
            grouped.setdefault(entry.server_name, []).append(item)
        return {
            key: ToolSurface(tools=tuple(items), programmatic=surface.programmatic)
            for key, items in grouped.items()
        }

    async def cached_mcp_tool_context(self) -> dict[str, ToolContextCounts]:
        """Summarize the local model surface by registry key without advancing disclosure."""
        surfaces = await self.cached_mcp_tool_surfaces()
        counts = {
            state.server_name: ToolContextCounts()
            for state in self._aggregator.get_tool_cache_states()
        }
        for key, surface in surfaces.items():
            context = counts.setdefault(key, ToolContextCounts())
            # Count shared tools once, preferring the function's disclosure information.
            tools = {item.tool.name: item for item in surface.tools}
            for item in tools.values():
                if item.changed:
                    context.changed += 1
                elif item.seen:
                    context.current += 1
                elif item.deferred or item.late:
                    context.unseen += 1
                else:
                    context.upfront += 1
        return counts

    def _displace_local_tool(self, original_name: str, displaced: FunctionTool) -> None:
        card_tool = original_name in self._card_tool_names
        plugin_source = self._plugin_tool_sources.pop(original_name, None)
        declared_name = next(
            (
                declared
                for declared, (installed_name, _tool) in self._owned_plugin_tools.items()
                if installed_name == original_name
            ),
            None,
        )
        self.remove_tool(original_name)
        self.add_tool(displaced)
        if card_tool:
            self._card_tool_names.add(displaced.name)
        if plugin_source is not None:
            self._plugin_tool_sources[displaced.name] = plugin_source
        if declared_name is not None:
            self._owned_plugin_tools[declared_name] = (displaced.name, displaced)

    def reserve_ptc_builtin_name(self, name: str) -> bool:
        """Move an installed user function aside before installing a canonical PTC built-in."""
        return self._ptc.reserve_builtin_name(name)

    @staticmethod
    def _append_unique_tools(
        merged_tools: list[Tool],
        existing_names: set[str],
        tools: Iterable[Tool],
    ) -> None:
        for tool in tools:
            if tool.name in existing_names:
                continue
            merged_tools.append(tool)
            existing_names.add(tool.name)

    def set_plugin_tools(
        self,
        specs: Sequence[PluginToolSpec],
        *,
        config: Mapping[str, Mapping[str, Any]] | None = None,
        force_reload: bool = False,
    ) -> None:
        """Update the active plugin tool specifications and config snapshot for this agent."""
        self._plugin_tools_override = tuple(specs)
        if config is not None:
            self._plugin_config_override = {
                plugin_name: dict(values) for plugin_name, values in config.items()
            }
        self._sync_runtime_tools(force_reload=force_reload)

    def _active_plugin_tool_specs(self) -> tuple[PluginToolSpec, ...]:
        if self._plugin_tools_override is not None:
            return self._plugin_tools_override
        settings = self.context.config if self.context is not None else None
        if settings is None:
            return ()
        return settings._plugin_tools

    def _active_plugin_config(self) -> dict[str, dict[str, Any]]:
        if self._plugin_config_override is not None:
            return {k: dict(v) for k, v in self._plugin_config_override.items()}
        settings = self.context.config if self.context is not None else None
        if settings is None:
            return {}
        return {k: dict(v) for k, v in settings.plugins.config.items()}

    def _plugin_tool_session_cwd(self) -> Path:
        if (
            self._context is not None
            and self._context.acp is not None
            and self._context.acp.session_cwd
        ):
            return Path(self._context.acp.session_cwd).expanduser().resolve()
        if self._shell.shell_environment is not None:
            from fast_agent.tools.local_shell_executor import LocalEnvironment

            if isinstance(self._shell.shell_environment, LocalEnvironment):
                return self._shell.shell_environment.working_directory()
        return (self.config.cwd or Path.cwd()).resolve()

    def _resolve_plugin_runtime_agent(self, target_agent_name: str) -> McpAgent:
        if target_agent_name != self.name:
            raise RuntimeError(
                f"Plugin tool runtime is scoped to agent '{self.name}' "
                f"and cannot target '{target_agent_name}'."
            )
        return self

    def _build_plugin_tool_runtime(self) -> PluginRuntime:
        return PluginRuntimeFacade(
            current_agent_name=self.name,
            mcp_runtime=AgentMcpRuntime(self._resolve_plugin_runtime_agent),
        )

    def _make_plugin_tool_context_factory(
        self, plugin_name: str
    ) -> Callable[[], PluginToolContext]:
        def _factory() -> PluginToolContext:
            from fast_agent.config import get_settings

            settings = (
                self.context.config
                if self.context is not None and self.context.config is not None
                else get_settings()
            )
            plugin_config = self._active_plugin_config().get(plugin_name, {})
            return PluginToolContext(
                plugin_name=plugin_name,
                agent_name=self.name,
                settings=settings,
                config=plugin_config,
                session_cwd=self._plugin_tool_session_cwd(),
                runtime=self._plugin_tool_runtime,
                local_shell_enabled=self.shell_runtime_enabled
                and self._shell.shell_targets_host(external_runtime=self._external_runtime),
            )

        return _factory

    @property
    def herdr_role(self) -> Literal["off", "worker", "coordinator"]:
        """Resolve the current host capability for instructions, tools and live calls."""
        settings = self.context.config if self.context is not None else None
        if (
            settings is None
            or self.config.tool_only
            or self.config.subagent_child
            or self.config.herdr is False
            or settings._herdr_override is False
            or not self.shell_runtime_enabled
            or not self._shell.shell_targets_host(external_runtime=self._external_runtime)
        ):
            return "off"

        # A spawned worker can report back but never acquires coordinator tools.
        worker = settings._herdr_worker_parent is not None
        if not worker and settings._herdr_override is None and self.config.herdr is None:
            enabled = settings.herdr.enabled
            if enabled == "auto":
                enabled = (
                    settings._herdr_interactive
                    and settings.plugins.tools_enabled.get("herdr") is not False
                )
            if not enabled:
                return "off"

        from fast_agent.integrations.hc_children import hc_environment

        if hc_environment() is None:
            return "off"
        return "worker" if worker else "coordinator"

    def _herdr_runtime_tools(self) -> tuple[FunctionTool, ...]:
        role = self.herdr_role
        if role == "off":
            return ()
        if self._herdr_tools_cache is None:
            from fast_agent.tools.herdr_tool import build_herdr_tools

            self._herdr_tools_cache = build_herdr_tools(self)
        if role == "worker":
            return tuple(tool for tool in self._herdr_tools_cache if tool.name == "herdr_send")
        return self._herdr_tools_cache

    @property
    def discovery_tools_enabled(self) -> bool:
        from fast_agent.config.discovery import resolve_effective_discovery_settings

        if self._discovery_tools_override is not None:
            return self._discovery_tools_override
        settings = self.context.config if self.context is not None else None
        return settings is not None and resolve_effective_discovery_settings(settings).tools_enabled

    def set_discovery_tools_enabled(self, enabled: bool) -> None:
        self._discovery_tools_override = enabled
        self._sync_runtime_tools()

    def _discovery_runtime_tools(self) -> tuple[FunctionTool, ...]:
        if not self.discovery_tools_enabled:
            return ()
        if self._discovery_tools_cache is None:
            from fast_agent.discovery import build_discovery_tools

            self._discovery_tools_cache = build_discovery_tools(self)
        return self._discovery_tools_cache

    def _sync_runtime_tools(self, *, force_reload: bool = False) -> None:
        # Reserve native names before plugin loading, then register FunctionTools
        # for both direct schemas and PTC dispatch. Only remove our own instances.
        herdr = self._herdr_runtime_tools()
        enabled = (*self._discovery_runtime_tools(), *herdr)
        names = {tool.name for tool in enabled}
        cached = (self._discovery_tools_cache or ()) + (self._herdr_tools_cache or ())
        for tool in cached:
            if tool.name not in names and self._execution_tools.get(tool.name) is tool:
                self.remove_tool(tool.name)
        self._sync_plugin_tools(
            self._reserved_runtime_tool_names() | names, force_reload=force_reload
        )
        # Herdr instructions use the native names in every mode, including direct calls.
        for tool in herdr:
            existing = self._execution_tools.get(tool.name)
            if existing is not None and existing is not tool:
                self._ptc.displace_for_builtin(tool.name)
        for tool in enabled:
            if tool.name not in self._execution_tools:
                self.add_tool(tool, replace=False)

    def _reserved_runtime_tool_names(self) -> set[str]:
        names = {
            tool.name
            for tool in (
                *self._terminal_runtime_tools(),
                *self._filesystem_runtime_tools(),
                *self._image_gen_runtime_tools(),
            )
        }
        skill_tool = self._skill_reader_fallback_tool()
        if skill_tool is not None:
            names.add(skill_tool.name)
        elif self._skill_reader is not None:
            names.add(READ_SKILL_TOOL_NAME)
        human_tool = self._human_input_runtime_tool()
        if human_tool is not None:
            names.add(human_tool.name)
        return names

    def _sync_plugin_tools(self, reserved_runtime_names: set[str], *, force_reload: bool) -> None:
        desired: dict[str, PluginToolSpec] = {}
        for spec in self._active_plugin_tool_specs():
            if spec.plugin_name == "herdr":
                self._record_warning(
                    "Ignoring the legacy herdr plugin tools. Use herdr.enabled to configure "
                    "native Herdr tools instead.",
                )
                continue
            desired[spec.name] = spec

        reloaded_aliases: dict[str, str] = {}

        # Tear down only plugin tools whose declared spec was removed/changed, force-reloaded, or lost ownership.
        for declared_name, (installed_name, owned_tool) in list(self._owned_plugin_tools.items()):
            current_spec = self._owned_plugin_specs.get(declared_name)
            desired_spec = desired.get(declared_name)
            still_installed = self._execution_tools.get(installed_name) is owned_tool
            if (
                force_reload
                or desired_spec is None
                or current_spec != desired_spec
                or not still_installed
                or installed_name in reserved_runtime_names
            ):
                if (
                    installed_name != declared_name
                    and desired_spec is not None
                    and declared_name in self._execution_tools
                ):
                    reloaded_aliases[declared_name] = installed_name
                if still_installed:
                    self.remove_tool(installed_name)
                if (
                    installed_name != declared_name
                    and self._ptc._displaced_functions.get(declared_name) is owned_tool
                ):
                    self._ptc._displaced_functions.pop(declared_name, None)
                self._owned_plugin_tools.pop(declared_name, None)
                self._owned_plugin_specs.pop(declared_name, None)
                self._plugin_tool_sources.pop(installed_name, None)

        if not desired:
            return

        from fast_agent.plugins.tools import (
            build_plugin_function_tool,
            invalidate_plugin_tool_modules,
        )

        if force_reload:
            invalidate_plugin_tool_modules(desired.values())

        for spec in desired.values():
            owned_entry = self._owned_plugin_tools.get(spec.name)
            if owned_entry is not None:
                installed_name, owned_tool = owned_entry
                if (
                    not force_reload
                    and self._owned_plugin_specs.get(spec.name) == spec
                    and self._execution_tools.get(installed_name) is owned_tool
                ):
                    continue
            target_name = reloaded_aliases.get(spec.name, spec.name)
            if target_name in self._execution_tools or target_name in reserved_runtime_names:
                self.logger.warning(
                    "Skipping plugin tool due to name collision with existing tool",
                    plugin_name=spec.plugin_name,
                    tool_name=target_name,
                )
                continue
            try:
                fast_tool = build_plugin_function_tool(
                    spec,
                    context_factory=self._make_plugin_tool_context_factory(spec.plugin_name),
                    force_reload=False,
                )
            except Exception as exc:
                self.logger.warning(
                    "Failed to load plugin tool",
                    plugin_name=spec.plugin_name,
                    tool_name=spec.name,
                    handler=spec.handler,
                    error=str(exc),
                )
                continue
            if target_name != fast_tool.name:
                fast_tool = fast_tool.model_copy(update={"name": target_name})
                self._ptc._displaced_functions[spec.name] = fast_tool
            self.add_tool(fast_tool, replace=False)
            self._owned_plugin_tools[spec.name] = (fast_tool.name, fast_tool)
            self._owned_plugin_specs[spec.name] = spec
            self._plugin_tool_sources[fast_tool.name] = spec.plugin_name

    async def _additional_runtime_tools(self) -> list[Tool]:
        self._sync_runtime_tools()
        tools = list((await super().list_tools()).tools)
        tools.extend(self._terminal_runtime_tools())
        tools.extend(self._filesystem_runtime_tools())
        tools.extend(self._image_gen_runtime_tools())
        skill_tool = self._skill_reader_fallback_tool()
        if skill_tool is not None:
            tools.append(skill_tool)
        for runtime in self._extension_tool_runtimes():
            for ext_tool in runtime.tools:
                if all(tool.name != ext_tool.name for tool in tools):
                    tools.append(ext_tool)
        human_tool = self._human_input_runtime_tool()
        # ToolAgent may already install its own human input tool under the same name.
        if human_tool is not None and all(tool.name != human_tool.name for tool in tools):
            tools.append(human_tool)
        return tools

    def _terminal_runtime_tools(self) -> list[Tool]:
        if self._external_runtime is not None:
            return [self._external_runtime.tool]
        if self._shell.shell_runtime is not None:
            return self._shell.shell_runtime.tools
        return []

    def _image_gen_runtime_tools(self) -> list[Tool]:
        if self._image_gen_runtime is None:
            return []
        return self._image_gen_runtime.tools

    def _filesystem_runtime_tools(self) -> list[Tool]:
        # Sandbox open() replaces read_text_file; decided live, like the guidance naming it.
        sandbox_reads = (
            self._ptc.sandbox_file_reads(shell_runtime_enabled=self._shell.shell_runtime_enabled)
            is not None
        )
        return self._shell.filesystem_runtime_tools(sandbox_reads=sandbox_reads)

    def _skill_reader_fallback_tool(self) -> Tool | None:
        if (
            self._skill_reader
            and self._skill_reader.enabled
            and self.skill_read_access == SKILL_READER_FILE_READS
        ):
            return self._skill_reader.tool
        return None

    def _mcp_skills_enabled(self) -> bool:
        if not self.config.mcp_skills or self.config.tool_only:
            return False
        if self.context is not None and self.context.config is not None:
            return self.context.config.skills.mcp.enabled
        return True

    def _extension_tool_runtimes(
        self,
    ) -> tuple[EventsToolRuntime | TasksToolRuntime | McpSkillsToolRuntime, ...]:
        runtimes: list[EventsToolRuntime | TasksToolRuntime | McpSkillsToolRuntime] = [
            EventsToolRuntime(self._aggregator),
            TasksToolRuntime(self._aggregator),
        ]
        if self._mcp_skills_enabled():
            runtimes.append(McpSkillsToolRuntime(self._aggregator))
        return tuple(runtimes)

    def events_capable_servers(self) -> frozenset[str]:
        """Return attached server display names that declared MCP Events support (cached only)."""
        return self._aggregator.events_capable_servers()

    def runtime_mcp_skill_registries(self) -> list[McpSkillRegistry]:
        """Cached MCP skills available to this agent after agent and server policy."""
        if not self._mcp_skills_enabled():
            return []
        return self._aggregator.mcp_skills.runtime_skill_registries()

    def skills_capable_servers(self) -> frozenset[str]:
        """Return attached server display names that declared MCP Skills support (cached only)."""
        if not self._mcp_skills_enabled():
            return frozenset()
        return self._aggregator.skills_capable_servers()

    def _human_input_runtime_tool(self) -> Tool | None:
        if not self.config.human_input:
            return None
        return self._human_input_tool

    @property
    def agent_type(self) -> AgentType:
        """
        Return the type of this agent.
        """
        return AgentType.BASIC

    async def agent_card(self) -> AgentCard:
        """
        Return an A2A card describing this Agent
        """

        from fast_agent.agents.agent_card import build_fast_agent_card

        tools: ListToolsResult = await self.list_tools()
        skills = [await self.convert(tool) for tool in tools.tools]

        return build_fast_agent_card(
            skills=skills,
            name=self._name,
            description=self.config.description or self.instruction,
        )

    async def show_assistant_message(
        self,
        message: PromptMessageExtended,
        bottom_items: list[str] | None = None,
        highlight_items: str | list[str] | None = None,
        max_item_length: int | None = None,
        name: str | None = None,
        model: str | None = None,
        additional_message: "Text | None" = None,
        render_markdown: bool | None = None,
        show_hook_indicator: bool | None = None,
        render_message: bool = True,
        show_reprint_banner: bool = False,
    ) -> None:
        """
        Display an assistant message with MCP servers in the bottom bar.

        This override adds the list of connected MCP servers to the bottom bar
        and highlights servers that were used for tool calls in this message.
        """
        # Get the list of MCP servers (if not provided)
        server_names = self._assistant_bottom_items(bottom_items)
        card_tools_label = self._card_tools_label()

        # Extract servers from tool calls in the message for highlighting
        highlight_servers = self._assistant_highlight_items(
            message,
            highlight_items=highlight_items,
            card_tools_label=card_tools_label,
        )

        # Call parent's implementation with server information
        await super().show_assistant_message(
            message=message,
            bottom_items=server_names,
            highlight_items=highlight_servers,
            max_item_length=max_item_length or 12,
            name=name,
            model=model,
            additional_message=additional_message,
            render_markdown=render_markdown,
            show_hook_indicator=show_hook_indicator,
            render_message=render_message,
            show_reprint_banner=show_reprint_banner,
        )

    def _assistant_bottom_items(self, bottom_items: list[str] | None) -> list[str]:
        server_names = (
            list(self.list_attached_mcp_servers()) if bottom_items is None else list(bottom_items)
        )
        server_names = unique_preserving_order(server_names)
        server_names = self._shell.with_shell_label_first(server_names)
        self._append_optional_server_label(server_names, self._skills_tool_label())
        self._append_card_tools_label(server_names)
        self._append_agent_tool_labels(server_names)
        return server_names

    @staticmethod
    def _append_optional_server_label(server_names: list[str], label: str | None) -> None:
        if label and label not in server_names:
            server_names.append(label)

    def _append_card_tools_label(self, server_names: list[str]) -> None:
        card_tools_label = self._card_tools_label()
        if not card_tools_label or card_tools_label in server_names:
            return

        skills_label = self._skills_tool_label()
        if skills_label and skills_label in server_names:
            insert_at = server_names.index(skills_label) + 1
            server_names.insert(insert_at, card_tools_label)
            return
        server_names.append(card_tools_label)

    def _append_agent_tool_labels(self, server_names: list[str]) -> None:
        for tool_name in self.agent_backed_tools:
            agent_label = tool_name.removeprefix("agent__")
            if agent_label not in server_names:
                server_names.append(agent_label)

    def _assistant_highlight_items(
        self,
        message: PromptMessageExtended,
        *,
        highlight_items: str | list[str] | None,
        card_tools_label: str | None,
    ) -> list[str]:
        if highlight_items is None:
            highlight_servers = self._extract_servers_from_message(message)
        elif isinstance(highlight_items, str):
            highlight_servers = [highlight_items]
        else:
            highlight_servers = list(highlight_items)

        if (
            card_tools_label
            and self._card_tools_used(message)
            and card_tools_label not in highlight_servers
        ):
            highlight_servers.append(card_tools_label)
        return highlight_servers

    def _extract_servers_from_message(self, message: PromptMessageExtended) -> list[str]:
        """
        Extract server names from tool calls in the message.

        Args:
            message: The message containing potential tool calls

        Returns:
            List of server names that were called
        """
        servers: list[str] = []
        for tool_request in (message.tool_calls or {}).values():
            server_label = self._server_label_for_tool_call(tool_request.params.name)
            if server_label and server_label not in servers:
                servers.append(server_label)
        return servers

    def _server_label_for_tool_call(self, tool_name: str) -> str | None:
        if tool_name in self.agent_backed_tools:
            return tool_name.removeprefix("agent__")
        if self._shell.owns_shell_tool(tool_name):
            return self._shell.server_label()
        if self._skill_reader_tool_called(tool_name):
            return self._skills_tool_label()
        namespaced_tool = self._aggregator.tool_catalog().namespaced_tool(tool_name)
        return namespaced_tool.server_name if namespaced_tool is not None else None

    def _skill_reader_tool_called(self, tool_name: str) -> bool:
        return bool(
            self._skill_reader
            and self._skill_reader.enabled
            and tool_name == self._skill_reader.tool.name
        )

    def _shell_tool_name_for_display(self) -> str | None:
        return self._shell.tool_name_for_display()

    def _skills_tool_label(self) -> str | None:
        if self._skill_reader and self._skill_reader.enabled:
            name = self._skill_reader.tool.name
            return TOOL_DISPLAY_NAMES.get(name, name)
        return None

    async def convert(self, tool: Tool) -> AgentSkill:
        """
        Convert a Tool to an AgentSkill.
        """

        from a2a.types import AgentSkill

        if tool.name in self._skill_map:
            manifest = self._skill_map[tool.name]
            return AgentSkill(
                id=f"skill:{manifest.name}",
                name=manifest.name,
                description=manifest.description or "",
                tags=["skill"],
                examples=None,
                input_modes=None,
                output_modes=None,
            )

        tool_name_resolution = self._aggregator.resolve_tool_name(tool.name)
        return AgentSkill(
            id=tool.name,
            name=tool_name_resolution.local_name,
            description=tool.description or "",
            tags=["tool"],
            examples=None,
            input_modes=None,  # ["text/plain"],
            # cover TextContent | ImageContent ->
            # https://github.com/modelcontextprotocol/modelcontextprotocol/pull/223
            # https://github.com/modelcontextprotocol/modelcontextprotocol/pull/93
            output_modes=None,  # ,["text/plain", "image/*"],
        )
