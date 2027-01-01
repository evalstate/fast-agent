"""
Direct AgentApp implementation for interacting with agents without proxies.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard, runtime_checkable

from fast_agent.core.default_agent import agent_is_default, resolve_default_agent_name
from fast_agent.core.exceptions import AgentConfigError, ServerConfigError
from fast_agent.core.logging.logger import get_logger
from fast_agent.llm.usage_tracking import UsageLedger, UserTurnUsage
from fast_agent.mcp.runtime import (
    CallbackMcpRuntime,
    attached_names,
    detached_names,
    resolve_mcp_runtime,
)
from fast_agent.ui.display_suppression import display_usage_enabled
from fast_agent.utils.text import strip_to_none

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
    from pathlib import Path

    from mcp_types import GetPromptResult, PromptMessage

    from fast_agent.agents.agent_types import AgentType
    from fast_agent.agents.workflow.parallel_agent import ParallelAgent
    from fast_agent.cli.runtime.shell_cwd_policy import MissingShellCwdPolicy
    from fast_agent.command_actions import PluginCommandActionSpec
    from fast_agent.config import MCPServerSettings, TerminalImageSettings
    from fast_agent.context import Context
    from fast_agent.core.harness import HarnessSession
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.llm.usage_tracking import TurnUsage, UsageAccumulator
    from fast_agent.mcp.mcp_aggregator import MCPAttachOptions, MCPAttachResult, MCPDetachResult
    from fast_agent.mcp.runtime import (
        McpAttachCallback,
        McpDetachCallback,
        McpListCallback,
        McpRuntime,
    )
    from fast_agent.plugins.models import PluginPostUserTurnSpec
    from fast_agent.session.session_manager import ResumeSessionAgentsResult, SessionManager
    from fast_agent.types import PromptMessageExtended, RequestParams
    from fast_agent.ui.console_display import ConsoleDisplay
    from fast_agent.ui.live_mode import LiveUIMode

logger = get_logger(__name__)

_SUBAGENT_TURN_INDEX_SUFFIX = "::subagents"


@runtime_checkable
class _SubagentUsageAgent(Protocol):
    @property
    def subagent_usage_accumulator(self) -> "UsageAccumulator": ...


def _is_parallel_agent(agent: "AgentProtocol") -> TypeGuard["ParallelAgent"]:
    from fast_agent.agents.workflow.parallel_agent import ParallelAgent

    return isinstance(agent, ParallelAgent)


@dataclass(slots=True, frozen=True)
class AgentRefreshResult:
    changed: bool
    active_agent: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class AgentCardLoadResult:
    loaded_names: list[str]
    attached_names: list[str] = field(default_factory=list)


def _extract_interactive_error_detail(error: Exception) -> str:
    detail_candidates = [str(arg) for arg in error.args]
    detail_candidates.extend([str(error), repr(error), type(error).__name__])

    detail = next(
        (
            normalized
            for candidate in detail_candidates
            if (normalized := strip_to_none(candidate)) is not None
        ),
        "",
    )
    error_type = type(error).__name__
    if detail and not detail.startswith(error_type):
        detail = f"{error_type}: {detail}"

    clean_detail = detail.replace("\n", " ")
    if len(clean_detail) > 300:
        clean_detail = clean_detail[:297] + "..."
    return clean_detail


@runtime_checkable
class _ContextBearing(Protocol):
    @property
    def context(self) -> "Context | None": ...


def _require_callback[T](callback: T | None, capability: str) -> T:
    if not callback:
        raise RuntimeError(f"{capability} is not available.")
    return callback


class AgentApp:
    """
    Container for active agents that provides a simple API for interacting with them.
    This implementation works directly with Agent instances without proxies.

    The DirectAgentApp provides both attribute-style access (app.agent_name)
    and dictionary-style access (app["agent_name"]) to agents.

    It also implements the AgentProtocol interface, automatically forwarding
    calls to the default agent (the first agent in the container).
    """

    def __init__(
        self,
        agents: dict[str, AgentProtocol],
        *,
        reload_callback: Callable[[], Awaitable[AgentRefreshResult]] | None = None,
        refresh_callback: Callable[[], Awaitable[AgentRefreshResult]] | None = None,
        load_card_callback: Callable[[str, str | None], Awaitable[AgentCardLoadResult]]
        | None = None,
        attach_agent_tools_callback: Callable[[str, Sequence[str]], Awaitable[list[str]]]
        | None = None,
        detach_agent_tools_callback: Callable[[str, Sequence[str]], Awaitable[list[str]]]
        | None = None,
        dump_agent_callback: Callable[[str], Awaitable[str]] | None = None,
        mcp_runtime: McpRuntime | None = None,
        attach_mcp_server_callback: McpAttachCallback | None = None,
        detach_mcp_server_callback: McpDetachCallback | None = None,
        list_attached_mcp_servers_callback: McpListCallback | None = None,
        list_configured_detached_mcp_servers_callback: McpListCallback | None = None,
        tool_only_agents: set[str] | None = None,
        card_collision_warnings: list[str] | None = None,
        no_home_mode: bool = False,
        plugin_commands: dict[str, PluginCommandActionSpec] | None = None,
        plugin_command_base_path: Path | None = None,
        plugin_post_user_turn: Sequence[PluginPostUserTurnSpec] = (),
        plugin_config: Mapping[str, Mapping[str, object]] | None = None,
    ) -> None:
        """
        Initialize the DirectAgentApp.

        Args:
            agents: Dictionary of agent instances keyed by name
            reload_callback: Optional callback for manual AgentCard reloads
            refresh_callback: Optional callback for lazy instance refresh before requests
            load_card_callback: Optional callback for loading AgentCards at runtime
            attach_agent_tools_callback: Optional callback for attaching agent tools
            detach_agent_tools_callback: Optional callback for detaching agent tools
            dump_agent_callback: Optional callback for dumping AgentCards
            mcp_runtime: MCP management backend, mutually exclusive with legacy MCP callbacks
            tool_only_agents: Optional set of agent names that are tool-only (hidden from listings)
            card_collision_warnings: Optional list of warnings from agent card name collisions
        """
        if not agents:
            raise ValueError("No agents provided!")
        self._agents = agents
        self._reload_callback = reload_callback
        self._refresh_callback = refresh_callback
        self._load_card_callback = load_card_callback
        self._attach_agent_tools_callback = attach_agent_tools_callback
        self._detach_agent_tools_callback = detach_agent_tools_callback
        self._dump_agent_callback = dump_agent_callback
        self.mcp_runtime = resolve_mcp_runtime(
            mcp_runtime,
            attach=attach_mcp_server_callback,
            detach=detach_mcp_server_callback,
            list_attached=list_attached_mcp_servers_callback,
            list_detached=list_configured_detached_mcp_servers_callback,
        )
        self._tool_only_agents: set[str] = tool_only_agents or set()
        self._card_collision_warnings: list[str] = card_collision_warnings or []
        self._plugin_commands = plugin_commands
        self._plugin_command_base_path = plugin_command_base_path
        self.set_plugin_post_user_turn(plugin_post_user_turn, config=plugin_config or {})
        self._user_turn_usage: list[UserTurnUsage] = []
        self._last_refresh_result = AgentRefreshResult(changed=False)
        self._session_restore_result: ResumeSessionAgentsResult | None = None
        self._no_home_mode = no_home_mode
        self._missing_shell_cwd_policy_override: "MissingShellCwdPolicy | None" = None
        self._display_override: ConsoleDisplay | None = None
        self._display_override_snapshots: dict[int, tuple[Any, Any]] | None = None
        self._apply_agent_registry()

    def _bind_display_override(self, agent: AgentProtocol | None) -> None:
        display = self._display_override
        snapshots = self._display_override_snapshots
        if display is None or snapshots is None or agent is None:
            return
        agent_target: Any = agent
        aggregator: Any = getattr(agent_target, "_aggregator", None)
        if aggregator is not None and hasattr(aggregator, "display"):
            aggregator_key = id(aggregator)
            if aggregator_key not in snapshots:
                prev_aggregator_display = getattr(aggregator, "display", None)
                if prev_aggregator_display is not display:
                    snapshots[aggregator_key] = (aggregator, prev_aggregator_display)
        agent_key = id(agent_target)
        if agent_key not in snapshots:
            prev_agent_display = getattr(agent_target, "display", None)
            if prev_agent_display is not display:
                snapshots[agent_key] = (agent_target, prev_agent_display)
        try:
            agent_target.display = display
        except Exception:
            pass
        if aggregator is not None and hasattr(aggregator, "display"):
            try:
                aggregator.display = display
            except Exception:
                pass
        llm: Any = getattr(agent_target, "llm", None)
        if llm is not None:
            llm_key = id(llm)
            if llm_key not in snapshots:
                prev_llm_display = getattr(llm, "display", None)
                if prev_llm_display is not display:
                    snapshots[llm_key] = (llm, prev_llm_display)
            try:
                llm.display = display
            except Exception:
                pass

    def _apply_display_override(self) -> None:
        if self._display_override is None:
            return
        for agent in self._agents.values():
            self._bind_display_override(agent)

    @contextmanager
    def use_display(self, display: ConsoleDisplay) -> Generator[None]:
        """Bind ``display`` onto all active (and newly created) agents and LLMs, restoring on exit."""
        prev_override = self._display_override
        prev_snapshots = self._display_override_snapshots
        snapshots: dict[int, tuple[Any, Any]] = {}
        self._display_override = display
        self._display_override_snapshots = snapshots
        try:
            self._apply_display_override()
            yield
        finally:
            for target, orig_display in snapshots.values():
                if orig_display is not None:
                    try:
                        target.display = orig_display
                    except Exception:
                        pass
            self._display_override = prev_override
            self._display_override_snapshots = prev_snapshots

    def _apply_agent_registry(self) -> None:
        for agent in self._agents.values():
            registry_setter = getattr(agent, "set_agent_registry", None)
            if callable(registry_setter):
                registry_setter(self._agents)
        self._apply_display_override()

    def __getitem__(self, key: str) -> AgentProtocol:
        """Allow access to agents using dictionary syntax."""
        if key not in self._agents:
            raise KeyError(f"Agent '{key}' not found")
        agent = self._agents[key]
        self._bind_display_override(agent)
        return agent

    def get_agent(self, name: str) -> AgentProtocol | None:
        """Return the named agent if available, else None."""
        agent = self._agents.get(name)
        if agent is not None:
            self._bind_display_override(agent)
        return agent

    def resolve_agent(self, name: str | None = None) -> AgentProtocol:
        """Return the resolved target agent, raising when no target is available."""
        resolved_agent_name = self.resolve_target_agent_name(name)
        if resolved_agent_name is None:
            raise ValueError("No agents provided!")
        agent = self._agents[resolved_agent_name]
        self._bind_display_override(agent)
        return agent

    @property
    def plugin_commands(self) -> dict[str, PluginCommandActionSpec] | None:
        return self._plugin_commands

    @property
    def plugin_command_base_path(self) -> Path | None:
        return self._plugin_command_base_path

    def set_plugin_commands(
        self,
        commands: dict[str, PluginCommandActionSpec] | None,
        *,
        base_path: Path | None,
    ) -> None:
        self._plugin_commands = commands
        self._plugin_command_base_path = base_path

    def set_plugin_post_user_turn(
        self,
        specs: Sequence[PluginPostUserTurnSpec],
        *,
        config: Mapping[str, Mapping[str, object]],
    ) -> None:
        from fast_agent.plugins.post_user_turn import load_plugin_post_user_turn_handlers

        self._plugin_post_user_turn = load_plugin_post_user_turn_handlers(specs)
        self._plugin_config = config

    @property
    def user_turn_usage(self) -> tuple[UserTurnUsage, ...]:
        """Return immutable usage snapshots for completed top-level user turns."""
        return tuple(self._user_turn_usage)

    def resolve_target_agent_name(self, agent_name: str | None = None) -> str | None:
        if agent_name is None:
            return self.get_default_agent_name()
        if agent_name not in self._agents:
            raise ValueError(f"Agent '{agent_name}' not found")
        return agent_name

    def __getattr__(self, name: str) -> AgentProtocol:
        """Allow access to agents using attribute syntax."""
        if name in self._agents:
            agent = self._agents[name]
            self._bind_display_override(agent)
            return agent
        raise AttributeError(f"Agent '{name}' not found")

    async def __call__(
        self,
        message: str | PromptMessage | PromptMessageExtended | None = None,
        agent_name: str | None = None,
        default_prompt: str = "",
        request_params: RequestParams | None = None,
    ) -> str:
        """
        Make the object callable to send messages or start interactive prompt.
        This mirrors the FastAgent implementation that allowed agent("message").

        Args:
            message: Message content in various formats:
                - String: Converted to a user PromptMessageExtended
                - PromptMessage: Converted to PromptMessageExtended
                - PromptMessageExtended: Used directly
            agent_name: Optional name of the agent to send to (defaults to first agent)
            default_prompt: Default message to use in interactive prompt mode
            request_params: Optional request parameters including MCP metadata

        Returns:
            The agent's response as a string or the result of the interactive session
        """
        if message:
            await self._refresh_if_needed()
            return await self._agent(agent_name).send(message, request_params)

        return await self.interactive(
            agent_name=agent_name, default_prompt=default_prompt, request_params=request_params
        )

    async def send(
        self,
        message: str | PromptMessage | PromptMessageExtended,
        agent_name: str | None = None,
        request_params: RequestParams | None = None,
    ) -> str:
        """
        Send a message to the specified agent (or to all agents).

        Args:
            message: Message content in various formats:
                - String: Converted to a user PromptMessageExtended
                - PromptMessage: Converted to PromptMessageExtended
                - PromptMessageExtended: Used directly
            agent_name: Optional name of the agent to send to
            request_params: Optional request parameters including MCP metadata

        Returns:
            The agent's response as a string
        """
        await self._refresh_if_needed()
        return await self._agent(agent_name).send(message, request_params)

    def get_default_agent_name(self) -> str | None:
        return resolve_default_agent_name(
            self._agents,
            is_default=lambda _name, agent: agent_is_default(agent),
            is_tool_only=lambda name, _agent: name in self._tool_only_agents,
        )

    def _agent(self, agent_name: str | None) -> AgentProtocol:
        return self.resolve_agent(agent_name)

    async def apply_prompt(
        self,
        prompt: str | GetPromptResult,
        arguments: dict[str, str] | None = None,
        agent_name: str | None = None,
        as_template: bool = False,
    ) -> str:
        """
        Apply a prompt template to an agent (default agent if not specified).

        Args:
            prompt: Name of the prompt template to apply OR a GetPromptResult object
            arguments: Optional arguments for the prompt template
            agent_name: Name of the agent to send to
            as_template: If True, store as persistent template (always included in context)

        Returns:
            The agent's response as a string
        """
        await self._refresh_if_needed()
        return await self._agent(agent_name).apply_prompt(
            prompt, arguments, as_template=as_template
        )

    async def list_prompts(self, namespace: str | None = None, agent_name: str | None = None):
        """
        List available prompts for an agent.

        Args:
            server_name: Optional name of the server to list prompts from
            agent_name: Name of the agent to list prompts for

        Returns:
            Dictionary mapping server names to lists of available prompts
        """
        await self._refresh_if_needed()
        if not agent_name:
            results = {}
            for agent in self._agents.values():
                curr_prompts = await agent.list_prompts(namespace=namespace)
                results.update(curr_prompts)
            return results
        return await self._agent(agent_name).list_prompts(namespace=namespace)

    async def get_prompt(
        self,
        prompt_name: str,
        arguments: dict[str, str] | None = None,
        server_name: str | None = None,
        agent_name: str | None = None,
    ):
        """
        Get a prompt from a server.

        Args:
            prompt_name: Name of the prompt, optionally namespaced
            arguments: Optional dictionary of arguments to pass to the prompt template
            server_name: Optional name of the server to get the prompt from
            agent_name: Name of the agent to use

        Returns:
            GetPromptResult containing the prompt information
        """
        await self._refresh_if_needed()
        return await self._agent(agent_name).get_prompt(
            prompt_name=prompt_name, arguments=arguments, namespace=server_name
        )

    async def with_resource(
        self,
        prompt_content: str | PromptMessage | PromptMessageExtended,
        resource_uri: str,
        server_name: str | None = None,
        agent_name: str | None = None,
    ) -> str:
        """
        Send a message with an attached MCP resource.

        Args:
            prompt_content: Content in various formats (String, PromptMessage, or PromptMessageExtended)
            resource_uri: URI of the resource to retrieve
            server_name: Optional name of the MCP server to retrieve the resource from
            agent_name: Name of the agent to use

        Returns:
            The agent's response as a string
        """
        await self._refresh_if_needed()
        return await self._agent(agent_name).with_resource(
            prompt_content=prompt_content, resource_uri=resource_uri, namespace=server_name
        )

    async def list_resources(
        self,
        server_name: str | None = None,
        agent_name: str | None = None,
    ) -> Mapping[str, list[str]]:
        """
        List available resources from one or all servers.

        Args:
            server_name: Optional server name to list resources from
            agent_name: Name of the agent to use

        Returns:
            Dictionary mapping server names to lists of resource URIs
        """
        await self._refresh_if_needed()
        return await self._agent(agent_name).list_resources(namespace=server_name)

    async def get_resource(
        self,
        resource_uri: str,
        server_name: str | None = None,
        agent_name: str | None = None,
    ):
        """
        Get a resource from an MCP server.

        Args:
            resource_uri: URI of the resource to retrieve
            server_name: Optional name of the MCP server to retrieve the resource from
            agent_name: Name of the agent to use

        Returns:
            ReadResourceResult object containing the resource content
        """
        await self._refresh_if_needed()
        return await self._agent(agent_name).get_resource(
            resource_uri=resource_uri, namespace=server_name
        )

    async def reload_agents(self) -> bool:
        """Reload AgentCards and refresh active instances when available."""
        if not self._reload_callback:
            self._last_refresh_result = AgentRefreshResult(changed=False)
            return False
        result = await self._reload_callback()
        self._last_refresh_result = result
        self._apply_display_override()
        return result.changed

    def can_reload_agents(self) -> bool:
        """Return True if manual reload is available."""
        return self._reload_callback is not None

    def can_load_agent_cards(self) -> bool:
        """Return True if agent card loading is available."""
        return self._load_card_callback is not None

    def can_attach_agent_tools(self) -> bool:
        """Return True if agent tool attachment is available."""
        return self._attach_agent_tools_callback is not None

    def can_dump_agent_cards(self) -> bool:
        """Return True if agent card dumping is available."""
        return self._dump_agent_callback is not None

    async def load_agent_card(
        self, source: str, parent_agent: str | None = None
    ) -> AgentCardLoadResult:
        """Load an AgentCard source and refresh active instances when available."""
        callback = _require_callback(self._load_card_callback, "Agent card loading")
        result = await callback(source, parent_agent)
        self._apply_display_override()
        return result

    async def attach_agent_tools(self, parent_agent: str, child_agents: Sequence[str]) -> list[str]:
        """Attach agents as tools to a parent agent."""
        callback = _require_callback(self._attach_agent_tools_callback, "Agent tool attachment")
        return await callback(parent_agent, child_agents)

    async def detach_agent_tools(self, parent_agent: str, child_agents: Sequence[str]) -> list[str]:
        """Detach agents-as-tools from a parent agent."""
        callback = _require_callback(self._detach_agent_tools_callback, "Agent tool detachment")
        return await callback(parent_agent, child_agents)

    async def dump_agent_card(self, agent_name: str) -> str:
        """Dump an AgentCard for the requested agent."""
        callback = _require_callback(self._dump_agent_callback, "Agent card dumping")
        return await callback(agent_name)

    async def attach_mcp_server(
        self,
        agent_name: str,
        server_name: str,
        server_config: "MCPServerSettings | None" = None,
        options: "MCPAttachOptions | None" = None,
    ) -> "MCPAttachResult":
        """Attach an MCP server to a running MCP agent."""
        return await self.mcp_runtime.attach(agent_name, server_name, server_config, options)

    async def detach_mcp_server(self, agent_name: str, server_name: str) -> "MCPDetachResult":
        """Detach an MCP server from a running MCP agent."""
        return await self.mcp_runtime.detach(agent_name, server_name)

    async def list_attached_mcp_servers(self, agent_name: str) -> list[str]:
        """List MCP servers attached to a running MCP agent."""
        return await attached_names(self.mcp_runtime, agent_name)

    async def list_configured_detached_mcp_servers(self, agent_name: str) -> list[str]:
        """List configured MCP servers that are not currently attached."""
        return await detached_names(self.mcp_runtime, agent_name)

    def set_agents(
        self,
        agents: dict[str, AgentProtocol],
        tool_only_agents: set[str] | None = None,
        card_collision_warnings: list[str] | None = None,
    ) -> None:
        """Replace the active agent map (used after reload)."""
        if not agents:
            raise ValueError("No agents provided!")
        self._agents = agents
        self._apply_agent_registry()
        if tool_only_agents is not None:
            self._tool_only_agents = tool_only_agents
        if card_collision_warnings is not None:
            self._card_collision_warnings = card_collision_warnings

    @property
    def card_collision_warnings(self) -> list[str]:
        """Return warnings from agent card name collisions."""
        return list(self._card_collision_warnings)

    @property
    def no_home_mode(self) -> bool:
        return self._no_home_mode

    @no_home_mode.setter
    def no_home_mode(self, value: bool) -> None:
        self._no_home_mode = value

    @property
    def missing_shell_cwd_policy_override(self) -> "MissingShellCwdPolicy | None":
        return self._missing_shell_cwd_policy_override

    @missing_shell_cwd_policy_override.setter
    def missing_shell_cwd_policy_override(self, value: "MissingShellCwdPolicy | None") -> None:
        self._missing_shell_cwd_policy_override = value

    def latest_refresh_result(self) -> AgentRefreshResult:
        return self._last_refresh_result

    def set_refresh_result(self, result: AgentRefreshResult) -> None:
        self._last_refresh_result = result

    def latest_session_restore_result(self) -> "ResumeSessionAgentsResult | None":
        return self._session_restore_result

    def set_session_restore_result(self, result: "ResumeSessionAgentsResult | None") -> None:
        self._session_restore_result = result

    def set_reload_callback(
        self, callback: Callable[[], Awaitable[AgentRefreshResult]] | None
    ) -> None:
        """Update the reload callback for manual AgentCard refresh."""
        self._reload_callback = callback

    def set_refresh_callback(
        self, callback: Callable[[], Awaitable[AgentRefreshResult]] | None
    ) -> None:
        """Update the refresh callback for lazy instance swaps."""
        self._refresh_callback = callback

    def set_load_card_callback(
        self,
        callback: Callable[[str, str | None], Awaitable[AgentCardLoadResult]] | None,
    ) -> None:
        """Update the callback for loading agent cards at runtime."""
        self._load_card_callback = callback

    def set_attach_agent_tools_callback(
        self, callback: Callable[[str, Sequence[str]], Awaitable[list[str]]] | None
    ) -> None:
        """Update the callback for attaching agent tools."""
        self._attach_agent_tools_callback = callback

    def set_detach_agent_tools_callback(
        self, callback: Callable[[str, Sequence[str]], Awaitable[list[str]]] | None
    ) -> None:
        """Update the callback for detaching agent tools."""
        self._detach_agent_tools_callback = callback

    def set_dump_agent_callback(self, callback: Callable[[str], Awaitable[str]] | None) -> None:
        """Update the callback for dumping agent cards."""
        self._dump_agent_callback = callback

    def _callback_mcp_runtime(self, *, override_listing: bool = False) -> CallbackMcpRuntime:
        # Adapt only when a host actually uses a legacy setter. Keep the live
        # inventory (including retry targets) until the host replaces a listing.
        runtime = self.mcp_runtime
        if not isinstance(runtime, CallbackMcpRuntime):
            runtime = CallbackMcpRuntime(
                attach_mcp_server_callback=runtime.attach,
                detach_mcp_server_callback=runtime.detach,
                list_attached_mcp_servers_callback=partial(attached_names, runtime),
                list_configured_detached_mcp_servers_callback=partial(detached_names, runtime),
                inventory_callback=runtime.inventory,
            )
            self.mcp_runtime = runtime
        if override_listing:
            runtime.inventory_callback = None
        return runtime

    def set_attach_mcp_server_callback(self, callback: McpAttachCallback | None) -> None:
        self._callback_mcp_runtime().attach_mcp_server_callback = callback

    def set_detach_mcp_server_callback(self, callback: McpDetachCallback | None) -> None:
        self._callback_mcp_runtime().detach_mcp_server_callback = callback

    def set_list_attached_mcp_servers_callback(self, callback: McpListCallback | None) -> None:
        self._callback_mcp_runtime(
            override_listing=True
        ).list_attached_mcp_servers_callback = callback

    def set_list_configured_detached_mcp_servers_callback(
        self, callback: McpListCallback | None
    ) -> None:
        self._callback_mcp_runtime(
            override_listing=True
        ).list_configured_detached_mcp_servers_callback = callback

    def visible_agent_names(self, *, force_include: str | None = None) -> list[str]:
        names = [name for name in self._agents if name not in self._tool_only_agents]
        if force_include and force_include in self._agents and force_include not in names:
            return [force_include, *names]
        return names

    def visible_agent_types(self, *, force_include: str | None = None) -> dict[str, AgentType]:
        visible_names = set(self.visible_agent_names(force_include=force_include))
        return {
            name: agent.agent_type for name, agent in self._agents.items() if name in visible_names
        }

    def registered_agents(self) -> Mapping[str, AgentProtocol]:
        return self._agents

    def registered_agent_names(self) -> list[str]:
        return list(self._agents.keys())

    def registered_agent_types(self) -> dict[str, AgentType]:
        return {name: agent.agent_type for name, agent in self._agents.items()}

    def can_detach_agent_tools(self) -> bool:
        """Return True if agent tool detachment is available."""
        return self._detach_agent_tools_callback is not None

    async def refresh_if_needed(self) -> bool:
        """Refresh agent instances if the registry has changed."""
        result = await self._refresh_if_needed()
        self._last_refresh_result = result
        return result.changed

    async def _refresh_if_needed(self) -> AgentRefreshResult:
        if self._refresh_callback:
            return await self._refresh_callback()
        return AgentRefreshResult(changed=False)

    async def prompt(
        self,
        agent_name: str | None = None,
        default_prompt: str = "",
        request_params: RequestParams | None = None,
    ) -> str:
        """
        Deprecated - use interactive() instead.
        """
        warnings.warn(
            "AgentApp.prompt() is deprecated; use interactive() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return await self.interactive(
            agent_name=agent_name, default_prompt=default_prompt, request_params=request_params
        )

    async def interactive(
        self,
        agent_name: str | None = None,
        default_prompt: str = "",
        pretty_print_parallel: bool = False,
        request_params: RequestParams | None = None,
        session_manager: "SessionManager | None" = None,
        harness_session: "HarnessSession | None" = None,
        live: bool = False,
        live_mode: LiveUIMode | None = None,
    ) -> str:
        """
        Interactive prompt for sending messages with advanced features.

        Args:
            agent_name: Optional target agent name (uses default if not specified)
            default_prompt: Initial message to submit before reading input.
            pretty_print_parallel: Retained for callers using the old signature. Live
                formats parallel results automatically.
            request_params: Optional request parameters including MCP metadata
            session_manager: Optional session manager for session-backed interactive runs
            harness_session: Optional harness session that owns this interactive run
            live: Require a capable interactive terminal.
            live_mode: Require a terminal and override the layout (fullscreen or scrollback).

        Returns:
            The result of the interactive session
        """
        target_name = self.resolve_target_agent_name(agent_name)
        if target_name is None:
            raise ValueError("No agents provided!")

        # Don't delegate to the agent's own prompt method - use our implementation
        # The agent's prompt method doesn't fully support switching between agents

        available_names = self.visible_agent_names(force_include=agent_name)

        async def send_turn(message, agent_name, *, record_turn: bool) -> str:
            return await self._send_interactive_message(
                message,
                agent_name,
                request_params=request_params,
                record_turn=record_turn,
                session_manager=session_manager,
                harness_session=harness_session,
            )

        async def send_wrapper(message, agent_name) -> str:
            if session_manager is not None and session_manager.current_session is not None:
                prompt_text = session_manager.current_session.set_last_user_prompt(message)
                if prompt_text is not None:
                    from fast_agent.integrations.herdr_session import report_session

                    report_session(
                        session_manager.current_session,
                        agent=self._agent(agent_name),
                    )
            try:
                return await send_turn(message, agent_name, record_turn=True)
            finally:
                if session_manager is not None and session_manager.current_session is not None:
                    from fast_agent.integrations.herdr_session import report_session

                    report_session(
                        session_manager.current_session,
                        agent=self._agent(agent_name),
                    )

        async def quiet_send_wrapper(message, agent_name) -> str:
            return await send_turn(message, agent_name, record_turn=False)

        from fast_agent.config import get_settings
        from fast_agent.ui.live_mode import normalize_live_mode

        # A fresh global lookup may ignore the CLI's --config-path or --no-home
        # and open a different renderer from the one used by the startup picker.
        agent = self._agents[target_name]
        context = agent.context if isinstance(agent, _ContextBearing) else None
        settings = context.config if context and context.config is not None else get_settings()
        from fast_agent.ui.live.runner import run_live_interactive
        from fast_agent.ui.terminal_streams import supports_interactive_live

        terminal = supports_interactive_live()
        if live_mode is not None:
            live_mode = normalize_live_mode(live_mode)
        if live or live_mode is not None:
            if not terminal:
                raise ValueError("live interactive mode requires a non-dumb TTY stdin and stdout")
            if settings._quiet:
                raise ValueError("live interactive mode cannot be combined with quiet mode")
        return await run_live_interactive(
            prompt_provider=self,
            send_func=send_wrapper,
            quiet_send_func=quiet_send_wrapper,
            default_agent=target_name,
            available_agents=available_names,
            default_prompt=default_prompt,
            session_manager=session_manager,
            harness_session=harness_session,
            live_mode=live_mode or settings.tui.live_mode,
            settings=settings,
            plain=not terminal or settings._quiet,
        )

    async def _send_interactive_message(
        self,
        message: str | PromptMessage | PromptMessageExtended,
        agent_name: str | None,
        *,
        request_params: RequestParams | None,
        record_turn: bool,
        session_manager: "SessionManager | None" = None,
        harness_session: "HarnessSession | None" = None,
    ) -> str:
        sender = harness_session or self
        turn_start_indices = self._capture_turn_start_indices(agent_name) if record_turn else {}
        try:
            result = await sender.send(
                message, agent_name=agent_name, request_params=request_params
            )
        except (AgentConfigError, ServerConfigError):
            raise
        except Exception as exc:
            logger.exception(
                "Interactive send failed",
                agent_name=agent_name,
                error=str(exc),
                error_type=type(exc).__name__,
            )
            raise RuntimeError(_extract_interactive_error_detail(exc)) from exc

        if not record_turn:
            return result

        self.complete_user_turn(agent_name, turn_start_indices)
        if display_usage_enabled():
            manager = session_manager or (
                harness_session.session_manager if harness_session else None
            )
            current = manager.current_session if manager else None
            session_id = current.session_id if current else None
            if session_id is None and harness_session is not None:
                session_id = harness_session.id or None
            await self._show_plugin_post_user_turn(
                agent_name, turn_start_indices, session_id=session_id
            )
        return result

    async def _show_plugin_post_user_turn(
        self,
        agent_name: str | None,
        turn_start_indices: Mapping[str, int],
        *,
        session_id: str | None = None,
    ) -> None:
        if agent_name is None or not self._plugin_post_user_turn:
            return
        agent = self._agents.get(agent_name)
        if agent is None:
            return

        from fast_agent.integrations.herdr_lifecycle import report_session_usage
        from fast_agent.plugins.post_user_turn import run_plugin_post_user_turn
        from fast_agent.types.conversation_summary import split_into_turns
        from fast_agent.ui.turn_usage_display import (
            display_plugin_post_user_turn,
            display_plugin_post_user_turn_images,
        )

        turn_usage, session_usage = self._collect_plugin_usage(agent, turn_start_indices)
        display = getattr(agent, "display", None)
        show_line = getattr(display, "show_plugin_post_user_turn", display_plugin_post_user_turn)
        show_images = getattr(
            display, "show_plugin_post_user_turn_images", display_plugin_post_user_turn_images
        )
        # The last turn, not a start offset: poll folding rewrites history mid-turn.
        turns = split_into_turns(agent.message_history)
        await run_plugin_post_user_turn(
            self._plugin_post_user_turn,
            agent_name=agent_name,
            turn_usage=turn_usage,
            session_usage=session_usage,
            config=self._plugin_config,
            display=show_line,
            report_session_usage=report_session_usage,
            display_images=partial(show_images, settings=self._configured_terminal_images(agent)),
            turn_messages=tuple(turns[-1]) if turns else (),
            session_id=session_id,
            core_rendered=frozenset({"usage", "cost", "perf"}),
        )

    @staticmethod
    def _usage_slices(
        agent: AgentProtocol, turn_start_indices: Mapping[str, int]
    ) -> Generator[tuple[str, Sequence[TurnUsage], Sequence[TurnUsage]]]:
        """Yield the user turn and session attempts once per usage accumulator."""
        targets = (
            [*agent.fan_out_agents, agent.fan_in_agent] if _is_parallel_agent(agent) else [agent]
        )
        seen: set[int] = set()
        for target in targets:
            if target is None:
                continue
            accumulator = target.usage_accumulator
            if accumulator is None or id(accumulator) in seen:
                continue
            seen.add(id(accumulator))
            start = turn_start_indices.get(target.name)
            yield (
                target.name,
                accumulator.turns[start:] if start is not None else (),
                accumulator.turns,
            )

    def _collect_plugin_usage(
        self, agent: AgentProtocol, turn_start_indices: Mapping[str, int]
    ) -> tuple[tuple[TurnUsage, ...], tuple[TurnUsage, ...]]:
        turn_usage: list[TurnUsage] = []
        session_usage: list[TurnUsage] = []
        for _, turn, session in self._usage_slices(agent, turn_start_indices):
            turn_usage.extend(turn)
            session_usage.extend(session)
        return tuple(turn_usage), tuple(session_usage)

    def _capture_turn_start_indices(self, agent_name: str | None) -> dict[str, int]:
        """Capture usage accumulator turn indices for a user-initiated turn."""
        if agent_name is None:
            return {}
        agent = self._agents.get(agent_name)
        if not agent:
            return {}

        indices: dict[str, int] = {}

        def record(target: AgentProtocol) -> None:
            accumulator = target.usage_accumulator
            if accumulator is not None:
                indices[target.name] = len(accumulator.turns)
            if isinstance(target, _SubagentUsageAgent):
                indices[f"{target.name}{_SUBAGENT_TURN_INDEX_SUFFIX}"] = len(
                    target.subagent_usage_accumulator.turns
                )

        if _is_parallel_agent(agent):
            for child_agent in agent.fan_out_agents:
                record(child_agent)
            record(agent.fan_in_agent)
        else:
            record(agent)

        return indices

    def capture_user_turn_start(self, agent_name: str | None) -> dict[str, int]:
        """Capture provider-attempt offsets before a top-level user turn."""
        return self._capture_turn_start_indices(agent_name)

    def complete_user_turn(
        self,
        agent_name: str | None,
        turn_start_indices: Mapping[str, int],
    ) -> UserTurnUsage | None:
        """Snapshot and retain one completed top-level user turn."""
        if agent_name is None:
            return None
        agent = self._agents.get(agent_name)
        if agent is None:
            return None

        attempts: list[TurnUsage] = []
        ledgers: list[UsageLedger] = []
        parallel = _is_parallel_agent(agent)
        for name, turn, _ in self._usage_slices(agent, turn_start_indices):
            attempts.extend(turn)
            if parallel and turn:
                ledgers.append(UsageLedger(label=name, attempts=self._snapshot_attempts(turn)))
        if not attempts:
            return None
        if not parallel and isinstance(agent, _SubagentUsageAgent):
            start = turn_start_indices.get(f"{agent.name}{_SUBAGENT_TURN_INDEX_SUFFIX}")
            if start is not None:
                ledger_attempts = self._snapshot_attempts(
                    agent.subagent_usage_accumulator.turns[start:]
                )
                if ledger_attempts:
                    ledgers.append(UsageLedger(label="subagents", attempts=ledger_attempts))

        completed = UserTurnUsage(
            agent_name=agent_name,
            attempts=self._snapshot_attempts(attempts),
            ledgers=tuple(ledgers),
        )
        self._user_turn_usage.append(completed)
        return completed

    @staticmethod
    def _snapshot_attempts(attempts: Sequence[TurnUsage]) -> tuple[TurnUsage, ...]:
        return tuple(attempt.model_copy(deep=True) for attempt in attempts)

    @staticmethod
    def _configured_terminal_images(agent: AgentProtocol) -> TerminalImageSettings:
        from fast_agent.config import get_settings

        context = agent.context if isinstance(agent, _ContextBearing) else None
        if context is not None and context.config is not None:
            return context.config.logger.terminal_images
        return get_settings().logger.terminal_images
