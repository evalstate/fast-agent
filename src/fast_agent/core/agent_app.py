"""
Direct AgentApp implementation for interacting with agents without proxies.
"""

from __future__ import annotations

import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeGuard, runtime_checkable

from rich.markup import escape

from fast_agent.core.default_agent import agent_is_default, resolve_default_agent_name
from fast_agent.core.exceptions import AgentConfigError, ServerConfigError
from fast_agent.core.logging.logger import get_logger
from fast_agent.llm.prompt_cache import (
    OPENAI_MINIMUM_CACHE_TTL_SECONDS,
    uses_openai_minimum_cache_ttl,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    UsageLedger,
    UsageSchema,
    UserTurnUsage,
    last_turn_usage,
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
    from fast_agent.command_actions import PluginCommandActionImage, PluginCommandActionSpec
    from fast_agent.config import MCPServerSettings, TerminalImageSettings
    from fast_agent.context import Context
    from fast_agent.core.harness import HarnessSession
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.llm.usage_tracking import TurnUsage, UsageAccumulator
    from fast_agent.mcp.mcp_aggregator import MCPAttachOptions, MCPAttachResult, MCPDetachResult
    from fast_agent.plugins.models import PluginPostUserTurnSpec
    from fast_agent.session.session_manager import ResumeSessionAgentsResult, SessionManager
    from fast_agent.types import PromptMessageExtended, RequestParams
    from fast_agent.ui.console_display import ConsoleDisplay
    from fast_agent.ui.interactive_prompt import PromptLoopResult
    from fast_agent.ui.turn_usage_display import (
        CacheTTLDisplay,
        NamedTurnUsageDisplay,
        TurnUsageDisplay,
    )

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


class InteractiveTurnFailure(RuntimeError):
    """Structured failure raised when an interactive turn fails after retries in live mode."""

    def __init__(self, *, detail: str, formatted_message: str) -> None:
        super().__init__(detail)
        self.detail: str = detail
        self.formatted_message: str = formatted_message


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


def _format_interactive_final_error(error: Exception) -> str:
    clean_detail = escape(_extract_interactive_error_detail(error))
    return (
        f"▲ **System Error:** The agent failed after repeated attempts.\n"
        f"Error details: {clean_detail}\n"
        f"\n*Your context is preserved. You can try sending the message again.*"
    )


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
        attach_mcp_server_callback: Callable[
            [str, str, "MCPServerSettings | None", "MCPAttachOptions | None"],
            Awaitable["MCPAttachResult"],
        ]
        | None = None,
        detach_mcp_server_callback: Callable[[str, str], Awaitable["MCPDetachResult"]]
        | None = None,
        list_attached_mcp_servers_callback: Callable[[str], Awaitable[list[str]]] | None = None,
        list_configured_detached_mcp_servers_callback: Callable[[str], Awaitable[list[str]]]
        | None = None,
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
        self._attach_mcp_server_callback = attach_mcp_server_callback
        self._detach_mcp_server_callback = detach_mcp_server_callback
        self._list_attached_mcp_servers_callback = list_attached_mcp_servers_callback
        self._list_configured_detached_mcp_servers_callback = (
            list_configured_detached_mcp_servers_callback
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
    ) -> PromptLoopResult:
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
        callback = _require_callback(
            self._attach_mcp_server_callback, "Runtime MCP server attachment"
        )
        return await callback(agent_name, server_name, server_config, options)

    async def detach_mcp_server(self, agent_name: str, server_name: str) -> "MCPDetachResult":
        """Detach an MCP server from a running MCP agent."""
        callback = _require_callback(
            self._detach_mcp_server_callback, "Runtime MCP server detachment"
        )
        return await callback(agent_name, server_name)

    async def list_attached_mcp_servers(self, agent_name: str) -> list[str]:
        """List MCP servers attached to a running MCP agent."""
        callback = _require_callback(
            self._list_attached_mcp_servers_callback, "Runtime MCP server listing"
        )
        return await callback(agent_name)

    async def list_configured_detached_mcp_servers(self, agent_name: str) -> list[str]:
        """List configured MCP servers that are not currently attached."""
        callback = _require_callback(
            self._list_configured_detached_mcp_servers_callback, "Configured MCP server listing"
        )
        return await callback(agent_name)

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

    def set_attach_mcp_server_callback(
        self,
        callback: Callable[
            [str, str, "MCPServerSettings | None", "MCPAttachOptions | None"],
            Awaitable["MCPAttachResult"],
        ]
        | None,
    ) -> None:
        """Update callback for attaching MCP servers at runtime."""
        self._attach_mcp_server_callback = callback

    def set_detach_mcp_server_callback(
        self,
        callback: Callable[[str, str], Awaitable["MCPDetachResult"]] | None,
    ) -> None:
        """Update callback for detaching MCP servers at runtime."""
        self._detach_mcp_server_callback = callback

    def set_list_attached_mcp_servers_callback(
        self,
        callback: Callable[[str], Awaitable[list[str]]] | None,
    ) -> None:
        """Update callback for listing attached MCP servers."""
        self._list_attached_mcp_servers_callback = callback

    def set_list_configured_detached_mcp_servers_callback(
        self,
        callback: Callable[[str], Awaitable[list[str]]] | None,
    ) -> None:
        """Update callback for listing configured detached MCP servers."""
        self._list_configured_detached_mcp_servers_callback = callback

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
    ) -> PromptLoopResult:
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
        live: bool | None = None,
        live_mode: Literal["fullscreen", "scrollback"] | None = None,
    ) -> PromptLoopResult:
        """
        Interactive prompt for sending messages with advanced features.

        Args:
            agent_name: Optional target agent name (uses default if not specified)
            default: Default message to use when user presses enter
            pretty_print_parallel: Enable clean parallel results display for parallel agents
            request_params: Optional request parameters including MCP metadata
            session_manager: Optional session manager for session-backed interactive runs
            harness_session: Optional harness session that owns this interactive run
            live: Override the configured renderer; False selects the legacy TUI.
            live_mode: Override the live layout (fullscreen or scrollback).

        Returns:
            The result of the interactive session
        """
        target_name = self.resolve_target_agent_name(agent_name)
        if target_name is None:
            raise ValueError("No agents provided!")

        # Don't delegate to the agent's own prompt method - use our implementation
        # The agent's prompt method doesn't fully support switching between agents

        available_names = self.visible_agent_names(force_include=agent_name)
        agent_types = self.visible_agent_types(force_include=agent_name)

        def current_session_id() -> str | None:
            if session_manager is not None and session_manager.current_session is not None:
                return session_manager.current_session.session_id
            if harness_session is not None:
                harness_manager = harness_session.session_manager
                if harness_manager is not None and harness_manager.current_session is not None:
                    return harness_manager.current_session.session_id
                return harness_session.id or None
            return None

        async def send_with_error_handling(
            message,
            agent_name,
            *,
            show_usage: bool,
            reraise_turn_failure: bool = False,
        ) -> str:
            if harness_session is not None:
                try:
                    turn_start_indices = self._capture_turn_start_indices(agent_name)
                    result = await harness_session.send(
                        message,
                        agent_name=agent_name,
                        request_params=request_params,
                    )
                    if show_usage:
                        self.complete_user_turn(agent_name, turn_start_indices)
                    if show_usage and display_usage_enabled():
                        self._show_turn_usage(agent_name, turn_start_indices)
                        await self._show_plugin_post_user_turn(
                            agent_name, turn_start_indices, session_id=current_session_id()
                        )
                    return result
                except Exception as e:
                    if isinstance(e, (KeyboardInterrupt, AgentConfigError, ServerConfigError)):
                        raise

                    logger.exception(
                        "Agent failed after repeated attempts",
                        agent_name=agent_name,
                        error=str(e),
                        error_type=type(e).__name__,
                    )
                    formatted = _format_interactive_final_error(e)
                    if reraise_turn_failure:
                        raise InteractiveTurnFailure(
                            detail=_extract_interactive_error_detail(e),
                            formatted_message=formatted,
                        ) from e
                    return formatted

            return await self._send_interactive_message(
                message,
                agent_name,
                request_params=request_params,
                show_usage=show_usage,
                session_manager=session_manager,
                reraise_turn_failure=reraise_turn_failure,
            )

        async def _send_with_session_reporting(
            message, agent_name, *, reraise_turn_failure: bool
        ) -> str:
            if session_manager is not None and session_manager.current_session is not None:
                prompt_text = session_manager.current_session.set_last_user_prompt(message)
                if prompt_text is not None:
                    from fast_agent.integrations.herdr_session import report_session

                    report_session(
                        session_manager.current_session,
                        agent=self._agent(agent_name),
                    )
            try:
                return await send_with_error_handling(
                    message,
                    agent_name,
                    show_usage=True,
                    reraise_turn_failure=reraise_turn_failure,
                )
            finally:
                if session_manager is not None and session_manager.current_session is not None:
                    from fast_agent.integrations.herdr_session import report_session

                    report_session(
                        session_manager.current_session,
                        agent=self._agent(agent_name),
                    )

        async def send_wrapper(message, agent_name) -> str:
            return await _send_with_session_reporting(
                message, agent_name, reraise_turn_failure=False
            )

        async def live_send_wrapper(message, agent_name) -> str:
            return await _send_with_session_reporting(
                message, agent_name, reraise_turn_failure=True
            )

        async def quiet_send_wrapper(message, agent_name) -> str:
            return await send_with_error_handling(message, agent_name, show_usage=False)

        from fast_agent.config import get_settings

        # A fresh global lookup may ignore the CLI's --config-path or --no-home
        # and open a different renderer from the one used by the startup picker.
        agent = self._agents[target_name]
        context = agent.context if isinstance(agent, _ContextBearing) else None
        settings = context.config if context and context.config is not None else get_settings()
        tui_settings = settings.tui
        use_live = tui_settings.live if live is None else live
        if use_live:
            import os
            import sys

            is_interactive_tty = (
                sys.stdin.isatty()
                and sys.stdout.isatty()
                and os.environ.get("TERM", "").lower() != "dumb"
            )
            if not is_interactive_tty:
                if live is True:
                    raise ValueError(
                        "live interactive mode requires a non-dumb TTY stdin and stdout"
                    )
                use_live = False

        if use_live:
            from fast_agent.ui.live.runner import run_live_interactive

            resolved_mode: Literal["fullscreen", "scrollback"] = (
                live_mode if live_mode is not None else tui_settings.live_mode
            )
            return await run_live_interactive(
                prompt_provider=self,
                send_func=live_send_wrapper,
                quiet_send_func=quiet_send_wrapper,
                default_agent=target_name,
                available_agents=available_names,
                agent_types=agent_types,
                pinned_agent=agent_name,
                default_prompt=default_prompt,
                session_manager=session_manager,
                harness_session=harness_session,
                live_mode=resolved_mode,
                settings=settings,
            )

        from fast_agent.ui.interactive_prompt import InteractivePrompt

        prompt = InteractivePrompt(agent_types=agent_types)
        return await prompt.prompt_loop(
            send_func=send_wrapper,
            quiet_send_func=quiet_send_wrapper,
            default_agent=target_name,  # Pass the agent name, not the agent object
            available_agents=available_names,
            prompt_provider=self,  # Pass self as the prompt provider
            pinned_agent=agent_name,
            default=default_prompt,
            session_manager=session_manager,
        )

    async def _send_interactive_message(
        self,
        message: str | PromptMessage | PromptMessageExtended,
        agent_name: str | None,
        *,
        request_params: RequestParams | None,
        show_usage: bool,
        session_id: str | None = None,
        session_manager: "SessionManager | None" = None,
        reraise_turn_failure: bool = False,
    ) -> str:
        try:
            # The LLM layer will handle the 10s/20s/30s retries internally.
            turn_start_indices = self._capture_turn_start_indices(agent_name)
            turn_started_mono = time.perf_counter()
            result = await self.send(message, agent_name, request_params)
            turn_wall_s = max(0.001, time.perf_counter() - turn_started_mono)
            if show_usage:
                self.complete_user_turn(agent_name, turn_start_indices)
            if show_usage and display_usage_enabled():
                resolved_session_id = session_id
                if (
                    resolved_session_id is None
                    and session_manager is not None
                    and session_manager.current_session is not None
                ):
                    resolved_session_id = session_manager.current_session.session_id
                self._show_turn_usage(
                    agent_name,
                    turn_start_indices,
                    wall_time_s=turn_wall_s,
                    session_manager=session_manager,
                )
                await self._show_plugin_post_user_turn(
                    agent_name, turn_start_indices, session_id=resolved_session_id
                )
            return result
        except Exception as e:
            # If we catch an exception here, it means all retries failed.
            if isinstance(e, (KeyboardInterrupt, AgentConfigError, ServerConfigError)):
                raise

            logger.exception(
                "Agent failed after repeated attempts",
                agent_name=agent_name,
                error=str(e),
                error_type=type(e).__name__,
            )
            formatted = _format_interactive_final_error(e)
            if reraise_turn_failure:
                raise InteractiveTurnFailure(
                    detail=_extract_interactive_error_detail(e),
                    formatted_message=formatted,
                ) from e
            return formatted

    def _show_turn_usage(
        self,
        agent_name: str | None,
        turn_start_indices: dict[str, int] | None = None,
        *,
        wall_time_s: float | None = None,
        session_manager: "SessionManager | None" = None,
    ) -> None:
        """Show subtle usage information after each turn."""
        if agent_name is None:
            return
        agent = self._agents.get(agent_name)
        if not agent:
            return
        if getattr(getattr(agent, "display", None), "consumes_streamed_assistant_message", False):
            return

        if _is_parallel_agent(agent):
            self._show_parallel_agent_usage(agent, turn_start_indices or {})
        else:
            self._show_regular_agent_usage(
                agent,
                turn_start_indices or {},
                wall_time_s=wall_time_s,
                session_manager=session_manager,
            )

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
        terminal_image_settings = self._configured_terminal_images(agent)
        agent_display = getattr(agent, "display", None)
        is_live_display = bool(getattr(agent_display, "consumes_streamed_assistant_message", False))
        live_post_turn_line = getattr(agent_display, "show_plugin_post_user_turn", None)
        live_post_turn_images = getattr(agent_display, "show_plugin_post_user_turn_images", None)

        def _noop_line(_line: str) -> None:
            return None

        def _noop_images(_images: Sequence[PluginCommandActionImage]) -> None:
            return None

        def _live_images(images: Sequence[PluginCommandActionImage]) -> None:
            assert callable(live_post_turn_images)
            live_post_turn_images(images, settings=terminal_image_settings)

        def _classic_images(images: Sequence[PluginCommandActionImage]) -> None:
            display_plugin_post_user_turn_images(images, settings=terminal_image_settings)

        if callable(live_post_turn_line):
            plugin_display_cb = live_post_turn_line
        elif is_live_display:
            plugin_display_cb = _noop_line
        else:
            plugin_display_cb = display_plugin_post_user_turn

        if callable(live_post_turn_images):
            plugin_images_cb = _live_images
        elif is_live_display:
            plugin_images_cb = _noop_images
        else:
            plugin_images_cb = _classic_images
        # The last turn, not a start offset: poll folding rewrites history mid-turn.
        turns = split_into_turns(agent.message_history)
        await run_plugin_post_user_turn(
            self._plugin_post_user_turn,
            agent_name=agent_name,
            turn_usage=turn_usage,
            session_usage=session_usage,
            config=self._plugin_config,
            display=plugin_display_cb,
            report_session_usage=report_session_usage,
            display_images=plugin_images_cb,
            turn_messages=tuple(turns[-1]) if turns else (),
            session_id=session_id,
            core_rendered=frozenset({"usage", "cost", "perf"}),
        )

    @staticmethod
    def _collect_plugin_usage(
        agent: AgentProtocol,
        turn_start_indices: Mapping[str, int],
    ) -> tuple[tuple[TurnUsage, ...], tuple[TurnUsage, ...]]:
        targets = (
            [*agent.fan_out_agents, agent.fan_in_agent] if _is_parallel_agent(agent) else [agent]
        )
        seen: set[int] = set()
        turn_usage: list[TurnUsage] = []
        session_usage: list[TurnUsage] = []
        for target in targets:
            if target is None:
                continue
            accumulator = target.usage_accumulator
            if accumulator is None or id(accumulator) in seen:
                continue
            seen.add(id(accumulator))
            session_usage.extend(accumulator.turns)
            start = turn_start_indices.get(target.name)
            if start is not None:
                turn_usage.extend(accumulator.turns[start:])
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

        attempts, _session = self._collect_plugin_usage(agent, turn_start_indices)
        if not attempts:
            return None

        ledgers: list[UsageLedger] = []
        if _is_parallel_agent(agent):
            seen: set[int] = set()
            for target in [*agent.fan_out_agents, agent.fan_in_agent]:
                accumulator = target.usage_accumulator
                if accumulator is None or id(accumulator) in seen:
                    continue
                seen.add(id(accumulator))
                start = turn_start_indices.get(target.name)
                if start is None:
                    continue
                ledger_attempts = self._snapshot_attempts(accumulator.turns[start:])
                if ledger_attempts:
                    ledgers.append(UsageLedger(label=target.name, attempts=ledger_attempts))
        elif isinstance(agent, _SubagentUsageAgent):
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

    def _show_regular_agent_usage(
        self,
        agent: AgentProtocol,
        turn_start_indices: dict[str, int],
        *,
        wall_time_s: float | None = None,
        session_manager: "SessionManager | None" = None,
    ) -> None:
        """Show usage for a regular (non-parallel) agent."""
        from fast_agent.ui.turn_usage_display import (
            display_regular_turn_usage,
            display_regular_turn_usage_with_subagents,
        )

        usage = self._collect_agent_turn_usage(
            agent,
            turn_start_indices.get(agent.name),
            wall_time_s=wall_time_s,
            session_manager=session_manager,
        )
        if usage is None:
            return

        subagent_usage = self._collect_subagent_turn_usage(
            agent,
            turn_start_indices.get(f"{agent.name}{_SUBAGENT_TURN_INDEX_SUFFIX}"),
        )
        if subagent_usage is None:
            display_regular_turn_usage(usage)
        else:
            display_regular_turn_usage_with_subagents(usage, subagent_usage)

    def _collect_subagent_turn_usage(
        self,
        agent: AgentProtocol,
        turn_start_index: int | None,
    ) -> TurnUsageDisplay | None:
        if not isinstance(agent, _SubagentUsageAgent):
            return None
        return self._collect_accumulator_turn_usage(
            agent.subagent_usage_accumulator,
            turn_start_index,
            context_agent=None,
            fallback_to_last=False,
        )

    def _show_parallel_agent_usage(
        self, parallel_agent: ParallelAgent, turn_start_indices: dict[str, int]
    ) -> None:
        """Show usage for a parallel agent and its children."""
        from fast_agent.ui.turn_usage_display import (
            NamedTurnUsageDisplay,
            display_parallel_turn_usage,
        )

        children: list[NamedTurnUsageDisplay] = []

        for child_agent in parallel_agent.fan_out_agents:
            usage = self._collect_agent_turn_usage(
                child_agent, turn_start_indices.get(child_agent.name)
            )
            if usage:
                children.append(NamedTurnUsageDisplay(name=child_agent.name, usage=usage))

        if parallel_agent.fan_in_agent:
            usage = self._collect_agent_turn_usage(
                parallel_agent.fan_in_agent,
                turn_start_indices.get(parallel_agent.fan_in_agent.name),
            )
            if usage:
                children.append(
                    NamedTurnUsageDisplay(
                        name=parallel_agent.fan_in_agent.name,
                        usage=usage,
                    )
                )

        if children:
            display_parallel_turn_usage(children)

    def _collect_agent_turn_usage(
        self,
        agent: AgentProtocol,
        turn_start_index: int | None,
        *,
        wall_time_s: float | None = None,
        session_manager: "SessionManager | None" = None,
    ) -> TurnUsageDisplay | None:
        """Project canonical usage into the compact post-turn UI shape."""
        accumulator = agent.usage_accumulator
        if accumulator is None:
            return None
        return self._collect_accumulator_turn_usage(
            accumulator,
            turn_start_index,
            context_agent=agent,
            fallback_to_last=True,
            wall_time_s=wall_time_s,
            session_manager=session_manager,
        )

    def _collect_accumulator_turn_usage(
        self,
        accumulator: UsageAccumulator,
        turn_start_index: int | None,
        *,
        context_agent: AgentProtocol | None,
        fallback_to_last: bool,
        wall_time_s: float | None = None,
        session_manager: "SessionManager | None" = None,
    ) -> TurnUsageDisplay | None:
        from fast_agent.ui.turn_usage_display import TurnUsageDisplay

        turns = accumulator.turns
        if not turns:
            return None

        totals = last_turn_usage(accumulator, turn_start_index)
        if totals is not None:
            turn_slice = turns[turn_start_index:] if turn_start_index is not None else [turns[-1]]
            input_tokens = totals["prompt_tokens"]
            output_tokens = totals["completion_tokens"]
            tool_calls = totals["tool_calls"]
        else:
            if not fallback_to_last:
                return None
            last_turn = turns[-1]
            if last_turn.prompt.total is None or last_turn.completion.total is None:
                return None
            turn_slice = [last_turn]
            input_tokens = last_turn.prompt.total
            output_tokens = last_turn.completion.total
            tool_calls = last_turn.tool_calls

        has_cache_activity = any(
            (turn.prompt.cache_read or 0) > 0 or (turn.prompt.cache_write or 0) > 0
            for turn in turn_slice
        )
        cost_usd: float | None = None
        cost_status: Literal["priced", "partial", "unpriced", "free"] = "unpriced"
        cost_is_approx = False
        session_cost_usd: float | None = None
        session_cost_status: Literal["priced", "partial", "unpriced", "free"] = "unpriced"
        session_cost_is_approx = False
        try:
            from fast_agent.llm.pricing import aggregate_priced_attempts
            from fast_agent.session.subagent_runs import collect_hc_child_ledger_snapshots

            turn_priced = aggregate_priced_attempts(turn_slice)
            cost_usd = turn_priced.cost_usd
            cost_status = turn_priced.status
            cost_is_approx = turn_priced.is_approx

            if context_agent is not None:
                sub_turns: list[TurnUsage] = (
                    list(context_agent.subagent_usage_accumulator.turns)
                    if isinstance(context_agent, _SubagentUsageAgent)
                    else []
                )
                hc_turns: list[TurnUsage] = []
                if session_manager is not None:
                    for child in collect_hc_child_ledger_snapshots(
                        session_manager,
                        parent_agent_name=context_agent.name,
                    ):
                        hc_turns.extend(child.attempts)
                sess_priced = aggregate_priced_attempts([*turns, *sub_turns, *hc_turns])
                session_cost_usd = sess_priced.cost_usd
                session_cost_status = sess_priced.status
                session_cost_is_approx = sess_priced.is_approx
        except Exception:
            logger.debug("Failed to price Classic turn usage", exc_info=True)

        return TurnUsageDisplay(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tool_calls=tool_calls,
            cache_percentage=self._cached_prompt_percentage(turn_slice),
            cache_write_tokens=self._cache_write_tokens(turn_slice),
            context_percentage=(
                accumulator.context_usage_percentage if context_agent is not None else None
            ),
            cache_ttl=(
                self._cache_ttl_display(context_agent, turn_slice, has_cache_activity)
                if context_agent is not None
                else None
            ),
            wall_time_s=wall_time_s,
            cost_usd=cost_usd,
            cost_status=cost_status,
            cost_is_approx=cost_is_approx,
            session_cost_usd=session_cost_usd,
            session_cost_status=session_cost_status,
            session_cost_is_approx=session_cost_is_approx,
        )

    @staticmethod
    def _cached_prompt_percentage(turn_slice: list[TurnUsage]) -> float | None:
        cache_reads = [turn.prompt.cache_read for turn in turn_slice]
        prompt_totals = [turn.prompt.total for turn in turn_slice]
        if (
            any(value is None for value in cache_reads)
            or any(value is None for value in prompt_totals)
            or not prompt_totals
        ):
            return None

        prompt_total = sum(value for value in prompt_totals if value is not None)
        if prompt_total == 0:
            return None
        cache_read = sum(value for value in cache_reads if value is not None)
        return (cache_read / prompt_total) * 100

    @staticmethod
    def _cache_write_tokens(turn_slice: list[TurnUsage]) -> int | None:
        cache_writes = [turn.prompt.cache_write for turn in turn_slice]
        if not cache_writes or any(value is None for value in cache_writes):
            return None
        return sum(value for value in cache_writes if value is not None)

    def _cache_ttl_display(
        self,
        agent: AgentProtocol,
        turn_slice: list[TurnUsage],
        has_cache_activity: bool,
    ) -> CacheTTLDisplay | None:
        from fast_agent.ui.turn_usage_display import CacheTTLExpiry, CacheTTLMinimum

        accumulator = agent.usage_accumulator
        if accumulator is None:
            return None
        last_cache_activity = accumulator.last_cache_activity_time
        if not has_cache_activity or not last_cache_activity:
            return None

        if all(
            turn.provider in {Provider.OPENAI, Provider.RESPONSES, Provider.CODEX_RESPONSES}
            and turn.usage_schema is UsageSchema.OPENAI_RESPONSES
            and uses_openai_minimum_cache_ttl(turn.model)
            for turn in turn_slice
        ):
            return CacheTTLMinimum(seconds=OPENAI_MINIMUM_CACHE_TTL_SECONDS)

        cache_ttl = self._configured_cache_ttl(agent)
        if not cache_ttl:
            return None

        ttl_minutes = 60 if cache_ttl == "1h" else 5
        expiry = last_cache_activity + (ttl_minutes * 60)
        return CacheTTLExpiry(expires_at=expiry) if expiry > time.time() else None

    @staticmethod
    def _configured_terminal_images(agent: AgentProtocol) -> TerminalImageSettings:
        from fast_agent.config import get_settings

        context = agent.context if isinstance(agent, _ContextBearing) else None
        if context is not None and context.config is not None:
            return context.config.logger.terminal_images
        return get_settings().logger.terminal_images

    @staticmethod
    def _configured_cache_ttl(agent) -> str | None:
        llm = getattr(agent, "llm", None)
        resolved_model = getattr(llm, "resolved_model", None)
        cache_ttl = getattr(resolved_model, "cache_ttl", None)
        context = getattr(agent, "context", None)
        if context and context.config and context.config.anthropic:
            return context.config.anthropic.cache_ttl
        return cache_ttl
