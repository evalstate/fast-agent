"""Runtime capabilities exposed to plugin command actions."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from fast_agent.mcp import runtime as mcp

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.config import MCPServerSettings
    from fast_agent.mcp.mcp_aggregator import MCPAttachOptions, MCPAttachResult, MCPDetachResult


@dataclass(frozen=True, slots=True)
class PluginToolsState:
    """Effective tool-exposure state for an enabled plugin."""

    plugin_name: str
    enabled: bool
    tool_names: tuple[str, ...]
    config_path: "Path | None" = None


AttachMcpServerCallback = mcp.McpAttachCallback
DetachMcpServerCallback = mcp.McpDetachCallback
ListMcpServersCallback = mcp.McpListCallback
GetPluginToolsStateCallback = Callable[[str], Awaitable[PluginToolsState]]
SetPluginToolsEnabledCallback = Callable[[str, bool], Awaitable[PluginToolsState]]


class PluginRuntime(Protocol):
    """Stable live-runtime capabilities exposed to plugin command actions."""

    async def attach_mcp_server(
        self,
        *,
        server_name: str,
        agent_name: str | None = None,
        server_config: "MCPServerSettings | None" = None,
        options: "MCPAttachOptions | None" = None,
    ) -> "MCPAttachResult":
        """Attach an MCP server to a running MCP-capable agent and refresh instructions."""

    async def detach_mcp_server(
        self,
        *,
        server_name: str,
        agent_name: str | None = None,
    ) -> "MCPDetachResult":
        """Detach an MCP server from a running MCP-capable agent and refresh instructions."""

    async def list_attached_mcp_servers(
        self,
        *,
        agent_name: str | None = None,
    ) -> tuple[str, ...]:
        """List MCP servers attached to a running MCP-capable agent."""

    async def list_configured_detached_mcp_servers(
        self,
        *,
        agent_name: str | None = None,
    ) -> tuple[str, ...]:
        """List configured MCP servers that are not currently attached."""

    async def get_plugin_tools_state(
        self,
        *,
        plugin_name: str,
    ) -> PluginToolsState:
        """Inspect whether a plugin's tools are currently exposed to agents."""

    async def set_plugin_tools_enabled(
        self,
        *,
        plugin_name: str,
        enabled: bool,
    ) -> PluginToolsState:
        """Persist and immediately apply a plugin's tool-exposure state on live agents."""


@dataclass(frozen=True, slots=True)
class PluginRuntimeFacade:
    """Expose MCP runtime operations and plugin tool state to plugins."""

    current_agent_name: str
    attach_mcp_server_callback: AttachMcpServerCallback | None = None
    detach_mcp_server_callback: DetachMcpServerCallback | None = None
    list_attached_mcp_servers_callback: ListMcpServersCallback | None = None
    list_configured_detached_mcp_servers_callback: ListMcpServersCallback | None = None
    get_plugin_tools_state_callback: GetPluginToolsStateCallback | None = None
    set_plugin_tools_enabled_callback: SetPluginToolsEnabledCallback | None = None
    mcp_runtime: mcp.McpRuntime | None = field(default=None, kw_only=True, hash=False)
    _mcp_runtime: mcp.McpRuntime = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        runtime = mcp.resolve_mcp_runtime(
            self.mcp_runtime,
            attach=self.attach_mcp_server_callback,
            detach=self.detach_mcp_server_callback,
            list_attached=self.list_attached_mcp_servers_callback,
            list_detached=self.list_configured_detached_mcp_servers_callback,
        )
        object.__setattr__(self, "_mcp_runtime", runtime)

    def _target_agent_name(self, agent_name: str | None) -> str:
        return agent_name or self.current_agent_name

    async def _server_key(self, agent: str, name: str) -> str:
        # Plugins receive display names, but session overrides must use stable keys.
        if (
            isinstance(self._mcp_runtime, mcp.CallbackMcpRuntime)
            and self._mcp_runtime.inventory_callback is None
        ):
            return name
        # Unlike interactive input, plugin calls may already carry a registry key.
        inventory = await self._mcp_runtime.inventory(agent)
        server = inventory.resolve(name, selected=True) or inventory.resolve(name)
        return server.key if server else name

    async def attach_mcp_server(
        self,
        *,
        server_name: str,
        agent_name: str | None = None,
        server_config: "MCPServerSettings | None" = None,
        options: "MCPAttachOptions | None" = None,
    ) -> "MCPAttachResult":
        agent = self._target_agent_name(agent_name)
        key = (
            server_name if server_config is not None else await self._server_key(agent, server_name)
        )
        return await self._mcp_runtime.attach(agent, key, server_config, options)

    async def detach_mcp_server(
        self,
        *,
        server_name: str,
        agent_name: str | None = None,
    ) -> "MCPDetachResult":
        agent = self._target_agent_name(agent_name)
        return await self._mcp_runtime.detach(agent, await self._server_key(agent, server_name))

    async def list_attached_mcp_servers(
        self,
        *,
        agent_name: str | None = None,
    ) -> tuple[str, ...]:
        return tuple(
            await mcp.attached_names(self._mcp_runtime, self._target_agent_name(agent_name))
        )

    async def list_configured_detached_mcp_servers(
        self,
        *,
        agent_name: str | None = None,
    ) -> tuple[str, ...]:
        return tuple(
            await mcp.detached_names(self._mcp_runtime, self._target_agent_name(agent_name))
        )

    async def get_plugin_tools_state(
        self,
        *,
        plugin_name: str,
    ) -> PluginToolsState:
        if self.get_plugin_tools_state_callback is None:
            raise RuntimeError("Plugin tool state inspection is not available.")
        return await self.get_plugin_tools_state_callback(plugin_name)

    async def set_plugin_tools_enabled(
        self,
        *,
        plugin_name: str,
        enabled: bool,
    ) -> PluginToolsState:
        if self.set_plugin_tools_enabled_callback is None:
            raise RuntimeError("Plugin tool toggling is not available.")
        return await self.set_plugin_tools_enabled_callback(plugin_name, enabled)
