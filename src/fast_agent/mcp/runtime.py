"""In-process MCP management and the legacy callback boundary."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from fast_agent.mcp.server_lifecycle import ServerInventory, ServerPhase
from fast_agent.utils.collections import unique_preserve_order

if TYPE_CHECKING:
    from fast_agent.config import MCPServerSettings
    from fast_agent.mcp.mcp_aggregator import MCPAttachOptions, MCPAttachResult, MCPDetachResult
    from fast_agent.mcp.types import McpAgentProtocol


class McpRuntime(Protocol):
    async def inventory(self, agent_name: str) -> ServerInventory: ...

    async def attach(
        self,
        agent_name: str,
        server_key: str,
        config: MCPServerSettings | None = None,
        options: MCPAttachOptions | None = None,
    ) -> MCPAttachResult: ...

    async def detach(self, agent_name: str, server_key: str) -> MCPDetachResult: ...


class AgentMcpRuntime:
    """Resolve the current agent on every operation, even across reloads."""

    def __init__(
        self, resolve_agent: Callable[[str], McpAgentProtocol], *, interactive: bool = True
    ) -> None:
        self._resolve_agent = resolve_agent
        self._interactive = interactive

    async def inventory(self, agent_name: str) -> ServerInventory:
        return self._resolve_agent(agent_name).aggregator.mcp_server_inventory()

    async def attach(
        self,
        agent_name: str,
        server_key: str,
        config: MCPServerSettings | None = None,
        options: MCPAttachOptions | None = None,
    ) -> MCPAttachResult:
        from fast_agent.core.instruction_refresh import rebuild_agent_instruction

        agent = self._resolve_agent(agent_name)
        if config is None and agent.aggregator.is_unselected_runtime_server(server_key):
            raise ValueError(f"Server '{server_key}' not found in registry")
        if not self._interactive:
            from fast_agent.mcp.mcp_aggregator import MCPAttachOptions

            options = replace(
                options or MCPAttachOptions(),
                trigger_oauth=False,
                oauth_event_handler=None,
                allow_oauth_paste_fallback=False,
            )
        result = await agent.attach_mcp_server(
            server_name=server_key, server_config=config, options=options
        )
        if result.attached:
            await rebuild_agent_instruction(agent)
        return result

    async def detach(self, agent_name: str, server_key: str) -> MCPDetachResult:
        from fast_agent.core.instruction_refresh import rebuild_agent_instruction

        agent = self._resolve_agent(agent_name)
        result = await agent.detach_mcp_server(server_key)
        if result.detached:
            await rebuild_agent_instruction(agent)
        return result


McpAttachCallback = Callable[
    [str, str, "MCPServerSettings | None", "MCPAttachOptions | None"], Awaitable["MCPAttachResult"]
]
McpDetachCallback = Callable[[str, str], Awaitable["MCPDetachResult"]]
McpListCallback = Callable[[str], Awaitable[list[str]]]


def resolve_mcp_runtime(
    runtime: McpRuntime | None,
    *,
    attach: McpAttachCallback | None,
    detach: McpDetachCallback | None,
    list_attached: McpListCallback | None,
    list_detached: McpListCallback | None,
) -> McpRuntime:
    """Accept the old independent callbacks only at public construction boundaries."""
    if runtime is not None:
        if any(cb is not None for cb in (attach, detach, list_attached, list_detached)):
            raise ValueError("Choose an MCP runtime or legacy MCP callbacks, not both.")
        return runtime
    return CallbackMcpRuntime(
        attach_mcp_server_callback=attach,
        detach_mcp_server_callback=detach,
        list_attached_mcp_servers_callback=list_attached,
        list_configured_detached_mcp_servers_callback=list_detached,
    )


def _require_callback[T](callback: T | None, operation: str) -> T:
    if callback is None:
        raise RuntimeError(f"{operation} is not available.")
    return callback


class McpInventoryUnavailable(RuntimeError):
    """A legacy host cannot list active MCP connections."""


@dataclass(kw_only=True, slots=True)
class CallbackMcpRuntime:
    """Adapt hosts that only expose the old independent operations."""

    attach_mcp_server_callback: McpAttachCallback | None = None
    detach_mcp_server_callback: McpDetachCallback | None = None
    list_attached_mcp_servers_callback: McpListCallback | None = None
    list_configured_detached_mcp_servers_callback: McpListCallback | None = None
    inventory_callback: Callable[[str], Awaitable[ServerInventory]] | None = None

    async def inventory(self, agent_name: str) -> ServerInventory:
        if self.inventory_callback is not None:
            return await self.inventory_callback(agent_name)
        if self.list_attached_mcp_servers_callback is None:
            raise McpInventoryUnavailable("Runtime MCP server listing is not available.")
        attached = await self.list_attached_mcp_servers_callback(agent_name)
        # Legacy hosts may not support listing detached definitions.
        detached: list[str] = []
        if self.list_configured_detached_mcp_servers_callback is not None:
            with suppress(Exception):
                detached = await self.list_configured_detached_mcp_servers_callback(agent_name)
        return ServerInventory.from_names(attached=attached, detached=detached)

    async def attach(
        self,
        agent_name: str,
        server_key: str,
        config: MCPServerSettings | None = None,
        options: MCPAttachOptions | None = None,
    ) -> MCPAttachResult:
        callback = _require_callback(
            self.attach_mcp_server_callback, "Runtime MCP server attachment"
        )
        return await callback(agent_name, server_key, config, options)

    async def detach(self, agent_name: str, server_key: str) -> MCPDetachResult:
        callback = _require_callback(
            self.detach_mcp_server_callback, "Runtime MCP server detachment"
        )
        return await callback(agent_name, server_key)


async def attached_names(runtime: McpRuntime, agent_name: str) -> list[str]:
    if isinstance(runtime, CallbackMcpRuntime):
        callback = _require_callback(
            runtime.list_attached_mcp_servers_callback, "Runtime MCP server listing"
        )
        return await callback(agent_name)
    inventory = await runtime.inventory(agent_name)
    # The old list placed local attachments before provider-managed servers.
    return unique_preserve_order(
        server.name
        for phase in (ServerPhase.ATTACHED, ServerPhase.PROVIDER)
        for server in inventory.attached
        if server.phase is phase
    )


async def detached_names(runtime: McpRuntime, agent_name: str) -> list[str]:
    if isinstance(runtime, CallbackMcpRuntime):
        callback = _require_callback(
            runtime.list_configured_detached_mcp_servers_callback, "Configured MCP server listing"
        )
        return await callback(agent_name)
    inventory = await runtime.inventory(agent_name)
    return sorted(server.label for server in inventory.attachable)
