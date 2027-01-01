"""
ACP Tool Permission Adapter

Bridges ACPToolPermissionManager to the MCP ToolPermissionHandler protocol,
allowing ACP permission checking to be injected into the MCP aggregator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from fast_agent.acp.tool_permissions import ACPToolPermissionManager
from fast_agent.mcp.common import create_namespaced_name
from fast_agent.mcp.tool_permission_handler import ToolPermissionHandler, ToolPermissionResult

if TYPE_CHECKING:
    from pathlib import Path

    from acp import AgentSideConnection

    from fast_agent.acp.permission_store import PermissionStore


class _ToolCallReservation(Protocol):
    async def ensure_tool_call_exists(
        self,
        tool_use_id: str,
        tool_name: str,
        server_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> str: ...


class ACPToolPermissionAdapter(ToolPermissionHandler):
    """
    Adapts ACPToolPermissionManager to implement the ToolPermissionHandler protocol.

    This adapter translates between the ACP-specific permission types and the
    generic MCP permission handler interface.
    """

    requires_tool_use_id = True
    # Host filesystem access must go through a permission-checked tool call.
    requires_routed_file_access = True

    def __init__(
        self,
        connection: AgentSideConnection,
        session_id: str,
        store: PermissionStore | None = None,
        cwd: str | Path | None = None,
        tool_handler: _ToolCallReservation | None = None,
        *,
        persist: bool = True,
    ) -> None:
        """
        Initialize the adapter.

        Args:
            connection: The ACP connection to send permission requests on
            session_id: The ACP session ID
            store: Optional PermissionStore for persistence
            cwd: Working directory for the store (only used if store not provided)
            tool_handler: Optional tool progress manager for toolCallId reservation
            persist: Whether to consult and offer to save persistent approvals
        """
        self._tool_handler = tool_handler
        self._manager = ACPToolPermissionManager(
            connection=connection,
            session_id=session_id,
            store=store,
            cwd=cwd,
            persist=persist,
        )

    @property
    def manager(self) -> ACPToolPermissionManager:
        """Access the underlying permission manager."""
        return self._manager

    async def check_permission(
        self,
        tool_name: str,
        server_name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
    ) -> ToolPermissionResult:
        """
        Check if tool execution is permitted.

        Delegates to ACPToolPermissionManager and converts the result
        to ToolPermissionResult.

        Args:
            tool_name: Name of the tool to execute
            server_name: Name of the MCP server providing the tool
            arguments: Tool arguments
            tool_use_id: LLM's tool use ID

        Returns:
            ToolPermissionResult indicating whether execution is allowed
        """
        tool_call_id = None
        if tool_use_id and self._tool_handler:
            tool_call_id = await self._tool_handler.ensure_tool_call_exists(
                tool_use_id, tool_name, server_name, arguments
            )

        result = await self._manager.check_permission(
            tool_name=tool_name,
            server_name=server_name,
            arguments=arguments,
            tool_call_id=tool_call_id,
        )

        namespaced_tool_name = create_namespaced_name(server_name, tool_name)

        # Convert PermissionResult to ToolPermissionResult
        if result.is_cancelled:
            return ToolPermissionResult.cancelled()
        if result.allowed:
            return ToolPermissionResult(allowed=True, remember=result.remember)

        # Distinguish between one-time and persistent rejection for clearer UX
        if result.remember:
            error_message = (
                f"The user has permanently declined permission to use this tool: "
                f"{namespaced_tool_name}"
            )
        else:
            error_message = (
                f"The user has declined permission to use this tool: {namespaced_tool_name}"
            )

        return ToolPermissionResult(
            allowed=False,
            remember=result.remember,
            error_message=error_message,
        )

    async def clear_session_cache(self) -> None:
        """Clear the session-level permission cache."""
        await self._manager.clear_session_cache()
