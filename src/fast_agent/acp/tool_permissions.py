"""
ACP Tool Call Permissions

Provides a permission handler that requests tool execution permission from the ACP client.
This follows the same pattern as elicitation handlers but for tool execution authorization.

Key features:
- Requests user permission before tool execution via ACP session/request_permission
- Supports persistent permissions (allow_always, reject_always) stored in the fast-agent home
- Fail-safe: defaults to DENY on any error
- In-memory caching for remembered permissions within a session
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from acp.schema import (
    AllowedOutcome,
    ContentToolCallContent,
    DeniedOutcome,
    PermissionOption,
    RequestPermissionResponse,
    TextContentBlock,
    ToolCallUpdate,
)

from fast_agent.acp.permission_store import (
    PermissionDecision,
    PermissionEntry,
    PermissionResult,
    PermissionStore,
)
from fast_agent.acp.tool_call_context import get_acp_tool_call_meta
from fast_agent.acp.tool_kind_inference import infer_tool_kind
from fast_agent.acp.tool_titles import build_tool_title, permission_preview, tool_call_locations
from fast_agent.core.logging.logger import get_logger

if TYPE_CHECKING:
    from pathlib import Path

    from acp import AgentSideConnection

logger = get_logger(__name__)


def _permission_options(*, persist: bool) -> list[PermissionOption]:
    options = [
        PermissionOption(
            option_id="allow_once",
            kind="allow_once",
            name="Allow Once",
        ),
        PermissionOption(
            option_id="allow_always",
            kind="allow_always",
            name="Always Allow This Tool",
        ),
        PermissionOption(
            option_id="reject_once",
            kind="reject_once",
            name="Reject Once",
        ),
        PermissionOption(
            option_id="reject_always",
            kind="reject_always",
            name="Never Allow This Tool",
        ),
    ]
    if not persist:
        return [option for option in options if option.kind in ("allow_once", "reject_once")]
    return options


class ACPToolPermissionManager:
    """
    Manages tool execution permission requests via ACP.

    This class requests permission from the ACP client before executing tools.

    Features:
    - Checks persistent permissions from PermissionStore first
    - Falls back to ACP client permission request
    - Caches session-level permissions in memory
    - Fail-safe: defaults to DENY on any error
    """

    def __init__(
        self,
        connection: AgentSideConnection,
        session_id: str,
        store: PermissionStore | None = None,
        cwd: str | Path | None = None,
        *,
        persist: bool = True,
    ) -> None:
        """
        Initialize the permission manager.

        Args:
            connection: The ACP connection to send permission requests on
            session_id: The ACP session ID
            store: Optional PermissionStore for persistence (created if not provided)
            cwd: Working directory for the store (only used if store not provided)
            persist: Whether to consult and offer to save persistent approvals
        """
        self._connection = connection
        self._session_id = session_id
        self._store = (store or PermissionStore(cwd=cwd)) if persist else None
        # In-memory cache for session-level permissions (cleared on session end)
        self._session_cache: dict[PermissionEntry, bool] = {}
        self._session_cache_generation = self._store.generation if self._store is not None else 0
        self._lock = asyncio.Lock()

    @property
    def permissions_path(self) -> Path | None:
        return self._store.file_path if self._store is not None else None

    def _get_permission_key(self, tool_name: str, server_name: str) -> PermissionEntry:
        """Get a unique key for remembering permissions."""
        return PermissionEntry(server_name=server_name, tool_name=tool_name)

    async def check_permission(
        self,
        tool_name: str,
        server_name: str,
        arguments: dict[str, Any] | None = None,
        tool_call_id: str | None = None,
    ) -> PermissionResult:
        """
        Check if tool execution is permitted.

        When persistence is enabled, check cached and stored decisions before
        asking the ACP client. One-time decisions are never remembered.

        Args:
            tool_name: Name of the tool to execute
            server_name: Name of the MCP server providing the tool
            arguments: Tool arguments
            tool_call_id: Optional tool call ID for tracking

        Returns:
            PermissionResult indicating whether execution is allowed
        """
        permission_key = self._get_permission_key(tool_name, server_name)

        try:
            if self._store is not None:
                remembered = await self._remembered_permission(self._store, permission_key)
                if remembered is not None:
                    return remembered

            return await self._request_permission_from_client(
                tool_name=tool_name,
                server_name=server_name,
                arguments=arguments,
                tool_call_id=tool_call_id,
                permission_key=permission_key,
            )

        except Exception as e:
            logger.error(
                f"Error checking tool permission: {e}",
                name="acp_tool_permission_error",
                exc_info=True,
            )
            # FAIL-SAFE: Default to DENY on any error
            return PermissionResult(allowed=False, remember=False)

    async def _remembered_permission(
        self, store: PermissionStore, permission_key: PermissionEntry
    ) -> PermissionResult | None:
        async with self._lock:
            if self._session_cache_generation != store.generation:
                self._session_cache.clear()
                self._session_cache_generation = store.generation
            if permission_key in self._session_cache:
                allowed = self._session_cache[permission_key]
                logger.debug(
                    f"Using session-cached permission for {permission_key.display_key}: {allowed}",
                    name="acp_tool_permission_session_cache",
                )
                return PermissionResult(allowed=allowed, remember=True)

        stored_decision = await store.get(permission_key.server_name, permission_key.tool_name)
        if stored_decision is None:
            return None
        allowed = stored_decision == PermissionDecision.ALLOW_ALWAYS
        logger.debug(
            f"Using stored permission for {permission_key.display_key}: {stored_decision.value}",
            name="acp_tool_permission_stored",
        )
        async with self._lock:
            self._session_cache[permission_key] = allowed
        return PermissionResult(allowed=allowed, remember=True)

    async def _request_permission_from_client(
        self,
        tool_name: str,
        server_name: str,
        arguments: dict[str, Any] | None,
        tool_call_id: str | None,
        permission_key: PermissionEntry,
    ) -> PermissionResult:
        """
        Request permission from the ACP client.

        Args:
            tool_name: Name of the tool
            server_name: Name of the server
            arguments: Tool arguments
            tool_call_id: Tool call ID
            permission_key: Cache key for this tool

        Returns:
            PermissionResult from the client
        """
        title = build_tool_title(tool_name=tool_name, server_name=server_name)

        # Some clients show content but not rawInput or locations when asking for consent.
        preview = permission_preview(tool_name, server_name, arguments)
        tool_kind = infer_tool_kind(tool_name, arguments)

        tool_call_id = tool_call_id or uuid4().hex
        tool_call = ToolCallUpdate(
            tool_call_id=tool_call_id,
            title=title,
            kind=tool_kind,
            status="pending",
            locations=tool_call_locations(tool_name, server_name, arguments),
            content=[ContentToolCallContent(content=TextContentBlock(text=preview))]
            if preview
            else None,
            raw_input=arguments,  # Include full arguments so client can display them
            field_meta=get_acp_tool_call_meta(),
        )

        options = _permission_options(persist=self._store is not None)

        try:
            logger.info(
                f"Requesting permission for {permission_key.display_key}",
                name="acp_tool_permission_request",
                tool_name=tool_name,
                server_name=server_name,
            )

            # Send permission request to client using flattened parameters
            response = await self._connection.request_permission(
                options=options,
                session_id=self._session_id,
                tool_call=tool_call,
            )

            # Handle response
            return await self._handle_permission_response(
                response, permission_key, {option.option_id for option in options}
            )

        except Exception as e:
            logger.error(
                "Error requesting tool permission from client",
                name="acp_tool_permission_request_error",
                error_type=type(e).__name__,
                tool_name=tool_name,
                server_name=server_name,
                session_id=self._session_id,
                tool_call_id=tool_call_id,
            )
            # FAIL-SAFE: Default to DENY on any error
            return PermissionResult(allowed=False, remember=False)

    async def _handle_permission_response(
        self,
        response: RequestPermissionResponse,
        permission_key: PermissionEntry,
        offered_options: set[str],
    ) -> PermissionResult:
        """
        Handle the permission response from the client.

        Args:
            response: The response from requestPermission
            permission_key: Cache key
            offered_options: Option IDs sent to the client

        Returns:
            PermissionResult based on client response
        """
        outcome = response.outcome
        if isinstance(outcome, DeniedOutcome):
            logger.info(
                f"Permission request cancelled for {permission_key.display_key}",
                name="acp_tool_permission_cancelled",
            )
            return PermissionResult.cancelled()

        if isinstance(outcome, AllowedOutcome):
            option_id = outcome.option_id
            if option_id in offered_options:
                if option_id == "allow_once":
                    return self._handle_once(permission_key, allowed=True)
                if option_id == "reject_once":
                    return self._handle_once(permission_key, allowed=False)
                if self._store is not None and option_id in ("allow_always", "reject_always"):
                    return await self._handle_always(
                        self._store, permission_key, allowed=option_id == "allow_always"
                    )

            logger.warning(
                f"Unadvertised permission option '{option_id}' for {permission_key.display_key}, defaulting to reject",
                name="acp_tool_permission_unknown_option",
            )
            return PermissionResult(allowed=False, remember=False)

        logger.warning(
            f"Unknown permission response format for {permission_key.display_key}, defaulting to reject",
            name="acp_tool_permission_unknown_format",
        )
        return PermissionResult(allowed=False, remember=False)

    def _handle_once(self, permission_key: PermissionEntry, *, allowed: bool) -> PermissionResult:
        if allowed:
            logger.info(
                f"Permission granted once for {permission_key.display_key}",
                name="acp_tool_permission_allow_once",
            )
            return PermissionResult.allow_once()
        logger.info(
            f"Permission rejected once for {permission_key.display_key}",
            name="acp_tool_permission_reject_once",
        )
        return PermissionResult.reject_once()

    async def _handle_always(
        self, store: PermissionStore, permission_key: PermissionEntry, *, allowed: bool
    ) -> PermissionResult:
        decision = PermissionDecision.ALLOW_ALWAYS if allowed else PermissionDecision.REJECT_ALWAYS
        await store.set(permission_key.server_name, permission_key.tool_name, decision)
        async with self._lock:
            self._session_cache[permission_key] = allowed
        if allowed:
            logger.info(
                f"Permission granted always for {permission_key.display_key}",
                name="acp_tool_permission_allow_always",
            )
            return PermissionResult.allow_always()
        logger.info(
            f"Permission rejected always for {permission_key.display_key}",
            name="acp_tool_permission_reject_always",
        )
        return PermissionResult.reject_always()

    async def clear_session_cache(self) -> None:
        """Clear the session-level permission cache."""
        async with self._lock:
            self._session_cache.clear()
            logger.debug(
                "Cleared session permission cache",
                name="acp_tool_permission_cache_cleared",
            )
