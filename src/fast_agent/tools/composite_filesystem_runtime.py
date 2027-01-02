from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mcp_types import CallToolResult, TextContent

from fast_agent.mcp.tool_result_metadata import set_fatal_tool_error
from fast_agent.tools.filesystem_tool_definitions import (
    READ_TEXT_FILE_TOOL_NAME,
    WRITE_TEXT_FILE_TOOL_NAME,
)
from fast_agent.tools.tool_sources import ACP_FILESYSTEM_TOOL_SOURCE
from fast_agent.utils.collections import unique_preserve_order

if TYPE_CHECKING:
    from mcp_types import Tool

    from fast_agent.tools.filesystem_runtime_protocol import FilesystemRuntime
    from fast_agent.types import RequestParams


def _tool_names(runtime: FilesystemRuntime) -> set[str]:
    return {tool.name for tool in runtime.tools}


def _runtime_supports_tool(runtime: FilesystemRuntime, tool_name: str) -> bool:
    return tool_name in _tool_names(runtime)


def unsupported_filesystem_tool_result(name: str) -> CallToolResult:
    message = f"Error: unsupported filesystem tool '{name}'"
    return set_fatal_tool_error(
        CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text=message,
                )
            ],
            is_error=True,
        ),
        message,
    )


def _delegation_reserves_tool_name(runtime: FilesystemRuntime, tool_name: str) -> bool:
    if tool_name not in {READ_TEXT_FILE_TOOL_NAME, WRITE_TEXT_FILE_TOOL_NAME}:
        return False
    if isinstance(runtime, CompositeFilesystemRuntime):
        return runtime.reserves_tool_name(tool_name)
    return runtime.metadata().get("type") == ACP_FILESYSTEM_TOOL_SOURCE


class CompositeFilesystemRuntime:
    """Merge ACP-provided filesystem tools with local shell edit tools."""

    def __init__(
        self,
        primary: FilesystemRuntime,
        fallback: FilesystemRuntime,
    ) -> None:
        self.primary = primary
        self.fallback = fallback

    @property
    def tools(self) -> list[Tool]:
        fallback_tools = [
            tool
            for tool in self.fallback.tools
            if not _delegation_reserves_tool_name(self.primary, tool.name)
        ]
        return unique_preserve_order(
            [*self.primary.tools, *fallback_tools], key=lambda tool: tool.name
        )

    def reserves_tool_name(self, name: str) -> bool:
        """Keep delegated read/write names reserved even when the client cannot serve them."""
        return _delegation_reserves_tool_name(self.primary, name) or _delegation_reserves_tool_name(
            self.fallback, name
        )

    def runtime_for_tool(self, name: str) -> FilesystemRuntime | None:
        """Resolve the concrete runtime so permission and dispatch use the same target."""
        target = _runtime_for_tool(self.primary, self.fallback, name)
        if isinstance(target, CompositeFilesystemRuntime):
            return target.runtime_for_tool(name)
        return target

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
        *,
        request_params: RequestParams | None = None,
    ) -> CallToolResult:
        target_runtime = self.runtime_for_tool(name)
        if target_runtime is None:
            return unsupported_filesystem_tool_result(name)

        return await target_runtime.call_tool(
            name,
            arguments,
            tool_use_id,
            request_params=request_params,
        )

    def metadata(self) -> dict[str, Any]:
        primary = self.primary.metadata()
        fallback = self.fallback.metadata()
        tools = [tool.name for tool in self.tools]
        return {
            "type": "composite_filesystem",
            "primary": primary,
            "fallback": fallback,
            "tools": tools,
        }


def _runtime_for_tool(
    primary: FilesystemRuntime,
    fallback: FilesystemRuntime,
    tool_name: str,
) -> FilesystemRuntime | None:
    if _runtime_supports_tool(primary, tool_name):
        return primary
    if _delegation_reserves_tool_name(primary, tool_name):
        return None
    if _runtime_supports_tool(fallback, tool_name):
        return fallback
    return None
