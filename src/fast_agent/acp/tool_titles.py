"""Helpers for presenting tool calls to ACP clients."""

from pathlib import Path
from typing import Any

from acp.schema import ToolCallLocation

from fast_agent.tools.apply_patch_tool import APPLY_PATCH_TOOL_NAME
from fast_agent.tools.edit_file_tool import EDIT_FILE_TOOL_NAME
from fast_agent.tools.tool_sources import ACP_FILESYSTEM_TOOL_SOURCE
from fast_agent.utils.tool_names import READ_TEXT_FILE_TOOL_NAME, WRITE_TEXT_FILE_TOOL_NAME

BUILTIN_SERVER_PREFIX = "acp_"


def build_tool_title(
    tool_name: str,
    server_name: str | None = None,
) -> str:
    """Build a user-facing tool title for ACP notifications.

    Args:
        tool_name: Tool name to display.
        server_name: Optional MCP server name.

    Returns:
        A formatted title string for ACP tool calls.
    """
    if server_name and not server_name.startswith(BUILTIN_SERVER_PREFIX):
        title = f"{server_name}/{tool_name}"
    else:
        title = tool_name

    return title.replace("\r", " ").replace("\n", " ")


def tool_call_locations(
    tool_name: str, server_name: str | None, arguments: dict[str, Any] | None
) -> list[ToolCallLocation] | None:
    # Remote MCP tools may also take an absolute path, but it isn't a client location.
    if server_name not in {ACP_FILESYSTEM_TOOL_SOURCE, "local_filesystem"} or not arguments:
        return None
    if tool_name in {READ_TEXT_FILE_TOOL_NAME, WRITE_TEXT_FILE_TOOL_NAME, EDIT_FILE_TOOL_NAME}:
        paths = [arguments.get("path")]
    elif tool_name == APPLY_PATCH_TOOL_NAME and isinstance(arguments.get("paths"), list):
        paths = arguments["paths"]
    else:
        return None
    return [
        ToolCallLocation(path=path)
        for path in paths
        if isinstance(path, str) and Path(path).is_absolute()
    ] or None
