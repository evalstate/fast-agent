"""Helpers for presenting tool calls to ACP clients."""

import json
from pathlib import Path
from typing import Any

from acp.schema import ToolCallLocation

from fast_agent.tools.apply_patch_tool import APPLY_PATCH_TOOL_NAME
from fast_agent.tools.edit_file_tool import EDIT_FILE_TOOL_NAME
from fast_agent.tools.tool_sources import ACP_FILESYSTEM_TOOL_SOURCE, ACP_TERMINAL_TOOL_SOURCE
from fast_agent.utils.markdown import markdown_code_span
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


def _file_targets(
    tool_name: str, server_name: str | None, arguments: dict[str, Any] | None
) -> list[object] | None:
    # Remote MCP tools may also take an absolute path, but it isn't a client location.
    if server_name not in {ACP_FILESYSTEM_TOOL_SOURCE, "local_filesystem"} or not arguments:
        return None
    if tool_name in {READ_TEXT_FILE_TOOL_NAME, WRITE_TEXT_FILE_TOOL_NAME, EDIT_FILE_TOOL_NAME}:
        return [arguments.get("path")]
    if tool_name == APPLY_PATCH_TOOL_NAME:
        paths = arguments.get("paths")
        return paths if isinstance(paths, list) else []
    return None


def tool_call_locations(
    tool_name: str, server_name: str | None, arguments: dict[str, Any] | None
) -> list[ToolCallLocation] | None:
    return [
        ToolCallLocation(path=path)
        for path in _file_targets(tool_name, server_name, arguments) or ()
        if isinstance(path, str) and Path(path).is_absolute()
    ] or None


def _literal(value: object) -> str:
    # Keep control characters, bidi overrides and Markdown in the input inert.
    text = json.dumps(value, ensure_ascii=False)
    return markdown_code_span(text if text.isprintable() else json.dumps(value))


def _preview_path(label: str, path: object) -> str:
    if not isinstance(path, str) or not path:
        return f"{label}: unresolved"
    if not Path(path).is_absolute():
        label += " (unresolved)"
    return f"{label}: {_literal(path)}"


def permission_preview(
    tool_name: str, server_name: str, arguments: dict[str, Any] | None
) -> str | None:
    """Show targets in the approval dialog, not in titles sent to desktop notifications."""
    paths = _file_targets(tool_name, server_name, arguments)
    if paths is not None:
        if not paths:
            return "File targets unresolved."
        return "\n\n".join(_preview_path("File", path) for path in paths)

    if server_name not in {"local_shell", ACP_TERMINAL_TOOL_SOURCE} or not arguments:
        return None
    command = arguments.get("command")
    if not isinstance(command, str):
        return None
    lines = [f"Command: {_literal(command)}"]
    if args := arguments.get("args"):
        lines.append(f"Arguments: {_literal(args)}")
    lines.append(_preview_path("Working directory", arguments.get("cwd")))
    if env := arguments.get("env"):
        # Delegated terminals accept either a mapping or a list of name/value pairs.
        names = list(env) if isinstance(env, dict) else [item["name"] for item in env]
        lines.append(f"Environment overrides (values hidden): {_literal(names)}")
    if arguments.get("background") or arguments.get("run_in_background"):
        lines.append("Runs in the background.")
    return "\n\n".join(lines)
