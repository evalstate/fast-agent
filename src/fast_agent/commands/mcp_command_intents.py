"""Shared MCP command-intent parsing across TUI and ACP surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from fast_agent.utils.commandline import join_commandline
from fast_agent.utils.text import strip_to_none

if TYPE_CHECKING:
    from fast_agent.mcp.definition_tags import ServerToolCacheMode


McpTopLevelAction = Literal[
    "list", "status", "cache", "config", "attach", "connect", "disconnect", "reconnect", "discover"
]
McpServerNameAction = Literal["attach", "disconnect", "reconnect"]

MCP_TOP_LEVEL_ACTIONS: tuple[McpTopLevelAction, ...] = (
    "list",
    "status",
    "cache",
    "config",
    "attach",
    "connect",
    "disconnect",
    "reconnect",
    "discover",
)
MCP_SERVER_NAME_ACTIONS: tuple[McpServerNameAction, ...] = (
    "attach",
    "disconnect",
    "reconnect",
)
MCP_TOP_LEVEL_ACTION_DESCRIPTIONS: dict[str, str] = {
    "list": "List configured and attached MCP servers",
    "status": "Show detailed MCP server status",
    "cache": "Inspect or manage MCP tool catalog caches",
    "config": "Inspect server metadata or edit its description for this agent",
    "attach": "Attach a configured MCP server",
    "connect": "Connect an ad-hoc MCP target",
    "disconnect": "Disconnect an MCP server or dismiss a failed connection",
    "reconnect": "Reconnect an MCP server or retry a failed connection",
    "discover": "Discover remote MCP servers from websites and ARD registries",
}


MCP_CONFIG_USAGE = '/mcp config <server-name> [--description "<text>"|--reset]'
MCP_CONFIG_FLAGS = {
    "--description": "Set a description for this agent only",
    "--reset": "Restore the configured description",
}


@dataclass(frozen=True, slots=True)
class McpConfigQuery:
    server_name: str
    description: str | None = None  # None reads, empty resets.


def parse_mcp_config_tokens(tokens: list[str]) -> McpConfigQuery:
    """Accept one unambiguous selector, never arbitrary MCP settings."""
    if len(tokens) >= 2 and tokens[1].strip():
        match tokens[2:]:
            case []:
                return McpConfigQuery(tokens[1])
            case ["--description", text]:
                return McpConfigQuery(tokens[1], text)
            case ["--reset"]:
                return McpConfigQuery(tokens[1], "")
    raise ValueError(f"Usage: {MCP_CONFIG_USAGE}")


_CACHE_CONTROLS = "refresh [<server>]|clear [<server>]|mode <optimistic|ttl|bypass> [<server>]"
MCP_CACHE_USAGE = f"/mcp cache [{_CACHE_CONTROLS}]"
TOOLS_CACHE_USAGE = f"/tools cache [status|{_CACHE_CONTROLS}]"


@dataclass(frozen=True, slots=True)
class ToolsCacheQuery:
    """A tool catalog request shared by /mcp cache, /tools cache and the inspector."""

    subaction: Literal["status", "refresh", "clear", "mode"] = "status"
    mode: ServerToolCacheMode | None = None
    server_name: str | None = None


def parse_mcp_cache_tokens(
    tokens: list[str], *, command: Literal["mcp", "tools"] = "mcp"
) -> ToolsCacheQuery:
    """Parse tokens starting with 'cache', preserving a quoted server as one target."""
    args = tokens[1:]
    if not args or (command == "tools" and len(args) == 1 and args[0].casefold() == "status"):
        return ToolsCacheQuery()

    usage = MCP_CACHE_USAGE if command == "mcp" else TOOLS_CACHE_USAGE
    action = args[0].casefold()
    mode = None
    targets = args[1:]
    if action == "mode" and targets:
        mode = targets.pop(0).casefold()
        if mode not in ("optimistic", "ttl", "bypass"):
            raise ValueError(f"Usage: {usage}")
    elif action not in ("refresh", "clear"):
        raise ValueError(f"Usage: {usage}")

    # An empty quoted target must not become an all-server mutation.
    if len(targets) > 1 or (targets and (not targets[0].strip() or targets[0].startswith("-"))):
        raise ValueError(f"Usage: {usage}")
    return ToolsCacheQuery(action, mode=mode, server_name=targets[0] if targets else None)


@dataclass(frozen=True, slots=True)
class McpServerNameIntent:
    server_name: str | None
    error: str | None


@dataclass(frozen=True, slots=True)
class McpNoArgsIntent:
    error: str | None


def configured_connect_command(key: str) -> str:
    """Unlike /mcp attach, /connect takes the exact registry key, not a display label."""
    return join_commandline(["/connect", key], syntax="posix")


def mcp_server_command(action: McpServerNameAction, server_name: str) -> str:
    """Round-trip a display label through the slash-command parser as one argument."""
    return join_commandline(["/mcp", action, server_name], syntax="posix")


def is_mcp_top_level_action(action: str) -> bool:
    return action in MCP_TOP_LEVEL_ACTIONS


def is_mcp_server_name_action(action: str) -> bool:
    return action in MCP_SERVER_NAME_ACTIONS


def parse_mcp_server_name_tokens(tokens: list[str], *, usage: str) -> McpServerNameIntent:
    if len(tokens) != 2:
        return McpServerNameIntent(server_name=None, error=usage)
    server_name = strip_to_none(tokens[1])
    if server_name is None:
        return McpServerNameIntent(server_name=None, error=usage)
    return McpServerNameIntent(server_name=server_name, error=None)


def parse_mcp_no_args_tokens(tokens: list[str], *, usage: str) -> McpNoArgsIntent:
    if len(tokens) != 1:
        return McpNoArgsIntent(error=usage)
    return McpNoArgsIntent(error=None)
