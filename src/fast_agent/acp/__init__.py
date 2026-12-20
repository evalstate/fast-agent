"""Agent Client Protocol (ACP) support for fast-agent."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fast_agent.acp.acp_aware_mixin import ACPAwareMixin as ACPAwareMixin
    from fast_agent.acp.acp_aware_mixin import ACPCommand as ACPCommand
    from fast_agent.acp.acp_aware_mixin import ACPModeInfo as ACPModeInfo
    from fast_agent.acp.acp_context import ACPContext as ACPContext
    from fast_agent.acp.acp_context import ClientCapabilities as ClientCapabilities
    from fast_agent.acp.acp_context import ClientInfo as ClientInfo
    from fast_agent.acp.filesystem_runtime import ACPFilesystemRuntime as ACPFilesystemRuntime
    from fast_agent.acp.server.agent_acp_server import AgentACPServer as AgentACPServer
    from fast_agent.acp.terminal_runtime import ACPTerminalRuntime as ACPTerminalRuntime

__all__ = [
    "ACPAwareMixin",
    "ACPCommand",
    "ACPContext",
    "ACPFilesystemRuntime",
    "ACPModeInfo",
    "ACPTerminalRuntime",
    "AgentACPServer",
    "ClientCapabilities",
    "ClientInfo",
]


# Non-ACP PTC calls import our tool_call_context submodule without needing the ACP SDK.
_LAZY_EXPORTS: dict[str, str] = {
    "ACPAwareMixin": ".acp_aware_mixin",
    "ACPCommand": ".acp_aware_mixin",
    "ACPContext": ".acp_context",
    "ACPFilesystemRuntime": ".filesystem_runtime",
    "ACPModeInfo": ".acp_aware_mixin",
    "ACPTerminalRuntime": ".terminal_runtime",
    "AgentACPServer": ".server.agent_acp_server",
    "ClientCapabilities": ".acp_context",
    "ClientInfo": ".acp_context",
}


def __getattr__(name: str) -> Any:
    try:
        module_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'") from exc
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
