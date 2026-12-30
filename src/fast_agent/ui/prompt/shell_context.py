"""Working directory for Live prompt paths."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fast_agent.mcp.types import McpAgentProtocol

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.core.agent_app import AgentApp


def resolve_shell_working_dir(
    *,
    agent_name: str,
    agent_provider: "AgentApp | None",
) -> Path | None:
    """Use the agent's own shell or the sole shell provided by a child."""
    from fast_agent.interfaces import AgentBackedToolProvider

    if agent_provider is None:
        return None
    try:
        agent = agent_provider._agent(agent_name)
    except (KeyError, ValueError, AttributeError):
        return None
    if not isinstance(agent, McpAgentProtocol):
        return None
    if agent.shell_runtime_enabled:
        runtime = agent.shell_runtime
    elif isinstance(agent, AgentBackedToolProvider):
        children = {
            child.name: child
            for child in agent.agent_backed_tools.values()
            if isinstance(child, McpAgentProtocol) and child.shell_runtime_enabled
        }
        if len(children) != 1:
            return None
        runtime = next(iter(children.values())).shell_runtime
    else:
        return None
    if runtime is None:
        return None
    try:
        return runtime.working_directory()
    except OSError:
        return None
