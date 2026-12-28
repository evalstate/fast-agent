"""Shell state shared by live and classic prompt surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fast_agent.mcp.types import McpAgentProtocol

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.core.agent_app import AgentApp


@dataclass(slots=True)
class ShellInputContext:
    enabled: bool = False
    access_modes: tuple[str, ...] = ()
    name: str | None = None
    runtime: Any | None = None
    working_dir: Path | None = None


@dataclass(frozen=True, slots=True)
class ResolvedShellInput:
    context: ShellInputContext
    agent: object | None = None


def _shell_agent_for_input(
    *,
    agent_name: str,
    agent_provider: "AgentApp | None",
) -> object | None:
    if agent_provider is None:
        return None
    try:
        return agent_provider._agent(agent_name)
    except Exception:
        return None


def _sub_agent_shells(shell_agent: McpAgentProtocol) -> list[McpAgentProtocol]:
    from fast_agent.ui.prompt.agent_info import collect_tool_children

    return [
        child
        for child in collect_tool_children(shell_agent)
        if isinstance(child, McpAgentProtocol) and child.shell_runtime_enabled
    ]


def _shell_access_modes(
    shell_agent: McpAgentProtocol,
    sub_agent_shells: list[McpAgentProtocol],
) -> tuple[tuple[str, ...], Any | None]:
    if not sub_agent_shells:
        return shell_agent.shell_access_modes, None

    if not shell_agent.shell_runtime_enabled:
        shell_runtime = sub_agent_shells[0].shell_runtime if len(sub_agent_shells) == 1 else None
        return ("sub-agent",), shell_runtime

    if "sub-agent" in shell_agent.shell_access_modes:
        return shell_agent.shell_access_modes, None
    return (*shell_agent.shell_access_modes, "sub-agent"), None


def _populate_shell_runtime_context(
    shell_context: ShellInputContext,
    shell_runtime: Any | None,
) -> None:
    shell_context.runtime = shell_runtime
    if not shell_context.enabled or shell_runtime is None:
        return

    runtime_info = shell_runtime.runtime_info()
    shell_context.name = runtime_info.name
    try:
        shell_context.working_dir = shell_runtime.working_directory()
    except Exception:
        shell_context.working_dir = None


def _resolve_shell_context(
    *,
    agent_name: str,
    agent_provider: "AgentApp | None",
) -> ResolvedShellInput:
    shell_context = ShellInputContext()
    shell_agent = _shell_agent_for_input(
        agent_name=agent_name,
        agent_provider=agent_provider,
    )
    if shell_agent is None:
        return ResolvedShellInput(context=shell_context)

    if not isinstance(shell_agent, McpAgentProtocol):
        return ResolvedShellInput(context=shell_context, agent=shell_agent)

    direct_shell_enabled = shell_agent.shell_runtime_enabled
    sub_agent_shells = _sub_agent_shells(shell_agent)
    shell_access_modes, shell_runtime = _shell_access_modes(
        shell_agent,
        sub_agent_shells,
    )

    if direct_shell_enabled:
        shell_runtime = shell_agent.shell_runtime

    shell_context.enabled = direct_shell_enabled or bool(sub_agent_shells)
    shell_context.access_modes = shell_access_modes
    _populate_shell_runtime_context(shell_context, shell_runtime)
    return ResolvedShellInput(context=shell_context, agent=shell_agent)


def resolve_shell_working_dir(
    *,
    agent_name: str,
    agent_provider: "AgentApp | None",
) -> Path | None:
    shell_input = _resolve_shell_context(agent_name=agent_name, agent_provider=agent_provider)
    return shell_input.context.working_dir
