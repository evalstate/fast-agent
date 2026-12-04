"""Runtime presets for fast-agent built-in tools."""

from __future__ import annotations

import sys
from enum import StrEnum
from typing import TypeGuard

from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.core.exceptions import AgentConfigError


class AgentCapabilityMode(StrEnum):
    STANDARD = "standard"
    DELEGATE = "delegate"
    ORCHESTRATE = "orchestrate"
    HARNESS_ONLY = "harness_only"


def agent_capability_mode_supported(agent: object) -> TypeGuard[ToolAgent]:
    return (
        isinstance(agent, ToolAgent)
        and not agent.config.tool_only
        and not agent.config.subagent_child
    )


def _subagents_enabled(agent: object) -> bool:
    if "fast_agent.agents.subagent_tool" not in sys.modules:
        return False
    from fast_agent.agents.subagent_tool import subagent_tool_enabled

    return subagent_tool_enabled(agent)


def _harness_enabled(agent: object) -> bool:
    if "fast_agent.core.harness_tools" not in sys.modules:
        return False
    from fast_agent.core.harness_tools import harness_tools_enabled

    return harness_tools_enabled(agent)


def resolve_agent_capability_mode(agent: object) -> AgentCapabilityMode:
    subagents = _subagents_enabled(agent)
    harness = _harness_enabled(agent)
    if subagents and harness:
        return AgentCapabilityMode.ORCHESTRATE
    if subagents:
        return AgentCapabilityMode.DELEGATE
    if harness:
        return AgentCapabilityMode.HARNESS_ONLY
    return AgentCapabilityMode.STANDARD


def cycle_agent_capability_mode(agent: object) -> AgentCapabilityMode:
    """Cycle Standard → Delegate → Orchestrate → Harness-only → Standard."""
    if not agent_capability_mode_supported(agent):
        return resolve_agent_capability_mode(agent)

    mode = resolve_agent_capability_mode(agent)
    if mode is AgentCapabilityMode.STANDARD:
        next_mode = AgentCapabilityMode.DELEGATE
    elif mode is AgentCapabilityMode.DELEGATE:
        next_mode = AgentCapabilityMode.ORCHESTRATE
    elif mode is AgentCapabilityMode.ORCHESTRATE:
        next_mode = AgentCapabilityMode.HARNESS_ONLY
    else:
        next_mode = AgentCapabilityMode.STANDARD
    return set_agent_capability_mode(agent, next_mode)


def set_agent_capability_mode(
    agent: object,
    mode: AgentCapabilityMode,
) -> AgentCapabilityMode:
    """Set the built-in tool combination represented by ``mode``."""
    if not agent_capability_mode_supported(agent):
        return resolve_agent_capability_mode(agent)

    subagents_enabled = mode in {
        AgentCapabilityMode.DELEGATE,
        AgentCapabilityMode.ORCHESTRATE,
    }
    if subagents_enabled:
        _enable_subagents(agent)
    elif "fast_agent.agents.subagent_tool" in sys.modules:
        from fast_agent.agents.subagent_tool import set_subagent_tool_enabled

        set_subagent_tool_enabled(agent, False)

    harness_enabled = mode in {
        AgentCapabilityMode.ORCHESTRATE,
        AgentCapabilityMode.HARNESS_ONLY,
    }
    if harness_enabled or "fast_agent.core.harness_tools" in sys.modules:
        from fast_agent.core.harness_tools import set_harness_tools

        set_harness_tools(agent, harness_enabled)
    return resolve_agent_capability_mode(agent)


def _enable_subagents(agent: ToolAgent) -> None:
    from fast_agent.agents.subagent_tool import set_subagent_tool_enabled

    if set_subagent_tool_enabled(agent, True):
        return
    source = agent.config.subagent_activation_source
    details = (
        f"Subagents are disabled by {source}."
        if source in {"configuration", "cli"}
        else "The built-in subagent tool is unavailable."
    )
    raise AgentConfigError("Unable to enable Delegate mode", details)
