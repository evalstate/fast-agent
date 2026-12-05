"""Shared builders for ACP ``SlashCommandHandler`` unit tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from fast_agent.acp.slash_commands import SlashCommandHandler
from fast_agent.core.fastagent import AgentInstance

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fast_agent.core.agent_app import AgentApp
    from fast_agent.interfaces import AgentProtocol


def make_agent_instance(app: object, agents: Mapping[str, object]) -> AgentInstance:
    """Wrap test doubles in an ``AgentInstance``."""
    return AgentInstance(
        app=cast("AgentApp", app),
        agents=cast("dict[str, AgentProtocol]", dict(agents)),
        registry_version=0,
    )


def make_slash_handler(
    app: object,
    agent: object | None = None,
    *,
    agents: Mapping[str, object] | None = None,
    session_id: str = "s1",
    primary_agent_name: str = "main",
    **handler_kwargs: Any,
) -> SlashCommandHandler:
    """Build a ``SlashCommandHandler`` over test doubles.

    ``agent`` is registered as ``primary_agent_name``; pass ``agents`` for multi-agent setups.
    """
    if agents is None:
        agents = {primary_agent_name: agent} if agent is not None else {}
    return SlashCommandHandler(
        session_id=session_id,
        instance=make_agent_instance(app, agents),
        primary_agent_name=primary_agent_name,
        **handler_kwargs,
    )
