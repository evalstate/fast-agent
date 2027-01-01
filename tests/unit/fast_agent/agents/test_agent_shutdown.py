"""Best-effort shutdown must distinguish suppressed failures from clean exits."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.context import Context
from fast_agent.core.exit_status import ExitStatus, exit_status
from fast_agent.hooks.lifecycle_hook_loader import AgentLifecycleHooks
from fast_agent.mcp.mcp_connection_manager import MCPConnectionManager
from fast_agent.mcp_server_registry import ServerRegistry


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "hook", "manager", "llm"])
async def test_agent_shutdown_continues_but_vetoes_fast_exit_on_failure(
    failure: str | None,
) -> None:
    config = AgentConfig("test-agent", lifecycle_hooks={"on_shutdown": "test:hook"})
    agent = McpAgent(config=config, context=Context(server_registry=ServerRegistry()))
    hook = AsyncMock()
    agent._lifecycle_hooks = AgentLifecycleHooks(on_shutdown=hook)
    manager = MagicMock(spec=MCPConnectionManager)
    agent._aggregator._persistent_connection_manager = manager
    agent._aggregator._owns_connection_manager = True
    llm = MagicMock(close=AsyncMock())
    agent._llm = llm
    if failure:
        target = {"hook": hook, "manager": manager.__aexit__, "llm": llm.close}[failure]
        target.side_effect = RuntimeError("cleanup failed")

    status = ExitStatus(policy="auto")
    token = exit_status.set(status)
    try:
        await agent.shutdown()
        await agent.shutdown()
    finally:
        exit_status.reset(token)

    hook.assert_awaited_once()
    manager.__aexit__.assert_awaited_once()
    llm.close.assert_awaited_once()
    assert bool(status.blockers) == (failure is not None)
