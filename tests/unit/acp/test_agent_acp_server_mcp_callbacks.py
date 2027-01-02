from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar, cast
from unittest.mock import AsyncMock

import pytest

from fast_agent.acp.acp_context import ACPContext
from fast_agent.acp.server.agent_acp_server import AgentACPServer
from fast_agent.core.agent_app import AgentApp
from fast_agent.core.fastagent import AgentInstance
from fast_agent.mcp.mcp_aggregator import MCPAttachResult
from fast_agent.mcp.runtime import CallbackMcpRuntime

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol


class _Agent:
    acp_commands: ClassVar[dict[str, object]] = {}
    name = "main"
    instruction = "Current MCP instructions"

    def __init__(self) -> None:
        self.config = SimpleNamespace(default=False, model=None)

    def set_instruction_context(self, context: dict[str, str]) -> None:
        pass


@pytest.mark.asyncio
async def test_session_slash_uses_runtime_inventory_and_refreshes_once(tmp_path: Path) -> None:
    agent = cast("AgentProtocol", _Agent())
    attached = ["local"]

    async def list_attached(agent_name: str) -> list[str]:
        assert agent_name == "main"
        return attached.copy()

    async def list_detached(agent_name: str) -> list[str]:
        assert agent_name == "main"
        return ["docs"]

    async def attach(agent_name, server_key, config, options) -> MCPAttachResult:
        assert (agent_name, server_key) == ("main", "docs")
        attached.append(server_key)
        return MCPAttachResult(
            server_name=server_key,
            transport="stdio",
            attached=True,
            already_attached=False,
            tools_added=["docs.echo"],
            prompts_added=[],
            warnings=[],
        )

    runtime = CallbackMcpRuntime(
        list_attached_mcp_servers_callback=list_attached,
        list_configured_detached_mcp_servers_callback=list_detached,
        attach_mcp_server_callback=attach,
    )
    instance = AgentInstance(
        app=AgentApp({"main": agent}, mcp_runtime=runtime),
        agents={"main": agent},
        registry_version=0,
    )

    async def create_instance() -> AgentInstance:
        return instance

    async def dispose_instance(_instance: AgentInstance) -> None:
        pass

    server = AgentACPServer(
        bootstrap_instance=instance,
        create_instance=create_instance,
        dispose_instance=dispose_instance,
        server_name="test",
        permissions_enabled=False,
    )
    initialization = await server._initialize_session_state(
        "s-1", cwd=str(tmp_path), mcp_servers=[]
    )
    session = initialization.session_state
    slash = session.slash_handler
    assert slash is not None
    context = AsyncMock(
        spec=ACPContext,
        session_cwd=str(tmp_path),
        session_store_cwd=None,
        session_store_scope="workspace",
    )
    session.acp_context = context
    slash.set_acp_context(context)

    listed = await slash.execute_command("mcp", "list")
    assert "Attached MCP servers: local" in listed
    assert "Configured but detached: docs" in listed
    await slash.execute_command("mcp", "attach docs")
    assert "Attached MCP servers: local, docs" in await slash.execute_command("mcp", "list")
    context.invalidate_instruction_cache.assert_awaited_once_with("main", agent.instruction)
    context.send_available_commands_update.assert_awaited_once()
