from __future__ import annotations

from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from fast_agent.command_actions import PluginRuntimeFacade
from fast_agent.config import MCPServerSettings
from fast_agent.mcp.mcp_aggregator import MCPAttachResult, MCPDetachResult
from fast_agent.mcp.runtime import McpRuntime
from fast_agent.mcp.server_lifecycle import ServerInventory, ServerLifecycle


@pytest.mark.asyncio
async def test_plugin_runtime_mcp_methods_default_to_current_agent() -> None:
    calls: list[tuple[str, str, str]] = []

    async def attach(agent_name, server_name, server_config=None, options=None):
        calls.append(("attach", agent_name, server_name))
        return MCPAttachResult(
            server_name=server_name,
            transport="stdio",
            attached=True,
            already_attached=False,
            tools_added=[],
            prompts_added=[],
            warnings=[],
        )

    async def detach(agent_name, server_name):
        calls.append(("detach", agent_name, server_name))
        return MCPDetachResult(
            server_name=server_name,
            detached=True,
            tools_removed=[],
            prompts_removed=[],
        )

    async def list_attached(agent_name):
        calls.append(("list-attached", agent_name, ""))
        return ["github"]

    async def list_detached(agent_name):
        calls.append(("list-detached", agent_name, ""))
        return ["linear"]

    runtime = PluginRuntimeFacade(
        current_agent_name="dev",
        attach_mcp_server_callback=attach,
        detach_mcp_server_callback=detach,
        list_attached_mcp_servers_callback=list_attached,
        list_configured_detached_mcp_servers_callback=list_detached,
    )

    attach_result = await runtime.attach_mcp_server(server_name="github")
    detach_result = await runtime.detach_mcp_server(server_name="github")
    attached = await runtime.list_attached_mcp_servers()
    detached = await runtime.list_configured_detached_mcp_servers()

    assert attach_result.attached is True
    assert detach_result.detached is True
    assert attached == ("github",)
    assert detached == ("linear",)
    assert calls == [
        ("attach", "dev", "github"),
        ("detach", "dev", "github"),
        ("list-attached", "dev", ""),
        ("list-detached", "dev", ""),
    ]


@pytest.mark.asyncio
async def test_plugin_runtime_mcp_methods_accept_explicit_agent() -> None:
    calls: list[tuple[str, str]] = []

    async def list_attached(agent_name):
        calls.append(("list-attached", agent_name))
        return []

    runtime = PluginRuntimeFacade(
        current_agent_name="dev",
        list_attached_mcp_servers_callback=list_attached,
    )

    assert await runtime.list_attached_mcp_servers(agent_name="planner") == ()
    assert calls == [("list-attached", "planner")]


@pytest.mark.asyncio
async def test_plugin_runtime_reads_inventory_for_the_selected_agent() -> None:
    servers = ServerLifecycle([])
    servers.begin("gh_work", MCPServerSettings())
    servers.attach("gh_work")
    inventories = {
        "dev": servers.inventory(lambda key: "github"),
        "planner": ServerInventory.from_names().with_available({"linear-key": "linear"}),
    }
    mcp_runtime = Mock(spec=McpRuntime)
    mcp_runtime.inventory.side_effect = inventories.__getitem__
    runtime = PluginRuntimeFacade(current_agent_name="dev", mcp_runtime=mcp_runtime)

    (attached,) = await runtime.list_attached_mcp_servers()
    (detached,) = await runtime.list_configured_detached_mcp_servers(agent_name="planner")
    assert (attached, detached) == ("github", "linear")
    await runtime.detach_mcp_server(server_name=attached)
    await runtime.attach_mcp_server(agent_name="planner", server_name=detached)
    mcp_runtime.detach.assert_awaited_once_with("dev", "gh_work")
    mcp_runtime.attach.assert_awaited_once_with("planner", "linear-key", None, None)


@pytest.mark.asyncio
async def test_plugin_runtime_prefers_an_exact_key_over_another_servers_alias() -> None:
    servers = ServerLifecycle([])
    for key in ("docs", "card_docs"):
        servers.begin(key, MCPServerSettings())
        servers.attach(key)
    mcp_runtime = Mock(spec=McpRuntime)
    mcp_runtime.inventory.return_value = servers.inventory(lambda key: "docs")
    runtime = PluginRuntimeFacade(current_agent_name="dev", mcp_runtime=mcp_runtime)

    await runtime.detach_mcp_server(server_name="docs")
    mcp_runtime.detach.assert_awaited_once_with("dev", "docs")
    await runtime.detach_mcp_server(server_name="docs [card_docs]")
    mcp_runtime.detach.assert_awaited_with("dev", "card_docs")


@pytest.mark.asyncio
async def test_legacy_facade_can_be_retargeted_without_losing_capabilities() -> None:
    listing = AsyncMock(return_value=["docs"])
    original = PluginRuntimeFacade("dev", list_attached_mcp_servers_callback=listing)
    other = replace(original, current_agent_name="other")

    assert other.list_attached_mcp_servers_callback is listing
    assert len({original, other}) == 2
    assert await other.list_attached_mcp_servers() == ("docs",)
    listing.assert_awaited_once_with("other")
    with pytest.raises(ValueError, match="not both"):
        replace(original, mcp_runtime=Mock(spec=McpRuntime))


@pytest.mark.asyncio
async def test_plugin_runtime_mcp_methods_raise_when_unavailable() -> None:
    runtime = PluginRuntimeFacade(current_agent_name="dev")

    with pytest.raises(RuntimeError, match="attachment is not available"):
        await runtime.attach_mcp_server(server_name="github")
