from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, call

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import MCPServerSettings
from fast_agent.core import instruction_refresh
from fast_agent.core.agent_app import AgentApp
from fast_agent.core.managed_runtime import ManagedRuntimeMixin
from fast_agent.mcp.mcp_aggregator import MCPAttachOptions, MCPAttachResult, MCPDetachResult
from fast_agent.mcp.runtime import AgentMcpRuntime
from tests.support.mcp_lifecycle import seed_attachment

if TYPE_CHECKING:
    from fast_agent.interfaces import AgentProtocol


class _Agent:
    def __init__(self, name: str) -> None:
        self.name = name
        self.config = SimpleNamespace(default=True)


@pytest.mark.asyncio
async def test_agent_app_mcp_callback_roundtrip() -> None:
    calls: list[tuple[str, str]] = []

    async def attach_cb(agent_name, server_name, server_config, options):
        del server_config, options
        calls.append(("attach", f"{agent_name}:{server_name}"))
        return MCPAttachResult(
            server_name=server_name,
            transport="stdio",
            attached=True,
            already_attached=False,
            tools_added=["demo.echo"],
            prompts_added=["demo.prompt"],
            warnings=[],
        )

    async def detach_cb(agent_name, server_name):
        calls.append(("detach", f"{agent_name}:{server_name}"))
        return MCPDetachResult(
            server_name=server_name,
            detached=True,
            tools_removed=["demo.echo"],
            prompts_removed=["demo.prompt"],
        )

    async def list_attached_cb(agent_name):
        calls.append(("list_attached", agent_name))
        return ["demo"]

    async def list_configured_cb(agent_name):
        calls.append(("list_configured", agent_name))
        return ["other"]

    app = AgentApp(
        agents={"main": cast("AgentProtocol", _Agent("main"))},
        attach_mcp_server_callback=attach_cb,
        detach_mcp_server_callback=detach_cb,
        list_attached_mcp_servers_callback=list_attached_cb,
        list_configured_detached_mcp_servers_callback=list_configured_cb,
    )

    attach_result = await app.attach_mcp_server("main", "demo")
    detach_result = await app.detach_mcp_server("main", "demo")
    attached = await app.list_attached_mcp_servers("main")
    configured = await app.list_configured_detached_mcp_servers("main")

    assert attach_result.tools_added == ["demo.echo"]
    assert detach_result.prompts_removed == ["demo.prompt"]
    assert attached == ["demo"]
    assert configured == ["other"]
    assert calls == [
        ("attach", "main:demo"),
        ("detach", "main:demo"),
        ("list_attached", "main"),
        ("list_configured", "main"),
    ]


@pytest.mark.asyncio
async def test_agent_app_mcp_methods_require_callbacks() -> None:
    app = AgentApp(agents={"main": cast("AgentProtocol", _Agent("main"))})

    with pytest.raises(RuntimeError, match="attachment"):
        await app.attach_mcp_server("main", "demo")

    with pytest.raises(RuntimeError, match="detachment"):
        await app.detach_mcp_server("main", "demo")

    with pytest.raises(RuntimeError, match="listing"):
        await app.list_attached_mcp_servers("main")


def test_agent_app_rejects_mixing_backends() -> None:
    agent = McpAgent(AgentConfig("main"))
    runtime = AgentMcpRuntime(lambda name: agent)
    with pytest.raises(ValueError, match="not both"):
        AgentApp({"main": agent}, mcp_runtime=runtime, attach_mcp_server_callback=AsyncMock())


@pytest.mark.asyncio
async def test_managed_app_legacy_override_keeps_other_operations_available() -> None:
    agent = McpAgent(AgentConfig("main", servers=["docs"]))
    app = AgentApp({"main": agent})
    ManagedRuntimeMixin._configure_mcp_runtime(app)
    seed_attachment(agent.aggregator, "internal", MCPServerSettings(name="Display"))
    attach = AsyncMock()
    app.set_attach_mcp_server_callback(attach)
    assert (await app.mcp_runtime.inventory("main")).label("internal") == "Display"
    await app.attach_mcp_server("main", "docs")
    attach.assert_awaited_once_with("main", "docs", None, None)
    assert await app.list_configured_detached_mcp_servers("main") == ["docs"]
    app.set_attach_mcp_server_callback(None)
    with pytest.raises(RuntimeError, match="attachment"):
        await app.attach_mcp_server("main", "docs")

    app.set_list_attached_mcp_servers_callback(AsyncMock(return_value=["override"]))
    assert await app.list_attached_mcp_servers("main") == ["override"]
    assert await app.list_configured_detached_mcp_servers("main") == ["docs"]


@pytest.mark.asyncio
async def test_legacy_list_setter_does_not_require_the_other_list() -> None:
    app = AgentApp(agents={"main": cast("AgentProtocol", _Agent("main"))})
    configured = AsyncMock(return_value=["z", "a", "z"])
    app.set_list_configured_detached_mcp_servers_callback(configured)

    with pytest.raises(RuntimeError, match="Runtime MCP server listing"):
        await app.list_attached_mcp_servers("main")
    configured.assert_not_awaited()

    assert await app.list_configured_detached_mcp_servers("main") == ["z", "a", "z"]
    configured.assert_awaited_once_with("main")

    # Detached definitions alone cannot establish whether a server is attached.
    with pytest.raises(RuntimeError, match="Runtime MCP server listing"):
        await app.mcp_runtime.inventory("main")
    configured.assert_awaited_once()

    app.set_list_configured_detached_mcp_servers_callback(None)
    with pytest.raises(RuntimeError, match="Configured MCP server listing"):
        await app.list_configured_detached_mcp_servers("main")


@pytest.mark.asyncio
async def test_managed_mcp_runtime_resolves_replacement_and_refreshes_successes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = McpAgent(AgentConfig("main", servers=["old"]))
    app = AgentApp({"main": original})
    ManagedRuntimeMixin._configure_mcp_runtime(app)
    runtime = app.mcp_runtime
    assert await app.list_configured_detached_mcp_servers("main") == ["old"]

    replacement = McpAgent(AgentConfig("main", servers=["z-new", "a-new"]))
    replacement.aggregator.set_supplemental_attached_servers(["provider", "shared"])
    seed_attachment(replacement.aggregator, "local", MCPServerSettings(name="shared"))
    app.set_agents({"main": replacement})
    assert await app.list_attached_mcp_servers("main") == ["shared", "provider"]
    assert await app.list_configured_detached_mcp_servers("main") == ["a-new", "z-new"]

    refresh = AsyncMock()
    options = MCPAttachOptions(force_reconnect=True)
    config = MCPServerSettings(name="demo")
    attach_result = MCPAttachResult("demo", "stdio", True, False, [], [], [])
    attach = AsyncMock(side_effect=[RuntimeError("offline"), attach_result])
    detach = AsyncMock(
        side_effect=[
            MCPDetachResult("demo", False, [], []),
            MCPDetachResult("demo", True, [], []),
        ]
    )
    monkeypatch.setattr(instruction_refresh, "rebuild_agent_instruction", refresh)
    monkeypatch.setattr(replacement, "attach_mcp_server", attach)
    monkeypatch.setattr(replacement, "detach_mcp_server", detach)

    with pytest.raises(RuntimeError, match="offline"):
        await runtime.attach("main", "demo", config, options)
    assert not (await runtime.detach("main", "demo")).detached
    refresh.assert_not_awaited()

    assert await runtime.attach("main", "demo", config, options) is attach_result
    assert (await runtime.detach("main", "demo")).detached
    assert refresh.await_args_list == [call(replacement), call(replacement)]
    assert attach.await_args_list == [
        call(server_name="demo", server_config=config, options=options),
        call(server_name="demo", server_config=config, options=options),
    ]
    assert detach.await_args_list == [call("demo"), call("demo")]


@pytest.mark.asyncio
async def test_noninteractive_runtime_overrides_oauth_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = McpAgent(AgentConfig("main"))
    attach = AsyncMock(return_value=MCPAttachResult("demo", "stdio", False, False, [], [], []))
    refresh = AsyncMock()
    monkeypatch.setattr(agent, "attach_mcp_server", attach)
    monkeypatch.setattr(instruction_refresh, "rebuild_agent_instruction", refresh)
    runtime = AgentMcpRuntime(lambda _: agent, interactive=False)

    options = MCPAttachOptions(
        startup_timeout_seconds=9,
        force_reconnect=True,
        trigger_oauth=True,
        oauth_event_handler=AsyncMock(),
        allow_oauth_paste_fallback=True,
    )
    await runtime.attach("main", "demo", options=options)
    attach.assert_awaited_once_with(
        server_name="demo",
        server_config=None,
        options=MCPAttachOptions(
            startup_timeout_seconds=9,
            force_reconnect=True,
            trigger_oauth=False,
            oauth_event_handler=None,
            allow_oauth_paste_fallback=False,
        ),
    )
    refresh.assert_not_awaited()
