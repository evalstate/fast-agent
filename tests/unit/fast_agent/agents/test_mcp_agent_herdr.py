"""Native Herdr tool registration follows the agent's current shell and role."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from mcp_types import TextContent, Tool

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import Settings
from fast_agent.context import Context
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.plugins.models import PluginToolSpec
from fast_agent.tools.external_runtime_protocol import ExternalRuntime

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.asyncio


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    if os.name == "nt":
        pytest.skip("fake hc uses a POSIX shebang")
    hc = tmp_path / "hc"
    hc.write_text("""#!/bin/sh
[ "$1" = ls ] || exit 1
echo '{"terminals":[]}'
""")
    hc.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("HC_TERMINAL_ID", "t74")
    monkeypatch.setenv("HC_TERMINAL_SOCKET", str(tmp_path / "socket"))
    return Settings()


async def _names(agent: McpAgent) -> list[str]:
    return [
        tool.name for tool in (await agent.list_tools()).tools if tool.name.startswith("herdr_")
    ]


async def test_host_shell_and_hc_required_even_with_explicit_opt_in(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings._herdr_override = True
    agent = McpAgent(AgentConfig("host", skills=[]), context=Context(config=settings))
    try:
        assert agent.herdr_role == "off"
        assert not await _names(agent)
        agent.enable_shell(tmp_path)
        result = await agent.call_tool("herdr_list", {})
        assert not result.is_error
        assert any(isinstance(item, TextContent) and "t74" in item.text for item in result.content)
        assert sorted(await _names(agent)) == [
            "herdr_close",
            "herdr_delegate",
            "herdr_list",
            "herdr_read",
            "herdr_send",
        ]

        terminal = Mock(spec=ExternalRuntime)
        terminal.tool = Tool(name="client_shell", input_schema={"type": "object"})
        agent.set_external_runtime(terminal)
        assert agent.herdr_role == "off"
        assert not await _names(agent)
        agent.set_external_runtime(None)
        assert "herdr_delegate" in await _names(agent)

        # Even an already-advertised call cannot use a lost host capability.
        monkeypatch.delenv("HC_TERMINAL_SOCKET")
        assert (await agent.call_tool("herdr_list", {})).is_error
        assert not await _names(agent)
    finally:
        await agent.shutdown()


async def test_ptc_documents_herdr_result_fields(settings: Settings) -> None:
    pytest.importorskip("pydantic_monty")
    settings._herdr_interactive = True
    settings.ptc.enabled = True
    agent = McpAgent(AgentConfig("ptc", shell=True), context=Context(config=settings))
    try:
        await agent.attach_llm(ModelFactory.create_factory("passthrough"))
        surface = await agent.tool_surface()
        for name, field in (
            ("herdr_list", "templates?: list[{name: str, description: str}]"),
            ("herdr_delegate", "template?: str"),
            ("herdr_send", "started: bool | None"),
            ("herdr_read", "truncated: bool"),
            ("herdr_close", 'status: "closed"'),
        ):
            tool = surface.find(name)
            assert tool and tool.signature and tool.stub
            assert tool.signature.endswith("-> dict[str, Any]")
            assert field in tool.stub
    finally:
        await agent.shutdown()


async def test_ptc_retires_coordinator_functions_on_role_change(settings: Settings) -> None:
    pytest.importorskip("pydantic_monty")
    settings._herdr_interactive = True
    settings.ptc.enabled = True
    agent = McpAgent(AgentConfig("ptc", shell=True), context=Context(config=settings))
    try:
        await agent.attach_llm(ModelFactory.create_factory("passthrough"))
        assert (await agent.tool_surface()).find("herdr_list")
        args = {"code": 'print((await herdr_list())["self"])'}
        result = await agent.call_tool("exec_sandbox", args)
        assert not result.is_error
        assert any(isinstance(item, TextContent) and "t74" in item.text for item in result.content)

        settings._herdr_worker_parent = "t42"
        surface = await agent.tool_surface()
        assert surface.find("herdr_send")
        assert not surface.find("herdr_list")
        assert (await agent.call_tool("exec_sandbox", args)).is_error
    finally:
        await agent.shutdown()


async def test_worker_can_only_report_back(settings: Settings) -> None:
    settings.herdr.enabled = False
    settings._herdr_worker_parent = "t42"
    agent = McpAgent(AgentConfig("worker", shell=True), context=Context(config=settings))
    try:
        assert agent.herdr_role == "worker"
        assert await _names(agent) == ["herdr_send"]
        settings._herdr_override = True
        assert await _names(agent) == ["herdr_send"]
        settings._herdr_override = False
        assert not await _names(agent)
    finally:
        await agent.shutdown()


@pytest.mark.parametrize("restriction", ["tool_only", "subagent_child", "card"])
async def test_agent_restrictions_override_cli(settings: Settings, restriction: str) -> None:
    settings._herdr_override = True
    config = AgentConfig("restricted", shell=True)
    if restriction == "card":
        config.herdr = False
    else:
        setattr(config, restriction, True)
    agent = McpAgent(config, context=Context(config=settings))
    try:
        assert agent.herdr_role == "off"
        assert not await _names(agent)
    finally:
        await agent.shutdown()


async def test_legacy_plugin_is_never_loaded_and_auto_respects_opt_out(
    settings: Settings, tmp_path: Path
) -> None:
    module = tmp_path / "legacy.py"
    module.write_text("def spawn() -> str: return 'legacy'")
    legacy = PluginToolSpec("herdr", "herdr_spawn", None, f"{module}:spawn")
    settings._plugin_tools = (legacy,)
    agent = McpAgent(AgentConfig("auto", shell=True), context=Context(config=settings))
    try:
        assert not await _names(agent)
        settings._herdr_interactive = True
        assert agent.herdr_role == "coordinator"
        assert (await _names(agent)).count("herdr_delegate") == 1
        assert "herdr_spawn" not in await _names(agent)
        settings.plugins.tools_enabled["herdr"] = False
        assert not await _names(agent)
        agent.set_plugin_tools([legacy], force_reload=True)
        assert len([w for w in agent.warnings if "legacy herdr plugin" in w]) == 1

        settings.herdr.enabled = True
        assert "herdr_delegate" in await _names(agent)
        settings.herdr.enabled = False
        assert not await _names(agent)
        agent.config.herdr = True
        assert "herdr_delegate" in await _names(agent)
        settings._herdr_override = False
        assert not await _names(agent)
    finally:
        await agent.shutdown()


async def test_direct_herdr_keeps_native_name_and_aliases_card_function(settings: Settings) -> None:
    def herdr_list() -> str:
        return "card function"

    settings._herdr_interactive = True
    agent = McpAgent(
        AgentConfig("card", shell=True), context=Context(config=settings), tools=[herdr_list]
    )
    try:
        assert (await _names(agent)).count("herdr_list") == 1
        result = await agent.call_tool("herdr_list", {})
        assert any(isinstance(item, TextContent) and "t74" in item.text for item in result.content)
        result = await agent.call_tool("herdr_list_tool", {})
        assert result.content == [TextContent(type="text", text="card function")]
        settings._herdr_override = False
        assert await _names(agent) == ["herdr_list_tool"]
        result = await agent.call_tool("herdr_list_tool", {})
        assert result.content == [TextContent(type="text", text="card function")]
    finally:
        await agent.shutdown()


@pytest.mark.parametrize("subagent", [True, False])
async def test_detached_agent_never_controls_parent_workers(
    settings: Settings, subagent: bool
) -> None:
    from fast_agent.core.instruction_utils import apply_instruction_context
    from fast_agent.mcp_server_registry import ServerRegistry

    settings._herdr_interactive = True
    context = Context(config=settings, server_registry=ServerRegistry(config=settings))
    parent = McpAgent(AgentConfig("lead", shell=True), context=context)
    try:
        await apply_instruction_context([parent], {"executionEnvironmentKind": "local"})
        assert "herdr_delegate" in parent.instruction
        child = (
            await parent.spawn_isolated_instance(for_subagent=True)
            if subagent
            else await parent.spawn_detached_instance()
        )
        try:
            assert not await _names(child)
            assert "herdr_delegate" not in child.instruction
            assert "herdr_delegate" in await _names(parent)
        finally:
            await child.shutdown()
    finally:
        await parent.shutdown()


@pytest.mark.parametrize("canonical", [True, False])
async def test_ptc_preserves_colliding_card_function_under_alias(
    settings: Settings, canonical: bool
) -> None:
    pytest.importorskip("pydantic_monty")

    def herdr_list() -> str:
        return "card function"

    settings._herdr_interactive = True
    settings.ptc.enabled = True
    settings.ptc.function_names = "canonical" if canonical else "profile"
    agent = McpAgent(
        AgentConfig("card", shell=True), context=Context(config=settings), tools=[herdr_list]
    )
    try:
        await agent.list_tools()
        result = await agent.call_tool(
            "exec_sandbox",
            {"code": 'print((await herdr_list())["self"], await herdr_list_tool())'},
        )
        assert not result.is_error
        assert any(
            isinstance(item, TextContent) and "t74 card function" in item.text
            for item in result.content
        )
    finally:
        await agent.shutdown()
