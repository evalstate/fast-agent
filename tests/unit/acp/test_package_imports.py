"""Import-boundary and public API contracts for the ACP package."""

import subprocess
import sys
from typing import assert_type


def test_non_acp_ptc_call_does_not_load_acp_schema() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            r"""
import asyncio
import sys

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.ptc import PTC_TOOL_NAME

async def main():
    agent = McpAgent(
        config=AgentConfig(name="import-test", servers=[], shell=False),
        context=Context(config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))),
    )
    try:
        result = await agent.call_tool(PTC_TOOL_NAME, {"code": "1 + 1"}, "call-1")
        assert not result.is_error, result
        assert "Result:\n2" in result.content[0].text, result
        assert "acp.schema" not in sys.modules, "Non-ACP PTC call loaded acp.schema"
    finally:
        await agent.shutdown()

asyncio.run(main())

import fast_agent.acp as acp

assert set(acp.__all__) <= set(dir(acp))
assert "acp.schema" not in sys.modules, "Inspecting ACP exports loaded acp.schema"
""",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_acp_package_preserves_public_type_exports() -> None:
    from fast_agent.acp import (
        ACPAwareMixin,
        ACPCommand,
        ACPContext,
        ACPFilesystemRuntime,
        ACPModeInfo,
        ACPTerminalRuntime,
        AgentACPServer,
        ClientCapabilities,
        ClientInfo,
        acp_aware_mixin,
        acp_context,
        filesystem_runtime,
        terminal_runtime,
    )
    from fast_agent.acp.server import agent_acp_server

    assert ACPAwareMixin is acp_aware_mixin.ACPAwareMixin
    assert ACPCommand is acp_aware_mixin.ACPCommand
    assert ACPContext is acp_context.ACPContext
    assert ACPFilesystemRuntime is filesystem_runtime.ACPFilesystemRuntime
    assert ACPModeInfo is acp_aware_mixin.ACPModeInfo
    assert ACPTerminalRuntime is terminal_runtime.ACPTerminalRuntime
    assert AgentACPServer is agent_acp_server.AgentACPServer
    assert ClientCapabilities is acp_context.ClientCapabilities
    assert ClientInfo is acp_context.ClientInfo
    assert_type(ClientCapabilities(), acp_context.ClientCapabilities)
    assert_type(ClientInfo(), acp_context.ClientInfo)


def test_nested_acp_tool_context_restores_parent() -> None:
    from fast_agent.acp.tool_call_context import acp_tool_call_context, get_acp_tool_call_meta

    assert get_acp_tool_call_meta() is None
    with acp_tool_call_context(parent_tool_call_id="outer"):
        with acp_tool_call_context():
            assert get_acp_tool_call_meta() == {"parentToolCallId": "outer"}
        with acp_tool_call_context(parent_tool_call_id="inner"):
            assert get_acp_tool_call_meta() == {"parentToolCallId": "inner"}
        assert get_acp_tool_call_meta() == {"parentToolCallId": "outer"}
    assert get_acp_tool_call_meta() is None
