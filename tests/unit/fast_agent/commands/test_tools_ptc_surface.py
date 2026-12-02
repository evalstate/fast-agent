"""Contract tests for /tools when programmatic tool calling hides tools inside the code tool."""

from __future__ import annotations

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.core.harness_tools import SLASH_COMMAND_TOOL_NAME, set_harness_tools
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.tools.function_tool_loader import build_default_function_tool
from fast_agent.tools.tool_surface import CHARS_PER_TOKEN, LARGE_STUB_TOKENS, ToolExposure

pytest.importorskip("pydantic_monty")


async def lookup_order(order_id: str) -> str:
    return order_id


async def list_items(source: str = "all") -> str:
    return source


async def big_report() -> str:
    return "report"


def _agent(*, ptc: bool) -> McpAgent:
    big_description = "Large report. " * (LARGE_STUB_TOKENS * CHARS_PER_TOKEN // 10)
    agent = McpAgent(
        AgentConfig(name="ptc-tools", servers=[], harness_tools=True),
        context=Context(
            config=Settings(
                ptc=ProgrammaticToolCallingSettings(enabled=ptc, direct_tools=["lookup_*"])
            )
        ),
        tools=[
            build_default_function_tool(lookup_order),
            build_default_function_tool(list_items, name="list"),
            build_default_function_tool(big_report, description=big_description),
        ],
    )
    set_harness_tools(agent, True)
    return agent


async def _tools(agent: McpAgent, arguments: str = "", *, ok: bool = True) -> str:
    result = await agent.call_tool(SLASH_COMMAND_TOOL_NAME, {"command": f"/tools {arguments}"})
    text = get_text(result.content[0])
    assert result.is_error is not ok, text
    assert text is not None
    # The harness renders for a markdown client; compare against the unescaped text.
    return text.replace("\\", "")


@pytest.mark.asyncio
async def test_every_tool_is_reachable_exactly_once_in_the_surface() -> None:
    direct_names = sorted(tool.name for tool in (await _agent(ptc=False).list_tools()).tools)

    surface = await _agent(ptc=True).tool_surface()
    surface_names = sorted(
        tool.tool.name for tool in surface.tools if tool.tool.name != PTC_TOOL_NAME
    )

    assert surface_names == direct_names
    model_names = {tool.tool.name for tool in surface.exposed(ToolExposure.MODEL)}
    assert model_names == {PTC_TOOL_NAME, SLASH_COMMAND_TOOL_NAME, "lookup_order"}


@pytest.mark.asyncio
async def test_tools_summary_separates_model_tools_from_code_functions() -> None:
    rendered = await _tools(_agent(ptc=True))

    assert f"Code mode · {PTC_TOOL_NAME}" in rendered
    assert "vocabulary" not in rendered
    assert "Sent to the model (3" in rendered
    assert "declared by tool" in rendered
    assert 'ptc.direct_tools "lookup_*"' in rendered
    assert f"Callable from {PTC_TOOL_NAME} (3" in rendered
    assert "list_tool" in rendered
    assert "/tools view <name>" in rendered
    assert "/tools select" in rendered
    assert "/tools list --all" in rendered
    assert "Large tool definitions" in rendered and "big_report" in rendered


@pytest.mark.asyncio
async def test_tools_all_lists_code_function_signatures() -> None:
    rendered = await _tools(_agent(ptc=True), "--all")

    assert "await list_tool(*, source: str = ...) -> str | Any" in rendered
    assert "tool: list" in rendered
    assert "/tools --all" not in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("argument", ["view list", "-- list", "list_tool", "view list_tool"])
async def test_tools_detail_resolves_code_functions_by_tool_or_python_name(argument: str) -> None:
    rendered = await _tools(_agent(ptc=True), argument)

    assert "# Tool schema: list" in rendered
    callable_note = f"Callable from `{PTC_TOOL_NAME}` as `await list_tool(...)`"
    assert callable_note in rendered
    assert "async def list_tool(*, source: str = ...) -> str | Any:" in rendered
    # Actionable call/attach summary sits at the bottom after the JSON schema dump.
    assert rendered.index("## Input schema") < rendered.index(callable_note)


@pytest.mark.asyncio
async def test_tools_detail_for_code_tool_matches_tools_ptc_view() -> None:
    agent = _agent(ptc=True)
    by_name = await _tools(agent, PTC_TOOL_NAME)
    by_ptc = await _tools(agent, "ptc")

    assert by_name == by_ptc
    assert "## Input schema" in by_name
    assert "Available functions:" in by_name


@pytest.mark.asyncio
async def test_tools_ptc_shows_the_code_tool_description_verbatim() -> None:
    agent = _agent(ptc=True)
    code_tool = next(
        tool for tool in (await agent.list_tools()).tools if tool.name == PTC_TOOL_NAME
    )

    rendered = await _tools(agent, "ptc")

    assert (code_tool.description or "").replace("\\", "").rstrip() in rendered
    assert "Available functions:" in rendered and "async def list_tool(" in rendered
    assert "/tools ptc" in await _tools(agent)


@pytest.mark.asyncio
async def test_tools_ptc_explains_code_mode_is_off_when_ptc_is_off() -> None:
    rendered = await _tools(_agent(ptc=False), "ptc")

    assert "Code mode is off for this agent" in rendered


@pytest.mark.asyncio
async def test_tools_without_ptc_lists_only_model_tools() -> None:
    rendered = await _tools(_agent(ptc=False))

    assert "Sent to the model (5" in rendered
    assert "Callable from" not in rendered
    assert "Code mode" not in rendered
    assert "/tools view <name> shows a schema" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ["one two", "--bogus"])
async def test_tools_rejects_invalid_arguments(arguments: str) -> None:
    rendered = await _tools(_agent(ptc=True), arguments, ok=False)

    assert (
        "Usage: /tools [list [--all]|view <tool-name>|select [<function>...]|"
        "cache [status|refresh|clear|mode]|ptc]" in rendered
    )
