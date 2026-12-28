"""PTC batching guidance reaches agent instructions without contaminating templates."""

from typing import cast

import pytest

from fast_agent.acp.server.session_runtime import ACPServerSessionRuntime, SessionRuntimeHost
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.constants import DEFAULT_AGENT_INSTRUCTION
from fast_agent.context import Context
from fast_agent.core.instruction_refresh import rebuild_agent_instruction
from fast_agent.core.instruction_utils import apply_instruction_context
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.ptc import PTC_BATCHING_INSTRUCTION, PTC_TOOL_NAME
from fast_agent.types import RequestParams


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("template", ["", "Answer briefly."])
async def test_batching_guidance_is_only_added_with_ptc(enabled: bool, template: str) -> None:
    config = AgentConfig(
        "ptc-instructions", instruction=template, default_request_params=RequestParams()
    )
    agent = McpAgent(
        config,
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=enabled)),
            server_registry=ServerRegistry(),
        ),
    )
    try:
        await agent.initialize()
        assert (PTC_BATCHING_INSTRUCTION in agent.instruction) is enabled
        assert agent.instruction_template == template
        assert config.instruction == template
        assert config.default_request_params is not None
        assert config.default_request_params.system_prompt == agent.instruction
        if not enabled:
            assert agent.instruction == template
            return

        tools = (await agent.list_tools()).tools
        code_tool = next(tool for tool in tools if tool.name == PTC_TOOL_NAME)
        # The system prompt carries the batching guidance; the description does not repeat it.
        assert code_tool.description is not None
        assert PTC_BATCHING_INSTRUCTION not in code_tool.description
        assert "asyncio.gather" in code_tool.description
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_default_groups_model_and_ptc_guidance_before_date() -> None:
    settings = Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))
    agent = McpAgent(
        AgentConfig("ptc-instructions", instruction=DEFAULT_AGENT_INSTRUCTION),
        context=Context(config=settings, server_registry=ServerRegistry()),
    )
    agent.set_instruction_context(
        {"model_specific": "Use Python.", "currentDate": "17 December 2025"}
    )
    try:
        await agent.initialize()
        assert agent.instruction.endswith(
            f"Use Python.\n{PTC_BATCHING_INSTRUCTION}\n\nThe current date is 17 December 2025."
        )
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_ptc_placeholder_tracks_session_overrides() -> None:
    settings = Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))
    agent = McpAgent(
        AgentConfig("ptc-instructions", instruction="Before{{ptcInstructions}}After"),
        context=Context(config=settings, server_registry=ServerRegistry()),
    )
    try:
        await agent.initialize()
        await apply_instruction_context([agent], {})
        assert agent.instruction == f"Before{PTC_BATCHING_INSTRUCTION}After"

        agent.restore_ptc(False)
        await rebuild_agent_instruction(agent)
        assert agent.instruction == "BeforeAfter"

        await agent.clear_session_ptc(refresh_instruction=True)
        assert agent.instruction == f"Before{PTC_BATCHING_INSTRUCTION}After"
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "template",
    ["Workspace: {{workspaceRoot}}", "Workspace: {{workspaceRoot}}\n{{ptcInstructions}}\nEnd"],
)
async def test_batching_guidance_survives_refresh_and_cloning_without_duplication(
    template: str,
) -> None:
    settings = Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))
    agent = McpAgent(
        AgentConfig("ptc-instructions", instruction=template),
        context=Context(config=settings, server_registry=ServerRegistry()),
    )
    agent.set_instruction_context({"workspaceRoot": "/first"})
    try:
        await agent.initialize()
        for workspace in ("/second", "/third"):
            await rebuild_agent_instruction(agent, context={"workspaceRoot": workspace})
            assert agent.instruction.startswith(f"Workspace: {workspace}")
            assert agent.instruction.count(PTC_BATCHING_INSTRUCTION) == 1
            assert agent.instruction_template == template
            if "{{ptcInstructions}}" in template:
                assert agent.instruction.endswith("End")

        runtime = ACPServerSessionRuntime(cast("SessionRuntimeHost", object()))
        assert await runtime.resolve_instruction_for_session(agent, {}) == agent.instruction

        for for_subagent in (False, True):
            clone = await agent.spawn_isolated_instance(for_subagent=for_subagent)
            try:
                assert clone.instruction == agent.instruction
                assert clone.config.instruction == template
            finally:
                await clone.shutdown()
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_context_refresh", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_empty_template_guidance_survives_refresh(
    use_context_refresh: bool, enabled: bool
) -> None:
    settings = Settings(ptc=ProgrammaticToolCallingSettings(enabled=enabled))
    agent = McpAgent(
        AgentConfig("ptc-instructions", instruction=""),
        context=Context(config=settings, server_registry=ServerRegistry()),
    )
    try:
        await agent.initialize()
        for _ in range(2):
            if use_context_refresh:
                await apply_instruction_context([agent], {})
            else:
                await rebuild_agent_instruction(agent)
            assert agent.instruction == (PTC_BATCHING_INSTRUCTION if enabled else "")
            assert agent.instruction_template == ""
    finally:
        await agent.shutdown()
