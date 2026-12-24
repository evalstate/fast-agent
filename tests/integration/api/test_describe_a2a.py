from typing import TYPE_CHECKING

import pytest

from fast_agent.mcp import SEP

if TYPE_CHECKING:
    from a2a.types import AgentCard, AgentSkill

    from fast_agent.agents import McpAgent


@pytest.mark.integration
@pytest.mark.asyncio
async def test_get_agent_card_and_tools(fast_agent_factory, monkeypatch, tmp_path):
    # Only the configured server should contribute skills, not locally installed plugins.
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path))
    fast = fast_agent_factory("fastagent.config.yaml")

    @fast.agent(name="test", instruction="here are you instructions", servers=["card_test"])
    async def agent_function():
        async with fast.run() as app:
            # Simulate some agent operations
            agent: McpAgent = app["test"]
            card: AgentCard = await agent.agent_card()

            assert "test" == card.name
            # TODO -- migrate AgentConfig to include "description" - "instruction" is OK for the moment...
            assert "here are you instructions" == card.description
            assert 3 == len(card.skills)

            skill: AgentSkill = card.skills[0]
            assert f"card_test{SEP}check_weather" == skill.id
            assert "check_weather" == skill.name
            assert skill.description == "Returns the weather for a specified location."
            assert skill.tags
            assert "tool" == skill.tags[0]

    await agent_function()
