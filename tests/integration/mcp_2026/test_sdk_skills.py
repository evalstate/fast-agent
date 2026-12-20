"""Verify fast-agent's runtime and managed installs against the SDK's Skills server."""

import sys
from pathlib import Path
from typing import Literal

import frontmatter
import pytest

from fast_agent.config import MCPServerSettings, MCPSettings, Settings
from fast_agent.context import Context
from fast_agent.mcp.mcp_aggregator import MCPAggregator
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.skills.mcp_registry import install_mcp_registry_skill


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["legacy", "modern"])
async def test_sdk_skills(tmp_path: Path, mode: Literal["legacy", "modern"]) -> None:
    server = MCPServerSettings(
        name="skills",
        transport="stdio",
        command=sys.executable,
        args=[str(Path(__file__).with_name("skills_server.py"))],
        protocol_mode=mode,
    )
    config = Settings(mcp=MCPSettings(servers={"skills": server}))
    context = Context(config=config, server_registry=ServerRegistry(config=config))
    async with MCPAggregator(
        server_names=["skills"], connection_persistence=True, context=context
    ) as agg:
        [registry] = await agg.list_mcp_skill_registries()
        [skill] = registry.skills
        assert skill.uri == "skill://team/sample/SKILL.md"
        assert skill.frontmatter["license"] == "yes"

        directory = await agg.read_directory("skill://team/sample/references", server_name="skills")
        assert directory.resources[0].uri == "skill://team/sample/references/field%20notes.txt"

        manifest = await agg.mcp_skills.read_skill_or_file("skills", uri=skill.uri)
        assert manifest.text is not None
        assert manifest.stripped_frontmatter_fields == ("allowed-tools",)
        assert frontmatter.loads(manifest.text)["license"] == "yes"
        companion = await agg.mcp_skills.read_skill_or_file(
            "skills", uri=skill.uri, path="references/field notes.txt"
        )
        assert companion.text == "Notes here."

        installed = await install_mcp_registry_skill(agg, skill, destination_root=tmp_path)
        local = frontmatter.loads((installed / "SKILL.md").read_text())
        assert local["license"] == "yes"
        assert "allowed-tools" not in local.metadata
        assert (installed / "references/field notes.txt").read_text() == "Notes here."
