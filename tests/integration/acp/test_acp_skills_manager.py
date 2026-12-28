"""Integration tests for ACP skills manager commands."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.config import get_settings
from fast_agent.skills import SKILLS_DEFAULT
from fast_agent.tools.file_read_access import SKILL_READER_FILE_READS, FileReadAccess
from fast_agent.utils.markdown import escape_markdown_text
from tests.support.acp_slash import make_provider_slash_handler, settings_from

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from fast_agent.acp.slash_commands import SlashCommandHandler
    from fast_agent.skills.registry import SkillManifest, SkillRegistry


@dataclass
class StubAggregator:
    """Stub aggregator for testing."""

    async def get_server_instructions(self) -> dict[str, tuple[str | None, list[str]]]:
        return {}


@dataclass
class SkillAgent:
    """Skill agent that implements McpInstructionCapable protocol for testing."""

    name: str
    _instruction: str = ""
    _instruction_template: str = "{{agentSkills}}"
    _instruction_context: dict[str, str] = field(default_factory=dict)
    _skill_manifests: list[SkillManifest] = field(default_factory=list)
    _skill_registry: SkillRegistry | None = None
    _aggregator: StubAggregator = field(default_factory=StubAggregator)
    message_history: list[Any] = field(default_factory=list)
    llm: Any = None
    context: Any = None
    usage_accumulator: Any = None

    @property
    def instruction(self) -> str:
        return self._instruction

    def set_instruction(self, instruction: str) -> None:
        self._instruction = instruction

    @property
    def instruction_template(self) -> str:
        return self._instruction_template

    @property
    def instruction_context(self) -> dict[str, str]:
        return self._instruction_context

    def set_instruction_context(self, context: dict[str, str]) -> None:
        self._instruction_context = context

    @property
    def aggregator(self) -> StubAggregator:
        return self._aggregator

    @property
    def skill_manifests(self) -> Sequence[SkillManifest]:
        return self._skill_manifests

    @property
    def skill_registry(self) -> SkillRegistry | None:
        return self._skill_registry

    @skill_registry.setter
    def skill_registry(self, value: SkillRegistry | None) -> None:
        self._skill_registry = value

    def set_skill_manifests(self, manifests: Sequence[SkillManifest]) -> None:
        self._skill_manifests = list(manifests)

    @property
    def skill_read_access(self) -> FileReadAccess:
        return SKILL_READER_FILE_READS

    @property
    def config(self) -> object:
        return SimpleNamespace(
            model=None,
            skills=SKILLS_DEFAULT,
            skill_manifests=list(self._skill_manifests),
            tools={},
        )

    def clear(self, clear_prompts: bool = False) -> None:
        self.message_history.clear()

    def load_message_history(self, messages: list[Any]) -> None:
        self.message_history = list(messages)


def _handler(agent: SkillAgent | None = None) -> SlashCommandHandler:
    agent = agent or SkillAgent(name="test-agent")
    return make_provider_slash_handler({agent.name: agent}, agent.name)


def _write_skill(skill_dir: Path) -> None:
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: test-skill\ndescription: MAGIC_SKILL\n---\n\nTest skill body.\n",
        encoding="utf-8",
    )


def _write_marketplace(
    path: Path,
    repo_url: str,
    *,
    name: str = "test-skill",
    description: str = "MAGIC_SKILL",
) -> Path:
    entry = {
        "name": name,
        "description": description,
        "repo_url": repo_url,
        "repo_path": f"skills/{name}",
    }
    path.write_text(json.dumps({"plugins": [entry]}), encoding="utf-8")
    return path


def _write_config(tmp_path: Path, skills_yaml: str = "") -> Path:
    config_path = tmp_path / "fastagent.config.yaml"
    config_path.write_text(f"default_model: passthrough\n{skills_yaml}", encoding="utf-8")
    return config_path


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("args", "expected_path"),
    [("", "skill_dir"), ("remove", "manager_dir")],
    ids=["list-shows-skill-dir", "remove-lists-local-skills"],
)
async def test_skills_local_listing_includes_key_details(
    tmp_path: Path, args: str, expected_path: str
) -> None:
    manager_dir = tmp_path / "skills"
    skill_dir = manager_dir / "test-skill"
    _write_skill(skill_dir)
    config_path = _write_config(tmp_path, f"skills:\n  directories: ['{manager_dir.as_posix()}']\n")

    with settings_from(config_path):
        response = await _handler().execute_command("skills", args)

    paths = {"skill_dir": skill_dir, "manager_dir": manager_dir}
    assert "test-skill" in response
    assert escape_markdown_text("MAGIC_SKILL") in response
    assert paths[expected_path].as_posix() in response


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("args", "expected_fragments"),
    [
        (
            "add",
            [
                "A skill selector is required.",
                "Browse with `/skills available` or search with `/skills search <query>`.",
            ],
        ),
        (
            "available",
            ["test-skill", escape_markdown_text("MAGIC_SKILL"), "{marketplace}"],
        ),
    ],
    ids=["add-requires-selector", "available-lists-marketplace"],
)
async def test_skills_marketplace_commands(
    tmp_path: Path, args: str, expected_fragments: list[str]
) -> None:
    repo_root = tmp_path / "repo"
    _write_skill(repo_root / "skills" / "test-skill")
    marketplace = _write_marketplace(tmp_path / "marketplace.json", repo_root.as_posix())
    config_path = _write_config(
        tmp_path, f"skills:\n  marketplace_url: '{marketplace.as_posix()}'\n"
    )

    with settings_from(config_path):
        response = await _handler().execute_command("skills", args)

    marketplace_text = escape_markdown_text(marketplace.as_posix())
    for fragment in expected_fragments:
        assert fragment.replace("{marketplace}", marketplace_text) in response


@pytest.mark.integration
@pytest.mark.asyncio
async def test_skills_help_shows_usage(tmp_path: Path) -> None:
    with settings_from(_write_config(tmp_path)):
        response = await _handler().execute_command("skills", "--help")

    assert (
        "Usage: /skills [list|available|search|discover|add|remove|update|registry|help]"
        in response
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_skills_add_remove_refreshes_system_prompt(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    _write_skill(repo_root / "skills" / "test-skill")
    marketplace = _write_marketplace(tmp_path / "marketplace.json", repo_root.as_posix())
    manager_dir = tmp_path / "managed-skills"
    config_path = _write_config(
        tmp_path,
        "skills:\n"
        f"  directories: ['{manager_dir.as_posix()}']\n"
        f"  marketplace_url: '{marketplace.as_posix()}'\n",
    )

    with settings_from(config_path):
        agent = SkillAgent(name="test-agent")
        agent.set_instruction_context({"workspaceRoot": "/workspace"})
        handler = _handler(agent)

        response = await handler.execute_command("skills", "add test-skill")
        assert "Installed" in response
        assert agent.instruction_context["workspaceRoot"] == "/workspace"

        status = await handler.execute_command("status", "system")
        assert "MAGIC_SKILL" in status

        response = await handler.execute_command("skills", "remove test-skill")
        assert "Removed" in response
        assert agent.instruction_context["workspaceRoot"] == "/workspace"

        status = await handler.execute_command("status", "system")
        assert "MAGIC_SKILL" not in status


@pytest.mark.integration
@pytest.mark.asyncio
async def test_skills_registry_updates_marketplace_url(tmp_path: Path) -> None:
    marketplace = _write_marketplace(
        tmp_path / "marketplace.json",
        "https://github.com/example/repo",
        description="Skill Description",
    )
    config_path = _write_config(
        tmp_path,
        "skills:\n"
        "  directories: ['.fast-agent/skills']\n"
        "  marketplace_urls: ['https://example.com/marketplace.json']\n",
    )

    with settings_from(config_path):
        response = await _handler().execute_command("skills", f"registry {marketplace.as_posix()}")

        assert "Registry set to" in response
        assert escape_markdown_text(marketplace.as_posix()) in response
        # Active registry is updated
        assert get_settings().skills.marketplace_url == marketplace.as_posix()
        # Configured list is preserved
        assert get_settings().skills.marketplace_urls == ["https://example.com/marketplace.json"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_skills_registry_numbered_selection(tmp_path: Path) -> None:
    """Test selecting a registry by number from the configured list."""
    marketplaces = [
        _write_marketplace(
            tmp_path / f"marketplace{index}.json",
            "https://github.com/example/repo",
            name=f"skill{index}",
            description=f"Skill {index}",
        )
        for index in (1, 2)
    ]
    config_path = _write_config(
        tmp_path,
        "skills:\n"
        "  directories: ['.fast-agent/skills']\n"
        "  marketplace_urls:\n" + "".join(f"    - '{path.as_posix()}'\n" for path in marketplaces),
    )

    with settings_from(config_path):
        handler = _handler()

        # Show registry list
        response = await handler.execute_command("skills", "registry")
        assert "\\[ 1\\]" in response
        assert "\\[ 2\\]" in response

        # Select by number
        response = await handler.execute_command("skills", "registry 2")
        assert "Registry set to" in response
        assert get_settings().skills.marketplace_url == marketplaces[1].as_posix()
        # Configured list is preserved
        marketplace_urls = get_settings().skills.marketplace_urls or []
        assert len(marketplace_urls) == 2

        # Invalid number
        response = await handler.execute_command("skills", "registry 99")
        assert "Invalid registry number" in response
