"""Integration tests for ACP /packs manager commands."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.utils.markdown import escape_markdown_text
from tests.support.acp_slash import make_provider_slash_handler, settings_from
from tests.support.git_fixtures import commit_all as _commit_all
from tests.support.git_fixtures import init_git_repo as _init_repo

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.acp.slash_commands import SlashCommandHandler


@dataclass
class StubAgent:
    name: str
    message_history: list[Any] = field(default_factory=list)
    llm: Any = None
    context: Any = None
    usage_accumulator: Any = None
    config: Any = field(default_factory=lambda: SimpleNamespace(model=None))

    def clear(self, clear_prompts: bool = False) -> None:
        self.message_history.clear()

    def load_message_history(self, messages: list[Any]) -> None:
        self.message_history = list(messages)


def _handler() -> SlashCommandHandler:
    return make_provider_slash_handler({"test-agent": StubAgent(name="test-agent")}, "test-agent")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cards_add_and_remove(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)

    pack_root = repo / "packs" / "alpha"
    (pack_root / "agent-cards").mkdir(parents=True)
    (pack_root / "agent-cards" / "alpha.md").write_text(
        "---\nname: alpha\nmodel: passthrough\n---\n\nhello\n",
        encoding="utf-8",
    )
    (pack_root / "README.md").write_text(
        "# Alpha Pack\n\nThis README should not intercept removal.\n",
        encoding="utf-8",
    )
    (pack_root / "card-pack.yaml").write_text(
        "schema_version: 1\n"
        "name: alpha\n"
        "kind: card\n"
        "install:\n"
        "  agent_cards: ['agent-cards/alpha.md']\n"
        "  tool_cards: []\n"
        "  files: []\n",
        encoding="utf-8",
    )
    _commit_all(repo, "initial")

    marketplace_path = tmp_path / "marketplace.json"
    marketplace_path.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "name": "alpha",
                        "kind": "card",
                        "repo_url": repo.as_posix(),
                        "repo_path": "packs/alpha",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    home_root = tmp_path / ".fast-agent"
    config_path = tmp_path / "fastagent.config.yaml"
    config_path.write_text(
        "default_model: passthrough\n"
        f"home: '{home_root.as_posix()}'\n"
        "cards:\n"
        f"  marketplace_url: '{marketplace_path.as_posix()}'\n",
        encoding="utf-8",
    )

    with settings_from(config_path):
        handler = _handler()

        add_response = await handler.execute_command("packs", "add alpha")
        assert "Installed card pack: alpha" in add_response
        assert (home_root / "agent-cards" / "alpha.md").exists()

        list_response = await handler.execute_command("packs", "")
        assert "alpha" in list_response

        remove_response = await handler.execute_command("packs", "remove")
        assert "Removed card pack: alpha" in remove_response
        assert not (home_root / "agent-cards" / "alpha.md").exists()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cards_registry_numbered_selection(tmp_path: Path) -> None:
    marketplace1 = tmp_path / "marketplace1.json"
    marketplace1.write_text('{"entries": []}', encoding="utf-8")
    marketplace2 = tmp_path / "marketplace2.json"
    marketplace2.write_text('{"entries": []}', encoding="utf-8")

    config_path = tmp_path / "fastagent.config.yaml"
    config_path.write_text(
        "default_model: passthrough\n"
        "cards:\n"
        "  marketplace_urls:\n"
        f"    - '{marketplace1.as_posix()}'\n"
        f"    - '{marketplace2.as_posix()}'\n",
        encoding="utf-8",
    )

    with settings_from(config_path):
        handler = _handler()

        registry_list = await handler.execute_command("packs", "registry")
        assert "\\[ 1\\]" in registry_list
        assert "\\[ 2\\]" in registry_list

        set_response = await handler.execute_command("packs", "registry 2")
        assert "No card packs found in the registry; registry unchanged." in set_response
        assert escape_markdown_text(marketplace2.as_posix()) in set_response

        invalid = await handler.execute_command("packs", "registry 99")
        assert "Invalid registry number" in invalid
