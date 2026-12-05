"""Integration tests for ACP /plugins manager commands."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from tests.support.acp_slash import make_provider_slash_handler, settings_from

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class StubAgent:
    name: str
    config: Any = field(default_factory=lambda: SimpleNamespace(model=None))


def _write_plugin(plugins_root: Path, name: str) -> None:
    plugin_root = plugins_root / name
    plugin_root.mkdir(parents=True, exist_ok=True)
    (plugin_root / "plugin.yaml").write_text(
        "schema_version: 1\n"
        f"name: {name}\n"
        "description: Test plugin\n"
        "commands:\n"
        f"  {name}:\n"
        "    description: Run test plugin\n"
        "    handler: ./commands.py:run\n",
        encoding="utf-8",
    )
    (plugin_root / "commands.py").write_text(
        "async def run(ctx):\n    return 'ok'\n",
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_acp_plugins_lists_project_and_global_plugins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global_home = tmp_path / "global-home"
    home_root = tmp_path / "project-env"
    _write_plugin(global_home / "plugins", "discover")
    _write_plugin(home_root / "plugins", "images")
    (global_home / "fast-agent.yaml").write_text(
        "plugins:\n  enabled: ['discover']\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text(
        f"default_model: passthrough\nhome: '{home_root.as_posix()}'\n"
        "plugins:\n  enabled: ['images']\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FAST_AGENT_HOME", global_home.as_posix())

    with settings_from(config_path):
        handler = make_provider_slash_handler({"dev": StubAgent("dev")}, "dev")

        response = await handler.execute_command("plugins", "")

        assert "project plugins directory" in response
        assert "global plugins directory" in response
        assert "images" in response
        assert "discover" in response
