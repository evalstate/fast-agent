"""Test loading global MCP servers without importing unrelated home settings."""

from __future__ import annotations

from textwrap import dedent
from typing import TYPE_CHECKING

import pytest

from fast_agent.config import get_settings

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def global_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    user_home = tmp_path / "user"
    user_home.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.chdir(project)
    return user_home / ".fast-agent"


def _write_yaml(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(contents).lstrip(), encoding="utf-8")


def test_global_servers_are_detached_and_only_use_their_own_secrets(
    global_home: Path, tmp_path: Path
) -> None:
    _write_yaml(
        global_home / "fast-agent.yaml",
        """
        default_model: global-model
        mcp:
          client: {max_consecutive_wakes: 5}
          servers:
            docs:
              target: https://global.example.invalid/mcp
              headers: {X-Config-Header: global-config}
              load_on_start: true
            fetch: {target: uvx mcp-server-fetch}
            shared: {target: https://global.example.invalid/mcp, auto_connect: true}
        """,
    )
    _write_yaml(
        global_home / "fast-agent.secrets.yaml",
        """
        llm_retries: 17
        mcp:
          servers:
            docs: {headers: {X-Test-Token: global-token}}
            shared: {headers: {X-Global-Secret: must-not-merge}}
            undeclared: {headers: {X-Token: ignored}}
        """,
    )
    project_home = tmp_path / "project" / ".fast-agent"
    _write_yaml(
        project_home / "fast-agent.yaml",
        "mcp: {servers: {shared: {target: https://project.example.invalid/mcp}}}",
    )
    _write_yaml(
        project_home / "fast-agent.secrets.yaml",
        "mcp: {servers: {shared: {headers: {X-Test-Token: project-token}}}}",
    )

    settings = get_settings()
    assert settings.default_model is None
    assert settings.llm_retries != 17
    assert settings.mcp is not None
    assert settings.mcp.client.max_consecutive_wakes != 5
    servers = settings.mcp.servers
    assert set(servers) == {"docs", "fetch", "shared"}
    assert servers["shared"].url == "https://project.example.invalid/mcp"
    assert servers["shared"].headers == {"X-Test-Token": "project-token"}
    assert servers["shared"].load_on_start
    assert not servers["shared"].auto_connect
    assert not servers["fetch"].load_on_start
    assert not servers["docs"].load_on_start
    assert servers["docs"].headers == {
        "X-Config-Header": "global-config",
        "X-Test-Token": "global-token",
    }


def test_global_auto_connect_is_opt_in_and_keeps_explicit_load_policy(
    global_home: Path, tmp_path: Path
) -> None:
    _write_yaml(
        global_home / "fast-agent.yaml",
        """
        mcp:
          servers:
            docs: {target: https://docs.example.invalid/mcp, auto_connect: true}
            enabled: {command: echo, auto_connect: true, load_on_start: true}
            disabled: {command: echo, auto_connect: true, load_on_start: false}
            legacy: {command: echo, load_on_start: true}
        """,
    )
    _write_yaml(
        global_home / "fast-agent.secrets.yaml",
        "mcp: {servers: {docs: {headers: {X-Test-Token: global-token}}}}",
    )
    _write_yaml(
        tmp_path / "project" / "fast-agent.yaml",
        "mcp: {servers: {local: {command: echo, auto_connect: true}}}",
    )

    mcp = get_settings().mcp
    assert mcp is not None
    assert mcp.servers["local"].auto_connect
    assert mcp.servers["local"].load_on_start
    assert mcp.servers["docs"].auto_connect
    assert mcp.servers["docs"].load_on_start
    assert mcp.servers["docs"].headers == {"X-Test-Token": "global-token"}
    assert mcp.servers["enabled"].load_on_start
    assert not mcp.servers["disabled"].load_on_start
    assert not mcp.servers["legacy"].auto_connect
    assert not mcp.servers["legacy"].load_on_start


@pytest.mark.parametrize("env_home", [False, True])
def test_no_home_skips_global_servers(
    global_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_home: bool
) -> None:
    if env_home:
        global_home = tmp_path / "env-home"
        monkeypatch.setenv("FAST_AGENT_HOME", str(global_home))
    _write_yaml(global_home / "fast-agent.yaml", "mcp: {servers: {shared: {command: echo}}}")
    _write_yaml(
        tmp_path / "project" / "fast-agent.yaml", "mcp: {servers: {local: {command: echo}}}"
    )
    mcp = get_settings(no_home=True).mcp
    assert mcp is not None
    assert set(mcp.servers) == {"local"}


def test_env_home_supplies_global_servers_for_an_explicit_home(
    global_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_home = tmp_path / "env-home"
    explicit_home = tmp_path / "explicit-home"
    monkeypatch.setenv("FAST_AGENT_HOME", str(env_home))
    for home, name in [(global_home, "ignored"), (env_home, "shared"), (explicit_home, "local")]:
        _write_yaml(home / "fast-agent.yaml", f"mcp:\n  servers:\n    {name}: {{command: echo}}")

    mcp = get_settings(home=explicit_home).mcp
    assert mcp is not None
    assert set(mcp.servers) == {"shared", "local"}
    assert not mcp.servers["shared"].load_on_start
    assert mcp.servers["local"].load_on_start


@pytest.mark.parametrize("explicit_config", [False, True])
def test_active_global_config_retains_normal_behavior(
    global_home: Path, monkeypatch: pytest.MonkeyPatch, explicit_config: bool
) -> None:
    config = global_home / "fast-agent.yaml"
    _write_yaml(config, "mcp: {servers: {active: {command: echo}}}")
    if not explicit_config:
        monkeypatch.setenv("FAST_AGENT_HOME", str(global_home))
    settings = get_settings(config_path=config if explicit_config else None)
    assert settings.mcp is not None
    assert settings.mcp.servers["active"].load_on_start
