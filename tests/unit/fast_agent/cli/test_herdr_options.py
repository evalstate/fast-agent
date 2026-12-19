"""Herdr options between the CLI, user configuration and runtime settings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError
from typer._click.utils import strip_ansi
from typer.testing import CliRunner

from fast_agent.cli.commands import go, serve
from fast_agent.cli.runtime.agent_setup import _build_fast_agent
from fast_agent.config import Settings

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.cli.runtime.run_request import AgentRunRequest


def test_herdr_settings() -> None:
    defaults = Settings()
    assert defaults.herdr.enabled == "auto"
    assert defaults._herdr_interactive is False
    assert defaults._herdr_override is None
    assert defaults._herdr_worker_parent is None
    for enabled in ("auto", True, False):
        settings = Settings.model_validate({"herdr": {"enabled": enabled}})
        assert settings.herdr.enabled == enabled
    with pytest.raises(ValidationError, match="herdr.enabled"):
        Settings.model_validate({"herdr": {"enabled": "invalid"}})


@pytest.mark.parametrize(
    ("args", "interactive", "override"),
    [
        ([], True, None),
        (["--no-herdr"], True, False),
        (["--herdr"], True, True),
        (["-m", "hello"], False, False),
        (["-p", "prompt.txt"], False, False),
        (["-m", "hello", "--herdr"], False, True),
        (["-p", "prompt.txt", "--herdr"], False, True),
        (["-m", "hello", "--isolated"], False, False),
    ],
)
def test_go_herdr_runtime_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    args: list[str],
    interactive: bool,
    override: bool | None,
) -> None:
    config = tmp_path / "fast-agent.yaml"
    config.write_text("herdr:\n  enabled: true\n", encoding="utf-8")
    requests: list[AgentRunRequest] = []
    monkeypatch.setattr(go, "run_request", requests.append)
    result = CliRunner().invoke(go.app, ["--quiet", "-c", str(config), *args])
    assert result.exit_code == 0, result.output
    (request,) = requests
    settings = _build_fast_agent(request)._settings
    assert settings.herdr.enabled is True
    assert settings._herdr_interactive is interactive
    assert settings._herdr_override is override


def test_worker_parent_is_private_and_independent_of_subagents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[AgentRunRequest] = []
    monkeypatch.setattr(go, "run_request", requests.append)
    result = CliRunner().invoke(
        go.app, ["--no-home", "--herdr", "--no-subagents", "--herdr-worker-parent", "t42"]
    )
    assert result.exit_code == 0, result.output
    (request,) = requests
    assert request.subagents is False
    settings = _build_fast_agent(request)._settings
    assert settings._herdr_override is True
    assert settings._herdr_worker_parent == "t42"
    assert "_herdr_worker_parent" not in settings.model_dump()

    help_text = strip_ansi(CliRunner().invoke(go.app, ["--help"]).output)
    assert "--herdr" in help_text and "--no-herdr" in help_text
    assert "--herdr-worker-parent" not in help_text


def test_serve_disables_herdr(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[AgentRunRequest] = []
    monkeypatch.setattr(serve, "run_request", requests.append)
    result = CliRunner().invoke(serve.app, ["--no-home"])
    assert result.exit_code == 0, result.output
    (request,) = requests
    settings = _build_fast_agent(request)._settings
    assert settings._herdr_interactive is False
    assert settings._herdr_override is False
    assert "--herdr" not in strip_ansi(CliRunner().invoke(serve.app, ["--help"]).output)


@pytest.mark.parametrize(
    "args",
    [["--isolated", "-m", "hi", "--herdr"], ["--herdr-worker-parent", " "]],
)
def test_invalid_herdr_options(args: list[str]) -> None:
    result = CliRunner().invoke(go.app, args)
    assert result.exit_code == 2
    assert "--herdr" in strip_ansi(result.output)
