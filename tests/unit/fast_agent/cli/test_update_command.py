"""Upgrade is an explicit uv operation, never a prompt or a second CLI invocation."""

from __future__ import annotations

from subprocess import CompletedProcess
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from fast_agent.cli.main import app


@pytest.mark.parametrize("status", [0, 17])
def test_update_runs_uv_and_preserves_status(status: int) -> None:
    command = ("uv", "tool", "install", "-U", "fast-agent-mcp")
    with patch("fast_agent.cli.commands.update.subprocess.run") as run:
        run.return_value = CompletedProcess(command, status)
        result = CliRunner().invoke(app, ["update"])

    run.assert_called_once_with(command, check=False)
    assert result.exit_code == status
    if status:
        assert " ".join(command) in result.output
    else:
        assert not result.output


def test_update_without_uv_explains_recovery() -> None:
    with patch("fast_agent.cli.commands.update.subprocess.run", side_effect=FileNotFoundError):
        result = CliRunner().invoke(app, ["update"])
    assert result.exit_code == 1
    assert "uv on PATH" in result.output
    assert "https://docs.astral.sh/uv/" in result.output
    assert "package manager" in result.output
