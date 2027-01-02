from __future__ import annotations

import subprocess
import sys

import pytest
import typer.main
from typer.testing import CliRunner

from fast_agent.cli.main import LazyGroup, app
from fast_agent.ui.live.stream_renderer import strip_ansi


def test_root_help_does_not_import_lazy_subcommands() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from typer.testing import CliRunner; "
                "from fast_agent.cli.main import app; "
                "cases = [['--help'], ['-h'], ['--version'], ['--no-update-check']]; "
                "results = [CliRunner().invoke(app, args) for args in cases]; "
                "assert all(r.exit_code == 0 for r in results), [r.exception for r in results]; "
                "loaded = [m for m in sys.modules if m.startswith('fast_agent.cli.commands.')]; "
                "assert not loaded, loaded"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(sys.version_info < (3, 15), reason="__lazy_modules__ requires Python 3.15+")
def test_help_defers_lazy_modules() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from typer.testing import CliRunner; "
                "from fast_agent.cli.main import app; "
                "deferred = {'fast_agent.cli.update_check', 'fast_agent.cli.display', "
                "'fast_agent.mcp.connect_targets'}; "
                "results = [CliRunner().invoke(app, args) for args in (['--help'], ['go', '--help'])]; "
                "assert all(r.exit_code == 0 for r in results), [r.exception for r in results]; "
                "assert deferred.isdisjoint(sys.modules), deferred & sys.modules.keys()"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_root_help_metadata_matches_subcommand_help() -> None:
    root_command = typer.main.get_command(app)
    assert isinstance(root_command, LazyGroup)
    context = typer.Context(root_command)

    for name in root_command.list_commands(context):
        advertised = root_command.commands[name].help
        command = root_command.get_command(context, name)
        assert command is not None
        assert (command.short_help or command.help) == advertised, name


@pytest.mark.parametrize("name", ["cards", "plugins", "skills"])
def test_management_commands_are_reachable_from_root(name: str) -> None:
    result = CliRunner().invoke(app, [name, "--help"])
    assert result.exit_code == 0, result.output
    assert "list" in result.output
    assert "add" in result.output


@pytest.mark.parametrize("args", [[], ["-q"]])
def test_root_without_run_options_shows_overview(
    args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("fast_agent.cli.main.should_run_update_check", lambda **_: False)
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "fast-agent go --help" in strip_ansi(result.output)


def test_verbose_plain_overview_lists_aliases() -> None:
    result = CliRunner().invoke(app, ["-v", "--no-color", "--no-update-check"])
    assert result.exit_code == 0, result.output
    assert "bootstrap" in result.output
    assert "quickstart" in result.output
    assert "\x1b[" not in result.output


@pytest.mark.parametrize("command", ["go", "local", "acp"])
def test_leaf_help_does_not_advertise_subcommands(command: str) -> None:
    result = CliRunner().invoke(app, [command, "-h"], prog_name="fast-agent")
    assert result.exit_code == 0, result.output
    usage = strip_ansi(result.output).strip().splitlines()[0].strip()
    assert usage == f"Usage: fast-agent {command} [OPTIONS]"
