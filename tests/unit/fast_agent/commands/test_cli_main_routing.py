from __future__ import annotations

import sys
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import typer.main
from typer.core import TyperOption
from typer.testing import CliRunner

from fast_agent.cli import __main__ as cli_main
from fast_agent.cli import constants as cli_constants
from fast_agent.cli.__main__ import _first_positional_argument

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (["--agent-profile", "serve", "go", "--help"], "go"),
        (["--home", "demo", "demo", "--help"], "demo"),
        (["--home", "demo", "--message", "hi"], None),
        (["-m", "serve", "--help"], None),
        (["--home=demo", "cards", "--help"], "cards"),
        (["--", "demo"], "demo"),
    ],
)
def test_first_positional_argument_skips_option_values(
    arguments: list[str],
    expected: str | None,
) -> None:
    assert _first_positional_argument(arguments) == expected


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["fast-agent", "--agent-profile", "serve", "--model", "kimi"],
            ["fast-agent", "go", "--agent-profile", "serve", "--model", "kimi"],
        ),
        (
            ["fast-agent", "--home", "demo", "--message", "hi", "--help"],
            ["fast-agent", "go", "--home", "demo", "--message", "hi", "--help"],
        ),
        (
            ["fast-agent", "-m", "serve", "--help"],
            ["fast-agent", "go", "-m", "serve", "--help"],
        ),
        (
            ["fast-agent", "-m", "hello", "-q", "--help"],
            ["fast-agent", "go", "-m", "hello", "-q", "--help"],
        ),
        (
            ["fast-agent", "--json-schema", "schema.json", "--message", "hello", "--help"],
            ["fast-agent", "go", "--json-schema", "schema.json", "--message", "hello", "--help"],
        ),
        (
            ["fast-agent", "--pack", "alpha", "--help"],
            ["fast-agent", "go", "--pack", "alpha", "--help"],
        ),
        (
            ["fast-agent", "--environment", "hf-gpu", "--help"],
            ["fast-agent", "go", "--environment", "hf-gpu", "--help"],
        ),
        (
            ["fast-agent", "-E", "hf-gpu", "--help"],
            ["fast-agent", "go", "-E", "hf-gpu", "--help"],
        ),
        (
            ["fast-agent", "--no-shell", "--help"],
            ["fast-agent", "go", "--no-shell", "--help"],
        ),
        (
            ["fast-agent", "--mcp-protocol", "modern", "--help"],
            ["fast-agent", "go", "--mcp-protocol", "modern", "--help"],
        ),
    ],
)
def test_root_go_options_auto_route_to_go(
    argv: list[str],
    expected: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    def capture_app() -> None:
        captured.extend(sys.argv)

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(cli_main, "app", capture_app)

    cli_main.main()

    assert captured == expected


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["fast-agent", "--model"],
            ["fast-agent", "go", "--model", "__picker__"],
        ),
        (
            ["fast-agent", "--model", "--home", "cards"],
            ["fast-agent", "go", "--model", "__picker__", "--home", "cards"],
        ),
        (
            ["fast-agent", "go", "--model"],
            ["fast-agent", "go", "--model", "__picker__"],
        ),
        (
            ["fast-agent", "go", "--model="],
            ["fast-agent", "go", "--model", "__picker__"],
        ),
        (
            ["fast-agent", "go", "--models", "-x"],
            ["fast-agent", "go", "--models", "__picker__", "-x"],
        ),
        (
            ["fast-agent", "serve", "--model"],
            ["fast-agent", "serve", "--model"],
        ),
    ],
)
def test_bare_model_flag_adds_picker_sentinel_only_for_go(
    argv: list[str],
    expected: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    def capture_app() -> None:
        captured.extend(sys.argv)

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(cli_main, "app", capture_app)

    cli_main.main()

    assert captured == expected


@pytest.mark.parametrize("command", [[], ["go"]])
def test_bare_model_sets_force_model_picker_on_request(command, monkeypatch) -> None:
    run = Mock()
    monkeypatch.setattr("fast_agent.cli.commands.go.run_request", run)
    monkeypatch.setattr(sys, "argv", ["fast-agent", *command, "--model", "--no-home"])
    with pytest.raises(SystemExit) as exit_info:
        cli_main.main()
    assert exit_info.value.code == 0
    run.assert_called_once()
    request = run.call_args.args[0]
    assert request.model is None
    assert request.force_model_picker is True


@pytest.mark.parametrize(
    "extra_args",
    [
        ["-m", "hello"],
        ["--resume"],
    ],
)
def test_bare_model_rejects_incompatible_go_options(extra_args: list[str]) -> None:
    result = CliRunner().invoke(cli_main.app, ["go", "--model", *extra_args])
    assert result.exit_code == 2


def test_resume_sentinel_is_not_added_for_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    def capture_app() -> None:
        captured.extend(sys.argv)

    monkeypatch.setattr(sys, "argv", ["fast-agent", "batch", "run", "--resume"])
    monkeypatch.setattr(cli_main, "app", capture_app)

    cli_main.main()

    assert captured == ["fast-agent", "batch", "run", "--resume"]


def test_resume_sentinel_is_added_for_go(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    def capture_app() -> None:
        captured.extend(sys.argv)

    monkeypatch.setattr(sys, "argv", ["fast-agent", "go", "--resume"])
    monkeypatch.setattr(cli_main, "app", capture_app)

    cli_main.main()

    assert captured == ["fast-agent", "go", "--resume", "__latest__"]


def test_root_resume_auto_routes_to_go_and_adds_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    def capture_app() -> None:
        captured.extend(sys.argv)

    monkeypatch.setattr(sys, "argv", ["fast-agent", "--resume"])
    monkeypatch.setattr(cli_main, "app", capture_app)

    cli_main.main()

    assert captured == ["fast-agent", "go", "--resume", "__latest__"]


def test_root_xx_expands_shell_and_subagents_then_routes_to_go(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    def capture_app() -> None:
        captured.extend(sys.argv)

    monkeypatch.setattr(sys, "argv", ["fast-agent", "-xx", "--help"])
    monkeypatch.setattr(cli_main, "app", capture_app)

    cli_main.main()

    assert captured == ["fast-agent", "go", "--shell", "--subagents", "--help"]


def test_root_serve_mcp_routes_to_serve_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    def capture_app() -> None:
        captured.extend(sys.argv)

    monkeypatch.setattr(sys, "argv", ["fast-agent", "--serve", "mcp", "--model", "haiku"])
    monkeypatch.setattr(cli_main, "app", capture_app)

    cli_main.main()

    assert captured == ["fast-agent", "serve", "--model", "haiku"]


def test_root_serve_transport_routes_to_serve_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    def capture_app() -> None:
        captured.extend(sys.argv)

    monkeypatch.setattr(sys, "argv", ["fast-agent", "--home", "demo", "--serve=stdio"])
    monkeypatch.setattr(cli_main, "app", capture_app)

    cli_main.main()

    assert captured == ["fast-agent", "--home", "demo", "serve", "--transport", "stdio"]


def test_demo_subcommand_still_detected_after_env_option_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    def capture_app() -> None:
        captured.extend(sys.argv)

    monkeypatch.setattr(sys, "argv", ["fast-agent", "--home", "demo", "demo", "--help"])
    monkeypatch.setattr(cli_main, "app", capture_app)

    cli_main.main()

    assert captured == ["fast-agent", "--home", "demo", "demo", "--help"]


def test_main_converts_keyboard_interrupt_to_clean_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli_main, "app", lambda: (_ for _ in ()).throw(KeyboardInterrupt()))

    with pytest.raises(SystemExit) as exc_info:
        cli_main.main()

    assert exc_info.value.code == 130


@pytest.mark.parametrize("command", [[], ["go"]])
@pytest.mark.parametrize(
    ("flag_order", "expect_picker", "expect_resume"),
    [
        (["--atif2-exclude-tool-errors", "--model"], True, None),
        (["--model", "--atif2-exclude-tool-errors"], True, None),
        (["--atif2-exclude-tool-errors", "--resume"], False, cli_constants.RESUME_LATEST_SENTINEL),
        (["--resume", "--atif2-exclude-tool-errors"], False, cli_constants.RESUME_LATEST_SENTINEL),
    ],
)
def test_cli_main_preserves_bare_model_and_resume_with_atif2_flag_across_orders(
    command: list[str],
    flag_order: list[str],
    expect_picker: bool,
    expect_resume: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = Mock()
    trace_path = tmp_path / "trace.atif.jsonl"
    home_path = tmp_path / "home"
    monkeypatch.setattr("fast_agent.cli.commands.go.run_request", run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["fast-agent", *command, "--home", str(home_path), "--atif2", str(trace_path), *flag_order],
    )

    with pytest.raises(SystemExit) as exit_info:
        cli_main.main()

    assert exit_info.value.code == 0
    run.assert_called_once()
    request = run.call_args.args[0]
    assert request.atif2_output == trace_path.resolve()
    assert request.atif2_exclude_tool_errors is True
    assert request.force_model_picker is expect_picker
    assert request.resume == expect_resume


def test_cli_option_arity_matches_typer_commands() -> None:
    from fast_agent.cli.commands.acp import app as acp_app
    from fast_agent.cli.commands.go import app as go_app
    from fast_agent.cli.commands.serve import app as serve_app

    for label, typer_app in (
        ("root", cli_main.app),
        ("go", go_app),
        ("serve", serve_app),
        ("acp", acp_app),
    ):
        cmd = typer.main.get_command(typer_app)
        for param in cmd.params:
            if not isinstance(param, TyperOption):
                continue
            for opt in (*param.opts, *param.secondary_opts):
                if param.is_flag:
                    expected = (1, 1)
                elif opt in cli_constants.LONG_OPTIONS_WITH_OPTIONAL_VALUES:
                    expected = (2, 1)
                else:
                    expected = (2, 2)
                actual = (
                    cli_constants.option_value_step([opt, "value"], 0),
                    cli_constants.option_value_step([opt, "--other"], 0),
                )
                assert actual == expected, f"{label} {opt!r} arity mismatch: {actual} != {expected}"
