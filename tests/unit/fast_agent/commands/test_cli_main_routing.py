"""CLI routing contracts, exercised through the actual Typer app and console entry point."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from fast_agent.cli import __main__ as cli_main
from fast_agent.cli.commands import acp, go, serve
from fast_agent.cli.runtime.session_resume import resume_session_id
from fast_agent.ui.live.stream_renderer import strip_ansi

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from fast_agent.cli.runtime.run_request import AgentRunRequest

    Launch = Callable[[list[str]], AgentRunRequest]


@pytest.fixture
def launch(monkeypatch: pytest.MonkeyPatch) -> Launch:
    requests: list[AgentRunRequest] = []
    for command in (go, serve, acp):
        monkeypatch.setattr(command, "run_request", requests.append)
    monkeypatch.setattr(go, "_maybe_offer_recommended_plugins", lambda *_: None)
    monkeypatch.setattr(go, "_resolve_request_update_notice", lambda **_: None)

    def invoke(args: list[str]) -> AgentRunRequest:
        result = CliRunner().invoke(cli_main.app, args)
        assert result.exit_code == 0, (result.output, result.exception)
        (request,) = requests
        return request

    return invoke


@pytest.mark.parametrize(
    "args",
    [
        ["--quiet", "--timeout", "30", "-m", "serve"],
        ["-t", "30", "-mserve", "-q"],
        ["-q", "go", "-t30", "--message=serve"],
        ["-m", "serve", "--timeout=30", "-q"],
        ["go", "-qm", "serve", "--timeout", "30"],
    ],
)
def test_run_options_are_order_independent(launch: Launch, args: list[str]) -> None:
    request = launch([*args, "--no-home"])
    assert request.mode == "interactive"
    assert request.message == "serve"
    assert request.quiet is True
    assert request.timeout_seconds == 30


def test_short_cluster_routes_the_entire_option_to_go(launch: Launch) -> None:
    request = launch(["-qx", "-mhi", "--no-home"])
    assert request.shell_runtime is True
    assert request.quiet is True
    assert request.message == "hi"


@pytest.mark.parametrize("args", [["--isolated", "-m", "hi"], ["-mhi", "--isolated"]])
def test_isolated_routes_to_one_shot(launch: Launch, args: list[str]) -> None:
    request = launch(args)
    assert request.isolated is True
    assert request.message == "hi"


@pytest.mark.parametrize("option", ["--home", "--workspace"])
def test_session_selector_alone_starts_go(
    launch: Launch, option: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "demo").mkdir()
    monkeypatch.chdir(tmp_path)
    request = launch([option, "demo", "--no-update-check"])
    assert request.is_repl
    assert (request.home if option == "--home" else request.workspace) == tmp_path / "demo"


@pytest.mark.parametrize("args", [["--home", "demo", "--version"], ["--version", "--home=demo"]])
def test_version_keeps_root_precedence(args: list[str]) -> None:
    result = CliRunner().invoke(cli_main.app, args)
    assert result.exit_code == 0, result.output
    assert "fast-agent-mcp v" in strip_ansi(result.output)


@pytest.mark.parametrize(
    ("args", "usage"),
    [
        (["-h"], "fast-agent [OPTIONS]"),
        (["--home", "serve", "--help"], "fast-agent [OPTIONS]"),
        (["--home=demo", "cards", "-h"], "fast-agent cards [OPTIONS]"),
        (["--home", "demo", "demo", "--help"], "fast-agent demo [OPTIONS]"),
        (["--", "demo", "--help"], "fast-agent demo [OPTIONS]"),
        (["--pack", "alpha", "--help"], "fast-agent go [OPTIONS]"),
        (["--no-shell", "-h"], "fast-agent go [OPTIONS]"),
        (["-E", "hf-gpu", "--help"], "fast-agent go [OPTIONS]"),
        (["--model-url", "http://localhost:8000", "-h"], "fast-agent go [OPTIONS]"),
        (["--model-auth", "token", "-h"], "fast-agent go [OPTIONS]"),
        (["--model-api-key-env", "KEY", "-h"], "fast-agent go [OPTIONS]"),
        (["--serve", "-h"], "fast-agent serve [OPTIONS]"),
    ],
)
def test_help_targets_selected_command(args: list[str], usage: str) -> None:
    result = CliRunner().invoke(cli_main.app, args, prog_name="fast-agent")
    assert result.exit_code == 0, result.output
    assert usage in strip_ansi(result.output)


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--home"], "requires an argument"),
        (["--home", "demo", "--no-home"], "Cannot combine --no-home with --home"),
        (["--unknown", "-m", "hello"], "No such option: --unknown"),
        (["serv"], "Did you mean 'serve'"),
        (["go", "--modle", "example"], "No such option: --modle"),
        (["serve", "--model"], "requires an argument"),
        (["acp", "--resume"], "requires an argument"),
        (["go", "--", "-xx"], "No such command"),
    ],
)
def test_invalid_input_is_reported_by_typer(args: list[str], error: str) -> None:
    result = CliRunner().invoke(cli_main.app, args)
    assert result.exit_code == 2, result.output
    assert error in strip_ansi(result.output)


@pytest.mark.parametrize(
    "args", [["--model"], ["go", "--model="], ["--models", "-x"], ["go", "--model"]]
)
def test_bare_model_opens_picker(launch: Launch, args: list[str]) -> None:
    request = launch([*args, "--no-home"])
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
    assert "--model without a value" in strip_ansi(result.output)


@pytest.mark.parametrize(
    ("args", "resume"),
    [
        (["--resume"], None),
        (["go", "--resume=", "-x"], None),
        (["--resume", "latest"], None),
        (["--resume", "serve"], "serve"),
    ],
)
def test_resume_resolves_latest_and_named_sessions(
    launch: Launch, args: list[str], resume: str | None
) -> None:
    request = launch(args)
    assert request.resume is not None
    assert resume_session_id(request) == resume


@pytest.mark.parametrize(
    ("args", "transport"),
    [
        (["--serve", "mcp"], "http"),
        (["--serve=stdio"], "stdio"),
        (["--serve", "acp"], "acp"),
        (["serve", "a2a"], "a2a"),
        (["acp"], "acp"),
    ],
)
def test_server_aliases_and_agent_shorthand(
    launch: Launch, args: list[str], transport: str
) -> None:
    request = launch(["--home", "demo", *args, "-xx", "--image-gen=xai"])
    assert request.mode == "serve"
    assert request.transport == transport
    assert request.shell_runtime is True
    assert request.subagents is True
    assert request.image_gen is True
    assert request.image_gen_model == "xai"


def test_serve_option_value_does_not_enable_tools(launch: Launch) -> None:
    request = launch(["--serve=stdio", "--name", "-xx", "--no-home"])
    assert request.name == "-xx"
    assert request.shell_runtime is False
    assert request.subagents is None


@pytest.mark.parametrize(
    ("args", "model"), [(["-xx", "--image-gen="], None), (["--image-gen=xai", "-xx"], "xai")]
)
def test_implicit_go_shorthand(launch: Launch, args: list[str], model: str | None) -> None:
    request = launch([*args, "--no-home"])
    assert request.shell_runtime is True
    assert request.subagents is True
    assert request.image_gen is True
    assert request.image_gen_model == model


def test_main_converts_keyboard_interrupt_to_clean_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli_main, "app", lambda: (_ for _ in ()).throw(KeyboardInterrupt()))

    with pytest.raises(SystemExit) as exc_info:
        cli_main.main()

    assert exc_info.value.code == 130


@pytest.mark.parametrize("command", [[], ["go"]])
@pytest.mark.parametrize(
    ("flag_order", "expect_picker"),
    [
        (["--atif2-exclude-tool-errors", "--model"], True),
        (["--model", "--atif2-exclude-tool-errors"], True),
        (["--atif2-exclude-tool-errors", "--atif2-with-session", "--resume"], False),
        (["--resume", "--atif2-with-session", "--atif2-exclude-tool-errors"], False),
    ],
)
def test_cli_main_preserves_bare_model_and_resume_with_atif2_flag_across_orders(
    command: list[str],
    flag_order: list[str],
    expect_picker: bool,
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
    if expect_picker:
        assert request.resume is None
        assert not request.allow_sessions
    else:
        assert request.allow_sessions
        assert request.resume is not None
        assert resume_session_id(request) is None


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--atif2-with-session"], "--atif2-output"),
        (["--atif2", "run.atif.jsonl", "--resume"], "--atif2-with-session"),
        (["--resume", "latest", "--atif2-output", "run.atif.jsonl"], "--atif2-with-session"),
        (["--atif2", "run.atif.jsonl", "--atif2-with-session", "--no-home"], "--no-home"),
        (
            ["--atif2", "run.atif.jsonl", "--atif2-with-session", "--isolated", "-m", "hi"],
            "--isolated",
        ),
    ],
)
def test_invalid_atif_session_options(
    args: list[str], expected: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli_main.app, ["go", *args])
    assert result.exit_code == 2, result.output
    assert expected in strip_ansi(result.output)
    assert not list(tmp_path.glob("*.jsonl"))
