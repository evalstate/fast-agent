"""Unit tests for `--live` CLI options, TUISettings, OSC 7577 resume, and TTY stream control."""

from __future__ import annotations

import io
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock

import pytest
import typer
from typer.testing import CliRunner

from fast_agent.cli import __main__ as cli_main
from fast_agent.cli.constants import (
    GO_SPECIFIC_OPTIONS,
    normalize_convenience_flag_args,
    normalize_model_flag_args,
    normalize_resume_flag_args,
)
from fast_agent.cli.runtime.program_resume import build_cli_resume_command, capture_cli_invocation
from fast_agent.cli.runtime.request_builders import build_command_run_request
from fast_agent.config import Settings, TUISettings
from fast_agent.human_input.elicitation_handler import (
    elicitation_input_callback,
    use_live_elicitation_prompt,
)
from fast_agent.human_input.types import HumanInputRequest
from fast_agent.integrations import program_status
from fast_agent.ui import prompt_marks
from fast_agent.ui.live.stream_renderer import strip_ansi
from fast_agent.ui.terminal_streams import (
    emit_tty_control,
    unwrap_tty_stream,
    use_tty_control_stream,
)

if TYPE_CHECKING:
    from pathlib import Path


class _FakeTty(io.StringIO):
    def isatty(self) -> bool:
        return True


class _FakeCapture(io.StringIO):
    def isatty(self) -> bool:
        return False


def _base_request_kwargs(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "fast-agent",
        "instruction_option": None,
        "config_path": None,
        "servers": None,
        "urls": None,
        "auth": None,
        "client_metadata_url": None,
        "agent_cards": None,
        "card_tools": None,
        "model": "sonnet",
        "message": None,
        "prompt_file": None,
        "result_file": None,
        "resume": None,
        "npx": None,
        "uvx": None,
        "stdio": None,
        "target_agent_name": None,
        "skills_directory": None,
        "home": None,
        "shell_enabled": False,
        "mode": "interactive",
    }
    base.update(overrides)
    return base


def test_live_options_in_go_specific_options() -> None:
    assert "--live" in GO_SPECIFIC_OPTIONS
    assert "--no-live" in GO_SPECIFIC_OPTIONS
    assert "--live-mode" in GO_SPECIFIC_OPTIONS


def test_convenience_flag_normalization_for_live() -> None:
    args = ["fast-agent", "--live=stream", "--shell"]
    normalize_convenience_flag_args(args, start_index=1)
    assert args == ["fast-agent", "--live", "--live-mode", "stream", "--shell"]

    args2 = ["fast-agent", "--live=false"]
    normalize_convenience_flag_args(args2, start_index=1)
    assert args2 == ["fast-agent", "--no-live"]

    args3 = ["fast-agent", "--live=workbench"]
    normalize_convenience_flag_args(args3, start_index=1)
    assert args3 == ["fast-agent", "--live", "--live-mode", "workbench"]

    args4 = ["fast-agent", "--live=screen"]
    normalize_convenience_flag_args(args4, start_index=1)
    assert args4 == ["fast-agent", "--live", "--live-mode", "screen"]
    req_screen = build_command_run_request(**_base_request_kwargs(live_mode="screen"))
    assert req_screen.live is True
    assert req_screen.live_mode == "fullscreen"

    req_reflow = build_command_run_request(**_base_request_kwargs(live_mode="reflow"))
    assert req_reflow.live is True
    assert req_reflow.live_mode == "fullscreen"


def test_build_command_run_request_live_validation() -> None:
    req = build_command_run_request(**_base_request_kwargs(live=True))
    assert req.live is True
    assert req.live_mode is None

    req_stream = build_command_run_request(**_base_request_kwargs(live_mode="stream"))
    assert req_stream.live is True
    assert req_stream.live_mode == "scrollback"

    req_scrollback = build_command_run_request(**_base_request_kwargs(live_mode="scrollback"))
    assert req_scrollback.live is True
    assert req_scrollback.live_mode == "scrollback"

    req_fullscreen = build_command_run_request(**_base_request_kwargs(live_mode="fullscreen"))
    assert req_fullscreen.live is True
    assert req_fullscreen.live_mode == "fullscreen"

    with pytest.raises(typer.BadParameter, match="workbench"):
        build_command_run_request(**_base_request_kwargs(live=True, live_mode="invalid"))

    with pytest.raises(typer.BadParameter, match="--no-live"):
        build_command_run_request(**_base_request_kwargs(live=False, live_mode="workbench"))

    with pytest.raises(typer.BadParameter, match="--message"):
        build_command_run_request(**_base_request_kwargs(live=True, message="hi"))

    with pytest.raises(typer.BadParameter, match="--quiet"):
        build_command_run_request(**_base_request_kwargs(live=True, quiet=True))


def test_tui_settings_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_key in (
        "TUI__LIVE",
        "TUI__LIVE_MODE",
        "TUI__DETAIL",
        "TUI__REASONING",
        "TUI__TOOLS_EXPAND",
        "TUI__GLYPHS",
    ):
        monkeypatch.delenv(env_key, raising=False)
    settings = Settings()
    assert settings.tui.live is True
    assert settings.tui.live_mode == "fullscreen"
    assert settings.tui.detail == "none"
    assert settings.tui.reasoning == "collapse"
    assert settings.tui.tools_expand == "failures"
    assert settings.tui.glyphs == "auto"

    custom = Settings(tui={"live": True, "live_mode": "stream", "detail": "detail"})
    assert custom.tui.live is True
    assert custom.tui.live_mode == "scrollback"
    assert custom.tui.detail == "detail"

    none = Settings(tui={"detail": "none"})
    assert none.tui.detail == "none"
    monkeypatch.setenv("TUI__DETAIL", "none")
    assert Settings().tui.detail == "none"

    scrollback = Settings(tui={"live": True, "live_mode": "scrollback"})
    assert scrollback.tui.live_mode == "scrollback"

    fullscreen = Settings(tui={"live": True, "live_mode": "fullscreen"})
    assert fullscreen.tui.live_mode == "fullscreen"


@pytest.mark.parametrize(
    ("name", "legacy"),
    [("clean", "none"), ("compact", "minimal"), ("standard", "calm"), ("detailed", "detail")],
)
def test_view_mode_config_and_environment(
    monkeypatch: pytest.MonkeyPatch, name: str, legacy: str
) -> None:
    for value in (name, legacy):
        tui = Settings(tui={"detail": value}).tui
        assert tui.detail == legacy
        assert tui.model_dump(mode="json")["detail"] == name
        monkeypatch.setenv("TUI__DETAIL", value)
        assert Settings().tui.detail == legacy


def test_view_mode_schema_and_validation() -> None:
    schema = TUISettings.model_json_schema()["properties"]["detail"]
    assert "$ref" not in schema
    assert schema["default"] == "clean"
    assert schema["enum"] == ["clean", "compact", "standard", "detailed"]
    with pytest.raises(ValueError, match="View Mode"):
        Settings(tui={"detail": "unknown"})


@pytest.mark.parametrize("command", ["go", "local"])
def test_legacy_tui_is_visible_and_old_flag_is_hidden(command: str) -> None:
    result = CliRunner().invoke(cli_main.app, ["--no-update-check", command, "--help"])

    assert result.exit_code == 0, result.output
    help_text = strip_ansi(result.output)
    assert "--tui" in help_text
    assert "--live" in help_text
    assert "--no-live" not in help_text
    assert "0.12.0" in help_text


@pytest.mark.parametrize("command_args", [[], ["go"], ["local"]])
def test_tui_routes_to_interactive_legacy_mode(
    command_args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Mock()
    monkeypatch.setattr("fast_agent.cli.commands.go.run_request", run)
    monkeypatch.setattr(
        "fast_agent.cli.commands.go._resolve_local_llamacpp_model", lambda **_: "passthrough"
    )
    monkeypatch.setattr(
        sys, "argv", ["fast-agent", "--no-update-check", *command_args, "--tui", "--no-home"]
    )

    with pytest.raises(SystemExit) as exc_info:
        cli_main.main()

    assert exc_info.value.code == 0
    request = run.call_args.args[0]
    assert request.is_repl
    assert request.live is False
    assert request.live_mode is None


@pytest.mark.parametrize(
    ("flag", "message"),
    [
        (["--live"], "--live"),
        (["--live-mode", "stream"], "--live-mode"),
        (["--message", "hi"], "--message"),
        (["--prompt-file", "prompt.txt"], "--prompt-file"),
    ],
)
def test_tui_rejects_conflicting_options(flag: list[str], message: str) -> None:
    result = CliRunner().invoke(
        cli_main.app,
        ["--no-update-check", "go", "--tui", *flag],
        color=False,
    )
    assert result.exit_code == 2
    error = strip_ansi(result.output)
    assert "Cannot combine --tui" in error
    assert message in error


@pytest.mark.asyncio
async def test_quiet_repl_explicitly_disables_live_renderer() -> None:
    from fast_agent.cli.runtime.agent_setup import _run_interactive_with_interrupt_recovery

    request = build_command_run_request(**_base_request_kwargs(quiet=True))
    agent_app = Mock(interactive=AsyncMock())
    await _run_interactive_with_interrupt_recovery(
        agent_app, request, session_manager=None, harness_session=None
    )
    assert agent_app.interactive.call_args.kwargs["live"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("term", ["xterm-256color", "dumb"])
async def test_explicit_live_requires_supported_tty(
    term: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from fast_agent.cli.runtime.agent_setup import run_agent_request

    monkeypatch.setenv("TERM", term)
    # In one case stdout is redirected; in the other both streams are TTYs but TERM is dumb.
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: term == "dumb")
    request = build_command_run_request(**_base_request_kwargs(live=True))
    with pytest.raises(SystemExit) as exc_info:
        await run_agent_request(request)

    assert exc_info.value.code == 1
    assert "--live requires an interactive TTY" in capsys.readouterr().err


def test_program_resume_preserves_tui_opt_in(tmp_path: Path) -> None:
    req = build_command_run_request(**_base_request_kwargs(live=False))
    cmd = build_cli_resume_command(req, "sess-123", raw_argv=["fast-agent", "--tui"], cwd=tmp_path)

    assert cmd is not None
    assert cmd.argv[-4:] == ("go", "--tui", "--resume", "sess-123")


def test_program_resume_preserves_live_flags(tmp_path: Path) -> None:
    capture_cli_invocation(
        ["fast-agent", "--live", "--live-mode", "stream", "--shell"],
        cwd=tmp_path,
    )
    req = build_command_run_request(
        **_base_request_kwargs(live=True, live_mode="stream", shell_enabled=True)
    )
    cmd = build_cli_resume_command(req, "sess-123")
    assert cmd is not None
    assert "--live" in cmd.argv
    assert "--live-mode" in cmd.argv
    assert "stream" in cmd.argv
    assert "--resume" in cmd.argv
    assert "sess-123" in cmd.argv


def test_use_tty_control_stream_survives_textual_stdout_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_tty = _FakeTty()
    textual_capture = _FakeCapture()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("FAST_AGENT_DISABLE_PROGRAM_STATUS", raising=False)
    monkeypatch.setattr("sys.stdout", real_tty)

    with use_tty_control_stream(real_tty):
        # Simulate Textual replacing sys.stdout with _PrintCapture (non-TTY).
        monkeypatch.setattr("sys.stdout", textual_capture)
        assert unwrap_tty_stream() is None  # Explicit ordinary check sees non-TTY
        assert unwrap_tty_stream(allow_control_fallback=True) is real_tty
        assert emit_tty_control("\x1b]2;test-title\x1b\\") is True
        prompt_marks.emit_prompt_mark("A", settings=Settings(logger={"enable_prompt_marks": True}))
        reporter = program_status.ProgramStatusReporter()
        reporter.activate()
        reporter.report_state("working", force=True)

    assert "\x1b]2;test-title\x1b\\" in real_tty.getvalue()
    assert "\x1b]133;A\x07" in real_tty.getvalue()
    assert "\x1b]7501;" in real_tty.getvalue()
    assert textual_capture.getvalue() == ""


@pytest.mark.asyncio
async def test_use_live_elicitation_prompt_intercepts_elicitation() -> None:
    captured: list[tuple[str, str, dict[str, Any] | None]] = []

    async def _handler(
        request: HumanInputRequest,
        agent_name: str,
        server_name: str,
        schema: dict[str, Any] | None,
    ) -> str:
        captured.append((agent_name, server_name, schema))
        return '{"confirm": true}'

    req = HumanInputRequest(
        prompt="Confirm deployment?",
        request_id="req-1",
        metadata={
            "requested_schema": {
                "type": "object",
                "properties": {"confirm": {"type": "boolean"}},
                "required": ["confirm"],
            }
        },
    )
    with use_live_elicitation_prompt(_handler):
        resp = await elicitation_input_callback(
            req,
            agent_name="deployer",
            server_name="prod-mcp",
        )
    assert resp.response == '{"confirm": true}'
    assert len(captured) == 1
    assert captured[0][0] == "deployer"
    assert captured[0][1] == "prod-mcp"


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["fast-agent", "--message", "--live=off"],
            ["fast-agent", "--message", "--live=off"],
        ),
        (
            ["fast-agent", "--message", "--live=stream"],
            ["fast-agent", "--message", "--live=stream"],
        ),
        (
            ["fast-agent", "-m", "--live=on"],
            ["fast-agent", "-m", "--live=on"],
        ),
        (
            ["fast-agent", "-m", "-xx"],
            ["fast-agent", "-m", "-xx"],
        ),
        (
            ["fast-agent", "-qm", "--live=off"],
            ["fast-agent", "-qm", "--live=off"],
        ),
        (
            ["fast-agent", "--prompt-file", "--live=screen"],
            ["fast-agent", "--prompt-file", "--live=screen"],
        ),
        (
            ["fast-agent", "--message", "--image-gen=foo"],
            ["fast-agent", "--message", "--image-gen=foo"],
        ),
        (
            ["fast-agent", "--message", "--live=off", "--live=stream"],
            ["fast-agent", "--message", "--live=off", "--live", "--live-mode", "stream"],
        ),
        (
            ["fast-agent", "--message=--live=off", "--live=stream"],
            ["fast-agent", "--message=--live=off", "--live", "--live-mode", "stream"],
        ),
        (
            ["fast-agent", "-m--live=off", "--live=stream"],
            ["fast-agent", "-m--live=off", "--live", "--live-mode", "stream"],
        ),
        (
            ["fast-agent", "--", "--live=off"],
            ["fast-agent", "--", "--live=off"],
        ),
        (
            ["fast-agent", "--resume", "--live=off"],
            ["fast-agent", "--resume", "--no-live"],
        ),
        (
            ["fast-agent", "--model", "--live=stream"],
            ["fast-agent", "--model", "--live", "--live-mode", "stream"],
        ),
    ],
)
def test_convenience_flag_normalization_skips_option_values(
    argv: list[str],
    expected: list[str],
) -> None:
    args = list(argv)
    normalize_convenience_flag_args(args, start_index=1)
    assert args == expected


def test_resume_and_model_normalizers_skip_option_values_and_double_dash() -> None:
    resume_value_args = ["fast-agent", "go", "--message", "--resume"]
    normalize_resume_flag_args(resume_value_args, start_index=1)
    assert resume_value_args == ["fast-agent", "go", "--message", "--resume"]

    resume_after_dash = ["fast-agent", "go", "--", "--resume"]
    normalize_resume_flag_args(resume_after_dash, start_index=1)
    assert resume_after_dash == ["fast-agent", "go", "--", "--resume"]

    model_value_args = ["fast-agent", "go", "--message", "--model"]
    normalize_model_flag_args(model_value_args, start_index=1)
    assert model_value_args == ["fast-agent", "go", "--message", "--model"]

    model_after_dash = ["fast-agent", "go", "--", "--model"]
    normalize_model_flag_args(model_after_dash, start_index=1)
    assert model_after_dash == ["fast-agent", "go", "--", "--model"]


@pytest.mark.parametrize(
    ("argv", "expected_message", "expected_prompt_file"),
    [
        (["fast-agent", "--message", "--live=off", "--no-home"], "--live=off", None),
        (["fast-agent", "--message", "--live=stream", "--no-home"], "--live=stream", None),
        (["fast-agent", "-m", "--live=on", "--no-home"], "--live=on", None),
        (["fast-agent", "-m", "-xx", "--no-home"], "-xx", None),
        (["fast-agent", "--prompt-file", "--live=screen", "--no-home"], None, "--live=screen"),
        (["fast-agent", "--message", "--resume", "--no-home"], "--resume", None),
        (["fast-agent", "--message", "--model", "--no-home"], "--model", None),
        (["fast-agent", "--message", "--serve", "--no-home"], "--serve", None),
        (["fast-agent", "--message", "--tui", "--no-home"], "--tui", None),
        (["fast-agent", "--message", "--no-live", "--no-home"], "--no-live", None),
    ],
)
def test_cli_main_preserves_flag_like_option_values_end_to_end(
    argv: list[str],
    expected_message: str | None,
    expected_prompt_file: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = Mock()
    monkeypatch.setattr("fast_agent.cli.commands.go.run_request", run)
    monkeypatch.setattr(sys, "argv", list(argv))

    with pytest.raises(SystemExit) as exit_info:
        cli_main.main()

    assert exit_info.value.code == 0
    run.assert_called_once()
    request = run.call_args.args[0]
    assert request.message == expected_message
    assert request.prompt_file == expected_prompt_file
    assert request.live is None
    assert request.live_mode is None
    assert request.shell_runtime is False
    assert request.resume is None
    assert request.force_model_picker is False


def test_cli_main_normalizes_real_live_option_after_flag_like_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = CliRunner().invoke(
        cli_main.app,
        ["go", "--message", "--live=off", "--live=stream", "--no-home"],
        env={"NO_COLOR": "1"},
    )
    assert result.exit_code == 2
    assert "--live" in strip_ansi(result.output)

    run = Mock()
    monkeypatch.setattr("fast_agent.cli.commands.go.run_request", run)
    monkeypatch.setattr(
        sys, "argv", ["fast-agent", "--message", "--live=off", "--live=off", "--no-home"]
    )
    with pytest.raises(SystemExit) as exit_info:
        cli_main.main()
    assert exit_info.value.code == 0
    run.assert_called_once()
    request = run.call_args.args[0]
    assert request.message == "--live=off"
    assert request.live is False
