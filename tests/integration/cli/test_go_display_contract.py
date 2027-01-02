"""Offline process-level contracts for the packaged CLI's display modes."""

from __future__ import annotations

import json
import signal
from typing import TYPE_CHECKING

import pytest

from fast_agent.ui.live.stream_renderer import strip_ansi
from tests.integration.cli.terminal import ALT_ENTER, ALT_LEAVE
from tests.integration.cli.terminal import cli as _cli  # noqa: F401

if TYPE_CHECKING:
    from tests.integration.cli.terminal import _Cli, _Terminal

pytestmark = pytest.mark.integration

PASTE_ENABLE = b"\x1b[?2004h"
PROMPT_READY = b"\x1b]133;B\x07"
ANSWER = "offline-display-answer"
FIXED = f"***FIXED_RESPONSE {ANSWER}"
MARKDOWN_FIXED = f"***FIXED_RESPONSE **{ANSWER}**"


def _response_lines(tty: _Terminal) -> list[str]:
    # The presentation may show the user message too. Count assistant text only,
    # including a duplicate raw final print if one leaks out after rendering.
    return [
        line.strip()
        for line in tty.visible().splitlines()
        if ANSWER in line and "FIXED_RESPONSE" not in line
    ]


@pytest.mark.parametrize(
    ("args", "config", "initial_view", "next_view"),
    [
        pytest.param((), "", b"Clean", b"Compact", id="implicit-default-clean"),
        pytest.param(
            ("go",), "tui:\n  detail: standard\n", b"Standard", b"Detailed", id="configured-detail"
        ),
    ],
)
def test_go_fullscreen_repl(
    cli: _Cli, args: tuple[str, ...], config: str, initial_view: bytes, next_view: bytes
) -> None:
    if config:
        (cli.cwd / "fastagent.config.yaml").write_text(config, encoding="utf-8")
    with cli.terminal(*args) as tty:
        tty.expect(PASTE_ENABLE)
        assert ALT_ENTER in tty.output, tty.tail()
        tty.send(b"\x1bOR")  # F3 advances the View Mode.
        tty.expect(b"View Mode: " + next_view)
        start = len(tty.output)
        tty.send(b"\x1b[1;2R")  # xterm Shift+F3
        tty.expect(b"View Mode: " + initial_view, start=start)
        tty.send(b"/exit\r")
        tty.finish()
        assert tty.output.count(ALT_ENTER) == tty.output.count(ALT_LEAVE) == 1, tty.tail()


@pytest.mark.parametrize("mode", ["fullscreen", "scrollback"])
def test_repl_shows_connected_server_summary_at_startup(cli: _Cli, mode: str) -> None:
    from pathlib import Path

    server = Path(__file__).parents[1] / "api" / "mcp_tools_server.py"
    with cli.terminal("--live-mode", mode, "--stdio", f'python "{server}"') as tty:
        tty.expect(b" prompt")
        visible = tty.visible()
        assert "python connected · 3 tools · 1 prompt" in visible
        assert "● python connected" not in visible
        tty.send(b"/exit\r")
        tty.finish()


def test_go_startup_picker_hands_off_to_default_fullscreen_repl(cli: _Cli) -> None:
    with cli.terminal(pick_model=True) as tty:
        tty.expect(b"Choose a model")
        assert ALT_ENTER in tty.output, tty.tail()
        start = len(tty.output)
        tty.send(b"\r")  # Default choice in the clean home is passthrough.
        tty.expect(b"Starting workbench", start=start)
        ready = b"\x1b]7501;state=idle"
        tty.expect(ready, start=start)
        start = len(tty.output)
        tty.send(FIXED.encode() + b"\r")
        tty.expect(b"\x1b]7501;state=working", start=start)
        tty.expect(ready, start=start)
        tty.send(b"\x04")
        tty.finish()
        assert tty.output.count(ALT_ENTER) == tty.output.count(ALT_LEAVE) == 1, tty.tail()
        assert tty.output.split(ALT_LEAVE)[1].count(ANSWER.encode()) == 1, tty.tail()


def test_fullscreen_exit_prints_reply_before_resume_command(cli: _Cli) -> None:
    with cli.terminal("go", session_home=cli.cwd / ".fast-agent") as tty:
        ready = b"\x1b]7501;state=idle"
        tty.expect(ready)
        start = len(tty.output)
        tty.send(MARKDOWN_FIXED.encode() + b"\r")
        tty.expect(b"\x1b]7501;state=working", start=start)
        tty.expect(ready, start=start)
        tty.send(b"/exit\r")
        tty.finish()
        after_exit = strip_ansi(tty.output.rsplit(ALT_LEAVE, 1)[1].decode())
        assert after_exit.count(ANSWER) == 1, after_exit
        assert "**" not in after_exit
        assert after_exit.index(ANSWER) < after_exit.index("fast-agent --resume ")


@pytest.mark.parametrize("args", [("go", "--live-mode", "scrollback"), ("--live=stream",)])
def test_go_primary_screen_repl(cli: _Cli, args: tuple[str, ...]) -> None:
    with cli.terminal(*args) as tty:
        tty.expect(PROMPT_READY)
        tty.send(b"\x1bOR")
        tty.expect(b"View Mode: Compact")
        start = len(tty.output)
        tty.send(b"\x1b[1;2R")
        tty.expect(b"View Mode: Clean", start=start)
        tty.send(b"/exit\r")
        tty.finish()
        tty.assert_primary_screen()


def test_ctrl_o_round_trip_preserves_drafts_and_single_history(cli: _Cli) -> None:
    idle = b"\x1b]7501;state=idle"
    working = b"\x1b]7501;state=working"
    with cli.terminal("go", "--live-mode", "scrollback", "--results", "history.json") as tty:
        tty.expect(PROMPT_READY)
        tty.send(b"***FIXED_RESPONSE first-")
        tty.expect(b"first-")
        tty.send(b"\x0f")
        tty.expect(ALT_ENTER)
        tty.expect(b"first-", start=tty.output.index(ALT_ENTER))
        start = len(tty.output)
        tty.send(b"answer\r")
        tty.expect(working, start=start)
        tty.expect(idle, start=tty.output.index(working, start))

        tty.send(b"***FIXED_RESPONSE second-")
        tty.expect(b"second-")
        tty.send(b"\x0f")
        tty.expect(ALT_LEAVE)
        tty.expect(b"second-", start=tty.output.index(ALT_LEAVE))
        start = len(tty.output)
        tty.send(b"answer\r")
        tty.expect(working, start=start)
        tty.expect(idle, start=tty.output.index(working, start))
        tty.send(b"/exit\r")
        tty.finish()
        assert tty.output.count(ALT_ENTER) == tty.output.count(ALT_LEAVE) == 1, tty.tail()

    messages = json.loads((cli.cwd / "history.json").read_bytes())["messages"]
    assert [(m["role"], m["content"][0]["text"]) for m in messages] == [
        ("user", "***FIXED_RESPONSE first-answer"),
        ("assistant", "first-answer"),
        ("user", "***FIXED_RESPONSE second-answer"),
        ("assistant", "second-answer"),
    ]


@pytest.mark.parametrize("args,term", [(("--quiet",), "xterm-256color"), ((), "dumb")])
def test_plain_repl_on_terminal(cli: _Cli, args: tuple[str, ...], term: str) -> None:
    with cli.terminal("go", *args, terminal=term) as tty:
        tty.expect(b"> ")
        tty.send(b"hello\r")
        tty.expect(b"hello", start=len(tty.output))
        tty.send(b"/exit\r")
        tty.finish()
        tty.assert_primary_screen()
        assert PASTE_ENABLE not in tty.output
        assert tty.output.count(b"hello") == 2, tty.tail()


@pytest.mark.parametrize("args,term", [(("--quiet",), "xterm-256color"), ((), "dumb")])
def test_plain_repl_after_interrupt_reads_next_line_once(
    cli: _Cli, args: tuple[str, ...], term: str
) -> None:
    with cli.terminal("go", *args, terminal=term) as tty:
        tty.expect(b"> ")
        start = len(tty.output)
        tty.proc.send_signal(signal.SIGINT)
        tty.expect(b"> ", start=start)
        start = len(tty.output)
        tty.send(FIXED.encode() + b"\r")
        tty.expect(b"> ", start=start)
        tty.send(b"\x04")
        tty.finish()
        tty.assert_primary_screen()
        assert tty.output.count(ANSWER.encode()) == 2, tty.tail()


@pytest.mark.parametrize("args", [(), ("--quiet",)])
def test_piped_repl_reads_until_exit_or_eof(cli: _Cli, args: tuple[str, ...]) -> None:
    result = cli.pipe("go", *args, input_data=b"first\n/unknown-command\nsecond\n/exit\nignored\n")
    assert result.returncode == 0, result.stderr
    assert result.stdout == b"first\nsecond\n"
    assert b"Unknown command" in result.stderr
    result = cli.pipe("go", *args, input_data=b"third")
    assert result.returncode == 0, result.stderr
    assert result.stdout == b"third\n"


@pytest.mark.parametrize("terminal", [False, True], ids=["pipe", "tty"])
def test_plain_repl_stages_attachments_for_one_message(cli: _Cli, *, terminal: bool) -> None:
    (cli.cwd / "one.txt").write_text("first document", encoding="utf-8")
    (cli.cwd / "two.txt").write_text("second document", encoding="utf-8")
    args = ("go", "--quiet", "--results", "history.json")
    lines = (
        b"/attach two.txt\n/attach clear\n/attach one.txt\n/status\n"
        b"/attach two.txt\n\nSummarize this\nNext message\n/exit\n"
    )
    if terminal:
        with cli.terminal(*args) as tty:
            tty.expect(b"> ")
            tty.send(lines.replace(b"\n", b"\r"))
            tty.finish()
    else:
        result = cli.pipe(*args, input_data=lines)
        assert result.returncode == 0, result.stderr

    messages = json.loads((cli.cwd / "history.json").read_bytes())["messages"]
    first, second = [m["content"] for m in messages if m["role"] == "user"]
    assert first[0]["text"] == "Summarize this"
    assert [block["resource"]["text"] for block in first[1:]] == [
        "first document",
        "second document",
    ]
    assert len(second) == 1 and second[0]["text"] == "Next message"


def test_piped_repl_rejects_draft_commands_and_reports_bad_mentions(cli: _Cli) -> None:
    result = cli.pipe(
        "go",
        "--quiet",
        input_data=b"/attach\n!!!touch should-not-run\nCheck ^url:wrong\n",
    )
    assert result.returncode == 0, result.stderr
    assert not (cli.cwd / "should-not-run").exists()
    assert result.stdout == b"Check ^url:wrong\n"
    assert b"Usage: /attach" in result.stderr
    assert b"Live editor" in result.stderr
    assert b"Malformed resource mention '^url:wrong'" in result.stderr


def test_piped_commands_only_advertise_available_controls(cli: _Cli) -> None:
    result = cli.pipe("go", input_data=b"/help\n/inspector\n/exit\n")
    assert result.returncode == 0, result.stderr
    assert b"/exit" in result.stdout and b"/status" in result.stdout
    assert b"Ctrl+" not in result.stdout and b"/inspector" not in result.stdout
    assert b"/inspector requires an interactive Live terminal" in result.stderr


@pytest.mark.parametrize(
    ("resume", "pick_model"),
    [
        pytest.param("../bogus", False, id="invalid-id"),
        pytest.param("../bogus", True, id="invalid-id-no-model"),
        pytest.param("²", False, id="invalid-ordinal"),
        pytest.param("nosuchsession", False, id="missing-id"),
    ],
)
def test_workbench_resume_reports_unknown_session(cli: _Cli, resume: str, pick_model: bool) -> None:
    session_home = cli.cwd / "agent-home"
    with cli.terminal(
        "go",
        "--live",
        "--live-mode",
        "fullscreen",
        "--resume",
        resume,
        pick_model=pick_model,
        session_home=session_home,
    ) as tty:
        tty.finish(code=1)
        visible = tty.visible()
        assert "Traceback" not in visible
        assert f"Session not found: {resume!r}" in visible
        assert "Resumed session" not in visible
        # If startup used the alternate screen, leave the error on the primary screen.
        if ALT_ENTER in tty.output:
            assert tty.output.rfind(ALT_LEAVE) > tty.output.rfind(ALT_ENTER), tty.tail()
            assert tty.output.rfind(b"Session not found:") > tty.output.rfind(ALT_LEAVE), tty.tail()

    assert not list((session_home / "sessions-v9").glob("*/session.json"))


@pytest.mark.parametrize("prompt_file", [False, True], ids=["implicit-message", "explicit-file"])
def test_go_one_shot_renders_to_stdout_tty_with_redirected_stdin(
    cli: _Cli, *, prompt_file: bool
) -> None:
    args = _one_shot_args(cli, prompt_file)
    with cli.terminal(*args, "--results", "history.json", interactive=False) as tty:
        tty.finish()
        tty.assert_primary_screen()
        assert PASTE_ENABLE not in tty.output and PROMPT_READY not in tty.output, tty.tail()
        rendered = _response_lines(tty)
        assert len(rendered) == 1 and f"**{ANSWER}**" not in rendered[0], tty.tail()

    messages = json.loads((cli.cwd / "history.json").read_bytes())["messages"]
    assert [message["role"] for message in messages[-2:]] == ["user", "assistant"]
    assert messages[-1]["content"][0]["text"] == f"**{ANSWER}**"


@pytest.mark.parametrize(
    ("terminal", "extra"),
    [
        pytest.param("dumb", (), id="dumb"),
        pytest.param("xterm-256color", ("--quiet",), id="quiet"),
    ],
)
def test_go_one_shot_uses_plain_output_on_dumb_or_quiet_tty(
    cli: _Cli, terminal: str, extra: tuple[str, ...]
) -> None:
    with cli.terminal("go", "-m", FIXED, *extra, interactive=False, terminal=terminal) as tty:
        tty.finish()
        assert tty.output == f"{ANSWER}\r\n".encode(), tty.tail()


def test_go_one_shot_restores_terminal_when_export_fails(cli: _Cli) -> None:
    (cli.cwd / "history.json").mkdir()
    with cli.terminal(
        "go", "-m", MARKDOWN_FIXED, "--results", "history.json", interactive=False
    ) as tty:
        tty.finish(1)
        tty.assert_primary_screen()
        assert "Error exporting result file" in tty.visible(), tty.tail()


def _one_shot_args(cli: _Cli, prompt_file: bool) -> tuple[str, ...]:
    if prompt_file:
        (cli.cwd / "prompt.txt").write_text(MARKDOWN_FIXED, encoding="utf-8")
        return "go", "-p", "prompt.txt"
    return "-m", MARKDOWN_FIXED


@pytest.mark.parametrize("quiet", [False, True], ids=["normal", "quiet"])
@pytest.mark.parametrize("prompt_file", [False, True], ids=["implicit-message", "explicit-file"])
def test_go_one_shot_piped_stdout_is_raw(cli: _Cli, *, prompt_file: bool, quiet: bool) -> None:
    args = _one_shot_args(cli, prompt_file)
    result = cli.pipe(*args, *(("--quiet",) if quiet else ()))
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"**{ANSWER}**\n".encode()


def _structured_args(cli: _Cli, valid: bool = True) -> tuple[str, ...]:
    (cli.cwd / "schema.json").write_text(
        '{"type":"object","required":["answer"],"properties":{"answer":{"type":"string"}}}',
        encoding="utf-8",
    )
    prompt = f'{{"answer":"{ANSWER}"}}' if valid else '{"answer":17}'
    return "go", "-m", prompt, "--json-schema", "schema.json"


def test_go_one_shot_structured_output_stays_json_on_tty(cli: _Cli) -> None:
    with cli.terminal(*_structured_args(cli), interactive=False) as tty:
        tty.finish()
        assert tty.output == json.dumps({"answer": ANSWER}).encode(), tty.tail()


@pytest.mark.parametrize("valid", [True, False], ids=["valid", "invalid-response"])
def test_go_one_shot_structured_stdout_is_exact(cli: _Cli, *, valid: bool) -> None:
    result = cli.pipe(*_structured_args(cli, valid))
    if valid:
        assert result.returncode == 0, result.stderr
        assert result.stdout == json.dumps({"answer": ANSWER}).encode()
    else:
        assert result.returncode == 1
        assert result.stdout == b""
        assert b"did not produce valid JSON matching the structured output schema" in result.stderr


def test_go_non_tty_repl_retains_compatibility_fallback(cli: _Cli) -> None:
    result = cli.pipe("go", input_data=b"/exit\n")
    assert result.returncode == 0, result.stderr
    assert ALT_ENTER not in result.stdout


def test_go_explicit_live_requires_tty(cli: _Cli) -> None:
    result = cli.pipe("go", "--live")
    assert result.returncode == 1
    assert b"--live requires an interactive TTY" in result.stderr
    assert result.stdout == b""
