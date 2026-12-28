"""Offline process-level contracts for the packaged CLI's display modes."""

from __future__ import annotations

import errno
import json
import os
import select
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest

from fast_agent.ui.live.stream_renderer import strip_ansi

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

pytestmark = pytest.mark.integration

TIMEOUT = 20
ALT_ENTER = b"\x1b[?1049h"
ALT_LEAVE = b"\x1b[?1049l"
PASTE_ENABLE = b"\x1b[?2004h"
PROMPT_READY = b"\x1b]133;B\x07"
ANSWER = "offline-display-answer"
FIXED = f"***FIXED_RESPONSE {ANSWER}"
MARKDOWN_FIXED = f"***FIXED_RESPONSE **{ANSWER}**"


@pytest.fixture
def cli(tmp_path: Path) -> _Cli:
    home = tmp_path / "home"
    home.mkdir()
    # Allowlist rather than inheriting provider credentials or TUI__* overrides.
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "TERM": "xterm-256color",
        "CI": "1",
        "FAST_AGENT_AUTH_FILE": str(home / "auth.json"),
        "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring",
        "PYTHONUTF8": "1",
    }
    return _Cli(tmp_path, env)


@dataclass
class _Cli:
    cwd: Path
    env: dict[str, str]

    def argv(
        self, *args: str, pick_model: bool = False, session_home: Path | None = None
    ) -> list[str]:
        return [
            sys.executable,
            "-m",
            "fast_agent.cli",
            "--no-update-check",
            *(("--home", str(session_home)) if session_home is not None else ()),
            *args,
            *(("--model", "passthrough") if not pick_model else ()),
            "--no-shell",
            "--no-subagents",
            *(("--no-home",) if session_home is None else ()),
        ]

    def pipe(
        self, *args: str, terminal: str = "xterm-256color", input_data: bytes | None = None
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(
            self.argv(*args),
            cwd=self.cwd,
            env={**self.env, "TERM": terminal},
            check=False,
            capture_output=True,
            stdin=subprocess.DEVNULL if input_data is None else None,
            input=input_data,
            timeout=TIMEOUT,
        )

    @contextmanager
    def terminal(
        self,
        *args: str,
        interactive: bool = True,
        terminal: str = "xterm-256color",
        pick_model: bool = False,
        session_home: Path | None = None,
    ) -> Generator[_Terminal]:
        pty = pytest.importorskip("pty")
        termios = pytest.importorskip("termios")
        if not hasattr(termios, "tcsetwinsize"):
            pytest.skip("PTY window sizing requires termios.tcsetwinsize")
        master, slave = pty.openpty()
        try:
            termios.tcsetwinsize(slave, (30, 100))
            initial_attrs = termios.tcgetattr(slave)
            proc = subprocess.Popen(
                self.argv(*args, pick_model=pick_model, session_home=session_home),
                cwd=self.cwd,
                env={**self.env, "TERM": terminal},
                stdin=slave if interactive else subprocess.DEVNULL,
                stdout=slave,
                stderr=slave,
                start_new_session=True,
            )
            with proc:
                tty = _Terminal(proc, master)
                try:
                    yield tty
                    assert termios.tcgetattr(slave) == initial_attrs, tty.tail()
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=TIMEOUT)
        finally:
            os.close(slave)
            os.close(master)


@dataclass
class _Terminal:
    proc: subprocess.Popen[bytes]
    master: int
    output: bytearray = field(default_factory=bytearray)

    def tail(self) -> str:
        return repr(bytes(self.output[-2400:]))

    def read(self, timeout: float) -> bool:
        if not select.select([self.master], [], [], timeout)[0]:
            return False
        try:
            chunk = os.read(self.master, 65536)
        except OSError as exc:
            if exc.errno != errno.EIO:
                raise
            return False
        self.output.extend(chunk)
        return bool(chunk)

    def send(self, data: bytes) -> None:
        os.write(self.master, data)

    def expect(self, marker: bytes, *, start: int = 0) -> None:
        deadline = time.monotonic() + TIMEOUT
        while self.output.find(marker, start) < 0 and self.proc.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self.read(min(remaining, 0.1))
        assert self.output.find(marker, start) >= 0, f"Expected {marker!r}; PTY tail: {self.tail()}"

    def finish(self, code: int = 0) -> None:
        deadline = time.monotonic() + TIMEOUT
        while self.proc.poll() is None and time.monotonic() < deadline:
            self.read(0.05)
        while self.read(0):
            pass
        assert self.proc.poll() == code, self.tail()

    def visible(self) -> str:
        return strip_ansi(self.output.decode("utf-8", errors="replace"))

    def assert_primary_screen(self) -> None:
        assert ALT_ENTER not in self.output and ALT_LEAVE not in self.output, self.tail()
        if b"\x1b[?25l" in self.output:
            assert self.output.rfind(b"\x1b[?25h") > self.output.rfind(b"\x1b[?25l"), self.tail()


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


@pytest.mark.parametrize(
    ("args", "config", "legacy"),
    [
        pytest.param(("--tui",), "", True, id="legacy"),
        pytest.param(("go", "--quiet"), "", True, id="quiet"),
        pytest.param(("go",), "tui:\n  live: false\n", True, id="configured-opt-out"),
        pytest.param(
            ("go", "--live-mode", "scrollback"),
            "tui:\n  live: false\n",
            False,
            id="explicit-scrollback-overrides-config",
        ),
    ],
)
def test_go_primary_screen_repl(
    cli: _Cli, args: tuple[str, ...], config: str, legacy: bool
) -> None:
    if config:
        (cli.cwd / "fastagent.config.yaml").write_text(config, encoding="utf-8")
    with cli.terminal(*args) as tty:
        if legacy:
            tty.expect(PASTE_ENABLE)
            tty.send(b"\x04")  # Legacy prompt accepts EOF on empty input.
        else:
            tty.expect(PROMPT_READY)
            tty.send(b"\x1bOR")
            tty.expect(b"View Mode: Compact")
            start = len(tty.output)
            tty.send(b"\x1b[1;2R")
            tty.expect(b"View Mode: Clean", start=start)
            tty.send(b"/exit\r")
        tty.finish()
        tty.assert_primary_screen()


def test_classic_multiline_stays_on_until_toggled_off(cli: _Cli) -> None:
    cli.env["PROMPT_TOOLKIT_NO_CPR"] = "1"
    with cli.terminal("--tui") as tty:
        tty.expect(b"NRM")
        tty.send(b"\x14")  # Ctrl+T
        tty.expect(b"MLT")

        start = len(tty.output)
        tty.send(b"first\rsecond\n")  # Enter inserts a newline; Ctrl+J submits.
        prompt_start = b"\x1b]133;A"
        tty.expect(prompt_start, start=start)
        tty.expect(b"MLT", start=tty.output.index(prompt_start, start))

        start = len(tty.output)
        tty.send(b"\x14")
        tty.expect(b"NRM", start=start)
        tty.send(b"\x04")
        tty.finish()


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

    assert not list((session_home / "sessions").glob("*/session.json"))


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
