"""Exercise terminal interactions and mode handoffs through the live CLI."""

from __future__ import annotations

import errno
import os
import select
import struct
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not hasattr(os, "openpty"), reason="POSIX PTY required"),
]

PICKER_PLUGIN = """\
from prompt_toolkit.shortcuts import radiolist_dialog


async def pick(ctx):
    with ctx.terminal_interaction():
        picker = radiolist_dialog(
            title=f"PTY_PICKER_{ctx.arguments}",
            values=[("FIRST", "First option"), ("SECOND", "Second option")],
        )
        selected = await picker.run_async()
        if selected is None:
            # Exercise unwinding the handoff on an exception, not just normal exit.
            raise RuntimeError("PTY_PICK_ABORTED")
    return f"PTY_PICK_RESULT_{selected}"


async def native(ctx):
    from fast_agent.ui.live.sheet_host import ListItem, ListSheet

    items = [ListItem(v, v, v) for v in ("FIRST", "SECOND")]
    choice = await ctx.run_sheet(ListSheet("NATIVE_PICKER", items))
    return f"NATIVE_RESULT_{choice}_{ctx.arguments}"


async def check(ctx):
    return f"PTY_COMMAND_OK_{ctx.arguments}"
"""


@pytest.fixture
def plugin_home(tmp_path: Path) -> Path:
    home = tmp_path / "fast-agent-home"
    plugin = home / "plugins" / "pty-picker"
    plugin.mkdir(parents=True)
    (home / "fast-agent.yaml").write_text(
        "plugins:\n  enabled: [pty-picker]\nsession_history: false\n"
        "logger:\n  terminal_images:\n    enabled: false\n",  # No graphics probe on a bare PTY.
        encoding="utf-8",
    )
    (plugin / "plugin.yaml").write_text(
        "schema_version: 1\n"
        "name: pty-picker\n"
        "commands:\n"
        "  pty-pick:\n"
        "    description: Open a real picker\n"
        "    handler: ./commands.py:pick\n"
        "  session:\n"
        "    description: Open a native Live sheet\n"
        "    handler: ./commands.py:native\n"
        "  pty-check:\n"
        "    description: Check that the live composer accepts commands\n"
        "    handler: ./commands.py:check\n",
        encoding="utf-8",
    )
    (plugin / "commands.py").write_text(PICKER_PLUGIN, encoding="utf-8")
    return home


class _PtyOutput:
    def __init__(self, fd: int) -> None:
        self.fd = fd
        self.transcript = bytearray()
        self.offset = 0

    def expect(self, marker: bytes, *, timeout: float = 10) -> None:
        """Consume through the marker, keeping any output read ahead of it."""
        deadline = time.monotonic() + timeout
        while (position := self.transcript.find(marker, self.offset)) < 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.fd], [], [], remaining)[0]:
                break
            try:
                chunk = os.read(self.fd, 65536)
            except OSError as exc:
                if exc.errno != errno.EIO:  # Linux PTY hangup
                    raise
                break
            if not chunk:
                break
            self.transcript.extend(chunk)
        else:
            self.offset = position + len(marker)
            return
        pytest.fail(f"Missing {marker!r} from PTY; tail={bytes(self.transcript[-4000:])!r}")


@pytest.mark.parametrize(
    ("mode", "ready"),
    [
        # Textual enables bracketed paste after it starts reading stdin.
        pytest.param("fullscreen", b"\x1b[?2004h", id="fullscreen"),
        # End of the first stream prompt.
        pytest.param("scrollback", b"\x1b]133;B\x07", id="scrollback"),
    ],
)
def test_live_plugin_picker_returns_terminal_input(
    mode: str, ready: bytes, plugin_home: Path, tmp_path: Path
) -> None:
    import fcntl
    import termios

    user_home = tmp_path / "user"
    user_home.mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("FAST_AGENT_", "HC_", "TEXTUAL_", "XDG_"))
    }
    env.update(
        HOME=str(user_home),
        TERM="xterm-256color",
        PROMPT_TOOLKIT_NO_CPR="1",  # a PTY has no terminal emulator to answer position queries
        FAST_AGENT_DISABLE_PROGRAM_STATUS="1",
    )
    master, slave = os.openpty()
    process = None
    try:
        try:
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 110, 0, 0))
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "fast_agent.cli",
                    "go",
                    "--home",
                    str(plugin_home),
                    "--model",
                    "passthrough",
                    "--no-subagents",
                    "--no-shell",
                    "--live",
                    "--live-mode",
                    mode,
                ],
                cwd=tmp_path,
                env=env,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                start_new_session=True,
            )
        finally:
            os.close(slave)
        terminal = _PtyOutput(master)
        terminal.expect(ready, timeout=30)  # Allow for a cold CLI start.

        os.write(master, b"/session\r")
        terminal.expect(b"NATIVE_PICKER")
        os.write(master, b"\x1b[B\r")
        terminal.expect(b"NATIVE_RESULT_SECOND")
        os.write(master, b"/session here sqlite\r")
        terminal.expect(b"NATIVE_PICKER")
        os.write(master, b"\x1b")
        terminal.expect(b"NATIVE_RESULT_None_here sqlite")

        os.write(master, b"/pty-pick SELECT\r")
        terminal.expect(b"PTY_PICKER_SELECT")
        os.write(master, b"\x1b[B\r\t\r")  # Down, select the second option, Tab to OK, Enter
        terminal.expect(b"PTY_PICK_RESULT_SECOND")
        os.write(master, b"/pty-check 1\r")
        terminal.expect(b"PTY_COMMAND_OK_1")

        os.write(master, b"/pty-pick CANCEL\r")
        terminal.expect(b"PTY_PICKER_CANCEL")
        os.write(master, b"\t\t\r")  # Tab past OK to Cancel, Enter
        terminal.expect(b"PTY_PICK_ABORTED")
        os.write(master, b"/pty-check 2\r")
        terminal.expect(b"PTY_COMMAND_OK_2")

        os.write(master, b"/exit\r")
        assert process.wait(timeout=10) == 0
    finally:
        os.close(master)
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)


def test_inspector_tab_survives_live_mode_switches(plugin_home: Path, tmp_path: Path) -> None:
    import fcntl
    import termios

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("FAST_AGENT_", "HC_", "TEXTUAL_", "XDG_"))
    }
    env.update(
        HOME=str(tmp_path),
        TERM="xterm-256color",
        FAST_AGENT_DISABLE_PROGRAM_STATUS="1",
    )
    master, slave = os.openpty()
    process = None
    try:
        try:
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 28, 84, 0, 0))
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "fast_agent.cli",
                    "go",
                    "--home",
                    str(plugin_home),
                    "--model",
                    "passthrough",
                    "--no-subagents",
                    "--no-shell",
                    "--live",
                    "--live-mode",
                    "scrollback",
                ],
                cwd=tmp_path,
                env=env,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                start_new_session=True,
            )
        finally:
            os.close(slave)
        terminal = _PtyOutput(master)
        terminal.expect(b"\x1b]133;B\x07", timeout=30)

        os.write(master, b"\x1bOS3")  # Stream F4 and Tasks
        terminal.expect(b"No background work or queued inputs")
        os.write(master, b"\x0f")
        terminal.expect(b"\x1b[?1049h")
        terminal.expect(b"No background work or queued inputs")

        os.write(master, b"4")  # The inherited inspector is focused in Workbench.
        terminal.expect(b"no delegated subagents yet")
        os.write(master, b"\x0f")
        terminal.expect(b"\x1b[?1049l")
        terminal.expect(b"no delegated subagents yet")
        os.write(master, b"/exit\r")
        assert process.wait(timeout=10) == 0
    finally:
        os.close(master)
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)


def test_startup_picker_accepts_cell_taps_with_stale_desktop_size(tmp_path: Path) -> None:
    """Run the actual driver: Textual's headless Pilot skips terminal negotiation."""
    import fcntl
    import termios

    script = """
from fast_agent.llm.model_selection import CatalogModelEntry
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.startup_model_picker import StartupModelPickerApp
from fast_agent.ui.model_picker_common import ModelPickerSnapshot, ProviderOption
from fast_agent.ui.model_picker_state import ModelPickerController

entries = (CatalogModelEntry("alpha", "openai.alpha"), CatalogModelEntry("beta", "openai.beta"))
snapshot = ModelPickerSnapshot((ProviderOption(Provider.OPENAI, True, entries),), {})
controller = ModelPickerController(snapshot, initial_provider="openai", initial_model_spec="openai.alpha")
result = StartupModelPickerApp(controller).run()
print("PICKED:", result.resolved_model)
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FAST_AGENT_", "TEXTUAL_"))}
    env.update(HOME=str(tmp_path), TERM="xterm-256color", COLUMNS="132", LINES="44")
    master, slave = os.openpty()
    process = None
    try:
        try:
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 18, 45, 0, 0))
            process = subprocess.Popen(
                [sys.executable, "-c", script],
                cwd=tmp_path,
                env=env,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                start_new_session=True,
            )
        finally:
            os.close(slave)
        terminal = _PtyOutput(master)
        terminal.expect(b"enter select", timeout=30)
        # An attached phone sends cell coordinates. Do not negotiate pixel input.
        assert b"\x1b[?2048$p" not in terminal.transcript
        assert b"\x1b[?1006h" in terminal.transcript
        # A delayed, extended desktop resize from the previous owner must neither
        # resize the picker nor reinterpret the following taps as pixel coordinates.
        os.write(master, b"\x1b[48;44:0;132:0;836;1188t")
        for column in (20, 40):  # Down, then Select on the bottom row.
            os.write(master, f"\x1b[<0;{column};18M\x1b[<0;{column};18m".encode())
        terminal.expect(b"PICKED: openai.beta")
        assert process.wait(timeout=10) == 0
    finally:
        os.close(master)
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
