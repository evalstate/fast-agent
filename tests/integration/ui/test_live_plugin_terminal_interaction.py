"""Exercise terminal interactions and mode handoffs through the live CLI."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest

from tests.integration.cli.terminal import ALT_ENTER, ALT_LEAVE
from tests.integration.cli.terminal import cli as _cli  # noqa: F401

if TYPE_CHECKING:
    from pathlib import Path

    from tests.integration.cli.terminal import _Cli

pytestmark = pytest.mark.integration

PICKER_PLUGIN = """\
async def pick(ctx):
    with ctx.terminal_interaction():
        from prompt_toolkit.shortcuts import radiolist_dialog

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
    if ctx.arguments == "handoff":
        import asyncio
        import os
        import sys

        with ctx.terminal_interaction():
            assert os.isatty(0) and os.get_blocking(0)
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-c",
                "import os; assert os.isatty(0) and os.get_blocking(0); "
                "print('CHILD_READY', flush=True); assert input() == 'hello'",
            )
            assert await child.wait() == 0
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


@pytest.mark.parametrize(
    ("mode", "ready"),
    [("fullscreen", b"\x1b[?2004h"), ("scrollback", b"\x1b]133;B\x07")],
)
@pytest.mark.parametrize("with_toolkit", [False, True])
def test_live_plugin_picker_returns_terminal_input(
    cli: _Cli, mode: str, ready: bytes, with_toolkit: bool, plugin_home: Path
) -> None:
    if with_toolkit:
        pytest.importorskip("prompt_toolkit")
        del cli.env["PYTHONPATH"]  # Allow the dev installation's optional plugin extra.
        cli.env["PROMPT_TOOLKIT_NO_CPR"] = "1"
    cli.env["FAST_AGENT_DISABLE_PROGRAM_STATUS"] = "1"
    with cli.terminal("go", "--live", "--live-mode", mode, session_home=plugin_home) as tty:
        tty.expect(ready)
        tty.send(b"/session\r")
        tty.expect(b"NATIVE_PICKER")
        tty.send(b"\x1b[B\r")
        tty.expect(b"NATIVE_RESULT_SECOND")
        start = len(tty.output)
        tty.send(b"/session here sqlite\r")
        tty.expect(b"NATIVE_PICKER", start=start)
        tty.send(b"\x1b")
        tty.expect(b"NATIVE_RESULT_None_here sqlite")
        tty.send(b"/pty-pick SELECT\r")
        if with_toolkit:
            tty.expect(b"PTY_PICKER_SELECT")
            tty.send(b"\x1b[B\r\t\r")
            tty.expect(b"PTY_PICK_RESULT_SECOND")
            tty.send(b"/pty-check 1\r")
            tty.expect(b"PTY_COMMAND_OK_1")
            tty.send(b"/pty-pick CANCEL\r")
            tty.expect(b"PTY_PICKER_CANCEL")
            tty.send(b"\t\t\r")
            tty.expect(b"PTY_PICK_ABORTED")
        else:
            tty.expect(b"fast-agent-mcp[prompt-toolkit]")
        tty.send(b"/pty-check handoff\r")
        tty.expect(b"CHILD_READY")
        tty.send(b"hello\r")
        tty.expect(b"PTY_COMMAND_OK_handoff")
        tty.send(b"/exit\r")
        tty.finish()


def test_fullscreen_and_plugin_stay_visible_when_stderr_is_redirected(
    plugin_home: Path, cli: _Cli
) -> None:
    errors = cli.cwd / "errors.log"
    with (
        errors.open("wb") as log,
        cli.program(
            *cli.argv("go", "--live-mode", "fullscreen", pick_model=True, session_home=plugin_home),
            stderr_fd=log.fileno(),
        ) as tty,
    ):
        tty.expect(b"Choose a model")
        tty.send(b"\r")  # Select passthrough from the isolated home.
        tty.expect(b"Starting workbench")
        tty.expect(b"\x1b]7501;state=idle")
        tty.send(b"/pty-check handoff\r")
        tty.expect(b"CHILD_READY")
        tty.send(b"hello\r")
        tty.expect(b"PTY_COMMAND_OK_handoff")
        tty.send(b"/exit\r")
        tty.finish()
        assert tty.output.count(ALT_ENTER) == tty.output.count(ALT_LEAVE) == 2
    assert b"\x1b" not in errors.read_bytes()


def test_unavailable_scrollback_preserves_workbench_input(plugin_home: Path, cli: _Cli) -> None:
    # Keep the real Textual driver, but simulate a platform without POSIX raw input.
    script = """
import runpy
import fast_agent.ui.terminal_streams as streams
streams.termios = None
runpy.run_module("fast_agent.cli", run_name="__main__")
"""
    args = cli.argv("go", "--live-mode", "scrollback", session_home=plugin_home)[3:]
    with cli.program(sys.executable, "-c", script, *args) as tty:
        tty.expect(b"Using fullscreen")
        tty.expect(b"\x1b]7501;state=idle")
        assert b"ctrl+o scrollback" not in tty.output
        tty.send(b"/pty-check ")
        tty.send(b"\x0f")  # An unsupported Ctrl+O must leave the draft intact.
        tty.send(b"after\r")
        tty.expect(b"PTY_COMMAND_OK_after")
        tty.send(b"/exit\r")
        tty.finish()
        assert tty.output.count(ALT_ENTER) == tty.output.count(ALT_LEAVE) == 1


def test_inspector_tab_survives_live_mode_switches(plugin_home: Path, cli: _Cli) -> None:
    cli.env["FAST_AGENT_DISABLE_PROGRAM_STATUS"] = "1"
    with cli.program(
        *cli.argv("go", "--live", "--live-mode", "scrollback", session_home=plugin_home),
        cols=84,
        rows=28,
    ) as tty:
        tty.expect(b"\x1b]133;B\x07")
        tty.send(b"\x1bOS3")  # Stream F4 and Tasks
        tty.expect(b"No background work or queued inputs")
        tty.send(b"\x0f")
        tty.expect(ALT_ENTER)
        tty.expect(b"No background work or queued inputs", start=tty.output.index(ALT_ENTER))
        tty.send(b"4")  # The inherited inspector is focused in Workbench.
        tty.expect(b"no delegated subagents yet")
        tty.send(b"\x0f")
        tty.expect(ALT_LEAVE)
        tty.expect(b"no delegated subagents yet", start=tty.output.index(ALT_LEAVE))
        tty.send(b"/exit\r")
        tty.finish()


def test_startup_picker_accepts_cell_taps_with_stale_desktop_size(cli: _Cli) -> None:
    """Run the actual driver, including terminal negotiation."""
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
    cli.env.update(COLUMNS="132", LINES="44")
    with cli.program(sys.executable, "-c", script, cols=45, rows=18) as tty:
        tty.expect(b"enter start")
        # An attached phone sends cell coordinates. Do not negotiate pixel input.
        assert b"\x1b[?2048$p" not in tty.output
        assert b"\x1b[?1006h" in tty.output
        # A delayed, extended desktop resize from the previous owner must neither
        # resize the picker nor reinterpret the following taps as pixel coordinates.
        tty.send(b"\x1b[48;44:0;132:0;836;1188t")
        for column in (28, 40):  # Down, then Start on the bottom row.
            tty.send(f"\x1b[<0;{column};18M\x1b[<0;{column};18m".encode())
        tty.expect(b"PICKED: openai.beta")
        tty.finish()
