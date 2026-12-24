"""The live UI can mount without starting an MCP client or server."""

from __future__ import annotations

import subprocess
import sys
from textwrap import dedent
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def test_poll_helpers_can_load_before_the_progress_display(tmp_path: Path) -> None:
    # The picker warms the helpers on a worker while the main thread starts
    # logging. Importing the display in the package initializer inverts their locks.
    script = dedent("""\
        import sys
        import fast_agent.ui.progress.process_poll
        assert "fast_agent.ui.progress.display" not in sys.modules

        from fast_agent.ui.progress import RichProgressDisplay
        from fast_agent.ui.progress import display
        assert RichProgressDisplay is display.RichProgressDisplay
        """)
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True, timeout=15)


def test_idle_workbench_leaves_mcp_server_stack_unloaded(tmp_path: Path) -> None:
    script = dedent("""\
        import asyncio
        import io
        import os
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        from fast_agent.config import Settings
        from fast_agent.ui.live import runner
        from fast_agent.ui.live.workbench_app import WorkbenchApp

        async def exit_workbench(self, **kwargs):
            # Mount the real workbench with Textual's headless driver. The normal
            # runner still creates the idle background monitor and prompt hooks.
            async with self.run_test(size=(90, 28)):
                self.exit("ctrl_d")
            return self.return_value

        async def send(*args):
            raise AssertionError("No turn should be sent")

        tty = io.StringIO()
        tty.isatty = lambda: True
        with (
            patch.object(sys, "stdout", tty),
            patch.dict(os.environ, {"TERM": "xterm-256color"}),
            patch.object(runner, "prepare_live_terminal"),
            patch.object(WorkbenchApp, "run_async", exit_workbench),
        ):
            asyncio.run(runner.run_live_interactive(
                prompt_provider=SimpleNamespace(_agent=lambda name: None),
                send_func=send,
                default_agent="test",
                available_agents=["test"],
                settings=Settings(_env_file=None),
            ))

        assert "Ctrl+D received" in tty.getvalue()
        unused = {"mcp", "fastmcp", "starlette", "sse_starlette", "uvicorn"}
        assert not (loaded := unused & sys.modules.keys()), loaded
        """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
