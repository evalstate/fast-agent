"""Terminal and redirected output contracts for decorated FastAgent scripts."""

import errno
import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

REPLY = "one-shot-script-reply"
PROMPT = f"***FIXED_RESPONSE {REPLY}"
CONFIG = "logger:\n  type: none\n  progress_display: false\n"
SCRIPT = """\
import asyncio
from fast_agent import FastAgent

fast = FastAgent("Script Test", config_path="script.yaml")

@fast.agent(name="demo", model="passthrough")
async def main():
    async with fast.run():
        raise AssertionError("One-shot options must exit before entering the script body")

asyncio.run(main())
"""


@pytest.fixture
def script_args(tmp_path: Path) -> list[str]:
    (tmp_path / "script.py").write_text(SCRIPT, encoding="utf-8")
    (tmp_path / "script.yaml").write_text(CONFIG, encoding="utf-8")
    (tmp_path / "prompt.txt").write_text(PROMPT, encoding="utf-8")
    return [sys.executable, "script.py"]


def _env(tmp_path: Path, term: str) -> dict[str, str]:
    return {**os.environ, "HOME": str(tmp_path), "TERM": term}


def _run_with_pty_stdout(args: list[str], tmp_path: Path, term: str) -> str:
    import termios

    master, slave = os.openpty()
    try:
        stderr_path = tmp_path / "stderr"
        # stderr goes to a file so it cannot block the subprocess while we drain stdout.
        with stderr_path.open("w+b") as stderr:
            with os.fdopen(slave, "wb", buffering=0) as stdout:
                termios.tcsetwinsize(stdout.fileno(), (24, 100))
                proc = subprocess.Popen(
                    args,
                    cwd=tmp_path,
                    env=_env(tmp_path, term),
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                )
            try:
                output = bytearray()
                deadline = time.monotonic() + 15
                while select.select([master], [], [], max(0, deadline - time.monotonic()))[0]:
                    try:
                        chunk = os.read(master, 65536)
                    except OSError as exc:
                        if exc.errno != errno.EIO:
                            raise
                        chunk = b""  # Linux PTY EOF.
                    if not chunk:
                        break
                    output.extend(chunk)
                    if time.monotonic() >= deadline:
                        pytest.fail(f"Script did not exit: {bytes(output[-2000:])!r}")
                assert proc.wait(timeout=1) == 0, (bytes(output), stderr_path.read_bytes())
                return output.decode().replace("\r\n", "\n")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    finally:
        os.close(master)


@pytest.mark.skipif(not hasattr(os, "openpty"), reason="POSIX PTY required")
@pytest.mark.parametrize("request_args", [("-m", PROMPT), ("-p", "prompt.txt")])
def test_script_one_shot_uses_output_only_scrollback(
    script_args: list[str], tmp_path: Path, request_args: tuple[str, str]
) -> None:
    # The legacy preference affects only interactive sessions.
    (tmp_path / "script.yaml").write_text(CONFIG + "tui:\n  live: false\n", encoding="utf-8")
    output = _run_with_pty_stdout([*script_args, *request_args], tmp_path, "xterm-256color")

    visible = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", output)
    assert visible.splitlines().count(REPLY) == 1
    assert "▎▶ demo" not in visible  # Not the legacy renderer.
    assert "\x1b[?1049h" not in output  # Never enter the alternate screen.
    assert "\x1b[?2004h" not in output  # Never enable input/bracketed paste.


@pytest.mark.skipif(not hasattr(os, "openpty"), reason="POSIX PTY required")
@pytest.mark.parametrize("mode", ["quiet", "dumb", "chat-disabled"])
def test_script_one_shot_preserves_terminal_opt_outs(
    script_args: list[str], tmp_path: Path, mode: str
) -> None:
    if mode == "chat-disabled":
        (tmp_path / "script.yaml").write_text(CONFIG + "  show_chat: false\n", encoding="utf-8")

    args = [*script_args, "-m", PROMPT]
    if mode == "quiet":
        args.append("--quiet")
    output = _run_with_pty_stdout(args, tmp_path, "dumb" if mode == "dumb" else "xterm-256color")

    if mode == "quiet":
        assert output == f"{REPLY}\n"
    elif mode == "chat-disabled":
        assert REPLY not in output
    else:
        assert REPLY in output
        assert "▎▶ demo" in re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", output)


@pytest.mark.parametrize("request_args", [("-m", PROMPT), ("-p", "prompt.txt")])
@pytest.mark.parametrize("quiet", [False, True], ids=["default", "quiet"])
def test_script_one_shot_preserves_redirected_stdout(
    script_args: list[str], tmp_path: Path, request_args: tuple[str, str], quiet: bool
) -> None:
    args = [*script_args, *request_args]
    if quiet:
        args.append("--quiet")
    result = subprocess.run(
        args,
        cwd=tmp_path,
        env=_env(tmp_path, "xterm-256color"),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )

    if quiet:
        assert result.stdout == f"{REPLY}\n"
    else:
        assert REPLY in result.stdout
        # Decorated scripts keep their legacy redirected display; packaged CLI prints raw text.
        assert "▎▶ demo" in result.stdout
        assert "\x1b" not in result.stdout
