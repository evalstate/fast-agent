"""Offline shutdown contracts at the standalone CLI process boundary."""

from __future__ import annotations

import json
import os
import select
import shlex
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(
    os.name != "posix" or sys.implementation.name != "cpython",
    reason="Requires POSIX PTYs and CPython GC",
)

CLI = (sys.executable, "-m", "fast_agent.cli", "--no-update-check")
GO = (*CLI, "go", "--model", "passthrough", "--no-shell", "--no-subagents")
TIMEOUT = 30


@pytest.fixture
def cli_env(tmp_path: Path) -> dict[str, str]:
    # Observe the real operation, independently of the CLI's decision trace.
    (tmp_path / "sitecustomize.py").write_text(
        """
import gc
import sys
from pathlib import Path

if sys.argv[0] == "-m":
    marker = Path(__file__).with_name("gc-probe")
    original_freeze = gc.freeze

    def freeze():
        original_freeze()
        marker.write_text("frozen")

    gc.freeze = freeze
    marker.write_text("ready")
"""
    )
    home = tmp_path / "home"
    home.mkdir()
    return {
        "PATH": os.environ["PATH"],
        "HOME": str(home),
        "TERM": "xterm-256color",
        "CI": "1",
        "PYTHONPATH": str(tmp_path),
        "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring",
        "FAST_AGENT_AUTH_FILE": str(home / "auth.json"),
        "FAST_AGENT_SHUTDOWN_DEBUG_TRACE": str(tmp_path / "shutdown.jsonl"),
    }


def _assert_fast_exit(tmp_path: Path) -> None:
    events = [json.loads(line) for line in (tmp_path / "shutdown.jsonl").read_text().splitlines()]
    decisions = [event for event in events if event["event"] == "shutdown.fast_exit"]
    assert len(decisions) == 1, events
    assert decisions[0]["policy"] == "auto"
    assert decisions[0]["selected"] is True, decisions[0]
    assert (tmp_path / "gc-probe").read_text() == "frozen"


def test_default_one_shot_finishes_writes_and_reaps_mcp(
    tmp_path: Path, cli_env: dict[str, str]
) -> None:
    (tmp_path / "probe.py").write_text(
        """
import os
from pathlib import Path
from fastmcp import FastMCP

Path("mcp.pid").write_text(str(os.getpid()))
FastMCP("probe").run(show_banner=False)
Path("mcp.closed").touch()
"""
    )
    result = subprocess.run(
        [
            *GO,
            "--quiet",
            "--message",
            "shutdown-test",
            "--stdio",
            shlex.join([sys.executable, "probe.py"]),
            "--results",
            "result.json",
            "--atif2-with-session",
            "--atif2",
            "run.atif.jsonl",
        ],
        cwd=tmp_path,
        env=cli_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "shutdown-test"
    assert (tmp_path / "mcp.closed").exists()
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "mcp.pid").read_text()), 0)

    records = [json.loads(line) for line in (tmp_path / "run.atif.jsonl").read_text().splitlines()]
    (trajectory,) = [r for r in records if r["type"] == "trajectory"]
    assert trajectory["trajectory"]["status"] == "completed"
    from fast_agent.session.journal.application import read_messages

    session = tmp_path / ".fast-agent" / "sessions-v9" / trajectory["session_id"]
    saved = read_messages(session, "agent")[-1].model_dump(mode="json")
    for reply in (saved, json.loads((tmp_path / "result.json").read_text())["messages"][-1]):
        assert reply["role"] == "assistant"
        assert reply["content"][0]["text"] == "shutdown-test"
    _assert_fast_exit(tmp_path)


def test_default_ctrl_d_restores_terminal(tmp_path: Path, cli_env: dict[str, str]) -> None:
    termios = pytest.importorskip("termios")
    master, slave = os.openpty()
    try:
        termios.tcsetwinsize(slave, (30, 100))
        original = termios.tcgetattr(slave)
        with subprocess.Popen(
            GO,
            cwd=tmp_path,
            env=cli_env,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
        ) as proc:
            output = bytearray()
            sent = False
            deadline = time.monotonic() + TIMEOUT
            try:
                while proc.poll() is None and time.monotonic() < deadline:
                    if select.select([master], [], [], 0.1)[0]:
                        output.extend(os.read(master, 65536))
                    if not sent and b"\x1b]7501;state=idle" in output:
                        os.write(master, b"\x04")
                        sent = True
                assert sent and proc.returncode == 0, output[-2000:]
            finally:
                if proc.poll() is None:
                    proc.kill()
        assert termios.tcgetattr(slave) == original
    finally:
        os.close(slave)
        os.close(master)
    _assert_fast_exit(tmp_path)


@pytest.mark.parametrize(
    ("argv", "policy", "code"),
    [
        pytest.param((*GO, "--message", "ok"), "normal", 0, id="opt-out"),
        pytest.param((*GO, "--message", "ok"), "unknown", 0, id="unknown-policy"),
        pytest.param((*GO, "--prompt-file", "missing.txt"), None, 1, id="failed-turn"),
        pytest.param((*GO, "--no-home", "--message", "ok"), "fast", 0, id="no-home"),
        pytest.param((*CLI, "--help"), "fast", 0, id="help"),
    ],
)
def test_no_freeze_when_disabled_or_ineligible(
    tmp_path: Path, cli_env: dict[str, str], argv: tuple[str, ...], policy: str | None, code: int
) -> None:
    if policy:
        cli_env["FAST_AGENT_SHUTDOWN"] = policy
    result = subprocess.run(
        argv,
        cwd=tmp_path,
        env=cli_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )
    assert result.returncode == code, result.stderr
    assert (tmp_path / "gc-probe").read_text() == "ready"


def test_auto_accepts_declarative_home_cards(tmp_path: Path, cli_env: dict[str, str]) -> None:
    for folder, name in [("agent-cards", "demo"), ("tool-cards", "helper")]:
        cards = tmp_path / ".fast-agent" / folder
        cards.mkdir(parents=True)
        (cards / f"{name}.yaml").write_text(f"name: {name}\nmodel: passthrough\n")

    result = subprocess.run(
        [*GO, "--agent", "demo", "-m", "hello"],
        cwd=tmp_path,
        env={**cli_env, "FAST_AGENT_SHUTDOWN": "auto"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "hello"
    _assert_fast_exit(tmp_path)


@pytest.mark.parametrize("policy", ["auto", "fast"])
def test_card_loading_user_python_prevents_freeze(
    tmp_path: Path, cli_env: dict[str, str], policy: str
) -> None:
    # User Python may retain module globals even after a successful turn.
    (tmp_path / "tool.py").write_text(
        """
from pathlib import Path

Path("loaded").touch()
def example() -> str:
    return "ok"
"""
    )
    (tmp_path / "agent.yaml").write_text(
        "name: agent\nmodel: passthrough\nfunction_tools:\n  - tool.py:example\n"
    )
    result = subprocess.run(
        [*GO, "--card", "agent.yaml", "-m", "hello"],
        cwd=tmp_path,
        env={**cli_env, "FAST_AGENT_SHUTDOWN": policy},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "loaded").exists()
    assert (tmp_path / "gc-probe").read_text() == "ready"
    events = [json.loads(line) for line in (tmp_path / "shutdown.jsonl").read_text().splitlines()]
    decision = next(event for event in events if event["event"] == "shutdown.fast_exit")
    assert not decision["selected"] and "python.callable" in decision["blockers"]
