"""Offline go capture against real session stores."""

from __future__ import annotations

import json
import os
import subprocess
from typing import TYPE_CHECKING

import pytest

from fast_agent.session.journal.application import read_messages
from tests.integration.cli.terminal import TIMEOUT
from tests.integration.cli.terminal import cli as _cli  # noqa: F401

if TYPE_CHECKING:
    from tests.integration.cli.terminal import _Cli

pytestmark = pytest.mark.integration


def _capture(cli: _Cli, name: str, *args: str) -> str:
    output = cli.cwd / f"{name}.atif.jsonl"
    result = subprocess.run(
        cli.argv(
            "go",
            "--quiet",
            "--config-path",
            "config.yaml",
            "--atif2",
            str(output),
            "-m",
            name,
            *args,
            session_home=cli.cwd / "store",
        ),
        env=cli.env,
        cwd=cli.cwd,
        capture_output=True,
        timeout=TIMEOUT,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == name.encode()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    (trajectory,) = [row for row in rows if row["type"] == "trajectory"]
    return trajectory["session_id"]


def test_atif_only_skips_session_but_preserves_other_outputs(cli: _Cli) -> None:
    (cli.cwd / "config.yaml").write_text("session_history: true\n")
    sid = _capture(cli, "trace", "--results", "out.json", "--trajectory-output", "v1.json")
    assert not list((cli.cwd / "store").glob("sessions*"))
    assert json.loads((cli.cwd / "v1.json").read_text())["session_id"] == sid
    reply = json.loads((cli.cwd / "out.json").read_text())["messages"][-1]
    assert reply["content"][0]["text"] == "trace"


@pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage")
def test_dual_capture_overrides_disabled_history_and_can_resume(cli: _Cli) -> None:
    config = cli.cwd / "config.yaml"
    config.write_text("session_history: false\n")
    sid = _capture(cli, "first", "--atif2-with-session")
    assert _capture(cli, "second", "--atif2-with-session", "--resume", sid) == sid
    saved = read_messages(cli.cwd / "store" / "sessions-v9" / sid, "agent")
    assert [msg.first_text() for msg in saved if msg.role == "user"] == ["first", "second"]
    assert config.read_text() == "session_history: false\n"
