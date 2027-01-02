"""Offline, fresh-process resume from a real v8 passthrough session."""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from fast_agent.cli.main import app
from fast_agent.session.journal import application, catalog
from tests.integration.cli.terminal import TIMEOUT
from tests.integration.cli.terminal import cli as _cli  # noqa: F401

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from tests.integration.cli.terminal import _Cli

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage"),
]


def _pinned(version: str, *args: str, missing: bool = False) -> str:
    """Keep setup and explicit-store controls in process."""
    # The CLI closes its own loop; don't give it pytest-asyncio's fixture loop.
    with ThreadPoolExecutor(max_workers=1) as worker:
        result = worker.submit(
            CliRunner().invoke,
            app,
            ["--no-update-check", *args],
            env={"FAST_AGENT_SESSION_FORMAT": version},
            catch_exceptions=False,
        ).result()
    if missing:
        assert result.exit_code == 1 and "Session not found" in result.stderr, result.output
    else:
        assert result.exit_code == 0, result.output
    return result.stdout


def _invoke(cli: _Cli, *args: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    # Unlike _Cli.pipe, don't supply --model or --no-home on every invocation.
    return subprocess.run(
        [sys.executable, "-m", "fast_agent.cli", "--no-update-check", *args],
        cwd=cli.cwd,
        env=cli.env,
        input=stdin,
        text=True,
        capture_output=True,
        timeout=TIMEOUT,
        check=False,
    )


def _run(cli: _Cli, *args: str, stdin: str = "") -> str:
    result = _invoke(cli, *args, stdin=stdin)
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.fixture
def legacy(cli: _Cli, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    def offline(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected network access")

    monkeypatch.chdir(cli.cwd)
    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    (cli.cwd / "sitecustomize.py").write_text(
        "import sys\n"
        "def offline(event, args):\n"
        "    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.sendto'}:\n"
        "        raise AssertionError('unexpected network access: ' + event)\n"
        "sys.addaudithook(offline)\n"
    )
    cli.env["PYTHONPATH"] = str(cli.cwd)
    # The terminal fixture allowlists the environment and isolates HOME and XDG.
    with patch.dict(os.environ, cli.env, clear=True):
        _pinned("8", "go", "--model", "passthrough", "-m", "original")
        [snapshot] = (cli.cwd / ".fast-agent/sessions").glob("*/session.json")
        yield snapshot.parent


def _contents(directory: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def _only_journal(cli: _Cli) -> catalog.Pinned:
    [manifest] = (cli.cwd / ".fast-agent/sessions-v9").glob("*/session.json")
    return catalog.Pinned(application.read_snapshot(manifest.parent, workspace=cli.cwd), "agent")


def _assert_turns(saved: catalog.Pinned, *turns: str) -> None:
    users = [m.first_text() for m in saved.messages() if m.role == "user"]
    assert users == ["original", *turns]
    # The observed legacy baseline is visible, but not a rewind target.
    assert saved.prompts() == list(turns)


@pytest.mark.parametrize("selector", ["full", "suffix", "latest"])
def test_resume_requires_explicit_migration(cli: _Cli, legacy: Path, selector: str) -> None:
    before = _contents(legacy)
    target = {"full": [legacy.name], "suffix": [legacy.name[-6:]], "latest": []}[selector]
    missing = _invoke(cli, "--resume", *target)
    assert missing.returncode == 1
    assert "session migrate" in " ".join(missing.stderr.split())
    assert not list((cli.cwd / ".fast-agent/sessions-v9").glob("*/session.json"))
    _run(cli, "session", "migrate", "--apply")
    if selector == "latest":
        assert _run(cli, "--resume", stdin="first\n/exit\n") == "first\n"
    else:
        prefix = ["go"] if selector == "suffix" else []
        assert _run(cli, *prefix, "--resume", *target, "-m", "first") == "first\n"
    new = _only_journal(cli).snapshot.manifest
    assert new.session_id == legacy.name

    assert _run(cli, "go", "--resume", *target, "-m", "second") == "second\n"
    saved = _only_journal(cli)
    assert saved.snapshot.manifest.instance == new.instance
    _assert_turns(saved, "first", "second")
    assert _contents(legacy) == before


def test_disabled_history_explains_why_resume_is_unavailable(cli: _Cli, legacy: Path) -> None:
    _run(cli, "session", "migrate", "--apply")
    before = _only_journal(cli).snapshot.manifest
    (cli.cwd / "fastagent.config.yaml").write_text("session_history: false\n")
    result = _invoke(cli, "--resume", legacy.name)
    assert result.returncode == 1
    assert "session_history: true" in " ".join(result.stderr.split())
    assert _only_journal(cli).snapshot.manifest == before


def test_explicit_format_never_imports(cli: _Cli, legacy: Path) -> None:
    _pinned("9", "--resume", legacy.name, "-m", "never", missing=True)
    _pinned("9", "--resume", "-m", "never", missing=True)
    assert _pinned("8", "--resume", legacy.name, "-m", "direct") == "direct\n"
    assert b"direct" in (legacy / "history_agent.json").read_bytes()
    assert not list((cli.cwd / ".fast-agent/sessions-v9").glob("*/session.json"))


def test_explicit_import_prints_only_id_and_short_resume_restores_model(
    cli: _Cli, legacy: Path
) -> None:
    before = _contents(legacy)
    output = _run(cli, "session", "journal", "import", legacy.name)
    sid = _only_journal(cli).session_id
    assert re.fullmatch("[0-9a-f]{32}", sid)
    assert output == f"{sid}\n"
    _pinned("8", "--resume", sid, "-m", "never", missing=True)
    assert _run(cli, "--resume", f"j{sid[:8]}", "-m", "short") == "short\n"
    _assert_turns(_only_journal(cli), "short")
    assert _contents(legacy) == before


def test_import_by_suffix_start_uses_stdin_and_persists_for_resume(cli: _Cli, legacy: Path) -> None:
    before = _contents(legacy)
    _run(cli, "session", "journal", "import", legacy.name[-6:], "--start", stdin="started\n/exit\n")
    started = _only_journal(cli)
    assert started.snapshot.view.profile is not None  # ordinary host, not journal chat
    assert started.session_id != legacy.name
    _assert_turns(started, "started")
    assert _run(cli, "--resume", started.session_id, "-m", "continued") == "continued\n"
    _assert_turns(_only_journal(cli), "started", "continued")
    assert _contents(legacy) == before


def test_import_in_terminal_offers_short_command_and_can_decline(cli: _Cli, legacy: Path) -> None:
    with cli.command("session", "journal", "import", legacy.name) as tty:
        tty.expect(b"Start this session now?")
        saved = _only_journal(cli)
        assert f"fast-agent --resume j{saved.session_id[:6]}" in tty.visible()
        assert f"j{saved.session_id[:8]}" not in tty.visible()
        assert saved.session_id not in tty.visible()
        tty.send(b"n\r")
        tty.finish()
    assert _only_journal(cli).snapshot.view.profile is None
