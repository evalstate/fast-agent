"""Offline, fresh-process resume from a frozen v8 passthrough session."""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from fast_agent.session.journal import application, catalog
from tests.integration.cli.terminal import TIMEOUT
from tests.integration.cli.terminal import cli as _cli  # noqa: F401
from tests.support.legacy_session import write_legacy_session

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from tests.integration.cli.terminal import _Cli

pytestmark = pytest.mark.integration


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
        # Windows asyncio builds its self-pipe with a loopback socket pair.
        "    if sys.platform == 'win32' and event == 'socket.connect':\n"
        "        if args[1][0] in ('127.0.0.1', '::1'):\n"
        "            return\n"
        "    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.sendto'}:\n"
        "        raise AssertionError('unexpected network access: ' + event)\n"
        "sys.addaudithook(offline)\n"
    )
    cli.env["PYTHONPATH"] = str(cli.cwd)
    cli.env["XDG_STATE_HOME"] = str(cli.cwd / "state")
    if os.name == "nt":
        cli.env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        cli.env["LOCALAPPDATA"] = str(cli.cwd / "local")
        cli.env["TEMP"] = cli.env["TMP"] = str(cli.cwd)

    # The terminal fixture allowlists the environment and isolates HOME and XDG.
    with patch.dict(os.environ, cli.env, clear=True):
        original = write_legacy_session(
            cli.cwd / ".fast-agent", cli.cwd, "2601010000-aBc123", text="original"
        )
        if os.name == "nt":
            # Editor terminals can spell the same local drive with either case.
            metadata = original / "session.json"
            metadata.write_text(
                metadata.read_text(encoding="utf-8").replace(
                    cli.cwd.drive, cli.cwd.drive.swapcase()
                ),
                encoding="utf-8",
            )
        yield original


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


def test_find_session_directory_without_resuming(cli: _Cli, legacy: Path) -> None:
    assert _run(cli, "--model", "passthrough", "-m", "find this chat") == "find this chat\n"
    root = cli.cwd / ".fast-agent/sessions-v9"
    [manifest] = root.glob("*/session.json")
    folder = manifest.parent
    label = folder.name.split("-")[-1][:7]
    assert re.fullmatch("j[0-9a-f]{6}", label)
    before = _contents(folder)
    listing = _run(cli, "session", "list")
    assert f"{label}  {folder.name}  find this chat" in listing
    assert _run(cli, "session", "path", label) == f"{folder.resolve()}\n"
    missing = _invoke(cli, "session", "path", legacy.name)
    assert missing.returncode != 0 and not missing.stdout
    assert not (root / legacy.name).exists()
    assert _contents(folder) == before
    assert _run(cli, "--resume", label, "-m", "again") == "again\n"
    assert _only_journal(cli).session_id == folder.name

    # A separate copy still uses the older UUID label convention.
    copied = _run(cli, "session", "journal", "import", legacy.name).strip()
    old_label = f"j{copied[:6]}"
    assert _run(cli, "session", "path", old_label) == f"{root.resolve() / copied}\n"
    listing = _run(cli, "session", "list")
    assert listing.index(f"{old_label}  {copied}") < listing.index(folder.name)


@pytest.mark.parametrize("selector", ["full", "suffix", "latest"])
def test_resume_copies_once_without_changing_legacy(cli: _Cli, legacy: Path, selector: str) -> None:
    before = _contents(legacy)
    target = {"full": [legacy.name], "suffix": [legacy.name[-6:]], "latest": []}[selector]
    if selector == "latest":
        first = _invoke(cli, "--resume", stdin="first\n/exit\n")
    else:
        prefix = ["go"] if selector == "suffix" else []
        first = _invoke(cli, *prefix, "--resume", *target, "-m", "first")
    assert first.returncode == 0, first.stderr
    assert first.stdout == "first\n"
    assert "Upgraded legacy session" in first.stderr
    new = _only_journal(cli).snapshot.manifest
    assert new.session_id == legacy.name

    assert _run(cli, "go", "--resume", *target, "-m", "second") == "second\n"
    saved = _only_journal(cli)
    assert saved.snapshot.manifest.instance == new.instance
    _assert_turns(saved, "first", "second")
    assert _contents(legacy) == before


@pytest.mark.parametrize("command", [("export", "--list"), ("session", "list")])
def test_empty_list_points_to_older_sessions_without_copying(
    cli: _Cli, legacy: Path, command: tuple[str, str]
) -> None:
    before = _contents(legacy)
    result = _invoke(cli, *command)
    assert result.returncode == 0, result.stderr
    assert "fast-agent session migrate" in " ".join((result.stdout + result.stderr).split())
    assert not list((cli.cwd / ".fast-agent/sessions-v9").glob("*/session.json"))
    assert _contents(legacy) == before


def test_disabled_history_explains_why_resume_is_unavailable(cli: _Cli, legacy: Path) -> None:
    before = _contents(legacy)
    (cli.cwd / "fastagent.config.yaml").write_text("session_history: false\n")
    result = _invoke(cli, "--resume", legacy.name)
    assert result.returncode == 1
    assert "session_history: true" in " ".join(result.stderr.split())
    assert _contents(legacy) == before
    assert not list((cli.cwd / ".fast-agent/sessions-v9").glob("*/session.json"))


def test_retired_format_setting_cannot_start_a_v8_writer(cli: _Cli, legacy: Path) -> None:
    before = _contents(legacy)
    cli.env["FAST_AGENT_SESSION_FORMAT"] = "8"
    result = _invoke(cli, "--resume", legacy.name, "-m", "continued")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "continued\n"
    assert "FAST_AGENT_SESSION_FORMAT" in result.stderr
    _assert_turns(_only_journal(cli), "continued")
    assert _contents(legacy) == before


def test_explicit_import_prints_only_id_and_short_resume_restores_model(
    cli: _Cli, legacy: Path
) -> None:
    before = _contents(legacy)
    output = _run(cli, "session", "journal", "import", legacy.name)
    sid = _only_journal(cli).session_id
    assert re.fullmatch("[0-9a-f]{32}", sid)
    assert output == f"{sid}\n"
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


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX PTY")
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
