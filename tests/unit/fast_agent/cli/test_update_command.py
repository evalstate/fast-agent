from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from fast_agent.cli.commands import update
from fast_agent.cli.main import LAZY_SUBCOMMANDS, app


def test_root_update_is_registered_and_runs_uv_before_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []
    monkeypatch.setattr(
        update.subprocess,
        "run",
        lambda command, **kwargs: calls.append(command) or SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(update, "_offer_star", lambda: calls.append("prompt"))

    result = CliRunner().invoke(app, ["update"])

    assert result.exit_code == 0
    assert "update" in LAZY_SUBCOMMANDS
    assert calls == [update.UPDATE_COMMAND, "prompt"]


def test_failed_update_preserves_status_and_does_not_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        update.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=23)
    )
    monkeypatch.setattr(update, "_offer_star", lambda: pytest.fail("must not prompt after failure"))

    result = CliRunner().invoke(update.app)

    assert result.exit_code == 23
    assert "uv tool install -U fast-agent-mcp" in result.output


def test_update_spawn_error_prints_recovery_and_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_spawn(*args: object, **kwargs: object) -> object:
        raise OSError("uv missing")

    monkeypatch.setattr(update.subprocess, "run", fail_spawn)
    monkeypatch.setattr(update, "_offer_star", lambda: pytest.fail("must not prompt after failure"))

    result = CliRunner().invoke(update.app)

    assert result.exit_code == 1
    assert "uv tool install -U fast-agent-mcp" in result.output


def test_gh_spawn_error_prints_manual_url_and_keeps_update_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output: list[str] = []
    monkeypatch.setattr(update.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(update.sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(update, "_record_prompt_attempt", lambda path: True)
    monkeypatch.setattr(update, "_ask_to_star", lambda: True)
    monkeypatch.setattr(update.shutil, "which", lambda command: "/bin/gh")
    monkeypatch.setattr(update.typer, "echo", output.append)

    def fail_gh(command: object, **kwargs: object) -> object:
        if command == update.UPDATE_COMMAND:
            return SimpleNamespace(returncode=0)
        raise OSError("gh vanished")

    monkeypatch.setattr(update.subprocess, "run", fail_gh)
    update.update()
    assert any(update.STAR_URL in message for message in output)


@pytest.mark.parametrize(
    "answer,expected", [("", True), ("y", True), ("YES", True), ("n", False), ("maybe", False)]
)
def test_prompt_input_policy(answer: str, expected: bool) -> None:
    countdown: list[str] = []
    assert update._ask_to_star(read_line=lambda timeout: answer, emit=countdown.append) is expected
    assert len(countdown) == 2
    assert "15s" in countdown[0]


def test_prompt_timeout_counts_down_to_one_and_declines() -> None:
    countdown: list[str] = []
    assert not update._ask_to_star(read_line=lambda timeout: None, emit=countdown.append)
    assert len(countdown) == 16
    assert "15s" in countdown[0]
    assert "1s" in countdown[-2]


def test_non_tty_skips_prompt_and_does_not_consume_marker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / "star-prompt.json"
    monkeypatch.setattr(update, "_marker_path", lambda: marker)
    monkeypatch.setattr(update.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(update.sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(update, "_ask_to_star", lambda: pytest.fail("must skip prompt"))

    update._offer_star()

    assert not marker.exists()


def test_marker_is_home_scoped_and_one_time_independent_of_cwd_and_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    home = tmp_path / "user-home"
    cwd = tmp_path / "project"
    cwd.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path / "override"))
    monkeypatch.setenv("FAST_AGENT_RUNTIME_HOME", str(tmp_path / "runtime"))
    marker = update._marker_path()

    assert marker == home / ".fast-agent" / "state" / "star-prompt.json"
    assert update._record_prompt_attempt(marker)
    assert json.loads(marker.read_text())[update.MARKER_KEY]
    assert not update._record_prompt_attempt(marker)


def test_marker_errors_warn_and_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "missing-parent" / "marker.json"
    path.parent.mkdir()
    path.write_text("not json")

    assert not update._record_prompt_attempt(path)
    assert "Warning:" in capsys.readouterr().out


def test_star_uses_gh_and_missing_or_failed_gh_prints_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(update, "_record_prompt_attempt", lambda path: True)
    monkeypatch.setattr(update, "_ask_to_star", lambda: True)
    monkeypatch.setattr(update.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(update.sys, "stdout", SimpleNamespace(isatty=lambda: True))
    output: list[str] = []
    monkeypatch.setattr(update.typer, "echo", output.append)
    calls: list[list[str]] = []
    monkeypatch.setattr(update.shutil, "which", lambda command: "/bin/gh")
    monkeypatch.setattr(
        update.subprocess,
        "run",
        lambda command, **kwargs: calls.append(command) or SimpleNamespace(returncode=1),
    )

    update._offer_star()

    assert calls == [["gh", "api", "-X", "PUT", update.STAR_ENDPOINT]]
    assert any(update.STAR_URL in message for message in output)
    monkeypatch.setattr(update.shutil, "which", lambda command: None)
    update._offer_star()
    assert any(update.STAR_URL in message for message in output)


def test_marker_write_error_warns_and_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "star-prompt.json"

    def fail_write(*args: object, **kwargs: object) -> int:
        raise OSError("read only")

    monkeypatch.setattr(Path, "write_text", fail_write)

    assert not update._record_prompt_attempt(path)
    assert "Warning:" in capsys.readouterr().out
