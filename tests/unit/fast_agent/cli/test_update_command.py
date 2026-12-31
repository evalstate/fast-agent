from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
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
    monkeypatch.setattr(update, "_prompt_already_attempted", lambda path: False)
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


def test_confirmed_star_does_not_consume_marker_and_later_unstar_prompts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / "star-prompt.json"
    calls: list[list[str]] = []
    prompts: list[bool] = []
    timeouts: list[float] = []
    statuses = iter([0, 1])
    monkeypatch.setattr(update.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(update.sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(update, "_marker_path", lambda: marker)
    monkeypatch.setattr(update.shutil, "which", lambda command: "/bin/gh")

    def run(command: list[str], **kwargs: object) -> object:
        calls.append(command)
        timeout = kwargs["timeout"]
        assert isinstance(timeout, float)
        timeouts.append(timeout)
        return SimpleNamespace(returncode=next(statuses))

    monkeypatch.setattr(update.subprocess, "run", run)
    monkeypatch.setattr(update, "_ask_to_star", lambda: prompts.append(True) or False)

    update._offer_star()

    assert not marker.exists()
    assert prompts == []

    update._offer_star()

    assert marker.exists()
    assert prompts == [True]
    assert calls == [["gh", "api", update.STAR_ENDPOINT]] * 2
    assert timeouts == [update.STAR_CHECK_TIMEOUT] * 2


def test_existing_prompt_marker_skips_github_lookup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / "star-prompt.json"
    marker.write_text(json.dumps({update.MARKER_KEY: 123}), encoding="utf-8")
    monkeypatch.setattr(update.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(update.sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(update, "_marker_path", lambda: marker)
    monkeypatch.setattr(update.shutil, "which", lambda command: "/bin/gh")
    monkeypatch.setattr(
        update.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("existing marker must bypass GitHub lookup"),
    )
    monkeypatch.setattr(
        update, "_ask_to_star", lambda: pytest.fail("existing marker must skip prompt")
    )

    update._offer_star()


@pytest.mark.parametrize("result", [SimpleNamespace(returncode=1), OSError("gh failed")])
def test_unstarred_or_unknown_status_still_prompts(
    monkeypatch: pytest.MonkeyPatch, result: object
) -> None:
    calls: list[list[str]] = []
    prompt_calls: list[bool] = []
    monkeypatch.setattr(update.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(update.sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(update, "_prompt_already_attempted", lambda path: False)
    monkeypatch.setattr(update, "_record_prompt_attempt", lambda path: True)
    monkeypatch.setattr(update.shutil, "which", lambda command: "/bin/gh")
    monkeypatch.setattr(
        update,
        "_ask_to_star",
        lambda: prompt_calls.append(True) or False,
    )

    def run(command: list[str], **kwargs: object) -> object:
        calls.append(command)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(update.subprocess, "run", run)

    update._offer_star()

    assert calls == [["gh", "api", update.STAR_ENDPOINT]]
    assert prompt_calls == [True]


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
    now = [0.0]

    def read_line(timeout: float) -> None:
        now[0] += timeout
        return None

    assert not update._ask_to_star(read_line=read_line, emit=countdown.append, clock=lambda: now[0])
    assert "1s" in countdown[-2]


def test_prompt_obeys_overall_monotonic_deadline() -> None:
    now = [0.0]
    timeouts: list[float] = []

    def emit(message: str) -> None:
        if message:
            now[0] += 0.2

    def read_line(timeout: float) -> None:
        timeouts.append(timeout)
        now[0] += timeout
        return None

    assert not update._ask_to_star(read_line=read_line, emit=emit, clock=lambda: now[0])

    assert now[0] == pytest.approx(update.PROMPT_SECONDS)
    assert sum(timeouts) < update.PROMPT_SECONDS
    assert all(timeout <= 1.0 for timeout in timeouts)


def test_windows_keeps_typed_response_across_read_intervals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    update._windows_pending_chars.clear()
    now = [0.0]
    chars = iter(["n", "\r"])

    class MockMsvcrt:
        waiting = False

        def kbhit(self) -> bool:
            if not self.waiting:
                self.waiting = True
                return True
            return False

        def getwch(self) -> str:
            return next(chars)

    def advance(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr(update.time, "sleep", advance)
    reader = MockMsvcrt()

    assert update._read_windows_line(0.1, reader, lambda: now[0]) is None
    assert update._windows_pending_chars == ["n"]
    reader.waiting = False
    assert update._read_windows_line(0.1, reader, lambda: now[0]) == "n"
    assert update._windows_pending_chars == []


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


def test_marker_claim_is_atomic_across_concurrent_process_attempts(tmp_path: Path) -> None:
    marker = tmp_path / "star-prompt.json"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: update._record_prompt_attempt(marker), range(2)))

    assert sorted(results) == [False, True]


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
    monkeypatch.setattr(update, "_prompt_already_attempted", lambda path: False)
    monkeypatch.setattr(update, "_record_prompt_attempt", lambda path: True)
    monkeypatch.setattr(update, "_ask_to_star", lambda: True)
    monkeypatch.setattr(update.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(update.sys, "stdout", SimpleNamespace(isatty=lambda: True))
    output: list[str] = []
    monkeypatch.setattr(update.typer, "echo", output.append)
    calls: list[tuple[list[str], dict[str, object]]] = []
    monkeypatch.setattr(update.shutil, "which", lambda command: "/bin/gh")
    monkeypatch.setattr(
        update.subprocess,
        "run",
        lambda command, **kwargs: calls.append((command, kwargs)) or SimpleNamespace(returncode=1),
    )

    update._offer_star()

    assert [command for command, _ in calls] == [
        ["gh", "api", update.STAR_ENDPOINT],
        ["gh", "api", "-X", "PUT", update.STAR_ENDPOINT],
    ]
    assert calls[1][1]["stdout"] is update.subprocess.DEVNULL
    assert any(update.STAR_URL in message for message in output)
    monkeypatch.setattr(update.shutil, "which", lambda command: None)
    update._offer_star()
    assert any(update.STAR_URL in message for message in output)


def test_marker_write_error_warns_and_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "star-prompt.json"

    def fail_write(*args: object, **kwargs: object) -> object:
        raise OSError("read only")

    monkeypatch.setattr(update.os, "fdopen", fail_write)

    assert not update._record_prompt_attempt(path)
    assert "Warning:" in capsys.readouterr().out
