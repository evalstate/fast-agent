"""Packaged one-shot output contracts using only in-process models."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from fast_agent.cli.main import app
from fast_agent.ui import terminal_streams
from fast_agent.ui.display_suppression import suppress_interactive_display

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERM", "xterm-256color")


@pytest.mark.parametrize("session_flags", [[], ["--isolated"]], ids=["harness", "direct"])
def test_redirected_one_shot_prints_only_the_answer(session_flags: list[str]) -> None:
    result = CliRunner().invoke(
        app,
        ["go", *session_flags, "--model", "passthrough", "-m", "***FIXED_RESPONSE café"],
    )

    assert result.exit_code == 0, result.output
    assert result.stdout == "café\n"


@pytest.mark.parametrize("use_file", [False, True], ids=["message", "prompt-file"])
@pytest.mark.parametrize("target", [[], ["--agent", "passthrough"]], ids=["fanout", "target"])
def test_raw_parallel_output(tmp_path: Path, use_file: bool, target: list[str]) -> None:
    if use_file:
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("compare", encoding="utf-8")
        prompt = ["-p", str(prompt_file)]
    else:
        prompt = ["-m", "compare"]

    result = CliRunner().invoke(
        app, ["go", "--isolated", "--model", "passthrough,silent", *target, *prompt]
    )

    assert result.exit_code == 0, result.output
    assert result.stdout == ("compare\n" if target else "passthrough:\ncompare\nsilent:\ncompare\n")


@pytest.mark.parametrize("valid", [True, False], ids=["unicode-json", "invalid-json"])
def test_structured_output_on_a_tty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, valid: bool
) -> None:
    monkeypatch.setattr(terminal_streams, "supports_one_shot_scrollback", lambda: True)
    schema = tmp_path / "schema.json"
    schema.write_text('{"type":"object","properties":{"answer":{"type":"string"}}}')
    result = CliRunner().invoke(
        app,
        [
            "go",
            "--isolated",
            "--model",
            "passthrough",
            "--json-schema",
            str(schema),
            "-m",
            '{"answer":"café"}' if valid else "not json",
        ],
    )

    if not valid:
        assert result.exit_code == 1
        assert result.stdout_bytes == b""
        assert "did not produce valid JSON" in result.stderr
        return

    assert result.exit_code == 0, result.output
    assert result.stdout_bytes == '{"answer": "café"}'.encode()


def test_no_chat_config_does_not_reveal_the_prompt_on_a_tty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(terminal_streams, "supports_one_shot_scrollback", lambda: True)
    config = tmp_path / "fast-agent.yaml"
    config.write_text("logger:\n  show_chat: false\n  progress_display: false\n")
    result = CliRunner().invoke(
        app,
        [
            "go",
            "--isolated",
            "--config-path",
            str(config),
            "--model",
            "passthrough",
            "-m",
            "***FIXED_RESPONSE only answer",
        ],
    )

    assert result.exit_code == 0, result.output
    assert result.stdout == "only answer\n"


def test_live_view_owns_completion_and_closes_before_timeout_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.ui.live import one_shot

    monkeypatch.setattr(terminal_streams, "supports_one_shot_scrollback", lambda: True)

    class View:
        def finish(self, text: str) -> None:
            print(f"view: {text}")

    @asynccontextmanager
    async def fake_view(agent_app, agent_obj, prompt_payload):
        assert not agent_obj.context.config.logger.progress_display
        try:
            with suppress_interactive_display():
                yield View()
        finally:
            print("view closed")

    monkeypatch.setattr(one_shot, "one_shot_scrollback", fake_view)
    cli = CliRunner()
    options = ["go", "--isolated", "-m", "only once", "--model"]
    result = cli.invoke(app, [*options, "passthrough"])
    assert result.exit_code == 0, result.output
    assert result.stdout == "view: only once\nview closed\n"

    timed_out = cli.invoke(app, [*options, "slow", "--timeout", "1"])
    assert timed_out.exit_code == 124, timed_out.output
    assert "view closed" in timed_out.stdout
    assert "view: " not in timed_out.stdout
    assert "fast-agent timed out" in timed_out.stderr
