"""CLI contract for opt-in native tracing. Only local test models are used."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp_types import CallToolResult, TextContent
from typer.testing import CliRunner

from fast_agent import trace
from fast_agent.cli.commands import go
from fast_agent.cli.main import app
from fast_agent.cli.runtime import agent_setup
from fast_agent.cli.runtime.program_resume import build_cli_resume_command
from fast_agent.core.exceptions import PromptExitError
from fast_agent.trace.writer import Journal
from fast_agent.ui.live.stream_renderer import strip_ansi
from fast_agent.ui.progress_display import progress_display

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.cli.runtime.run_request import AgentRunRequest


@pytest.fixture(autouse=True)
def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Stop any live display before CliRunner replaces stdout and stderr.
    progress_display.stop()
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(
    "options",
    [
        ["--atif2-exclude-tool-errors"],
        ["--atif2", "run.jsonl"],
        ["--atif2", "run.atif.jsonl", "--results", "run.atif-e.jsonl"],
        ["--atif2", "run.atif.jsonl", "--results", "run.atif.jsonl/out.json"],
        ["--atif2", "run.atif.jsonl", "--trajectory-output", "dir/../run.atif.jsonl"],
        ["--atif2-output", "run.atif.jsonl", "--prompt-file", "run.atif.jsonl"],
        ["--atif2", "run.atif.jsonl", "--attach", "run.atif-e.jsonl", "-m", "hello"],
        ["--atif2", "run.atif.jsonl", "--trajectory-output", "same", "--results", "same"],
        [
            "--atif2",
            "run.atif.jsonl",
            "--model",
            "passthrough,silent",
            "--results",
            "out.json",
            "--trajectory-output",
            "out-silent.json",
        ],
    ],
)
def test_preflight_rejects_conflicts_before_execution(
    options: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(go, "run_request", lambda _: pytest.fail("unexpected execution"))
    result = CliRunner().invoke(app, ["go", "--no-home", *options])
    assert result.exit_code == 2, result.output
    assert "--atif2-output" in strip_ansi(result.output)
    assert not list(tmp_path.glob("*.jsonl"))


def test_preflight_checks_aliases_and_existing_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(go, "run_request", lambda _: pytest.fail("unexpected execution"))
    journal = tmp_path / "run.atif-e.jsonl"
    alias = tmp_path / "out.json"
    alias.symlink_to(journal)
    command = ["go", "--no-home", "--atif2", "run.atif.jsonl"]
    assert CliRunner().invoke(app, [*command, "--results", str(alias)]).exit_code == 2
    alias.unlink()
    prompt = tmp_path / "prompt file.txt"
    prompt.write_text("original")
    alias.hardlink_to(prompt)
    conflict = [*command, "--prompt-file", prompt.as_uri(), "--results", str(alias)]
    assert CliRunner().invoke(app, conflict).exit_code == 2
    assert prompt.read_text() == "original"
    journal.write_text("previous")
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 2
    assert "already exists" in result.output
    assert journal.read_text() == "previous"


@pytest.mark.asyncio
@pytest.mark.parametrize("exclude_errors", [False, True])
@pytest.mark.parametrize("with_session", [False, True])
async def test_live_has_one_journal_across_turns_and_normal_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exclude_errors: bool, with_session: bool
) -> None:
    requests: list[AgentRunRequest] = []
    monkeypatch.setattr(go, "run_request", requests.append)
    output = tmp_path / "run.atif.jsonl"
    journal = tmp_path / "run.atif-e.jsonl"
    policy = ["--atif2-exclude-tool-errors"] if exclude_errors else []
    if with_session:
        policy.append("--atif2-with-session")
    result = CliRunner().invoke(
        app,
        ["go", "--model", "passthrough", "--live", "--atif2", str(output), *policy],
    )
    assert result.exit_code == 0, result.output
    (request,) = requests
    for args in (("--atif2", str(output)), (f"--atif2-output={output}",)):
        resume = build_cli_resume_command(
            request,
            "real-session",
            raw_argv=("fast-agent", "go", "--live", *args, *policy),
        )
        if not with_session:
            assert resume is None
            continue
        assert resume is not None
        assert resume.argv[-4:] == ("go", "--live", "--resume", "real-session")

    async def interactive(*, live: bool, **kwargs: object) -> None:
        assert live and trace.enabled()
        for prompt in ("first turn", "next turn"):
            with trace.invocation("agent", [prompt]):
                assert prompt in journal.read_text()
                assert not output.exists()
                with trace.action("lookup", "lookup") as receipt:
                    receipt(
                        CallToolResult(is_error=True, content=[TextContent(text="retry later")])
                    )
        raise PromptExitError("done")

    with pytest.raises(PromptExitError):
        await agent_setup._run_cli_flow(
            SimpleNamespace(interactive=interactive),
            request,
            harness_session=(
                cast("Any", SimpleNamespace(id="real-session", session_manager=None))
                if with_session
                else None
            ),
        )

    records = [json.loads(line) for line in output.read_text().splitlines()]
    trajectories = [r for r in records if r["type"] == "trajectory"]
    assert len(trajectories) == 1
    assert (trajectories[0]["session_id"] == "real-session") is with_session
    assert trajectories[0]["trajectory"]["status"] == "completed"
    for path in (journal, output):
        raw = path.read_text()
        assert "tool_error" in raw
        assert ("retry later" in raw) is not exclude_errors
    assert [r["step"]["content"][0]["text"] for r in records if r["type"] == "step"] == [
        "first turn",
        "next turn",
    ]
    assert not trace.enabled()


def test_native_instructions_match_v1_system_step(tmp_path: Path) -> None:
    (tmp_path / "role.md").write_text("Check each answer carefully.")
    result = CliRunner().invoke(
        app,
        [
            "go",
            "--isolated",
            "--model",
            "passthrough",
            "--instruction",
            "role.md",
            "-m",
            "hello",
            "--atif2",
            "run.atif.jsonl",
            "--trajectory-output",
            "v1.json",
        ],
    )
    assert result.exit_code == 0, result.output
    first = json.loads((tmp_path / "v1.json").read_text())["steps"][0]
    assert first["source"] == "system" and "Check each answer carefully." in first["message"]
    records = map(json.loads, (tmp_path / "run.atif.jsonl").read_text().splitlines())
    (agent,) = [row["trajectory"]["agent"] for row in records if row["type"] == "trajectory"]
    assert agent["system_instructions"] == first["message"]


def test_parallel_prompt_file_captures_all_branches_even_if_results_fail(
    tmp_path: Path,
) -> None:
    (tmp_path / "prompt.txt").write_text("compare offline")
    (tmp_path / "blocked").write_text("not a directory")
    result = CliRunner().invoke(
        app,
        [
            "go",
            "--isolated",
            "--model",
            "passthrough,silent",
            "--prompt-file",
            "prompt.txt",
            "--atif2",
            "run.atif.jsonl",
            "--trajectory-output",
            "v1.json",
            "--results",
            "blocked/out.json",
        ],
    )
    assert result.exit_code == 1, result.output
    assert "Error exporting result file" in result.output
    assert "compare offline" in (tmp_path / "v1.json").read_text()
    records = [json.loads(line) for line in (tmp_path / "run.atif.jsonl").read_text().splitlines()]
    assert {"passthrough", "silent"} <= {
        r["trajectory"]["agent"]["role"] for r in records if r["type"] == "trajectory"
    }
    user_steps = [
        r["step"] for r in records if r["type"] == "step" and r["step"]["source"] == "user"
    ]
    assert len(user_steps) == 1
    assert user_steps[0]["content"][0]["text"] == "compare offline"


@pytest.mark.parametrize("model", ["passthrough", "passthrough,silent"])
def test_finalization_failure_is_nonzero_without_skipping_other_exports(
    model: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail_finish(self: Journal) -> None:
        raise OSError("simulated write failure")

    monkeypatch.setattr(Journal, "finish", fail_finish)
    result = CliRunner().invoke(
        app,
        [
            "go",
            "--isolated",
            "--model",
            model,
            "--quiet",
            "-m",
            "test prompt",
            "--atif2-output",
            "run.atif.jsonl",
            "--trajectory-output",
            "v1.json",
            "--results",
            "out.json",
        ],
    )
    assert result.exit_code == 1, result.output
    assert "ATIF v2" in result.output
    assert not (tmp_path / "run.atif.jsonl").exists()
    assert "test prompt" in (tmp_path / "run.atif-e.jsonl").read_text()
    assert "test prompt" in (tmp_path / "v1.json").read_text()
    results = list(tmp_path.glob("out*.json"))
    assert len(results) == len(model.split(","))
    assert all("test prompt" in path.read_text() for path in results)


def test_failed_turn_exports_both_traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail_turn(*args: object, **kwargs: object) -> None:
        with trace.invocation("agent", ["failed turn"]):
            raise RuntimeError("test agent failure")

    monkeypatch.setattr(agent_setup, "_run_one_shot_payload", fail_turn)
    result = CliRunner().invoke(
        app,
        [
            "go",
            "--isolated",
            "--model",
            "passthrough",
            "-m",
            "failed turn",
            "--atif2",
            "run.atif.jsonl",
            "--trajectory-output",
            "v1.json",
        ],
    )
    assert isinstance(result.exception, RuntimeError)
    assert str(result.exception) == "test agent failure"
    assert "failed turn" in (tmp_path / "v1.json").read_text()
    assert "failed turn" in (tmp_path / "run.atif.jsonl").read_text()
