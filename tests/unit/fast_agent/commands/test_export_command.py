from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

from typer._click.utils import strip_ansi
from typer.testing import CliRunner

import fast_agent.cli.commands.export as export_command
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.cli.main import app
from fast_agent.mcp.prompt import Prompt
from fast_agent.session import SessionManager

if TYPE_CHECKING:
    from pathlib import Path


def _write_session_fixture(root: Path, *, session_id: str) -> None:
    async def save() -> None:
        manager = SessionManager(home_override=root)
        agent = ToolAgent(AgentConfig("dev"))
        try:
            session = manager.create_session_with_id(session_id)
            agent.load_message_history([Prompt.user("hello"), Prompt.assistant("done")])
            await session.save_history(agent, checkpoint=True)
        finally:
            manager.close()
            await agent.shutdown()

    asyncio.run(save())


def test_export_command_exports_latest_session(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "env"
    session_id = "2604201303-x5MNlH"
    _write_session_fixture(home, session_id=session_id)
    output_path = tmp_path / "cli-trace.jsonl"
    monkeypatch.setattr(
        "fast_agent.session.get_session_manager",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected global manager")),
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "--home",
            str(home),
            "export",
            "latest",
            "--output",
            str(output_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Exported codex trace" in result.output
    assert output_path.is_file()
    records = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert records[0]["type"] == "session_meta"
    assert records[0]["payload"]["id"] == session_id


def test_export_command_implicit_target_uses_latest_session(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "env"
    session_id = "2604201303-x5MNlH"
    _write_session_fixture(home, session_id=session_id)
    output_path = tmp_path / "implicit-trace.jsonl"
    monkeypatch.setattr(
        "fast_agent.session.get_session_manager",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected global manager")),
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "--home",
            str(home),
            "export",
            "--output",
            str(output_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Exported codex trace" in result.output
    assert output_path.is_file()
    records = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert records[0]["type"] == "session_meta"
    assert records[0]["payload"]["id"] == session_id


def test_export_command_supports_atif_export_format_alias(tmp_path: Path) -> None:
    home = tmp_path / "env"
    session_id = "2604201303-x5MNlH"
    _write_session_fixture(home, session_id=session_id)
    output_path = tmp_path / "trajectory.json"

    result = CliRunner().invoke(
        app,
        [
            "--home",
            str(home),
            "export",
            "latest",
            "--export-format",
            "atif",
            "--output",
            str(output_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Exported atif trace" in result.output
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "ATIF-v1.8"
    assert payload["session_id"] == session_id


def test_export_command_lists_sessions(tmp_path: Path, monkeypatch) -> None:
    home = tmp_path / "env"
    _write_session_fixture(home, session_id="2604201303-x5MNlH")
    monkeypatch.setattr(
        "fast_agent.session.get_session_manager",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected global manager")),
    )

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "--home",
            str(home),
            "export",
            "--list",
        ],
    )
    output = strip_ansi(result.output)

    assert result.exit_code == 0, output
    assert "Sessions:" in output
    assert "x5MNlH" in output


def test_export_help_shows_trace_format_and_hides_completion_options() -> None:
    runner = CliRunner()
    result = runner.invoke(export_command.app, ["--help"])
    output = strip_ansi(result.output)

    assert result.exit_code == 0, output
    assert "--list" in output
    assert "--hf-dataset" in output
    assert "--hf-dataset-path" in output
    assert "--privacy-filter" in output
    assert "--privacy-filter-variant" in output
    assert "--show-redactions" in output
    assert "--format" in output
    assert "--install-completion" not in output
    assert "--show-completion" not in output
