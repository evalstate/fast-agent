from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import sys
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, cast

import pytest

from fast_agent.cli.runtime.program_resume import (
    _resolve_cli_executable,
    build_cli_resume_command,
    capture_cli_invocation,
)
from fast_agent.cli.runtime.request_builders import build_command_run_request
from fast_agent.integrations import herdr_lifecycle, herdr_session, program_resume
from fast_agent.integrations.program_resume import (
    PROGRAM_RESUME_TOKEN_ENV,
    ProgramResumeCommand,
    ProgramResumeReporter,
    format_program_resume,
    format_program_resume_clear,
)
from fast_agent.session.snapshot import (
    SessionAgentSnapshot,
    SessionContinuationSnapshot,
    SessionSnapshot,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fast_agent.cli.runtime.run_request import AgentRunRequest
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session.session_manager import Session, SessionManager


class TtyStream(io.StringIO):
    def isatty(self) -> bool:
        return True


def _parse_7577(output: str) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for body in re.findall(r"\x1b\]7577;([^\x1b]*)\x1b\\", output):
        records.append(dict(pair.split("=", 1) for pair in body.split(":")))
    return records


def _decode_argv(encoded: str) -> list[str]:
    return [base64.b64decode(part, validate=True).decode("utf-8") for part in encoded.split(",")]


def _make_request(
    *,
    name: str = "fast-agent",
    model: str | None = "sonnet",
    message: str | None = None,
    no_home: bool = False,
    shell_enabled: bool = False,
    mode: Literal["interactive", "serve"] = "interactive",
    workspace: Path | None = None,
    model_base_url: str | None = None,
    isolated: bool = False,
) -> AgentRunRequest:
    return build_command_run_request(
        name=name,
        instruction_option=None,
        config_path=None,
        servers=None,
        urls=None,
        auth=None,
        client_metadata_url=None,
        agent_cards=None,
        card_tools=None,
        model=model,
        message=message,
        prompt_file=None,
        result_file=None,
        resume=None,
        npx=None,
        uvx=None,
        stdio=None,
        target_agent_name=None,
        skills_directory=None,
        home=None,
        shell_enabled=shell_enabled,
        mode=mode,
        no_home=no_home,
        isolated=isolated,
        workspace=workspace,
        model_base_url=model_base_url,
    )


@pytest.fixture
def resume_terminal(monkeypatch: pytest.MonkeyPatch) -> Iterator[TtyStream]:
    stream = TtyStream()
    monkeypatch.setattr(
        program_resume,
        "sys",
        SimpleNamespace(stdout=stream, platform=sys.platform),
    )
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("FAST_AGENT_DISABLE_PROGRAM_RESUME", raising=False)
    program_resume._reset_for_tests()
    yield stream
    program_resume._reset_for_tests()
    herdr_lifecycle._reset_for_tests()


def test_format_program_resume_and_clear_match_spec_mac() -> None:
    token = "dummy-token-replace-me"
    clear_seq = format_program_resume_clear(token=token, pid=74877, now=1795543200)
    assert clear_seq is not None
    expected_clear_mac = hashlib.sha256(
        b"pid=74877:time=1795543200:clear=1:dummy-token-replace-me"
    ).hexdigest()
    assert clear_seq == (
        f"\x1b]7577;pid=74877:time=1795543200:clear=1:mac={expected_clear_mac}\x1b\\"
    )

    cmd = ProgramResumeCommand(
        argv=("fast-agent", "go", "--resume", "2611260946-kthqY9"),
        cwd="/tmp/workspace",
    )
    seq = format_program_resume(cmd, token=token, pid=74877, now=1795543200)
    assert seq is not None
    records = _parse_7577(seq)
    assert len(records) == 1
    rec = records[0]
    assert list(rec.keys())[-1] == "mac"
    assert _decode_argv(rec["argv"]) == ["fast-agent", "go", "--resume", "2611260946-kthqY9"]
    assert base64.b64decode(rec["cwd"], validate=True).decode("utf-8") == "/tmp/workspace"
    body_before_mac = seq[len("\x1b]7577;") : seq.rfind(":mac=")]
    assert rec["mac"] == hashlib.sha256(f"{body_before_mac}:{token}".encode("utf-8")).hexdigest()


def test_format_rejects_invalid_paths_controls_and_oversized_sequences() -> None:
    token = "a" * 32
    assert format_program_resume(ProgramResumeCommand(argv=()), token=token, pid=1, now=10) is None
    assert (
        format_program_resume(
            ProgramResumeCommand(argv=("./fast-agent",)), token=token, pid=1, now=10
        )
        is None
    )
    assert (
        format_program_resume(ProgramResumeCommand(argv=("-bad",)), token=token, pid=1, now=10)
        is None
    )
    assert (
        format_program_resume(
            ProgramResumeCommand(argv=("fast-agent", "bad\narg")),
            token=token,
            pid=1,
            now=10,
        )
        is None
    )
    assert (
        format_program_resume(
            ProgramResumeCommand(argv=("fast-agent",), cwd="relative/path"),
            token=token,
            pid=1,
            now=10,
        )
        is None
    )
    assert (
        format_program_resume(
            ProgramResumeCommand(argv=("fast-agent",) + ("a",) * 64),
            token=token,
            pid=1,
            now=10,
        )
        is None
    )
    assert (
        format_program_resume(
            ProgramResumeCommand(argv=("fast-agent", "x" * 2000)),
            token=token,
            pid=1,
            now=10,
        )
        is None
    )


def test_reporter_clears_stale_record_when_next_command_is_unreportable(
    resume_terminal: TtyStream,
) -> None:
    reporter = ProgramResumeReporter("t" * 32, pid=42, clock=lambda: 1795543200)
    assert reporter.report(ProgramResumeCommand(argv=("fast-agent", "go", "--resume", "s1")))
    assert reporter.report(ProgramResumeCommand(argv=("fast-agent", "x" * 2000)))
    records = _parse_7577(resume_terminal.getvalue())
    assert len(records) == 2
    assert "argv" in records[0]
    assert records[1].get("clear") == "1"
    assert reporter.reported_command is None


def test_plain_build_command_run_request_formats_valid_osc_7577(tmp_path: Path) -> None:
    """Smoke test with real build_command_run_request (multiline DEFAULT_AGENT_INSTRUCTION)."""
    request = _make_request(workspace=tmp_path)
    cmd = build_cli_resume_command(
        request,
        "2611260946-abc123",
        raw_argv=("fast-agent", "go"),
        cwd=tmp_path,
    )
    assert cmd is not None
    seq = format_program_resume(cmd, token="t" * 32, pid=1234, now=1795543200)
    assert seq is not None
    rec = _parse_7577(seq)[0]
    decoded = _decode_argv(rec["argv"])
    assert decoded[-3:] == ["go", "--resume", "2611260946-abc123"]
    assert "--instruction" not in decoded
    assert "--agent" not in decoded


def test_replay_argv_preserves_flags_strips_resume_and_single_model_and_skips_unsafe(
    tmp_path: Path,
) -> None:
    req = _make_request(workspace=tmp_path)

    # Auto-routed invocation without "go": preserves --card/--agent/--url/--shell,
    # strips old --resume and single --model, inserts "go", appends new --resume.
    cmd = build_cli_resume_command(
        req,
        "sess-42",
        raw_argv=(
            "fast-agent",
            "--card",
            "cards/reviewer.md",
            "--agent",
            "reviewer",
            "--url",
            "https://example.com/mcp",
            "--model",
            "sonnet",
            "--resume",
            "old-sess",
            "--shell",
        ),
        cwd=tmp_path,
    )
    assert cmd is not None
    assert cmd.cwd == str(tmp_path.resolve())
    assert cmd.argv[1:] == (
        "go",
        "--card",
        "cards/reviewer.md",
        "--agent",
        "reviewer",
        "--url",
        "https://example.com/mcp",
        "--shell",
        "--resume",
        "sess-42",
    )

    # Multi-model fan-out is preserved; bare --resume is stripped.
    multi = build_cli_resume_command(
        req,
        "sess-42",
        raw_argv=("fast-agent", "go", "--model", "sonnet,opus", "--resume"),
        cwd=tmp_path,
    )
    assert multi is not None
    assert multi.argv[1:] == ("go", "--model", "sonnet,opus", "--resume", "sess-42")

    # python -m fallback targets fast_agent.cli (fast_agent/__main__.py does not exist).
    exe = _resolve_cli_executable("-m")
    assert exe[1:] == ("-m", "fast_agent.cli")

    for endpoint_args in (
        ("local", "--model", "my.gguf", "--base-url", "http://localhost:8080"),
        ("go", "--local"),
        ("go", "--model-url=https://host.example", "--model-api", "responses"),
    ):
        cmd = build_cli_resume_command(
            req, "sess-42", raw_argv=("fast-agent", *endpoint_args), cwd=tmp_path
        )
        assert cmd and cmd.argv[1:] == ("go", "--resume", "sess-42")

    # Unsafe / non-resumable invocations return None.
    for bad_argv in (
        ("fast-agent", "go", "--model-url", "https://host.example", "--model-api-key-env", "KEY"),
        ("fast-agent", "go", "--model-auth", "secret"),
        ("fast-agent", "go", "--auth", "bearer-secret"),
        ("fast-agent", "--home", "local", "-xx", "--auth=bearer-secret"),
        ("fast-agent", "--resume", "--model-auth=bearer-secret"),
        ("fast-agent", "--unknown", "--auth", "bearer-secret"),
    ):
        assert build_cli_resume_command(req, "sess-42", raw_argv=bad_argv, cwd=tmp_path) is None

    assert build_cli_resume_command(_make_request(no_home=True), "sess-42", cwd=tmp_path) is None
    assert build_cli_resume_command(_make_request(isolated=True), "sess-42", cwd=tmp_path) is None
    assert build_cli_resume_command(_make_request(message="hi"), "sess-42", cwd=tmp_path) is None
    assert build_cli_resume_command(_make_request(mode="serve"), "sess-42", cwd=tmp_path) is None
    assert (
        build_cli_resume_command(
            _make_request(model_base_url="http://localhost:8080"),
            "sess-42",
            cwd=tmp_path,
        )
        is None
    )


def test_import_handoff_replays_only_the_new_journal(tmp_path: Path) -> None:
    command = build_cli_resume_command(
        _make_request(workspace=tmp_path),
        "new-id",
        raw_argv=("fast-agent", "--home", "here", "session", "journal", "import", "old", "--start"),
        cwd=tmp_path,
    )
    assert command is not None
    assert command.argv[1:] == ("--home", "here", "go", "--resume", "new-id")


def test_resume_replay_keeps_root_options_and_flag_like_values(tmp_path: Path) -> None:
    command = build_cli_resume_command(
        _make_request(workspace=tmp_path),
        "sess-42",
        raw_argv=(
            "fast-agent",
            "--home",
            "local",
            "--no-update-check",
            "--instruction",
            "--model",
            "--resume",
            "-xx",
            "--model=original",
        ),
        cwd=tmp_path,
    )
    assert command is not None
    assert command.argv[1:] == (
        "--home",
        "local",
        "--no-update-check",
        "go",
        "--instruction",
        "--model",
        "-xx",
        "--resume",
        "sess-42",
    )


def test_capture_strips_token_and_lifecycle_reports_refreshes_and_preserves_on_deactivate(
    monkeypatch: pytest.MonkeyPatch,
    resume_terminal: TtyStream,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(PROGRAM_RESUME_TOKEN_ENV, "secret-token-0123456789abcdef")
    program_resume.capture_program_resume_token()
    assert PROGRAM_RESUME_TOKEN_ENV not in program_resume.os.environ

    capture_cli_invocation(("fast-agent", "go", "--shell", "--model", "opus"), cwd=tmp_path)
    request = _make_request(shell_enabled=True, workspace=tmp_path)
    program_resume.configure_program_resume(lambda sid: build_cli_resume_command(request, sid))

    now = datetime.now(timezone.utc)
    empty_session = cast(
        "Session",
        SimpleNamespace(
            session_id="empty-1",
            snapshot=SessionSnapshot(session_id="empty-1", created_at=now, last_activity=now),
        ),
    )
    saved_session = cast(
        "Session",
        SimpleNamespace(
            session_id="2611260946-abc123",
            snapshot=SessionSnapshot(
                session_id="2611260946-abc123",
                created_at=now,
                last_activity=now,
                continuation=SessionContinuationSnapshot(
                    agents={"agent": SessionAgentSnapshot(history_file="history_agent.json")}
                ),
            ),
        ),
    )

    # Unsaved session emits nothing.
    herdr_session.report_session(empty_session)
    assert _parse_7577(resume_terminal.getvalue()) == []

    # First persisted turn emits resume command; duplicate call is deduplicated.
    herdr_session.report_session(saved_session)
    herdr_session.report_session(saved_session)
    records = _parse_7577(resume_terminal.getvalue())
    assert len(records) == 1
    decoded = _decode_argv(records[0]["argv"])
    assert decoded[-4:] == ["go", "--shell", "--resume", "2611260946-abc123"]
    assert "--model" not in decoded

    # SIGCONT refresh re-emits the current command.
    program_resume.refresh_program_resume()
    assert len(_parse_7577(resume_terminal.getvalue())) == 2

    # Switching to an empty session withdraws the record.
    herdr_session.report_session(empty_session)
    records = _parse_7577(resume_terminal.getvalue())
    assert len(records) == 3
    assert records[2].get("clear") == "1"

    # Re-report, then deactivate (terminal close / SIGHUP) must NOT send clear=1.
    herdr_session.report_session(saved_session)
    assert len(_parse_7577(resume_terminal.getvalue())) == 4
    program_resume.deactivate_program_resume()
    assert len(_parse_7577(resume_terminal.getvalue())) == 4

    # Intentional user exit DOES send clear=1.
    program_resume.clear_program_resume()
    records = _parse_7577(resume_terminal.getvalue())
    assert len(records) == 5
    assert records[4].get("clear") == "1"


@pytest.mark.skipif(os.name != "posix", reason="v9 requires POSIX storage")
@pytest.mark.asyncio
async def test_terminal_resume_pins_owned_format_for_same_local_id(
    monkeypatch: pytest.MonkeyPatch,
    resume_terminal: TtyStream,
    tmp_path: Path,
) -> None:
    from typer import BadParameter

    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.tool_agent import ToolAgent
    from fast_agent.cli.runtime.harness_startup import (
        initial_harness_session_id,
        resume_bootstrap_model,
    )
    from fast_agent.core.exceptions import AgentConfigError
    from fast_agent.mcp.prompt import Prompt
    from fast_agent.session import SessionManager

    monkeypatch.chdir(tmp_path)

    monkeypatch.setenv(PROGRAM_RESUME_TOKEN_ENV, "secret-token-0123456789abcdef")
    program_resume.capture_program_resume_token()
    request = _make_request(workspace=tmp_path)
    capture_cli_invocation(("fast-agent", "go"), cwd=tmp_path)
    program_resume.configure_program_resume(lambda sid: build_cli_resume_command(request, sid))

    agent = ToolAgent(AgentConfig("agent"))
    try:
        agent.load_message_history([Prompt.user("saved")])
        for version in (8, 9):
            monkeypatch.setenv("FAST_AGENT_SESSION_FORMAT", "8" if version == 9 else "9")
            manager = SessionManager(cwd=tmp_path, home_override=tmp_path, session_format=version)
            try:
                session = manager.create_session_with_id("same")
                await session.save_history(agent)
                herdr_session.report_session(session)
            finally:
                manager.close()
    finally:
        await agent.shutdown()

    legacy, journal = _parse_7577(resume_terminal.getvalue())
    for record, expected in ((legacy, "8"), (journal, "9")):
        env, assignment, executable, *args = _decode_argv(record["argv"])
        assert os.path.isabs(env) and os.path.basename(env) == "env"
        assert assignment == f"FAST_AGENT_SESSION_FORMAT={expected}"
        assert os.path.basename(executable) == "fast-agent"
        assert args[:2] == ["go", "--resume"]
    assert _decode_argv(legacy["argv"])[-1] == "same"
    address = _decode_argv(journal["argv"])[-1]

    # Both stores have this ID. A forced downgrade before or after parsing
    # must not reopen the legacy session.
    monkeypatch.setenv("FAST_AGENT_SESSION_FORMAT", "8")
    with pytest.raises(BadParameter, match="format 9"):
        replace(request, home=tmp_path, resume=address)
    monkeypatch.setenv("FAST_AGENT_SESSION_FORMAT", "9")
    with pytest.raises(BadParameter, match="Invalid journal address"):
        replace(request, home=tmp_path, resume=f"{address}/extra")
    replay = replace(request, home=tmp_path, resume=address)
    assert initial_harness_session_id(replay) == "same"
    monkeypatch.setenv("FAST_AGENT_SESSION_FORMAT", "8")
    with pytest.raises(AgentConfigError):
        await resume_bootstrap_model(replay)

    # The original OSC record must not adopt a later journal with the same ID.
    monkeypatch.setenv("FAST_AGENT_SESSION_FORMAT", "9")
    manager = SessionManager(home_override=tmp_path)
    try:
        assert manager.delete_session("same")
        replacement = manager.create_session_with_id("same")
        replacement.set_title("replacement")
        manifest = replacement.directory / "session.json"
    finally:
        manager.close()
    before = manifest.read_bytes()
    with pytest.raises(AgentConfigError, match="removed or replaced"):
        await resume_bootstrap_model(replace(request, home=tmp_path, resume=address))
    assert manifest.read_bytes() == before


def test_disable_env_suppresses_output_while_still_stripping_token(
    monkeypatch: pytest.MonkeyPatch,
    resume_terminal: TtyStream,
) -> None:
    monkeypatch.setenv(PROGRAM_RESUME_TOKEN_ENV, "secret-token-0123456789abcdef")
    monkeypatch.setenv("FAST_AGENT_DISABLE_PROGRAM_RESUME", "1")
    program_resume.capture_program_resume_token()
    assert PROGRAM_RESUME_TOKEN_ENV not in program_resume.os.environ

    program_resume.configure_program_resume(
        lambda sid: (
            ProgramResumeCommand(argv=("fast-agent", "go", "--resume", sid)) if sid else None
        )
    )
    program_resume.report_program_resume_session("sess-1")
    assert resume_terminal.getvalue() == ""


@pytest.mark.asyncio
async def test_interactive_send_reports_program_resume_after_first_turn_saves_history(
    monkeypatch: pytest.MonkeyPatch,
    resume_terminal: TtyStream,
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace
    from typing import cast

    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.llm_agent import LlmAgent
    from fast_agent.core.agent_app import AgentApp

    monkeypatch.setenv(PROGRAM_RESUME_TOKEN_ENV, "secret-token-0123456789abcdef")
    program_resume.capture_program_resume_token()
    program_resume.configure_program_resume(
        lambda sid: (
            ProgramResumeCommand(argv=("fast-agent", "go", "--resume", sid), cwd=str(tmp_path))
            if sid
            else None
        )
    )

    now = datetime.now(timezone.utc)
    session = SimpleNamespace(
        session_id="2612011743-turn1",
        snapshot=SessionSnapshot(
            session_id="2612011743-turn1",
            created_at=now,
            last_activity=now,
        ),
        set_last_user_prompt=lambda _msg: "hello",
    )
    session_manager = SimpleNamespace(current_session=session)

    app = AgentApp({"agent": cast("AgentProtocol", LlmAgent(AgentConfig("agent")))})

    async def _fake_send_interactive_message(
        message,
        agent_name,
        *,
        request_params=None,
        record_turn=True,
        session_manager=None,
        harness_session=None,
    ) -> str:
        del message, agent_name, request_params, record_turn, session_manager, harness_session
        # Simulate harness persistence writing history during Turn 1 without invoking
        # save_session_history's report_session call.
        session.snapshot.continuation.agents["agent"] = SessionAgentSnapshot(
            history_file="history_agent.json"
        )
        return "ok"

    async def _fake_prompt_loop(*, send_func, **kwargs) -> str:
        del kwargs
        return await send_func("hello", "agent")

    monkeypatch.setattr(app, "_send_interactive_message", _fake_send_interactive_message)
    monkeypatch.setattr("fast_agent.ui.live.runner.run_live_interactive", _fake_prompt_loop)

    await app.interactive(
        agent_name="agent",
        session_manager=cast("SessionManager", session_manager),
    )

    records = _parse_7577(resume_terminal.getvalue())
    assert len(records) == 1
    argv = _decode_argv(records[0]["argv"])
    assert argv[-4:] == ["fast-agent", "go", "--resume", "2612011743-turn1"]
