"""
Testing notes:

- This module owns runtime bootstrap behavior around when the model picker is
  shown, how initial model selection is resolved, and how last-used model state
  is persisted.
- Prefer seam tests through the bootstrap helpers over rebuilding picker or
  settings internals by hand.
- Exact picker option construction belongs in ui/test_model_picker*.py.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

import pytest
import yaml

from fast_agent import config as config_module
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.cli.runtime.agent_setup import (
    _agent_config_defines_startup_model,
    _explicit_agent_cards_define_startup_model,
    _last_used_model_reference,
    _load_request_settings,
    _persist_model_picker_last_used_selection,
    _resolve_model_picker_initial_selection,
    _select_model_from_picker,
    _select_startup_model_if_needed,
    _set_cli_server_overlay_for_selected_agent,
    _should_prompt_for_model_picker,
    run_agent_request,
)
from fast_agent.cli.runtime.harness_startup import initial_harness_session_id
from fast_agent.cli.runtime.output_paths import split_requested_models
from fast_agent.cli.runtime.run_request import AgentRunRequest
from fast_agent.config import Settings
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.llm.provider_types import Provider
from fast_agent.session import SessionCheckpointBusyError, SessionManager
from fast_agent.ui.live.model_picker_sheet import ModelPickerOutcome
from fast_agent.ui.model_picker_common import ProviderActivation

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.session.snapshot import SessionSnapshot
    from fast_agent.ui.model_picker_state import StartupSession


def _picker_result(
    *,
    provider: str = "overlays",
    selected_model: str = "haikutiny",
    activation_action: ProviderActivation | None = None,
) -> ModelPickerOutcome:
    return ModelPickerOutcome(
        provider=provider,
        selected_model=selected_model,
        activation_action=activation_action,
    )


def _make_request(
    *,
    config_path: str | None = None,
    message: str | None = None,
    prompt_file: str | None = None,
    agent_cards: list[str] | None = None,
    card_tools: list[str] | None = None,
    resume: str | None = None,
    force_model_picker: bool = False,
    live: bool = False,
    live_mode: Literal["fullscreen", "scrollback"] | None = None,
    quiet: bool = False,
    home: Path | None = None,
    no_home: bool = False,
) -> AgentRunRequest:
    return AgentRunRequest(
        name="test",
        instruction="instruction",
        config_path=config_path,
        server_list=None,
        agent_cards=agent_cards,
        card_tools=card_tools,
        model=None,
        message=message,
        prompt_file=prompt_file,
        result_file=None,
        resume=resume,
        startup_mcp_servers=None,
        mcp_startup_notices=(),
        agent_name="agent",
        target_agent_name=None,
        skills_directory=None,
        home=home,
        no_home=no_home,
        shell_runtime=False,
        no_shell=False,
        mode="interactive",
        transport="http",
        host="127.0.0.1",
        port=8000,
        tool_description=None,
        tool_name_template=None,
        instance_scope="shared",
        permissions_enabled=True,
        reload=False,
        watch=False,
        force_model_picker=force_model_picker,
        live=live,
        live_mode=live_mode,
        quiet=quiet,
    )


def _set_tty(monkeypatch: pytest.MonkeyPatch, *, is_tty: bool) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr("sys.stdin.isatty", lambda: is_tty)
    monkeypatch.setattr("sys.stdout.isatty", lambda: is_tty)


def _read_saved_last_used(config_path: Path) -> str | None:
    saved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return saved["model_references"]["system"]["last_used"]


async def _seed_session_model(home: Path, session_id: str, model_spec: str) -> None:
    from fast_agent.agents.tool_agent import ToolAgent
    from fast_agent.mcp.prompt import Prompt

    def _patch(snapshot: SessionSnapshot) -> None:
        snapshot.continuation.agents["agent"].model_spec = model_spec

    manager = SessionManager(home_override=home)
    agent = ToolAgent(AgentConfig("agent"))
    try:
        session = manager.create_session_with_id(session_id)
        agent.load_message_history([Prompt.user("saved context")])
        await session.save_history(agent, checkpoint=True)
        session.patch_snapshot(_patch)
    finally:
        manager.close()
        await agent.shutdown()


@pytest.mark.parametrize(
    ("request_kwargs", "expected"),
    [
        pytest.param({"message": None, "prompt_file": None}, True, id="interactive-tty"),
        pytest.param({"message": "hello"}, False, id="message-mode"),
        pytest.param({"prompt_file": "prompt.txt"}, False, id="prompt-file-mode"),
        pytest.param({"agent_cards": ["cards/"]}, True, id="cards-present"),
    ],
)
def test_should_prompt_for_model_picker(
    request_kwargs: dict[str, Any],
    expected: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _make_request(**request_kwargs)
    _set_tty(monkeypatch, is_tty=True)
    assert _should_prompt_for_model_picker(request) is expected
    monkeypatch.setenv("TERM", "dumb")
    assert not _should_prompt_for_model_picker(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resume", "session_id", "model_spec"),
    [
        pytest.param("__latest__", "session-latest", "codexresponses.gpt-5.6-sol", id="latest"),
        pytest.param("", "session-latest", "codexresponses.gpt-5.6-sol", id="empty-latest"),
        pytest.param("session-123", "session-123", "anthropic.claude-sonnet-4-5", id="named"),
    ],
)
async def test_startup_model_selection_uses_resumed_session_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resume: str,
    session_id: str,
    model_spec: str,
) -> None:
    # On --resume the session snapshot owns the model; the startup picker must
    # not run (its selection would be overridden by hydration anyway). Instead
    # a distinctive model source is returned so the startup status notice names
    # session resumption as the source.
    async def _fail(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("model picker must not run during resume")

    monkeypatch.setattr("fast_agent.cli.runtime.agent_setup._select_model_from_picker", _fail)
    request = _make_request(resume=resume, home=tmp_path)
    await _seed_session_model(tmp_path, session_id, model_spec)

    assert await _select_startup_model_if_needed(request) == "session resumption"
    assert request.model == model_spec


@pytest.mark.skipif(os.name != "posix", reason="local journal")
@pytest.mark.asyncio
async def test_resume_does_not_probe_busy_or_ambiguous_legacy_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FAST_AGENT_SESSION_FORMAT", raising=False)
    first, second = "2701011000-abc123", "2701011010-abc123"
    legacy = SessionManager(home_override=tmp_path, session_format=8)
    try:
        legacy.create_session_with_id(first)
        with pytest.raises(AgentConfigError, match="session migrate"):
            await _select_startup_model_if_needed(_make_request(home=tmp_path, resume="abc123"))
        legacy.create_session_with_id(second)
    finally:
        legacy.close()
    with pytest.raises(AgentConfigError, match="session migrate"):
        await _select_startup_model_if_needed(_make_request(home=tmp_path, resume="abc123"))
    reserved = tmp_path / "sessions-v9" / first
    reserved.mkdir()
    before = reserved.stat()
    with pytest.raises(AgentConfigError, match="Session not found"):
        await _select_startup_model_if_needed(_make_request(home=tmp_path, resume=first))
    assert reserved.stat().st_ino == before.st_ino
    assert not list(reserved.parent.glob("*/session.json"))


@pytest.mark.skipif(os.name != "posix", reason="v9 requires POSIX storage")
@pytest.mark.asyncio
async def test_journal_resume_binds_latest_before_model_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAST_AGENT_SESSION_FORMAT", "9")
    request = _make_request(resume="latest", home=tmp_path)
    with pytest.raises(AgentConfigError, match="Session not found"):
        await _select_startup_model_if_needed(request)
    with pytest.raises(SystemExit):
        initial_harness_session_id(request)

    await _seed_session_model(tmp_path, "original", "first-model")
    await _select_startup_model_if_needed(request)
    assert request.model == "first-model"
    await _seed_session_model(tmp_path, "newer", "another-model")
    assert initial_harness_session_id(_make_request(resume="latest", home=tmp_path)) == "newer"
    assert initial_harness_session_id(request) == "original"

    manager = SessionManager(home_override=tmp_path)
    try:
        assert manager.delete_session("original")
        await _seed_session_model(tmp_path, "original", "replacement-model")
        with pytest.raises(SystemExit):
            initial_harness_session_id(request)
    finally:
        manager.close()


@pytest.mark.skipif(os.name != "posix", reason="v9 requires POSIX storage")
@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["replacement", "alias", "foreign-replacement"])
async def test_journal_resume_verifies_supplied_pin_before_binding_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAST_AGENT_SESSION_FORMAT", "9")
    await _seed_session_model(tmp_path, "original", "first-model")
    manager = SessionManager(home_override=tmp_path)
    try:
        original = manager.read_session("original")
        assert original is not None and original.instance is not None
        target = "1" if change == "alias" else "original"
        if change == "alias":
            assert manager.resolve_session_name(target) == "original"
        else:
            assert manager.delete_session("original")
            with monkeypatch.context() as patch:
                if change == "foreign-replacement":
                    other = tmp_path / "other"
                    other.mkdir()
                    patch.chdir(other)
                await _seed_session_model(tmp_path, "original", "replacement-model")
        request = _make_request(resume=target, home=tmp_path)
        request.resume_instance = original.instance
        with pytest.raises(AgentConfigError, match="Cannot resume session"):
            await _select_startup_model_if_needed(request)
        with pytest.raises(SystemExit):
            initial_harness_session_id(request)
        assert request.model is None
        assert request.resume_instance == original.instance
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_run_agent_request_reports_checkpoint_contention_as_busy(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    request = _make_request(resume="session-123")

    def _checkpoint_busy(_: AgentRunRequest) -> str | None:
        raise SessionCheckpointBusyError("session-123")

    monkeypatch.setattr(
        "fast_agent.cli.runtime.agent_setup._resume_bootstrap_model",
        _checkpoint_busy,
    )

    with pytest.raises(SystemExit) as exc_info:
        await run_agent_request(request)

    assert exc_info.value.code == 1
    assert capsys.readouterr().err == (
        "Session 'session-123' checkpoint is busy; retry after the save completes.\n"
    )


@pytest.mark.parametrize(
    ("agent_specs", "request_agent_name", "server_list", "expected_overlay"),
    [
        pytest.param(
            [
                ("fallback", AgentConfig("fallback", servers=[]), False),
                ("primary", AgentConfig("primary", default=True, servers=["existing"]), False),
            ],
            "agent",
            ["existing", "from-cli"],
            {"primary": ("existing", "from-cli")},
            id="prefers-typed-default-agent",
        ),
        pytest.param(
            [
                ("primary", AgentConfig("primary", default=True, servers=[]), False),
                ("target", AgentConfig("target", servers=["existing"]), False),
            ],
            "target",
            ["existing", "from-cli"],
            {"target": ("existing", "from-cli")},
            id="prefers-explicit-agent-over-default",
        ),
        pytest.param(
            [
                ("tool", AgentConfig("tool", tool_only=True, servers=[]), True),
                ("runnable", AgentConfig("runnable", servers=[]), False),
            ],
            "agent",
            ["from-cli"],
            {"runnable": ("from-cli",)},
            id="skips-tool-only-fallback",
        ),
    ],
)
def test_attach_cli_servers_selects_target_agent(
    agent_specs: list[tuple[str, AgentConfig, bool]],
    request_agent_name: str,
    server_list: list[str],
    expected_overlay: dict[str, tuple[str, ...]],
) -> None:
    initial_servers = {name: list(cfg.servers) for name, cfg, _ in agent_specs}
    agents = {
        name: ({"config": cfg, "tool_only": True} if tool_only else {"config": cfg})
        for name, cfg, tool_only in agent_specs
    }
    fast = SimpleNamespace(
        app=SimpleNamespace(context=SimpleNamespace(runtime_mcp_server_names={})),
        agents=agents,
    )
    request = _make_request()
    request.agent_name = request_agent_name
    request.server_list = server_list

    _set_cli_server_overlay_for_selected_agent(
        fast,
        request,
        fast.app.context.runtime_mcp_server_names,
    )

    for name, cfg, _ in agent_specs:
        assert cfg.servers == initial_servers[name]
    assert fast.app.context.runtime_mcp_server_names == expected_overlay


@pytest.mark.parametrize(
    ("source_url", "card_text", "model_references", "expected"),
    [
        pytest.param(
            "hf://buckets/evalstate/demo-bucket/ai-news-summary-card.md",
            "---\ntype: agent\nname: ai_news_summary\nmodel: passthrough\n---\nSummarize news.\n",
            None,
            True,
            id="explicit-model-suppresses",
        ),
        pytest.param(
            "hf://buckets/evalstate/demo-bucket/ai-news-summary-card.md",
            "---\ntype: agent\nname: ai_news_summary\n---\nSummarize news.\n",
            None,
            False,
            id="without-model-keeps-selection",
        ),
        pytest.param(
            "hf://buckets/evalstate/demo-bucket/restricted-card.yaml",
            'name: restricted\nmodel: passthrough\ninstruction: "{{file:typesafe.md}}"\n',
            None,
            False,
            id="preserves-remote-card-restrictions",
        ),
        pytest.param(
            "hf://buckets/evalstate/demo-bucket/ai-news-summary-card.md",
            "---\ntype: agent\nname: ai_news_summary\nmodel: $system.fast\n---\nSummarize news.\n",
            None,
            False,
            id="missing-model-reference-does-not-suppress",
        ),
        pytest.param(
            "hf://buckets/evalstate/demo-bucket/ai-news-summary-card.md",
            "---\ntype: agent\nname: ai_news_summary\nmodel: $system.fast\n---\nSummarize news.\n",
            {"system": {"fast": "passthrough"}},
            True,
            id="available-model-reference-suppresses",
        ),
    ],
)
def test_explicit_remote_agent_card_startup_model_detection(
    monkeypatch: pytest.MonkeyPatch,
    source_url: str,
    card_text: str,
    model_references: dict[str, dict[str, str]] | None,
    expected: bool,
) -> None:
    from fast_agent.io import source_resolver

    def fake_read_hf_text_source(source: str, *, label: str) -> str:
        assert source == source_url
        assert label == "AgentCard URL"
        return card_text

    monkeypatch.setattr(source_resolver, "_read_hf_text_source", fake_read_hf_text_source)
    request = _make_request(agent_cards=[source_url])

    assert (
        _explicit_agent_cards_define_startup_model(
            request,
            model_references=model_references,
        )
        is expected
    )


@pytest.mark.asyncio
async def test_interactive_startup_prompts_when_system_default_is_only_last_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text(
        (
            'default_model: "$system.default"\n'
            "model_references:\n"
            "  system:\n"
            "    last_used: claude-haiku-4-5\n"
        ),
        encoding="utf-8",
    )
    request = _make_request(config_path=str(config_path))
    captured: dict[str, object] = {}

    async def fake_select_model_from_picker(*_args: Any, **kwargs: Any) -> str:
        captured.update(kwargs)
        return "gpt-4.1-mini"

    monkeypatch.delenv("FAST_AGENT_MODEL", raising=False)
    monkeypatch.setattr(config_module, "_settings", None)
    _set_tty(monkeypatch, is_tty=True)
    monkeypatch.setattr(
        "fast_agent.cli.runtime.agent_setup._select_model_from_picker",
        fake_select_model_from_picker,
    )

    assert await _select_startup_model_if_needed(request) == "model picker"
    assert request.model == "gpt-4.1-mini"
    assert captured["initial_model_spec"] == "claude-haiku-4-5"
    assert captured["initial_provider"] == "anthropic"


@pytest.mark.asyncio
async def test_interactive_startup_uses_explicit_system_default_without_picker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text(
        (
            'default_model: "$system.default"\n'
            "model_references:\n"
            "  system:\n"
            "    default: claude-sonnet-4-5\n"
            "    last_used: claude-haiku-4-5\n"
        ),
        encoding="utf-8",
    )
    request = _make_request(config_path=str(config_path))

    async def fail_select_model_from_picker(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("model picker must not run")

    monkeypatch.delenv("FAST_AGENT_MODEL", raising=False)
    monkeypatch.setattr(config_module, "_settings", None)
    _set_tty(monkeypatch, is_tty=True)
    monkeypatch.setattr(
        "fast_agent.cli.runtime.agent_setup._select_model_from_picker",
        fail_select_model_from_picker,
    )

    assert await _select_startup_model_if_needed(request) is None
    assert request.model is None


@pytest.mark.asyncio
async def test_force_model_picker_overrides_fast_agent_model_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text("default_model: claude-sonnet-4-5\n", encoding="utf-8")
    request = _make_request(config_path=str(config_path), force_model_picker=True)

    async def fake_select_model_from_picker(*_args: Any, **_kwargs: Any) -> str:
        return "copilot.gemini-4-neon"

    monkeypatch.setenv("FAST_AGENT_MODEL", "haiku")
    monkeypatch.setattr(config_module, "_settings", None)
    _set_tty(monkeypatch, is_tty=True)
    monkeypatch.setattr(
        "fast_agent.cli.runtime.agent_setup._select_model_from_picker",
        fake_select_model_from_picker,
    )

    assert await _select_startup_model_if_needed(request) == "model picker"
    assert request.model == "copilot.gemini-4-neon"


@pytest.mark.asyncio
async def test_force_model_picker_errors_without_tty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text("default_model: claude-sonnet-4-5\n", encoding="utf-8")
    request = _make_request(config_path=str(config_path), force_model_picker=True)

    monkeypatch.setenv("FAST_AGENT_MODEL", "haiku")
    monkeypatch.setattr(config_module, "_settings", None)
    _set_tty(monkeypatch, is_tty=False)

    with pytest.raises(AgentConfigError, match="Interactive model picker requires a terminal"):
        await _select_startup_model_if_needed(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("live", "live_mode", "configured", "quiet", "term", "expected"),
    [
        (False, None, {}, True, "xterm-256color", "inline"),
        (False, None, {"live": False}, False, "xterm-256color", "fullscreen"),
        (False, None, {}, False, "xterm-256color", "fullscreen"),
        (False, "scrollback", {}, False, "xterm-256color", "inline"),
        (True, None, {"live_mode": "stream"}, False, "xterm-256color", "inline"),
        (False, "fullscreen", {"live_mode": "scrollback"}, False, "xterm-256color", "fullscreen"),
    ],
)
async def test_startup_picker_matches_interactive_renderer(
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    live_mode: Literal["fullscreen", "scrollback"] | None,
    configured: dict[str, object],
    quiet: bool,
    term: str,
    expected: str,
) -> None:
    request = _make_request(live=live, live_mode=live_mode, quiet=quiet)
    monkeypatch.setenv("TERM", term)

    async def choose(*, fullscreen: bool, **_kwargs: Any) -> ModelPickerOutcome:
        return _picker_result(selected_model="fullscreen" if fullscreen else "inline")

    monkeypatch.setattr("fast_agent.ui.model_picker.run_startup_model_picker", choose)
    assert await _select_model_from_picker(request, config_payload={"tui": configured}) == expected


@pytest.mark.asyncio
async def test_startup_picker_resume_uses_displayed_session_not_latest_or_last_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "fast-agent.yaml"
    config.write_text("model_references:\n  system:\n    last_used: playback\n", encoding="utf-8")
    await _seed_session_model(tmp_path, "session-first", "passthrough")
    request = _make_request(
        home=tmp_path, config_path=str(config), force_model_picker=True, live=True
    )
    _set_tty(monkeypatch, is_tty=True)
    monkeypatch.setattr(config_module, "_settings", None)

    async def choose_resume(**kwargs: Any) -> StartupSession:
        session = kwargs["load_session"]()
        assert session.session_id == "session-first"
        await _seed_session_model(tmp_path, "session-newer", "other-model")
        return session

    monkeypatch.setattr("fast_agent.ui.model_picker.run_startup_model_picker", choose_resume)
    assert await _select_startup_model_if_needed(request) == "session resumption"
    assert request.resume == "session-first"
    assert request.model == "passthrough"
    assert request.force_model_picker is False
    assert _read_saved_last_used(config) == "playback"


@pytest.mark.skipif(os.name != "posix", reason="v9 requires POSIX storage")
@pytest.mark.asyncio
@pytest.mark.parametrize("all_sessions", [False, True], ids=["recent", "all-sessions"])
async def test_startup_picker_rejects_replacement_of_displayed_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, all_sessions: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAST_AGENT_SESSION_FORMAT", "9")
    _set_tty(monkeypatch, is_tty=True)
    await _seed_session_model(tmp_path, "displayed", "first-model")
    request = _make_request(home=tmp_path, force_model_picker=True)

    async def choose_resume(**kwargs: Any) -> StartupSession:
        displayed = kwargs["load_sessions"]()[0] if all_sessions else kwargs["load_session"]()
        assert displayed.session_id == "displayed"
        manager = SessionManager(home_override=tmp_path)
        try:
            assert manager.delete_session(displayed.session_id)
        finally:
            manager.close()
        await _seed_session_model(tmp_path, displayed.session_id, "replacement-model")
        return displayed

    monkeypatch.setattr("fast_agent.ui.model_picker.run_startup_model_picker", choose_resume)
    with pytest.raises(AgentConfigError, match="removed or replaced"):
        await _select_startup_model_if_needed(request)
    assert request.model is None


@pytest.mark.skipif(os.name != "posix", reason="v9 requires POSIX storage")
@pytest.mark.asyncio
@pytest.mark.parametrize("from_menu", [False, True])
async def test_import_without_a_model_keeps_the_target_while_picking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, from_menu: bool
) -> None:
    from fast_agent.session.journal.migrate import import_session

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_module, "_settings", None)
    monkeypatch.delenv("FAST_AGENT_MODEL", raising=False)
    monkeypatch.setenv("FAST_AGENT_SESSION_FORMAT", "8")
    await _seed_session_model(tmp_path, "old", "passthrough")
    # Like journals created before saved routes, cross-home imports have no model.
    home = tmp_path / "new"
    sid = await import_session(home, "old", workspace=tmp_path, source_home=tmp_path)
    monkeypatch.setenv("FAST_AGENT_SESSION_FORMAT", "9")
    _set_tty(monkeypatch, is_tty=True)
    request = _make_request(
        home=home, resume=None if from_menu else f"j{sid[:8]}", force_model_picker=from_menu
    )

    async def choose(**kwargs: Any) -> ModelPickerOutcome | StartupSession:
        if request.resume is None:
            return kwargs["load_session"]()
        assert request.resume == sid and request.resume_instance
        assert kwargs["load_session"] is None and kwargs["load_sessions"] is None
        return _picker_result(selected_model="passthrough")

    monkeypatch.setattr("fast_agent.ui.model_picker.run_startup_model_picker", choose)
    assert await _select_startup_model_if_needed(request) == "model picker"
    assert request.model == "passthrough"
    assert initial_harness_session_id(request) == sid


@pytest.mark.asyncio
@pytest.mark.parametrize("no_home", [True, False])
async def test_startup_picker_omits_resume_without_sessions(
    monkeypatch: pytest.MonkeyPatch, no_home: bool
) -> None:
    async def choose_model(**kwargs: Any) -> ModelPickerOutcome:
        assert kwargs["load_session"] is None
        return _picker_result()

    monkeypatch.setattr("fast_agent.ui.model_picker.run_startup_model_picker", choose_model)
    request = _make_request(no_home=no_home, live=True)
    payload = {} if no_home else {"session_history": False}
    assert await _select_model_from_picker(request, config_payload=payload) == "haikutiny"


@pytest.mark.asyncio
async def test_select_model_from_picker_preserves_overlay_token_when_resolved_model_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _make_request(live=True)

    async def fake_run_startup_model_picker(**_kwargs: Any) -> ModelPickerOutcome:
        return _picker_result()

    monkeypatch.setattr(
        "fast_agent.ui.model_picker.run_startup_model_picker",
        fake_run_startup_model_picker,
    )

    assert await _select_model_from_picker(request, config_payload={}) == "haikutiny"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refreshed_token", "expected_refreshes", "expected_logins"),
    [
        pytest.param("refreshed-token", 1, 0, id="refreshes-token"),
        pytest.param(None, 1, 1, id="reauthenticates-when-refresh-cleared"),
    ],
)
async def test_select_model_from_picker_handles_expired_oauth_provider(
    monkeypatch: pytest.MonkeyPatch,
    refreshed_token: str | None,
    expected_refreshes: int,
    expected_logins: int,
) -> None:
    request = _make_request(live=True)
    refreshes = 0
    logins = 0

    async def fake_run_startup_model_picker(**_kwargs: Any) -> ModelPickerOutcome:
        return _picker_result(
            provider=Provider.XAI.config_name,
            selected_model="xai.grok-4",
            activation_action=ProviderActivation(Provider.XAI),
        )

    def login() -> None:
        nonlocal logins
        logins += 1

    def access_token() -> str | None:
        nonlocal refreshes
        refreshes += 1
        return refreshed_token

    handler = SimpleNamespace(
        display_name="xAI",
        status=lambda: {"present": True, "expired": True},
        access_token=access_token,
        login=login,
    )
    monkeypatch.setattr(
        "fast_agent.ui.model_picker.run_startup_model_picker",
        fake_run_startup_model_picker,
    )
    monkeypatch.setattr(
        "fast_agent.auth.providers.get_oauth_provider",
        lambda _provider: handler,
    )

    selected = await _select_model_from_picker(request, config_payload={})

    assert selected == "xai.grok-4"
    assert refreshes == expected_refreshes
    assert logins == expected_logins


@pytest.mark.asyncio
async def test_select_model_from_picker_passes_config_start_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "project" / "fast-agent.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("default_model: haikutiny\n", encoding="utf-8")
    request = _make_request(config_path=str(config_path), live=True)
    captured_kwargs: dict[str, object] = {}

    async def fake_run_startup_model_picker(**kwargs: Any) -> ModelPickerOutcome:
        captured_kwargs.update(kwargs)
        return _picker_result()

    monkeypatch.setattr(
        "fast_agent.ui.model_picker.run_startup_model_picker",
        fake_run_startup_model_picker,
    )

    selected = await _select_model_from_picker(request, config_payload={})

    assert selected == "haikutiny"
    assert captured_kwargs["start_path"] == config_path.parent


@pytest.mark.parametrize(
    ("last_used", "expected_provider"),
    [
        pytest.param("claude-haiku-4-5", "anthropic", id="anthropic-alias"),
        pytest.param(
            "anthropic-vertex.claude-sonnet-4-6",
            Provider.ANTHROPIC_VERTEX.config_name,
            id="anthropic-vertex-group",
        ),
    ],
)
def test_resolve_model_picker_initial_selection_from_last_used(
    last_used: str,
    expected_provider: str,
) -> None:
    initial_selection = _resolve_model_picker_initial_selection(
        settings=Settings(model_references={"system": {"last_used": last_used}})
    )

    assert initial_selection.provider == expected_provider
    assert initial_selection.model_spec == last_used


@pytest.mark.parametrize(
    "config_relative",
    [
        pytest.param(False, id="explicit-home-overlay"),
        pytest.param(True, id="config-relative-overlay"),
    ],
)
def test_resolve_model_picker_initial_selection_preserves_overlay_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_relative: bool,
) -> None:
    if config_relative:
        project_dir = tmp_path / "workspace" / "project"
        home = project_dir / ".fast-agent"
        config_path = project_dir / "fast-agent.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text("home: .fast-agent\n", encoding="utf-8")
        settings = Settings(
            home=".fast-agent",
            model_references={"system": {"last_used": "haikutiny"}},
        )
        settings._config_file = str(config_path.resolve())
    else:
        home = tmp_path / ".fast-agent"
        settings = Settings(
            home=str(home),
            model_references={"system": {"last_used": "haikutiny"}},
        )

    overlays_dir = home / "model-overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    (overlays_dir / "haikutiny.yaml").write_text(
        (
            "name: haikutiny\n"
            "provider: anthropic\n"
            "model: claude-haiku-4-5\n"
            "metadata:\n"
            "  context_window: 8192\n"
            "  max_output_tokens: 1024\n"
        ),
        encoding="utf-8",
    )

    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.chdir(tmp_path)

    initial_selection = _resolve_model_picker_initial_selection(settings=settings)

    assert initial_selection.provider == "overlays"
    assert initial_selection.model_spec == "haikutiny"


def test_load_request_settings_refreshes_stale_cached_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    home = workspace / ".fast-agent"
    home.mkdir(parents=True)
    (home / "fast-agent.yaml").write_text(
        "model_references:\n  system:\n    last_used: gpt-4.1-mini\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.setattr(
        config_module,
        "_settings",
        Settings(model_references={"system": {"last_used": "claude-haiku-4-5"}}),
    )
    monkeypatch.chdir(workspace)

    settings = _load_request_settings(_make_request())

    assert settings.model_references["system"]["last_used"] == "gpt-4.1-mini"
    assert settings._config_file == str((home / "fast-agent.yaml").resolve())


@pytest.mark.parametrize(
    ("model", "model_references", "system_default_requires_explicit", "expected"),
    [
        pytest.param("  passthrough  ", None, False, True, id="trims-model-value"),
        pytest.param("   ", None, False, False, id="blank-model"),
        pytest.param(
            "$system.default",
            {"system": {"last_used": "claude-haiku-4-5"}},
            True,
            False,
            id="unpinned-system-default-ignored",
        ),
        pytest.param(
            "$system.default",
            {"system": {"default": "claude-sonnet-4-5", "last_used": "claude-haiku-4-5"}},
            True,
            True,
            id="explicit-system-default-accepted",
        ),
    ],
)
def test_agent_config_defines_startup_model(
    model: str,
    model_references: dict[str, dict[str, str]] | None,
    system_default_requires_explicit: bool,
    expected: bool,
) -> None:
    assert (
        _agent_config_defines_startup_model(
            SimpleNamespace(model=model),
            model_references=model_references,
            system_default_requires_explicit=system_default_requires_explicit,
        )
        is expected
    )


def test_last_used_model_reference_normalizes_blank_values() -> None:
    assert _last_used_model_reference({"system": {"last_used": "  gpt-4.1-mini  "}}) == (
        "gpt-4.1-mini"
    )
    assert _last_used_model_reference({"system": {"last_used": "   "}}) is None


def test_split_requested_models_normalizes_comma_separated_values() -> None:
    assert split_requested_models(" opus, , sonnet ,") == ["opus", "sonnet"]


@pytest.mark.parametrize(
    ("home_rel", "precreate_home", "pass_home_to_settings", "no_home", "expected_persisted"),
    [
        pytest.param(".fast-agent", True, True, False, True, id="writes-env-overlay"),
        pytest.param(".custom-env", False, False, False, True, id="uses-request-home"),
        pytest.param(".fast-agent", False, True, False, True, id="creates-overlay-on-first-run"),
        pytest.param(".fast-agent", False, True, True, False, id="respects-no-home"),
    ],
)
def test_persist_model_picker_last_used_selection_request_home_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    home_rel: str,
    precreate_home: bool,
    pass_home_to_settings: bool,
    no_home: bool,
    expected_persisted: bool,
) -> None:
    workspace = tmp_path / "workspace"
    home = workspace / home_rel
    workspace.mkdir(parents=True)
    if precreate_home:
        home.mkdir(parents=True)

    monkeypatch.chdir(workspace)
    request = _make_request()
    request.home = home
    request.no_home = no_home
    settings = Settings(home=str(home)) if pass_home_to_settings else Settings()

    persisted = _persist_model_picker_last_used_selection(
        request,
        settings=settings,
        model_spec="gpt-4.1-mini",
    )

    assert persisted is expected_persisted
    overlay_path = home / "fast-agent.yaml"
    if expected_persisted:
        assert _read_saved_last_used(overlay_path) == "gpt-4.1-mini"
        assert settings.model_references["system"]["last_used"] == "gpt-4.1-mini"
    else:
        assert not overlay_path.exists()


def test_persist_model_picker_last_used_selection_uses_runtime_cwd_env_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    nested = workspace / "nested"
    nested.mkdir(parents=True)
    (workspace / "fast-agent.yaml").write_text("default_model: null\n", encoding="utf-8")

    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.chdir(nested)

    persisted = _persist_model_picker_last_used_selection(
        _make_request(),
        settings=Settings(),
        model_spec="gpt-4.1-mini",
    )

    assert persisted is True
    assert not (workspace / ".fast-agent" / "fast-agent.yaml").exists()
    assert _read_saved_last_used(nested / ".fast-agent" / "fast-agent.yaml") == "gpt-4.1-mini"


def test_persist_model_picker_last_used_selection_updates_loaded_env_overlay_in_place(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    home = workspace / ".fast-agent"
    config_path = home / "fast-agent.yaml"
    home.mkdir(parents=True)
    config_path.write_text(
        "model_references:\n  system:\n    last_used: google.gemini-3.1-pro-preview\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.chdir(workspace)
    request = _make_request()
    settings = _load_request_settings(request)

    persisted = _persist_model_picker_last_used_selection(
        request,
        settings=settings,
        model_spec="gpt-4.1-mini",
    )

    assert persisted is True
    assert not (home / ".fast-agent" / "fast-agent.yaml").exists()
    assert _read_saved_last_used(config_path) == "gpt-4.1-mini"


def test_persist_model_picker_last_used_selection_with_symlink_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "real-home"
    home.mkdir()
    link = tmp_path / "alias"
    link.symlink_to(home, target_is_directory=True)
    config = home / "fast-agent.yaml"
    config.write_text("tui:\n  live_mode: fullscreen\n", encoding="utf-8")
    request = _make_request(home=link)
    settings = _load_request_settings(request)
    assert _persist_model_picker_last_used_selection(
        request, settings=settings, model_spec="passthrough"
    )
    assert _read_saved_last_used(config) == "passthrough"


def test_persist_model_picker_last_used_selection_writes_explicit_config_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_root = tmp_path / "config-root"
    workspace = tmp_path / "workspace"
    config_root.mkdir(parents=True)
    workspace.mkdir(parents=True)

    config_path = config_root / "fast-agent.yaml"
    config_path.write_text("default_model: claude-haiku-4-5\n", encoding="utf-8")

    request = _make_request(config_path=str(config_path))
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.chdir(workspace)

    settings = _load_request_settings(request)
    persisted = _persist_model_picker_last_used_selection(
        request,
        settings=settings,
        model_spec="gpt-4.1-mini",
    )
    reloaded = _load_request_settings(request)

    assert persisted is True
    assert not (workspace / ".fast-agent" / "fast-agent.yaml").exists()
    assert _read_saved_last_used(config_path) == "gpt-4.1-mini"
    initial_selection = _resolve_model_picker_initial_selection(settings=reloaded)
    assert initial_selection.provider == "openai"
    assert initial_selection.model_spec == "gpt-4.1-mini"


@pytest.mark.asyncio
async def test_run_agent_request_persists_and_reloads_last_used_for_shell_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fast_agent

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)

    request = _make_request()
    request.shell_runtime = True

    async def fake_select_model_from_picker(*_args: Any, **_kwargs: Any) -> str:
        return "gpt-4.1-mini"

    class _AbortFastAgent:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("stop-after-persist")

    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.setattr(
        config_module,
        "_settings",
        Settings(model_references={"system": {"last_used": "claude-haiku-4-5"}}),
    )
    monkeypatch.chdir(workspace)
    _set_tty(monkeypatch, is_tty=True)
    monkeypatch.setattr(
        "fast_agent.cli.runtime.agent_setup._select_model_from_picker",
        fake_select_model_from_picker,
    )
    monkeypatch.setattr(fast_agent, "FastAgent", _AbortFastAgent)

    with pytest.raises(RuntimeError, match="stop-after-persist"):
        await run_agent_request(request)

    monkeypatch.setattr(config_module, "_settings", None)
    settings = _load_request_settings(_make_request())

    config_path = workspace / ".fast-agent" / "fast-agent.yaml"
    assert config_path.exists()
    assert _read_saved_last_used(config_path) == "gpt-4.1-mini"
    initial_selection = _resolve_model_picker_initial_selection(settings=settings)
    assert initial_selection.provider == "openai"
    assert initial_selection.model_spec == "gpt-4.1-mini"


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["cli", "env", "config", "card", "card-tool", "mcp"])
async def test_acp_setup_does_not_hide_invalid_configuration_or_start_for_other_transports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FAST_AGENT_MODEL", raising=False)
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.setattr("fast_agent.integrations.hc_children.is_hc_child_terminal", lambda: False)
    monkeypatch.setattr(config_module, "_settings", None)
    request = _make_request()
    request.mode = "serve"
    request.transport = "acp"
    if source == "cli":
        request.model = "$missing.model"
    elif source == "env":
        monkeypatch.setenv("FAST_AGENT_MODEL", "$missing.model")
    elif source == "config":
        (tmp_path / "fast-agent.yaml").write_text('default_model: "$missing.model"\n')
    elif source == "card":
        request.agent_cards = ["missing.md"]
    elif source == "card-tool":
        request.card_tools = ["missing.md"]
    else:
        request.transport = "http"

    # Leave startup and validation to the regular runner, not the setup responder.
    assert await _select_startup_model_if_needed(request) is None


@pytest.mark.asyncio
async def test_run_agent_request_does_not_use_last_used_for_noninteractive_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fast_agent

    workspace = tmp_path / "workspace"
    home = workspace / ".cdx"
    home.mkdir(parents=True)
    (home / "fast-agent.yaml").write_text(
        'default_model: "$system.default"\n'
        "model_references:\n"
        "  system:\n"
        "    last_used: claude-haiku-4-5\n",
        encoding="utf-8",
    )

    request = _make_request(home=home)
    request.mode = "serve"
    request.transport = "acp"

    class _AbortFastAgent:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("stop-after-model-resolution")

    monkeypatch.setattr(config_module, "_settings", None)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("FAST_AGENT_HOME", str(home))
    _set_tty(monkeypatch, is_tty=False)
    monkeypatch.setattr(fast_agent, "FastAgent", _AbortFastAgent)

    with pytest.raises(RuntimeError, match="stop-after-model-resolution"):
        await run_agent_request(request)

    assert request.model is None
