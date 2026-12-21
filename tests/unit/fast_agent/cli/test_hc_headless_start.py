"""Unit tests for headless hc child startup behavior."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import typer

from fast_agent.cli.commands import go as go_cmd
from fast_agent.cli.runtime import agent_setup
from fast_agent.cli.runtime.hc_recovery import resolve_hc_parent_session
from fast_agent.cli.runtime.run_request import AgentRunRequest
from fast_agent.config import Settings
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.integrations.hc_children import HcSelfInfo, is_hc_child_terminal
from fast_agent.session.locking import SessionLockStore
from fast_agent.session.snapshot import (
    SessionAgentSnapshot,
    SessionContinuationSnapshot,
    SessionExecutionSnapshot,
    SessionSnapshot,
    SessionTerminalAttachmentSnapshot,
)
from fast_agent.session.terminal_pointers import (
    HcParentSessionTarget,
    HcTerminalPointer,
    write_terminal_pointer,
)


def _make_request(
    *,
    model: str | None = None,
    force_model_picker: bool = False,
    home: Path | None = None,
) -> AgentRunRequest:
    return AgentRunRequest(
        name="worker",
        instruction="instruction",
        config_path=None,
        server_list=None,
        agent_cards=None,
        card_tools=None,
        model=model,
        message=None,
        prompt_file=None,
        result_file=None,
        resume=None,
        startup_mcp_servers=None,
        mcp_startup_notices=(),
        agent_name="worker",
        target_agent_name=None,
        skills_directory=None,
        home=home,
        no_home=False,
        shell_runtime=True,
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
    )


def test_is_hc_child_terminal_checks_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "fast_agent.integrations.hc_children.read_hc_self_info",
        lambda: HcSelfInfo(terminal_id="t2", parent="t1", name="worker"),
    )
    assert is_hc_child_terminal() is True

    monkeypatch.setattr(
        "fast_agent.integrations.hc_children.read_hc_self_info",
        lambda: HcSelfInfo(terminal_id="t1", parent=None, name="lead"),
    )
    assert is_hc_child_terminal() is False

    monkeypatch.setattr(
        "fast_agent.integrations.hc_children.read_hc_self_info",
        lambda: None,
    )
    assert is_hc_child_terminal() is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("template", "label", "expected_parent"),
    [("reviewer", "t1", "t1"), ("reviewer", "t9", None), (None, "t1", None)],
)
async def test_only_delegated_templates_start_in_worker_mode(
    monkeypatch: pytest.MonkeyPatch,
    template: str | None,
    label: str,
    expected_parent: str | None,
) -> None:
    from fast_agent.integrations import hc_children

    monkeypatch.setenv("HC_TERMINAL_ID", "t2")
    monkeypatch.setenv("HC_TERMINAL_SOCKET", "/run/hc.sock")
    monkeypatch.setattr(hc_children.shutil, "which", lambda _: "hc")
    detail = {
        "address": "t2",
        "parent": "t1",
        "template": template,
        "labels": {"fast-agent-worker-parent": label},
    }
    # A transient startup failure must not turn a delegated worker into a coordinator.
    replies = iter((None, detail))
    monkeypatch.setattr(hc_children, "_hc_json", lambda *args, **kwargs: next(replies))
    request = _make_request(model="passthrough")
    request.subagents = True
    await agent_setup._apply_herdr_template_role(request)
    assert request.herdr is None
    assert request.herdr_worker_parent == expected_parent
    assert request.subagents is (expected_parent is None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response", [None, {"error": "missing"}, {"address": "t2", "template": "reviewer"}]
)
async def test_unverified_hc_role_disables_delegation(
    monkeypatch: pytest.MonkeyPatch, response: dict[str, str] | None
) -> None:
    from fast_agent.integrations import hc_children

    monkeypatch.setenv("HC_TERMINAL_ID", "t2")
    monkeypatch.setenv("HC_TERMINAL_SOCKET", "/run/hc.sock")
    monkeypatch.setattr(hc_children.shutil, "which", lambda _: "hc")
    monkeypatch.setattr(hc_children, "_hc_json", lambda *args, **kwargs: response)
    request = _make_request(model="passthrough")
    request.herdr = True
    request.subagents = True
    request.subagent_model = "passthrough"
    await agent_setup._apply_herdr_template_role(request)
    assert request.herdr is False
    assert request.subagents is False
    assert request.subagent_model is None


def test_go_skips_plugin_offer_and_update_check_for_hc_child(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr("fast_agent.integrations.hc_children.is_hc_child_terminal", lambda: True)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)

    called = {"offer": False, "update": False}

    def _unexpected_offer(*args: Any, **kwargs: Any) -> None:
        called["offer"] = True

    def _unexpected_update(*args: Any, **kwargs: Any) -> str:
        called["update"] = True
        return "update available"

    monkeypatch.setattr("fast_agent.cli.plugin_offer.offer_recommended_plugins", _unexpected_offer)
    monkeypatch.setattr("fast_agent.cli.update_check.check_for_update_notice", _unexpected_update)

    ctx = typer.Context(typer.main.get_command(go_cmd.app))
    request = _make_request(home=tmp_path)

    go_cmd._maybe_offer_recommended_plugins(ctx, request)
    notice = go_cmd._resolve_request_update_notice(ctx=ctx, request=request, home=tmp_path)

    assert called == {"offer": False, "update": False}
    assert notice is None


@pytest.mark.asyncio
async def test_hc_child_inherits_parent_model_instead_of_opening_picker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(default_model=None)
    monkeypatch.setattr(agent_setup, "_load_request_settings", lambda _req: settings)
    monkeypatch.setattr("fast_agent.integrations.hc_children.is_hc_child_terminal", lambda: True)
    monkeypatch.setattr(
        "fast_agent.cli.runtime.hc_recovery.resolve_hc_parent_session",
        lambda _req: HcParentSessionTarget(
            home_dir=Path("/tmp"),
            parent_session_id="parent-1",
            parent_session_dir=Path("/tmp/parent-1"),
            parent_agent_name="lead",
            hc_terminal_id="t2",
            parent_terminal_id="t1",
            core_id="core-1",
            parent_model="copilot.gemini-4-hydrogen",
        ),
    )

    async def _fail_picker(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("interactive model picker must not open for hc child")

    monkeypatch.setattr(agent_setup, "_select_model_from_picker", _fail_picker)

    request = _make_request(model=None)
    source = await agent_setup._select_startup_model_if_needed(request)

    assert source == "hc parent session"
    assert request.model == "copilot.gemini-4-hydrogen"


@pytest.mark.asyncio
async def test_hc_child_falls_back_to_last_used_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        default_model=None,
        model_references={"system": {"last_used": "codexresponses.gpt-6.2-sol"}},
    )
    monkeypatch.setattr(agent_setup, "_load_request_settings", lambda _req: settings)
    monkeypatch.setattr("fast_agent.integrations.hc_children.is_hc_child_terminal", lambda: True)
    monkeypatch.setattr(
        "fast_agent.cli.runtime.hc_recovery.resolve_hc_parent_session",
        lambda _req: None,
    )

    request = _make_request(model=None)
    source = await agent_setup._select_startup_model_if_needed(request)

    assert source == "last used model"
    assert request.model == "codexresponses.gpt-6.2-sol"


@pytest.mark.asyncio
async def test_hc_child_fails_fast_when_no_model_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(default_model=None, model_references={})
    monkeypatch.setattr(agent_setup, "_load_request_settings", lambda _req: settings)
    monkeypatch.setattr("fast_agent.integrations.hc_children.is_hc_child_terminal", lambda: True)
    monkeypatch.setattr(
        "fast_agent.cli.runtime.hc_recovery.resolve_hc_parent_session",
        lambda _req: None,
    )

    request = _make_request(model=None)
    with pytest.raises(AgentConfigError, match="No model configured for headless hc child startup"):
        await agent_setup._select_startup_model_if_needed(request)


@pytest.mark.asyncio
async def test_hc_child_uses_explicit_default_model_without_parent_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(default_model="passthrough")
    monkeypatch.setattr(agent_setup, "_load_request_settings", lambda _req: settings)
    monkeypatch.setattr("fast_agent.integrations.hc_children.is_hc_child_terminal", lambda: True)

    def _unexpected_parent_lookup(_req: Any) -> Any:
        raise AssertionError("parent lookup not needed when default_model is configured")

    monkeypatch.setattr(
        "fast_agent.cli.runtime.hc_recovery.resolve_hc_parent_session",
        _unexpected_parent_lookup,
    )

    request = _make_request(model=None)
    source = await agent_setup._select_startup_model_if_needed(request)

    assert source is None
    assert request.model is None


def test_resolve_hc_parent_session_populates_parent_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))
    home_dir = tmp_path / ".fast-agent"
    sessions_dir = home_dir / "sessions"
    session_dir = sessions_dir / "2611291200-parent"
    session_dir.mkdir(parents=True)

    now = datetime.now(UTC)
    snapshot = SessionSnapshot(
        session_id="2611291200-parent",
        created_at=now,
        last_activity=now,
        execution=SessionExecutionSnapshot(
            terminal_attachment=SessionTerminalAttachmentSnapshot(
                terminal_id="t1",
                core_id="core-1",
                active=True,
            )
        ),
        continuation=SessionContinuationSnapshot(
            active_agent="lead",
            agents={
                "lead": SessionAgentSnapshot(
                    model_spec="copilot.claude-opus-5.5?reasoning=high",
                )
            },
        ),
    )
    (session_dir / "session.json").write_text(
        snapshot.model_dump_json(),
        encoding="utf-8",
    )

    write_terminal_pointer(
        HcTerminalPointer(
            core_id="core-1",
            terminal_id="t1",
            home_dir=home_dir,
            session_id="2611291200-parent",
            session_dir=session_dir,
            agent_name="lead",
        )
    )

    monkeypatch.setattr(
        "fast_agent.cli.runtime.hc_recovery.read_hc_self_info",
        lambda: HcSelfInfo(terminal_id="t2", parent="t1", name="worker"),
    )
    monkeypatch.setattr(
        "fast_agent.cli.runtime.hc_recovery.read_hc_core_id",
        lambda: "core-1",
    )
    monkeypatch.setattr(SessionLockStore, "is_owned", lambda self, session_id: True)

    target = resolve_hc_parent_session(_make_request(home=home_dir))
    assert target is not None
    assert target.parent_model == "copilot.claude-opus-5.5?reasoning=high"
