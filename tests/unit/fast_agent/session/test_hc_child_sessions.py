"""Tests for nested ``hc`` child sessions, terminal pointers, and usage rollup."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest
from mcp.types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.cli.runtime.hc_recovery import resolve_hc_parent_session
from fast_agent.cli.runtime.run_request import AgentRunRequest
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.core.harness_persistence import FileHarnessSessionPersistence
from fast_agent.integrations.hc_children import HcSelfInfo
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageAccumulator,
    UsageSchema,
)
from fast_agent.session.journal.records import ChildAttempt
from fast_agent.session.session_manager import Session, SessionManager
from fast_agent.session.snapshot import (
    SessionChildLinkSnapshot,
    load_session_snapshot,
)
from fast_agent.session.subagent_runs import (
    collect_hc_child_usage_rollups,
    subagent_run_from_session,
)
from fast_agent.session.terminal_pointers import (
    HcTerminalPointer,
    LegacyHcTerminalBinding,
    read_terminal_pointer,
    remove_terminal_pointer,
    terminal_pointer_path,
    write_terminal_pointer,
)
from fast_agent.types import PromptMessageExtended
from fast_agent.ui.usage_display import format_usage_markdown, usage_rows_from_hc_rollups
from tests.support.legacy_session import write_legacy_session

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol


@dataclass
class _StubLlm:
    model_name: str = "test-model"
    provider: object = None
    default_request_params: object = None
    resolved_model: object = None


class _StubAgent:
    def __init__(
        self,
        name: str,
        *,
        model: str = "test-model",
        input_tokens: int = 100,
        output_tokens: int = 40,
        cache_read_tokens: int | None = 50,
        tool_calls: int = 1,
        cost_usd: float | None = 0.01,
    ) -> None:
        self.name = name
        self.instruction = "test"
        self.config = AgentConfig(name, model=model)
        self.llm = None
        self.message_history: list[PromptMessageExtended] = [
            PromptMessageExtended(role="user", content=[TextContent(type="text", text="hi")]),
            PromptMessageExtended(role="assistant", content=[TextContent(type="text", text="ok")]),
        ]
        self.usage_accumulator = UsageAccumulator()
        if input_tokens > 0 or output_tokens > 0:
            self.usage_accumulator.add_turn(
                TurnUsage(
                    provider=Provider.RESPONSES,
                    usage_schema=UsageSchema.OPENAI_RESPONSES,
                    model=model,
                    prompt=PromptTokenUsage(total=input_tokens, cache_read=cache_read_tokens),
                    completion=CompletionTokenUsage(total=output_tokens),
                    tool_calls=tool_calls,
                    cost_usd=cost_usd,
                )
            )
        self.subagent_usage_accumulator = UsageAccumulator()


def test_terminal_pointer_round_trip_and_safe_segments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    pointer = HcTerminalPointer(
        core_id="core-abc",
        terminal_id="t1",
        home_dir=tmp_path / ".fast-agent",
        session_id="2604141705-AbCd12",
        session_dir=tmp_path / ".fast-agent" / "sessions-v9" / "2604141705-AbCd12",
        instance="1" * 32,
        owner_digest="2" * 64,
        agent_name="main",
    )
    assert write_terminal_pointer(pointer) is not None
    loaded = read_terminal_pointer("core-abc", "t1")
    assert loaded is not None
    assert loaded.session_id == pointer.session_id
    assert loaded.agent_name == "main"

    # Reject path traversal segments
    assert read_terminal_pointer("../evil", "t1") is None
    assert read_terminal_pointer("core-abc", "desktop/t1") is None

    # Mismatched expected_session_id does not delete
    remove_terminal_pointer(
        "core-abc",
        "t1",
        expected_session_id="other-session",
        expected_instance=pointer.instance,
        expected_owner_digest=pointer.owner_digest,
    )
    assert read_terminal_pointer("core-abc", "t1") is not None

    remove_terminal_pointer(
        "core-abc",
        "t1",
        expected_session_id=pointer.session_id,
        expected_instance=pointer.instance,
        expected_owner_digest=pointer.owner_digest,
    )
    assert read_terminal_pointer("core-abc", "t1") is None


@pytest.mark.asyncio
async def test_hc_child_session_lifecycle_deletion_protection_and_lock_free_inspection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    home_dir = tmp_path / ".fast-agent"

    parent_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    parent = parent_mgr.create_session()
    parent_mgr.bind_terminal("t1", core_id="core-1")

    # Pointer is published automatically by bind_terminal
    pointer = read_terminal_pointer("core-1", "t1")
    assert pointer is not None
    assert pointer.session_id == parent.session_id
    assert pointer.home_dir == home_dir.resolve()

    # Child process opens a separate SessionManager against the parent's home_dir
    child_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    child_link = SessionChildLinkSnapshot(
        parent_session_id=parent.session_id,
        parent_agent_name="main",
        tool_name="hc",
        hc_terminal_id="t2",
        hc_name="code-reviewer",
    )
    child = child_mgr.create_hc_child_session(
        parent.directory,
        parent.session_id,
        child_link,
        alias_slug="code_reviewer",
        label="code-reviewer",
    )
    child_mgr.bind_terminal("t2", core_id="core-1")
    assert child_mgr.current_session is child

    # Child does NOT clutter top-level sessions
    top_level_ids = [entry.session_id for entry in parent_mgr.list_sessions()]
    assert top_level_ids == [parent.session_id]
    assert child.directory.parent == parent.directory / "children"

    # Save a turn in the child
    worker_agent = _StubAgent(
        "worker", model="gpt-6.2-astra", input_tokens=200, output_tokens=50, cost_usd=0.02
    )
    await child.save_history(cast("AgentProtocol", worker_agent))

    # Lock-free parent-side inspection succeeds even while child holds its checkpoint lock
    with child_mgr._locks.checkpoint(child.directory, session_id=child.session_id):
        listed = parent_mgr.list_child_sessions(parent)
        assert len(listed) == 1
        run = subagent_run_from_session(parent, listed[0])
        assert run is not None
        assert run.tool_name == "hc"
        assert run.hc_terminal_id == "t2"
        assert run.hc_name == "code-reviewer"
        assert run.alias == "01_code_reviewer"
        assert run.status == "running"

    # Parent switches to a new session (releasing its own owner lease on parent)
    other = parent_mgr.create_session()
    assert other.session_id != parent.session_id

    # Deleting the old parent MUST be refused as busy while the hc child is still owned!
    delete_busy = parent_mgr.delete_session_result(parent.session_id)
    assert delete_busy.status == "busy"
    assert child.directory.is_dir()

    # If child closes cleanly, status transitions to completed and parent becomes deletable
    child_mgr.close_terminal_binding_cleanly()
    child_mgr.close()

    run_after_clean = subagent_run_from_session(parent, parent_mgr.list_child_sessions(parent)[0])
    assert run_after_clean is not None
    assert run_after_clean.status == "completed"

    delete_ok = parent_mgr.delete_session_result(parent.session_id)
    assert delete_ok.deleted is True
    parent_mgr.close()


@pytest.mark.asyncio
async def test_hc_child_crash_shows_interrupted_status(tmp_path: Path) -> None:
    home_dir = tmp_path / ".fast-agent"
    parent_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    parent = parent_mgr.create_session()

    child_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    child = child_mgr.create_hc_child_session(
        parent.directory,
        parent.session_id,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="main",
            tool_name="hc",
            hc_terminal_id="t9",
            hc_name="crashed-worker",
        ),
        alias_slug="crashed_worker",
    )
    # Mid-turn checkpoint followed by crash (lease dropped before turn finishes) -> interrupted.
    await child.save_history(cast("AgentProtocol", _StubAgent("worker")), checkpoint=True)
    child_mgr.close()

    run = subagent_run_from_session(parent, parent_mgr.list_child_sessions(parent)[0])
    assert run is not None
    assert run.status == "interrupted"

    # Finished turn followed by hc kill while idle at the prompt -> running while live, completed once killed.
    child2_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    child2 = child2_mgr.create_hc_child_session(
        parent.directory,
        parent.session_id,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="main",
            tool_name="hc",
            hc_terminal_id="t10",
            hc_name="finished-worker",
        ),
        alias_slug="finished_worker",
    )
    await child2.save_history(cast("AgentProtocol", _StubAgent("worker2")))
    live_run = subagent_run_from_session(parent, child2)
    assert live_run is not None
    assert live_run.status == "running"

    child2_mgr.close()
    killed_run = subagent_run_from_session(parent, child2)
    assert killed_run is not None
    assert killed_run.status == "completed"
    parent_mgr.close()


@pytest.fixture
def worker_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentRunRequest:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    home_dir = tmp_path / ".fast-agent"

    request = AgentRunRequest(
        name="worker",
        instruction=None,
        config_path=None,
        server_list=None,
        agent_cards=None,
        card_tools=None,
        model=None,
        message=None,
        prompt_file=None,
        result_file=None,
        resume=None,
        startup_mcp_servers=None,
        mcp_startup_notices=(),
        agent_name="worker",
        target_agent_name=None,
        skills_directory=None,
        home=home_dir,
        no_home=False,
        workspace=tmp_path,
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
    )

    monkeypatch.setattr(
        "fast_agent.cli.runtime.hc_recovery.read_hc_self_info",
        lambda: HcSelfInfo(terminal_id="t2", parent="t1", name="worker"),
    )
    monkeypatch.setattr(
        "fast_agent.cli.runtime.hc_recovery.read_hc_core_id",
        lambda: "core-xyz",
    )

    return request


def test_resolve_hc_parent_session_validation(
    worker_request: AgentRunRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = worker_request
    parent_mgr = SessionManager(cwd=request.workspace, home_override=request.home)
    parent = parent_mgr.create_session()
    parent_mgr.bind_terminal("t1", core_id="core-xyz", default_agent="lead")
    target = resolve_hc_parent_session(request)
    assert target is not None
    assert target.parent_session_id == parent.session_id
    assert target.parent_agent_name == "lead"  # no saved parent turn yet
    assert target.hc_terminal_id == "t2"
    assert target.hc_name == "worker"

    # Remote parent ("desktop/t1") falls back to None
    monkeypatch.setattr(
        "fast_agent.cli.runtime.hc_recovery.read_hc_self_info",
        lambda: HcSelfInfo(terminal_id="t2", parent="desktop/t1", name="worker"),
    )
    assert resolve_hc_parent_session(request) is None

    # Stale pointer (parent released its lease) falls back to None
    monkeypatch.setattr(
        "fast_agent.cli.runtime.hc_recovery.read_hc_self_info",
        lambda: HcSelfInfo(terminal_id="t2", parent="t1", name="worker"),
    )
    parent_mgr.close()
    assert resolve_hc_parent_session(request) is None


@pytest.mark.parametrize(
    ("version", "session_id", "nested", "import_args"),
    [
        (None, "same", False, "same --start"),
        (8, "--start", False, "--start -- --start"),
        (8, "same", True, None),
    ],
)
def test_hc_worker_rejects_legacy_parent_pointer_without_touching_session(
    worker_request: AgentRunRequest,
    tmp_path: Path,
    version: int | None,
    session_id: str,
    nested: bool,
    import_args: str | None,
) -> None:
    home = tmp_path / ".fast-agent"
    legacy = write_legacy_session(home, tmp_path, session_id)
    if nested:
        destination = home / "sessions" / "other" / "children" / session_id
        destination.parent.mkdir(parents=True)
        legacy = legacy.rename(destination)
    manifest = legacy / "session.json"
    original = manifest.read_bytes()
    path = terminal_pointer_path("core-xyz", "t1")
    assert path
    payload = {
        "core_id": "core-xyz",
        "terminal_id": "t1",
        "home_dir": str(home),
        "session_id": session_id,
        "session_dir": str(legacy),
        "agent_name": "lead",
    }
    if version is not None:
        payload["format_version"] = version
    from fast_agent.session.atomic_io import atomic_write_json

    atomic_write_json(path, payload, indent=2, mode=0o600)
    before = path.read_bytes()
    with pytest.raises(LegacyHcTerminalBinding, match="Start a v9 parent") as rejection:
        resolve_hc_parent_session(worker_request)
    message = str(rejection.value)
    if import_args is None:
        # A nested legacy ID is not a selector for a top-level import.
        assert "session journal import" not in message
    else:
        assert f"fast-agent session journal import {import_args}" in message
    assert read_terminal_pointer("core-xyz", "t1") is None
    assert path.read_bytes() == before
    assert manifest.read_bytes() == original
    assert not (home / "sessions-v9").exists()


@pytest.mark.parametrize("session_id", ["../victim", "parent;unexpected", "parent\x1b[31m"])
def test_hc_worker_ignores_unsafe_legacy_pointer(
    worker_request: AgentRunRequest, tmp_path: Path, session_id: str
) -> None:
    from fast_agent.session.atomic_io import atomic_write_json

    home = tmp_path / ".fast-agent"
    path = terminal_pointer_path("core-xyz", "t1")
    assert path is not None
    atomic_write_json(
        path,
        {
            "core_id": "core-xyz",
            "terminal_id": "t1",
            "home_dir": str(home),
            "session_id": session_id,
            "session_dir": str(home / "sessions" / session_id),
        },
        mode=0o600,
    )
    assert resolve_hc_parent_session(worker_request) is None


@pytest.mark.asyncio
async def test_hc_worker_uses_v9_parent_and_nested_child_not_legacy_decoy(
    worker_request: AgentRunRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fast_agent.cli.runtime.harness_startup import initial_harness_session_id

    home = tmp_path / ".fast-agent"
    legacy = write_legacy_session(home, tmp_path, "same")
    before = (legacy / "session.json").read_bytes()
    manager = SessionManager(home_override=home)
    try:
        parent = manager.create_session_with_id("same")
        manager.bind_terminal("t1", core_id="core-xyz", default_agent="lead")
        target = resolve_hc_parent_session(worker_request)
        assert target and target.parent_session_dir == parent.directory
        child_id = initial_harness_session_id(worker_request, hc_parent=target)
        child = await FileHarnessSessionPersistence(home, target).create_or_load(
            child_id, Mock(agents={}), "worker"
        )
        assert isinstance(child, Session)
        try:
            # A preallocated harness ID must also be usable in a journal receipt.
            receipt = ChildAttempt(session_id=child.session_id, attempt="worker-call")
            assert child.directory == parent.directory / "children" / receipt.session_id
            assert child.journal.view.instance
            assert not (legacy / "children").exists()
            assert (legacy / "session.json").read_bytes() == before
            child.manager.bind_terminal("t2", core_id="core-xyz", default_agent="worker")
            monkeypatch.setattr(
                "fast_agent.cli.runtime.hc_recovery.read_hc_self_info",
                lambda: HcSelfInfo(terminal_id="t3", parent="t2"),
            )
            grandparent = resolve_hc_parent_session(worker_request)
            assert grandparent and grandparent.parent_session_dir == child.directory
        finally:
            child.manager.close()
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_hc_journal_refuses_unsafe_or_superseded_parent(
    worker_request: AgentRunRequest,
) -> None:
    manager = SessionManager(home_override=worker_request.home)
    try:
        parent = manager.create_session_with_id("parent")
        manager.bind_terminal("t1", core_id="core-xyz")
        target = resolve_hc_parent_session(worker_request)
        assert target and target.instance and target.owner_digest
        path = terminal_pointer_path("core-xyz", "t1")
        assert path
        saved = json.loads(path.read_bytes())
        alias = parent.directory / "children"
        alias.mkdir(exist_ok=True)
        if sys.platform == "win32":
            subprocess.run(
                ["cmd.exe", "/d", "/c", "mklink", "/j", "parent", str(parent.directory)],
                cwd=alias,
                check=True,
            )
        else:
            (alias / "parent").symlink_to(parent.directory)
        for change in (
            {"instance": "0" * 32},
            {"owner_digest": "0" * 64},
            {"format_version": 8},
            {"home_dir": str(manager.home_dir.parent)},
            {"session_dir": str(alias / "parent")},
        ):
            path.write_text(json.dumps({**saved, **change}))
            assert resolve_hc_parent_session(worker_request) is None
        if sys.platform == "win32":
            (alias / "parent").rmdir()
        else:
            (alias / "parent").unlink()
        path.write_text(json.dumps(saved))
        manager.close()

        # New lease, same store, instance, terminal, attachment and ID.
        assert manager.load_session("parent")
        manager.bind_terminal("t1", core_id="core-xyz")
        remove_terminal_pointer(
            "core-xyz",
            "t1",
            expected_session_id="parent",
            expected_instance=target.instance,
            expected_owner_digest=target.owner_digest,
        )
        assert resolve_hc_parent_session(worker_request)
        with pytest.raises(AgentConfigError, match="Cannot attach hc worker"):
            await FileHarnessSessionPersistence(worker_request.home, target).create_or_load(
                "worker", Mock(agents={}), "worker"
            )
        assert not (manager.base_dir / "worker").exists()
        assert not (alias / "worker").exists()
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_hc_resume_uses_selected_journal_not_stray_history(
    worker_request: AgentRunRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.cli.runtime.harness_startup import initial_harness_session_id
    from fast_agent.integrations import herdr_session

    published: list[tuple[str | None, str | None]] = []
    monkeypatch.setattr(herdr_session, "program_resume_configured", lambda: True)
    monkeypatch.setattr(herdr_session, "session_reporting_enabled", lambda: False)
    monkeypatch.setattr(
        herdr_session,
        "report_program_resume_session",
        lambda sid, *, session_instance: published.append((sid, session_instance)),
    )
    manager = SessionManager(home_override=worker_request.home)
    try:
        parent = manager.create_session()
        manager.bind_terminal("t1", core_id="core-xyz")
        await parent.save_history(cast("AgentProtocol", _StubAgent("lead")))
        herdr_session.report_session(parent)
        assert parent.journal is not None
        assert published == [(parent.session_id, parent.journal.view.instance)]
        decoy = manager.create_session()
        (decoy.directory / "history_agent.json").write_text(
            '{"messages":[{"role":"assistant","content":[{"type":"text","text":"bad"}]}]}'
        )
    finally:
        manager.close()
    worker_request.resume = "latest"
    assert initial_harness_session_id(worker_request) == parent.session_id


@pytest.mark.asyncio
async def test_hc_usage_and_cost_rollup_excludes_in_process_subagents_and_sums_multi_agent_workers(
    tmp_path: Path,
) -> None:
    home_dir = tmp_path / ".fast-agent"
    parent_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    parent = parent_mgr.create_session()

    # In-process subagent child (MUST NOT be double-counted by hc rollup!)
    in_proc = parent_mgr.create_child_session(
        parent,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="main",
            tool_name="subagent",
        ),
        alias_slug="local_sub",
    )
    await in_proc.save_history(
        cast("AgentProtocol", _StubAgent("sub", input_tokens=999, output_tokens=999, cost_usd=9.99))
    )

    # Multi-agent hc child worker
    child_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    hc_child = child_mgr.create_hc_child_session(
        parent.directory,
        parent.session_id,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="main",
            tool_name="hc",
            hc_terminal_id="t2",
            hc_name="worker-a",
        ),
        alias_slug="worker_a",
    )
    a1 = _StubAgent(
        "router",
        model="model-a",
        input_tokens=100,
        output_tokens=25,
        cache_read_tokens=40,
        tool_calls=1,
        cost_usd=0.01,
    )
    a2 = _StubAgent(
        "specialist",
        model="model-b",
        input_tokens=200,
        output_tokens=75,
        cache_read_tokens=60,
        tool_calls=2,
        cost_usd=0.03,
    )
    await hc_child.save_history(
        cast("AgentProtocol", a1),
        agent_registry={
            "router": cast("AgentProtocol", a1),
            "specialist": cast("AgentProtocol", a2),
        },
    )
    child_mgr.close()

    rollups = collect_hc_child_usage_rollups(parent_mgr)
    assert len(rollups) == 1
    rollup = rollups[0]
    assert rollup.parent_agent_name == "main"
    assert rollup.child_count == 1
    assert rollup.input_tokens == 300
    assert rollup.output_tokens == 100
    assert rollup.cache_read_tokens == 100
    assert rollup.tool_calls == 3
    assert rollup.model == "multiple"
    assert rollup.cost_usd == pytest.approx(0.04)

    # Render combined markdown table with parent + hc child + cost column
    parent_agent = _StubAgent(
        "main",
        model="model-main",
        input_tokens=500,
        output_tokens=100,
        cache_read_tokens=250,
        tool_calls=2,
        cost_usd=0.06,
    )
    markdown = format_usage_markdown(
        {"main": parent_agent},
        extra_rows=usage_rows_from_hc_rollups(rollups),
    )
    assert "| Cost |" in markdown
    assert "main › hc" in markdown
    assert "$0.04" in markdown
    assert "$0.10" in markdown  # TOTAL = $0.06 + $0.04
    assert "999" not in markdown  # in-process subagent NOT double-counted
    parent_mgr.close()


def test_v7_snapshot_migrates_to_v8() -> None:
    payload = {
        "schema_version": 7,
        "session_id": "2604141705-AbCd12",
        "created_at": "2026-04-14T17:05:00",
        "last_activity": "2026-04-14T17:09:00",
        "continuation": {"active_agent": "main", "agents": {}},
    }
    snapshot = load_session_snapshot(payload)
    assert snapshot.schema_version == 8  # decoded legacy input, not the runtime schema


@pytest.mark.asyncio
async def test_hc_child_creation_does_not_contend_with_parent_checkpoint_and_rechecks_liveness(
    tmp_path: Path,
) -> None:
    home_dir = tmp_path / ".fast-agent"
    parent_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    parent = parent_mgr.create_session()
    parent_mgr.bind_terminal("t1", core_id="core-1")

    child_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    # Must succeed even while parent is mid-checkpoint (no parent checkpoint lock taken!)
    with parent_mgr._locks.checkpoint(parent.directory, session_id=parent.session_id):
        child = child_mgr.create_hc_child_session(
            parent.directory,
            parent.session_id,
            SessionChildLinkSnapshot(
                parent_session_id=parent.session_id,
                parent_agent_name="main",
                tool_name="hc",
                hc_terminal_id="t2",
                hc_name="worker",
            ),
            alias_slug="worker",
            expected_parent_terminal_id="t1",
            expected_core_id="core-1",
        )
    assert child.directory.parent == parent.directory / "children"

    # Once parent closes its terminal binding, a late child publication MUST be rejected
    parent_mgr.close_terminal_binding_cleanly()
    parent_mgr.close()
    late_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    with pytest.raises(ValueError, match="no longer"):
        late_mgr.create_hc_child_session(
            parent.directory,
            parent.session_id,
            SessionChildLinkSnapshot(
                parent_session_id=parent.session_id,
                parent_agent_name="main",
                tool_name="hc",
                hc_terminal_id="t3",
                hc_name="late",
            ),
            alias_slug="late",
            expected_parent_terminal_id="t1",
            expected_core_id="core-1",
        )
    child_mgr.close()
    late_mgr.close()


@pytest.mark.asyncio
async def test_hc_child_fork_is_resumable_and_displaced_child_is_finalized(tmp_path: Path) -> None:
    home_dir = tmp_path / ".fast-agent"
    parent_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    parent = parent_mgr.create_session()

    child_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    child = child_mgr.create_hc_child_session(
        parent.directory,
        parent.session_id,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="main",
            tool_name="hc",
            hc_terminal_id="t2",
            hc_name="forker",
        ),
        alias_slug="forker",
    )
    await child.save_history(cast("AgentProtocol", _StubAgent("worker")))

    forked = child_mgr.fork_current_session()
    assert forked is not None
    forked_snapshot = forked.load_snapshot_unlocked()
    assert forked_snapshot.execution.resumable is True
    assert forked_snapshot.execution.child_link is None

    # Displaced child was finalized to completed (not left as interrupted)
    run = subagent_run_from_session(parent, parent_mgr.list_child_sessions(parent)[0])
    assert run is not None
    assert run.status == "completed"

    child_mgr.close()
    parent_mgr.close()


@pytest.mark.asyncio
async def test_hc_usage_rollup_marks_partial_sibling_dimensions_incomplete(tmp_path: Path) -> None:
    home_dir = tmp_path / ".fast-agent"
    parent_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    parent = parent_mgr.create_session()

    # Sibling 1: fully measured with cost
    c1_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    c1 = c1_mgr.create_hc_child_session(
        parent.directory,
        parent.session_id,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="main",
            tool_name="hc",
            hc_terminal_id="t2",
            hc_name="measured",
        ),
        alias_slug="measured",
    )
    await c1.save_history(
        cast(
            "AgentProtocol",
            _StubAgent("w1", input_tokens=100, output_tokens=20, tool_calls=1, cost_usd=0.05),
        )
    )
    c1_mgr.close()

    # Sibling 2: partial usage (no prompt_tokens, no cost_usd, but 2 tool calls)
    c2_mgr = SessionManager(cwd=tmp_path, home_override=home_dir, respect_env_override=False)
    c2 = c2_mgr.create_hc_child_session(
        parent.directory,
        parent.session_id,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="main",
            tool_name="hc",
            hc_terminal_id="t3",
            hc_name="partial",
        ),
        alias_slug="partial",
    )
    partial_agent = _StubAgent("w2", input_tokens=0, output_tokens=0, cost_usd=None)
    partial_agent.usage_accumulator.add_turn(
        TurnUsage(
            provider=Provider.RESPONSES,
            usage_schema=UsageSchema.OPENAI_RESPONSES,
            model="partial-model",
            prompt=PromptTokenUsage(total=None),
            completion=CompletionTokenUsage(total=30),
            tool_calls=2,
            cost_usd=None,
        )
    )
    await c2.save_history(cast("AgentProtocol", partial_agent))
    c2_mgr.close()

    rollups = collect_hc_child_usage_rollups(parent_mgr)
    assert len(rollups) == 1
    rollup = rollups[0]
    assert rollup.child_count == 2
    assert rollup.input_tokens is None
    assert rollup.output_tokens == 50
    assert rollup.tool_calls == 3
    assert rollup.cost_usd is None
    parent_mgr.close()


@pytest.mark.asyncio
async def test_collect_hc_child_user_turn_usage_reads_persisted_attempts_and_survives_resume(
    tmp_path: Path,
) -> None:
    from fast_agent.constants import FAST_AGENT_SYNTHETIC_FINAL_CHANNEL, FAST_AGENT_USAGE
    from fast_agent.llm.usage_tracking import UsageReport, UserTurnUsage
    from fast_agent.session.subagent_runs import (
        collect_hc_child_user_turn_usage,
        with_hc_child_user_turn_usage,
    )

    parent_mgr = SessionManager(cwd=tmp_path)
    parent = parent_mgr.create_session(name="parent")
    parent_mgr.bind_terminal("t1", core_id="c1")

    def response(model: str, prompt: int, output: int, *, synthetic: bool = False):
        report = UsageReport(
            provider_attempts=[
                TurnUsage(
                    provider=Provider.RESPONSES,
                    usage_schema=UsageSchema.OPENAI_RESPONSES,
                    model=model,
                    prompt=PromptTokenUsage(total=prompt, cache_read=prompt // 2),
                    completion=CompletionTokenUsage(total=output),
                    tool_calls=1,
                )
            ]
        )
        channels = {FAST_AGENT_USAGE: [TextContent(type="text", text=report.model_dump_json())]}
        if synthetic:
            channels[FAST_AGENT_SYNTHETIC_FINAL_CHANNEL] = [
                TextContent(type="text", text="tool_result_passthrough")
            ]
        return PromptMessageExtended(
            role="assistant", content=[TextContent(type="text", text="step")], channels=channels
        )

    # An in-process subagent's spend must not enter an hc worker ledger.
    sub_child = parent_mgr.create_child_session(
        parent,
        SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="main",
            tool_name="subagent",
        ),
        alias_slug="inproc",
    )
    await sub_child.save_history(
        cast("AgentProtocol", _StubAgent("sub", input_tokens=999, output_tokens=99))
    )

    for index, model, prompt, output in ((1, "model-a", 100, 20), (2, "model-b", 200, 40)):
        worker = SessionManager(cwd=tmp_path)
        name = f"worker-{index}"
        try:
            child = worker.create_hc_child_session(
                parent.directory,
                parent.session_id,
                SessionChildLinkSnapshot(
                    parent_session_id=parent.session_id,
                    parent_agent_name="main",
                    tool_name="hc",
                    hc_terminal_id=f"t{index + 1}",
                    hc_name=name,
                ),
                alias_slug=name,
            )
            # Direct saves can recover attempt reports from journal messages.
            agent = _StubAgent(name, input_tokens=0, output_tokens=0)
            agent.message_history[1:] = [response(model, prompt, output)]
            if index == 1:
                agent.message_history.append(response(model, 500, 50, synthetic=True))
            await child.save_history(cast("AgentProtocol", agent))
        finally:
            worker.close()
    parent_mgr.close()

    # Simulate resuming the parent session in a brand-new SessionManager.
    resumed_mgr = SessionManager(cwd=tmp_path)
    resumed_parent = resumed_mgr.read_session(parent.session_id)
    assert resumed_parent is not None

    hc_turn = collect_hc_child_user_turn_usage(resumed_mgr, parent=resumed_parent)
    assert hc_turn is not None
    assert hc_turn.agent_name == "hc"
    assert [ledger.label for ledger in hc_turn.ledgers] == ["hc:worker-1", "hc:worker-2"]
    assert [attempt.model for attempt in hc_turn.attempts] == ["model-a", "model-b"]
    assert sum(attempt.prompt.total or 0 for attempt in hc_turn.attempts) == 300
    assert sum(attempt.completion.total or 0 for attempt in hc_turn.attempts) == 60

    parent_turn = UserTurnUsage(agent_name="main", attempts=())
    combined = with_hc_child_user_turn_usage((parent_turn,), resumed_mgr, parent=resumed_parent)
    assert len(combined) == 2
    assert combined[0] is parent_turn
    assert combined[1] == hc_turn
    resumed_mgr.close()


@pytest.mark.asyncio
async def test_terminal_binding_close_waits_for_in_flight_history_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    session = manager.create_session()
    manager.bind_terminal("t1", core_id="core-1")

    import threading

    from fast_agent.session.journal.managed import Save

    release_save = threading.Event()
    save_started = threading.Event()
    real_commit = Save.commit

    def slow_commit(*args, **kwargs):
        save_started.set()
        assert release_save.wait(timeout=5.0)
        return real_commit(*args, **kwargs)

    monkeypatch.setattr(Save, "commit", slow_commit)
    save = asyncio.create_task(session.save_history(cast("AgentProtocol", _StubAgent("main"))))
    assert await asyncio.to_thread(save_started.wait, 5.0)

    close = asyncio.create_task(manager.close_terminal_binding_after_saves())
    await asyncio.sleep(0)
    assert not close.done()  # exit waits instead of failing with a busy checkpoint

    release_save.set()
    await save
    await close
    attachment = session.load_snapshot_unlocked().execution.terminal_attachment
    assert attachment is not None and attachment.active is False
    manager.close()
