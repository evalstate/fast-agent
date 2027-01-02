"""Clean v2 unit test suite for SessionManager, Session, StoredSession, HandleState & _SaveGate."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import threading
from datetime import timezone
from typing import TYPE_CHECKING, Any, cast

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.core.exit_status import ExitStatus, exit_status
from fast_agent.mcp.prompt import Prompt
from fast_agent.session import (
    HandleState,
    Session,
    SessionBusyError,
    SessionChildLinkSnapshot,
    SessionClosedError,
    SessionManager,
    StoredSession,
    apply_session_window,
    format_session_entries,
    format_session_reference,
    is_session_pinned,
    subagent_run_from_session,
    summarize_session_histories,
)
from fast_agent.session.inspection import inspect_session
from fast_agent.session.journal import storage
from fast_agent.session.journal.catalog import Pinned
from fast_agent.session.journal.sandbox import validated_value
from fast_agent.session.trajectory import TrajectoryRecord, new_trajectory_id

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.types import PromptMessageExtended


class _StubAgent:
    def __init__(
        self, name: str = "main", messages: list[PromptMessageExtended] | None = None
    ) -> None:
        self.name = name
        self.config = AgentConfig(name=name, model="stub-model")
        self.message_history: list[PromptMessageExtended] = list(messages or [])
        self.llm: Any = None
        self.usage_accumulator: Any = None
        self.instruction: str | None = None
        self.shell_runtime_enabled: bool = False
        self.aggregator: Any = None
        self.ptc_store: Any = None

    def clear(self, *, clear_prompts: bool = False) -> None:
        del clear_prompts
        self.message_history.clear()

    def load_message_history(self, messages: list[PromptMessageExtended]) -> None:
        self.message_history = list(messages)

    def set_instruction(self, instruction: str) -> None:
        self.instruction = instruction


def _make_manager(
    tmp_path: Path,
    *,
    retain_multiple: bool = False,
) -> SessionManager:
    return SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
        retain_multiple=retain_multiple,
    )


@pytest.mark.asyncio
async def test_create_read_load_and_handle_lifecycle(tmp_path: Path) -> None:
    mgr1 = _make_manager(tmp_path, retain_multiple=True)
    mgr2 = _make_manager(tmp_path, retain_multiple=True)
    try:
        session = mgr1.create_session(name="Initial Title")
        assert isinstance(session, Session)
        assert session.state is HandleState.OPEN
        assert session.snapshot.metadata.title == "Initial Title"
        assert session.snapshot.created_at.tzinfo == timezone.utc
        assert mgr1.owns_session(session)
        assert mgr1.get_owned_session(session.session_id) is session
        assert mgr2.owned_elsewhere(session.session_id)

        # Unowned read returns immutable StoredSession without taking a lease.
        stored = mgr2.read_session(session.session_id)
        assert isinstance(stored, StoredSession)
        assert dataclasses.is_dataclass(stored)
        assert stored.session_id == session.session_id
        assert stored.snapshot.display_title == "Initial Title"

        # Another manager cannot load while mgr1 owns it.
        with pytest.raises(SessionBusyError):
            mgr2.load_session(session.session_id)

        await session.close_cleanly()
        assert session.state is HandleState.CLOSED
        assert not mgr1.owns_session(session.session_id)
        assert not mgr2.owned_elsewhere(session.session_id)

        # Closed handle rejects writes silently (save_history) or with SessionClosedError.
        agent = _StubAgent(messages=[Prompt.user("after close")])
        assert await session.save_history(cast("AgentProtocol", agent)) is None
        with pytest.raises(SessionClosedError):
            session.patch_snapshot(lambda snap: setattr(snap.metadata, "title", "nope"))
        with pytest.raises(SessionClosedError):
            await session.save_trajectory_record(
                TrajectoryRecord(
                    trajectory_id=new_trajectory_id(),
                    session_id=session.session_id,
                    parent_agent_name="parent",
                    agent_name="child",
                    template_agent_name=None,
                    tool_name="agent__child",
                    parent_tool_call_id="call_1",
                    use_history=False,
                    started_at="2026-12-11T12:00:00Z",
                    completed_at="2026-12-11T12:00:01Z",
                    tool_input_schema=None,
                    tool_arguments=None,
                    effective_tool_arguments=None,
                    rendered_child_input=None,
                    messages=[Prompt.user("hi")],
                )
            )

        # After clean close, mgr2 can acquire the lease.
        loaded = mgr2.load_session(session.session_id)
        assert loaded is not None
        assert loaded.state is HandleState.OPEN
        await loaded.close_cleanly()
    finally:
        mgr1.close()
        mgr2.close()


@pytest.mark.asyncio
async def test_patch_snapshot_and_patch_unowned(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path, retain_multiple=True)
    try:
        session = mgr.create_session()
        sid = session.session_id

        session.set_title("My Title")
        session.set_pinned(True)
        session.set_last_user_prompt("What is 2+2?")
        session.persist_receipt_watermark({"child-a": 4})

        assert session.snapshot.metadata.title == "My Title"
        assert is_session_pinned(session) is True
        assert session.snapshot.metadata.last_user_prompt == "What is 2+2?"
        assert session.snapshot.analysis.receipt_watermark == {"child-a": 4}

        await session.close_cleanly()

        # patch_unowned mutates closed session atomically without creating a retained Session.
        updated = mgr.patch_unowned(
            sid,
            lambda snap: setattr(snap.metadata, "title", "Unowned Patch Title"),
        )
        assert updated is not None
        assert updated.metadata.title == "Unowned Patch Title"
        assert not mgr.owns_session(sid)

        stored = mgr.read_session(sid)
        assert stored is not None
        assert stored.snapshot.metadata.title == "Unowned Patch Title"
        assert format_session_reference(stored).endswith("Unowned Patch Title")
    finally:
        mgr.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("protect_pinned", [True, False])
async def test_delete_session_checks_pin_under_lease_when_opted_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protect_pinned: bool
) -> None:
    writer = _make_manager(tmp_path)
    deleter = _make_manager(tmp_path)
    try:
        session = writer.create_session(metadata={"title": "Pin before deletion"})
        sid, session_dir = session.session_id, session.directory
        await session.close_cleanly()
        stored = deleter.read_session(sid)
        assert stored is not None and not is_session_pinned(stored)

        acquire_owner = deleter._locks.acquire_owner

        def pin_before_acquiring_owner(*args: Any, **kwargs: Any) -> Any:
            snapshot = writer.patch_unowned(
                sid, lambda snap: setattr(snap.metadata, "pinned", True)
            )
            assert snapshot is not None and is_session_pinned(snapshot)
            return acquire_owner(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(deleter._locks, "acquire_owner", pin_before_acquiring_owner)
            if protect_pinned:
                result = deleter.delete_session_result(sid, protect_pinned=True)
            else:
                result = deleter.delete_session_result(sid)

        if not protect_pinned:
            assert result.deleted and not session_dir.exists()
            return

        assert result.status == "pinned" and not result.deleted
        stored = writer.read_session(sid)
        assert stored is not None and is_session_pinned(stored)
        assert writer.patch_unowned(sid, lambda snap: setattr(snap.metadata, "pinned", False))
        assert deleter.delete_session_result(sid, protect_pinned=True).deleted
        assert not session_dir.exists()
    finally:
        writer.close()
        deleter.close()


@pytest.mark.asyncio
async def test_list_sessions_window_summarize_and_prune_empty(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path, retain_multiple=True)
    try:
        s1 = mgr.create_session()
        s1.set_pinned(True)
        s1.set_title("Pinned Old")
        await s1.save_history(
            cast(
                "AgentProtocol", _StubAgent("main", [Prompt.user("hello"), Prompt.assistant("hi")])
            )
        )

        s2 = mgr.create_session()
        await s2.save_history(
            cast(
                "AgentProtocol", _StubAgent("main", [Prompt.user("second"), Prompt.assistant("ok")])
            )
        )

        s3 = mgr.create_session()  # empty startup session
        s4 = mgr.create_session()
        await s4.save_history(
            cast(
                "AgentProtocol", _StubAgent("main", [Prompt.user("fourth"), Prompt.assistant("ok")])
            )
        )

        # Close s1, s2, s3 so s3 can be pruned; keep s4 as current.
        await s1.close_cleanly()
        await s2.close_cleanly()
        await s3.close_cleanly()

        all_sessions = mgr.list_sessions(include_empty=True)
        assert all(isinstance(item, StoredSession) for item in all_sessions)
        assert len(all_sessions) == 4

        non_empty = mgr.list_sessions(include_empty=False)
        assert {item.session_id for item in non_empty} == {
            s1.session_id,
            s2.session_id,
            s4.session_id,
        }

        windowed = apply_session_window(non_empty, limit=1)
        # Newest 1 plus pinned overflow s1.
        assert [item.session_id for item in windowed] == [s4.session_id, s1.session_id]

        summary = summarize_session_histories(non_empty[0])
        assert summary == {"main": 2}

        lines = format_session_entries(non_empty, s4.session_id, mode="compact")
        assert len(lines) == 3

        prune = mgr.prune_empty_sessions_result()
        assert prune.removed == 1
        assert mgr.read_session(s3.session_id) is None
    finally:
        mgr.close()


@pytest.mark.asyncio
async def test_fork_live_session_from_another_manager(tmp_path: Path) -> None:
    mgr1 = _make_manager(tmp_path, retain_multiple=True)
    mgr2 = _make_manager(tmp_path, retain_multiple=True)
    try:
        source = mgr1.create_session(name="Source")
        await source.save_history(
            cast(
                "AgentProtocol",
                _StubAgent("main", [Prompt.user("turn 1"), Prompt.assistant("ans 1")]),
            )
        )
        source.persist_receipt_watermark({"hc-1": 2})

        # mgr2 forks source while mgr1 still holds source's owner.lock!
        forked = mgr2.fork_session(source.session_id, title="Forked Copy")
        assert forked is not None
        assert forked.session_id != source.session_id
        assert forked.state is HandleState.OPEN
        assert forked.snapshot.metadata.title == "Forked Copy"
        assert forked.snapshot.continuation.lineage.forked_from == source.session_id
        assert forked.snapshot.analysis.receipt_watermark == {}
        assert summarize_session_histories(forked) == {"main": 2}
    finally:
        mgr1.close()
        mgr2.close()


@pytest.mark.asyncio
async def test_child_and_hc_sessions_and_terminal_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    parent_mgr = _make_manager(tmp_path, retain_multiple=True)
    child_mgr = _make_manager(tmp_path, retain_multiple=True)
    try:
        parent = parent_mgr.create_session(name="Parent")
        parent_mgr.bind_terminal("term-p", core_id="core-1")
        await parent.save_history(
            cast(
                "AgentProtocol", _StubAgent("main", [Prompt.user("start"), Prompt.assistant("go")])
            )
        )

        child = child_mgr.create_hc_child_session(
            parent.directory,
            parent.session_id,
            SessionChildLinkSnapshot(
                parent_session_id=parent.session_id,
                parent_agent_name="main",
                tool_name="hc",
                hc_terminal_id="term-c",
                hc_name="worker-1",
            ),
            alias_slug="worker",
            expected_parent_terminal_id="term-p",
            expected_core_id="core-1",
        )
        assert child.state is HandleState.OPEN

        children = parent_mgr.list_child_sessions(parent)
        assert len(children) == 1
        assert isinstance(children[0], StoredSession)

        run = subagent_run_from_session(parent, children[0])
        assert run is not None
        assert run.status == "running"
        assert run.hc_name == "worker-1"

        # Parent cannot be deleted while hc child is owned.
        assert parent_mgr.delete_owned_session(parent) is False

        await child.close_cleanly()
        children_after = parent_mgr.list_child_sessions(parent)
        run_after = subagent_run_from_session(parent, children_after[0])
        assert run_after is not None
        assert run_after.status == "interrupted"

        # Abort parent (simulating crash without clean close): terminal recovery finds it.
        parent.abort()
        recovered = child_mgr.find_interrupted_terminal_session("term-p", core_id="core-1")
        assert isinstance(recovered, StoredSession)
        assert recovered.session_id == parent.session_id

        child_mgr.retire_terminal_binding(parent.session_id, "term-p", core_id="core-1")
        assert child_mgr.find_interrupted_terminal_session("term-p", core_id="core-1") is None
    finally:
        child_mgr.close()
        parent_mgr.close()


def test_read_and_load_corrupt_session_json_fail_closed(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    try:
        session = mgr.create_session()
        sid = session.session_id
        session_dir = session.directory
        session.abort()

        (session_dir / "session.json").write_text("{broken json", encoding="utf-8")

        with pytest.raises((ValueError, json.JSONDecodeError)):
            mgr.read_session(sid)
        with pytest.raises((ValueError, json.JSONDecodeError)):
            mgr.load_session(sid)
        assert not mgr.owns_session(sid)
    finally:
        mgr.close()


def test_path_traversal_rejected(tmp_path: Path) -> None:
    mgr = _make_manager(tmp_path)
    try:
        assert mgr.read_session("../outside") is None
        assert mgr.load_session("../outside") is None
        assert mgr.patch_unowned("../outside", lambda snap: None) is None
        assert mgr.delete_session_result("../outside").status == "invalid"
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# WP-1 Stage-2 Review Regression Tests (Fixes 1..9)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancelled_save_joins_journal_staging_and_leaves_no_temporary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _make_manager(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    try:
        session = manager.create_session()
        agent = _StubAgent("dev", [Prompt.user("hello cancel")])
        stage = storage._stage_commit

        def pause(staging: Path, payloads: list[bytes]) -> list[Path]:
            paths = stage(staging, payloads)
            entered.set()
            assert release.wait(timeout=5)
            return paths

        monkeypatch.setattr(storage, "_stage_commit", pause)
        save = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            save.cancel()
            await asyncio.sleep(0)
            assert not save.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await save
        assert not list(manager.base_dir.rglob(".stage-*"))
        assert inspect_session(session.directory).messages("dev") == agent.message_history
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_trajectory_write_fenced_against_delete_and_closed_handle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 2 (INV-2, INV-3): Trajectory writes are gated by admitted-ops & commit_lock."""
    import fast_agent.session.trajectory as traj_mod

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    mgr = _make_manager(tmp_path)
    probe = _make_manager(tmp_path)
    try:
        session = mgr.create_session()
        sid = session.session_id
        session_dir = session.directory

        def _make_record() -> TrajectoryRecord:
            return TrajectoryRecord(
                trajectory_id=new_trajectory_id(),
                session_id=sid,
                parent_agent_name=None,
                agent_name="stateless",
                template_agent_name=None,
                tool_name=None,
                parent_tool_call_id=None,
                use_history=False,
                started_at="2026-12-11T00:00:00Z",
                completed_at="2026-12-11T00:00:01Z",
                tool_input_schema=None,
                tool_arguments=None,
                effective_tool_arguments=None,
                rendered_child_input=None,
                messages=[Prompt.user("traj")],
            )

        # Pause worker thread inside trajectory atomic_write_bytes
        entered = threading.Event()
        release = threading.Event()
        real_write = traj_mod.atomic_write_bytes

        def _paused_traj_write(path: Path, data: bytes, **kwargs: Any) -> None:
            entered.set()
            assert release.wait(timeout=5.0)
            real_write(path, data, **kwargs)

        monkeypatch.setattr(traj_mod, "atomic_write_bytes", _paused_traj_write)

        traj_task = asyncio.create_task(session.save_trajectory_record(_make_record()))
        assert await asyncio.to_thread(entered.wait, 5.0)
        assert entered.is_set()

        # abort() must NOT release owner.lock while trajectory worker is in flight
        abort_done = threading.Event()

        def _call_abort() -> None:
            session.abort()
            abort_done.set()

        abort_thread = threading.Thread(target=_call_abort)
        abort_thread.start()
        await asyncio.sleep(0.03)
        assert probe.is_session_owned(sid) is True

        release.set()
        written_path = await traj_task
        assert written_path.is_file()
        abort_thread.join(timeout=5.0)
        assert abort_done.is_set()
        assert session.state is HandleState.CLOSED
        assert probe.is_session_owned(sid) is False

        # Closed handle rejects trajectory writes
        monkeypatch.setattr(traj_mod, "atomic_write_bytes", real_write)
        with pytest.raises(SessionClosedError):
            await session.save_trajectory_record(_make_record())

        # Deleted session rejects trajectory writes and never resurrects directory
        s2 = mgr.create_session()
        s2_dir = s2.directory
        assert s2.delete() is True
        assert not s2_dir.exists()
        with pytest.raises(SessionClosedError):
            await s2.save_trajectory_record(_make_record())
        assert not s2_dir.exists()
        assert session_dir.exists()
    finally:
        probe.close()
        mgr.close()


def test_create_child_session_rejects_closed_or_foreign_parent(tmp_path: Path) -> None:
    """Fix 2 (INV-2): create_child_session removes acquire_owner and rejects closed/foreign parents."""
    assert "acquire_owner" not in inspect.signature(SessionManager.create_child_session).parameters

    mgr = _make_manager(tmp_path)
    other_mgr = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".foreign-home",
        respect_env_override=False,
    )
    try:
        parent = mgr.create_session()
        foreign_parent = other_mgr.create_session()

        with pytest.raises(ValueError, match="not owned by this SessionManager"):
            mgr.create_child_session(
                foreign_parent,
                SessionChildLinkSnapshot(
                    parent_session_id=foreign_parent.session_id,
                    parent_agent_name="main",
                    tool_name="subagent",
                ),
            )

        parent.abort()
        assert parent.state is HandleState.CLOSED
        with pytest.raises(SessionClosedError):
            mgr.create_child_session(
                parent,
                SessionChildLinkSnapshot(
                    parent_session_id=parent.session_id,
                    parent_agent_name="main",
                    tool_name="subagent",
                ),
            )
    finally:
        other_mgr.close()
        mgr.close()


@pytest.mark.asyncio
async def test_close_cleanly_aborted_wait_cancelled_drain_and_manager_close_retain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 3 (INV-2, INV-3): Shared finalization barrier, aborted wait, and busy manager.close()."""
    from fast_agent.session import session_manager as sm_mod

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    mgr = _make_manager(tmp_path, retain_multiple=True)
    probe = _make_manager(tmp_path)
    capture = sm_mod.capture_git_snapshot_for_cwd
    try:
        # Part A: close_cleanly() on ABORTED busy handle waits for writer before releasing lease
        entered_a = threading.Event()
        release_a = threading.Event()

        def _pause_a(*args: Any, **kwargs: Any) -> Any:
            entered_a.set()
            assert release_a.wait(timeout=5.0)
            return capture(*args, **kwargs)

        monkeypatch.setattr(sm_mod, "capture_git_snapshot_for_cwd", _pause_a)
        s_a = mgr.create_session()
        agent = _StubAgent("dev", [Prompt.user("part a")])
        save_a = asyncio.create_task(s_a.save_history(cast("AgentProtocol", agent)))
        assert await asyncio.to_thread(entered_a.wait, 5.0)

        s_a.abort()
        assert s_a.state is HandleState.ABORTED
        close_a = asyncio.create_task(s_a.close_cleanly())
        await asyncio.sleep(0.03)
        assert not close_a.done()
        assert probe.is_session_owned(s_a.session_id) is True

        release_a.set()
        await asyncio.gather(save_a, close_a)
        assert s_a.state is HandleState.CLOSED
        assert probe.is_session_owned(s_a.session_id) is False

        # Part B: cancelling caller awaiting close_cleanly() while DRAINING does not strand handle
        entered_b = threading.Event()
        release_b = threading.Event()

        def _pause_b(*args: Any, **kwargs: Any) -> Any:
            entered_b.set()
            assert release_b.wait(timeout=5.0)
            return capture(*args, **kwargs)

        monkeypatch.setattr(sm_mod, "capture_git_snapshot_for_cwd", _pause_b)
        s_b = mgr.create_session()
        save_b = asyncio.create_task(s_b.save_history(cast("AgentProtocol", agent)))
        assert await asyncio.to_thread(entered_b.wait, 5.0)

        close_b = asyncio.create_task(s_b.close_cleanly())
        for _ in range(50):
            if s_b.state is HandleState.DRAINING:
                break
            await asyncio.sleep(0.01)
        assert s_b.state is HandleState.DRAINING

        close_b.cancel()
        with pytest.raises(asyncio.CancelledError):
            await close_b

        release_b.set()
        await save_b
        for _ in range(50):
            if s_b.state is HandleState.CLOSED:
                break
            await asyncio.sleep(0.01)
        assert s_b.state is HandleState.CLOSED
        assert probe.is_session_owned(s_b.session_id) is False

        # Part C: manager.close() keeps _owned_by_dir populated until busy writer releases lease
        entered_c = threading.Event()
        release_c = threading.Event()

        def _pause_c(*args: Any, **kwargs: Any) -> Any:
            entered_c.set()
            assert release_c.wait(timeout=5.0)
            return capture(*args, **kwargs)

        monkeypatch.setattr(sm_mod, "capture_git_snapshot_for_cwd", _pause_c)
        s_c = mgr.create_session()
        save_c = asyncio.create_task(s_c.save_history(cast("AgentProtocol", agent)))
        assert await asyncio.to_thread(entered_c.wait, 5.0)

        status = ExitStatus("auto")
        token = exit_status.set(status)
        try:
            mgr.close()
        finally:
            exit_status.reset(token)
        assert "session.undrained" in status.blockers
        assert mgr.owns_session(s_c) is True
        assert probe.is_session_owned(s_c.session_id) is True

        release_c.set()
        await save_c
        assert s_c.state is HandleState.CLOSED
        assert mgr.owns_session(s_c.session_id) is False
        assert probe.is_session_owned(s_c.session_id) is False
    finally:
        monkeypatch.setattr(sm_mod, "capture_git_snapshot_for_cwd", capture)
        probe.close()
        mgr.close()


@pytest.mark.asyncio
async def test_delete_if_empty_refuses_agent_history(tmp_path: Path) -> None:
    manager = _make_manager(tmp_path)
    try:
        session = manager.create_session()
        agent = _StubAgent("dev", [Prompt.user("keep me")])
        await session.save_history(cast("AgentProtocol", agent))
        assert not session.delete_if_empty()
        assert session.state is HandleState.OPEN
        assert inspect_session(session.directory).messages("dev") == agent.message_history
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_stage2_concurrent_watermark_reset_and_cwd_patch_survive_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 5 (INV-4, INV-9): Concurrent persist_receipt_watermark({}) and cwd/acp patches survive Stage-3 merge."""
    from fast_agent.session import session_manager as sm_mod

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    mgr = _make_manager(tmp_path)
    capture = sm_mod.capture_git_snapshot_for_cwd
    try:
        session = mgr.create_session(metadata={"cwd": "/old-cwd", "acp_session_id": "acp-old"})
        session.persist_receipt_watermark({"child-1": 4})

        entered = threading.Event()
        release = threading.Event()

        def _paused(*args: Any, **kwargs: Any) -> Any:
            entered.set()
            assert release.wait(timeout=5.0)
            return capture(*args, **kwargs)

        monkeypatch.setattr(sm_mod, "capture_git_snapshot_for_cwd", _paused)
        agent = _StubAgent("dev", [Prompt.user("turn 1")])
        save_task = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
        assert await asyncio.to_thread(entered.wait, 5.0)

        # Patch watermark to {} and update cwd & acp_session_id while Stage 2 is paused
        session.persist_receipt_watermark({})

        def _patch_ctx(snap: Any) -> None:
            snap.continuation.cwd = "/patched-cwd"
            snap.continuation.lineage.acp_session_id = "acp-patched"

        session.patch_snapshot(_patch_ctx)

        release.set()
        result = await save_task
        assert result is not None

        disk = session.load_snapshot()
        assert disk.analysis.receipt_watermark == {}
        assert disk.continuation.cwd == "/patched-cwd"
        assert disk.continuation.lineage.acp_session_id == "acp-patched"
    finally:
        monkeypatch.setattr(sm_mod, "capture_git_snapshot_for_cwd", capture)
        mgr.close()


def test_deferred_close_failure_blocks_fast_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_commit() -> None:
        raise OSError("disk full")

    manager = _make_manager(tmp_path)
    status = ExitStatus("auto")
    token = exit_status.set(status)
    try:
        first = manager.create_session()
        first.enter_auxiliary_write()
        try:
            manager.create_session()
            assert not status.blockers
            monkeypatch.setattr(first, "_commit_clean_close_metadata", fail_commit)
        finally:
            first.exit_auxiliary_write()
        assert first.state is HandleState.CLOSED
        assert "session.deferred_close" in status.blockers
    finally:
        exit_status.reset(token)
        manager.close()


@pytest.mark.asyncio
async def test_deferred_pointer_handoff_and_activate_unwind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Displaced sessions publish inactive before pointer handoff; failed activation unwinds."""
    from fast_agent.session import session_manager as sm_mod
    from fast_agent.session.terminal_pointers import read_terminal_pointer

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    mgr = _make_manager(tmp_path)
    probe = _make_manager(tmp_path)
    capture = sm_mod.capture_git_snapshot_for_cwd
    try:
        mgr.bind_terminal("term-2", core_id="core-2")
        first = mgr.create_session()
        entered = threading.Event()
        release = threading.Event()

        def _paused(*args: Any, **kwargs: Any) -> Any:
            entered.set()
            assert release.wait(timeout=5.0)
            return capture(*args, **kwargs)

        monkeypatch.setattr(sm_mod, "capture_git_snapshot_for_cwd", _paused)
        agent = _StubAgent("dev", [Prompt.user("switch me")])
        save_first = asyncio.create_task(first.save_history(cast("AgentProtocol", agent)))
        assert await asyncio.to_thread(entered.wait, 5.0)

        second = mgr.create_session()
        # Displaced session already committed active=False BEFORE second pointer was published
        first_disk = mgr.read_session(first.session_id)
        assert first_disk is not None
        assert first_disk.snapshot.execution.terminal_attachment is not None
        assert first_disk.snapshot.execution.terminal_attachment.active is False
        # Displaced session still holds lease while Stage 2 is draining
        assert probe.is_session_owned(first.session_id) is True
        ptr = read_terminal_pointer("core-2", "term-2")
        assert ptr is not None and ptr.session_id == second.session_id

        release.set()
        await save_first
        assert first.state is HandleState.CLOSED
        assert probe.is_session_owned(first.session_id) is False
        second.abort()

        # Part C: _activate failure unwinds create_session, load_session, and fork_session
        monkeypatch.setattr(sm_mod, "capture_git_snapshot_for_cwd", capture)
        seed = mgr.create_session()
        seed_id = seed.session_id
        seed.abort()

        orig_activate = mgr._activate

        def _boom(_session: Session) -> None:
            raise RuntimeError("activate failed")

        monkeypatch.setattr(mgr, "_activate", _boom)
        before_ids = {s.session_id for s in mgr.list_sessions()}

        with pytest.raises(RuntimeError, match="activate failed"):
            mgr.create_session()
        assert {s.session_id for s in mgr.list_sessions()} == before_ids

        with pytest.raises(RuntimeError, match="activate failed"):
            mgr.load_session(seed_id)
        assert not mgr.owns_session(seed_id)
        assert not probe.is_session_owned(seed_id)

        with pytest.raises(RuntimeError, match="activate failed"):
            mgr.fork_session(seed_id)
        assert {s.session_id for s in mgr.list_sessions()} == before_ids
        monkeypatch.setattr(mgr, "_activate", orig_activate)
    finally:
        monkeypatch.setattr(sm_mod, "capture_git_snapshot_for_cwd", capture)
        probe.close()
        mgr.close()


def test_store_directory_boundaries_reject_foreign_paths_and_handles(tmp_path: Path) -> None:
    """Fix 7 (INV-2, INV-7): SessionManager rejects foreign Path, StoredSession, and Session handles."""
    mgr = _make_manager(tmp_path)
    foreign_mgr = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".foreign-home",
        respect_env_override=False,
    )
    try:
        foreign_session = foreign_mgr.create_session()
        foreign_stored = foreign_mgr.read_session(foreign_session.session_id)
        assert foreign_stored is not None
        foreign_path = foreign_session.directory

        with pytest.raises(ValueError):
            mgr.read_session(foreign_path)
        with pytest.raises(ValueError):
            mgr.patch_unowned(foreign_stored, lambda snap: None)
        with pytest.raises(ValueError):
            mgr.patch_unowned(foreign_path, lambda snap: None)
        with pytest.raises(ValueError):
            mgr.fork_session(foreign_stored)
        with pytest.raises(ValueError):
            mgr.fork_session(foreign_session)
        with pytest.raises(ValueError):
            mgr.fork_session(foreign_path)
        with pytest.raises(ValueError):
            mgr.list_child_sessions(foreign_stored)
        with pytest.raises(ValueError):
            mgr.list_child_sessions(foreign_session)
        with pytest.raises(ValueError):
            mgr.list_child_sessions(foreign_path)
        with pytest.raises(ValueError):
            mgr.owns_session(foreign_session)
        with pytest.raises(ValueError):
            mgr.owns_session(foreign_path)
        with pytest.raises(ValueError):
            mgr.is_session_owned(foreign_stored)
        with pytest.raises(ValueError):
            mgr.owned_elsewhere(foreign_path)
        with pytest.raises(ValueError):
            mgr.release_session(foreign_session)
        with pytest.raises(ValueError):
            mgr.set_current_session(foreign_session)
        with pytest.raises(ValueError):
            mgr.delete_owned_session(foreign_session)
    finally:
        foreign_mgr.close()
        mgr.close()


@pytest.mark.asyncio
async def test_stored_session_named_agent_history_identity_and_resume_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 9: StoredSession named-agent parity, identity OPEN/retain_multiple, and resume empty cleanup."""
    from fast_agent.session.hydrator import SessionHydrator
    from fast_agent.session.identity import SessionSaveContext, resolve_session_for_save

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    mgr = _make_manager(tmp_path, retain_multiple=True)
    try:
        # Select alpha from an immutable journal read even though beta saved later.
        s = mgr.create_session()
        alpha = _StubAgent("alpha", [Prompt.user("alpha msg")])
        beta = _StubAgent("beta", [Prompt.user("beta msg")])
        await s.save_history(cast("AgentProtocol", alpha))
        await s.save_history(cast("AgentProtocol", beta))
        stored = mgr.read_session(s.session_id)
        assert stored is not None

        alpha_target = _StubAgent("alpha")
        hydrated = await SessionHydrator().hydrate_session(
            session=stored,
            agents={"alpha": cast("AgentProtocol", alpha_target)},
            fallback_agent_name="alpha",
        )
        assert set(hydrated.loaded_agents) == {"alpha"}
        assert alpha_target.message_history == alpha.message_history

        # Part B: resolve_session_for_save rejects closed handle & preserves current_session under retain_multiple=True
        primary = mgr.create_session_with_id("acp-primary")
        closed_handle = mgr.create_session()
        closed_handle.abort()
        mgr.set_current_session(primary)
        resolved_second = resolve_session_for_save(
            current_session=closed_handle,
            get_manager=lambda _cwd: mgr,
            context=SessionSaveContext(
                acp_session_id="acp-secondary",
                session_cwd=tmp_path,
                session_store_scope="workspace",
                session_store_cwd=tmp_path,
            ),
            seed_metadata=None,
        )
        assert resolved_second.session.session_id == "acp-secondary"
        assert resolved_second.session.state is HandleState.OPEN
        # Concurrent ACP resolve did NOT clobber manager.current_session
        assert mgr.current_session is primary
    finally:
        mgr.close()

    # Part C: resume_session_agents_async deletes displaced empty session even after _activate closes it
    single_mgr = _make_manager(tmp_path, retain_multiple=False)
    try:
        saved = single_mgr.create_session()
        agent = _StubAgent("main", [Prompt.user("saved turn")])
        await saved.save_history(cast("AgentProtocol", agent))
        saved_id = saved.session_id

        empty_startup = single_mgr.create_session()
        empty_dir = empty_startup.directory
        assert single_mgr.current_session is empty_startup
        assert empty_dir.is_dir()

        resumed = await single_mgr.resume_session_agents_async(
            {"main": cast("AgentProtocol", _StubAgent("main"))},
            saved_id,
        )
        assert resumed is not None
        assert resumed.session.session_id == saved_id
        assert not empty_dir.exists()
    finally:
        single_mgr.close()


def test_session_history_window_and_global_manager_registration(tmp_path: Path) -> None:
    from fast_agent.config import get_settings, update_global_settings
    from fast_agent.session import (
        get_session_history_window,
        get_session_manager,
        reset_session_manager,
        set_session_manager,
    )

    old_settings = get_settings()
    override = old_settings.model_copy(
        update={
            "home": str(tmp_path / "env"),
            "session_history_window": True,
        }
    )
    update_global_settings(override)
    reset_session_manager()
    try:
        assert get_session_history_window() == 30

        with pytest.raises(RuntimeError, match="No active session manager"):
            get_session_manager()

        manager = _make_manager(tmp_path)
        set_session_manager(manager)
        try:
            assert (
                get_session_manager(cwd=tmp_path, home_override=tmp_path / ".fast-agent") is manager
            )
            other_cwd = tmp_path / "other"
            other_cwd.mkdir()
            with pytest.raises(RuntimeError, match="workspace does not match"):
                get_session_manager(cwd=other_cwd, home_override=tmp_path / ".fast-agent")
            assert manager.workspace_dir == tmp_path.resolve()

            with pytest.raises(RuntimeError, match="does not match the requested session store"):
                get_session_manager(cwd=tmp_path, home_override=tmp_path / "other-env")
        finally:
            manager.close()
    finally:
        update_global_settings(old_settings)
        reset_session_manager()


def test_display_window_retains_sessions_and_ordinal_includes_pinned_overflow(
    tmp_path: Path,
) -> None:
    from fast_agent.config import get_settings, update_global_settings
    from fast_agent.session import reset_session_manager

    old_settings = get_settings()
    override = old_settings.model_copy(
        update={
            "home": str(tmp_path / "env"),
            "session_history_window": 1,
        }
    )
    update_global_settings(override)
    reset_session_manager()
    try:
        manager = _make_manager(tmp_path)
        try:
            first = manager.create_session()
            first.set_pinned(True)
            second = manager.create_session()
            third = manager.create_session("third")

            names = {entry.session_id for entry in manager.list_sessions()}
            assert first.session_id in names
            assert third.session_id in names
            assert second.session_id in names

            # Ordinal resolution includes pinned overflow and strips whitespace
            assert manager.resolve_session_name("  ") is None
            assert manager.resolve_session_name(" 1 ") == third.session_id
            assert manager.resolve_session_name("2") == first.session_id
            assert manager.resolve_session_name(f" {first.session_id} ") == first.session_id
        finally:
            manager.close()
    finally:
        update_global_settings(old_settings)
        reset_session_manager()


@pytest.mark.asyncio
async def test_save_history_publishes_previews_transcript_and_ptc_together(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.ptc.store import SandboxStore

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = _make_manager(tmp_path)
    try:
        session = manager.create_session()
        store = SandboxStore()
        await store.functions()["store"]("x", 1)
        long_prompt = "  latest\n\n" + ("prompt " * 40)
        agent = _StubAgent(
            "main",
            [
                Prompt.user("   "),
                Prompt.user("first prompt"),
                Prompt.assistant("first answer"),
                Prompt.user(long_prompt),
                Prompt.assistant("latest answer"),
            ],
        )
        agent.ptc_store = store
        # Publish transcript, previews and PTC state as a single journal commit.
        await session.save_history(cast("AgentProtocol", agent), checkpoint=True)
        expected_last = ("latest " + ("prompt " * 40)).strip()[:200]
        assert session.snapshot.metadata.first_user_preview == "first prompt"
        assert session.snapshot.metadata.last_user_prompt == expected_last
        first = Pinned(session.journal.snapshot, "main")
        assert first.messages() == agent.message_history
        [value] = first.history.head().root.values
        assert value.key == "x"
        assert validated_value(first.snapshot.read(value.data)) == 1

        agent.message_history.extend([Prompt.user("new intent"), Prompt.assistant("new answer")])
        store.clear()
        await session.save_history(cast("AgentProtocol", agent), checkpoint=False)
        assert session.snapshot.metadata.first_user_preview == "first prompt"
        assert session.snapshot.metadata.last_user_prompt == "new intent"
        latest = Pinned(session.journal.snapshot, "main")
        assert latest.messages() == agent.message_history
        assert not latest.history.head().root.values
        assert first.messages() == agent.message_history[:-2]
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_multi_session_manager_retains_each_acp_owner_and_resume_latest_skips_busy(
    tmp_path: Path,
) -> None:
    acp_manager = _make_manager(tmp_path, retain_multiple=True)
    contender = _make_manager(tmp_path)
    try:
        agent = _StubAgent("foo", [Prompt.user("hello"), Prompt.assistant("done")])
        first = acp_manager.create_session_with_id("acp-one")
        await first.save_history(cast("AgentProtocol", agent))
        second = acp_manager.create_session_with_id("acp-two")
        await second.save_history(cast("AgentProtocol", agent))

        assert acp_manager.owns_session("acp-one")
        assert acp_manager.owns_session("acp-two")
        with pytest.raises(SessionBusyError):
            contender.load_session("acp-one")
        with pytest.raises(SessionBusyError):
            contender.load_session("acp-two")

        # Release older session: contender's load_latest_session skips busy acp-two and picks acp-one.
        acp_manager.release_session("acp-one")
        latest = contender.load_latest_session(require_content=True)
        assert latest is not None
        assert latest.session_id == "acp-one"

        acp_manager.close()
        contender.close()
        assert contender.load_session("acp-two") is not None
    finally:
        acp_manager.close()
        contender.close()


@pytest.mark.asyncio
async def test_resume_session_agents_multi_agent_skips_empty_and_surfaces_warnings(
    tmp_path: Path,
) -> None:
    manager = _make_manager(tmp_path)
    try:
        session = manager.create_session()
        saved_foo = _StubAgent("foo", [Prompt.user("hello foo"), Prompt.assistant("done foo")])
        saved_foo.config.model = None
        saved_foo.instruction = "Stored foo prompt"
        saved_bar = _StubAgent("bar", [Prompt.user("hello bar"), Prompt.assistant("done bar")])
        saved_bar.config.model = None
        saved_bar.instruction = "Stored bar prompt"
        registry = cast("dict[str, AgentProtocol]", {"foo": saved_foo, "bar": saved_bar})

        await session.save_history(cast("AgentProtocol", saved_foo), agent_registry=registry)
        await session.save_history(cast("AgentProtocol", saved_bar), agent_registry=registry)
        saved_id = session.session_id

        # Create a newer empty session and verify resume without ID skips it.
        manager.create_session()
        runtime_foo = _StubAgent("foo")
        runtime_foo.config.model = None
        runtime_foo.instruction = "Changed foo prompt"
        runtime_bar = _StubAgent("bar")
        runtime_bar.config.model = None
        runtime_bar.instruction = "Changed bar prompt"

        result = await manager.resume_session_agents_async(
            cast("dict[str, AgentProtocol]", {"foo": runtime_foo, "bar": runtime_bar}),
            fallback_agent_name="foo",
        )
        assert result is not None
        assert result.session.session_id == saved_id
        assert set(result.loaded) == {"foo", "bar"}
        assert result.active_agent == "bar"
        assert result.warnings == []
        assert runtime_foo.instruction == "Stored foo prompt"
        assert runtime_bar.instruction == "Stored bar prompt"
        assert [m.first_text() for m in runtime_foo.message_history] == ["hello foo", "done foo"]
        assert [m.first_text() for m in runtime_bar.message_history] == ["hello bar", "done bar"]

        # A smaller runtime should restore the selected agent and explain omissions.
        resumed = await manager.resume_session_agents_async(
            {"foo": cast("AgentProtocol", runtime_foo)}, saved_id, fallback_agent_name="foo"
        )
        assert resumed is not None
        assert set(resumed.loaded) == {"foo"}
        assert resumed.active_agent == "foo"
        assert any(w.code == "missing-agent" and w.agent_name == "bar" for w in resumed.warnings)
    finally:
        manager.close()


def test_child_subagent_aliases_numbered_and_root_list_excludes_child_linked(
    tmp_path: Path,
) -> None:
    manager = _make_manager(tmp_path)
    try:
        parent = manager.create_session()
        parent.set_title("Parent")
        link = SessionChildLinkSnapshot(
            parent_session_id=parent.session_id,
            parent_agent_name="parent",
            parent_tool_call_id="tool-123",
        )
        first = manager.create_child_session(
            parent,
            link,
            alias_slug="investigate_item",
            label="Investigate item",
            task_preview="Investigate item",
        )
        second = manager.create_child_session(
            parent,
            link,
            alias_slug="review_api",
            label="Review API",
            task_preview="Review API",
        )
        first_run = subagent_run_from_session(parent, first)
        second_run = subagent_run_from_session(parent, second)
        assert first_run is not None
        assert second_run is not None
        assert (first_run.alias, first_run.ordinal) == ("01_investigate_item", 1)
        assert (second_run.alias, second_run.ordinal) == ("02_review_api", 2)

        # Even a misplaced child journal is not a top-level resume target.
        non_resumable_root = manager.create_session()
        non_resumable_root.set_title("Non-resumable root")
        non_resumable_root.patch_snapshot(lambda snap: setattr(snap.execution, "resumable", False))

        manager.release_session(first)
        first.directory.rename(manager.base_dir / first.session_id)
        expected = {parent.session_id, non_resumable_root.session_id}
        assert {entry.session_id for entry in manager.list_sessions()} == expected
        assert {
            entry.session_id for entry in manager.list_sessions(include_empty=False)
        } == expected
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_fork_current_session_clones_multi_agent_snapshot_and_journal_roots(
    tmp_path: Path,
) -> None:
    manager = _make_manager(tmp_path)
    try:
        source = manager.create_session(metadata={"acp_session_id": "acp-123"})
        saved_foo = _StubAgent("foo", [Prompt.user("hello foo"), Prompt.assistant("done foo")])
        saved_foo.instruction = "Stored foo prompt"
        saved_foo.shell_runtime_enabled = True
        saved_bar = _StubAgent("bar", [Prompt.user("hello bar"), Prompt.assistant("done bar")])
        saved_bar.instruction = "Stored bar prompt"
        registry = cast("dict[str, AgentProtocol]", {"foo": saved_foo, "bar": saved_bar})

        await source.save_history(cast("AgentProtocol", saved_foo), agent_registry=registry)
        await source.save_history(cast("AgentProtocol", saved_bar), agent_registry=registry)

        forked = manager.fork_current_session(title="Forked title")
        assert forked is not None
        assert forked.session_id != source.session_id

        forked_snapshot = forked.load_snapshot()
        assert forked_snapshot.session_id == forked.session_id
        assert forked_snapshot.metadata.title == "Forked title"
        assert forked_snapshot.continuation.active_agent == "bar"
        assert forked_snapshot.continuation.lineage.forked_from == source.session_id
        assert forked_snapshot.continuation.lineage.acp_session_id is None
        assert source.load_snapshot().continuation.agents["foo"].shell_enabled is True
        assert forked_snapshot.continuation.agents["foo"].shell_enabled is None
        assert set(forked_snapshot.continuation.agents) == {"foo", "bar"}
        assert forked_snapshot.continuation.agents["foo"].resolved_prompt == "Stored foo prompt"
        assert forked_snapshot.continuation.agents["bar"].resolved_prompt == "Stored bar prompt"

        saved = inspect_session(forked.directory)
        assert saved.messages("foo") == saved_foo.message_history
        assert saved.messages("bar") == saved_bar.message_history
    finally:
        manager.close()
