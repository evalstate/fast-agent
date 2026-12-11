from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, cast

import pytest
from mcp.types import TextContent

from fast_agent.commands.context import (
    CommandContext,
    NonInteractiveCommandIOBase,
    StaticAgentProvider,
)
from fast_agent.commands.handlers.sessions import (
    handle_pin_session,
    handle_title_session,
    handle_unpin_session,
)
from fast_agent.history.history_exporter import HistoryExporter
from fast_agent.ptc.store import SandboxStore
from fast_agent.session.session_manager import SessionManager, ptc_store_filename
from fast_agent.session.snapshot import load_session_snapshot
from fast_agent.types import PromptMessageExtended

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.interfaces import AgentProtocol


class _StubConfig:
    model = "claude-sonnet-4-5"
    default_request_params = None
    source_path = None


class _StubAgent:
    def __init__(
        self,
        name: str = "main",
        *,
        history: list[PromptMessageExtended] | None = None,
        ptc_store: SandboxStore | None = None,
    ) -> None:
        self.name = name
        self.config = _StubConfig()
        self.message_history: list[PromptMessageExtended] = list(history or [])
        self.llm = None
        self.usage_accumulator = None
        self.instruction = ""
        self._ptc_store = ptc_store

    @property
    def ptc_store(self) -> SandboxStore | None:
        return self._ptc_store


def _user_message(text: str) -> PromptMessageExtended:
    return PromptMessageExtended(role="user", content=[TextContent(type="text", text=text)])


def _assistant_message(text: str) -> PromptMessageExtended:
    return PromptMessageExtended(role="assistant", content=[TextContent(type="text", text=text)])


def _pause_during_prepare(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[asyncio.Event, asyncio.Event]:
    """Pause HistoryExporter.save during the off-lock prepare phase."""
    save_started = asyncio.Event()
    release_save = asyncio.Event()
    real_save = HistoryExporter.save

    async def slow_save(
        agent: AgentProtocol,
        filename: str | None = None,
        *,
        compact: bool = False,
    ) -> str:
        save_started.set()
        await release_save.wait()
        return await real_save(agent, filename, compact=compact)

    monkeypatch.setattr(HistoryExporter, "save", slow_save)
    return save_started, release_save


@pytest.mark.asyncio
async def test_activate_mid_save_succeeds_defers_lease_release_and_preserves_deactivation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L1: _activate() mid-save succeeds, defers owner lease release, and keeps terminal inactive."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    first = manager.create_session()
    manager.bind_terminal("t1", core_id="core-1")
    agent = _StubAgent(history=[_user_message("first turn"), _assistant_message("ok")])

    save_started, release_save = _pause_during_prepare(monkeypatch)
    save_task = asyncio.create_task(first.save_history(cast("AgentProtocol", agent)))
    await save_started.wait()

    second = manager.create_session()
    assert manager.current_session is second
    # Owner lease for the displaced session stays held until its in-flight save finishes.
    assert manager.owns_session(first.info.name)
    assert manager.owns_session(second.info.name)

    release_save.set()
    await save_task

    assert not manager.owns_session(first.info.name)
    assert manager.owns_session(second.info.name)
    snapshot = load_session_snapshot(
        json.loads((first.directory / "session.json").read_text(encoding="utf-8"))
    )
    assert snapshot.execution.terminal_attachment is not None
    assert snapshot.execution.terminal_attachment.active is False
    assert (first.directory / "history_main.json").exists()
    manager.close()


@pytest.mark.asyncio
async def test_set_last_user_prompt_mid_save_succeeds_and_is_not_clobbered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L2: set_last_user_prompt() mid-save succeeds and commit preserves the newer prompt."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    agent = _StubAgent(history=[_user_message("older prompt"), _assistant_message("reply")])

    save_started, release_save = _pause_during_prepare(monkeypatch)
    save_task = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
    await save_started.wait()

    assert session.set_last_user_prompt("hello from wake turn") == "hello from wake turn"

    release_save.set()
    await save_task

    assert session.info.metadata["last_user_prompt"] == "hello from wake turn"
    snapshot = load_session_snapshot(
        json.loads((session.directory / "session.json").read_text(encoding="utf-8"))
    )
    assert snapshot.metadata.last_user_prompt == "hello from wake turn"
    manager.close()


@pytest.mark.asyncio
async def test_set_title_and_set_pinned_mid_save_succeed_and_are_not_clobbered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L3: set_title() and set_pinned() mid-save succeed and commit preserves both."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    agent = _StubAgent(history=[_user_message("hello"), _assistant_message("world")])

    save_started, release_save = _pause_during_prepare(monkeypatch)
    save_task = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
    await save_started.wait()

    session.set_title("my title")
    session.set_pinned(True)

    release_save.set()
    await save_task

    snapshot = load_session_snapshot(
        json.loads((session.directory / "session.json").read_text(encoding="utf-8"))
    )
    assert snapshot.metadata.title == "my title"
    assert snapshot.metadata.pinned is True
    manager.close()


@pytest.mark.asyncio
async def test_persist_receipt_watermark_mid_save_succeeds_and_is_not_clobbered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L4: persist_receipt_watermark() mid-save succeeds and commit preserves the watermark."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    agent = _StubAgent(history=[_user_message("hello"), _assistant_message("world")])

    save_started, release_save = _pause_during_prepare(monkeypatch)
    save_task = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
    await save_started.wait()

    session.persist_receipt_watermark({"child-1": 2})

    release_save.set()
    await save_task

    snapshot = load_session_snapshot(
        json.loads((session.directory / "session.json").read_text(encoding="utf-8"))
    )
    assert snapshot.analysis.receipt_watermark == {"child-1": 2}
    manager.close()


@pytest.mark.asyncio
async def test_delete_owned_session_mid_save_succeeds_and_aborts_commit_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L5: delete_owned_session() mid-save deletes cleanly and in-flight save aborts commit."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    agent = _StubAgent(history=[_user_message("hello")])

    save_started, release_save = _pause_during_prepare(monkeypatch)
    save_task = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
    await save_started.wait()

    assert manager.delete_owned_session(session) is True
    assert not session.directory.exists()

    release_save.set()
    await save_task

    assert not session.directory.exists()
    assert not manager.owns_session(session.info.name)
    staging_dir = manager.base_dir / ".staging"
    assert not staging_dir.exists() or list(staging_dir.iterdir()) == []
    manager.close()


@pytest.mark.asyncio
async def test_fork_session_mid_save_succeeds_with_clean_committed_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L6: fork_session() mid-save on the same loop succeeds without stray staging files."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    agent = _StubAgent(history=[_user_message("v1"), _assistant_message("a1")])
    await session.save_history(cast("AgentProtocol", agent))

    agent.message_history.append(_user_message("v2"))
    save_started, release_save = _pause_during_prepare(monkeypatch)
    save_task = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
    await save_started.wait()

    forked = manager.fork_session(title="Fork during save")
    assert forked is not None
    assert forked.info.name != session.info.name
    assert [p.name for p in forked.directory.glob("*.tmp*")] == []

    release_save.set()
    await save_task

    assert not manager.owns_session(session.info.name)
    assert manager.owns_session(forked.info.name)
    staging_dir = manager.base_dir / ".staging"
    assert not staging_dir.exists() or list(staging_dir.iterdir()) == []
    manager.close()


@pytest.mark.asyncio
async def test_prepare_cancellation_and_crash_leave_session_untouched_with_no_stray_staging_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crash or cancellation during prepare leaves session dir, session.json, and .staging clean."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    store = SandboxStore()
    await store.functions()["store"]("k", "v1")
    agent = _StubAgent(history=[_user_message("committed")], ptc_store=store)
    session = manager.create_session()
    await session.save_history(cast("AgentProtocol", agent))

    before_files = sorted(p.name for p in session.directory.iterdir())
    before_snapshot = (session.directory / "session.json").read_text(encoding="utf-8")
    before_history = (session.directory / "history_main.json").read_text(encoding="utf-8")
    before_ptc = (session.directory / ptc_store_filename("main")).read_text(encoding="utf-8")

    # 1. Cancellation during HistoryExporter.save in prepare phase.
    agent.message_history.append(_user_message("uncommitted-cancel"))
    await store.functions()["store"]("k", "v2")
    save_started, _release_save = _pause_during_prepare(monkeypatch)
    save_task = asyncio.create_task(session.save_history(cast("AgentProtocol", agent)))
    await save_started.wait()
    save_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await save_task

    assert sorted(p.name for p in session.directory.iterdir()) == before_files
    assert (session.directory / "session.json").read_text(encoding="utf-8") == before_snapshot
    assert (session.directory / "history_main.json").read_text(encoding="utf-8") == before_history
    assert (session.directory / ptc_store_filename("main")).read_text(
        encoding="utf-8"
    ) == before_ptc
    staging_dir = manager.base_dir / ".staging"
    assert not staging_dir.exists() or list(staging_dir.iterdir()) == []

    # 2. Exception during PTC store write in prepare phase.
    monkeypatch.undo()

    def failing_write(_path: Path, _text: str) -> None:
        raise OSError("simulated disk error during prepare")

    monkeypatch.setattr(session, "_write_path_fsync", failing_write)
    with pytest.raises(OSError, match="simulated disk error"):
        await session.save_history(cast("AgentProtocol", agent))

    assert sorted(p.name for p in session.directory.iterdir()) == before_files
    assert (session.directory / "session.json").read_text(encoding="utf-8") == before_snapshot
    assert (session.directory / "history_main.json").read_text(encoding="utf-8") == before_history
    assert (session.directory / ptc_store_filename("main")).read_text(
        encoding="utf-8"
    ) == before_ptc
    assert not staging_dir.exists() or list(staging_dir.iterdir()) == []
    manager.close()


@pytest.mark.asyncio
async def test_single_writer_rotation_and_ptc_store_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-writer history rotation (current/previous) and PTC store write/unlink stay intact."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    store = SandboxStore()
    await store.functions()["store"]("x", 1)
    agent = _StubAgent(history=[_user_message("turn 1")], ptc_store=store)
    session = manager.create_session()

    first_path = await session.save_history(cast("AgentProtocol", agent), checkpoint=True)
    assert first_path == str(session.directory / "history_main.json")
    assert (session.directory / "history_main.json").exists()
    assert not (session.directory / "history_main_previous.json").exists()
    ptc_path = session.directory / ptc_store_filename("main")
    assert ptc_path.exists()
    assert json.loads(ptc_path.read_text(encoding="utf-8"))

    # Second save rotates current -> previous and removes empty PTC store file.
    agent.message_history.append(_user_message("turn 2"))
    store.clear()
    second_path = await session.save_history(cast("AgentProtocol", agent), checkpoint=False)
    assert second_path == str(session.directory / "history_main.json")
    assert (session.directory / "history_main.json").exists()
    assert (session.directory / "history_main_previous.json").exists()
    assert session.info.history_files == ["history_main_previous.json", "history_main.json"]
    assert not ptc_path.exists()
    manager.close()


@pytest.mark.asyncio
async def test_session_slash_handlers_return_warning_on_cross_process_checkpoint_busy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L3 cross-process contention: pin/unpin/title return a warning CommandOutcome instead of raising."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    agent = _StubAgent()
    ctx = CommandContext(
        agent_provider=StaticAgentProvider({"main": cast("AgentProtocol", agent)}),
        current_agent_name="main",
        io=NonInteractiveCommandIOBase(),
        session_manager=manager,
    )

    with manager._locks.checkpoint(session.info.name):
        pin_outcome = await handle_pin_session(ctx, title="Pinned title")
        unpin_outcome = await handle_unpin_session(ctx)
        title_outcome = await handle_title_session(ctx, title="New title")

    for outcome in (pin_outcome, unpin_outcome, title_outcome):
        assert len(outcome.messages) == 1
        assert outcome.messages[0].channel == "warning"
        assert "checkpoint is busy" in str(outcome.messages[0].text)

    manager.close()


@pytest.mark.asyncio
async def test_reactivate_same_session_id_mid_save_does_not_release_new_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching A -> B -> A (new Session instance) mid-save must not release A's lease."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    first = manager.create_session()
    agent = _StubAgent(history=[_user_message("turn 1"), _assistant_message("ok")])

    save_started, release_save = _pause_during_prepare(monkeypatch)
    save_task = asyncio.create_task(first.save_history(cast("AgentProtocol", agent)))
    await save_started.wait()

    second = manager.create_session()
    assert manager.current_session is second
    # Re-activate A via load_session (constructs a distinct Session object with same id).
    reloaded_first = manager.load_session(first.info.name)
    assert reloaded_first is not None
    assert reloaded_first is not first
    assert manager.current_session is reloaded_first

    release_save.set()
    await save_task

    assert manager.current_session is reloaded_first
    assert manager.owns_session(first.info.name)
    manager.close()


@pytest.mark.asyncio
async def test_reloaded_handle_serializes_behind_older_save_and_newer_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 1a: reloaded handle for the same ID serializes behind an in-flight save."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    first = manager.create_session()
    save_started, release_save = _pause_during_prepare(monkeypatch)
    old_task = asyncio.create_task(
        first.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("OLD DATA")])), checkpoint=True
        )
    )
    await save_started.wait()
    monkeypatch.undo()

    manager.create_session()
    reloaded = manager.load_session(first.info.name)
    assert reloaded is not None
    assert reloaded is not first
    reloaded.set_title("fresh title")

    new_task = asyncio.create_task(
        reloaded.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("NEW DATA")])), checkpoint=True
        )
    )
    await asyncio.sleep(0)
    assert not new_task.done()

    release_save.set()
    await asyncio.gather(old_task, new_task)

    assert "NEW DATA" in (first.directory / "history_main.json").read_text(encoding="utf-8")
    assert "OLD DATA" in (first.directory / "history_main_previous.json").read_text(
        encoding="utf-8"
    )
    snapshot = load_session_snapshot(
        json.loads((first.directory / "session.json").read_text(encoding="utf-8"))
    )
    assert snapshot.metadata.title == "fresh title"
    manager.close()


@pytest.mark.asyncio
async def test_stale_handle_discarded_after_delete_and_recreate_same_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 1b: delete + recreate starts a new incarnation; stale save discards and returns None."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    first = manager.create_session()
    save_started, release_save = _pause_during_prepare(monkeypatch)
    old_task = asyncio.create_task(
        first.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("OLD DATA")])), checkpoint=True
        )
    )
    await save_started.wait()

    monkeypatch.undo()
    reloaded = manager.load_session(first.info.name)
    assert reloaded is not None
    reloaded.delete()
    replacement = manager.create_session_with_id(first.info.name)
    await replacement.save_history(
        cast("AgentProtocol", _StubAgent(history=[_user_message("DIFFERENT SESSION")])),
        checkpoint=True,
    )

    release_save.set()
    old_result = await old_task

    assert old_result is None
    history_text = (replacement.directory / "history_main.json").read_text(encoding="utf-8")
    assert "DIFFERENT SESSION" in history_text
    assert "OLD DATA" not in history_text
    assert manager.owns_session(replacement.info.name)
    manager.close()


@pytest.mark.asyncio
async def test_old_save_does_not_release_lease_while_reloaded_handle_has_pending_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 1c: lease is released only after the incarnation's last pending writer completes."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    first = manager.create_session()
    real_save = HistoryExporter.save
    entered_1, release_1 = asyncio.Event(), asyncio.Event()
    entered_2, release_2 = asyncio.Event(), asyncio.Event()
    call_count = 0

    async def gated_save(
        agent: AgentProtocol,
        filename: str | None = None,
        *,
        compact: bool = False,
    ) -> str:
        nonlocal call_count
        call_count += 1
        idx = call_count
        if idx == 1:
            entered_1.set()
            await release_1.wait()
        elif idx == 2:
            entered_2.set()
            await release_2.wait()
        return await real_save(agent, filename, compact=compact)

    monkeypatch.setattr(HistoryExporter, "save", gated_save)

    old_task = asyncio.create_task(
        first.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("old")])), checkpoint=True
        )
    )
    await entered_1.wait()
    manager.create_session()
    reloaded = manager.load_session(first.info.name)
    assert reloaded is not None
    new_task = asyncio.create_task(
        reloaded.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("new")])), checkpoint=True
        )
    )
    await asyncio.sleep(0)
    # Switch away while both saves are pending on the same incarnation.
    manager.create_session()

    release_1.set()
    await old_task
    await entered_2.wait()
    assert not new_task.done()
    assert manager.owns_session(first.info.name)

    release_2.set()
    await new_task
    assert not manager.owns_session(first.info.name)
    manager.close()


@pytest.mark.asyncio
async def test_close_terminal_binding_after_saves_drains_older_handle_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 1: close_terminal_binding_after_saves drains writers from older handles to the same ID."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    first = manager.create_session()
    save_started, release_save = _pause_during_prepare(monkeypatch)
    old_task = asyncio.create_task(
        first.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("turn 1")])), checkpoint=True
        )
    )
    await save_started.wait()

    manager.create_session()
    reloaded = manager.load_session(first.info.name)
    assert reloaded is not None
    manager.bind_terminal("t1", core_id="c1")

    close_task = asyncio.create_task(manager.close_terminal_binding_after_saves())
    await asyncio.sleep(0)
    assert not close_task.done()

    release_save.set()
    await asyncio.gather(old_task, close_task)

    assert (first.directory / "history_main.json").exists()
    snapshot = load_session_snapshot(
        json.loads((first.directory / "session.json").read_text(encoding="utf-8"))
    )
    assert snapshot.execution.terminal_attachment is not None
    assert snapshot.execution.terminal_attachment.active is False
    manager.close()


@pytest.mark.asyncio
async def test_resume_and_commands_drain_outgoing_first_save_and_delete_if_empty_respects_pending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 2: switching drains outgoing saves first; delete_if_empty treats pending writers as non-empty."""
    from fast_agent.commands.handlers.sessions import handle_create_session, handle_fork_session

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    target = manager.create_session()
    first = manager.create_session()

    save_started, release_save = _pause_during_prepare(monkeypatch)
    first_task = asyncio.create_task(
        first.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("only copy")])), checkpoint=True
        )
    )
    await save_started.wait()

    # Sync caller must treat a pending writer as non-empty.
    assert first.delete_if_empty() is False
    assert first.directory.exists()

    # Async resume must drain outgoing save before switching or deciding emptiness.
    resume_task = asyncio.create_task(manager.resume_session_agents_async({}, target.info.name))
    await asyncio.sleep(0)
    assert not resume_task.done()

    release_save.set()
    resumed = await resume_task
    saved_path = await first_task

    assert resumed is not None
    assert saved_path is not None
    assert first.directory.exists()
    assert "only copy" in (first.directory / "history_main.json").read_text(encoding="utf-8")

    # Verify handle_create_session and handle_fork_session also drain pending saves.
    monkeypatch.undo()
    ctx = CommandContext(
        agent_provider=StaticAgentProvider({"main": cast("AgentProtocol", _StubAgent())}),
        current_agent_name="main",
        io=NonInteractiveCommandIOBase(),
        session_manager=manager,
    )
    save_started_2, release_save_2 = _pause_during_prepare(monkeypatch)
    t2 = asyncio.create_task(
        target.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("before fork")])),
            checkpoint=True,
        )
    )
    await save_started_2.wait()
    fork_task = asyncio.create_task(handle_fork_session(ctx, title="Forked"))
    await asyncio.sleep(0)
    assert not fork_task.done()
    release_save_2.set()
    await asyncio.gather(t2, fork_task)

    monkeypatch.undo()
    current = manager.current_session
    assert current is not None
    save_started_3, release_save_3 = _pause_during_prepare(monkeypatch)
    t3 = asyncio.create_task(
        current.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("before new")])),
            checkpoint=True,
        )
    )
    await save_started_3.wait()
    create_task = asyncio.create_task(handle_create_session(ctx, session_name="fresh"))
    await asyncio.sleep(0)
    assert not create_task.done()
    release_save_3.set()
    await asyncio.gather(t3, create_task)
    assert "before new" in (current.directory / "history_main.json").read_text(encoding="utf-8")
    manager.close()


@pytest.mark.asyncio
async def test_failed_delete_keeps_session_usable_and_saves_working(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 3: failed rmtree leaves session active and subsequent saves working."""
    import shutil

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    await session.save_history(
        cast("AgentProtocol", _StubAgent(history=[_user_message("old")])), checkpoint=True
    )

    def deny(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("subdirectory in use")

    monkeypatch.setattr(shutil, "rmtree", deny)
    with pytest.raises(PermissionError):
        session.delete()

    assert manager.current_session is session
    assert manager.owns_session(session.info.name)
    assert session.directory.is_dir()

    next_path = await session.save_history(
        cast("AgentProtocol", _StubAgent(history=[_user_message("new after delete failed")])),
        checkpoint=True,
    )
    assert next_path is not None
    assert "new after delete failed" in (session.directory / "history_main.json").read_text(
        encoding="utf-8"
    )
    manager.close()


@pytest.mark.asyncio
async def test_save_freezes_agent_ptc_and_continuation_before_first_await(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 4: history, PTC state, and per-agent continuation are frozen before first await."""
    from fast_agent.session.history_agent import HistoryAgent

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    ptc = SandboxStore()
    await ptc.functions()["store"]("key", "A value")
    agent = _StubAgent(
        history=[_user_message("A history")],
        ptc_store=ptc,
    )
    agent.instruction = "session A instruction"
    hist = HistoryAgent(agent=cast("AgentProtocol", agent), message_history=agent.message_history)

    save_started, release_save = _pause_during_prepare(monkeypatch)
    save_task = asyncio.create_task(
        session.save_history(cast("AgentProtocol", hist), checkpoint=True)
    )
    await save_started.wait()

    # Mutate live agent + PTC store while save is paused in prepare.
    manager.create_session()
    ptc.clear()
    await ptc.functions()["store"]("key", "B value")
    agent.instruction = "session B instruction"
    agent.message_history.append(_user_message("B history"))

    release_save.set()
    await save_task

    history_text = (session.directory / "history_main.json").read_text(encoding="utf-8")
    assert "A history" in history_text
    assert "B history" not in history_text
    ptc_text = (session.directory / ptc_store_filename("main")).read_text(encoding="utf-8")
    assert "A value" in ptc_text
    assert "B value" not in ptc_text
    snapshot = load_session_snapshot(
        json.loads((session.directory / "session.json").read_text(encoding="utf-8"))
    )
    assert snapshot.continuation.agents["main"].resolved_prompt == "session A instruction"
    manager.close()


@pytest.mark.asyncio
async def test_commit_retries_transient_checkpoint_busy_and_raises_on_exhaustion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 5: commit keeps prepared files and retries transient busy; raises after deadline."""
    from fast_agent.session import session_manager as sm_mod
    from fast_agent.session.locking import SessionCheckpointBusyError

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()

    # 1. Transient contention: lock released during retry window -> save succeeds.
    save_started, release_save = _pause_during_prepare(monkeypatch)
    save_task = asyncio.create_task(
        session.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("final turn")])),
            checkpoint=True,
        )
    )
    await save_started.wait()

    lock = manager._locks.auxiliary(session.info.name, "checkpoint", timeout=0)
    lock.acquire()
    try:
        release_save.set()
        await asyncio.sleep(0.03)
        assert not save_task.done()
    finally:
        lock.release()

    saved_path = await save_task
    assert saved_path is not None
    assert "final turn" in (session.directory / "history_main.json").read_text(encoding="utf-8")

    # 2. Persistent contention beyond retry deadline -> raises SessionCheckpointBusyError and cleans staging.
    monkeypatch.undo()
    monkeypatch.setattr(sm_mod, "_COMMIT_LOCK_RETRY_DEADLINE_S", 0.05)
    with manager._locks.checkpoint(session.info.name):
        with pytest.raises(SessionCheckpointBusyError):
            await session.save_history(
                cast("AgentProtocol", _StubAgent(history=[_user_message("dropped turn")])),
                checkpoint=True,
            )
    staging_dir = manager.base_dir / ".staging"
    assert not staging_dir.exists() or list(staging_dir.iterdir()) == []
    manager.close()


@pytest.mark.asyncio
async def test_cancel_during_worker_write_cleans_up_staged_transcript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation after worker starts but before open() must not leak staged transcript."""
    import threading

    from fast_agent.history import history_exporter

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    loop = asyncio.get_running_loop()
    fired = asyncio.Event()
    released = threading.Event()
    worker_done = threading.Event()
    original_cancellable = history_exporter._write_bytes_cancellable
    original_write = history_exporter._write_bytes

    def gated_write(path: str, data: bytes) -> None:
        loop.call_soon_threadsafe(fired.set)
        assert released.wait(2)
        return original_write(path, data)

    def tracked_cancellable(path: str, data: bytes, cancelled: threading.Event) -> None:
        try:
            original_cancellable(path, data, cancelled)
        finally:
            worker_done.set()

    monkeypatch.setattr(history_exporter, "_write_bytes", gated_write)
    monkeypatch.setattr(history_exporter, "_write_bytes_cancellable", tracked_cancellable)

    task = asyncio.create_task(
        session.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("private transcript")])),
            checkpoint=True,
        )
    )
    await fired.wait()
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        released.set()

    assert worker_done.wait(2)
    staging_dir = manager.base_dir / ".staging"
    assert not staging_dir.exists() or list(staging_dir.iterdir()) == []
    manager.close()


@pytest.mark.asyncio
async def test_extensionless_filename_roundtrips_as_delimited_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Suffixless explicit filename keeps delimited text format and round-trips through load_prompt."""
    from pathlib import Path as RealPath

    from fast_agent.mcp.prompts.prompt_load import load_prompt

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    agent = _StubAgent(history=[_user_message("data"), _assistant_message("answer")])
    saved = await session.save_history(cast("AgentProtocol", agent), "transcript", checkpoint=True)
    assert saved is not None
    saved_path = RealPath(saved)
    assert not saved_path.read_text(encoding="utf-8").lstrip().startswith(("[", "{"))
    parsed = load_prompt(saved_path)
    assert [(msg.role, msg.first_text()) for msg in parsed] == [
        ("user", "data"),
        ("assistant", "answer"),
    ]
    manager.close()


@pytest.mark.asyncio
async def test_m4_waiting_save_freezes_agent_state_before_fifo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M4: A save queued behind an active FIFO save must freeze agent state before awaiting."""
    from fast_agent.session.history_agent import HistoryAgent

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    try:
        session_a = manager.create_session()
        live = _StubAgent(history=[_user_message("A history")])
        live.instruction = "instruction in A"
        hist = HistoryAgent(
            agent=cast("AgentProtocol", live),
            message_history=list(live.message_history),
        )
        started, release = _pause_during_prepare(monkeypatch)
        one = asyncio.create_task(session_a.save_history(cast("AgentProtocol", hist)))
        await started.wait()
        two = asyncio.create_task(session_a.save_history(cast("AgentProtocol", hist)))
        await asyncio.sleep(0)
        assert session_a._state.pending_saves == 2
        manager.create_session()
        live.instruction = "private B instruction"
        release.set()
        await asyncio.gather(one, two)
        assert "A history" in (session_a.directory / "history_main.json").read_text(
            encoding="utf-8"
        )
        assert (
            session_a.load_snapshot().continuation.agents["main"].resolved_prompt
            == "instruction in A"
        )
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_m3_released_and_deleted_children_do_not_retain_ptc_stores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3: Releasing children or deleting their parent drops PTC stores and state records."""
    import gc
    import weakref

    from fast_agent.ptc.store import SandboxStore
    from fast_agent.session.snapshot import SessionChildLinkSnapshot

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    try:
        parent = manager.create_session()
        refs: list[weakref.ref[SandboxStore]] = []
        for _ in range(4):
            child = manager.create_child_session(
                parent,
                SessionChildLinkSnapshot(
                    parent_session_id=parent.info.name,
                    parent_agent_name="main",
                    tool_name="subagent",
                ),
            )
            store = SandboxStore()
            await store.functions()["store"]("payload", "x" * 1000)
            refs.append(weakref.ref(store))
            agent = _StubAgent(history=[_user_message("msg")], ptc_store=store)
            await child.save_history(cast("AgentProtocol", agent))
            manager.release_session(child)
            del child, agent, store
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert len(manager._session_states) == 1

        # Deleting parent also drops any live descendant records.
        child2 = manager.create_child_session(
            parent,
            SessionChildLinkSnapshot(
                parent_session_id=parent.info.name,
                parent_agent_name="main",
                tool_name="subagent",
            ),
        )
        store2 = SandboxStore()
        await store2.functions()["store"]("payload", "y" * 1000)
        ref2 = weakref.ref(store2)
        await child2.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("m")], ptc_store=store2))
        )
        del store2
        parent.delete()
        gc.collect()
        assert child2._is_invalidated()
        assert ref2() is None
        assert len(manager._session_states) == 0
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_m1_failed_save_on_displaced_handle_releases_temporary_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1: A temporary lease acquired by a displaced save is released on prepare failure."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    home = tmp_path / ".fast-agent"
    m = SessionManager(cwd=tmp_path, home_override=home, respect_env_override=False)
    n = SessionManager(cwd=tmp_path, home_override=home, respect_env_override=False)
    try:
        a = m.create_session()
        b = m.create_session()
        assert not m.owns_session(a.info.name)

        async def broken(*_args: object, **_kwargs: object) -> str:
            raise OSError("ENOSPC")

        monkeypatch.setattr(HistoryExporter, "save", broken)
        with pytest.raises(OSError, match="ENOSPC"):
            await a.save_history(cast("AgentProtocol", _StubAgent(history=[_user_message("x")])))
        assert m.current_session is b
        assert not m.owns_session(a.info.name)
        assert not n.owned_elsewhere(a.info.name)
        assert a._state.pending_saves == 0
    finally:
        m.close()
        n.close()


@pytest.mark.asyncio
async def test_m1_close_while_save_pending_is_terminal_and_leaves_no_orphan_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1: close() while a save is pending discards cleanly and never reacquires a lease."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    home = tmp_path / ".fast-agent"
    m = SessionManager(cwd=tmp_path, home_override=home, respect_env_override=False)
    n = SessionManager(cwd=tmp_path, home_override=home, respect_env_override=False)
    try:
        a = m.create_session()
        started, release = _pause_during_prepare(monkeypatch)
        task = asyncio.create_task(
            a.save_history(cast("AgentProtocol", _StubAgent(history=[_user_message("final")])))
        )
        await started.wait()
        m.close()
        release.set()
        assert await task is None
        assert m.current_session is None
        assert not m.owns_session(a.info.name)
        assert not n.owned_elsewhere(a.info.name)
    finally:
        m.close()
        n.close()


@pytest.mark.asyncio
async def test_m1_release_during_save_discards_pending_writer_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1: release_session() during a pending save invalidates the writer so it cannot publish."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    home = tmp_path / ".fast-agent"
    m = SessionManager(cwd=tmp_path, home_override=home, respect_env_override=False)
    n = SessionManager(cwd=tmp_path, home_override=home, respect_env_override=False)
    try:
        a = m.create_session_with_id("victim")
        started, release = _pause_during_prepare(monkeypatch)
        task = asyncio.create_task(
            a.save_history(
                cast("AgentProtocol", _StubAgent(history=[_user_message("stale private")]))
            )
        )
        await started.wait()
        m.release_session("victim")
        assert n.delete_session("victim")
        b = n.create_session_with_id("victim")
        n.release_session("victim")
        release.set()
        assert await task is None
        assert not (b.directory / "history_main.json").exists()
        assert m.current_session is None
        assert not m.owns_session("victim")
    finally:
        m.close()
        n.close()


@pytest.mark.asyncio
async def test_m2_delete_if_empty_rechecks_on_disk_custom_history_under_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2: delete_if_empty re-evaluates emptiness from on-disk state, not stale handle info."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    try:
        a1 = manager.create_session_with_id("victim")
        a2 = manager.load_session("victim")
        assert a2 is not None
        await a1.save_history(
            cast("AgentProtocol", _StubAgent(history=[_user_message("real transcript")])),
            "transcript.json",
        )
        manager.create_session()
        assert a2.delete_if_empty() is False
        assert a1.directory.exists()
        assert (a1.directory / "transcript.json").is_file()
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_m6_cancelled_public_export_does_not_unlink_newer_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M6: A late cancelled JSON export worker must never unlink a newer public export."""
    import threading
    from contextlib import suppress

    from fast_agent.history import history_exporter

    path = tmp_path / "export.json"
    done = threading.Event()
    started = threading.Event()
    release = threading.Event()
    real_write = history_exporter._write_bytes
    real_cancellable = history_exporter._write_bytes_cancellable

    def gated_write(p: str, data: bytes) -> None:
        real_write(p, data)
        if b"first export" in data:
            started.set()
            release.wait(5)

    def wrapped_cancellable(p: str, data: bytes, cancelled: threading.Event) -> None:
        try:
            real_cancellable(p, data, cancelled)
        finally:
            if b"first export" in data:
                done.set()

    monkeypatch.setattr(history_exporter, "_write_bytes", gated_write)
    monkeypatch.setattr(history_exporter, "_write_bytes_cancellable", wrapped_cancellable)

    first = asyncio.create_task(
        HistoryExporter.save(
            cast("AgentProtocol", _StubAgent(history=[_user_message("first export")])),
            str(path),
        )
    )
    assert await asyncio.to_thread(started.wait, 4)
    first.cancel()
    with suppress(asyncio.CancelledError):
        await first

    await HistoryExporter.save(
        cast("AgentProtocol", _StubAgent(history=[_user_message("second export")])),
        str(path),
    )
    assert "second export" in path.read_text(encoding="utf-8")

    release.set()
    assert await asyncio.to_thread(done.wait, 4)
    assert path.exists()
    assert "second export" in path.read_text(encoding="utf-8")
