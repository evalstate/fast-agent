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
