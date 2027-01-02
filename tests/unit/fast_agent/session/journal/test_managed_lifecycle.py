"""The default owner must not confuse public IDs, handles or durable generations."""

from __future__ import annotations

import os
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from fast_agent.mcp.prompt import Prompt
from fast_agent.session import HandleState, SessionClosedError, SessionManager
from fast_agent.session.journal import checkpoint, local
from fast_agent.session.journal.host import JournalHost
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.locking import SessionCheckpointBusyError
from fast_agent.session.terminal_pointers import read_terminal_pointer
from tests.support.journal import scripted_agent

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX journal")


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SessionManager]:
    monkeypatch.delenv("FAST_AGENT_SESSION_FORMAT", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    with closing(SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent")) as mgr:
        assert mgr.format_version == 9
        yield mgr


@pytest.mark.asyncio
async def test_failed_terminal_detach_is_retryable_without_unlocking(
    manager: SessionManager,
) -> None:
    manager.bind_terminal("term", core_id="core")
    session = manager.create_session()
    pointer = read_terminal_pointer("core", "term")
    assert pointer is not None and session.journal is not None
    assert pointer.instance == session.journal.view.instance
    with closing(
        SessionManager(cwd=manager.workspace_dir, home_override=manager.home_dir)
    ) as probe:
        with manager._locks.checkpoint(session.directory):
            with pytest.raises(SessionCheckpointBusyError):
                manager.close_terminal_binding_cleanly()
            with pytest.raises(SessionCheckpointBusyError):
                await session.close_cleanly()
            assert probe.is_session_owned(session.session_id)
            with_lease = probe.read_session(session.session_id)
            assert with_lease is not None
            active = with_lease.snapshot.execution.terminal_attachment
            assert active is not None and active.active
            assert read_terminal_pointer("core", "term") == pointer
        await session.close_cleanly()
        assert session.state is HandleState.CLOSED
        assert not probe.is_session_owned(session.session_id)
        detached = probe.read_session(session.session_id)
        assert detached is not None
        inactive = detached.snapshot.execution.terminal_attachment
        assert inactive is not None and not inactive.active
        assert read_terminal_pointer("core", "term") is None


def test_reused_id_is_not_the_same_handle_or_selection(manager: SessionManager) -> None:
    sid = "recyclable"
    original = manager.create_session_with_id(sid)
    selected = manager.read_session(sid)
    assert selected is not None and selected.instance is not None
    manager.release_session(original)
    reloaded = manager.load_session(sid, expected_instance=selected.instance)
    assert reloaded is not None
    assert manager.get_owned_session(original) is None
    assert not manager.owns_session(original)
    assert manager.get_owned_session(selected) is reloaded
    manager.release_session(original)
    assert manager.current_session is reloaded
    with pytest.raises(SessionClosedError):
        manager.set_current_session(original)
    manager.release_session(reloaded)
    assert manager.delete_session(sid)

    other = manager.create_session_with_id(sid)
    assert manager.get_owned_session(selected) is None
    assert not manager.owns_session(selected)
    manager.release_session(selected)
    assert manager.load_session(sid, expected_instance=selected.instance) is None
    assert manager.current_session is other
    manager.release_session(other)
    before = (other.directory / "session.json").read_bytes()
    assert manager.load_session(sid, expected_instance=selected.instance) is None
    assert manager.patch_unowned(selected, lambda _: pytest.fail("stale patch")) is None
    with pytest.raises(ValueError, match="replaced"):
        manager.fork_session(selected)
    assert not manager.is_session_owned(sid)
    assert (other.directory / "session.json").read_bytes() == before


def test_symlinked_generated_id_cannot_redirect_creation(
    manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = manager.workspace_dir / "outside"
    (manager.base_dir / "untrusted").symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(manager, "_generate_session_id", lambda: "untrusted")
    with pytest.raises(ValueError, match="canonical"):
        manager.create_session()
    assert not target.exists()


def test_dedicated_selector_never_adopts_a_full_host_session(manager: SessionManager) -> None:
    ordinary = manager.create_session_with_id("a" * 32)
    manager.release_session(ordinary)
    host = JournalHost(manager.home_dir, manager.workspace_dir, model="passthrough")
    assert not host.list_sessions().sessions
    with pytest.raises(FileNotFoundError):
        host.read("latest")
    with pytest.raises(Conflict, match="normal --resume"):
        host.read(ordinary.session_id)


@pytest.mark.asyncio
async def test_release_session_checkpoints_idle_journal_and_nonempty_delete_skips_recover(
    manager: SessionManager, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checkpoint, "MIN_COMMITS", 3)
    session = manager.create_session()
    async with scripted_agent(name="main", enabled=False) as (agent, _):
        agent.load_message_history([Prompt.user("hi")])
        assert await session.save_history(agent, checkpoint=True)
    session.set_title("t1")
    session.set_title("t2")
    assert session.journal is not None
    seq = session.journal.view.sequence

    with monkeypatch.context() as mp:
        mp.setattr(local, "recover", lambda *a, **kw: pytest.fail("unexpected full recover"))
        assert not session.delete_if_empty()

    encode = checkpoint.encode

    def check_admission(snapshot: local.Snapshot) -> bytes | None:
        # The writer must not leave a slot open during a slow checkpoint.
        with pytest.raises(SessionClosedError):
            session.enter_auxiliary_write()
        return encode(snapshot)

    monkeypatch.setattr(checkpoint, "encode", check_admission)
    manager.release_session(session)
    assert session.state is HandleState.CLOSED and not manager.is_session_owned(session.session_id)
    cache = session.directory / checkpoint.NAME
    assert cache.is_file()
    assert local.recover(session.directory).cached_sequence == seq

    key = tmp_path / "state" / "fast-agent" / "journal-checkpoint.key"
    key.write_bytes(b"\x01" * 32)
    old_key = local.recover(session.directory)
    assert old_key.cached_sequence == 0 and old_key.view.sequence == seq

    cache.unlink()
    deleted = local.recover(session.directory)
    assert deleted.cached_sequence == 0 and deleted.view.sequence == seq


def test_release_skips_checkpoint_for_abort_busy_pending_stopped_and_releases_on_error(
    manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checkpoint, "MIN_COMMITS", 3)

    def _due():
        s = manager.create_session()
        s.set_title("a")
        s.set_title("b")
        return s

    aborted = _due()
    aborted.abort()
    assert (
        aborted.state is HandleState.CLOSED and not (aborted.directory / checkpoint.NAME).exists()
    )

    busy = _due()
    assert busy._gate.enter_aux_op()
    manager.release_session(busy)
    busy._gate.exit_aux_op()
    assert busy.state is HandleState.CLOSED and not (busy.directory / checkpoint.NAME).exists()

    pending = _due()
    with manager._locks.checkpoint(pending.directory), pytest.raises(SessionCheckpointBusyError):
        pending.set_title("uncommitted")
    manager.release_session(pending)
    assert (
        pending.state is HandleState.CLOSED and not (pending.directory / checkpoint.NAME).exists()
    )
    assert local.recover(pending.directory).view.title == "b"

    stopped = _due()
    assert stopped.journal is not None
    stopped.journal._stopped = "stopped"
    manager.release_session(stopped)
    assert (
        stopped.state is HandleState.CLOSED and not (stopped.directory / checkpoint.NAME).exists()
    )

    broken = _due()
    monkeypatch.setattr(checkpoint, "encode", lambda _: (_ for _ in ()).throw(RuntimeError("boom")))
    manager.release_session(broken)
    assert broken.state is HandleState.CLOSED and not manager.is_session_owned(broken.session_id)
    assert not (broken.directory / checkpoint.NAME).exists()
