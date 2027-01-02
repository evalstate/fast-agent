"""Session switches must remain usable when a displaced journal cannot close."""

from __future__ import annotations

from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from fast_agent.core.exit_status import ExitStatus, exit_status
from fast_agent.mcp.prompt import Prompt
from fast_agent.session import HandleState, SessionManager
from fast_agent.session.journal.application import read_messages
from fast_agent.session.terminal_pointers import read_terminal_pointer
from tests.support.journal import scripted_agent

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SessionManager]:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    with closing(SessionManager(cwd=tmp_path, home_override=tmp_path / "store")) as manager:
        yield manager


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
@pytest.mark.parametrize("failure", ["detach", "stopped"])
async def test_switch_completes_even_if_displaced_journal_fails(
    manager: SessionManager, monkeypatch: pytest.MonkeyPatch, busy: bool, failure: str
) -> None:
    manager.bind_terminal("terminal", core_id="core")
    previous = manager.create_session_with_id("previous")

    if failure == "detach":

        def fail_commit(*args: object, **kwargs: object) -> None:
            raise OSError("could not persist outgoing terminal attachment")

        monkeypatch.setattr(previous.journal, "commit_sync", fail_commit)
    else:
        # A stopped journal rejects both the terminal detach and the ensuing close.
        monkeypatch.setattr(previous.journal, "_stopped", "outgoing journal stopped")

    status = ExitStatus("auto")
    token = exit_status.set(status)
    with closing(
        SessionManager(cwd=manager.workspace_dir, home_override=manager.home_dir)
    ) as probe:
        try:
            if busy:
                previous.enter_auxiliary_write()
            try:
                current = manager.create_session_with_id("current")
                if busy:
                    assert previous.state is HandleState.DRAINING
                    assert probe.is_session_owned(previous.session_id)
            finally:
                if busy:
                    previous.exit_auxiliary_write()

            assert manager.current_session is current and current.state is HandleState.OPEN
            assert previous.state is HandleState.CLOSED
            assert probe.load_session(previous.session_id, activate=False) is not None
            pointer = read_terminal_pointer("core", "terminal")
            assert pointer is not None and pointer.session_id == current.session_id
            assert status.blockers

            # In particular, a save without explicit identity must not silently
            # target the old DRAINING handle and return without writing.
            async with scripted_agent(enabled=False) as (agent, _):
                message = Prompt.user("saved after switching")
                agent.load_message_history([message])
                assert await manager.save_current_session(agent, checkpoint=True)
                assert read_messages(current.directory, agent.name) == [message]
        finally:
            exit_status.reset(token)


def test_busy_switch_detaches_previous_terminal_before_lease_release(
    manager: SessionManager,
) -> None:
    manager.bind_terminal("terminal", core_id="core")
    previous = manager.create_session_with_id("previous")
    previous.enter_auxiliary_write()
    try:
        current = manager.create_session_with_id("current")
        pointer = read_terminal_pointer("core", "terminal")
        assert pointer is not None and pointer.session_id == current.session_id
        attachment = previous.load_snapshot().execution.terminal_attachment
        assert attachment is not None and not attachment.active
        assert previous.state is HandleState.DRAINING
        assert manager.is_session_owned(previous.session_id)
    finally:
        previous.exit_auxiliary_write()

    assert previous.state is HandleState.CLOSED
    assert not manager.is_session_owned(previous.session_id)
