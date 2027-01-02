"""Native Windows session ownership and persistence."""

from __future__ import annotations

import sys
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from fast_agent.mcp.prompt import Prompt
from fast_agent.session import SessionManager
from fast_agent.session.inspection import inspect_session
from fast_agent.session.journal import checkpoint, local, retention
from fast_agent.session.journal.storage import Journal
from fast_agent.session.locking import SessionBusyError
from fast_agent.session.snapshot import SessionChildLinkSnapshot
from tests.support.journal import scripted_agent
from tests.support.legacy_session import write_legacy_session

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="native Windows journal")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return tmp_path / "store"


def test_manager_does_not_fall_back_to_or_modify_legacy_store(home: Path) -> None:
    source = write_legacy_session(home, home.parent, "same")
    before = {path.name: path.read_bytes() for path in source.iterdir()}

    with closing(SessionManager(cwd=home.parent, home_override=home)) as manager:
        assert manager.format_version == 9
        assert manager.read_session("same") is None
        assert manager.load_session("same") is None
        assert not manager.list_sessions()
        assert manager.create_session_with_id("same").directory.parent.name == "sessions-v9"

    assert {path.name: path.read_bytes() for path in source.iterdir()} == before


@pytest.mark.asyncio
async def test_manager_history_fork_and_reacquisition(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checkpoint, "MIN_COMMITS", 2)
    with (
        closing(SessionManager(cwd=home.parent, home_override=home)) as first,
        closing(SessionManager(cwd=home.parent, home_override=home)) as second,
    ):
        session = first.create_session()
        sid = session.session_id
        assert second.is_session_owned(sid)
        with pytest.raises(SessionBusyError):
            second.load_session(sid)
        with pytest.raises(SessionBusyError):
            Journal.open(home, sid)
        async with scripted_agent(name="main", enabled=False) as (agent, _):
            agent.load_message_history([Prompt.user("hello")])
            assert await session.save_history(agent, checkpoint=True)
        saved = inspect_session(session.directory, workspace=home.parent)
        messages = saved.messages("main")
        assert messages == [Prompt.user("hello")]
        other = second.fork_session(sid)
        assert other is not None
        assert inspect_session(other.directory).messages("main") == saved.messages("main")
        first.release_session(session)
        assert not second.is_session_owned(sid)
        assert local.recover(session.directory).cached_sequence > 0
        loaded = second.load_session(sid, expected_instance=saved.instance)
        assert loaded is not None
        loaded.set_title("updated")
        second.release_session(loaded)
        with retention.reading(session.directory):
            assert not first.delete_session(sid)
        assert first.delete_session(sid)
        assert inspect_session(other.directory).messages("main") == messages


def test_child_lease_fences_parent_deletion(home: Path) -> None:
    with closing(SessionManager(cwd=home.parent, home_override=home)) as manager:
        parent = manager.create_session_with_id("Parent")
        link = SessionChildLinkSnapshot(parent_session_id="Parent", parent_agent_name="main")
        child = manager.create_child_session(parent, link, session_id="kid")
        assert manager.list_child_sessions(parent)[0].session_id == "kid"
        manager.release_session(parent)
        assert not manager.delete_session("Parent")
        manager.release_session(child)
        assert manager.delete_session("Parent")
        assert not child.directory.exists()


def test_ambiguous_names_are_not_session_addresses(home: Path) -> None:
    with closing(SessionManager(cwd=home.parent, home_override=home)) as manager:
        session = manager.create_session_with_id("Chosen")
        for alias in ("CHOSEN", "chosen.", "Chosen ", "CON", "Lpt1.txt", "Chosen:ads", "LATEST"):
            assert manager.load_session(alias) is None
            assert manager.read_session(alias) is None
            assert not manager.delete_session(alias)
            with pytest.raises(ValueError):
                manager.create_session_with_id(alias)
        assert manager.load_session("Chosen") is session
