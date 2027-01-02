"""Native Windows tests; no hc service or real terminal required."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from fast_agent.cli.runtime.hc_recovery import resolve_hc_parent_session
from fast_agent.session import SessionManager
from fast_agent.session.journal.terminal import active_parent, bind, interrupted
from fast_agent.session.terminal_pointers import (
    read_terminal_pointer,
    remove_terminal_pointer,
    write_terminal_pointer,
)
from tests.unit.fast_agent.session.journal.test_terminal import _live
from tests.unit.fast_agent.session.test_hc_child_sessions import worker_request as worker_request

if TYPE_CHECKING:
    from fast_agent.cli.runtime.run_request import AgentRunRequest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="native Windows journal")
_TERMINAL = ("core-xyz", "t1")


@pytest.fixture(autouse=True)
def runtime_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


def test_parent_requires_current_lease(worker_request: AgentRunRequest) -> None:
    with closing(SessionManager(home_override=worker_request.home)) as manager:
        parent = manager.create_session()
        manager.bind_terminal("t1", core_id="core-xyz")
        pointer = read_terminal_pointer(*_TERMINAL)
        target = resolve_hc_parent_session(worker_request)
        assert pointer and target and target.parent_session_dir == parent.directory
        assert target.instance == pointer.instance and target.owner_digest == pointer.owner_digest
        assert write_terminal_pointer(replace(pointer, owner_digest="a" * 64))
        assert resolve_hc_parent_session(worker_request) is None
        assert write_terminal_pointer(pointer)
        assert resolve_hc_parent_session(worker_request) == target
        owner = next((manager.base_dir / ".locks").glob("*.owner.json"))
        subprocess.run(["icacls.exe", str(owner), "/grant", "*S-1-1-0:R"], check=True)
        assert resolve_hc_parent_session(worker_request) is None


def test_displaced_owner_cannot_unlink_new_binding(tmp_path: Path) -> None:
    home = tmp_path / ".fast-agent"
    with (
        closing(SessionManager(home_override=home)) as displaced,
        closing(SessionManager(home_override=home)) as manager,
    ):
        displaced.create_session()
        displaced.bind_terminal("t1", core_id="core-xyz")
        session = manager.create_session()
        manager.bind_terminal("t1", core_id="core-xyz")
        displaced.close_terminal_binding_cleanly()
        pointer = read_terminal_pointer(*_TERMINAL)
        assert pointer and pointer.instance == session.journal.view.instance
        manager.close_terminal_binding_cleanly()
        assert read_terminal_pointer(*_TERMINAL) is None


def test_runtime_junction_blocks_read_replace_and_cleanup(tmp_path: Path) -> None:
    with closing(SessionManager(home_override=tmp_path / ".fast-agent")) as manager:
        session = manager.create_session()
        manager.bind_terminal("t1", core_id="core-xyz")
        pointer = read_terminal_pointer(*_TERMINAL)
        assert pointer
        root = tmp_path / "run/fast-agent"
        moved = (root / "hc-terminals").rename(root / "other")
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/j", "hc-terminals", "other"], cwd=root, check=True
        )
        saved = moved / "core-xyz/t1.json"
        before = saved.read_bytes()
        assert read_terminal_pointer(*_TERMINAL) is None
        assert write_terminal_pointer(replace(pointer, agent_name="other")) is None
        remove_terminal_pointer(
            *_TERMINAL,
            expected_session_id=session.session_id,
            expected_instance=pointer.instance,
            expected_owner_digest=pointer.owner_digest,
        )
        manager.close_terminal_binding_cleanly()
        assert saved.read_bytes() == before
        assert manager.owns_session(session)


async def _crash(home: Path) -> None:
    async with _live(home) as live:
        with bind(live, *_TERMINAL):
            os._exit(19)  # bypass both pointer cleanup and owner.release()


@pytest.mark.asyncio
async def test_standalone_hard_exit_and_claim(tmp_path: Path) -> None:
    home = tmp_path / ".fast-agent"
    child = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, str(Path(__file__).resolve()), str(home)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        timeout=30,
        check=False,
    )
    assert child.returncode == 19
    deadline = time.monotonic() + 2
    while (target := interrupted(home, *_TERMINAL)) is None:
        assert time.monotonic() < deadline
        await asyncio.sleep(0.01)
    assert active_parent(home, *_TERMINAL) is None
    async with _live(home, target.session_id) as live:
        assert interrupted(home, *_TERMINAL) is None
        with bind(live, *_TERMINAL, expected=target):
            current = active_parent(home, *_TERMINAL)
            assert current and current.cursor == live.cursor
            assert active_parent(home, "CORE-XYZ", "t1") is None
        assert active_parent(home, *_TERMINAL) is None
    assert interrupted(home, *_TERMINAL) is None


if __name__ == "__main__":
    asyncio.run(_crash(Path(sys.argv[1])))
