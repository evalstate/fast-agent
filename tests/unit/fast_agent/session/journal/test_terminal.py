"""No hc service, real terminal, or user store is involved in these tests."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from fast_agent.session.journal import local
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.runtime import LocalSession
from fast_agent.session.journal.terminal import active_parent, bind, interrupted, retire
from fast_agent.session.locking import SessionLockStore
from tests.support.journal import scripted_agent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local POSIX journal"),
]
_TERMINAL = ("test-core", "t123")
_OTHER = ("test-core", "t456")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "runtime"))
    for name in ("STATE", "CONFIG", "CACHE", "DATA"):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(tmp_path / name.lower()))
    return tmp_path / ".fast-agent"


@asynccontextmanager
async def _live(home: Path, sid: str | None = None) -> AsyncGenerator[LocalSession]:
    async with scripted_agent(None, enabled=False) as (agent, _):
        scope = (
            LocalSession.create(home, agent, workspace=home.parent)
            if sid is None
            else LocalSession.open(home, sid, agent, workspace=home.parent)
        )
        async with scope as live:
            yield live


async def test_live_lookup_tracks_published_branch_and_cleanly_detaches(home: Path) -> None:
    v8 = home.parent / "runtime/fast-agent/hc-terminals/test-core/t123.json"
    v8.parent.mkdir(parents=True)
    v8.write_bytes(b"legacy pointer")
    assert interrupted(home, *_TERMINAL) is None
    root = home / "sessions-v9/.hc-terminals"
    async with _live(home) as live:
        initial = live.snapshot.manifest
        assert active_parent(home, *_TERMINAL) is None
        assert not root.exists()
        with pytest.raises(RuntimeError, match="exit"):
            with bind(live, *_TERMINAL):
                for path in (root, *root.iterdir()):
                    assert not path.stat().st_mode & 0o077
                target = active_parent(home, *_TERMINAL)
                assert (
                    target and target.session_id == live.session_id and target.cursor == live.cursor
                )
                assert local.read_session(home, live.session_id).manifest == initial
                assert active_parent(home.parent, *_TERMINAL) is None
                assert active_parent(home, "other", "t123") is None
                assert active_parent(home, *_OTHER) is None
                assert interrupted(home, *_TERMINAL) is None
                assert not retire(home, *_TERMINAL, target)
                await live.send("one")
                await live.rewind(1)
                updated = active_parent(home, *_TERMINAL)
                assert updated and updated.cursor == live.cursor != target.cursor
                raise RuntimeError("exit")
        assert active_parent(home, *_TERMINAL) is None
        assert not list(root.iterdir())
    assert interrupted(home, *_TERMINAL) is None
    assert v8.read_bytes() == b"legacy pointer"
    assert not (home / "sessions").exists()


async def test_superseded_close_cannot_detach_a_new_binding(home: Path) -> None:
    async with _live(home) as first, _live(home) as second:
        with ExitStack() as older:
            older.enter_context(bind(first, *_TERMINAL))
            with bind(second, *_TERMINAL):
                older.close()
                current = active_parent(home, *_TERMINAL)
                assert current and current.session_id == second.session_id
        with ExitStack() as older:
            older.enter_context(bind(first, *_TERMINAL))
            with bind(first, *_OTHER):
                assert active_parent(home, *_TERMINAL) is None
                older.close()
                current = active_parent(home, *_OTHER)
                assert current and current.session_id == first.session_id
        with ExitStack() as older:
            older.enter_context(bind(first, *_TERMINAL))
            with bind(first, *_TERMINAL):
                older.close()
                assert active_parent(home, *_TERMINAL) is not None


async def test_damaged_or_foreign_hints_cannot_route_even_if_both_copies_agree(home: Path) -> None:
    async with _live(home) as live:
        with bind(live, *_TERMINAL):
            root = live.snapshot.path.parent / ".hc-terminals"
            pointer = root / "test-core~t123.json"
            sidecar = root / f"{live.session_id}.json"
            original = pointer.read_bytes()
            sidecar.unlink()
            assert active_parent(home, *_TERMINAL) is None
            sidecar.symlink_to(pointer)
            assert active_parent(home, *_TERMINAL) is None
            sidecar.unlink()
            sidecar.write_bytes(original)
            sidecar.chmod(0o600)
            for change in (
                {"store": str(home / "sessions")},
                {"version": 8},
                {"session_dir": str(home.parent)},
                {"session_id": "../escape"},
                {"core_id": "foreign"},
                {"terminal_id": "t456"},
                {"agent": "another"},
                {"instance": "a" * 32},
                {"owner": "b" * 64},
            ):
                data = json.dumps(
                    json.loads(original) | change, sort_keys=True, separators=(",", ":")
                ).encode()
                pointer.write_bytes(data)
                sidecar.write_bytes(data)
                assert active_parent(home, *_TERMINAL) is None, change
            pointer.write_bytes(original)
            sidecar.write_bytes(original)
            assert active_parent(home, *_TERMINAL) is not None
            path = live.snapshot.path
            moved = path.rename(home / "moved")
            path.symlink_to(moved, target_is_directory=True)
            try:
                assert active_parent(home, *_TERMINAL) is None
            finally:
                path.unlink()
                moved.rename(path)


async def test_unsafe_paths_are_not_followed(home: Path) -> None:
    async with _live(home) as live:
        for bad in ("", ".", "..", "../x", "remote/t1", "t1\n"):
            assert interrupted(home, bad, "t1") is None
            with pytest.raises(ValueError), bind(live, "core", bad):
                pytest.fail("unsafe terminal accepted")
        outside = home / "elsewhere"
        outside.mkdir(mode=0o700)
        (live.snapshot.path.parent / ".hc-terminals").symlink_to(outside)
        with pytest.raises(OSError), bind(live, *_TERMINAL):
            pytest.fail("unsafe pointer root accepted")
        assert not list(outside.iterdir())


async def test_failed_pointer_publication_leaves_no_active_attachment(home: Path) -> None:
    async with _live(home) as live:
        root = live.snapshot.path.parent / ".hc-terminals"
        root.mkdir(mode=0o700)
        blocked = root / "test-core~t123.json"
        blocked.mkdir(mode=0o700)
        with pytest.raises(OSError), bind(live, *_TERMINAL):
            pytest.fail("pointer was published")
        assert list(root.iterdir()) == [blocked]
        assert active_parent(home, *_TERMINAL) is None


async def _crash(home: Path) -> None:
    async with _live(home) as first, _live(home) as second:
        with bind(first, *_TERMINAL), bind(second, *_OTHER):
            await first.send("published after binding")
            os.kill(os.getpid(), signal.SIGKILL)


async def test_hard_kill_recovery_and_decline_are_single_use(home: Path) -> None:
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        str(Path(__file__).resolve()),
        str(home),
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, err = await asyncio.wait_for(child.communicate(), timeout=30)
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    assert child.returncode == -signal.SIGKILL, err.decode()
    assert active_parent(home, *_TERMINAL) is None
    target = interrupted(home, *_TERMINAL)
    assert target is not None
    snapshot = local.read_session(home, target.session_id)
    assert target.cursor == snapshot.view.cursor("coder")
    assert snapshot.view.sequence > 1

    locks = SessionLockStore(snapshot.path.parent)
    key = locks.lock_key_for(snapshot.path)
    for name in ("_namespace.lock", f"{key}.owner.json", f"{key}.owner.lock"):
        path = locks.directory / name
        moved = path.rename(home / "hidden")
        try:
            assert interrupted(home, *_TERMINAL) is None
        finally:
            moved.rename(path)

    declined = interrupted(home, *_OTHER)
    assert declined is not None
    assert not retire(home, *_OTHER, target)
    outcomes = await asyncio.gather(
        *(asyncio.to_thread(retire, home, *_OTHER, declined) for _ in range(2))
    )
    assert sorted(outcomes) == [False, True]
    assert interrupted(home, *_OTHER) is None

    legacy = SessionLockStore(home / "sessions")
    lease = legacy.acquire_owner(
        target.session_id, started_at="now", surface="cli", token="unrelated"
    )
    try:
        assert interrupted(home, *_TERMINAL) == target
    finally:
        lease.release()

    async with _live(home, target.session_id) as resumed:
        assert resumed.cursor == target.cursor
        assert active_parent(home, *_TERMINAL) is None
        assert interrupted(home, *_TERMINAL) is None
        assert not retire(home, *_TERMINAL, target)
        root = snapshot.path.parent / ".hc-terminals"
        copied = root / "test-core~t456.json"
        copied.write_bytes((root / "test-core~t123.json").read_bytes())
        copied.chmod(0o600)
        with pytest.raises(Conflict), bind(resumed, *_OTHER, expected=target):
            pytest.fail("foreign recovery")
        copied.unlink()
        with bind(resumed, *_TERMINAL, expected=target):
            assert active_parent(home, *_TERMINAL) is not None
    assert interrupted(home, *_TERMINAL) is None

    # Another picker observed the same cursor, but its claim was consumed.
    async with _live(home, target.session_id) as later:
        assert later.cursor == target.cursor
        with pytest.raises(Conflict), bind(later, *_TERMINAL, expected=target):
            pytest.fail("double resume")


if __name__ == "__main__":
    asyncio.run(_crash(Path(sys.argv[1])))
