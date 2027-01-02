"""Contracts for the opt-in standalone adapter, on real Windows volumes."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fast_agent.session.format import session_version
from fast_agent.session.journal import _files, local, retention
from fast_agent.session.journal.records import Batch, Initialized, Ref, Root, Titled
from fast_agent.session.journal.storage import Journal, Uncertain, read_session
from fast_agent.session.locking import SessionBusyError

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="native Windows storage")


def _initial(writer: Journal, data: bytes) -> Batch:
    root = Root(messages=(Ref.of(data),))
    return Batch(
        instance=writer.view.instance, events=(Initialized(agent="a", revision="base", root=root),)
    )


def _title(writer: Journal) -> Batch:
    return Batch(instance=writer.view.instance, events=(Titled(title="second"),))


def test_native_default_rejects_invalid_ids(tmp_path: Path) -> None:
    assert session_version() == 9
    for alias in ("CON", "a" * 32 + ".", "B" * 32, "a" * 32 + ":stream"):
        with pytest.raises(ValueError):
            Journal.open(tmp_path, alias)
    assert not (tmp_path / "sessions-v9").exists()


@pytest.mark.asyncio
async def test_pinned_reader_and_single_owner(tmp_path: Path) -> None:
    home = tmp_path / "📚 journal"
    home.mkdir()
    async with Journal.create(home) as writer:
        sid = writer.session_id
        path = writer.snapshot.path
        with pytest.raises(SessionBusyError):
            Journal.open(home, sid)
        data = b"first"
        await writer.commit(_initial(writer, data), (data,))
        pinned = read_session(home, sid)
        with pinned.reader() as read, retention.reading(path):
            with pytest.raises(retention.Busy), retention.exclusive(path):
                pytest.fail("maintenance acquired a live reader's lock")
            with local.directory(path) as folder, _files.opened(folder, "session.json") as (fd, _):
                assert await writer.commit(_title(writer)) == 2
                # A racing open can check permissions after the switch. The
                # kernel strips inheritance flags from the retired file.
                if sys.platform == "win32":
                    import msvcrt

                    from fast_agent.session.journal import _windows

                    _windows._private(msvcrt.get_osfhandle(fd))
                assert os.read(fd, 4096) == pinned.manifest.encoded()
            assert read(Ref.of(data)) == data
            assert read_session(home, sid) == writer.snapshot
        with retention.exclusive(path), pytest.raises(retention.Busy):
            read_session(home, sid)
    async with Journal.open(home, sid) as reopened:
        assert reopened.snapshot == writer.snapshot
    # Same length, wrong digest. Don't fall back to an older prefix.
    (path / "objects" / Ref.of(data).digest).write_bytes(b"other")
    with pytest.raises(local.CorruptJournal):
        Journal.open(home, sid)


@pytest.mark.asyncio
async def test_incompatible_reader_blocks_switch_but_not_retry(tmp_path: Path) -> None:
    async with Journal.create(tmp_path) as writer:
        data = b"orphan"
        batch = _initial(writer, data)
        before = writer.snapshot
        with (before.path / "session.json").open("rb") as reader:
            with pytest.raises(Uncertain):
                await writer.commit(batch, (data,))
            assert reader.read() == before.manifest.encoded()
            assert writer.snapshot == read_session(tmp_path, writer.session_id) == before
        assert await writer.commit(batch, (data,)) == 1
        assert writer.snapshot.read(Ref.of(data)) == data
        assert await writer.commit(batch, (data,)) == 1


@pytest.mark.asyncio
async def test_failed_final_flush_requires_reconciliation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.create(tmp_path) as writer:
        batch = _title(writer)
        sync = _files.sync

        def fail(folder: _files.Directory) -> None:
            if sys.platform == "win32" and folder.path == writer.snapshot.path:
                raise OSError("simulated flush failure")
            sync(folder)

        with monkeypatch.context() as patch:
            patch.setattr(_files, "sync", fail)
            with pytest.raises(Uncertain):
                await writer.commit(batch)
            assert writer.view.sequence == 0
            assert read_session(tmp_path, writer.session_id).view.sequence == 1
        assert await writer.commit(batch) == 1
        assert read_session(tmp_path, writer.session_id) == writer.snapshot


@pytest.mark.asyncio
async def test_transient_read_sharing_failure_does_not_stop_writer(tmp_path: Path) -> None:
    from fast_agent.session.journal import _windows

    async with Journal.create(tmp_path) as writer:
        batch = _title(writer)
        path = writer.snapshot.path / "session.json"
        handle = _windows._open(path, _windows._READ, 0)
        try:
            with pytest.raises(OSError):
                await writer.commit(batch)
            assert writer.view.sequence == 0
        finally:
            _windows._close(handle)
        assert await writer.commit(batch) == 1
        assert read_session(tmp_path, writer.session_id).view.title == "second"


def test_failed_directory_switch_restores_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.session.journal.storage import _publish_windows

    store = tmp_path / "sessions-v9"
    store.mkdir(mode=0o700)
    reserved, staged = store / "reserved", store / "staged"
    reserved.mkdir()
    staged.mkdir()

    def denied(*args: object) -> None:
        raise OSError(0, "sharing violation", None, 32)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", denied)
        with pytest.raises(OSError):
            _publish_windows(staged, reserved, reserved=True)
    assert not list(reserved.iterdir())
    _publish_windows(staged, reserved, reserved=True)
    assert not staged.exists()


def test_reject_junction_to_another_private_directory(tmp_path: Path) -> None:
    writer = Journal.create(tmp_path)
    writer.close_sync()
    path = writer.snapshot.path
    (path / "objects").rename(path / "other")
    subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/j", "objects", "other"], cwd=path, check=True
    )
    with pytest.raises(local.CorruptJournal):
        read_session(tmp_path, writer.session_id)


def test_reject_additional_grant(tmp_path: Path) -> None:
    writer = Journal.create(tmp_path)
    writer.close_sync()
    pointer = writer.snapshot.path / "session.json"
    subprocess.run(["icacls.exe", str(pointer), "/grant", "*S-1-1-0:R"], check=True)
    with pytest.raises(local.CorruptJournal):
        read_session(tmp_path, writer.session_id)


@pytest.mark.parametrize("name", ["session.json", "objects"])
def test_reject_case_alias(tmp_path: Path, name: str) -> None:
    writer = Journal.create(tmp_path)
    writer.close_sync()
    path = writer.snapshot.path
    (path / name).rename(path / name.upper())
    with pytest.raises(local.CorruptJournal):
        read_session(tmp_path, writer.session_id)


@pytest.mark.asyncio
async def test_live_readers_only_observe_complete_prefixes(tmp_path: Path) -> None:
    async with Journal.create(tmp_path) as writer:

        async def append() -> None:
            for n in range(16):
                await writer.commit(
                    Batch(instance=writer.view.instance, events=(Titled(title=str(n)),))
                )

        async def inspect() -> None:
            seen = 0
            for _ in range(12):
                snapshot = await asyncio.to_thread(read_session, tmp_path, writer.session_id)
                assert seen <= snapshot.view.sequence <= 16
                seen = snapshot.view.sequence

        await asyncio.gather(append(), inspect(), inspect())
        assert writer.view.sequence == 16


def test_reject_lock_alias(tmp_path: Path) -> None:
    writer = Journal.create(tmp_path)
    writer.close_sync()
    lock = next((tmp_path / "sessions-v9" / ".locks").glob("*.owner.lock"))
    os.link(lock, tmp_path / "alias")
    with pytest.raises(ValueError):
        Journal.open(tmp_path, writer.session_id)


def _child(home: Path, sid: str, step: str) -> None:
    """Stop inside the actual FIFO, not during open's identical republish."""
    writer = Journal.open(home, sid)
    original = _files.sync

    def pause(folder: _files.Directory) -> None:
        if sys.platform == "win32":
            which = folder.path.name if folder.path.name != sid else "manifest"
            if step == which:
                (home / "ready").touch()
                time.sleep(60)
        original(folder)

    pytest.MonkeyPatch().setattr(_files, "sync", pause)
    data = b"second commit"
    writer.commit_sync(_initial(writer, data), (data,))
    raise AssertionError("did not reach requested crash point")


@pytest.mark.parametrize("step", ["objects", "journal", "manifest"])
def test_killed_writer_only_exposes_complete_prefix(tmp_path: Path, step: str) -> None:
    first = Journal.create(tmp_path)
    sid = first.session_id
    first.commit_sync(_title(first))
    first.close_sync()
    with subprocess.Popen([sys.executable, __file__, str(tmp_path), sid, step]) as child:
        try:
            deadline = time.monotonic() + 25
            while not (tmp_path / "ready").exists():
                assert child.poll() is None and time.monotonic() < deadline
                time.sleep(0.02)
            with pytest.raises(SessionBusyError):
                Journal.open(tmp_path, sid)
            visible = read_session(tmp_path, sid)
            if step == "manifest":
                assert visible.view.sequence == 2
                assert visible.read(Ref.of(b"second commit")) == b"second commit"
            else:
                assert visible == first.snapshot
        finally:
            child.kill()

    # Process termination can precede release of the kernel byte range.
    deadline = time.monotonic() + 2
    while True:
        try:
            reopened = Journal.open(tmp_path, sid)
            break
        except SessionBusyError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.01)
    try:
        assert reopened.snapshot == visible
    finally:
        reopened.close_sync()


if __name__ == "__main__":
    _child(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
