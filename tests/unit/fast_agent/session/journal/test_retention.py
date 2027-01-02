"""A tree has one cross-process retention guard, independent of publication."""

from __future__ import annotations

import asyncio
import multiprocessing
import os
import signal
import threading
from typing import TYPE_CHECKING

import pytest

from fast_agent.session.journal import local, packing, retention
from fast_agent.session.journal.records import Batch, Initialized, Ref, Revised, Root, Titled
from fast_agent.session.journal.storage import Journal

if TYPE_CHECKING:
    from multiprocessing.synchronize import Event
    from pathlib import Path

pytestmark = pytest.mark.skipif(os.name != "posix", reason="local POSIX journal")


@pytest.fixture(autouse=True)
def private_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


def _directory(base: Path, *parts: str) -> Path:
    for part in parts:
        base /= part
        base.mkdir(mode=0o700)
    return base


def _pin(path: Path, ready: Event) -> None:
    snapshot = local.read_session(path.parent.parent, path.name)
    with snapshot.reader():
        assert snapshot.view.title == "before"
        ready.set()
        threading.Event().wait(timeout=60)  # killed by the parent while pinned


@pytest.mark.asyncio
async def test_killed_reader_releases_guard_without_blocking_publication(tmp_path: Path) -> None:
    async with Journal.create(tmp_path) as writer:
        path = writer.snapshot.path
        await writer.commit(Batch(instance=writer.view.instance, events=(Titled(title="before"),)))
        ctx = multiprocessing.get_context("spawn")
        ready = ctx.Event()
        reader = ctx.Process(target=_pin, args=(path, ready))
        reader.start()
        try:
            assert await asyncio.to_thread(ready.wait, 20)
            with retention.reading(path):
                await writer.commit(
                    Batch(instance=writer.view.instance, events=(Titled(title="after"),))
                )
                assert local.recover(path).view.title == "after"
            with pytest.raises(retention.Busy), retention.exclusive(path):
                pytest.fail("a different process still holds a reader")
        finally:
            reader.kill()
            reader.join(timeout=10)
        assert reader.exitcode == -signal.SIGKILL
        with retention.exclusive(path):
            assert retention.sweep(writer.snapshot) == retention.Sweep(0, 0)


def test_guard_covers_both_child_layouts_but_not_siblings(tmp_path: Path) -> None:
    top = _directory(tmp_path, "sessions-v9", "Run-1._" + "x" * 193)
    child = _directory(top, "children", "sessions-v9", "task")
    nested = _directory(child, "children", "sub-task")
    other = _directory(top.parent, "another")
    with retention.reading(nested), retention.reading(child), retention.exclusive(other):
        with pytest.raises(retention.Busy), retention.exclusive(top):
            pytest.fail("maintenance bypassed a descendant")
    with retention.exclusive(top):
        with pytest.raises(retention.Busy), retention.reading(nested):
            pytest.fail("a descendant bypassed maintenance")
        with pytest.raises(retention.Busy), retention.exclusive(child):
            pytest.fail("a second maintainer entered the same tree")
    children = top / "children"
    children.symlink_to(children.rename(tmp_path / "moved"), target_is_directory=True)
    with pytest.raises(OSError), retention.reading(nested):
        pytest.fail("followed a symlink in the session tree")


@pytest.mark.parametrize("unsafe", ["symlink", "hardlink", "public", "fifo"])
def test_lock_must_be_private_regular_and_unaliased(tmp_path: Path, unsafe: str) -> None:
    path = _directory(tmp_path, "sessions-v9", "session")
    retention.prepare(path)
    (lock,) = (item for item in path.parent.iterdir() if item != path)
    assert lock.is_file() and not lock.stat().st_mode & 0o077
    original = lock.rename(tmp_path / "original")
    if unsafe == "symlink":
        lock.symlink_to(original)
    elif unsafe == "hardlink":
        lock.hardlink_to(original)
    elif unsafe == "public":
        lock.touch()
        lock.chmod(0o644)
    else:
        os.mkfifo(lock, 0o600)
    for guard in (retention.reading, retention.exclusive):
        with pytest.raises((OSError, ValueError)), guard(path):
            pytest.fail("unsafe retention lock")


def _write(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    path.chmod(0o600)


@pytest.mark.asyncio
async def test_sweep_keeps_displaced_branch_and_only_unlinks_known_orphans(tmp_path: Path) -> None:
    async with Journal.create(tmp_path) as writer:
        instance = writer.view.instance
        path = writer.snapshot.path
        initial = Initialized(agent="a", revision="base", root=Root())
        await writer.commit(Batch(instance=instance, events=(initial,)))
        stale = writer.snapshot
        message = b"original branch only"
        ref = Ref.of(message)
        for cause in ("prompt", "completed"):
            revision = Revised(
                cursor=writer.view.cursor("a"),
                revision=cause,
                cause=cause,
                turn="one",
                root=Root(messages=(ref,)),
            )
            await writer.commit(Batch(instance=instance, events=(revision,)), (message,))
        await writer.commit(Batch(instance=instance, events=(writer.view.rewind("a", "one"),)))
        assert not writer.view.root("a").messages
        assert writer.view.root("a", "b1").messages == (ref,)

        journal, objects = path / "journal", path / "objects"
        baselines = path / "baselines"
        baselines.mkdir(mode=0o700, exist_ok=True)
        orphans = (
            journal / ("a" * 32 + ".pack"),
            journal / ("b" * 32 + ".jsonl"),
            objects / Ref.of(b"orphan").digest,
            baselines / Ref.of(b"orphan").digest,
        )
        for orphan in orphans:
            _write(orphan, b"orphan")
        stage = _directory(path.parent, ".stage-abcdef12") / ".journal.abc.tmp"
        _write(stage, b"live staging")
        unknown = journal / "notes.jsonl"
        _write(unknown, b"unrelated")
        link = objects / ("c" * 64)
        link.symlink_to(stage)
        subdir = _directory(objects, "d" * 64)

        with retention.exclusive(path):
            with pytest.raises(ValueError, match="stale"):
                retention.sweep(stale)
            estimate = retention.sweep(writer.snapshot, dry_run=True)
            assert estimate == retention.Sweep(4, 24)
            assert all(p.read_bytes() == b"orphan" for p in orphans)
            assert retention.sweep(writer.snapshot) == estimate
            assert not any(p.exists() for p in orphans)
            assert retention.sweep(writer.snapshot) == retention.Sweep(0, 0)
        assert link.is_symlink() and link.read_bytes() == b"live staging"
        assert subdir.is_dir() and unknown.read_bytes() == b"unrelated"
        restored = local.recover(path, use_checkpoint=False)
        assert restored == writer.snapshot
        assert restored.read(ref) == message


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect", ["store", "objects"])
async def test_sweep_refuses_redirected_storage_before_first_unlink(
    tmp_path: Path, redirect: str
) -> None:
    async with Journal.create(tmp_path) as writer:
        path = writer.snapshot.path
        orphan = path / "journal" / ("a" * 32 + ".jsonl")
        target = path / "objects" / Ref.of(b"other").digest
        _write(orphan, b"orphan")
        _write(target, b"other")
        with retention.exclusive(path):
            directory = path.parent if redirect == "store" else path / "objects"
            outside = directory.rename(tmp_path / "outside")
            directory.symlink_to(outside, target_is_directory=True)
            try:
                with pytest.raises(OSError):
                    retention.sweep(writer.snapshot)
            finally:
                directory.unlink()
                outside.rename(directory)
        assert orphan.read_bytes() == b"orphan" and target.read_bytes() == b"other"


@pytest.mark.asyncio
async def test_sweep_reclaims_only_loose_copies_covered_by_a_pack(tmp_path: Path) -> None:

    pytest.importorskip("compression.zstd")
    async with Journal.create(tmp_path, packed=True) as writer:
        for n in range(packing.WIDTH + 1):
            await writer.commit(
                Batch(instance=writer.view.instance, events=(Titled(title=str(n)),))
            )
        snapshot = writer.snapshot
        directory = snapshot.path / "journal"
        (pack,) = directory.glob("*.pack")
        tail = directory / (snapshot.chain[-1].commit_id + ".jsonl")
        with retention.exclusive(snapshot.path):
            assert retention.sweep(snapshot).files == packing.WIDTH - 1
        assert set(directory.iterdir()) == {pack, tail, pack.with_suffix(".index")}
        assert local.recover(snapshot.path, use_checkpoint=False) == snapshot
