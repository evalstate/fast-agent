"""Interrupt real pack publication while the old loose prefix is still readable."""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import sys
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio

from fast_agent.session.journal import local, wire
from fast_agent.session.journal.packing import WIDTH
from fast_agent.session.journal.records import Batch, Ref, Titled
from fast_agent.session.journal.storage import Journal, Paused, Uncertain, read_session

if TYPE_CHECKING:
    from fast_agent.session.journal.local import Snapshot

pytest.importorskip("compression.zstd")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="POSIX kill and directory durability"),
]


def _title(snapshot: Snapshot, n: int) -> Batch:
    return Batch(instance=snapshot.view.instance, events=(Titled(title=str(n)),))


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def seed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # Pay for the initial 63 durable commits once. Each test gets its own files and lease.
    async with Journal.create(tmp_path_factory.mktemp("seed"), packed=True) as writer:
        for n in range(1, WIDTH):
            assert await writer.commit(_title(writer.snapshot, n)) == n
        return writer.snapshot.path


@pytest.fixture
def before(workspace: Path, seed: Path) -> Snapshot:
    shutil.copytree(seed, local.location(workspace, seed.name, create=True))
    return read_session(workspace, seed.name)


def _loose(path: Path) -> dict[str, tuple[int, int]]:
    # Check inode and modification time, not just the contents after a possible rewrite.
    files = {}
    for segment in (path / "journal").glob("*.jsonl"):
        info = segment.stat()
        files[segment.name] = (info.st_ino, info.st_mtime_ns)
    assert len(files) == WIDTH - 1
    return files


def _assert_packed(before: Snapshot, batch: Batch, after: Snapshot) -> None:
    assert after.view == before.view.apply(batch)
    assert after.chain[:-1] == before.chain
    tip = after.manifest.tip
    assert tip is not None and tip.pack is not None
    pack = after.path / "journal" / (tip.commit_id + ".pack")
    assert Ref.of(pack.read_bytes()) == tip.pack
    assert not pack.with_suffix(".jsonl").exists()


def _interrupt(m: pytest.MonkeyPatch, writer: Journal, point: str, *, kill: bool) -> None:
    """Use actual file identities, independent of the number of staging fsyncs."""
    path = writer.snapshot.path
    journal = (path / "journal").stat().st_ino
    folder = path.stat().st_ino
    synced: set[int] = set()
    fsync, link, replace, acknowledge = os.fsync, os.link, os.replace, writer._acknowledge
    read_file = local.read_file

    def trip(step: str) -> None:
        if point == step:
            if kill:
                os.kill(os.getpid(), signal.SIGKILL)
            raise OSError(f"interrupted at {step}")

    def read(parent: int, name: str, maximum: int, expected: Ref | None = None) -> bytes:
        if name.endswith(".jsonl"):
            trip("source-read")
        return read_file(parent, name, maximum, expected)

    def flush(fd: int) -> None:
        fsync(fd)
        inode = os.fstat(fd).st_ino
        synced.add(inode)
        trip({journal: "journal-sync", folder: "session-sync"}.get(inode, "stage"))

    def publish_pack(source: Path, name: str, *, dst_dir_fd: int) -> None:
        assert name.endswith(".pack") and source.stat().st_ino in synced
        synced.discard(journal)
        trip("link")
        link(source, name, dst_dir_fd=dst_dir_fd)
        trip("linked")

    def publish_manifest(source: Path, name: str, *, dst_dir_fd: int) -> None:
        assert name == "session.json" and source.stat().st_ino in synced and journal in synced
        synced.discard(folder)
        trip("replace")
        replace(source, name, dst_dir_fd=dst_dir_fd)
        trip("replaced")

    def ack(prepared: Snapshot) -> None:
        assert folder in synced
        trip("ack")
        acknowledge(prepared)
        trip("acknowledged")

    m.setattr(local, "read_file", read)
    m.setattr(os, "fsync", flush)
    m.setattr(os, "link", publish_pack)
    m.setattr(os, "replace", publish_manifest)
    m.setattr(writer, "_acknowledge", ack)


async def _child() -> None:
    _, home, sid, raw, point = sys.argv
    writer = Journal.open(Path(home), sid)
    _interrupt(pytest.MonkeyPatch(), writer, point, kill=True)
    await writer.commit(Batch.model_validate_json(raw))
    raise RuntimeError(f"writer never crossed {point}")


@pytest.mark.parametrize(
    "point", ["stage", "linked", "journal-sync", "replaced", "session-sync", "acknowledged"]
)
async def test_killed_pack_writer_reopens_one_generation(
    workspace: Path, before: Snapshot, point: str
) -> None:
    batch = _title(before, WIDTH)
    sid = before.manifest.session_id
    loose = _loose(before.path)
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        str(Path(__file__).resolve()),
        str(workspace),
        sid,
        batch.model_dump_json(),
        point,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, err = await asyncio.wait_for(child.communicate(), timeout=30)
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    assert child.returncode == -signal.SIGKILL, err.decode()

    published = point in ("replaced", "session-sync", "acknowledged")
    visible = read_session(workspace, sid)
    if published:
        _assert_packed(before, batch, visible)
    else:
        assert visible == before
    assert _loose(before.path) == loose
    # An orphan pack cannot select the new tip. A published one must not be rebuilt.
    async with Journal.open(workspace, sid) as recovered:
        assert recovered.snapshot == visible
        assert await recovered.commit(batch) == WIDTH
        if published:
            assert recovered.snapshot == visible
    _assert_packed(before, batch, read_session(workspace, sid))
    assert _loose(before.path) == loose


@pytest.mark.parametrize(
    "point",
    ["source-read", "stage", "link", "journal-sync", "replace", "replaced", "session-sync", "ack"],
)
async def test_pack_fault_blocks_followers_until_exact_retry(
    workspace: Path, before: Snapshot, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    async with Journal.open(workspace, before.manifest.session_id) as writer:
        batch = _title(before, WIDTH)
        loose = _loose(before.path)
        published = point in ("replaced", "session-sync", "ack")
        uncertain = published or point == "replace"
        with monkeypatch.context() as m:
            _interrupt(m, writer, point, kill=False)
            with pytest.raises(Uncertain if uncertain else OSError):
                await writer.commit(batch)
        assert writer.snapshot == before
        assert _loose(before.path) == loose
        visible = read_session(workspace, writer.session_id)
        if published:
            _assert_packed(before, batch, visible)
        else:
            assert visible == before
        with pytest.raises(Uncertain if uncertain else Paused):
            await writer.commit(_title(before, WIDTH + 1))

        assert await writer.retry() == WIDTH
        if published:
            assert writer.snapshot == visible
        assert writer.snapshot == read_session(workspace, writer.session_id)
        _assert_packed(before, batch, writer.snapshot)
        assert _loose(before.path) == loose
        assert await writer.commit(_title(before, WIDTH + 1)) == WIDTH + 1
        assert await writer.commit(batch) == WIDTH
        assert read_session(workspace, writer.session_id).view.title == str(WIDTH + 1)


async def test_reader_pinned_before_pack_finishes_on_original_loose_files(
    workspace: Path, before: Snapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.open(workspace, before.manifest.session_id) as writer:
        batch = _title(before, WIDTH)
        loose = _loose(before.path)
        pinned, resume = Event(), Event()
        read_manifest = local.read_manifest

        def pause(folder: int, session_id: str) -> wire.Manifest:
            manifest = read_manifest(folder, session_id)
            pinned.set()
            assert resume.wait(10), "reader was not released"
            return manifest

        async with asyncio.TaskGroup() as group:
            try:
                with monkeypatch.context() as m:
                    m.setattr(local, "read_manifest", pause)
                    reader = group.create_task(
                        asyncio.to_thread(read_session, workspace, writer.session_id)
                    )
                    assert await asyncio.to_thread(pinned.wait, 5)
                assert await writer.commit(batch) == WIDTH
                _assert_packed(before, batch, read_session(workspace, writer.session_id))
            finally:
                resume.set()
        assert reader.result() == before
        assert _loose(before.path) == loose


if __name__ == "__main__":
    asyncio.run(_child())
