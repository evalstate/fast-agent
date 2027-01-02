"""Long journals keep history and write fences without an aggregate admission limit."""

from __future__ import annotations

import errno
import os
import shutil
import tracemalloc
from typing import TYPE_CHECKING
from unittest.mock import patch
from uuid import uuid4
from weakref import WeakSet

import pytest

from fast_agent.session.journal import checkpoint, local, maintenance, pressure, wire
from fast_agent.session.journal.records import (
    Batch,
    Initialized,
    Profiled,
    Ref,
    Revised,
    Root,
    Titled,
)
from fast_agent.session.journal.storage import CorruptJournal, Journal

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.session.journal.records import Record

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="private local journal"),
]


@pytest.fixture(autouse=True)
def private_checkpoint_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


async def commit(writer: Journal, event: Record, *objects: bytes) -> int:
    return await writer.commit(Batch(instance=writer.view.instance, events=(event,)), objects)


async def test_continues_past_4096_commits_even_without_a_projection_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checkpoint, "MAX_BYTES", 1)  # the optional full image no longer fits
    message = b"before a typed turn"
    ref = Ref.of(message)
    async with Journal.create(tmp_path) as writer:
        await commit(
            writer, Initialized(agent="a", revision="base", root=Root(messages=(ref,))), message
        )
        pin = writer.snapshot
        await commit(
            writer,
            Revised(
                cursor=writer.view.cursor("a"),
                revision="pending",
                cause="prompt",
                turn="first",
                root=Root(messages=(ref,)),
            ),
        )
        await commit(
            writer,
            Revised(
                cursor=writer.view.cursor("a"),
                revision="complete",
                cause="completed",
                turn="first",
                root=Root(messages=(ref,)),
            ),
        )
        await commit(writer, writer.view.rewind("a", "first"))
        for n in range(writer.view.sequence + 1, 4100):
            assert await commit(writer, Titled(title=str(n))) == n
        assert pin.read(ref) == message  # no automatic cut or invalidated pin
    saved = writer.snapshot
    assert saved.manifest.baseline is None and saved.manifest.depth == 4099
    assert not (saved.path / checkpoint.NAME).exists()
    active: WeakSet[Batch] = WeakSet()
    decode = wire.decode

    def streaming(*args):
        previous, batch, fingerprint = decode(*args)
        active.add(batch)
        assert len(active) <= 2, "recovery retained decoded batches instead of just the index"
        return previous, batch, fingerprint

    with monkeypatch.context() as replay:
        replay.setattr(wire, "decode", streaming)
        assert local.recover(saved.path, use_checkpoint=False) == saved
    with patch.object(wire, "previous", wraps=wire.previous) as walk:
        assert local.recover(saved.path) == saved
        assert walk.call_count < checkpoint.PAGE_COMMITS

    directory = saved.path / "journal"
    pages = sorted(directory.glob("*.index"))
    assert len(pages) == saved.manifest.depth // checkpoint.PAGE_COMMITS
    pages[0].write_bytes(b"damaged optional index")
    assert local.recover(saved.path) == saved
    async with Journal.open(tmp_path, saved.path.name) as resumed:
        assert resumed.view.turns("a", "b1") == ("first",)
        assert not resumed.view.turns("a", "b2")
        assert await commit(resumed, Titled(title="after restart")) == 4100
    assert local.recover(saved.path).view.title == "after restart"

    # Optional indexes never excuse a missing authoritative segment.
    (directory / f"{saved.chain[4].commit_id}.jsonl").unlink()
    with pytest.raises(CorruptJournal):
        local.recover(saved.path)


async def test_verified_replay_past_256_mib_does_not_buffer_object_payloads(tmp_path: Path) -> None:
    mib = 1024**2
    async with Journal.create(tmp_path) as writer:
        for n in range(9):
            payload = bytes([n]) * (32 * mib)
            await commit(writer, Profiled(profile=Ref.of(payload)), payload)
        del payload
    saved = writer.snapshot
    assert saved.retained > 256 * mib

    tracemalloc.start()
    try:
        restored = local.recover(saved.path, use_checkpoint=False)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert restored == saved and len(restored.reachable) == 9
    assert peak < 96 * mib
    async with Journal.open(tmp_path, writer.session_id) as reopened:
        assert await commit(reopened, Titled(title="still writable")) == 10


async def test_index_write_pressure_is_optional_and_guarded_gc_cleans_obsolete_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checkpoint, "PAGE_COMMITS", 2)
    # The index cadence aligns with physical groups for packed journals.
    manifest = wire.Manifest.empty(uuid4().hex, workspace=tmp_path)
    async with Journal._create_new(tmp_path, manifest) as writer:
        await commit(writer, Titled(title="one"))
        with patch.object(checkpoint, "encode_page", side_effect=OSError(errno.EDQUOT, "full")):
            assert await commit(writer, Titled(title="two")) == 2
        assert local.recover(writer.snapshot.path) == writer.snapshot
        await commit(writer, Titled(title="three"))
        await commit(writer, Titled(title="four"))
    path = writer.snapshot.path
    (index,) = (path / "journal").glob("*.index")
    expected = writer.snapshot.manifest
    preview = maintenance.maintain(
        tmp_path, path.name, workspace=tmp_path, expected=expected, dry_run=True
    )
    report = maintenance.maintain(tmp_path, path.name, workspace=tmp_path, expected=expected)
    assert report.reclaimed == preview.reclaimed
    assert not index.exists()
    assert local.recover(path).view.title == "four"


async def test_low_disk_observation_warns_but_does_not_reserve_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sampled = []
    fields = type(shutil.disk_usage(tmp_path))

    def report_full(path: Path):
        sampled.append(path)
        return fields(1024**3, 1024**3, 0)

    monkeypatch.setattr(pressure.shutil, "disk_usage", report_full)
    async with Journal.create(tmp_path) as writer:
        assert await commit(writer, Titled(title="one")) == 1
        assert await commit(writer, Titled(title="two")) == 2
    assert sampled == [writer.snapshot.path.parent]
    (warning,) = [r.message for r in caplog.records if r.name == pressure.__name__]
    assert "disk free 0.0 GiB/1.0 GiB" in warning
