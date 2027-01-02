"""Packed groups are authoritative even across a disposable checkpoint boundary."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from fast_agent.session.journal import checkpoint, local, packing, wire
from fast_agent.session.journal.records import Batch, Initialized, Ref, Root, Titled
from fast_agent.session.journal.storage import CorruptJournal, Journal

if TYPE_CHECKING:
    from pathlib import Path

zstd = pytest.importorskip("compression.zstd")
pytestmark = pytest.mark.skipif(os.name != "posix", reason="private local journal")


@pytest.fixture(autouse=True)
def private_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


async def titles(writer: Journal, through: int) -> None:
    for n in range(writer.view.sequence + 1, through + 1):
        await writer.commit(Batch(instance=writer.view.instance, events=(Titled(title=str(n)),)))


def pack_file(snapshot: local.Snapshot) -> Path:
    tip = snapshot.chain[-1]
    assert tip.pack is not None
    return snapshot.path / "journal" / (tip.commit_id + ".pack")


def rejected(path: Path) -> None:
    for cached in (True, False):
        with pytest.raises(CorruptJournal):
            local.recover(path, use_checkpoint=cached)


@pytest.mark.asyncio
async def test_cannot_lease_packed_journal_after_losing_codec(tmp_path: Path) -> None:
    async with Journal.create(tmp_path, packed=True) as packed:
        await titles(packed, 1)
    with patch.dict(sys.modules, {"compression": None, "compression.zstd": None}):
        with pytest.raises(NotImplementedError):
            Journal.open(tmp_path, packed.session_id)


@pytest.mark.asyncio
async def test_pinned_readers_keep_their_loose_prefix_but_new_readers_only_use_pack(
    tmp_path: Path,
) -> None:
    async with Journal.create(tmp_path, packed=True) as writer:
        await titles(writer, 63)
        pinned = writer.snapshot
        await titles(writer, 64)
    sealed = writer.snapshot
    assert sealed.manifest.version == 9 and sealed.manifest.layout == "zstd-64"
    pack = pack_file(sealed)
    tip = sealed.chain[-1]
    loose_tail = pack.with_suffix(".jsonl")
    assert not loose_tail.exists()
    blob = pack.read_bytes()
    assert Ref.of(blob) == tip.pack
    raw = zstd.decompress(blob)
    tail = raw[-tip.segment.size :]
    assert Ref.of(tail) == tip.segment
    originals = [pack.parent / (item.commit_id + ".jsonl") for item in pinned.chain]
    assert raw == b"".join(path.read_bytes() for path in originals) + tail

    # A reader that pinned before publication can still follow every original file.
    with patch.object(local, "read_manifest", return_value=pinned.manifest):
        assert local.recover(pinned.path) == pinned
    with patch.object(os, "open", wraps=os.open) as opened:
        cached = local.recover(sealed.path)
        assert cached.cached_sequence == 64
        assert cached == sealed == local.recover(sealed.path, use_checkpoint=False)
    assert not any(str(call.args[0]).endswith(".jsonl") for call in opened.call_args_list)

    # Even a complete, valid loose chain is not a fallback for lost packed media.
    loose_tail.write_bytes(tail)
    loose_tail.chmod(0o600)
    pack.chmod(0o644)
    rejected(sealed.path)
    pack.chmod(0o600)
    moved = pack.rename(pack.with_suffix(".other"))
    pack.symlink_to(moved)
    rejected(sealed.path)
    pack.unlink()
    rejected(sealed.path)


@pytest.mark.asyncio
async def test_sealing_rechecks_previously_acknowledged_loose_bytes(tmp_path: Path) -> None:
    writer = Journal.create(tmp_path, packed=True)
    try:
        await titles(writer, 63)
        before = writer.snapshot
        journal = before.path / "journal"
        old = journal / (before.chain[7].commit_id + ".jsonl")
        old.write_bytes(old.read_bytes()[:-1] + b"!")
        with pytest.raises(CorruptJournal):
            await titles(writer, 64)
        assert writer.snapshot == before
        assert (before.path / "session.json").read_bytes() == before.manifest.encoded()
        assert not any(journal.glob("*.pack"))
    finally:
        await writer.aclose(abort=True)


@pytest.mark.asyncio
async def test_group_too_large_in_aggregate_stays_loose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(wire, "MAX_SEGMENT", 4096)
    async with Journal.create(tmp_path, packed=True) as writer:
        await titles(writer, 64)
    saved = writer.snapshot
    assert saved.retained > wire.MAX_SEGMENT
    assert all(tip.pack is None for tip in saved.chain)
    assert len(list((saved.path / "journal").glob("*.jsonl"))) == 64
    assert local.recover(saved.path, use_checkpoint=False) == saved


@pytest.mark.asyncio
async def test_checkpoint_inside_second_group_verifies_both_groups_and_counts_logical_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    medium, shared = b"prefix-only attachment", b"shared object"
    ref = Ref.of(medium)
    async with Journal.create(tmp_path, packed=True) as writer:
        root = Root(messages=(ref, Ref.of(shared)))
        first = Initialized(agent="a", revision="first", root=root)
        await writer.commit(Batch(instance=writer.view.instance, events=(first,)), (medium, shared))
        await titles(writer, 95)
    async with Journal.open(tmp_path, writer.session_id) as resumed:
        second = Initialized(agent="b", revision="second", root=Root(messages=(Ref.of(shared),)))
        await resumed.commit(Batch(instance=resumed.view.instance, events=(second,)))
        await titles(resumed, 129)
    saved = resumed.snapshot
    assert [t.sequence for t in saved.chain if t.pack] == [64, 128]
    expected = sum(t.segment.size for t in saved.chain) + len(medium) + len(shared)
    assert saved.retained == expected
    restored = local.recover(saved.path)
    assert restored.cached_sequence == 95
    assert restored == saved == local.recover(saved.path, use_checkpoint=False)
    assert restored.read(ref) == medium
    (saved.path / "objects" / ref.digest).unlink()
    rejected(saved.path)


@pytest.mark.asyncio
async def test_reencoded_pack_cannot_hide_corruption_before_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checkpoint, "MIN_COMMITS", 40)
    async with Journal.create(tmp_path, packed=True) as writer:
        await titles(writer, 40)
    async with Journal.open(tmp_path, writer.session_id) as resumed:
        await titles(resumed, 64)
    saved = resumed.snapshot
    assert local.recover(saved.path).cached_sequence == 40
    pack = pack_file(saved)
    blob = pack.read_bytes()
    raw = zstd.decompress(blob)
    tip = saved.chain[-1]
    pointer = saved.path / "session.json"
    # Neither an unmarked layout nor a different physical identity authorizes
    # this otherwise valid frame.
    pointer.write_bytes(saved.manifest.model_copy(update={"layout": None}).encoded())
    rejected(saved.path)
    wrong = Ref(size=len(blob), digest="0" * 64)
    altered = saved.manifest.model_copy(update={"tip": tip.model_copy(update={"pack": wrong})})
    pointer.write_bytes(altered.encoded())
    rejected(saved.path)

    def reencode(data: bytes) -> None:
        pack.write_bytes(data)
        outer = tip.model_copy(update={"pack": Ref.of(data)})
        pointer.write_bytes(saved.manifest.model_copy(update={"tip": outer}).encoded())

    checksum = zstd.compress(raw, options={zstd.CompressionParameter.checksum_flag: 1})
    reencode(checksum)
    assert local.recover(saved.path).cached_sequence == 40

    # Change only an interior header timestamp. This is still a canonical, decodable
    # segment with the same operation and size, but not the bytes its successor pins.
    item = saved.chain[16]
    start = sum(t.segment.size for t in saved.chain[:16])
    segment = raw[start : start + item.segment.size]
    at = json.loads(segment.partition(b"\n")[0])["at"]
    later = datetime.fromisoformat(at) + timedelta(seconds=1)
    forged = segment.replace(at.encode(), later.isoformat().replace("+00:00", "Z").encode())
    assert len(forged) == len(segment) and Ref.of(forged) != item.segment
    forged_tip = item.model_copy(update={"segment": Ref.of(forged)})
    assert wire.decode(saved.manifest, forged_tip, forged) == wire.decode(
        saved.manifest, item, segment
    )
    changed = raw[:start] + forged + raw[start + len(segment) :]

    # Each bad representation has a *matching* outer length and digest.
    for damaged in (
        zstd.compress(changed),
        zstd.compress(b"\n" + raw),
        zstd.compress(raw[1:]),
        checksum[:-1],
        blob + zstd.compress(b""),
        blob + b"trailing",
    ):
        reencode(damaged)
        rejected(saved.path)


def test_decoder_requires_bounded_declared_output_and_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = b"x" * 1024
    monkeypatch.setattr(wire, "MAX_SEGMENT", len(raw))
    assert packing._unpack(zstd.compress(raw)) == raw
    with pytest.raises(ValueError):
        packing._unpack(zstd.compress(raw + b"x"))
    unknown = zstd.compress(raw, options={zstd.CompressionParameter.content_size_flag: 0})
    with pytest.raises(ValueError):
        packing._unpack(unknown)

    # Preserve the blocks but give this tiny frame a 4-byte content size and a
    # 16 MiB window. A one-shot decoder may bypass its streaming window limit.
    blocks = len(raw).to_bytes(4, "little") + unknown[6:]
    huge = unknown[:4] + b"\x80\x70" + blocks
    assert zstd.decompress(huge) == raw
    with pytest.raises(ValueError):
        packing._unpack(huge)
    dictionary = unknown[:4] + b"\x81\x00\x01" + blocks
    assert zstd.get_frame_info(dictionary).dictionary_id == 1
    with pytest.raises(ValueError):
        packing._unpack(dictionary)
