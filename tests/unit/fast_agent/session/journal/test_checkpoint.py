"""Every disposable checkpoint must be observationally equivalent to full recovery."""

from __future__ import annotations

import os
from datetime import timedelta
from errno import EBADF
from typing import TYPE_CHECKING
from unittest.mock import patch
from uuid import uuid4

import pytest

from fast_agent.session.journal import checkpoint, local, wire
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import (
    AttemptObserved,
    Batch,
    Initialized,
    Origin,
    Parked,
    Receipt,
    Ref,
    Revised,
    Root,
    SnapshotSource,
    Titled,
    Value,
)
from fast_agent.session.journal.storage import (
    CorruptJournal,
    Journal,
    Stopped,
    Uncertain,
    read_session,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="private local checkpoints"),
]


@pytest.fixture(autouse=True)
def private_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(checkpoint, "MIN_COMMITS", 1)


def title(writer: Journal, name: str) -> Batch:
    return Batch(instance=writer.view.instance, events=(Titled(title=name),))


async def saved(home: Path) -> local.Snapshot:
    async with Journal.create(home) as writer:
        await writer.commit(title(writer, "original"))
    result = read_session(home, writer.session_id)
    assert result == writer.snapshot and result.cached_sequence == 1
    return result


async def test_pending_actions_late_observations_and_retry_history_cross_the_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    value, message = Ref.of(b"value"), Ref.of(b"inbox")
    root = Root(
        messages=(value, message, value),
        values=(Value(key="name", data=value, automatic=True),),
        output_index=12,
        archives=(message,),
        bindings=value,
        helper_index=value,
        registry=message,
    )
    async with Journal.create(tmp_path) as writer:
        instance = writer.view.instance
        first = Batch(
            instance=instance,
            events=(
                Initialized(
                    agent="z",
                    revision="base",
                    root=root,
                    source=SnapshotSource(version=7, stripped_helpers=True),
                ),
                Initialized(agent="a", revision="root", root=Root()),
            ),
        )
        await writer.commit(first, (b"value", b"inbox"))
        cursor = writer.view.cursor("z")
        origin = Origin.at(cursor, "act")
        attempt = AttemptObserved(origin=origin, attempt="z", observation=1, usage=Ref.of(b"old"))
        await writer.commit(
            Batch(
                instance=instance,
                events=(
                    attempt,
                    AttemptObserved(origin=origin, attempt="a", observation=1),
                    *(
                        Parked(origin=origin, delivery=key, message=message)
                        for key in ("z", "consume", "a")
                    ),
                    Revised(
                        cursor=cursor,
                        revision="input",
                        cause="prompt",
                        turn="turn",
                        root=root,
                        deliveries=("consume",),
                    ),
                ),
            ),
            (b"old",),
        )
        latest = Batch(
            instance=instance,
            events=(
                attempt.model_copy(update={"observation": 2, "usage": value}),
                Revised(
                    cursor=writer.view.cursor("z"),
                    revision="dispatch",
                    cause="checkpoint",
                    turn="turn",
                    root=root,
                    pending=("call",),
                ),
            ),
        )
        await writer.commit(latest)
    async with Journal.open(tmp_path, writer.session_id) as live:
        assert live.snapshot.cached_sequence == 3
        assert live.snapshot == writer.snapshot
        assert tuple(live.view.agents) == ("z", "a")
        assert tuple(live.view.attempts) == ("z", "a")
        assert live.view.pending("z") == ("z", "a")
        assert live.snapshot.read(Ref.of(b"old")) == b"old"
        assert await live.commit(latest) == 3
        with pytest.raises(Conflict, match="expired"):
            await live.commit(first)
        with pytest.raises(Conflict, match="operation ID"):
            await live.commit(latest.model_copy(update={"events": (Titled(title="different"),)}))
        with pytest.raises(TypeError):
            del live.view.agents["z"].revisions["dispatch"]  # ty: ignore[not-subscriptable]
        await live.commit(
            Batch(
                instance=instance,
                events=(
                    Revised(
                        cursor=live.view.cursor("z"),
                        revision="closed",
                        cause="cancelled",
                        turn="turn",
                        root=root,
                        receipts=(Receipt(call="call", outcome="unknown"),),
                    ),
                ),
            )
        )
        await live.commit(Batch(instance=instance, events=(live.view.rewind("z", "turn"),)))
        # A repeated reference across the cut counts only once.
        read = read_session(tmp_path, live.session_id)
        assert read.cached_sequence == 3 and read == live.snapshot
        assert read == local.recover(read.path, use_checkpoint=False)
    after = read_session(tmp_path, live.session_id)
    assert after.cached_sequence == 5 and after == live.snapshot
    assert after.view.pending("z") == ()
    assert after.view.agents["z"].head("b1").receipts[0].outcome == "unknown"
    # The old usage object is no longer in the projection, but remains published.
    (after.path / "objects" / Ref.of(b"old").digest).unlink()
    with pytest.raises(CorruptJournal):
        read_session(tmp_path, live.session_id)


@pytest.mark.parametrize(
    "problem",
    [
        "delete",
        "truncate",
        "edit",
        "mode",
        "symlink",
        "fifo",
        "oversize",
        "other-session",
        "format",
        "projector",
        "missing-key",
        "wrong-key",
        "unsafe-key",
    ],
)
async def test_disposable_or_untrusted_file_is_a_read_only_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    before = await saved(tmp_path)
    path = before.path / checkpoint.NAME
    key = tmp_path / "state" / "fast-agent" / "journal-checkpoint.key"
    assert not (key.stat().st_mode | path.stat().st_mode) & 0o077
    if problem == "delete":
        path.unlink()
    elif problem == "truncate":
        path.write_bytes(path.read_bytes()[:-1])
    elif problem == "edit":
        data = path.read_bytes().replace(b"original", b"modified")
        assert b"modified" in data
        path.write_bytes(data)
    elif problem == "mode":
        path.chmod(0o644)
    elif problem == "symlink":
        path.symlink_to(path.rename(tmp_path / "copy"))
    elif problem == "fifo":
        path.unlink()
        os.mkfifo(path, 0o600)
    elif problem == "oversize":
        monkeypatch.setattr(checkpoint, "MAX_BYTES", path.stat().st_size - 1)
    elif problem == "other-session":
        other = await saved(tmp_path)
        path.write_bytes((other.path / checkpoint.NAME).read_bytes())
    elif problem == "format":
        monkeypatch.setattr(checkpoint, "_FORMAT", checkpoint._FORMAT + 1)
    elif problem == "projector":
        monkeypatch.setattr(checkpoint, "_PROJECTOR", checkpoint._PROJECTOR + 1)
    elif problem == "missing-key":
        key.unlink()
    elif problem == "wrong-key":
        key.write_bytes(os.urandom(32))
    elif problem == "unsafe-key":
        key.chmod(0o644)

    def files():
        return [(p, p.lstat().st_ino, p.lstat().st_mtime_ns) for p in sorted(tmp_path.rglob("*"))]

    untouched = files()
    restored = read_session(tmp_path, before.path.name)
    assert restored == before and restored.cached_sequence == 0
    assert files() == untouched
    assert restored.view.title == "original"


async def test_large_checkpoint_is_compact_and_still_bounded_on_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.create(tmp_path) as writer:
        repeated = Ref.of(b"data")
        root = Root(values=tuple(Value(key=f"entry-{i}", data=repeated) for i in range(6000)))
        initial = Initialized(agent="a", revision="base", root=root)
        await writer.commit(Batch(instance=writer.view.instance, events=(initial,)), (b"data",))

    path = writer.snapshot.path
    assert (path / checkpoint.NAME).stat().st_size < 64 * 1024
    restored = read_session(tmp_path, writer.session_id)
    assert restored.cached_sequence == 1 and restored == writer.snapshot
    # The file still fits, but the decoded image does not. Ignore the cache.
    monkeypatch.setattr(checkpoint, "MAX_BYTES", 64 * 1024)
    restored = read_session(tmp_path, writer.session_id)
    assert restored.cached_sequence == 0 and restored == writer.snapshot


async def test_invalid_key_directory_cannot_leak_a_descriptor_on_each_read(tmp_path: Path) -> None:
    expected = await saved(tmp_path)
    key = tmp_path / "state" / "fast-agent" / "journal-checkpoint.key"
    key.unlink()
    key.mkdir()
    opened: list[int] = []
    real_open = os.open

    def observe(path, *args, **kwargs):
        fd = real_open(path, *args, **kwargs)
        if path == key:
            opened.append(fd)
        return fd

    with patch.object(os, "open", observe):
        restored = read_session(tmp_path, expected.path.name)
    assert restored == expected and restored.cached_sequence == 0
    (fd,) = opened
    with pytest.raises(OSError) as exc:
        os.fstat(fd)
    assert exc.value.errno == EBADF


async def test_threshold_accumulates_across_leases_and_misses_rebuild_only_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checkpoint, "MIN_COMMITS", 2)
    async with Journal.create(tmp_path) as writer:
        sid = writer.session_id
        path = writer.snapshot.path / checkpoint.NAME
        await writer.commit(title(writer, "first"))
    assert not path.exists() and not (tmp_path / "state").exists()
    async with Journal.open(tmp_path, sid) as live:
        await live.commit(title(live, "second"))
    with patch.object(checkpoint, "encode", side_effect=AssertionError("unnecessary write")):
        async with Journal.open(tmp_path, sid) as live:
            assert live.snapshot.cached_sequence == 2
            await live.commit(title(live, "third"))
        async with Journal.open(tmp_path, sid) as live:
            assert live.snapshot.cached_sequence == 2
    async with Journal.open(tmp_path, sid) as live:
        await live.commit(title(live, "fourth"))
    assert read_session(tmp_path, sid).cached_sequence == 4
    path.unlink()
    async with Journal.open(tmp_path, sid) as live:
        assert not path.exists() and live.snapshot.cached_sequence == 0
    assert read_session(tmp_path, sid).cached_sequence == 4


@pytest.mark.parametrize("reason", ["input", "output", "abort", "stopped"])
async def test_refresh_is_bounded_and_requires_a_successful_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    live = Journal.create(tmp_path)
    await live.commit(title(live, "saved"))
    cache = live.snapshot.path / checkpoint.NAME
    assert not cache.exists()
    if reason == "stopped":
        with patch("fast_agent.session.journal.storage._stage", side_effect=OSError("full")):
            with pytest.raises(OSError):
                await live.commit(title(live, "unpublished"))
            with pytest.raises(Stopped, match="unresolved"):
                await live.aclose()
    else:
        if reason == "input":
            monkeypatch.setattr(checkpoint, "_MAX_INPUT", 1)
        if reason == "output":
            monkeypatch.setattr(checkpoint, "MAX_BYTES", 1)
        await live.aclose(abort=reason == "abort")
    assert not cache.exists()
    assert read_session(tmp_path, live.session_id) == live.snapshot


async def test_failed_cache_write_never_invalidates_an_acknowledged_commit(tmp_path: Path) -> None:
    before = await saved(tmp_path)
    live = Journal.open(tmp_path, before.path.name)
    assert await live.commit(title(live, "saved")) == 2
    with patch("fast_agent.session.journal.storage._stage", side_effect=OSError("full")) as stage:
        await live.aclose()
        stage.assert_called_once()
    async with Journal.open(tmp_path, live.session_id) as restored:
        assert restored.snapshot == live.snapshot
        assert restored.snapshot.cached_sequence == 1
    assert read_session(tmp_path, live.session_id).cached_sequence == 2


async def test_uncertain_publication_reconciles_against_the_whole_chain(tmp_path: Path) -> None:
    before = await saved(tmp_path)
    async with Journal.open(tmp_path, before.path.name) as live:
        with (
            patch.object(live, "_acknowledge", side_effect=OSError("lost")),
            pytest.raises(Uncertain),
        ):
            await live.commit(title(live, "second"))
        with patch.object(wire, "decode", wraps=wire.decode) as decode:
            assert await live.retry() == 2
            assert decode.call_count == 2
        assert live.snapshot == read_session(tmp_path, live.session_id)


def append(path: Path, previous: wire.Manifest, batch: Batch) -> wire.Manifest:
    manifest, data = wire.encode(previous, uuid4().hex, batch)
    assert manifest.tip is not None
    target = path / "journal" / (manifest.tip.commit_id + ".jsonl")
    target.write_bytes(data)
    target.chmod(0o600)
    (path / "session.json").write_bytes(manifest.encoded())
    return manifest


async def test_ahead_cache_cannot_advance_an_older_manifest(tmp_path: Path) -> None:
    first = await saved(tmp_path)
    async with Journal.open(tmp_path, first.path.name) as live:
        await live.commit(title(live, "second"))
    assert read_session(tmp_path, live.session_id).cached_sequence == 2
    # Equivalent to a reader pinning this manifest just before a refresh.
    (first.path / "session.json").write_bytes(first.manifest.encoded())
    read = read_session(tmp_path, live.session_id)
    assert read.cached_sequence == 0 and read == first


async def test_interior_segment_still_verified_behind_a_valid_tail(tmp_path: Path) -> None:
    async with Journal.create(tmp_path) as live:
        for name in ("first", "middle", "last"):
            await live.commit(title(live, name))
    writer = Journal.open(tmp_path, live.session_id)
    await writer.commit(title(writer, "tail"))
    await writer.aclose(abort=True)
    read = read_session(tmp_path, live.session_id)
    assert read.cached_sequence == 3 and read.view.sequence == 4
    (read.path / "journal" / (read.chain[1].commit_id + ".jsonl")).chmod(0o644)
    with pytest.raises(CorruptJournal):
        read_session(tmp_path, live.session_id)


async def test_different_chain_at_same_height_is_not_an_ancestor(tmp_path: Path) -> None:
    old = await saved(tmp_path)
    path = old.path
    # Same session, same instance and same genesis metadata, divergent first batch.
    genesis = old.manifest.model_copy(update={"tip": None})
    batch = Batch(instance=genesis.instance, events=(Titled(title="replacement"),))
    other = append(path, genesis, batch)
    result = read_session(tmp_path, path.name)
    assert result.cached_sequence == 0 and result.view.title == "replacement"
    append(path, other, Batch(instance=genesis.instance, events=(Titled(title="new"),)))
    result = read_session(tmp_path, path.name)
    assert result.cached_sequence == 0 and result.view.title == "new"
    assert result.view.published(batch) == 1
    assert result == local.recover(path, use_checkpoint=False)


@pytest.mark.parametrize("problem", ["updated", "duplicate", "no-op", "segment", "count"])
async def test_checkpoint_never_excuses_a_damaged_journal(tmp_path: Path, problem: str) -> None:
    original = await saved(tmp_path)
    manifest = original.manifest
    path = original.path
    assert manifest.tip is not None
    if problem == "updated":
        altered = manifest.model_copy(update={"updated": manifest.updated + timedelta(seconds=1)})
        (path / "session.json").write_bytes(altered.encoded())
    elif problem == "segment":
        target = path / "journal" / (manifest.tip.commit_id + ".jsonl")
        target.write_bytes(b"!" + target.read_bytes()[1:])
    elif problem == "count":
        tip = manifest.tip.model_copy(update={"sequence": manifest.tip.sequence + 1})
        (path / "session.json").write_bytes(manifest.model_copy(update={"tip": tip}).encoded())
    else:
        operation = next(iter(original.view._operations)) if problem == "duplicate" else "new"
        append(
            path,
            manifest,
            Batch(
                instance=manifest.instance, operation=operation, events=(Titled(title="original"),)
            ),
        )
    for use in (True, False):
        with pytest.raises(CorruptJournal):
            local.recover(path, use_checkpoint=use)
    with pytest.raises(CorruptJournal):
        Journal.open(tmp_path, path.name)
