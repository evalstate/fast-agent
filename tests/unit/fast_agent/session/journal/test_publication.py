"""Failures at the lease boundary: no skipped dependencies or torn roots."""

from __future__ import annotations

import asyncio
import errno
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.session.journal import storage
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import (
    AttemptObserved,
    Batch,
    Initialized,
    Origin,
    Record,
    Ref,
    Revised,
    Root,
    Titled,
    Value,
)
from fast_agent.session.journal.storage import Journal, Paused, Uncertain, read_session
from fast_agent.session.locking import SessionBusyError, SessionClosedError

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local POSIX journal"),
]


def op(writer: Journal, *events: Record) -> Batch:
    return Batch(instance=writer.view.instance, events=events)


def pair(message: bytes, value: bytes) -> Root:
    return Root(messages=(Ref.of(message),), values=(Value(key="name", data=Ref.of(value)),))


async def start(writer: Journal) -> None:
    await writer.commit(
        op(writer, Initialized(agent="a", revision="base", root=pair(b"old", b"1"))), (b"old", b"1")
    )


@pytest.mark.parametrize(
    ("name", "nth"),
    [
        *(("fsync", n) for n in range(1, 8)),  # two bodies, segment, manifest, three directories
        *(("link", n) for n in range(1, 4)),
        ("replace", 1),
        ("lost-replace", 1),
        ("lost-ack", 1),
    ],
)
@pytest.mark.parametrize("pressure", [errno.ENOSPC, errno.EDQUOT])
async def test_io_error_requires_original_retry_and_never_mixes_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, nth: int, pressure: int
) -> None:
    async with Journal.create(tmp_path) as writer:
        await start(writer)
        before = writer.view
        batch = op(
            writer,
            Revised(
                cursor=before.cursor("a"),
                revision="next",
                turn=None,
                root=pair(b"new", b"2"),
                cause="edit",
            ),
        )
        after = before.apply(batch)
        count = 0
        target, attr = (
            (writer, "_acknowledge")
            if name == "lost-ack"
            else (os, "replace" if name == "lost-replace" else name)
        )
        actual = getattr(target, attr)

        def fault(*args: Any, **kwargs: Any) -> Any:
            nonlocal count
            count += 1
            if count == nth:
                if name == "lost-replace":
                    actual(*args, **kwargs)
                raise OSError(pressure, "simulated storage failure")
            return actual(*args, **kwargs)

        published = name in ("lost-replace", "lost-ack") or (name == "fsync" and nth == 7)
        uncertain = published or name == "replace"
        with monkeypatch.context() as m:
            m.setattr(target, attr, fault)
            with pytest.raises(Uncertain if uncertain else OSError) as failure:
                await writer.commit(batch, (b"new", b"2"))
            assert any("Free disk space or quota" in note for note in failure.value.__notes__)
        assert count >= nth
        assert writer.view == before
        disk = read_session(tmp_path, writer.session_id)
        assert disk.view == (after if published else before)
        root = disk.view.root("a")
        assert (disk.read(root.messages[0]), disk.read(root.values[0].data)) == (
            (b"new", b"2") if published else (b"old", b"1")
        )
        with pytest.raises(Uncertain if uncertain else Paused):
            await writer.commit(op(writer, Titled(title="do not overtake")))
        with pytest.raises(Paused):
            await writer.commit(batch.model_copy(update={"events": (Titled(title="changed"),)}))
        assert await writer.commit(batch, (b"new", b"2")) == 2
        assert writer.view == after == read_session(tmp_path, writer.session_id).view
        assert await writer.commit(op(writer, Titled(title="allowed"))) == 3
        assert await writer.commit(batch) == 2
        assert writer.view.title == "allowed"


def stall(monkeypatch: pytest.MonkeyPatch, *, after_replace: bool) -> tuple[Event, Event]:
    started, release = Event(), Event()
    target, name = (os, "replace") if after_replace else (storage, "_stage")
    actual = getattr(target, name)

    def blocked(*args: Any, **kwargs: Any) -> Any:
        result = actual(*args, **kwargs)
        if not started.is_set():
            started.set()
            assert release.wait(10), "test did not release writer"
        return result

    monkeypatch.setattr(target, name, blocked)
    return started, release


async def test_dispatch_fence_distinguishes_in_flight_publication_from_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.create(tmp_path) as writer:
        with monkeypatch.context() as m:
            started, release = stall(m, after_replace=True)
            work = asyncio.create_task(writer.commit(op(writer, Titled(title="in flight"))))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                writer.check_dispatch()
            finally:
                release.set()
                await work

        def full(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "disk full")

        with monkeypatch.context() as m:
            m.setattr(storage, "_stage_commit", full)
            with pytest.raises(OSError, match="disk full"):
                await writer.commit(op(writer, Titled(title="pending")))
            with pytest.raises(Paused):
                writer.check_dispatch()
        assert await writer.retry() == 2
        writer.check_dispatch()


@pytest.mark.parametrize("after_replace", [False, True])
async def test_waiter_cancellation_does_not_cancel_a_rewind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after_replace: bool
) -> None:
    async with Journal.create(tmp_path) as writer:
        await start(writer)
        for cause in ("prompt", "completed"):
            await writer.commit(
                op(
                    writer,
                    Revised(
                        cursor=writer.view.cursor("a"),
                        revision=cause,
                        cause=cause,
                        turn="A",
                        root=Root(),
                    ),
                )
            )
        before = writer.view
        rewind = op(writer, before.rewind("a", "A"))
        started, release = stall(monkeypatch, after_replace=after_replace)
        waiter = asyncio.create_task(writer.commit(rewind))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            assert writer.view == before
            assert read_session(tmp_path, writer.session_id).view.sequence == (
                4 if after_replace else 3
            )
            title = asyncio.create_task(writer.commit(op(writer, Titled(title="queued"))))
            await asyncio.sleep(0)
            assert not title.done()
        finally:
            release.set()
        assert await title == 5
        assert await writer.commit(rewind) == 4
        assert writer.view.title == "queued"
        assert writer.view.cursor("a").branch == "b2"
        assert len(writer.view.agents["a"].tips) == 2
        assert read_session(tmp_path, writer.session_id).view == writer.view


@pytest.mark.parametrize(("abort", "after_replace"), [(True, False), (True, True), (False, False)])
async def test_close_is_a_barrier_even_when_the_close_waiter_disappears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, abort: bool, after_replace: bool
) -> None:
    writer = Journal.create(tmp_path)
    await start(writer)
    started, release = stall(monkeypatch, after_replace=after_replace)
    first = asyncio.create_task(writer.commit(op(writer, Titled(title="first"))))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        second = asyncio.create_task(writer.commit(op(writer, Titled(title="second"))))
        close = asyncio.create_task(writer.aclose(abort=abort))
        await asyncio.sleep(0)
        with pytest.raises(SessionClosedError):
            await writer.commit(op(writer, Titled(title="late")))
        close.cancel()
        with pytest.raises(asyncio.CancelledError):
            await close
        with pytest.raises(SessionBusyError):
            Journal.open(tmp_path, writer.session_id)
    finally:
        release.set()
        await writer.aclose()
    if abort:
        with pytest.raises(SessionClosedError):
            await second
        if not after_replace:
            with pytest.raises(SessionClosedError):
                await first
        else:
            assert await first == 2
    else:
        assert await first == 2 and await second == 3
    async with Journal.open(tmp_path, writer.session_id) as next_owner:
        assert next_owner.view.title == (
            "second" if not abort else "first" if after_replace else None
        )


async def test_dependent_receipt_precedes_navigation_and_stale_edits_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.create(tmp_path) as writer:
        await start(writer)
        await writer.commit(
            op(
                writer,
                Revised(
                    cursor=writer.view.cursor("a"),
                    revision="in",
                    turn="B",
                    cause="prompt",
                    root=Root(),
                ),
            )
        )
        cursor = writer.view.cursor("a")
        origin = Origin.at(cursor, "model")
        final = op(
            writer, Revised(cursor=cursor, revision="B", cause="completed", turn="B", root=Root())
        )
        receipt = op(writer, AttemptObserved(origin=origin, attempt="b", observation=1))
        started, release = stall(monkeypatch, after_replace=False)
        save = asyncio.create_task(writer.commit(final))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            cost = asyncio.create_task(writer.commit(receipt))
            title = asyncio.create_task(writer.commit(op(writer, Titled(title="kept"))))
            await asyncio.sleep(0)
            assert not cost.done() and not title.done()
        finally:
            release.set()
        assert await save == 3
        # Never predict an unpublished parent. Pin B as soon as it is acknowledged.
        move = op(writer, writer.view.rewind("a", "B"))
        assert await writer.commit(move) == 6
        assert await cost == 4 and await title == 5
        assert writer.view.title == "kept"
        assert writer.view.attempts["b"].origin == origin
        assert writer.view.cursor("a").tip == "base"
        with pytest.raises(Conflict):
            await writer.commit(
                op(
                    writer,
                    Revised(
                        cursor=cursor, revision="stale", cause="checkpoint", turn="B", root=Root()
                    ),
                )
            )


async def test_missed_progress_checkpoint_does_not_break_a_later_complete_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.create(tmp_path) as writer:
        await start(writer)
        opened = op(
            writer,
            Revised(
                cursor=writer.view.cursor("a"), revision="in", turn="A", cause="prompt", root=Root()
            ),
        )
        with pytest.raises(ValueError):
            await writer.commit(opened, optional=True)
        await writer.commit(opened)
        cursor = writer.view.cursor("a")
        with monkeypatch.context() as m:

            def full(*args: Any) -> None:
                raise OSError("disk full")

            m.setattr(storage, "_stage", full)
            for i in range(3):
                with pytest.raises(OSError):
                    await writer.commit(
                        op(
                            writer,
                            Revised(
                                cursor=cursor,
                                revision=str(i),
                                cause="checkpoint",
                                turn="A",
                                root=Root(),
                            ),
                        ),
                        optional=True,
                    )
        final = pair(b"response", b"effects")
        assert (
            await writer.commit(
                op(
                    writer,
                    Revised(cursor=cursor, revision="end", cause="failed", turn="A", root=final),
                ),
                (b"response", b"effects"),
            )
            == 3
        )
    restored = read_session(tmp_path, writer.session_id)
    assert restored.view.root("a") == final
    assert restored.view.agents["a"].revisions["end"].parent == "in"


@pytest.mark.parametrize("cancel", [True, False])
async def test_failed_prerequisite_cannot_drop_an_already_admitted_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    async with Journal.create(tmp_path) as writer:
        await start(writer)
        await writer.commit(
            op(
                writer,
                Revised(
                    cursor=writer.view.cursor("a"),
                    revision="in",
                    turn="A",
                    cause="prompt",
                    root=Root(),
                ),
            )
        )
        origin = Origin.at(writer.view.cursor("a"), "work")
        prerequisite = op(
            writer,
            Revised(
                cursor=writer.view.cursor("a"),
                revision="done",
                turn="A",
                cause="completed",
                root=Root(),
            ),
        )
        receipt = op(
            writer,
            AttemptObserved(origin=origin, attempt="model", observation=1, usage=Ref.of(b"tokens")),
        )
        started, release = Event(), Event()

        def fail(*_: Any) -> None:
            started.set()
            assert release.wait(5)
            raise OSError("disk full")

        with monkeypatch.context() as m:
            m.setattr(storage, "_stage", fail)
            save = asyncio.create_task(writer.commit(prerequisite))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                cost = asyncio.create_task(writer.commit(receipt, (b"tokens",)))
                # A valid-at-enqueue cursor can be stale when its turn arrives.
                stale = op(
                    writer,
                    Revised(
                        cursor=writer.view.cursor("a"),
                        revision="stale",
                        cause="checkpoint",
                        turn="A",
                        root=Root(),
                    ),
                )
                follower = asyncio.create_task(writer.commit(stale))
                await asyncio.sleep(0)
                if cancel:
                    cost.cancel()
            finally:
                release.set()
            with pytest.raises(OSError):
                await save
            with pytest.raises(asyncio.CancelledError if cancel else Paused):
                await cost
            with pytest.raises(Paused):
                await follower
        # Two callers retry the same operation while a required follower waits.
        # The second must not be appended to the tail as if it were new work.
        retrying, finish = stall(monkeypatch, after_replace=False)
        retry = asyncio.create_task(writer.retry())
        try:
            assert await asyncio.to_thread(retrying.wait, 5)
            duplicate = asyncio.create_task(writer.commit(prerequisite))
            await asyncio.sleep(0)
        finally:
            finish.set()
        assert await asyncio.gather(retry, duplicate) == [3, 3]
        move = op(writer, writer.view.rewind("a", "A"))
        with pytest.raises(Paused):
            await writer.commit(move)
        # No caller has to reconstruct the forgotten receipt or resubmit a tool.
        assert await writer.retry() == 4
        with pytest.raises(Conflict, match="stale"):
            await writer.retry()
        assert await writer.commit(move) == 5
        disk = read_session(tmp_path, writer.session_id)
        assert disk.view.attempts["model"].origin == origin
        assert disk.read(Ref.of(b"tokens")) == b"tokens"


async def test_sync_order_covers_each_referenced_inode_before_manifest_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.create(tmp_path) as writer:
        path = tmp_path / "sessions-v9" / writer.session_id
        folders = {(path / name).stat().st_ino for name in ("journal", "objects")}
        synced: set[int] = set()
        published = False
        link, replace, fsync = os.link, os.replace, os.fsync

        def flush(fd: int) -> None:
            fsync(fd)
            inode = os.fstat(fd).st_ino
            if inode == path.stat().st_ino:
                assert published
            synced.add(inode)

        def publish_file(source: Path, name: str, *, dst_dir_fd: int) -> None:
            assert source.stat().st_ino in synced
            synced.discard(os.fstat(dst_dir_fd).st_ino)
            link(source, name, dst_dir_fd=dst_dir_fd)

        def publish_manifest(source: Path, name: str, *, dst_dir_fd: int) -> None:
            nonlocal published
            assert name == "session.json"
            assert source.stat().st_ino in synced and folders.issubset(synced)
            replace(source, name, dst_dir_fd=dst_dir_fd)
            published = True

        with monkeypatch.context() as m:
            m.setattr(os, "fsync", flush)
            m.setattr(os, "link", publish_file)
            m.setattr(os, "replace", publish_manifest)
            await start(writer)
        assert published and path.stat().st_ino in synced


async def test_uncertain_close_then_reopen_acknowledges_only_the_last_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(Uncertain):
        async with Journal.create(tmp_path) as writer:
            early = op(writer, Titled(title="before"))
            await writer.commit(early)
            last = op(writer, Titled(title="after"))

            def lost(_: Any) -> None:
                raise OSError("ack interrupted")

            monkeypatch.setattr(writer, "_acknowledge", lost)
            with pytest.raises(Uncertain):
                await writer.commit(last)
    async with Journal.open(tmp_path, writer.session_id) as reopened:
        assert reopened.view.title == "after"
        assert await reopened.commit(last) == 2
        with pytest.raises(Conflict, match="expired"):
            await reopened.commit(early)


async def test_optional_invisible_replace_failure_does_not_block_the_final_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.create(tmp_path) as writer:
        await start(writer)
        await writer.commit(
            op(
                writer,
                Revised(
                    cursor=writer.view.cursor("a"),
                    revision="in",
                    cause="prompt",
                    turn="A",
                    root=Root(),
                ),
            )
        )
        cursor = writer.view.cursor("a")

        def full(*args: Any, **kwargs: Any) -> None:
            raise OSError("disk full")

        with monkeypatch.context() as m:
            m.setattr(os, "replace", full)
            with pytest.raises(OSError):
                await writer.commit(
                    op(
                        writer,
                        Revised(
                            cursor=cursor,
                            revision="progress",
                            cause="checkpoint",
                            turn="A",
                            root=Root(),
                        ),
                    ),
                    optional=True,
                )
        assert (
            await writer.commit(
                op(
                    writer,
                    Revised(
                        cursor=cursor, revision="end", cause="completed", turn="A", root=Root()
                    ),
                )
            )
            == 3
        )


async def test_waiter_loses_a_rejection_but_close_reports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(storage.Stopped, match="cancelled caller"):
        async with Journal.create(tmp_path) as writer:
            started, release = stall(monkeypatch, after_replace=False)
            valid = asyncio.create_task(writer.commit(op(writer, Titled(title="valid"))))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                bad = Batch(instance="foreign", events=(Titled(title="wrong"),))
                rejected = asyncio.create_task(writer.commit(bad))
                await asyncio.sleep(0)
                rejected.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await rejected
            finally:
                release.set()
            assert await valid == 1


async def test_live_readers_only_see_paired_message_and_store_prefixes(tmp_path: Path) -> None:
    async with Journal.create(tmp_path) as writer:
        await start(writer)

        async def write() -> None:
            for i in range(12):
                a, b = f"user {i}".encode(), f"value {i}".encode()
                await writer.commit(
                    op(
                        writer,
                        Revised(
                            cursor=writer.view.cursor("a"),
                            revision=str(i),
                            turn=None,
                            cause="edit",
                            root=pair(a, b),
                        ),
                        Titled(title=str(i)),
                    ),
                    (a, b),
                )

        def read() -> int:
            snap = read_session(tmp_path, writer.session_id)
            root = snap.view.root("a")
            i = snap.view.title
            if i is not None:
                assert snap.read(root.messages[0]) == f"user {i}".encode()
                assert snap.read(root.values[0].data) == f"value {i}".encode()
            return snap.view.sequence

        async def observe() -> None:
            samples = [await asyncio.to_thread(read) for _ in range(15)]
            assert samples == sorted(samples)

        await asyncio.gather(write(), observe(), observe())
        assert read() == 13


async def test_retry_of_a_noop_cannot_undo_a_later_title(tmp_path: Path) -> None:
    async with Journal.create(tmp_path) as writer:
        assert await writer.commit(op(writer, Titled(title="a"))) == 1
        noop = op(writer, Titled(title="a"))
        assert await writer.commit(noop) == 1
        assert await writer.commit(op(writer, Titled(title="b"))) == 2
        assert await writer.commit(noop) == 1
        with pytest.raises(Conflict):
            await writer.commit(
                Batch(instance=noop.instance, operation=noop.operation, events=(Titled(title="c"),))
            )
        assert read_session(tmp_path, writer.session_id).view.title == "b"


@pytest.mark.parametrize("step", ["read", "replace", "sync"])
async def test_transient_reconciliation_error_preserves_both_followers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    async with Journal.create(tmp_path) as writer:
        await start(writer)
        first = op(writer, Titled(title="first"))
        origin = Origin.at(writer.view.cursor("a"), "model")
        receipt = op(
            writer,
            AttemptObserved(origin=origin, attempt="model", observation=1, usage=Ref.of(b"usage")),
        )
        started, release = Event(), Event()

        def lose(_: Any) -> None:
            started.set()
            assert release.wait(5)
            raise OSError("lost acknowledgement")

        with monkeypatch.context() as m:
            m.setattr(writer, "_acknowledge", lose)
            save = asyncio.create_task(writer.commit(first))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                cost = asyncio.create_task(writer.commit(receipt, (b"usage",)))
                title = asyncio.create_task(writer.commit(op(writer, Titled(title="last"))))
                await asyncio.sleep(0)
            finally:
                release.set()
            for job in (save, cost, title):
                with pytest.raises(Uncertain):
                    await job
        with monkeypatch.context() as m:

            def transient(*args: Any, **kwargs: Any) -> None:
                raise OSError(5, "transient I/O error")

            if step == "read":
                m.setattr(storage.local, "read_object", transient)
            elif step == "replace":
                m.setattr(os, "replace", transient)
            else:
                fsync = os.fsync
                folder = tmp_path / "sessions-v9" / writer.session_id

                def lost_sync(fd: int) -> None:
                    if os.fstat(fd).st_ino == folder.stat().st_ino:
                        transient()
                    fsync(fd)

                m.setattr(os, "fsync", lost_sync)
            with pytest.raises(Uncertain):
                await writer.retry()
        with pytest.raises(Uncertain):
            await writer.commit(op(writer, Titled(title="late")))
        assert await writer.retry() == 2
        assert await writer.retry() == 3
        assert await writer.retry() == 4
        durable = read_session(tmp_path, writer.session_id)
        assert durable.read(Ref.of(b"usage")) == b"usage"
        assert durable.view.title == "last"


async def test_normal_close_retries_storage_once_and_does_not_mask_an_outer_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    async with Journal.create(tmp_path) as writer:
        with monkeypatch.context() as m:
            m.setattr(storage, "_stage", full)
            with pytest.raises(OSError):
                await start(writer)
    assert read_session(tmp_path, writer.session_id).view.sequence == 1
    with pytest.raises(RuntimeError, match="body error") as caught:
        async with Journal.open(tmp_path, writer.session_id) as other:
            monkeypatch.setattr(storage, "_stage", full)
            with pytest.raises(OSError):
                await other.commit(op(other, Titled(title="failed")))
            raise RuntimeError("body error")
    assert any("unresolved" in note for note in caught.value.__notes__)


async def test_oversized_optional_progress_can_be_superseded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.create(tmp_path) as writer:
        await start(writer)
        await writer.commit(
            op(
                writer,
                Revised(
                    cursor=writer.view.cursor("a"),
                    revision="in",
                    cause="prompt",
                    turn="A",
                    root=Root(),
                ),
            )
        )
        cursor = writer.view.cursor("a")
        data = b"x" * 20000
        monkeypatch.setattr(storage.wire, "MAX_OBJECT", 10000)
        with pytest.raises(Conflict):
            await writer.commit(
                op(
                    writer,
                    Revised(
                        cursor=cursor,
                        revision="huge",
                        cause="checkpoint",
                        turn="A",
                        root=Root(messages=(Ref.of(data),)),
                    ),
                ),
                (data,),
                optional=True,
            )
        assert (
            await writer.commit(
                op(
                    writer,
                    Revised(
                        cursor=cursor, revision="end", cause="completed", turn="A", root=Root()
                    ),
                )
            )
            == 3
        )


@pytest.mark.parametrize("point", ["unreadable", "visible"])
async def test_optional_checkpoint_requires_verification_when_publication_is_uncertain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    async with Journal.create(tmp_path) as writer:
        await start(writer)
        opened = Revised(
            cursor=writer.view.cursor("a"), revision="in", turn="A", cause="prompt", root=Root()
        )
        await writer.commit(op(writer, opened))
        checkpoint = op(
            writer,
            Revised(
                cursor=writer.view.cursor("a"),
                revision="step",
                turn="A",
                cause="checkpoint",
                root=Root(),
            ),
        )
        folder = tmp_path / "sessions-v9" / writer.session_id
        with monkeypatch.context() as m:

            def fail(*args: Any, **kwargs: Any) -> None:
                raise OSError(5, "temporary EIO")

            if point == "unreadable":

                def replace(*args: Any, **kwargs: Any) -> None:
                    m.setattr(storage.local, "read_manifest", fail)
                    fail()

                m.setattr(os, "replace", replace)
            else:
                fsync = os.fsync

                def sync(fd: int) -> None:
                    if os.fstat(fd).st_ino == folder.stat().st_ino:
                        fail()
                    fsync(fd)

                m.setattr(os, "fsync", sync)
            with pytest.raises(Uncertain):
                await writer.commit(checkpoint, optional=True)
        with pytest.raises(Uncertain):
            await writer.commit(op(writer, Titled(title="overtake")))
        assert read_session(tmp_path, writer.session_id).view.sequence == (
            3 if point == "visible" else 2
        )
        assert await writer.retry() == 3
        assert writer.view.cursor("a").tip == "step"


async def test_failed_stage_waits_for_delayed_sibling_before_cleanup_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.create(tmp_path) as writer:
        await start(writer)
        batch = op(
            writer,
            Revised(
                cursor=writer.view.cursor("a"),
                revision="next",
                turn="t1",
                cause="prompt",
                root=pair(b"msg", b"val"),
            ),
        )
        sibling_entered = Event()
        failed = Event()
        release_sibling = Event()
        sibling_finished = Event()
        staging_dirs: list[Path] = []
        links: list[str] = []
        replaces: list[str] = []

        with monkeypatch.context() as m:
            orig_stage = storage._stage
            orig_link = os.link
            orig_replace = os.replace

            def stage(staging: Path, data: bytes) -> Path:
                if staging not in staging_dirs:
                    staging_dirs.append(staging)
                if data == b"msg":
                    sibling_entered.set()
                    assert release_sibling.wait(timeout=5)
                    assert staging.is_dir()
                    staged = orig_stage(staging, data)
                    sibling_finished.set()
                    return staged
                if data == b"val":
                    assert sibling_entered.wait(timeout=5)
                    failed.set()
                    raise OSError(5, "staging EIO")
                return orig_stage(staging, data)

            def spy_link(*args: Any, **kwargs: Any) -> None:
                links.append(str(args))
                orig_link(*args, **kwargs)

            def spy_replace(*args: Any, **kwargs: Any) -> None:
                replaces.append(str(args))
                orig_replace(*args, **kwargs)

            m.setattr(storage, "_stage", stage)
            m.setattr(os, "link", spy_link)
            m.setattr(os, "replace", spy_replace)

            task = asyncio.create_task(writer.commit(batch, (b"msg", b"val")))
            assert await asyncio.to_thread(sibling_entered.wait, 5)
            assert await asyncio.to_thread(failed.wait, 5)
            assert not task.done()
            assert not sibling_finished.is_set()
            assert len(staging_dirs) == 1 and staging_dirs[0].is_dir()

            release_sibling.set()
            with pytest.raises(OSError, match="staging EIO"):
                await task

        assert sibling_finished.is_set()
        assert not staging_dirs[0].exists()
        assert not list((tmp_path / "sessions-v9").glob(".stage-*"))
        assert links == [] and replaces == []
        assert read_session(tmp_path, writer.session_id).view.sequence == 1

        assert await writer.retry() == 2
        assert writer.view.cursor("a").tip == "next"
        published = read_session(tmp_path, writer.session_id)
        assert published.read(Ref.of(b"msg")) == b"msg"
        assert published.read(Ref.of(b"val")) == b"val"


async def test_staging_completes_if_executor_refuses_more_submissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.create(tmp_path) as writer:
        await start(writer)
        batch = op(writer, Titled(title="already accepted"))
        submit = ThreadPoolExecutor.submit
        started = 0

        def refuse_second(pool: ThreadPoolExecutor, *args: Any, **kwargs: Any) -> Any:
            nonlocal started
            if pool is not writer._worker:
                started += 1
                if started > 1:
                    raise RuntimeError("cannot schedule new futures after interpreter shutdown")
            return submit(pool, *args, **kwargs)

        monkeypatch.setattr(ThreadPoolExecutor, "submit", refuse_second)
        assert await writer.commit(batch) == 2
        assert started == 2
        assert read_session(tmp_path, writer.session_id).view.title == "already accepted"
