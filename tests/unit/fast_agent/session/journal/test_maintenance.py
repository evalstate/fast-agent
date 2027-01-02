"""Offline policy tests against real owner leases, published graphs and cold replay."""

from __future__ import annotations

import os
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from fast_agent.session.journal import local, maintenance, packing, retention, storage, wire
from fast_agent.session.journal.maintenance import maintain, summarize
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import (
    AttemptObserved,
    Batch,
    ChildObserved,
    Initialized,
    Origin,
    Parked,
    Ref,
    Revised,
    Root,
    Titled,
)
from fast_agent.session.journal.storage import Journal
from fast_agent.session.locking import SessionBusyError, SessionLockStore

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.session.journal.records import Record


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="private POSIX journal"),
]


@pytest.fixture(autouse=True)
def private_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


def _new(home: Path, *, packed: bool = False) -> Journal:
    manifest = wire.Manifest.empty(uuid4().hex, workspace=home, packed=packed)
    return Journal._create_new(home, manifest)


async def _add(writer: Journal, *events: Record, objects: tuple[bytes, ...] = ()) -> Batch:
    batch = Batch(instance=writer.view.instance, events=events)
    await writer.commit(batch, objects)
    return batch


async def _turn(
    writer: Journal,
    turn: str,
    *,
    agent: str = "a",
    index: int = 0,
    deliveries: tuple[str, ...] = (),
) -> None:
    data = turn.encode()
    root = Root(messages=(Ref.of(data),), output_index=index)
    for cause in ("prompt", "completed"):
        event = Revised(
            cursor=writer.view.cursor(agent),
            revision=turn + cause,
            cause=cause,
            turn=turn,
            root=root,
            deliveries=deliveries if cause == "prompt" else (),
        )
        await _add(writer, event, objects=(data,))


async def test_reviewed_cut_fences_old_cursors_but_keeps_spend_and_allocators(
    tmp_path: Path,
) -> None:
    async with _new(tmp_path) as writer:
        await _add(writer, Initialized(agent="a", revision="base", root=Root()))
        await _turn(writer, "shared")
        await _turn(writer, "retire", index=9)
        origin = Origin.at(writer.view.cursor("a"), "inference")
        billed = AttemptObserved(origin=origin, attempt="cost", observation=1, usage=Ref.of(b"est"))
        operation = await _add(writer, billed, objects=(b"est",))
        await _add(writer, writer.view.rewind("a", "retire"))
        await _turn(writer, "kept")
        before, sid = writer.snapshot, writer.session_id
        review = summarize(before)
        assert all(b.oldest == "shared" for b in review.branches)
        with pytest.raises(SessionBusyError):
            maintain(tmp_path, sid, workspace=tmp_path, expected=before.manifest)

    rebase = maintain(tmp_path, sid, workspace=tmp_path, expected=before.manifest)
    current = local.read_session(tmp_path, sid)
    assert rebase.before == review and rebase.after == summarize(current)
    assert current.view.turns("a", "b1") == ("shared", "retire")
    assert current.view.turns("a", "b2") == ("shared", "kept")
    with pytest.raises(Conflict, match="stale"):
        maintain(tmp_path, sid, workspace=tmp_path, expected=before.manifest, drop_branch="b1")

    cut = partial(
        maintain,
        tmp_path,
        sid,
        workspace=tmp_path,
        expected=current.manifest,
        drop_branch="b1",
        keep_turns=1,
    )
    files = {p: p.stat().st_mtime_ns for p in current.path.rglob("*")}
    preview = cut(dry_run=True)
    assert files == {p: p.stat().st_mtime_ns for p in current.path.rglob("*")}
    report = cut()
    assert replace(preview, dry_run=False) == report
    restored = local.recover(current.path, use_checkpoint=False)
    assert report.after == summarize(restored)
    assert report.after.branches == (maintenance.Branch("a", "b2", True, 1, "kept"),)
    history = restored.view.agents["a"]
    assert history.head().root == before.view.root("a")
    assert history.output_index == 9 and history.next_branch == 3
    assert not (current.path / "objects" / Ref.of(b"retire").digest).exists()
    assert restored.read(Ref.of(b"shared")) == b"shared"
    assert restored.view.published(operation) == before.view.published(operation)
    assert restored.view.attempts == before.view.attempts

    async with Journal.open(tmp_path, sid) as resumed:
        with pytest.raises(Conflict, match="stale"):
            await _add(resumed, current.view.rewind("a", "kept"))
        correction = billed.model_copy(update={"observation": 2, "usage": Ref.of(b"actual")})
        await _add(resumed, correction, objects=(b"actual",))
        await _add(resumed, resumed.view.rewind("a", "kept"))
        assert resumed.view.cursor("a").branch == "b3"
    # The selected, empty b3 still points at a root from the now-retired b1.
    maintain(
        tmp_path,
        sid,
        workspace=tmp_path,
        expected=resumed.snapshot.manifest,
        drop_branch="b2",
        keep_turns=0,
    )
    async with Journal.open(tmp_path, sid) as live:
        assert live.view.turns("a") == ()
        assert live.view.root("a").messages == (Ref.of(b"shared"),)
        assert live.view.attempts["cost"] == correction
        live.view.agents["a"].check_origin(Origin.at(live.view.cursor("a"), "empty"))
        await _add(
            live,
            Revised(
                cursor=live.view.cursor("a"),
                cause="wake",
                revision="wake",
                turn="shared",
                root=Root(),
            ),
        )


async def test_last_turn_retention_is_a_union_and_does_not_prune_other_agents(
    tmp_path: Path,
) -> None:
    async with _new(tmp_path) as writer:
        await _add(
            writer,
            *(Initialized(agent=name, revision="base", root=Root()) for name in ("a", "other")),
        )
        for turn in ("A", "B", "C"):
            await _turn(writer, turn)
        await _add(writer, writer.view.rewind("a", "C"))
        for turn in ("1", "2"):
            await _turn(writer, turn, agent="other")
    call = partial(
        maintain, tmp_path, writer.session_id, workspace=tmp_path, expected=writer.snapshot.manifest
    )
    with pytest.raises(Conflict, match="agent"):
        call(drop_branch="b1")
    with pytest.raises(Conflict, match="selected"):
        call(agent="a", drop_branch="b2")
    with pytest.raises(ValueError):
        call(keep_turns=-1)
    with pytest.raises(ValueError):
        call(gc_only=True, keep_turns=0)
    call(agent="a", keep_turns=1)
    after = local.read_session(tmp_path, writer.session_id)
    # b2 needs B and its base. b1 shares that history and additionally needs C.
    assert after.view.turns("a", "b1") == ("B", "C")
    assert after.view.turns("a", "b2") == ("B",)
    assert after.view.turns("other") == ("1", "2")
    assert after.view.root("other") == writer.view.root("other")


def _child(origin: Origin) -> ChildObserved:
    return ChildObserved(
        origin=origin,
        session_id=uuid4().hex,
        instance=uuid4().hex,
        through_seq=1,
        segment="a" * 64,
    )


async def test_launch_can_deliver_beyond_floor_but_consumed_body_is_not_replayable(
    tmp_path: Path,
) -> None:
    async with _new(tmp_path) as writer:
        await _add(writer, Initialized(agent="a", revision="base", root=Root()))
        launch = Origin.at(writer.view.cursor("a"), "launch")
        consumed = Parked(origin=launch, delivery="used", message=Ref.of(b"read"))
        pending = Parked(origin=launch, delivery="waiting", message=Ref.of(b"unread"))
        await _add(writer, _child(launch), consumed, pending, objects=(b"read", b"unread"))
        await _turn(writer, "A", deliveries=("used",))
    sid = writer.session_id
    maintain(tmp_path, sid, workspace=tmp_path, expected=writer.snapshot.manifest, keep_turns=0)
    async with Journal.open(tmp_path, sid) as live:
        assert launch.revision not in live.view.agents["a"].revisions
        assert live.view.children == writer.view.children
        assert live.view.pending("a") == ("waiting",)
        assert live.snapshot.read(pending.message) == b"unread"
        assert "used" in live.view.consumed and "used" not in live.view.inbox
        assert not (live.snapshot.path / "objects" / consumed.message.digest).exists()
        with pytest.raises(Conflict, match="consumed"):
            await _add(live, consumed, objects=(b"read",))
        late = Parked(origin=launch, delivery="result", message=Ref.of(b"child"))
        forged = launch.model_copy(update={"action": "other"})
        with pytest.raises(Conflict):
            await _add(live, late.model_copy(update={"origin": forged}), objects=(b"child",))
        await _add(live, late, objects=(b"child",))
    assert local.recover(live.snapshot.path, use_checkpoint=False).view.pending("a") == (
        "waiting",
        "result",
    )


@pytest.mark.parametrize("reason", ["child", "pending"])
async def test_pending_branch_cannot_be_dropped(tmp_path: Path, reason: str) -> None:
    async with _new(tmp_path) as writer:
        await _add(writer, Initialized(agent="a", revision="base", root=Root()))
        await _turn(writer, "A")
        origin = Origin.at(writer.view.cursor("a"), "action")
        if reason == "child":
            await _add(writer, _child(origin))
        else:
            await _add(writer, Parked(origin=origin, delivery="mail", message=Ref.of(b"A")))
        await _add(writer, writer.view.rewind("a", "A"))
    with pytest.raises(Conflict):
        maintain(
            tmp_path,
            writer.session_id,
            workspace=tmp_path,
            expected=writer.snapshot.manifest,
            drop_branch="b1",
        )
    assert local.read_session(tmp_path, writer.session_id) == writer.snapshot


async def test_gc_only_reconciles_durability_before_unlinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _new(tmp_path) as writer:
        await _add(writer, Titled(title="one"))
    before = writer.snapshot
    path = before.path
    obsolete = path / "journal" / packing.filename(before.chain[-1])
    call = partial(maintain, tmp_path, path.name, workspace=tmp_path)

    def fail(*args, **kwargs):
        raise OSError("injected")

    with monkeypatch.context() as m:
        m.setattr(retention, "sweep", fail)
        with pytest.raises(OSError):
            call(expected=before.manifest)
    published = local.read_session(tmp_path, path.name)
    assert published.view.sequence == before.view.sequence + 1
    gc = partial(call, expected=published.manifest, gc_only=True)
    with monkeypatch.context() as m:
        m.setattr(storage, "_republish", fail)
        preview = gc(dry_run=True)
        with pytest.raises(OSError):
            gc()
        assert obsolete.exists()
    assert gc() == replace(preview, dry_run=False)
    assert not obsolete.exists()
    assert local.read_session(tmp_path, path.name) == published


async def test_only_top_level_idle_session_in_expected_workspace(tmp_path: Path) -> None:
    async with _new(tmp_path) as writer:
        await _add(writer, Initialized(agent="a", revision="base", root=Root(), interrupted=True))
    current = writer.snapshot
    home = current.path / "children"
    home.mkdir(mode=0o700)
    async with _new(home) as child:
        await _add(child, Titled(title="nested"))
    with pytest.raises(Conflict, match="top-level"):
        maintain(home, child.session_id, workspace=home, expected=child.snapshot.manifest)
    with pytest.raises(Conflict, match="workspace"):
        maintain(tmp_path, writer.session_id, workspace=home, expected=current.manifest)
    for unsafe in ("latest", ".locks", "../missing"):
        with pytest.raises(ValueError):
            maintain(tmp_path, unsafe, workspace=tmp_path, expected=current.manifest)
    call = partial(
        maintain, tmp_path, writer.session_id, workspace=tmp_path, expected=current.manifest
    )
    with retention.reading(current.path), pytest.raises(retention.Busy):
        call()
    with (
        SessionLockStore(current.path.parent).checkpoint(current.path),
        pytest.raises(retention.Busy),
    ):
        call()
    with pytest.raises(Conflict, match="interrupted"):
        call(keep_turns=0)
    assert local.read_session(tmp_path, writer.session_id) == current


async def test_packed_dry_run_counts_actual_physical_files(tmp_path: Path) -> None:
    pytest.importorskip("compression.zstd")
    async with _new(tmp_path, packed=True) as writer:
        for n in range(packing.WIDTH + 1):
            await _add(writer, Titled(title=str(n)))
    directory = writer.snapshot.path / "journal"
    sizes = [p.stat().st_size for p in directory.iterdir()]
    assert list(directory.glob("*.pack"))
    call = partial(
        maintain, tmp_path, writer.session_id, workspace=tmp_path, expected=writer.snapshot.manifest
    )
    preview = call(dry_run=True)
    assert preview.reclaimed == retention.Sweep(len(sizes), sum(sizes))
    assert call() == replace(preview, dry_run=False)
