"""Retention changes the mandatory root, not the identity of already published work."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from fast_agent.session.journal import baseline, checkpoint, local, retention, wire
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import (
    AttemptObserved,
    Batch,
    ChildObserved,
    Initialized,
    Origin,
    Parked,
    Profiled,
    Receipt,
    Ref,
    Revised,
    Root,
    Titled,
)
from fast_agent.session.journal.storage import CorruptJournal, Journal, Uncertain
from fast_agent.session.locking import SessionLockStore

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from fast_agent.session.journal.records import Record


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="private local journal"),
]


@pytest.fixture(autouse=True)
def private_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(checkpoint, "MIN_COMMITS", 1)


@contextmanager
def maintenance(path: Path) -> Generator[None]:
    locks = SessionLockStore(path.parent)
    lease = locks.acquire_owner(path, started_at="test", surface="test", token=uuid4().hex)
    try:
        with retention.exclusive(path), locks.checkpoint(path):
            yield
    finally:
        lease.release()


async def add(writer: Journal, *events: Record, objects: tuple[bytes, ...] = ()) -> Batch:
    batch = Batch(instance=writer.view.instance, events=events)
    await writer.commit(batch, objects)
    return batch


async def saved(home: Path, *, packed: bool = False) -> local.Snapshot:
    async with Journal.create(home, packed=packed) as writer:
        root = Root(messages=(Ref.of(b"visible"),))
        await add(writer, Initialized(agent="a", revision="base", root=root), objects=(b"visible",))
    return writer.snapshot


async def test_rebase_preserves_pending_work_with_original_receipts_and_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile, message = Ref.of(b"profile"), Ref.of(b"message")
    root = Root(messages=(message,), archives=(message,), registry=message)
    async with Journal.create(tmp_path) as writer:
        first = await add(
            writer,
            Initialized(agent="a", revision="base", root=root),
            Profiled(profile=profile),
            objects=(b"message", b"profile"),
        )
        cursor = writer.view.cursor("a")
        origin = Origin.at(cursor, "inference")
        attempt = AttemptObserved(origin=origin, attempt="run", observation=1, usage=Ref.of(b"est"))
        await add(
            writer,
            attempt,
            Parked(origin=origin, delivery="mail", message=message),
            Revised(cursor=cursor, cause="prompt", revision="A", turn="A", root=root),
            objects=(b"est",),
        )
        pending = await add(
            writer,
            attempt.model_copy(update={"observation": 2, "usage": Ref.of(b"actual")}),
            Revised(
                cursor=writer.view.cursor("a"),
                cause="checkpoint",
                revision="request",
                turn="A",
                root=root,
                pending=("call",),
            ),
            objects=(b"actual",),
        )
    before = writer.snapshot
    path = before.path
    old_segment = path / "journal" / (before.chain[-1].commit_id + ".jsonl")
    with maintenance(path):
        after = baseline.publish(before, before.view)
        assert old_segment.is_file()  # Reclamation is separate from the switch.
        assert local.recover(path).cached_sequence == 0  # Old authenticated cache is stale.
        assert after.view == replace(before.view, sequence=4)
        assert after.view.published(first) == 1 and after.view.published(pending) == 3
        assert after.manifest.depth == len(after.chain) == 1
        assert after.manifest.profile == profile
        assert after.reachable == {profile, message, Ref.of(b"actual")}
        marker = path / "journal" / (after.chain[0].commit_id + ".jsonl")
        assert (
            wire.decode_cut(after.manifest, after.chain[0], marker.read_bytes())
            == before.manifest.tip
        )
        retention.sweep(after)
    assert not old_segment.exists()
    assert not (path / "objects" / Ref.of(b"est").digest).exists()
    assert local.recover(path, use_checkpoint=False) == after
    assert after.read(profile) == b"profile"
    with pytest.raises(Conflict):
        before.read(message)  # Even bytes shared with the new root don't revive a stale pin.

    async with Journal.open(tmp_path, path.name) as live:
        assert live.view.pending("a") == ("mail",)
        assert live.view.agents["a"].head().pending == ("call",)
        with pytest.raises(Conflict, match="operation ID reused"):
            await live.commit(first.model_copy(update={"events": (Titled(title="changed"),)}))
        await add(
            live,
            Revised(
                cursor=live.view.cursor("a"),
                cause="failed",
                revision="closed",
                turn="A",
                root=root,
                receipts=(Receipt(call="call", outcome="unknown"),),
            ),
            Profiled(profile=Ref.of(b"new")),
            objects=(b"new",),
        )
    latest = local.read_session(tmp_path, path.name)
    assert latest == live.snapshot == local.recover(path, use_checkpoint=False)
    assert latest.cached_sequence == latest.view.sequence == 5
    assert latest.view.profile == latest.manifest.profile == Ref.of(b"new")
    assert latest.manifest.baseline is not None
    assert latest.retained == (
        sum(item.segment.size for item in latest.chain)
        + latest.manifest.baseline.ref.size
        + sum(item.size for item in latest.reachable)
    )
    with monkeypatch.context() as limits:
        limits.setattr(baseline, "MAX_IMAGE_BYTES", latest.manifest.baseline.ref.size - 1)
        for cached in (False, True):
            with pytest.raises(CorruptJournal):
                local.recover(path, use_checkpoint=cached)
    (tmp_path / "state" / "fast-agent" / "journal-checkpoint.key").unlink()
    assert local.recover(path) == latest
    assert local.recover(path).cached_sequence == 0
    with maintenance(path):
        second = baseline.publish(latest, latest.view)
        assert second.view.sequence == 6 and profile not in second.reachable
        retention.sweep(second)
    assert local.recover(path) == second
    assert second.view.published(pending) == 3


async def test_pruned_parent_is_an_explicit_floor_for_shared_branch_and_late_usage(
    tmp_path: Path,
) -> None:
    async with Journal.create(tmp_path) as writer:
        old = Root(messages=(Ref.of(b"forgotten"),), output_index=90)
        await add(
            writer, Initialized(agent="z", revision="base", root=old), objects=(b"forgotten",)
        )
        origin = Origin.at(writer.view.cursor("z"), "background")
        attempt = AttemptObserved(origin=origin, attempt="bill", observation=1)
        child = ChildObserved(
            origin=origin,
            session_id=uuid4().hex,
            instance=uuid4().hex,
            through_seq=1,
            segment="1" * 64,
        )
        await add(
            writer,
            attempt,
            child,
            Parked(origin=origin, delivery="waiting", message=Ref.of(b"notification")),
            objects=(b"notification",),
        )
        for turn in ("A", "B"):
            for cause in ("prompt", "completed"):
                await add(
                    writer,
                    Revised(
                        cursor=writer.view.cursor("z"),
                        cause=cause,
                        turn=turn,
                        revision=turn + cause,
                        root=Root(messages=(Ref.of(b"shared"),), output_index=3),
                    ),
                    objects=(b"shared",),
                )
        await add(writer, writer.view.rewind("z", "B"))
    before = writer.snapshot
    agent = before.view.agents["z"]
    revisions = agent.revisions.copy()
    del revisions["base"], revisions["Aprompt"]
    revisions["Acompleted"] = replace(revisions["Acompleted"], parent=None)
    trimmed = replace(
        agent,
        revisions=MappingProxyType(revisions),
        bases=MappingProxyType({"B": "Acompleted"}),
    )
    view = replace(before.view, agents=MappingProxyType({"z": trimmed}))
    estimate = baseline.estimate(before, view)
    assert not (before.path / "baselines").exists()
    with maintenance(before.path):
        result = baseline.publish(before, view)
        assert result.retained == estimate
        retention.sweep(result)
    assert not (before.path / "objects" / Ref.of(b"forgotten").digest).exists()
    async with Journal.open(tmp_path, before.path.name) as live:
        assert live.snapshot == result
        assert live.view.cursor("z") == before.view.cursor("z")
        assert live.view.turns("z", "b1") == ("B",) and not live.view.turns("z")
        assert live.view.agents["z"].output_index == 90
        assert live.view.agents["z"].next_branch == 3
        assert live.view.pending("z") == ()  # Still parked on b1.
        await add(
            live,
            attempt.model_copy(update={"observation": 2, "usage": Ref.of(b"correction")}),
            child.model_copy(update={"through_seq": 2, "segment": "2" * 64}),
            Revised(
                cursor=live.view.cursor("z"), cause="wake", turn="A", revision="wake", root=Root()
            ),
            objects=(b"correction",),
        )
    assert local.recover(result.path, use_checkpoint=False) == live.snapshot


async def test_packed_group_and_checkpoint_seam_are_relative_to_retained_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("compression.zstd")
    monkeypatch.setattr(checkpoint, "MIN_COMMITS", 16)
    original = await saved(tmp_path, packed=True)
    path = original.path
    with maintenance(path):
        cut = baseline.publish(original, original.view)
    async with Journal.open(tmp_path, path.name) as live:
        for step in range(24):
            await add(live, Titled(title=str(step)))
    async with Journal.open(tmp_path, path.name) as live:
        assert live.snapshot.cached_sequence == 26
        for step in range(24, 64):
            await add(live, Titled(title=str(step)))
        seam = local.recover(path)
        assert seam == live.snapshot and seam.cached_sequence == 26
        assert [t.sequence for t in seam.chain if t.pack] == [65]
    with maintenance(path):
        retention.sweep(seam)
    assert not (path / "journal" / (cut.chain[0].commit_id + ".jsonl")).exists()
    assert local.recover(path) == seam == local.recover(path, use_checkpoint=False)
    assert local.recover(path).cached_sequence == 66
    assert seam.manifest.baseline is not None
    (path / "baselines" / seam.manifest.baseline.ref.digest).unlink()
    for cached in (False, True):
        with pytest.raises(CorruptJournal):
            local.recover(path, use_checkpoint=cached)


@pytest.mark.parametrize(
    "problem", ["foreign", "index", "operation", "missing", "unknown", "noncanonical"]
)
async def test_even_redigested_invalid_mandatory_state_is_rejected(
    tmp_path: Path, problem: str
) -> None:
    original = await saved(tmp_path)
    path = original.path
    if problem == "missing":
        async with Journal.open(tmp_path, path.name) as writer:
            await add(writer, Titled(title="another receipt"))
        original = writer.snapshot
    with maintenance(path):
        cut = baseline.publish(original, original.view)
    assert cut.manifest.baseline is not None
    tip = cut.chain[0]
    image = json.loads((path / "baselines" / cut.manifest.baseline.ref.digest).read_bytes())
    if problem == "foreign":
        image["source"]["instance"] = uuid4().hex
    elif problem == "index":
        image["state"]["objects"].clear()
    elif problem == "operation":
        operation = next(iter(image["state"]["operations"].values()))
        operation[1] = 10_000
    elif problem == "missing":
        image["state"]["operations"].popitem()
    elif problem == "unknown":
        image["version"] = 2
    data = json.dumps(image, separators=(",", ":")).encode()
    if problem == "noncanonical":
        data += b"\n"
    ref = Ref.of(data)
    manifest, marker = wire.encode_cut(original.manifest, tip.commit_id, ref)
    damaged = path / "baselines" / ref.digest
    damaged.write_bytes(data)
    damaged.chmod(0o600)
    (path / "journal" / (tip.commit_id + ".jsonl")).write_bytes(marker)
    (path / "session.json").write_bytes(manifest.encoded())
    with pytest.raises(CorruptJournal):
        local.read_session(tmp_path, path.name)


async def test_stale_writer_rebinding_and_manifest_profile_mismatch_fail_closed(
    tmp_path: Path,
) -> None:
    old = await saved(tmp_path)
    path = old.path
    async with Journal.open(tmp_path, path.name) as writer:
        await add(writer, Profiled(profile=Ref.of(b"live")), objects=(b"live",))
    current = writer.snapshot
    with maintenance(path):
        with pytest.raises(Conflict):
            baseline.publish(old, old.view)
        agent = current.view.agents["a"]
        changed = replace(
            agent, revisions=MappingProxyType({"base": replace(agent.head(), root=Root())})
        )
        with pytest.raises(Conflict):
            baseline.publish(
                current, replace(current.view, agents=MappingProxyType({"a": changed}))
            )
        assert local.recover(path) == current
        cut = baseline.publish(current, current.view)
    tampered = cut.manifest.model_copy(update={"profile": None})
    (path / "session.json").write_bytes(tampered.encoded())
    with pytest.raises(CorruptJournal):
        local.recover(path)


@pytest.mark.parametrize("landed", [False, True])
async def test_failed_switch_leaves_one_whole_chain_and_no_reclamation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, landed: bool
) -> None:
    old = await saved(tmp_path)
    path = old.path
    real_replace = os.replace

    def fail(source, target, **kwargs):
        assert target == "session.json"
        if landed:
            real_replace(source, target, **kwargs)
        raise OSError("failed replace or lost acknowledgement")

    with maintenance(path), monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(Uncertain):
            baseline.publish(old, old.view)
    assert (path / "journal" / (old.chain[0].commit_id + ".jsonl")).is_file()
    async with Journal.open(tmp_path, path.name) as writer:
        assert writer.view == replace(old.view, sequence=2 if landed else 1)
        assert writer.snapshot == local.recover(path, use_checkpoint=False)
        if not landed:
            assert writer.snapshot == old
