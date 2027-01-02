"""Corrupt published data is never repaired implicitly, even on a hidden branch."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.session.journal import local, wire
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import Batch, Initialized, Ref, Revised, Root, Titled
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
    pytest.mark.skipif(os.name != "posix", reason="local POSIX journal"),
]


async def session(home: Path) -> Path:
    async with Journal.create(home) as writer:

        def batch(event: Initialized | Revised) -> Batch:
            return Batch(instance=writer.view.instance, events=(event,))

        await writer.commit(batch(Initialized(agent="a", revision="base", root=Root())))
        for step in ("prompt", "completed"):
            await writer.commit(
                batch(
                    Revised(
                        cursor=writer.view.cursor("a"),
                        turn="A",
                        revision=step,
                        cause=step,
                        root=Root(messages=(Ref.of(b"private"),)),
                    )
                ),
                (b"private",),
            )
        await writer.commit(
            Batch(instance=writer.view.instance, events=(writer.view.rewind("a", "A"),))
        )
    return home / "sessions-v9" / writer.session_id


async def test_repeated_digest_cannot_disagree_about_object_size(tmp_path: Path) -> None:
    folder = await session(tmp_path)
    snapshot = local.recover(folder)
    ref = Ref.of(b"private")
    # A valid new segment, but the two references name one object with
    # conflicting lengths. Deduplication must not skip the second check.
    batch = Batch(
        instance=snapshot.view.instance,
        events=(
            Initialized(
                agent="b",
                revision="other",
                root=Root(messages=(ref, ref.model_copy(update={"size": ref.size + 1}))),
            ),
        ),
    )
    manifest, data = wire.encode(snapshot.manifest, "c" * 32, batch)
    assert manifest.tip is not None
    segment = folder / "journal" / f"{manifest.tip.commit_id}.jsonl"
    segment.write_bytes(data)
    segment.chmod(0o600)
    (folder / "session.json").write_bytes(manifest.encoded())
    with pytest.raises(CorruptJournal):
        local.recover(folder)


def canonical(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def corrupt_segment(folder: Path, problem: str) -> None:
    path = folder / "session.json"
    manifest = json.loads(path.read_bytes())
    tip = manifest["tip"]
    latest = folder / "journal" / (tip["commit_id"] + ".jsonl")
    data = latest.read_bytes()
    header, record = map(json.loads, data.splitlines())
    parent = folder / "journal" / (header["previous"]["commit_id"] + ".jsonl")
    if problem == "old-valid-segment":
        parent.write_bytes(
            next(p for p in parent.parent.iterdir() if p not in (parent, latest)).read_bytes()
        )
        return
    if problem == "missing-segment":
        parent.unlink()
        return
    if problem == "order":
        header["sequence"] += 1
    elif problem == "gap":
        header["previous"]["sequence"] -= 1
    elif problem == "cycle":
        header["previous"]["commit_id"] = tip["commit_id"]
    elif problem == "digest":
        header["request_digest"] = "0" * 64
    elif problem == "unknown-format":
        header["version"] = 2
    elif problem == "foreign":
        header["instance"] = "a" * 32
    elif problem == "count":
        header["count"] += 1
    elif problem == "unknown-record":
        record["kind"] = "new.kind"
    elif problem == "missing-operation":
        del header["operation"]
    elif problem == "path":
        header["previous"]["commit_id"] = "../not-a-batch"
    elif problem == "invalid-base":
        record["base"] = "completed"
        # Both the request digest and segment digest are valid. Only the fold can reject this.
        altered = Batch.model_validate_json(
            canonical(
                {
                    "instance": manifest["instance"],
                    "operation": header["operation"],
                    "events": [record],
                }
            )
        )
        header["request_digest"] = altered.fingerprint().hex()
    data = canonical(header) + b"\n" + canonical(record) + b"\n"
    if problem == "torn":
        data = data[:-1]
    if problem == "duplicate-key":
        data = b'{"version":1,' + data[1:]
    # Recompute outer framing so each inner validation is actually exercised.
    latest.write_bytes(data)
    tip["segment"] = Ref.of(data).model_dump()
    path.write_bytes(canonical(manifest))


@pytest.mark.parametrize(
    "problem",
    [
        "old-valid-segment",
        "missing-segment",
        "order",
        "gap",
        "cycle",
        "digest",
        "unknown-format",
        "foreign",
        "count",
        "unknown-record",
        "missing-operation",
        "path",
        "invalid-base",
        "torn",
        "duplicate-key",
    ],
)
async def test_recovery_rejects_a_damaged_chain_and_releases_the_lease(
    tmp_path: Path, problem: str
) -> None:
    folder = await session(tmp_path)
    corrupt_segment(folder, problem)
    for _ in range(2):
        with pytest.raises(CorruptJournal):
            Journal.open(tmp_path, folder.name)
    with pytest.raises(CorruptJournal):
        read_session(tmp_path, folder.name)


@pytest.mark.parametrize(
    "problem",
    [
        "hidden",
        "symlink",
        "directory-link",
        "missing",
        "fifo",
        "permissions",
        "manifest-link",
        "extra",
        "oversize",
        "foreign-id",
    ],
)
async def test_missing_or_untrusted_files_are_not_treated_as_empty(
    tmp_path: Path, problem: str
) -> None:
    folder = await session(tmp_path)
    snap = read_session(tmp_path, folder.name)
    assert snap.view.root("a") == Root()
    old = snap.view.root("a", "b1").messages[0]
    path = folder / "objects" / old.digest
    manifest = folder / "session.json"
    if problem == "hidden":
        path.write_bytes(b"changed")
        with pytest.raises(CorruptJournal):
            snap.read(old)
    elif problem == "symlink":
        other = path.rename(tmp_path / "same-content")
        path.symlink_to(other)
    elif problem == "directory-link":
        other = path.parent.rename(tmp_path / "other")
        path.parent.symlink_to(other, target_is_directory=True)
    elif problem == "missing":
        path.unlink()
    elif problem == "fifo":
        path.unlink()
        os.mkfifo(path, 0o600)
    elif problem == "permissions":
        path.chmod(0o644)
    elif problem == "manifest-link":
        other = manifest.rename(tmp_path / "other")
        manifest.symlink_to(other)
    elif problem == "extra":
        manifest.write_bytes(canonical({**json.loads(manifest.read_bytes()), "append": []}))
    elif problem == "oversize":
        manifest.write_bytes(b" " * 8192)
    elif problem == "foreign-id":
        manifest.write_bytes(
            canonical({**json.loads(manifest.read_bytes()), "session_id": "0" * 32})
        )
    with pytest.raises(CorruptJournal):
        read_session(tmp_path, folder.name)


async def test_only_reachable_objects_and_generated_paths_are_addressable(tmp_path: Path) -> None:
    folder = await session(tmp_path)
    orphan = Ref.of(b"orphan")
    (folder / "objects" / orphan.digest).write_bytes(b"orphan")
    (folder / "journal" / ("f" * 32 + ".jsonl")).write_bytes(b"partial")
    snap = read_session(tmp_path, folder.name)
    assert snap.view.sequence == 4
    with pytest.raises(ValueError):
        snap.read(orphan)
    for invalid in ("../sessions", str(folder), folder.name + "/..", "a" * 31, "a" * 32 + "\n"):
        with pytest.raises(ValueError):
            Journal.open(tmp_path, invalid)
    alias = folder.parent / ("b" * 32)
    alias.symlink_to(folder, target_is_directory=True)
    with pytest.raises(OSError):
        Journal.open(tmp_path, alias.name)


async def test_reusing_orphan_needs_the_original_bytes_and_must_not_clobber(tmp_path: Path) -> None:
    async with Journal.create(tmp_path) as writer:
        wanted = Ref.of(b"needed")
        target = tmp_path / "sessions-v9" / writer.session_id / "objects" / wanted.digest
        target.write_bytes(b"poison")
        target.chmod(0o600)
        batch = Batch(
            instance=writer.view.instance,
            events=(Initialized(agent="a", revision="base", root=Root(messages=(wanted,))),),
        )
        with pytest.raises(ValueError):
            await writer.commit(batch)
        with pytest.raises(ValueError):
            await writer.commit(batch, (b"wrong",))
        with pytest.raises(ValueError):
            await writer.commit(batch, (b"needed",))
        assert target.read_bytes() == b"poison"
        assert read_session(tmp_path, writer.session_id).view.sequence == 0
        target.unlink()
        assert await writer.commit(batch, (b"needed",)) == 1


async def test_segment_size_limit_does_not_stop_later_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.create(tmp_path) as writer:
        batch = Batch(instance=writer.view.instance, events=(Titled(title="big"),))
        with monkeypatch.context() as limits:
            limits.setattr(wire, "MAX_SEGMENT", 1)
            with pytest.raises(Conflict, match="oversized journal segment"):
                await writer.commit(batch)
        assert read_session(tmp_path, writer.session_id).view.sequence == 0
        assert await writer.commit(batch) == 1


async def test_missing_session_does_not_create_lock_state(tmp_path: Path) -> None:
    base = tmp_path / "sessions-v9"
    base.mkdir(mode=0o700)
    for reader in (read_session, Journal.open):
        with pytest.raises(FileNotFoundError):
            reader(tmp_path, "c" * 32)
    assert not (base / ".locks").exists()


async def test_bad_requests_do_not_pause_valid_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Journal.create(tmp_path) as writer:
        valid = Batch(instance=writer.view.instance, events=(Titled(title="valid"),))
        untyped: Any = valid.model_dump()
        with pytest.raises(TypeError):
            await writer.commit(untyped)
        with monkeypatch.context() as m:
            m.setattr(local.wire, "MAX_SEGMENT", 10)
            with pytest.raises(ValueError):
                await writer.commit(valid)
        with pytest.raises(ValueError):
            await writer.commit(valid, (b"unexpected",))
        with pytest.raises(ValueError):
            await writer.commit(
                Batch(instance=writer.view.instance, events=(Titled(title="all"),) * 4097)
            )
        assert await writer.commit(valid) == 1


async def test_owner_refuses_to_overwrite_an_unexpected_manifest(tmp_path: Path) -> None:
    writer = Journal.create(tmp_path)
    path = tmp_path / "sessions-v9" / writer.session_id / "session.json"
    initial = path.read_bytes()
    await writer.commit(Batch(instance=writer.view.instance, events=(Titled(title="A"),)))
    path.write_bytes(initial)
    for _ in range(2):
        with pytest.raises(Stopped):
            await writer.commit(Batch(instance=writer.view.instance, events=(Titled(title="B"),)))
    await writer.aclose(abort=True)
    assert path.read_bytes() == initial


@pytest.mark.parametrize("phase", ["create", "open"])
async def test_acquisition_sync_errors_leave_no_partial_directory_or_leaked_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    # Fail each actual sync in turn, including lease metadata, without assuming
    # the number of calls used by the lock implementation.
    for fail_at in range(1, 12):
        home = tmp_path / str(fail_at)
        home.mkdir()
        folder = await session(home) if phase == "open" else None
        fsync = os.fsync
        count = 0

        def flush(fd: int) -> None:
            nonlocal count
            count += 1
            if count == fail_at:
                raise OSError("simulated sync failure")
            fsync(fd)

        with monkeypatch.context() as m:
            m.setattr(os, "fsync", flush)
            try:
                writer = Journal.open(home, folder.name) if folder else Journal.create(home)
            except OSError:
                assert count >= fail_at
            else:
                await writer.aclose()
                assert count < fail_at
                break
        for path in (home / "sessions-v9").glob("[!.]*"):
            async with Journal.open(home, path.name) as recovered:
                assert recovered.view.sequence == (4 if folder else 0)
    else:
        pytest.fail("acquisition did not succeed after all fault points")


@pytest.mark.parametrize("reconcile", [True, False])
async def test_live_owner_stops_on_a_malformed_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reconcile: bool
) -> None:
    writer = Journal.create(tmp_path)
    path = tmp_path / "sessions-v9" / writer.session_id / "session.json"
    batch = Batch(instance=writer.view.instance, events=(Titled(title="wanted"),))
    if reconcile:

        def fail(_: Any) -> None:
            raise OSError("lost acknowledgement")

        monkeypatch.setattr(writer, "_acknowledge", fail)
        with pytest.raises(Uncertain):
            await writer.commit(batch)
    path.write_bytes(b"{}")
    with pytest.raises(CorruptJournal):
        await writer.commit(batch)
    with pytest.raises(Stopped):
        await writer.commit(batch)
    await writer.aclose(abort=True)
    assert path.read_bytes() == b"{}"
