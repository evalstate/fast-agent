"""Native Windows v9 maintenance: tree exclusion, publication and reclamation."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from fast_agent.session.journal import _files, local, retention, wire
from fast_agent.session.journal.maintenance import maintain, summarize
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import Batch, Initialized, Ref, Revised, Root
from fast_agent.session.journal.storage import Journal, Uncertain
from fast_agent.session.locking import SessionBusyError, SessionLockStore

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="native Windows maintenance")


@pytest.fixture
def snapshot(tmp_path: Path) -> local.Snapshot:
    writer = Journal._create_new(tmp_path, wire.Manifest.empty(uuid4().hex, workspace=tmp_path))
    try:
        initial = Initialized(agent="a", revision="base", root=Root(messages=(Ref.of(b"initial"),)))
        writer.commit_sync(Batch(instance=writer.view.instance, events=(initial,)), (b"initial",))
        for cause in ("prompt", "completed"):
            change = Revised(
                cursor=writer.view.cursor("a"),
                revision=cause,
                cause=cause,
                turn="one",
                root=Root(messages=(Ref.of(b"current"),)),
            )
            writer.commit_sync(
                Batch(instance=writer.view.instance, events=(change,)), (b"current",)
            )
        return writer.snapshot
    finally:
        writer.close_sync()


def test_concrete_ids_only(tmp_path: Path, snapshot: local.Snapshot) -> None:
    for sid in ("latest", "CON.txt", "a.", "a:stream", "../file"):
        with pytest.raises(ValueError):
            maintain(tmp_path / "absent", sid, workspace=tmp_path, expected=snapshot.manifest)


def test_owner_checkpoint_and_descendant_pins(tmp_path: Path, snapshot: local.Snapshot) -> None:
    path = snapshot.path
    call = partial(maintain, tmp_path, path.name, workspace=tmp_path, expected=snapshot.manifest)
    owner = Journal.open(tmp_path, path.name)
    try:
        with pytest.raises(SessionBusyError):
            call()
    finally:
        owner.close_sync()
    with SessionLockStore(path.parent).checkpoint(path), pytest.raises(retention.Busy):
        call()

    child = path
    for part in ("children", "sessions-v9", uuid4().hex, "children", uuid4().hex):
        child /= part
        child.mkdir(mode=0o700)
    with retention.reading(child), snapshot.reader(), pytest.raises(retention.Busy):
        call()
    with retention.reading(child), pytest.raises(retention.Busy):
        call(gc_only=True)
    with retention.exclusive(path):
        with pytest.raises(retention.Busy), retention.reading(child):
            pytest.fail("descendant bypassed maintenance")
    assert local.read_session(tmp_path, path.name) == snapshot


def test_guard_outlives_removed_session(tmp_path: Path, snapshot: local.Snapshot) -> None:
    path = snapshot.path.parent / uuid4().hex
    path.mkdir(mode=0o700)
    with retention.exclusive(path):
        path.rmdir()
        path.mkdir(mode=0o700)
        with pytest.raises(retention.Busy), retention.reading(path):
            pytest.fail("replacement session bypassed maintenance")


def test_review_cut_recover_and_rebase(tmp_path: Path, snapshot: local.Snapshot) -> None:
    path = snapshot.path
    call = partial(maintain, tmp_path, path.name, workspace=tmp_path)
    obsolete = path / "objects" / Ref.of(b"initial").digest
    unknown = path / "journal" / "notes.jsonl"
    unknown.write_bytes(b"keep")
    review = call(expected=snapshot.manifest, keep_turns=0, dry_run=True)
    assert obsolete.exists() and local.read_session(tmp_path, path.name) == snapshot
    assert call(expected=snapshot.manifest, keep_turns=0) == replace(review, dry_run=False)
    assert not obsolete.exists() and unknown.read_bytes() == b"keep"
    current = local.read_session(tmp_path, path.name)
    assert review.after == summarize(current)
    assert current.read(Ref.of(b"current")) == b"current"
    assert current.view.turns("a") == ()
    with pytest.raises(Conflict, match="stale"):
        call(expected=snapshot.manifest)
    assert current.manifest.baseline is not None
    old_image = path / "baselines" / current.manifest.baseline.ref.digest
    assert old_image.exists()
    call(expected=current.manifest)
    assert not old_image.exists()
    assert local.read_session(tmp_path, path.name).read(Ref.of(b"current")) == b"current"


def test_uncertain_cut_requires_gc_reconciliation(
    tmp_path: Path, snapshot: local.Snapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = snapshot.path
    pointer = path / "session.json"
    obsolete = path / "objects" / Ref.of(b"initial").digest
    call = partial(maintain, tmp_path, path.name, workspace=tmp_path)
    sync = _files.sync

    def fail_after_switch(folder: _files.Directory) -> None:
        if sys.platform == "win32" and folder.path == path:
            if pointer.read_bytes() != snapshot.manifest.encoded():
                raise OSError("simulated flush failure")
        sync(folder)

    with monkeypatch.context() as patch:
        patch.setattr(_files, "sync", fail_after_switch)
        with pytest.raises(Uncertain):
            call(expected=snapshot.manifest, keep_turns=0)
    current = local.read_session(tmp_path, path.name)
    assert current.view.sequence == snapshot.view.sequence + 1
    assert obsolete.exists()
    gc = partial(call, expected=current.manifest, gc_only=True)
    review = gc(dry_run=True)
    with pointer.open("rb"), pytest.raises(OSError):
        gc()  # Incompatible sharing prevents republishing the manifest.
    assert obsolete.exists()
    assert gc() == replace(review, dry_run=False)
    assert not obsolete.exists() and local.read_session(tmp_path, path.name) == current


def test_gc_refuses_redirected_baselines_before_first_unlink(
    tmp_path: Path, snapshot: local.Snapshot
) -> None:
    path = snapshot.path
    orphan = path / "journal" / ("a" * 32 + ".jsonl")
    orphan.write_bytes(b"orphan")
    outside = path / "outside"
    outside.mkdir(mode=0o700)
    target = outside / Ref.of(b"other").digest
    target.write_bytes(b"other")
    subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/j", "baselines", "outside"], cwd=path, check=True
    )
    with pytest.raises((ValueError, OSError)):
        maintain(tmp_path, path.name, workspace=tmp_path, expected=snapshot.manifest, gc_only=True)
    assert orphan.read_bytes() == b"orphan" and target.read_bytes() == b"other"


def test_gc_refuses_unsafe_orphan(tmp_path: Path, snapshot: local.Snapshot) -> None:
    path = snapshot.path
    orphan = path / "objects" / Ref.of(b"orphan").digest
    orphan.write_bytes(b"orphan")
    subprocess.run(["icacls.exe", str(orphan), "/grant", "*S-1-1-0:R"], check=True)
    for dry_run in (True, False):
        with pytest.raises(ValueError):
            maintain(
                tmp_path,
                path.name,
                workspace=tmp_path,
                expected=snapshot.manifest,
                gc_only=True,
                dry_run=dry_run,
            )
        assert orphan.read_bytes() == b"orphan"
