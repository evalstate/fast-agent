"""Public contract for the isolated local journal. No v8 session manager."""

from __future__ import annotations

import json
import os
import sys
from typing import TYPE_CHECKING

import pytest

from fast_agent.session.journal.local import list_sessions
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import (
    Batch,
    BranchSelected,
    Initialized,
    Ref,
    Revised,
    Root,
    Titled,
    Value,
)
from fast_agent.session.journal.storage import Journal, read_session
from fast_agent.session.locking import SessionBusyError, SessionClosedError
from fast_agent.session.session_manager import SessionManager

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local POSIX journal"),
]


async def test_default_remains_loose_without_a_codec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setitem(sys.modules, "compression.zstd", None)
    with pytest.raises(NotImplementedError):
        Journal.create(tmp_path, packed=True)
    async with Journal.create(tmp_path) as writer:
        for n in range(64):
            await writer.commit(
                Batch(instance=writer.view.instance, events=(Titled(title=str(n)),))
            )
    path = writer.snapshot.path
    manifest = json.loads((path / "session.json").read_bytes())
    assert manifest["version"] == 9 and "layout" not in manifest
    assert "pack" not in manifest["tip"]
    assert len(list((path / "journal").glob("*.jsonl"))) == 64
    assert read_session(tmp_path, writer.session_id) == writer.snapshot


async def test_isolated_paired_roots_and_empty_alternative_survive_reopen(tmp_path: Path) -> None:
    async with Journal.create(tmp_path) as writer:
        sid = writer.session_id
        instance = writer.view.instance
        message = b'[{"role":"user","content":"A"}]'
        value = b"packed value"
        before = Root(values=(Value(key="../key", data=Ref.of(value)),))
        after = Root(messages=(Ref.of(message),), values=before.values)
        assert (
            await writer.commit(
                Batch(
                    instance=instance,
                    events=(Initialized(agent="agent", revision="base", root=before),),
                ),
                (value,),
            )
            == 1
        )
        snapshot = read_session(tmp_path, sid)
        assert snapshot.view == writer.view
        assert (
            await writer.commit(
                Batch(
                    instance=instance,
                    events=(
                        Revised(
                            cursor=writer.view.cursor("agent"),
                            revision="input",
                            cause="prompt",
                            turn="A",
                            root=after,
                        ),
                    ),
                ),
                (message, value),
            )
            == 2
        )
        await writer.commit(
            Batch(
                instance=instance,
                events=(
                    Revised(
                        cursor=writer.view.cursor("agent"),
                        revision="response",
                        cause="completed",
                        turn="A",
                        root=after,
                    ),
                    Titled(title="one"),
                ),
            )
        )
        # A reader holding the older snapshot sees the exact old prefix.
        assert snapshot.view.root("agent") == before
        assert snapshot.read(Ref.of(value)) == value
        rewind = Batch(instance=instance, events=(writer.view.rewind("agent", "A"),))
        assert await writer.commit(rewind) == 4
        assert await writer.commit(rewind) == 4
        assert writer.view.root("agent") == before
        assert writer.view.root("agent", "b1") == after
        assert writer.view.title == "one"
        final = writer.view
    assert not (tmp_path / "sessions").exists()
    folder = tmp_path / "sessions-v9" / sid
    assert len(list((folder / "objects").iterdir())) == 2
    assert len(list((folder / "journal").iterdir())) == 4
    for item in [folder, *folder.rglob("*")]:
        assert not item.stat().st_mode & 0o077
    snapshot = read_session(tmp_path, sid)
    assert snapshot.view == final
    assert snapshot.read(after.messages[0]) == message
    async with Journal.open(tmp_path, sid) as writer:
        assert writer.view == final
        assert await writer.commit(rewind) == 4
        await writer.commit(
            Batch(
                instance=instance,
                events=(
                    BranchSelected(cursor=writer.view.cursor("agent"), branch="b1", tip="response"),
                ),
            )
        )
        assert writer.view.root("agent") == after
        assert read_session(tmp_path, sid).view == writer.view


async def test_one_owner_many_readers_and_no_stale_writes(tmp_path: Path) -> None:
    async with Journal.create(tmp_path) as a:
        sid = a.session_id
        b = Batch(instance=a.view.instance, events=(Titled(title="ok"),))
        assert read_session(tmp_path, sid).view == a.view
        with pytest.raises(SessionBusyError):
            Journal.open(tmp_path, sid)
        await a.commit(b)
        with pytest.raises(Conflict):
            await a.commit(
                Batch(instance=b.instance, operation=b.operation, events=(Titled(title="changed"),))
            )
    async with Journal.open(tmp_path, sid) as owner:
        with pytest.raises(SessionClosedError):
            await a.commit(b)
        assert owner.view.title == "ok"
    async with Journal.create(tmp_path) as other:
        with pytest.raises(Conflict):
            await other.commit(b)
        assert other.view.sequence == 0


async def test_v8_listing_and_explicit_id_cleanup_cannot_reach_the_journal(tmp_path: Path) -> None:
    async with Journal.create(tmp_path) as writer:
        sid = writer.session_id
        await writer.commit(Batch(instance=writer.view.instance, events=(Titled(title="v9"),)))
        manager = SessionManager(
            cwd=tmp_path, home_override=tmp_path, respect_env_override=False, session_format=8
        )
        try:
            assert not manager.list_sessions()
            assert manager.load_session(sid) is None
            # Synthetic local IDs are not external/ACP identities, even when spelled alike.
            v8 = manager.create_session_with_id(sid)
            assert v8.session_id == sid
            assert v8.directory == tmp_path / "sessions" / sid
            v8.set_title("legacy")
            assert read_session(tmp_path, sid).view == writer.view
            assert v8.delete()
            assert manager.load_session(sid) is None
            manager.prune_empty_sessions()
        finally:
            manager.close()
    assert read_session(tmp_path, sid).view.title == "v9"


async def test_listing_excludes_staging_and_reports_broken_manifests(tmp_path: Path) -> None:
    assert not list_sessions(tmp_path).sessions
    async with Journal.create(tmp_path) as writer:
        assert not list_sessions(tmp_path).sessions
        await writer.commit(
            Batch(
                instance=writer.view.instance,
                events=(Initialized(agent="a", revision="0", root=Root()),),
            )
        )
        manifest = writer.snapshot.manifest
    base = tmp_path / "sessions-v9"
    (base / ".staging").mkdir()
    broken = "0" * 32
    (base / broken).mkdir(mode=0o700)
    index = list_sessions(tmp_path)
    assert index.sessions == (manifest,)
    assert index.unreadable == (broken,)
