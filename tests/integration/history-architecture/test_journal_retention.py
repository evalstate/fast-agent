"""J5: real process boundaries between readers, baseline publication and reclamation."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
import pytest_asyncio

from fast_agent.session.journal import catalog, copy, local, packing, retention
from fast_agent.session.journal.export import export_saved
from fast_agent.session.journal.maintenance import maintain
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import Ref
from tests.support.journal import scripted_session

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable


pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="journal locks, directory sync and SIGKILL"),
]

_DEFINE = '@persist\ndef twice(n: int): return n * 2\nawait store("seed", 21)'
_PRIVATE = 'await store("truncated_output_9", "sibling-value")'
_USE = 'await store("answer", twice(await load("seed")))'


@pytest_asyncio.fixture
async def source(workspace: Path) -> catalog.Pinned:
    async with scripted_session(workspace, _DEFINE, None, _PRIVATE, None, None) as (live, _):
        await live.send("shared-A")
        await live.send("sibling-B")
        assert await live.rewind(2) == "sibling-B"
        await live.send("selected-C")
        assert live.history.output_index == 9 and len(live.view.attempts) == 5
        assert isinstance(live.history.head().root.registry, Ref)
        return catalog.pin(live.snapshot)


def _image(snapshot: local.Snapshot) -> Path:
    cut = snapshot.manifest.baseline
    assert cut is not None
    image = snapshot.path / "baselines" / cut.ref.digest
    assert cut.ref.matches(image.read_bytes())
    return image


@asynccontextmanager
async def _worker(sid: str, action: str, *args: str) -> AsyncGenerator[asyncio.subprocess.Process]:
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        str(Path(__file__).resolve()),
        sid,
        action,
        *args,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(45):
            if action != "maintain":
                assert child.stdout is not None
                assert await child.stdout.readline() == b"pinned\n"
            yield child
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()


def _hold_once(read: Callable[..., Any]) -> Callable[..., Any]:
    waiting = True

    def pause(*args: Any, **kwargs: Any) -> Any:
        nonlocal waiting
        result = read(*args, **kwargs)
        if waiting:
            waiting = False
            print("pinned", flush=True)
            assert sys.stdin.readline() == "release\n"
        return result

    return pause


async def _release(child: asyncio.subprocess.Process) -> str:
    output, _ = await child.communicate(b"release\n")
    assert child.returncode == 0
    return output.decode().strip()


async def _child() -> None:
    _, sid, action, *args = sys.argv
    workspace = Path.cwd()
    home = workspace / ".fast-agent"
    if action == "short":
        with patch.object(local, "read_manifest", _hold_once(local.read_manifest)):
            pinned = catalog.read(home, sid)
        print(
            json.dumps([pinned.snapshot.view.sequence, list(pinned.history.tips), pinned.prompts()])
        )
        return

    pinned = catalog.read(home, sid)
    if action == "maintain":
        _kill_at(pinned.snapshot, args[0])
        maintain(
            home,
            sid,
            workspace=workspace,
            expected=pinned.snapshot.manifest,
            drop_branch="b1",
            keep_turns=0,
        )
        raise AssertionError(f"did not reach {args[0]}")

    # The first message read has closed its object fd. A second one is
    # still needed for either the forked sandbox or the compacted export.
    with patch.object(catalog.Pinned, "messages", _hold_once(catalog.Pinned.messages)):
        if action == "fork":
            print(await copy.fork(pinned, home, workspace=workspace))
        else:
            assert action in ("atif", "codex")
            export_saved(pinned, workspace / "saved", format=action)


@pytest.mark.parametrize("action", ["fork", "atif", "codex"])
async def test_long_copy_blocks_reclamation_but_not_publication(
    workspace: Path, source: catalog.Pinned, action: str
) -> None:
    sid, home = source.session_id, workspace / ".fast-agent"
    # A serialized prompt can include the selected branch’s session-helper hint.
    expected_users = [
        m.all_text() for m in source.messages() if m.role == "user" and not m.tool_results
    ]
    async with scripted_session(workspace, None, sid=sid) as (live, _):
        await live.compact(keep_turns=1)
        compacted = live.snapshot.manifest
    maintain(home, sid, workspace=workspace, expected=compacted)
    pinned = catalog.read(home, sid)
    previous_image = _image(pinned.snapshot)
    async with _worker(sid, action) as child:
        async with scripted_session(workspace, None, sid=sid) as (live, _):
            await live.send("post-pin-D")
            await live.switch("b1")
            latest = live.snapshot
        with pytest.raises(retention.Busy):
            await asyncio.to_thread(
                maintain, home, sid, workspace=workspace, expected=latest.manifest, drop_branch="b2"
            )
        assert previous_image.exists() and local.read_session(home, sid) == latest
        result = await _release(child)

    maintain(home, sid, workspace=workspace, expected=latest.manifest, drop_branch="b2")
    assert not previous_image.exists()
    assert list(catalog.read(home, sid).history.tips) == ["b1"]
    if action == "fork":
        async with scripted_session(workspace, _USE, None, sid=result) as (fork, llm):
            assert fork.history.source == pinned.cursor
            assert not fork.view.attempts and not llm.calls
            original = pinned.history.head().root
            copied = fork.history.head().root
            assert copied.messages == original.messages and copied.values == original.values
            assert copied.archives == original.archives and len(fork.branches()) == 1
            assert isinstance(copied.registry, Ref) and copied.registry != original.registry
            assert copied.output_index == 9
            await fork.send("use")
            store = fork.agent.ptc_store
            assert store is not None and await store.functions()["load"]("answer") == 42
        return

    text = (workspace / "saved").read_text()
    assert "sibling" not in text and "post-pin" not in text
    if action == "atif":
        steps = json.loads(text)["steps"]
        users = [step["message"] for step in steps if step["source"] == "user"]
    else:
        events = [json.loads(line) for line in text.splitlines()]
        users = [
            e["payload"]["message"]
            for e in events
            if e["type"] == "event_msg" and e["payload"]["type"] == "user_message"
        ]
    assert users == expected_users


async def test_short_reader_keeps_one_generation_through_recovery(
    workspace: Path, source: catalog.Pinned
) -> None:
    before = source.snapshot
    remove = partial(
        maintain,
        workspace / ".fast-agent",
        source.session_id,
        workspace=workspace,
        expected=before.manifest,
        drop_branch="b1",
    )
    async with _worker(source.session_id, "short") as child:
        with pytest.raises(retention.Busy):
            await asyncio.to_thread(remove)
        assert json.loads(await _release(child)) == [
            before.view.sequence,
            ["b1", "b2"],
            ["shared-A", "selected-C"],
        ]
    remove()
    assert not (before.path / "journal" / packing.filename(before.chain[-1])).exists()


async def test_dead_reader_releases_guard_and_rebase_invalidates_old_pins(
    workspace: Path, source: catalog.Pinned
) -> None:
    sid, home = source.session_id, workspace / ".fast-agent"
    async with _worker(sid, "atif") as child:
        child.kill()
        assert await child.wait() == -signal.SIGKILL
    assert not (workspace / "saved").exists()
    old = source.snapshot.manifest
    maintain(home, sid, workspace=workspace, expected=old)
    fresh = catalog.read(home, sid)
    assert fresh.prompts("b1") == ["shared-A", "sibling-B"]
    assert fresh.prompts("b2") == ["shared-A", "selected-C"]
    # All payloads are still there. Neither a stale write nor a new long read
    # may silently adopt the new baseline under the original selection.
    with pytest.raises(Conflict):
        maintain(home, sid, workspace=workspace, expected=old, drop_branch="b1")
    with pytest.raises(Conflict):
        export_saved(source, workspace / "stale")
    with pytest.raises(Conflict):
        await copy.fork(source, home, workspace=workspace)
    assert not (workspace / "stale").exists()
    assert local.list_sessions(home).sessions == (fresh.snapshot.manifest,)
    assert local.read_session(home, sid) == fresh.snapshot


async def test_missing_helper_key_prevents_rebase_and_fork(
    workspace: Path, source: catalog.Pinned
) -> None:
    sid, home = source.session_id, workspace / ".fast-agent"
    async with scripted_session(workspace, 'await forget_helper("twice")', None, sid=sid) as (
        live,
        _,
    ):
        await live.send("forget")
        assert live.show("b2").registry == "absent"
        assert live.show("b1").registry == "sealed"
        latest = live.snapshot
    (Path(os.environ["XDG_STATE_HOME"]) / "fast-agent" / "ptc-checkpoint.key").unlink()
    # Only the unselected branch will retain a registry after this cut.
    with pytest.raises(ValueError, match="helper"):
        maintain(home, sid, workspace=workspace, expected=latest.manifest, keep_turns=0)
    with pytest.raises(ValueError, match="helper"):
        await copy.fork(source, home, workspace=workspace)
    assert local.list_sessions(home).sessions == (latest.manifest,)
    assert local.read_session(home, sid) == latest


def _kill_at(before: local.Snapshot, point: str) -> None:
    """Crash only on the actual publication paths, not lease I/O or staging cleanup."""
    path = before.path
    folder = path.stat().st_ino
    journal = (path / "journal").stat().st_ino
    obsolete = {packing.filename(tip) for tip in before.chain}
    synced: set[int] = set()
    linked: dict[int, str] = {}
    switched = False
    link, fsync, replace, unlink = os.link, os.fsync, os.replace, os.unlink

    def trip(step: str) -> None:
        if step == point:
            os.kill(os.getpid(), signal.SIGKILL)

    def publish(source: Path, name: str, *, dst_dir_fd: int) -> None:
        inode = os.fstat(dst_dir_fd).st_ino
        assert source.stat().st_ino in synced
        link(source, name, dst_dir_fd=dst_dir_fd)
        synced.discard(inode)
        if inode == journal:
            linked[inode] = "journal"
        else:
            assert inode == (path / "baselines").stat().st_ino
            linked[inode] = "baseline"
            synced.discard(folder)
        trip(linked[inode] + "-link")

    def flush(fd: int) -> None:
        fsync(fd)
        inode = os.fstat(fd).st_ino
        synced.add(inode)
        if inode in linked:
            trip(linked[inode] + "-sync")
        if switched and inode == folder:
            trip("session-sync")

    def switch(source: Path, name: str, **kwargs: Any) -> None:
        nonlocal switched
        publishing = name == "session.json" and source.read_bytes() != before.manifest.encoded()
        if publishing:
            assert set(linked.values()) == {"journal", "baseline"}
            assert set(linked) <= synced and source.stat().st_ino in synced and folder in synced
        replace(source, name, **kwargs)
        if publishing:
            switched = True
            synced.discard(folder)
            trip("replaced")

    def reclaim(name: str, **kwargs: Any) -> None:
        unlink(name, **kwargs)
        if name in obsolete:
            assert switched and folder in synced
            trip("reclaimed")

    m = pytest.MonkeyPatch()
    m.setattr(os, "link", publish)
    m.setattr(os, "fsync", flush)
    m.setattr(os, "replace", switch)
    m.setattr(os, "unlink", reclaim)


@pytest.mark.parametrize(
    "point",
    [
        "baseline-link",
        "baseline-sync",
        "journal-link",
        "journal-sync",
        "replaced",
        "session-sync",
        "reclaimed",
    ],
)
async def test_killed_purge_reopens_one_generation_then_finishes_cleanup(
    workspace: Path, source: catalog.Pinned, point: str
) -> None:
    sid, home = source.session_id, workspace / ".fast-agent"
    before = source.snapshot
    async with _worker(sid, "maintain", point) as child:
        assert await child.wait() == -signal.SIGKILL

    visible = local.recover(before.path, use_checkpoint=False)
    if point in ("replaced", "session-sync", "reclaimed"):
        assert visible.view.sequence == before.view.sequence + 1
        maintain(home, sid, workspace=workspace, expected=visible.manifest, gc_only=True)
        assert local.read_session(home, sid) == visible
    else:
        assert visible == before
        maintain(
            home, sid, workspace=workspace, expected=before.manifest, drop_branch="b1", keep_turns=0
        )

    after = catalog.read(home, sid)
    assert after.snapshot.view.sequence == before.view.sequence + 1
    assert after.snapshot.view.attempts == before.view.attempts
    assert after.history.output_index == 9
    assert after.history.tips == {"b2": source.cursor.tip} and not after.prompts()
    assert after.history.head().root == source.history.head().root
    _image(after.snapshot)
    private = next(
        v for v in source.history.head("b1").root.values if v.key == "truncated_output_9"
    )
    assert not (before.path / "objects" / private.data.digest).exists()
    assert all(not (before.path / "journal" / packing.filename(t)).exists() for t in before.chain)

    async with scripted_session(workspace, _USE, None, sid=sid) as (live, llm):
        assert live.snapshot == after.snapshot and not llm.calls
        await live.send("use")
        store = live.agent.ptc_store
        assert store is not None and await store.functions()["load"]("answer") == 42
        assert live.snapshot == local.recover(before.path, use_checkpoint=False)


async def test_broken_cut_cannot_restore_or_sweep_the_old_graph(
    workspace: Path, source: catalog.Pinned
) -> None:
    sid, home = source.session_id, workspace / ".fast-agent"
    async with _worker(sid, "maintain", "replaced") as child:
        assert await child.wait() == -signal.SIGKILL
    # The old chain is still intact. It must not become a fallback, even
    # though losing the new authoritative image prevents all recovery.
    published = local.read_session(home, sid)
    image = _image(published)
    image.write_bytes(b"!" + image.read_bytes()[1:])
    with pytest.raises(local.CorruptJournal):
        local.read_session(home, sid)
    with pytest.raises(local.CorruptJournal):
        maintain(home, sid, workspace=workspace, expected=published.manifest, gc_only=True)
    assert all(
        (published.path / "journal" / packing.filename(t)).exists() for t in source.snapshot.chain
    )


if __name__ == "__main__":
    asyncio.run(_child())
