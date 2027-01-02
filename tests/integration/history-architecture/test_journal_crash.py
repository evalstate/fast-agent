"""Kill a *separate* writer process around each filesystem publication boundary."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from pathlib import Path
from typing import Any

import pytest

from fast_agent.session.journal import checkpoint, local
from fast_agent.session.journal.records import Batch, Initialized, Ref, Revised, Root, Value
from fast_agent.session.journal.storage import Journal, read_session


def root(key: bytes, data: bytes) -> Root:
    return Root(messages=(Ref.of(key),), values=(Value(key="state", data=Ref.of(data)),))


async def _child() -> None:
    _, home, sid, raw, point, ordinal = sys.argv
    if point in ("create", "open", "checkpoint"):
        actual = os.rename if point == "create" else os.replace
        destination = {"open": "session.json", "checkpoint": checkpoint.NAME}.get(point)

        def stop(*args: Any, **kwargs: Any) -> None:
            if destination is not None and args[1] != destination:
                actual(*args, **kwargs)
                return
            if ordinal == "after":
                actual(*args, **kwargs)
            os.kill(os.getpid(), signal.SIGKILL)

        monkeypatch = pytest.MonkeyPatch()
        if point == "create":
            monkeypatch.setattr(os, "rename", stop)
            Journal.create(Path(home))
        elif point == "open":
            monkeypatch.setattr(os, "replace", stop)
            Journal.open(Path(home), sid)
        else:
            monkeypatch.setattr(checkpoint, "MIN_COMMITS", 1)
            writer = Journal.open(Path(home), sid)
            sequence = await writer.commit(Batch.model_validate_json(raw), (b"B", b"second"))
            assert sequence == 2
            monkeypatch.setattr(os, "replace", stop)
            await writer.aclose()
        raise RuntimeError(f"not interrupted at {point}")
    writer = Journal.open(Path(home), sid)
    batch = Batch.model_validate_json(raw)
    target, name = (writer, "_acknowledge") if point == "ack" else (os, point)
    original = getattr(target, name)
    n = 0

    def interruption(*args: Any, **kwargs: Any) -> Any:
        nonlocal n
        result = original(*args, **kwargs)
        n += 1
        if n == int(ordinal):
            os.kill(os.getpid(), signal.SIGKILL)
        return result

    setattr(target, name, interruption)
    await writer.commit(batch, (b"B", b"second"))
    raise RuntimeError("writer never crossed requested crash point")


async def crash(tmp_path: Path, sid: str, raw: str, point: str, ordinal: int | str) -> None:
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        str(Path(__file__).resolve()),
        str(tmp_path),
        sid,
        raw,
        point,
        str(ordinal),
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, err = await asyncio.wait_for(child.communicate(), timeout=30)
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()
    assert child.returncode == -signal.SIGKILL, err.decode()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="POSIX kill and directory durability")
@pytest.mark.parametrize("phase", ["create", "open"])
@pytest.mark.parametrize("when", ["before", "after"])
async def test_acquisition_kill_never_exposes_a_partial_session(
    tmp_path: Path, phase: str, when: str
) -> None:
    sid = ""
    if phase == "open":
        async with Journal.create(tmp_path) as writer:
            sid = writer.session_id
            await writer.commit(
                Batch(
                    instance=writer.view.instance,
                    events=(Initialized(agent="worker", revision="A", root=root(b"A", b"first")),),
                ),
                (b"A", b"first"),
            )
    await crash(tmp_path, sid, "", phase, when)
    visible = list((tmp_path / "sessions-v9").glob("[!.]*"))
    if phase == "create" and when == "before":
        assert not visible
    else:
        assert len(visible) == 1
        async with Journal.open(tmp_path, visible[0].name) as restored:
            assert restored.view.sequence == (1 if phase == "open" else 0)
            if phase == "open":
                assert restored.session_id == sid
                assert restored.view.root("worker") == root(b"A", b"first")


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix", reason="POSIX kill and directory durability")
@pytest.mark.parametrize(
    ("point", "ordinal"),
    [
        *(("fsync", n) for n in range(1, 8)),
        *(("link", n) for n in range(1, 4)),
        ("replace", 1),
        ("ack", 1),
        ("checkpoint", "before"),
        ("checkpoint", "after"),
    ],
)
async def test_killed_owner_leaves_one_complete_generation(
    tmp_path: Path, point: str, ordinal: int | str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    if point == "checkpoint":
        monkeypatch.setattr(checkpoint, "MIN_COMMITS", 1)
    async with Journal.create(tmp_path) as writer:
        sid = writer.session_id
        await writer.commit(
            Batch(
                instance=writer.view.instance,
                events=(Initialized(agent="worker", revision="A", root=root(b"A", b"first")),),
            ),
            (b"A", b"first"),
        )
        before = writer.view
        batch = Batch(
            instance=before.instance,
            events=(
                Revised(
                    cursor=before.cursor("worker"),
                    revision="B",
                    cause="edit",
                    turn=None,
                    root=root(b"B", b"second"),
                ),
            ),
        )
    after = before.apply(batch)
    await crash(tmp_path, sid, batch.model_dump_json(), point, ordinal)
    published = point in ("replace", "ack", "checkpoint") or (point == "fsync" and ordinal == 7)
    restored = read_session(tmp_path, sid)
    if point == "checkpoint":
        assert restored.cached_sequence == (1 if ordinal == "before" else 2)
        assert restored == local.recover(restored.path, use_checkpoint=False)
    assert restored.view == (after if published else before)
    selected = restored.view.root("worker")
    assert (restored.read(selected.messages[0]), restored.read(selected.values[0].data)) == (
        (b"B", b"second") if published else (b"A", b"first")
    )
    # Stale owner metadata and abandoned stages/segments are not authorities.
    async with Journal.open(tmp_path, sid) as recovered:
        assert recovered.view == restored.view
        assert await recovered.commit(batch, (b"B", b"second")) == 2
        assert recovered.view == after
    assert read_session(tmp_path, sid).view == after


if __name__ == "__main__":
    asyncio.run(_child())
