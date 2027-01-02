"""Private journal keys and authenticated checkpoint recovery on native Windows."""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import TYPE_CHECKING

import pytest

from fast_agent.session.journal import checkpoint
from fast_agent.session.journal.records import Batch, Titled
from fast_agent.session.journal.storage import Journal, read_session
from fast_agent.session.local_key import checkpoint_key

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="native Windows keys")


@pytest.fixture
def key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return tmp_path / "state" / "fast-agent" / "journal-checkpoint.key"


def test_ptc_keys_remain_unsupported(key: Path) -> None:
    with pytest.raises(ValueError):
        checkpoint_key("ptc", create=True)
    assert not key.parent.exists()


def test_state_root_and_read_only_lookup(
    key: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(FileNotFoundError):
        checkpoint_key("journal", create=False)
    assert not key.parent.parent.exists()
    secret = checkpoint_key("journal", create=True)
    assert len(secret) == 32 and secret == key.read_bytes()
    assert checkpoint_key("journal", create=False) == secret
    assert not (tmp_path / "local").exists()

    monkeypatch.delenv("XDG_STATE_HOME")
    other = checkpoint_key("journal", create=True)
    assert other != secret and other == (tmp_path / "local" / "fast-agent" / key.name).read_bytes()
    monkeypatch.setenv("XDG_STATE_HOME", "relative")
    with pytest.raises(ValueError):
        checkpoint_key("journal", create=True)


def test_concurrent_first_saves_share_one_complete_key(key: Path) -> None:
    start = Barrier(8)

    def first_save() -> bytes:
        start.wait(timeout=10)
        return checkpoint_key("journal", create=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        saves = [pool.submit(first_save) for _ in range(8)]
    assert {save.result() for save in saves} == {key.read_bytes()}
    assert list(key.parent.iterdir()) == [key]


@pytest.mark.parametrize("problem", ["short", "long", "hardlink", "key-acl", "directory-acl"])
def test_unsafe_keys_are_never_used_or_replaced(key: Path, tmp_path: Path, problem: str) -> None:
    checkpoint_key("journal", create=True)
    if problem == "short":
        key.write_bytes(b"x")
    elif problem == "long":
        key.write_bytes(b"x" * 33)
    elif problem == "hardlink":
        os.link(key, tmp_path / "alias")
    else:
        target = key if problem == "key-acl" else key.parent
        subprocess.run(["icacls.exe", str(target), "/grant", "*S-1-1-0:R"], check=True)
    before = key.read_bytes()
    for create in (False, True):
        with pytest.raises(ValueError):
            checkpoint_key("journal", create=create)
    assert key.read_bytes() == before


def test_no_key_written_through_junction(key: Path) -> None:
    root = key.parent.parent
    target = root / "other"
    target.mkdir(mode=0o700, parents=True)
    subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/j", "fast-agent", "other"], cwd=root, check=True
    )
    with pytest.raises(ValueError):
        checkpoint_key("journal", create=True)
    assert not list(target.iterdir())


@pytest.mark.asyncio
async def test_key_loss_forces_full_replay_without_recreation(
    key: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(checkpoint, "MIN_COMMITS", 1)
    async with Journal.create(tmp_path) as writer:
        await writer.commit(Batch(instance=writer.view.instance, events=(Titled(title="saved"),)))
    assert read_session(tmp_path, writer.session_id).cached_sequence == 1
    key.unlink()
    restored = read_session(tmp_path, writer.session_id)
    assert restored == writer.snapshot and restored.cached_sequence == 0
    assert not key.exists()
