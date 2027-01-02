"""Exercise native v8 filelock, pinned reads and independent Windows copies."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_serialization import to_json_bytes
from fast_agent.session.journal import application, catalog, legacy
from fast_agent.session.journal.bulk import migrate_sessions
from fast_agent.session.journal.migrate import import_session
from fast_agent.session.journal.records import SnapshotSource
from fast_agent.session.locking import (
    SessionBusyError,
    SessionCheckpointBusyError,
    SessionLockStore,
)
from fast_agent.session.ptc_checkpoint import HelperScope
from tests.unit.fast_agent.session.journal.test_bulk import _crash_during_migration
from tests.unit.fast_agent.session.journal.test_migrate import (
    _HISTORY,
    _ID,
    _STORE,
    _compact,
    _reply,
    _source,
)

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(sys.platform != "win32", reason="native Windows storage"),
]


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path / "unused"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "state"))


async def _scan(home: Path, *, apply: bool = False) -> dict[str, str | None]:
    return {
        result.session_id: result.skipped
        async for result in migrate_sessions(home, workspace=home, apply=apply)
    }


def _files(root: Path) -> dict[Path, tuple[bytes, int]]:
    # Windows byte-range locks deny even a read of an empty lock file.
    return {
        p: (p.read_bytes() if p.stat().st_size else b"", p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


async def test_import_and_offline_read_use_native_storage(tmp_path: Path) -> None:
    directory = _source(tmp_path)
    assert legacy.read_baseline(directory, "dev").messages == [Prompt.user("selected")]
    assert not (directory.parent / ".locks").exists()
    sid = await import_session(tmp_path, _ID, workspace=tmp_path)
    assert catalog.read(tmp_path, sid).messages() == [Prompt.user("selected")]


async def test_preview_copy_and_receipt(tmp_path: Path) -> None:
    directory = _source(tmp_path)
    latest = _compact(directory, 1, [Prompt.user("prior"), _reply("retained")])
    (directory / _HISTORY).write_bytes(to_json_bytes(latest))
    before = _files(tmp_path)
    assert await _scan(tmp_path) == {_ID: None}
    assert _files(tmp_path) == before
    assert not (directory.parent / ".locks").exists()
    assert not (tmp_path / "sessions-v9").exists()

    first = migrate_sessions(tmp_path, workspace=tmp_path, apply=True)
    try:
        assert (await anext(first)).skipped is None
        with pytest.raises(ValueError, match="another migration"):
            await _scan(tmp_path, apply=True)
    finally:
        await first.aclose()
    destination = tmp_path / "sessions-v9" / _ID
    assert application.read_messages(destination, "dev") == latest
    assert "already exists" in ((await _scan(tmp_path, apply=True))[_ID] or "")
    shutil.rmtree(destination)
    assert "previously migrated" in ((await _scan(tmp_path, apply=True))[_ID] or "")
    assert not destination.exists()
    assert _files(directory) == before


async def test_busy_v8_sources(tmp_path: Path) -> None:
    owner = _source(tmp_path, sid="active")
    saving = _source(tmp_path, sid="saving")
    locks = SessionLockStore(owner.parent)
    lease = locks.acquire_owner(owner, started_at="now", surface="test", token="secret")
    try:
        with locks.checkpoint(saving):
            before = _files(tmp_path)
            result = await _scan(tmp_path)
            assert _files(tmp_path) == before
            assert len(result) == 2 and all(
                reason and "busy" in reason for reason in result.values()
            )
            assert await _scan(tmp_path, apply=True) == result
            assert not (tmp_path / "sessions-v9").exists()
    finally:
        lease.release()
    assert await _scan(tmp_path, apply=True) == {"active": None, "saving": None}


async def test_import_holds_v8_leases_and_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _source(tmp_path)
    locks = SessionLockStore(directory.parent)
    history = legacy._history

    def during_read(data: bytes) -> list[PromptMessageExtended]:
        with pytest.raises(SessionBusyError):
            locks.acquire_owner(directory, started_at="now", surface="test", token="x", timeout=0)
        with pytest.raises(SessionCheckpointBusyError), locks.checkpoint(directory, timeout=0):
            pytest.fail("v8 writer acquired the checkpoint")
        with pytest.raises(OSError):
            (directory / "session.json").write_text("{}")
        with pytest.raises(OSError):
            directory.rename(tmp_path / "moved")
        return history(data)

    monkeypatch.setattr(legacy, "_history", during_read)
    sid = await import_session(tmp_path, _ID, workspace=tmp_path)
    assert sid != _ID and catalog.read(tmp_path, sid).messages() == [Prompt.user("selected")]


async def test_helpers_require_explicit_stripping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _source(tmp_path, ptc_store_file=_STORE)
    store = {"version": 1, "values": {}}
    store.update(functions={"source": "do not run"}, functions_mac="secret")
    (directory / _STORE).write_text(json.dumps(store))
    before = _files(tmp_path)
    monkeypatch.setattr(HelperScope, "verify", lambda *_: pytest.fail("helper authorization"))
    assert "helpers" in ((await _scan(tmp_path))[_ID] or "")
    assert _files(tmp_path) == before
    assert "helpers" in ((await _scan(tmp_path, apply=True))[_ID] or "")
    assert not (tmp_path / "sessions-v9").exists()
    sid = await import_session(tmp_path, _ID, workspace=tmp_path, data_only=True)
    source = catalog.read(tmp_path, sid).history.source
    assert isinstance(source, SnapshotSource) and source.stripped_helpers
    assert _files(directory) == before


async def test_reject_aliases_and_hardlinks(tmp_path: Path) -> None:
    directory = _source(tmp_path)
    for name in ("CON", "CON.json", "NUL.json", "aux.json", "x:stream", _ID + ".", _ID.lower()):
        with pytest.raises(ValueError):
            await import_session(tmp_path, name, workspace=tmp_path)
    (tmp_path / "other").hardlink_to(directory / _HISTORY)
    assert (await _scan(tmp_path, apply=True))[_ID]
    assert not (tmp_path / "sessions-v9").exists()


@pytest.mark.parametrize("component", ["sessions", ".locks", _ID])
async def test_reject_junctions(tmp_path: Path, component: str) -> None:
    directory = _source(tmp_path)
    root = tmp_path if component == "sessions" else directory.parent
    if component == ".locks":
        (root / component).mkdir()
    (root / component).rename(root / ".other")
    subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/j", component, ".other"], cwd=root, check=True
    )
    before = _files(root / ".other")
    with pytest.raises((ValueError, OSError)):
        await import_session(tmp_path, _ID, workspace=tmp_path)
    assert _files(root / ".other") == before
    assert not (tmp_path / "sessions-v9").exists()


async def test_retry_after_process_death_with_pending_receipt(tmp_path: Path) -> None:
    directory = _source(tmp_path)
    destination = tmp_path / "sessions-v9" / directory.name
    _crash_during_migration(tmp_path, "before-publish")
    assert not destination.exists()
    before = _files(tmp_path)
    assert await _scan(tmp_path) == {directory.name: None}
    assert _files(tmp_path) == before
    assert await _scan(tmp_path, apply=True) == {directory.name: None}
    assert application.read_messages(destination, "dev") == [Prompt.user("selected")]
    shutil.rmtree(destination)
    assert "previously migrated" in ((await _scan(tmp_path, apply=True))[directory.name] or "")
