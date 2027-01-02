"""Publication and retry contracts for recursively migrated session trees."""

from __future__ import annotations

import errno
import os
from typing import TYPE_CHECKING

import pytest

from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_serialization import to_json_bytes
from fast_agent.session.journal import application, migrate
from fast_agent.session.session_manager import SessionManager
from tests.unit.fast_agent.session.journal.test_bulk import _crash_during_migration, _files, _update
from tests.unit.fast_agent.session.journal.test_migrate import _HISTORY, _reply, _source

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.session.journal._migration_stage import Prepared

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path / "unused"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "state"))


def _branch(home: Path) -> tuple[Path, Path, Path]:
    root = _source(home, sid="branch")
    parent = root
    for name in ("2612311118-xxQWER", "2612311142-xxASDF"):
        path = _source(home, sid=name)
        _update(
            path,
            execution={
                "resumable": False,
                "status": "completed",
                "child_link": {
                    "parent_session_id": parent.name,
                    "parent_agent_name": "dev",
                    "tool_name": "hc",
                },
            },
        )
        (parent / "children").mkdir()
        parent = path.rename(parent / "children" / name)
        (parent / _HISTORY).write_bytes(to_json_bytes([Prompt.user(name), _reply(name)]))
    return root, parent.parent.parent, parent


async def _migrate(home: Path, session_id: str, *, apply: bool = False) -> tuple[str, int]:
    details = migrate.MigrationDetails()
    result = await migrate.import_checkpoint(
        home,
        session_id,
        workspace=home,
        migration="apply" if apply else "preview",
        migration_details=details,
    )
    return result.session_id, details.children


def _pending(destination: Path) -> Path:
    return destination.parent / ".migrated-v8" / destination.name / destination.name


@pytest.mark.parametrize("phase", ["before-receipt", "before-publish", "after-publish"])
async def test_process_death_preserves_atomic_tree_publication(tmp_path: Path, phase: str) -> None:
    root, child, grandchild = _branch(tmp_path)
    destination = tmp_path / "sessions-v9" / root.name
    pending = _pending(destination)
    original = _files(root)
    _crash_during_migration(tmp_path, phase)

    if phase == "before-publish":
        assert (pending / grandchild.relative_to(root) / "session.json").is_file()
    else:
        assert not pending.exists()
    if phase != "after-publish":
        assert not destination.exists()
        before_preview = _files(tmp_path)
        assert await _migrate(tmp_path, root.name) == (root.name, 2)
        assert _files(tmp_path) == before_preview
        assert await _migrate(tmp_path, root.name, apply=True) == (root.name, 2)

    for descendant in (child, grandchild):
        published = destination / descendant.relative_to(root)
        assert application.read_messages(published, "dev")[0] == Prompt.user(descendant.name)
        assert not (destination.parent / descendant.name).exists()
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path)
    try:
        assert manager.delete_session(root.name)
    finally:
        manager.close()
    with pytest.raises(migrate.MigrationCompleted):
        await _migrate(tmp_path, root.name, apply=True)
    assert _files(root) == original
    assert not pending.exists() and not destination.exists()


async def test_pending_tree_revalidates_grandchild_source(tmp_path: Path) -> None:
    root, _, grandchild = _branch(tmp_path)
    _crash_during_migration(tmp_path, "before-publish")
    history = grandchild / _HISTORY
    original = history.read_bytes()
    history.write_bytes(to_json_bytes([Prompt.user("unrelated continuation")]))
    destination = tmp_path / "sessions-v9" / root.name
    for apply in (False, True):
        with pytest.raises(migrate.MigrationSkipped, match="legacy checkpoint changed"):
            await _migrate(tmp_path, root.name, apply=apply)
        assert not destination.exists()

    history.write_bytes(original)
    assert await _migrate(tmp_path, root.name, apply=True) == (root.name, 2)


async def test_pending_tree_revalidates_grandchild_objects(tmp_path: Path) -> None:
    root, _, grandchild = _branch(tmp_path)
    _crash_during_migration(tmp_path, "before-publish")
    destination = tmp_path / "sessions-v9" / root.name
    staged_grandchild = _pending(destination) / grandchild.relative_to(root)
    # The manifest (and therefore the receipt hash) is unchanged. Retry must
    # still verify the transitive object graph, not just the root manifest.
    item = next((staged_grandchild / "objects").iterdir())
    original = item.read_bytes()
    item.write_bytes(b"not a reachable object")
    for apply in (False, True):
        with pytest.raises(migrate.MigrationSkipped, match="pending journal does not match"):
            await _migrate(tmp_path, root.name, apply=apply)
        assert not destination.exists()

    item.write_bytes(original)
    assert await _migrate(tmp_path, root.name, apply=True) == (root.name, 2)


@pytest.mark.skipif(os.name != "posix", reason="Windows denies writes while the reader is pinned")
async def test_source_change_during_staging_creates_no_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _, grandchild = _branch(tmp_path)
    stage = migrate.stage_tree

    async def interrupted(home: Path, prepared: Prepared) -> Path:
        staged = await stage(home, prepared)
        # Simulate a writer that bypasses the application's advisory leases.
        (grandchild / _HISTORY).write_bytes(to_json_bytes([Prompt.user("changed")]))
        return staged

    with monkeypatch.context() as patch:
        patch.setattr(migrate, "stage_tree", interrupted)
        with pytest.raises(migrate.MigrationSkipped, match="legacy checkpoint changed"):
            await _migrate(tmp_path, root.name, apply=True)
    destination = tmp_path / "sessions-v9" / root.name
    assert not destination.exists() and not _pending(destination).parent.exists()
    assert await _migrate(tmp_path, root.name, apply=True) == (root.name, 2)
    messages = application.read_messages(destination / grandchild.relative_to(root), "dev")
    assert messages == [Prompt.user("changed")]


@pytest.mark.parametrize("apply", [False, True])
async def test_foreign_grandchild_workspace_blocks_branch(tmp_path: Path, apply: bool) -> None:
    root, _, grandchild = _branch(tmp_path)
    _update(
        grandchild,
        continuation={
            "cwd": str(tmp_path / "foreign-workspace"),
            "agents": {"dev": {"history_file": _HISTORY}},
        },
    )
    with pytest.raises(migrate.ParentCheckpoint, match="child belongs to a different workspace"):
        await _migrate(tmp_path, root.name, apply=apply)
    assert not (tmp_path / "sessions-v9").exists()


async def test_latest_inherits_missing_grandchild_workspace(tmp_path: Path) -> None:
    root, child, _ = _branch(tmp_path)
    for path in (root, child):
        _update(
            path, continuation={"cwd": str(tmp_path), "agents": {"dev": {"history_file": _HISTORY}}}
        )
    details = migrate.MigrationDetails()
    manifest = await migrate.import_checkpoint(
        tmp_path,
        root.name,
        workspace=tmp_path,
        migration="apply",
        require_recorded_workspace=True,
        migration_details=details,
    )
    assert manifest.session_id == root.name
    assert details.children == 2


@pytest.mark.parametrize("code", [errno.EMFILE, errno.ENFILE])
async def test_open_file_limit_during_source_read_is_actionable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    root, _, grandchild = _branch(tmp_path)
    checkpoint = migrate._checkpoint

    def limited(
        path: Path,
        *,
        expected: os.stat_result | None = None,
        observed: dict[str, str] | None = None,
    ):
        if path == grandchild:
            raise OSError(code, "cannot open")
        return checkpoint(path, expected=expected, observed=observed)

    monkeypatch.setattr(migrate, "_checkpoint", limited)
    with pytest.raises(migrate.MigrationSkipped, match="raise the open-file limit and retry"):
        await _migrate(tmp_path, root.name, apply=True)
    assert not (tmp_path / "sessions-v9").exists()
