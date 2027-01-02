"""Historical worker trees are one migration, not independent resume candidates."""

from __future__ import annotations

import json
from contextlib import closing, nullcontext
from typing import TYPE_CHECKING

import pytest

from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_serialization import to_json_bytes
from fast_agent.session import SessionManager
from fast_agent.session.journal import application
from fast_agent.session.journal.bulk import MigrationResult, migrate_sessions
from fast_agent.session.journal.conversation import read_spend
from fast_agent.session.journal.migrate import import_checkpoint
from fast_agent.session.locking import SessionLockStore
from fast_agent.session.subagent_runs import (
    collect_hc_child_ledger_snapshots,
    collect_hc_child_usage_rollups,
    collect_subagent_attempts,
    subagent_run_from_session,
)
from tests.support.legacy_session import write_legacy_session
from tests.unit.fast_agent.session.journal.test_migrate import _reply

if TYPE_CHECKING:
    from pathlib import Path


async def _one(home: Path, *, apply: bool = True) -> MigrationResult:
    [result] = [r async for r in migrate_sessions(home, workspace=home, apply=apply)]
    return result


def _payloads(path: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}


@pytest.mark.asyncio
async def test_migrate_nested_workers_and_subagents_once(tmp_path: Path) -> None:
    parent = write_legacy_session(tmp_path, tmp_path, "2612292111-ABC123")
    worker = write_legacy_session(tmp_path, tmp_path, "2612311118-DEF456", parent=parent)
    nested = write_legacy_session(tmp_path, tmp_path, "grandchild", parent=worker)
    helper = write_legacy_session(tmp_path, tmp_path, "helper", parent=parent, tool="subagent")
    for source in (parent, worker, nested, helper):
        (source / "history_agent.json").write_bytes(
            to_json_bytes([Prompt.user(source.name), _reply(source.name)])
        )
        meta = source / "session.json"
        saved = json.loads(meta.read_text())
        saved["continuation"]["agents"]["agent"]["shell_enabled"] = True
        saved["analysis"] = {"usage_summary": {"provider_attempts": 1, "prompt_tokens": 10}}
        meta.write_text(json.dumps(saved))
    before = _payloads(parent)
    preview = await _one(tmp_path, apply=False)
    assert not preview.skipped and preview.children == 3
    assert not (tmp_path / "sessions-v9").exists()
    assert await _one(tmp_path) == preview
    assert (await _one(tmp_path)).skipped
    assert _payloads(parent) == before
    for _ in range(2):
        with closing(SessionManager(cwd=tmp_path, home_override=tmp_path)) as manager:
            assert [s.session_id for s in manager.list_sessions()] == [parent.name]
            live = manager.load_session(parent.name)
            assert live is not None
            assert live.snapshot.continuation.agents["agent"].shell_enabled is True
            children = {s.session_id: s for s in manager.list_child_sessions(live)}
            assert children.keys() == {worker.name, helper.name}
            [leaf] = manager.list_child_sessions(children[worker.name])
            assert leaf.session_id == nested.name
            assert len({s.instance for s in [*children.values(), leaf]}) == 3
            for child in [*children.values(), leaf]:
                assert child.snapshot.continuation.agents["agent"].shell_enabled is None
                assert not child.snapshot.execution.resumable
                assert child.snapshot.execution.terminal_attachment is None
                assert "untrusted_extra" not in child.snapshot.metadata.extras
                assert (
                    application.read_messages(child.directory, "agent")[0].first_text()
                    == child.session_id
                )
            run = subagent_run_from_session(live, children[helper.name])
            assert run and run.tool_name == "subagent" and run.status == "completed"
            assert run.alias == "01_research" and run.label == "Research"
            assert run.task_preview == "imported message"
            link = children[helper.name].snapshot.execution.child_link
            assert link and link.parent_tool_call_id == "call-1"
            grandchild = subagent_run_from_session(children[worker.name], leaf)
            assert grandchild and grandchild.hc_name == "research-worker"
            # Built-in child spend is merged only via the subagent path. HC has its own ledger.
            assert [
                t.model for t in read_spend(application.read_snapshot(live.directory)).turns
            ] == [parent.name]
            assert [t.model for t in collect_subagent_attempts(live, {"agent"})["agent"]] == [
                helper.name
            ]
            hc = collect_hc_child_ledger_snapshots(manager, parent=live)
            assert len(hc) == 2 and not any(item.running for item in hc)
            assert {t.model for item in hc for t in item.attempts} == {worker.name, nested.name}
            [rollup] = collect_hc_child_usage_rollups(manager, parent=live)
            assert rollup.provider_attempts == 2
            assert live.snapshot.analysis.receipt_watermark == {worker.name: 1, nested.name: 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["bad backlink", "broken history", "active", "saving"])
async def test_bad_grandchild_blocks_whole_tree_and_is_retryable(
    tmp_path: Path, problem: str
) -> None:
    root = write_legacy_session(tmp_path, tmp_path, "root")
    middle = write_legacy_session(tmp_path, tmp_path, "worker", parent=root)
    leaf = write_legacy_session(tmp_path, tmp_path, "leaf", parent=middle)
    locks = SessionLockStore(root.parent)
    before = _payloads(root)
    lease = None
    if problem == "active":
        lease = locks.acquire_owner(leaf, started_at="now", surface="hc", token="secret")
    elif problem == "bad backlink":
        meta = leaf / "session.json"
        saved = json.loads(meta.read_text())
        saved["execution"]["child_link"]["parent_session_id"] = root.name
        meta.write_text(json.dumps(saved))
    elif problem == "broken history":
        (leaf / "history_agent.json").write_text("secret")
    try:
        with locks.checkpoint(leaf) if problem == "saving" else nullcontext():
            for apply in (False, True):
                reason = (await _one(tmp_path, apply=apply)).skipped
                assert reason and "secret" not in reason
                if problem in ("active", "saving"):
                    assert "child 'leaf' is busy" in reason
                assert not (tmp_path / "sessions-v9" / root.name).exists()
                assert not (tmp_path / "sessions-v9" / ".migrated-v8" / root.name).exists()
    finally:
        if lease:
            lease.release()
    for path, data in before.items():
        if path.read_bytes() != data:
            path.write_bytes(data)
    assert (await _one(tmp_path)).children == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "origin", ["acp", "shared-home", "same-git-workspace", "other-git-workspace", "import"]
)
async def test_migration_only_inherits_shell_for_local_resume(tmp_path: Path, origin: str) -> None:
    home = tmp_path / ".fast-agent" if origin == "other-git-workspace" else tmp_path
    root = write_legacy_session(home, tmp_path, "root")
    meta = root / "session.json"
    saved = json.loads(meta.read_text())
    continuation = saved["continuation"]
    continuation["agents"]["agent"]["shell_enabled"] = True
    if origin == "acp":
        continuation["lineage"] = {"acp_session_id": "editor"}
    elif origin != "import":
        continuation["cwd"] = None
        saved["metadata"]["extras"] = {"harness_session_id": root.name}
        if origin != "shared-home":
            cwd = tmp_path if origin == "same-git-workspace" else tmp_path / "elsewhere"
            continuation["git"] = {
                "current": {
                    "cwd": str(cwd.resolve()),
                    "repository_root": str(tmp_path),
                    "commit": "a" * 40,
                    "captured_at": saved["created_at"],
                }
            }
    meta.write_text(json.dumps(saved))
    manifest = await import_checkpoint(
        home, root.name, workspace=tmp_path, migration=None if origin == "import" else "apply"
    )
    profile = application.read_profile(home / "sessions-v9" / manifest.session_id)
    expected = True if origin == "same-git-workspace" else None
    assert profile.continuation.agents["agent"].shell_enabled is expected


@pytest.mark.asyncio
async def test_migration_rejects_non_boolean_shell_grant(tmp_path: Path) -> None:
    root = write_legacy_session(tmp_path, tmp_path, "root")
    meta = root / "session.json"
    saved = json.loads(meta.read_text())
    saved["continuation"]["agents"]["agent"]["shell_enabled"] = "yes"
    meta.write_text(json.dumps(saved))
    assert (await _one(tmp_path)).skipped
    assert not (tmp_path / "sessions-v9" / root.name).exists()


@pytest.mark.asyncio
async def test_empty_children_not_an_error_and_explicit_import_stays_separate(
    tmp_path: Path,
) -> None:
    root = write_legacy_session(tmp_path, tmp_path, "root")
    (root / "children").mkdir()
    assert not (await _one(tmp_path)).skipped
    write_legacy_session(tmp_path, tmp_path, "worker", parent=root)
    manifest = await import_checkpoint(tmp_path, root.name, workspace=tmp_path)
    assert manifest.session_id != root.name
    assert not (tmp_path / "sessions-v9" / manifest.session_id / "children").exists()
