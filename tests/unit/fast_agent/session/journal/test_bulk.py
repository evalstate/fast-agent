"""Synthetic v8 stores only. Exercise migration through the CLI and ordinary v9 manager."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fast_agent.cli.main import app
from fast_agent.cli.runtime.harness_startup import snapshot_model_spec
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_serialization import to_json_bytes
from fast_agent.session import SessionManager
from fast_agent.session.journal import application
from fast_agent.session.locking import SessionLockStore
from tests.unit.fast_agent.session.journal.test_migrate import _compact, _reply, _source

pytestmark = pytest.mark.skipif(os.name != "posix", reason="local journal")


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path / "unused"))


def _migrate(home: Path, *args: str) -> str:
    result = CliRunner().invoke(app, ["--home", str(home), "session", "migrate", *args])
    assert result.exit_code == 0, (result.output, result.exception)
    return result.output


def _update(directory: Path, **fields: object) -> None:
    path = directory / "session.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


def _files(root: Path) -> dict[Path, tuple[bytes, int]]:
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


def test_preview_and_one_time_migration(tmp_path: Path) -> None:
    home = tmp_path / "custom"
    route = "sol?reasoning=high&context_window=64k&compact_at=0.75"
    recent = _source(
        home,
        sid="2601010000-aBc123",
        model_spec=f"{route}&temperature=0.81&api_key=secret",
        resolved_prompt="secret",
        request_settings={"temperature": 0.81},
        shell_enabled=True,
    )
    old = _source(home, sid="2601010000-zzzzzz")
    _update(
        recent,
        metadata={"title": "Important", "pinned": True, "extras": {"ignored": "secret"}},
        last_activity="2026-03-01T12:00:00Z",
    )
    _update(old, metadata={"title": "bad\x1b[2J", "first_user_preview": "first line"})
    original = _files(home)
    output = _migrate(home)
    assert "Would copy 2" in output and "--apply" in output
    assert "saved agent instructions, sampling settings" in output
    assert "shell settings, tool permissions" in output
    assert "secret" not in output
    assert _files(home) == original
    assert not (home / "sessions" / ".locks").exists()
    journals = home / "sessions-v9"
    assert not journals.exists()

    output = _migrate(home, "--apply")
    assert "Copied 2" in output
    assert "saved agent instructions, sampling settings" in output
    assert "shell settings, tool permissions" in output
    assert "secret" not in output
    assert _files(recent) | _files(old) == original
    destination = journals / recent.name
    assert application.read_messages(destination, "dev") == [Prompt.user("selected")]
    assert all(b"secret" not in data for data, _ in _files(destination).values())
    manager = SessionManager(cwd=tmp_path, home_override=home)
    try:
        newest, older = manager.list_sessions(include_empty=False)
        assert newest.session_id == recent.name and older.session_id == old.name
        assert newest.snapshot.is_pinned and newest.snapshot.display_title == "Important"
        assert newest.snapshot.created_at.isoformat() == "2026-01-01T00:00:00+00:00"
        assert newest.snapshot.last_activity.isoformat() == "2026-03-01T12:00:00+00:00"
        saved = newest.snapshot.continuation.agents["dev"]
        assert saved.resolved_prompt is None
        assert saved.request_settings is None
        assert saved.shell_enabled is None
        restored_route = snapshot_model_spec(newest.snapshot)
        assert restored_route == route
        model = ModelFactory.parse_model_string(restored_route)
        assert model.context_window == 64_000
        assert model.compact_at is not None
        assert model.compact_at.trigger_tokens(model.context_window) == 48_000
        assert older.snapshot.display_title == "first line"
        assert application.read_snapshot(destination).view.title == "Important"
        before = _files(destination)
        assert "Copied 0; skipped 2" in _migrate(home, "--apply")
        assert _files(destination) == before
        assert manager.delete_session(recent.name)
    finally:
        manager.close()
    assert "previously migrated" in _migrate(home)
    assert "Copied 0; skipped 2" in _migrate(home, "--apply")
    assert not destination.exists()
    assert _files(recent) | _files(old) == original


def test_conflicts_never_overwritten_or_receipted(tmp_path: Path) -> None:
    base = tmp_path / "sessions-v9"
    base.mkdir(mode=0o700)
    for name in ("empty", "broken", "link"):
        _source(tmp_path, sid=name)
    (base / "empty").mkdir()
    (base / "broken").write_text("corrupt")
    (base / "link").symlink_to(tmp_path / "missing")
    assert _migrate(tmp_path, "--apply").count("already exists") == 3
    assert not list((base / "empty").iterdir())
    assert (base / "broken").read_text() == "corrupt"
    assert (base / "link").is_symlink()
    (base / "empty").rmdir()
    assert "Copied 1; skipped 2" in _migrate(tmp_path, "--apply")


def test_reserved_store_name_is_never_published(tmp_path: Path) -> None:
    source = _source(tmp_path, sid="sessions-v9")
    assert "unsafe or unsupported ID" in _migrate(tmp_path)
    assert "Copied 0; skipped 1" in _migrate(tmp_path, "--apply")
    assert not (tmp_path / source.name).exists()


def test_busy_sources_are_retryable(tmp_path: Path) -> None:
    active = _source(tmp_path, sid="open")
    saving = _source(tmp_path, sid="saving")
    locks = SessionLockStore(active.parent)
    lease = locks.acquire_owner(active, started_at="now", surface="test", token="secret")
    try:
        with locks.checkpoint(saving):
            before = _files(tmp_path)
            preview = _migrate(tmp_path)
            assert preview.count("busy") == 2 and "wait for the save" in preview
            assert _files(tmp_path) == before
            applied = _migrate(tmp_path, "--apply")
            assert applied.count("busy") == 2 and "wait for the save" in applied
            assert "secret" not in applied
            assert not (tmp_path / "sessions-v9").exists()
    finally:
        lease.release()
    assert "Copied 2" in _migrate(tmp_path, "--apply")


def test_partial_migration_reports_skips_without_discarding_state(tmp_path: Path) -> None:
    _source(tmp_path, sid="future", version=12)
    _source(tmp_path, sid="ok")
    (_source(tmp_path, sid="tree") / "children" / "missing").mkdir(parents=True)
    _update(
        _source(tmp_path, sid="child"),
        execution={"child_link": {"parent_session_id": "tree", "parent_agent_name": "dev"}},
    )
    _update(
        _source(tmp_path, sid="many"),
        continuation={"agents": {"dev": {"history_file": "history_dev.json"}, "other": {}}},
    )
    _update(_source(tmp_path, sid="empty"), continuation={})
    _update(
        _source(tmp_path, sid="foreign"),
        continuation={"cwd": "/other", "agents": {"dev": {"history_file": "history_dev.json"}}},
    )
    _update(_source(tmp_path, sid="wrong"), session_id="ok")
    (
        _source(tmp_path, sid="helpers", ptc_store_file="ptc_store_dev.json") / "ptc_store_dev.json"
    ).write_text('{"functions": "secret"}')
    compacted = _source(tmp_path, sid="archive")
    messages = _compact(compacted, 1, [Prompt.user("prior"), _reply("retained")])
    (compacted / "history_dev.json").write_bytes(to_json_bytes(messages))
    next(compacted.glob("compacted_*")).unlink()
    root = tmp_path / "sessions"
    (root / "link").symlink_to(root / "ok")
    (root / "bad\nname").mkdir()
    (root / "invalid").mkdir()
    (root / "invalid" / "session.json").write_text('{"schema_version":8,"created_at":"secret"}')

    for args in ((), ("--apply",)):
        output = _migrate(tmp_path, *args)
        assert "secret" not in output and "bad\nname" not in output
        assert "'many': multi-agent" in output and "'tree': parent with children" in output
        assert "'child': child" in output and "'link': unsafe" in output
        assert "'future': unsupported" in output and "'wrong': unsafe" in output
        assert "'empty': empty" in output and "'foreign': different workspace" in output
        assert "cannot verify saved helpers" in output
        assert "cannot verify compaction archives" in output
    assert [p.name for p in (tmp_path / "sessions-v9").iterdir() if not p.name.startswith(".")] == [
        "ok"
    ]


def test_absent_store_and_symlink_roots(tmp_path: Path) -> None:
    home = tmp_path / "missing"
    assert "Would copy 0" in _migrate(home)
    assert "Copied 0" in _migrate(home, "--apply")
    assert not home.exists()
    home.mkdir()
    _source(tmp_path, sid="other")
    (home / "sessions").symlink_to(tmp_path / "sessions")
    result = CliRunner().invoke(app, ["--home", str(home), "session", "migrate", "--apply"])
    assert result.exit_code == 1 and "unsafe" in result.output
    assert not (home / "sessions-v9").exists()


@pytest.mark.parametrize("after_commit", [False, True])
def test_destination_failures_stop_without_claiming_a_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after_commit: bool
) -> None:
    from fast_agent.session.journal import migrate
    from fast_agent.session.journal.storage import Journal

    source = _source(tmp_path, sid="first")
    _source(tmp_path, sid="second")
    original = _files(source)

    def full(*args: object) -> None:
        raise OSError(errno.ENOSPC, "disk full: private details")

    if after_commit:
        monkeypatch.setattr(migrate, "_receipt", full)
    else:
        monkeypatch.setattr(Journal, "_create_new", full)
    result = CliRunner().invoke(app, ["--home", str(tmp_path), "session", "migrate", "--apply"])
    assert result.exit_code == 1 and "first" in result.output
    assert "skipped" not in result.output.lower() and "private details" not in result.output
    assert _files(source) == original
    base = tmp_path / "sessions-v9"
    assert not (base / "second").exists()
    if after_commit:
        assert "receipt" in result.output and "no v9 copy published" in result.output
        assert not (base / "first").exists()
    else:
        assert "storage failure" in result.output and not (base / "first").exists()


@pytest.mark.asyncio
async def test_only_one_apply_can_scan_at_a_time(tmp_path: Path) -> None:
    from fast_agent.session.journal.bulk import migrate_sessions

    _source(tmp_path, sid="first")
    _source(tmp_path, sid="second")
    first = migrate_sessions(tmp_path, workspace=tmp_path, apply=True)
    try:
        assert (await anext(first)).session_id == "first"
        with pytest.raises(ValueError, match="in progress"):
            await anext(migrate_sessions(tmp_path, workspace=tmp_path, apply=True))
    finally:
        await first.aclose()
    assert not (tmp_path / "sessions-v9" / "second").exists()


@pytest.mark.parametrize("component", ["sessions-v9", "sessions-v9/.migrated-v8"])
def test_destination_links_not_followed(tmp_path: Path, component: str) -> None:
    _source(tmp_path, sid="source")
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    link = tmp_path / component
    link.parent.mkdir(mode=0o700, exist_ok=True)
    link.symlink_to(outside)
    for args in ((), ("--apply",)):
        result = CliRunner().invoke(app, ["--home", str(tmp_path), "session", "migrate", *args])
        assert result.exit_code == 1 and "storage failure" in result.output
    assert not list(outside.iterdir())
    assert not (tmp_path / "sessions-v9" / "source").exists()


def _crash_during_migration(home: Path, phase: str) -> None:
    repository = Path(__file__).parents[5]
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import asyncio
import os
import sys
from pathlib import Path
from fast_agent.session.journal import migrate
from fast_agent.session.journal.bulk import migrate_sessions

home = Path(sys.argv[1])
phase = sys.argv[2]

def crash(*args, **kwargs):
    os._exit(57)

if phase == "before-receipt":
    migrate._receipt = crash
elif phase == "before-publish":
    migrate._publish_ready = crash
elif phase == "after-publish":
    publish = migrate._publish_ready
    def publish_then_crash(*args, **kwargs):
        publish(*args, **kwargs)
        crash()
    migrate._publish_ready = publish_then_crash

async def main():
    async for result in migrate_sessions(home, workspace=home, apply=True):
        raise AssertionError(result)

asyncio.run(main())
""",
            str(home),
            phase,
        ],
        check=False,
        cwd=repository,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join((str(repository / "src"), str(repository))),
        },
        timeout=40,
        capture_output=True,
        text=True,
    )
    assert child.returncode == 57, (child.stdout, child.stderr)


@pytest.mark.parametrize("phase", ["before-receipt", "before-publish", "after-publish"])
def test_process_death_can_resume_without_restoring_deleted_sessions(
    tmp_path: Path, phase: str
) -> None:
    source = _source(tmp_path, sid="source")
    before = _files(source)
    destination = tmp_path / "sessions-v9" / source.name

    _crash_during_migration(tmp_path, phase)
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path)
    try:
        if phase != "after-publish":
            assert not destination.exists()
            assert manager.list_sessions() == []
            preview_before = _files(tmp_path)
            assert "Would copy 1" in _migrate(tmp_path)
            assert _files(tmp_path) == preview_before
            assert "Copied 1" in _migrate(tmp_path, "--apply")
        assert application.read_messages(destination, "dev") == [Prompt.user("selected")]
        assert manager.delete_session(source.name)
    finally:
        manager.close()

    assert "previously migrated" in _migrate(tmp_path, "--apply")
    assert not destination.exists()
    assert _files(source) == before


def test_pending_publication_revalidates_current_locked_source(tmp_path: Path) -> None:
    source = _source(tmp_path, sid="source")
    history = source / "history_dev.json"
    original = history.read_bytes()
    # Include metered attempts, whose fresh operation IDs differ on re-preflight.
    history.write_bytes(to_json_bytes([Prompt.user("selected"), _reply("observed")]))
    metered = history.read_bytes()
    _crash_during_migration(tmp_path, "before-publish")
    destination = tmp_path / "sessions-v9" / source.name
    history.write_bytes(original)
    assert "legacy checkpoint changed" in _migrate(tmp_path)
    assert "legacy checkpoint changed" in _migrate(tmp_path, "--apply")
    assert not destination.exists()
    history.write_bytes(metered)
    locks = SessionLockStore(source.parent)
    lease = locks.acquire_owner(source, started_at="now", surface="test", token="token")
    try:
        assert "busy" in _migrate(tmp_path, "--apply")
        assert not destination.exists()
    finally:
        lease.release()
    assert "Copied 1" in _migrate(tmp_path, "--apply")
    assert len(application.read_messages(destination, "dev")) == 2


def test_pending_intent_does_not_authorize_different_history(tmp_path: Path) -> None:
    source = _source(tmp_path, sid="source")
    history = source / "history_dev.json"
    original = history.read_bytes()
    history.write_bytes(to_json_bytes([Prompt.user("poisoned pending copy")]))
    _crash_during_migration(tmp_path, "before-publish")
    history.write_bytes(original)

    # Forge the newly staged intent's source digest; the journal still has a
    # valid manifest, ordinary private ACL/mode and fully reachable objects.
    receipt = tmp_path / "sessions-v9" / ".migrated-v8" / source.name
    intent = receipt / "intent"
    hashes = {
        p.name: sha256(p.read_bytes()).hexdigest() for p in (source / "session.json", history)
    }
    intent.write_bytes(
        intent.read_bytes()[:32] + sha256(json.dumps(hashes, sort_keys=True).encode()).digest()
    )
    later = _source(tmp_path, sid="z-other")
    output = _migrate(tmp_path, "--apply")
    assert "pending journal does not match" in output
    assert "use session journal import for a separate copy" in output
    assert "Copied 1; skipped 1" in output
    assert not (receipt.parent.parent / source.name).exists()
    assert (receipt.parent.parent / later.name).is_dir()
