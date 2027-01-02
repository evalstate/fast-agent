"""Offline maintenance through the root CLI, including the review/commit boundary."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio
from typer.testing import CliRunner

from fast_agent.cli.commands import journal
from fast_agent.cli.main import app
from fast_agent.session.journal import catalog
from fast_agent.session.journal.records import Batch, Initialized, Ref, Root, Titled
from fast_agent.session.journal.storage import Journal
from fast_agent.session.session_manager import SessionManager
from tests.support.journal import scripted_session

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage"),
]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    def offline(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    user, workspace = tmp_path / "user", tmp_path / "workspace"
    user.mkdir()
    workspace.mkdir()
    monkeypatch.setenv("HOME", str(user))
    for name in ("STATE", "CONFIG", "CACHE", "DATA"):
        monkeypatch.setenv(f"XDG_{name}_HOME", str(user / name.lower()))
    monkeypatch.chdir(workspace)
    return workspace / ".fast-agent"


@pytest_asyncio.fixture
async def source(home: Path) -> catalog.Pinned:
    async with scripted_session(home.parent, None, None, None) as (live, _):
        await live.send("shared")
        await live.send("private-original")
        await live.rewind(2)
        await live.send("private-alternative")
        return catalog.pin(live.snapshot)


def _run(*args: str, root: tuple[str, ...] = (), stdin: str = "", code: int = 0) -> str:
    result = CliRunner().invoke(
        app, [*root, "session", "journal", *args], input=stdin, catch_exceptions=False
    )
    assert result.exit_code == code, result.output
    return result.output


def _commit(home: Path, sid: str, event: Initialized | Titled) -> None:
    async def publish() -> None:
        async with Journal.open(home, sid) as writer:
            await writer.commit(Batch(instance=writer.view.instance, events=(event,)))

    asyncio.run(publish())


def test_repair_resumes_without_replaying_pending_tools(home: Path) -> None:
    from fast_agent.mcp.prompt import Prompt
    from fast_agent.session import SessionHydrator
    from fast_agent.session.journal import application
    from tests.support.journal import request, scripted_agent

    sid = "public-session"
    args = ("repair", sid, "--agent", "coder")
    manager = SessionManager(cwd=home.parent, home_override=home)

    async def seed() -> None:
        session = manager.create_session_with_id(sid)
        async with scripted_agent() as (agent, _):
            agent.load_message_history(
                [
                    Prompt.user("do work"),
                    request(first="await store('one',1)", second="await store('two',2)"),
                ]
            )
            await session.save_history(agent)

    async def resume() -> None:
        session = manager.load_session(sid)
        assert session is not None and session.journal is not None
        async with scripted_agent() as (agent, llm):
            await SessionHydrator().hydrate_session(
                session=session, agents={agent.name: agent}, fallback_agent_name=agent.name
            )
            assert llm.calls == 0 and agent.ptc_store is not None and not agent.ptc_store.keys()
            results = agent.message_history[-1].tool_results
            assert results and list(results) == ["first", "second"]
            assert all(result.is_error for result in results.values())
            head = session.journal.view.agents["coder"].head()
            assert head.cause == "cancelled" and not head.pending and not head.in_progress
            assert [receipt.outcome for receipt in head.receipts] == ["unknown", "unknown"]
            assert not session.journal.view.attempts

    try:
        asyncio.run(seed())
        assert "busy" in _run(*args, "--yes", code=1)
        manager.close()
        directory = manager.base_dir / sid
        before = application.read_snapshot(directory).manifest
        assert "--yes" in _run(*args, code=1)
        assert "no interrupted" in _run("repair", sid, "--agent", "other", "--yes", code=1)
        assert application.read_snapshot(directory).manifest == before
        assert "2 unknown" in _run(*args, "--yes")
        assert "no interrupted" in _run(*args, "--yes", code=1)
        asyncio.run(resume())
    finally:
        manager.close()


def test_stats_works_while_an_ordinary_named_session_is_owned(home: Path) -> None:
    manager = SessionManager(cwd=home.parent, home_override=home)
    sid = "Run-2027.01_02"
    try:
        manager.create_session_with_id(sid, activate=False)
        stats = json.loads(_run("stats", sid, "--json"))
        assert stats["retained"] > 0
        assert "busy" in _run("gc", sid, "--yes", code=1)
    finally:
        manager.close()
    gc = json.loads(_run("gc", sid, "--yes", "--json"))
    assert gc["before"] == stats
    assert gc["after"]["sequence"] == stats["sequence"] + 1


def test_purge_preview_reports_real_rewind_floors_without_message_data(
    home: Path, source: catalog.Pinned
) -> None:
    sid = source.session_id
    stats = json.loads(_run("stats", sid, "--json"))
    assert stats["retained"] == source.snapshot.retained
    text = _run("stats", sid)
    assert f"{source.snapshot.retained} retained bytes" in text and "private-" not in text
    for b in stats["branches"]:
        assert b["turns"] == 2 and b["selected"] == (b["branch"] == "b2")
        assert b["oldest"] == source.history.turns(b["branch"])[0]
        assert b["oldest"] in text

    args = ("purge", sid, "--keep-turns", "1", "--agent", "coder", "--json")
    preview = json.loads(_run(*args, "--dry-run"))
    assert preview["dry_run"] and preview["before"] == stats
    assert preview["reclaimed"]["files"] > 0
    assert catalog.read(home, sid).snapshot == source.snapshot
    applied = json.loads(_run(*args, "--yes"))
    assert not applied["dry_run"] and applied["reclaimed"] == preview["reclaimed"]
    assert applied["after"] == json.loads(_run("stats", sid, "--json"))
    assert applied["after"]["branches"] == preview["after"]["branches"]
    assert {b["branch"] for b in applied["after"]["branches"]} == {"b1", "b2"}
    for b in applied["after"]["branches"]:
        assert b["turns"] == 1 and b["oldest"] == source.history.turns(b["branch"])[1]
    assert catalog.read(home, sid).prompts() == ["private-alternative"]


def test_sweep_only_collects_orphans_without_rebasing(home: Path, source: catalog.Pinned) -> None:
    sid = source.session_id
    orphan = source.snapshot.path / "objects" / Ref.of(b"orphan").digest
    orphan.write_bytes(b"orphan")
    orphan.chmod(0o600)
    args = ("gc", sid, "--sweep-only", "--json")
    preview = json.loads(_run(*args, "--dry-run"))
    assert preview["reclaimed"] == {"files": 1, "bytes": 6} and orphan.exists()
    result = json.loads(_run(*args, "--yes"))
    assert result["before"] == result["after"] and not orphan.exists()
    assert catalog.read(home, sid).snapshot == source.snapshot
    _run("gc", sid, "--yes")
    rebased = catalog.read(home, sid)
    assert rebased.snapshot.manifest.baseline is not None
    assert rebased.prompts("b1") == ["shared", "private-original"]
    assert rebased.prompts("b2") == ["shared", "private-alternative"]


def test_drop_requires_unselected_branch_and_unambiguous_agent(
    home: Path, source: catalog.Pinned
) -> None:
    sid = source.session_id
    _commit(home, sid, Initialized(agent="other", revision="seed", root=Root()))
    assert "agent" in _run("drop-branch", sid, "b1", "--yes", code=1)
    assert "selected" in _run("drop-branch", sid, "b2", "--agent", "coder", "--yes", code=1)
    _run("drop-branch", sid, "b1", "--agent", "coder", "--yes")
    stats = json.loads(_run("stats", sid, "--json"))
    assert {(b["agent"], b["branch"]) for b in stats["branches"]} == {
        ("coder", "b2"),
        ("other", "b1"),
    }


def test_pipes_do_not_confirm_and_tty_decline_does_not_publish(
    home: Path, source: catalog.Pinned, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = source.session_id
    for args in (
        ("gc", sid),
        ("gc", sid, "--sweep-only"),
        ("purge", sid),
        ("drop-branch", sid, "b1"),
    ):
        assert "--yes" in _run(*args, stdin="yes\n", code=1)
    monkeypatch.setattr(
        journal,
        "sys",
        SimpleNamespace(platform=sys.platform, stdin=SimpleNamespace(isatty=lambda: True)),
    )
    review = _run("purge", sid, stdin="n\n", code=1)
    assert "Dry run" in review and "not secure erasure" in review
    assert catalog.read(home, sid).snapshot == source.snapshot
    _run("purge", sid, stdin="y\n")
    after = catalog.read(home, sid)
    assert not after.prompts() and after.history.tips == source.history.tips
    assert after.history.head().root == source.history.head().root


def test_confirmation_never_applies_to_a_newer_generation(
    home: Path, source: catalog.Pinned, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid = source.session_id

    def confirm(prompt: str, **kwargs: object) -> bool:
        assert sid in prompt
        # No lease is held while a human is reading the preview.
        _commit(home, sid, Titled(title="changed during review"))
        return True

    monkeypatch.setattr(
        journal,
        "sys",
        SimpleNamespace(platform=sys.platform, stdin=SimpleNamespace(isatty=lambda: True)),
    )
    monkeypatch.setattr(journal.typer, "confirm", confirm)
    assert "stale" in _run("drop-branch", sid, "b1", code=1)
    after = catalog.read(home, sid)
    assert after.snapshot.view.title == "changed during review"
    assert after.history == source.history and after.snapshot.manifest.baseline is None


def test_maintenance_rejects_selectors_paths_aliases_and_other_workspaces(
    tmp_path: Path, home: Path, source: catalog.Pinned
) -> None:
    sid, path = source.session_id, source.snapshot.path
    (path.parent / "alias").symlink_to(path, target_is_directory=True)
    for invalid in ("latest", sid[:8], f"./{sid}", str(path), "alias"):
        _run("purge", invalid, "--yes", code=1)
    legacy = home / "sessions" / "only-v8"
    legacy.mkdir(parents=True)
    _run("gc", "only-v8", "--yes", code=1)
    assert not (path.parent / "only-v8").exists()
    other = tmp_path / "other"
    other.mkdir()
    root = ("--home", str(home), "--workspace", str(other))
    assert "workspace" in _run("stats", sid, root=root, code=1)
    assert "workspace" in _run("gc", sid, "--yes", root=root, code=1)
    assert catalog.read(home, sid).snapshot == source.snapshot
