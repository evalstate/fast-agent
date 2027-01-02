"""The ordinary CLI can resume one legacy checkpoint without running a v8 writer."""

from __future__ import annotations

import asyncio
import json
from contextlib import closing
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from fast_agent.cli.commands import go
from fast_agent.cli.main import app
from fast_agent.cli.runtime import agent_setup
from fast_agent.cli.runtime.harness_startup import (
    initial_harness_session_id,
    resume_bootstrap_model,
)
from fast_agent.cli.runtime.model_bootstrap import _startup_session, _startup_sessions
from fast_agent.cli.runtime.request_builders import build_run_agent_kwargs
from fast_agent.cli.runtime.run_request import AgentRunRequest
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.session.journal import application, migrate, upgrade
from fast_agent.session.journal.bulk import migrate_sessions
from fast_agent.session.locking import SessionLockStore
from fast_agent.session.session_manager import SessionManager
from tests.support.legacy_session import write_legacy_session

if TYPE_CHECKING:
    from pathlib import Path

SESSION = "2601010000-aBc123"
OTHER = "2601010200-DeF456"


@pytest.fixture(autouse=True)
def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "state"))


def _request(home: Path, resume: str | None, **kwargs) -> AgentRunRequest:
    return AgentRunRequest(
        name="test",
        instruction=None,
        config_path=None,
        server_list=None,
        agent_cards=None,
        card_tools=None,
        model=None,
        message=None,
        prompt_file=None,
        result_file=None,
        resume=resume,
        startup_mcp_servers=None,
        mcp_startup_notices=(),
        agent_name=None,
        target_agent_name=None,
        skills_directory=None,
        home=home,
        no_home=False,
        shell_runtime=False,
        no_shell=True,
        mode="interactive",
        transport="stdio",
        host="localhost",
        port=0,
        tool_description=None,
        tool_name_template=None,
        instance_scope="session",
        permissions_enabled=False,
        reload=False,
        watch=False,
        **kwargs,
    )


def _payloads(directory: Path) -> dict[str, tuple[bytes, int]]:
    return {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in directory.iterdir()}


def _destinations(home: Path) -> set[str]:
    return {path.name for path in (home / "sessions-v9").iterdir() if not path.name.startswith(".")}


def _patch_snapshot(directory: Path, **fields: object) -> None:
    path = directory / "session.json"
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    snapshot.update(fields)
    path.write_text(json.dumps(snapshot), encoding="utf-8")


def _newer(directory: Path) -> None:
    _patch_snapshot(directory, last_activity="2026-02-01T00:00:00Z")


def test_sync_exact_upgrade_preserves_source_and_pins_instance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_legacy_session(tmp_path, tmp_path, SESSION)
    other = write_legacy_session(tmp_path, tmp_path, OTHER)
    before, other_before = _payloads(source), _payloads(other)
    request = _request(tmp_path, SESSION)

    assert initial_harness_session_id(request) == SESSION
    assert request.resume == SESSION
    assert request.resume_instance is not None
    output = capsys.readouterr()
    assert output.out == ""
    assert f"Upgraded legacy session {SESSION!r} to v9" in output.err
    assert _destinations(tmp_path) == {SESSION}
    assert _payloads(source) == before
    assert _payloads(other) == other_before
    with closing(SessionManager(home_override=tmp_path)) as manager:
        stored = manager.read_session(SESSION)
        assert stored is not None and stored.instance == request.resume_instance
        assert manager.delete_session(SESSION)

    with pytest.raises(SystemExit):
        initial_harness_session_id(request)
    assert "removed or replaced" in capsys.readouterr().err
    assert not _destinations(tmp_path)


@pytest.mark.asyncio
async def test_compatibility_kwargs_keep_the_resume_pin(tmp_path: Path) -> None:
    write_legacy_session(tmp_path, tmp_path, SESSION)
    stored = _request(tmp_path, SESSION)
    assert await resume_bootstrap_model(stored) == "passthrough"
    assert stored.resume_instance is not None

    address = f"journal-v9/{stored.resume_instance}/{SESSION}"
    parsed = _request(tmp_path, address)
    replayed = AgentRunRequest(**build_run_agent_kwargs(parsed))
    assert replayed.resume == SESSION
    assert replayed.resume_instance == stored.resume_instance

    with closing(SessionManager(home_override=tmp_path)) as manager:
        assert manager.delete_session(SESSION)
        replacement = manager.create_session_with_id(SESSION)
        assert replacement.journal.view.instance != replayed.resume_instance
    with pytest.raises(AgentConfigError, match="removed or replaced"):
        await resume_bootstrap_model(replayed)


@pytest.mark.asyncio
@pytest.mark.parametrize("selector", ["DeF456", "latest"])
async def test_async_upgrade_picks_one_and_restores_the_saved_model(
    tmp_path: Path, selector: str, capsys: pytest.CaptureFixture[str]
) -> None:
    write_legacy_session(tmp_path, tmp_path, SESSION, model_spec="other-model")
    source = write_legacy_session(tmp_path, tmp_path, OTHER, agent="saved", text="old turn")
    _newer(source)
    before = _payloads(source)
    request = _request(tmp_path, selector)

    assert await resume_bootstrap_model(request) == "passthrough"
    assert request.agent_name == "saved"
    assert request.resume == OTHER
    assert request.resume_instance is not None
    assert initial_harness_session_id(request) == OTHER
    assert capsys.readouterr().err.count("Upgraded legacy session") == 1
    assert _destinations(tmp_path) == {OTHER}
    assert _payloads(source) == before


def test_one_shot_cli_hydrates_the_imported_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = write_legacy_session(tmp_path, tmp_path, SESSION, text="before upgrade")
    before = _payloads(source)
    seen = []

    async def inspect_flow(agent_app, request, **kwargs):
        agent = agent_app.resolve_agent()
        assert request.resume_instance
        seen.extend(message.all_text() for message in agent.message_history)

    monkeypatch.setattr(agent_setup, "_run_cli_flow", inspect_flow)
    monkeypatch.setattr(
        go, "run_request", lambda request: asyncio.run(agent_setup.run_agent_request(request))
    )
    result = CliRunner().invoke(
        app, ["--home", str(tmp_path), "go", "--resume", SESSION, "-m", "continue"]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert "Upgraded legacy session" in result.stderr
    assert "Upgraded legacy session" not in result.stdout
    assert seen == ["before upgrade", "before upgrade"]
    assert _payloads(source) == before
    assert _destinations(tmp_path) == {SESSION}


@pytest.mark.asyncio
async def test_fresh_picker_and_v9_hit_do_not_scan_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_legacy_session(tmp_path, tmp_path, SESSION)
    write_legacy_session(tmp_path, tmp_path, OTHER)
    assert await resume_bootstrap_model(_request(tmp_path, OTHER)) == "passthrough"

    def unexpected_scan(*args, **kwargs):
        pytest.fail("legacy scan on fresh startup, picker discovery or journal hit")

    monkeypatch.setattr(upgrade, "_scan", unexpected_scan)
    assert initial_harness_session_id(_request(tmp_path, None)) != SESSION
    latest = _startup_session(tmp_path)
    assert latest is not None and latest.session_id == OTHER
    assert [choice.session_id for choice in _startup_sessions(tmp_path)] == [OTHER]
    for selector in ("latest", OTHER, "DeF456"):
        request = _request(tmp_path, selector)
        assert await resume_bootstrap_model(request) == "passthrough"
        assert request.resume == OTHER
    pin = _request(tmp_path, f"journal-v9/{'0' * 32}/{SESSION}")
    with pytest.raises(AgentConfigError, match="removed or replaced"):
        await resume_bootstrap_model(pin)
    assert _destinations(tmp_path) == {OTHER}


@pytest.mark.asyncio
async def test_latest_cannot_claim_an_unscoped_checkpoint_from_a_shared_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = tmp_path / "original"
    original.mkdir()
    write_legacy_session(tmp_path, tmp_path, SESSION)
    newest = write_legacy_session(tmp_path, original, OTHER)
    _newer(newest)
    continuation = json.loads((newest / "session.json").read_text(encoding="utf-8"))["continuation"]
    del continuation["cwd"]
    _patch_snapshot(newest, continuation=continuation)
    before = _payloads(newest)

    with pytest.raises(AgentConfigError, match="no recorded workspace.*full ID"):
        await resume_bootstrap_model(_request(tmp_path, "latest"))
    assert not _destinations(tmp_path)
    assert _payloads(newest) == before

    monkeypatch.chdir(original)
    assert await resume_bootstrap_model(_request(tmp_path, OTHER)) == "passthrough"
    assert _destinations(tmp_path) == {OTHER}


@pytest.mark.asyncio
async def test_latest_can_rank_an_older_v2_snapshot_but_cannot_import_it(tmp_path: Path) -> None:
    older = write_legacy_session(tmp_path, tmp_path, OTHER)
    # Pre-v4 saves use local wall time and don't have the current continuation schema.
    _patch_snapshot(
        older, schema_version=2, last_activity="2025-07-02T08:35:41.451982", continuation={}
    )
    before = _payloads(older)
    write_legacy_session(tmp_path, tmp_path, SESSION)

    request = _request(tmp_path, "latest")
    assert await resume_bootstrap_model(request) == "passthrough"
    assert request.resume == SESSION
    with pytest.raises(AgentConfigError, match="unsupported snapshot version"):
        await resume_bootstrap_model(_request(tmp_path, OTHER))
    assert _destinations(tmp_path) == {SESSION}
    assert _payloads(older) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [2, 99, True, "2"])
async def test_latest_never_guesses_past_newer_or_unknown_formats(
    tmp_path: Path, version: object
) -> None:
    write_legacy_session(tmp_path, tmp_path, SESSION)
    latest = write_legacy_session(tmp_path, tmp_path, OTHER)
    _newer(latest)
    _patch_snapshot(latest, schema_version=version)
    with pytest.raises(AgentConfigError) as error:
        await resume_bootstrap_model(_request(tmp_path, "latest"))
    if version == 2:
        assert "unsupported snapshot version" in str(error.value) and OTHER in str(error.value)
    else:
        assert "cannot determine the latest legacy session" in str(error.value)
    assert not _destinations(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["empty", "child", "non-resumable", "foreign", "deleted"])
async def test_latest_ignores_known_non_candidates(tmp_path: Path, kind: str) -> None:
    older = write_legacy_session(tmp_path, tmp_path, SESSION, text="wanted")
    workspace = tmp_path
    if kind == "foreign":
        workspace = tmp_path / "other-workspace"
        workspace.mkdir()
    newest = write_legacy_session(tmp_path, workspace, OTHER, text="not wanted")
    _newer(newest)
    if kind == "empty":
        _patch_snapshot(newest, continuation={})
        (newest / "history_agent.json").unlink()
    elif kind == "child":
        _patch_snapshot(
            newest,
            execution={"child_link": {"parent_session_id": SESSION, "parent_agent_name": "agent"}},
        )
    elif kind == "non-resumable":
        _patch_snapshot(newest, execution={"resumable": False})
    elif kind == "deleted":
        assert await resume_bootstrap_model(_request(tmp_path, OTHER)) == "passthrough"
        with closing(SessionManager(home_override=tmp_path)) as manager:
            assert manager.delete_session(OTHER)
    before_older, before_newest = _payloads(older), _payloads(newest)

    latest = _request(tmp_path, "latest")
    assert await resume_bootstrap_model(latest) == "passthrough"
    assert latest.resume == SESSION
    assert _destinations(tmp_path) == {SESSION}
    assert _payloads(older) == before_older
    assert _payloads(newest) == before_newest


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["multi-agent", "parent", "corrupt history", "corrupt metadata"])
async def test_latest_does_not_skip_potentially_resumable_conversations(
    tmp_path: Path, kind: str
) -> None:
    write_legacy_session(tmp_path, tmp_path, SESSION)
    newest = write_legacy_session(tmp_path, tmp_path, OTHER)
    _newer(newest)
    if kind == "multi-agent":
        _patch_snapshot(newest, continuation={"agents": {"a": {}, "b": {}}})
        expected = "multi-agent checkpoint"
    elif kind == "parent":
        _patch_snapshot(newest, continuation={})
        (newest / "children").mkdir()
        expected = "empty or missing agent history"
    elif kind == "corrupt history":
        (newest / "history_agent.json").write_text("not JSON", encoding="utf-8")
        expected = "invalid checkpoint"
    else:
        (newest / "session.json").write_text("not JSON", encoding="utf-8")
        expected = "cannot determine the latest legacy session"

    request = _request(tmp_path, "latest")
    with pytest.raises(AgentConfigError, match=expected):
        await resume_bootstrap_model(request)
    assert request.resume == "latest" and request.resume_instance is None
    assert not _destinations(tmp_path)


@pytest.mark.asyncio
async def test_latest_can_finish_a_pending_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_legacy_session(tmp_path, tmp_path, SESSION)
    newest = write_legacy_session(tmp_path, tmp_path, OTHER)
    _newer(newest)

    def fail_to_publish(*args, **kwargs):
        raise OSError("publication interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(migrate, "_publish_ready", fail_to_publish)
        with pytest.raises(AgentConfigError, match="storage failure"):
            await resume_bootstrap_model(_request(tmp_path, OTHER))
        assert not _destinations(tmp_path)

    request = _request(tmp_path, "latest")
    assert await resume_bootstrap_model(request) == "passthrough"
    assert request.resume == OTHER
    assert _destinations(tmp_path) == {OTHER}


@pytest.mark.asyncio
async def test_never_skip_busy_latest_legacy_checkpoint(tmp_path: Path) -> None:
    write_legacy_session(tmp_path, tmp_path, SESSION)
    newest = write_legacy_session(tmp_path, tmp_path, OTHER)
    _newer(newest)

    locks = SessionLockStore(newest.parent)
    lease = locks.acquire_owner(newest, started_at="now", surface="test", token="test")
    try:
        with pytest.raises(AgentConfigError, match="busy") as error:
            await resume_bootstrap_model(_request(tmp_path, "latest"))
        assert OTHER in str(error.value) and "session migrate" not in str(error.value)
    finally:
        lease.release()
    with locks.checkpoint(newest):
        with pytest.raises(AgentConfigError, match="wait for the save") as error:
            await resume_bootstrap_model(_request(tmp_path, "latest"))
        assert "close" not in str(error.value) and "session migrate" not in str(error.value)
    assert not _destinations(tmp_path)


@pytest.mark.asyncio
async def test_busy_v9_latest_does_not_trigger_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_legacy_session(tmp_path, tmp_path, SESSION)
    write_legacy_session(tmp_path, tmp_path, OTHER)
    assert await resume_bootstrap_model(_request(tmp_path, OTHER)) == "passthrough"

    def unexpected_scan(*args, **kwargs):
        pytest.fail("busy v9 journal must not redirect to legacy")

    monkeypatch.setattr(upgrade, "_scan", unexpected_scan)
    with closing(SessionManager(home_override=tmp_path)) as manager:
        assert manager.load_session(OTHER) is not None
        with pytest.raises(AgentConfigError, match="latest journal: busy"):
            await resume_bootstrap_model(_request(tmp_path, "latest"))
    assert _destinations(tmp_path) == {OTHER}


@pytest.mark.asyncio
async def test_latest_with_equal_activity_does_not_guess(tmp_path: Path) -> None:
    write_legacy_session(tmp_path, tmp_path, SESSION)
    write_legacy_session(tmp_path, tmp_path, OTHER)
    with pytest.raises(AgentConfigError, match="multiple latest legacy sessions"):
        await resume_bootstrap_model(_request(tmp_path, "latest"))
    assert not _destinations(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["ambiguous", "foreign", "invalid", "collision", "receipt"])
async def test_upgrade_failures_are_actionable_and_do_not_create_sessions(
    tmp_path: Path, reason: str
) -> None:
    workspace = tmp_path
    if reason == "foreign":
        workspace = tmp_path / "other-workspace"
        workspace.mkdir()
    source = write_legacy_session(tmp_path, workspace, SESSION)
    selector = "aBc123"
    expected = {
        "ambiguous": "ambiguous legacy session label",
        "foreign": "different workspace",
        "invalid": "invalid checkpoint",
        "collision": "conflicts with the v9 store",
        "receipt": "previously migrated",
    }[reason]
    existing = set()
    if reason == "ambiguous":
        write_legacy_session(tmp_path, tmp_path, "2602020000-aBc123")
    elif reason == "invalid":
        (source / "history_agent.json").write_text("not JSON", encoding="utf-8")
    elif reason == "collision":
        # Even a v9 directory that cannot produce a valid profile reserves its label.
        with closing(SessionManager(home_override=tmp_path)) as manager:
            duplicate_label = "2602020000-aBc123"
            (manager.base_dir / duplicate_label).mkdir()
            existing.add(duplicate_label)
    elif reason == "receipt":
        assert await resume_bootstrap_model(_request(tmp_path, SESSION)) == "passthrough"
        with closing(SessionManager(home_override=tmp_path)) as manager:
            assert manager.delete_session(SESSION)
    before = _payloads(source)

    request = _request(tmp_path, selector)
    with pytest.raises(AgentConfigError, match=expected) as error:
        await resume_bootstrap_model(request)
    assert "fast-agent session migrate" in str(error.value)
    assert request.resume == selector and request.resume_instance is None
    assert _destinations(tmp_path) == existing
    assert _payloads(source) == before


@pytest.mark.asyncio
async def test_upgrade_serializes_with_bulk_migration(tmp_path: Path) -> None:
    write_legacy_session(tmp_path, tmp_path, SESSION)
    write_legacy_session(tmp_path, tmp_path, OTHER)
    migration = migrate_sessions(tmp_path, workspace=tmp_path, apply=True)
    try:
        assert (await anext(migration)).session_id == SESSION
        with pytest.raises(AgentConfigError, match="another migration is in progress"):
            await resume_bootstrap_model(_request(tmp_path, OTHER))
        assert _destinations(tmp_path) == {SESSION}
    finally:
        await migration.aclose()
    assert await resume_bootstrap_model(_request(tmp_path, OTHER)) == "passthrough"
    assert application.read_messages(tmp_path / "sessions-v9" / OTHER, "agent")


@pytest.mark.asyncio
async def test_disabled_history_prevents_upgrade(tmp_path: Path) -> None:
    write_legacy_session(tmp_path, tmp_path, SESSION)
    config = tmp_path / "custom.yaml"
    config.write_text("session_history: false\n", encoding="utf-8")
    request = _request(tmp_path, SESSION)
    request.config_path = str(config)

    with pytest.raises(AgentConfigError, match="session history disabled"):
        await resume_bootstrap_model(request)
    assert not _destinations(tmp_path)
    assert not (tmp_path / "sessions" / ".locks").exists()


@pytest.mark.asyncio
async def test_upgrade_uses_the_explicit_config_home(tmp_path: Path) -> None:
    custom_home = tmp_path / "custom"
    write_legacy_session(tmp_path, tmp_path, SESSION, model_spec="wrong-store")
    write_legacy_session(custom_home, tmp_path, SESSION, model_spec="passthrough")
    config = tmp_path / "custom.yaml"
    config.write_text(f"home: {json.dumps(str(custom_home))}\n", encoding="utf-8")
    request = _request(tmp_path, SESSION)
    request.home = None
    request.config_path = str(config)

    assert await resume_bootstrap_model(request) == "passthrough"
    assert _destinations(custom_home) == {SESSION}
    assert not (tmp_path / "sessions-v9").exists()
