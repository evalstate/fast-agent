"""The ACP permission store follows the fast-agent home and honours /status authreset."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from acp.schema import AllowedOutcome, RequestPermissionResponse

from fast_agent.acp.acp_context import ACPContext
from fast_agent.acp.permission_store import PermissionDecision, PermissionStore
from fast_agent.acp.slash_commands import SlashCommandHandler
from fast_agent.acp.tool_permission_adapter import ACPToolPermissionAdapter
from fast_agent.config import get_settings, update_global_settings
from fast_agent.core.fastagent import AgentInstance

if TYPE_CHECKING:
    from pathlib import Path


def _handler(
    session_cwd: Path, adapter: ACPToolPermissionAdapter | None = None, *, no_home: bool = False
) -> SlashCommandHandler:
    instance = AgentInstance(app=Mock(), agents={})
    handler = SlashCommandHandler("session", instance, "main", no_home=no_home)
    context = ACPContext(Mock(), "session", session_cwd=str(session_cwd))
    if adapter:
        context.set_permission_handler(adapter)
    handler.set_acp_context(context)
    return handler


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["env", "cli", "config"])
async def test_store_and_status_use_configured_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("FAST_AGENT_HOME", str(home if source == "env" else tmp_path / "env"))
    if source == "cli":
        update_global_settings(get_settings(home=home))
    elif source == "config":
        get_settings().home = str(home)

    store = PermissionStore(cwd=workspace)
    await store.set("server", "tool", PermissionDecision.ALLOW_ALWAYS)

    assert store.file_path == home.resolve() / "auths.md"
    assert not (workspace / ".fast-agent").exists()
    assert "allow_always" in await _handler(workspace).execute_command("status", "auth")


@pytest.mark.asyncio
async def test_default_home_follows_session_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FAST_AGENT_HOME")
    monkeypatch.chdir(tmp_path)
    workspace = tmp_path / "workspace"
    handler = _handler(workspace)
    store = PermissionStore(cwd=workspace)
    await store.set("server", "tool", PermissionDecision.ALLOW_ALWAYS)

    assert store.file_path == workspace.resolve() / ".fast-agent" / "auths.md"
    assert "allow_always" in await handler.execute_command("status", "auth")

    # A failed save leaves an in-memory decision in a different workspace.
    other = PermissionStore(cwd=tmp_path)
    other.file_path.parent.touch()
    await other.set("server", "tool", PermissionDecision.REJECT_ALWAYS)
    other.file_path.parent.unlink()
    await handler.execute_command("status", "authreset")
    assert not store.file_path.exists()
    assert await other.get("server", "tool") == PermissionDecision.REJECT_ALWAYS

    # Reset still revokes the decision even when there is no file to remove.
    await _handler(tmp_path).execute_command("status", "authreset")
    assert await other.get("server", "tool") is None


@pytest.mark.asyncio
async def test_shared_home_preserves_decisions_from_preloaded_stores(tmp_path: Path) -> None:
    get_settings().home = str(tmp_path / "home")
    first = PermissionStore(cwd=tmp_path / "a")
    second = PermissionStore(cwd=tmp_path / "b")
    assert await first.get("server", "one") is None
    assert await second.get("server", "two") is None

    await asyncio.gather(
        first.set("server", "one", PermissionDecision.ALLOW_ALWAYS),
        second.set("server", "two", PermissionDecision.REJECT_ALWAYS),
    )

    fresh = PermissionStore(cwd=tmp_path / "c")
    assert await fresh.get("server", "one") == PermissionDecision.ALLOW_ALWAYS
    assert await fresh.get("server", "two") == PermissionDecision.REJECT_ALWAYS
    assert await first.get("server", "two") == PermissionDecision.REJECT_ALWAYS
    assert await second.get("server", "one") == PermissionDecision.ALLOW_ALWAYS

    await first.remove("server", "two")
    assert await second.get("server", "two") is None


@pytest.mark.asyncio
async def test_authreset_revokes_decisions_cached_by_live_sessions(tmp_path: Path) -> None:
    store = PermissionStore(cwd=tmp_path)
    await store.set("server", "tool", PermissionDecision.ALLOW_ALWAYS)
    client = Mock()
    client.request_permission = AsyncMock(
        return_value=RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id="reject_once")
        )
    )
    adapter = ACPToolPermissionAdapter(client, "session", cwd=tmp_path)
    handler = _handler(tmp_path, adapter)
    assert (await adapter.manager.check_permission("tool", "server")).allowed
    await store.set("server", "tool", PermissionDecision.REJECT_ALWAYS)
    assert not (await adapter.manager.check_permission("tool", "server")).allowed
    await store.set("server", "tool", PermissionDecision.ALLOW_ALWAYS)
    assert (await adapter.manager.check_permission("tool", "server")).allowed
    client.request_permission.assert_not_awaited()

    # Slash commands must use the live store, even if global settings change.
    get_settings().home = str(tmp_path / "other")
    assert "allow_always" in await handler.execute_command("status", "auth")
    await handler.execute_command("status", "authreset")

    assert not store.file_path.exists()
    assert await store.get("server", "tool") is None
    assert not (await adapter.manager.check_permission("tool", "server")).allowed
    client.request_permission.assert_awaited_once()


@pytest.mark.asyncio
async def test_reset_waits_for_an_in_flight_save(tmp_path: Path) -> None:
    store = PermissionStore(cwd=tmp_path)
    await store.set("server", "one", PermissionDecision.ALLOW_ALWAYS)
    handler = _handler(tmp_path)
    await asyncio.gather(
        store.set("server", "two", PermissionDecision.REJECT_ALWAYS),
        handler.execute_command("status", "authreset"),
    )
    assert not store.file_path.exists()
    assert await store.get("server", "one") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("permissions_enabled", [True, False])
async def test_no_home_status_leaves_workspace_permissions_alone(
    tmp_path: Path, permissions_enabled: bool
) -> None:
    update_global_settings(get_settings(no_home=True))
    auths = tmp_path / ".fast-agent" / "auths.md"
    auths.parent.mkdir()
    auths.write_text("existing permissions")
    adapter = (
        ACPToolPermissionAdapter(Mock(), "session", persist=False) if permissions_enabled else None
    )
    handler = _handler(tmp_path, adapter, no_home=True)
    expected = "one-time only" if permissions_enabled else "requests are disabled"
    for subcommand in ("auth", "authreset"):
        response = await handler.execute_command("status", subcommand)
        assert expected in response
        assert "existing permissions" not in response
    assert auths.read_text() == "existing permissions"


@pytest.mark.asyncio
async def test_permission_store_rejects_symlinked_file_and_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "target.txt"
    outside_file.write_text("do-not-overwrite", encoding="utf-8")

    # Case 1: symlinked auths.md inside workspace .fast-agent/
    ws_file_link = tmp_path / "ws_file_link"
    (ws_file_link / ".fast-agent").mkdir(parents=True)
    (ws_file_link / ".fast-agent" / "auths.md").symlink_to(outside_file)

    store = PermissionStore(cwd=ws_file_link)
    assert await store.get("server", "tool") is None
    await store.set("server", "tool", PermissionDecision.ALLOW_ALWAYS)
    assert outside_file.read_text(encoding="utf-8") == "do-not-overwrite"

    status_out = await _handler(ws_file_link).execute_command("status", "auth")
    assert "do-not-overwrite" not in status_out
    assert str(outside_file) not in status_out
    assert "symlink" in status_out.lower()

    reset_out = await _handler(ws_file_link).execute_command("status", "authreset")
    assert "symlink" in reset_out.lower()
    assert outside_file.exists()

    # A failed save can leave a live in-memory decision. Once the symlink is
    # removed, resetting the same workspace must still revoke that decision.
    store.file_path.unlink()
    await _handler(ws_file_link).execute_command("status", "authreset")
    assert await store.get("server", "tool") is None

    # Case 2: symlinked .fast-agent directory pointing outside the workspace
    outside_auths = outside_dir / "auths.md"
    outside_auths.write_text(
        "| Server | Tool | Permission |\n|--------|------|------------|\n| s | t | allow_always |\n",
        encoding="utf-8",
    )
    ws_dir_link = tmp_path / "ws_dir_link"
    ws_dir_link.mkdir()
    (ws_dir_link / ".fast-agent").symlink_to(outside_dir)

    store_dir = PermissionStore(cwd=ws_dir_link)
    assert await store_dir.get("s", "t") is None
    await store_dir.set("s", "other", PermissionDecision.REJECT_ALWAYS)
    assert "other" not in outside_auths.read_text(encoding="utf-8")

    reset_dir_out = await _handler(ws_dir_link).execute_command("status", "authreset")
    assert "symlink" in reset_dir_out.lower()
    assert outside_auths.exists()


@pytest.mark.asyncio
async def test_permission_store_does_not_read_or_truncate_shared_files(tmp_path: Path) -> None:
    store = PermissionStore(cwd=tmp_path)
    store.file_path.parent.mkdir(parents=True, exist_ok=True)
    original = tmp_path / "shared.md"
    original.write_text("private contents", encoding="utf-8")
    store.file_path.hardlink_to(original)

    assert "private contents" not in await _handler(tmp_path).execute_command("status", "auth")
    await store.set("server", "tool", PermissionDecision.ALLOW_ALWAYS)
    assert original.read_text(encoding="utf-8") == "private contents"
