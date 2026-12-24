"""The ACP permission store follows the fast-agent home and honours /status authreset."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from fast_agent.acp.permission_store import PermissionDecision, PermissionStore
from fast_agent.acp.slash.handlers.status import handle_status_auth, handle_status_authreset
from fast_agent.acp.tool_permissions import ACPToolPermissionManager
from fast_agent.config import get_settings

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.acp.slash_commands import SlashCommandHandler


def _handler(session_cwd: Path) -> SlashCommandHandler:
    return cast(
        "SlashCommandHandler",
        SimpleNamespace(_acp_context=SimpleNamespace(session_cwd=str(session_cwd))),
    )


@pytest.mark.asyncio
async def test_store_and_status_use_configured_home(tmp_path: Path) -> None:
    home = tmp_path / "home"
    workspace = tmp_path / "workspace"
    get_settings().home = str(home)

    store = PermissionStore(cwd=workspace)
    await store.set("server", "tool", PermissionDecision.ALLOW_ALWAYS)

    assert store.file_path == home.resolve() / "auths.md"
    assert not (workspace / ".fast-agent").exists()
    assert "allow_always" in handle_status_auth(_handler(workspace))


@pytest.mark.asyncio
async def test_default_home_follows_session_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No home configured, and the server process runs outside the session workspace.
    monkeypatch.delenv("FAST_AGENT_HOME")
    monkeypatch.chdir(tmp_path)
    workspace = tmp_path / "workspace"

    store = PermissionStore(cwd=workspace)
    await store.set("server", "tool", PermissionDecision.ALLOW_ALWAYS)

    assert store.file_path == workspace.resolve() / ".fast-agent" / "auths.md"
    assert "allow_always" in handle_status_auth(_handler(workspace))


@pytest.mark.asyncio
async def test_authreset_revokes_decisions_cached_by_live_sessions(tmp_path: Path) -> None:
    store = PermissionStore(cwd=tmp_path)
    await store.set("server", "tool", PermissionDecision.ALLOW_ALWAYS)
    # The client request after the reset fails, so only a stale cache could allow the tool.
    manager = ACPToolPermissionManager(cast("Any", None), "session", store=store)
    assert (await manager.check_permission("tool", "server")).allowed

    handle_status_authreset(_handler(tmp_path))

    assert await store.get("server", "tool") is None
    assert not (await manager.check_permission("tool", "server")).allowed
