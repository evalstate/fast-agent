from __future__ import annotations

from typing import TYPE_CHECKING, cast

from fast_agent.session.identity import (
    SessionSaveContext,
    normalize_session_store_scope,
    resolve_session_for_save,
)
from fast_agent.session.session_manager import HandleState
from fast_agent.session.snapshot import SessionSnapshot, seed_session_snapshot

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from fast_agent.session.session_manager import SessionManager


class _Session:
    def __init__(
        self,
        session_id: str,
        manager: _Manager,
        metadata: dict[str, object] | None = None,
    ) -> None:
        self.session_id = session_id
        self.manager = manager
        self.state = HandleState.OPEN
        self.snapshot = seed_session_snapshot(session_id=session_id, metadata=metadata)
        self.patch_calls = 0

    def patch_snapshot(self, mutator: Callable[[SessionSnapshot], None]) -> SessionSnapshot:
        mutator(self.snapshot)
        self.patch_calls += 1
        return self.snapshot


class _Manager:
    def __init__(self, generated_session_id: str = "generated") -> None:
        self.current_session: _Session | None = None
        self.retain_multiple = False
        self.generated_session_id = generated_session_id
        self.known_sessions: dict[str, _Session] = {}
        self.acquired_ids: list[tuple[str, dict[str, object] | None, bool]] = []
        self.created: list[dict[str, object] | None] = []

    def acquire_session_for_id(
        self,
        session_id: str,
        metadata: dict[str, object] | None = None,
        *,
        activate: bool = True,
    ) -> tuple[_Session, bool]:
        self.acquired_ids.append((session_id, metadata, activate))
        existing = self.known_sessions.get(session_id)
        if existing is not None:
            if activate:
                self.current_session = existing
            return existing, False
        seeded_metadata = dict(metadata or {})
        seeded_metadata.setdefault("acp_session_id", session_id)
        session = _Session(session_id, self, seeded_metadata)
        self.known_sessions[session_id] = session
        if activate:
            self.current_session = session
        return session, True

    def create_session(self, name: str | None = None, metadata: dict | None = None) -> _Session:
        del name
        session = _Session(self.generated_session_id, self, dict(metadata or {}))
        self.current_session = session
        self.created.append(metadata)
        return session


def test_normalize_session_store_scope_defaults_to_workspace() -> None:
    assert normalize_session_store_scope("app") == "app"
    assert normalize_session_store_scope("workspace") == "workspace"
    assert normalize_session_store_scope("invalid") == "workspace"
    assert normalize_session_store_scope(None) == "workspace"


def test_resolve_session_for_save_uses_app_manager_for_app_scope(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    manager = _Manager()
    manager_calls: list[Path | None] = []

    def get_manager(cwd: Path | None) -> _Manager:
        manager_calls.append(cwd)
        return manager

    identity = resolve_session_for_save(
        current_session=None,
        get_manager=cast("Callable[[Path | None], SessionManager]", get_manager),
        context=SessionSaveContext(
            acp_session_id="acp-1",
            session_cwd=workspace,
            session_store_scope="app",
            session_store_cwd=None,
        ),
        seed_metadata={"agent_name": "main", "model": "passthrough"},
    )

    assert manager_calls == [None]
    assert identity.created is True
    assert identity.session.session_id == "acp-1"
    assert identity.session.snapshot.continuation.cwd == str(workspace)
    assert identity.session.snapshot.continuation.lineage.acp_session_id == "acp-1"
    assert identity.session.snapshot.continuation.active_agent == "main"
    assert identity.session.snapshot.metadata.extras == {"model": "passthrough"}


def test_resolve_session_for_save_prefers_store_cwd_for_workspace_scope(tmp_path: Path) -> None:
    session_cwd = tmp_path / "workspace"
    store_cwd = tmp_path / "store"
    manager = _Manager()
    manager_calls: list[Path | None] = []

    def get_manager(cwd: Path | None) -> _Manager:
        manager_calls.append(cwd)
        return manager

    resolve_session_for_save(
        current_session=None,
        get_manager=cast("Callable[[Path | None], SessionManager]", get_manager),
        context=SessionSaveContext(
            acp_session_id=None,
            session_cwd=session_cwd,
            session_store_scope="workspace",
            session_store_cwd=store_cwd,
        ),
        seed_metadata={"agent_name": "main"},
    )

    assert manager_calls == [store_cwd]


def test_resolve_session_for_save_loads_existing_acp_session(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    manager = _Manager()
    existing = _Session("acp-1", manager, {"agent_name": "old"})
    manager.current_session = _Session("other", manager)
    manager.known_sessions["acp-1"] = existing

    identity = resolve_session_for_save(
        current_session=None,
        get_manager=cast("Callable[[Path | None], SessionManager]", lambda cwd: manager),
        context=SessionSaveContext(
            acp_session_id="acp-1",
            session_cwd=workspace,
            session_store_scope="workspace",
            session_store_cwd=None,
        ),
        seed_metadata={"agent_name": "main"},
    )

    assert identity.created is False
    assert identity.session is existing
    assert manager.current_session is existing
    assert existing.snapshot.continuation.cwd == str(workspace)
    assert existing.snapshot.continuation.lineage.acp_session_id == "acp-1"
    assert existing.patch_calls == 1
