"""Session save-path identity resolution helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from fast_agent.session.session_manager import Session, SessionManager
    from fast_agent.session.snapshot import SessionSnapshot

type SessionStoreScope = Literal["workspace", "app"]


def normalize_session_store_scope(raw_scope: object) -> SessionStoreScope:
    """Return a supported session store scope, defaulting invalid values to workspace."""
    if raw_scope == "app":
        return "app"
    return "workspace"


@dataclass(slots=True)
class SessionSaveContext:
    """Runtime inputs that determine where and how a save should land."""

    acp_session_id: str | None
    session_cwd: Path | None
    session_store_scope: SessionStoreScope
    session_store_cwd: Path | None


@dataclass(slots=True)
class SessionSaveIdentity:
    """Resolved session target for a save operation."""

    manager: SessionManager
    session: Session
    created: bool
    acp_session_id: str | None
    session_cwd: Path | None
    session_store_scope: SessionStoreScope
    session_store_cwd: Path | None


def resolve_session_for_save(
    *,
    current_session: Session | None,
    get_manager: Callable[[Path | None], SessionManager],
    context: SessionSaveContext,
    seed_metadata: Mapping[str, object] | None,
) -> SessionSaveIdentity:
    """Resolve the authoritative leased session target for a save-path operation."""
    from fast_agent.session.session_manager import HandleState

    manager = get_manager(_manager_cwd_for_save(context))
    candidate = current_session if current_session is not None else manager.current_session
    if (
        candidate is not None
        and candidate.manager is manager
        and candidate.state is HandleState.OPEN
    ):
        session: Session | None = candidate
    else:
        session = None
    created = False
    create_metadata = _seed_save_metadata(seed_metadata, context)

    acp_session_id = context.acp_session_id
    if acp_session_id:
        if session is None or session.session_id != acp_session_id:
            should_activate = not (manager.retain_multiple and manager.current_session is not None)
            session, created = manager.acquire_session_for_id(
                acp_session_id,
                metadata=create_metadata or None,
                activate=should_activate,
            )
    elif session is None:
        session = manager.create_session(metadata=create_metadata or None)
        created = True

    if session is None:
        raise RuntimeError("Session resolution failed to produce a current session")

    _stamp_identity_metadata(session, context)
    return SessionSaveIdentity(
        manager=manager,
        session=session,
        created=created,
        acp_session_id=context.acp_session_id,
        session_cwd=context.session_cwd,
        session_store_scope=context.session_store_scope,
        session_store_cwd=context.session_store_cwd,
    )


def _manager_cwd_for_save(context: SessionSaveContext) -> Path | None:
    if context.session_store_scope == "app":
        return None
    if context.session_store_cwd is not None:
        return context.session_store_cwd
    return context.session_cwd


def _seed_save_metadata(
    seed_metadata: Mapping[str, object] | None,
    context: SessionSaveContext,
) -> dict[str, object]:
    metadata = dict(seed_metadata or {})
    if context.session_cwd is not None:
        metadata["cwd"] = str(context.session_cwd)
    return metadata


def _stamp_identity_metadata(session: Session, context: SessionSaveContext) -> None:
    snapshot = session.snapshot
    acp_session_id = context.acp_session_id
    session_cwd_value = str(context.session_cwd) if context.session_cwd is not None else None

    needs_acp = (
        acp_session_id is not None
        and snapshot.continuation.lineage.acp_session_id != acp_session_id
    )
    needs_cwd = session_cwd_value is not None and snapshot.continuation.cwd != session_cwd_value
    if not needs_acp and not needs_cwd:
        return

    def _patch(snap: SessionSnapshot) -> None:
        if acp_session_id is not None:
            snap.continuation.lineage.acp_session_id = acp_session_id
        if session_cwd_value is not None:
            snap.continuation.cwd = session_cwd_value

    session.patch_snapshot(_patch)
