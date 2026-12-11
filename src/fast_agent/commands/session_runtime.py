"""Explicit session command runtime adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from fast_agent.commands.session_summaries import SessionListSummary
    from fast_agent.config import Settings
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session import (
        ResumeSessionAgentsResult,
        Session,
        SessionDeleteResult,
        SessionManager,
        SessionSnapshot,
        StoredSession,
    )
    from fast_agent.session.identity import SessionStoreScope


@dataclass(slots=True)
class SessionManagerCommandRuntime:
    """Session command runtime backed by one explicit SessionManager store."""

    explicit_manager: SessionManager | None = None
    session_cwd: Path | None = None
    session_store_scope: SessionStoreScope = "workspace"
    session_store_cwd: Path | None = None
    settings: Settings | None = None
    _resolved_manager: SessionManager | None = field(default=None, init=False)

    def resolve_manager(self) -> SessionManager:
        if self.explicit_manager is not None:
            return self.explicit_manager
        if self._resolved_manager is not None:
            return self._resolved_manager
        if self.settings is not None:
            from fast_agent.session import SessionManager

            self._resolved_manager = SessionManager(
                cwd=self._manager_cwd(),
                home_override=self.settings.home,
            )
            return self._resolved_manager

        from fast_agent.session import get_session_manager

        return get_session_manager(cwd=self._manager_cwd())

    def current_session_id(self) -> str | None:
        current_session = self.resolve_manager().current_session
        return current_session.session_id if current_session is not None else None

    def active_session_id(self, *, fallback_session_id: str | None = None) -> str | None:
        manager = self.resolve_manager()
        current_session = manager.current_session
        current_session_id = current_session.session_id if current_session is not None else None
        if fallback_session_id is None or current_session_id == fallback_session_id:
            return current_session_id

        owned = manager.get_owned_session(fallback_session_id)
        if owned is not None:
            return owned.session_id
        stored = manager.read_session(fallback_session_id)
        return stored.session_id if stored is not None else None

    def build_list_summary(
        self,
        *,
        show_help: bool = False,
        current_session_id: str | None = None,
    ) -> SessionListSummary:
        from fast_agent.commands.session_summaries import build_session_list_summary

        return build_session_list_summary(
            manager=self.resolve_manager(),
            show_help=show_help,
            current_session_id=current_session_id,
        )

    def create_session(
        self,
        *,
        session_name: str | None,
        session_id: str | None = None,
        replace_existing: bool = False,
        metadata: dict[str, str] | None = None,
    ) -> Session:
        manager = self.resolve_manager()
        if session_id is None:
            return manager.create_session(session_name)

        if replace_existing:
            from fast_agent.session import SessionBusyError

            get_owned = getattr(manager, "get_owned_session", None)
            owned = get_owned(session_id) if callable(get_owned) else None
            if owned is not None:
                deleted = manager.delete_owned_session(owned, only_if_empty=False)
                if not deleted:
                    owner = owned._lease.owner if owned._lease is not None else None
                    raise SessionBusyError(session_id, owner)
            else:
                delete_result_fn = getattr(manager, "delete_session_result", None)
                if callable(delete_result_fn):
                    delete_result = manager.delete_session_result(session_id)
                    if delete_result.status == "busy":
                        raise SessionBusyError(session_id, delete_result.owner)
                    if delete_result.status in ("error", "invalid"):
                        raise OSError(
                            f"Failed to replace session '{session_id}' ({delete_result.status})."
                        )
                else:
                    manager.delete_session(session_id)
        if hasattr(manager, "retain_multiple"):
            activate = not manager.retain_multiple or manager.current_session is None
            return manager.create_session_with_id(session_id, metadata=metadata, activate=activate)
        return manager.create_session_with_id(session_id, metadata=metadata)

    def list_sessions(self) -> list[StoredSession]:
        return self.resolve_manager().list_sessions()

    def delete_session(self, session_id: str) -> bool:
        return self.resolve_manager().delete_session(session_id)

    def delete_session_result(self, session_id: str) -> SessionDeleteResult:
        return self.resolve_manager().delete_session_result(session_id)

    def resolve_session_name(self, name: str | None) -> str | None:
        return self.resolve_manager().resolve_session_name(name)

    def read_session(self, session_id: str) -> StoredSession | None:
        return self.resolve_manager().read_session(session_id)

    async def resume_agents(
        self,
        agents: Mapping[str, AgentProtocol],
        session_id: str | None,
        *,
        fallback_agent_name: str | None,
    ) -> ResumeSessionAgentsResult | None:
        return await self.resolve_manager().resume_session_agents_async(
            agents,
            session_id,
            fallback_agent_name=fallback_agent_name,
        )

    def title_session(
        self,
        title: str,
        *,
        session_id: str | None = None,
    ) -> Session | StoredSession | None:
        manager = self.resolve_manager()
        if session_id:
            owned = manager.get_owned_session(session_id)
            if owned is not None:
                owned.set_title(title)
                return owned

            stored = manager.read_session(session_id)
            if stored is not None:
                from datetime import UTC, datetime

                from fast_agent.utils.text import strip_to_none

                normalized = strip_to_none(title)

                def _apply_title(snap: SessionSnapshot) -> None:
                    snap.metadata.title = normalized
                    snap.last_activity = datetime.now(UTC)

                updated = manager.patch_unowned(stored.session_id, _apply_title)
                if updated is None:
                    return None
                return manager.read_session(stored.session_id)

            activate = not manager.retain_multiple or manager.current_session is None
            session, _created = manager.acquire_session_for_id(
                session_id,
                activate=activate,
            )
            session.set_title(title)
            return session

        session = manager.current_session
        if session is None:
            session = manager.create_session()
        session.set_title(title)
        return session

    def fork_current_session(self, *, title: str | None = None) -> Session | None:
        return self.resolve_manager().fork_current_session(title=title)

    def _manager_cwd(self) -> Path | None:
        if self.session_store_scope == "app":
            return None
        if self.session_store_cwd is not None:
            return self.session_store_cwd
        return self.session_cwd


__all__ = ["SessionManagerCommandRuntime"]
