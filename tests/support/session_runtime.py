from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fast_agent.commands.session_summaries import SessionListSummary
from fast_agent.session.snapshot import (
    SessionMetadataSnapshot,
    SessionSnapshot,
    StoredSession,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


@dataclass
class StubSession:
    name: str
    metadata: dict[str, Any] = field(default_factory=dict)
    history_files: list[str] = field(default_factory=list)
    directory: Path = field(default_factory=lambda: Path("/tmp/stub-session"))

    def __post_init__(self) -> None:
        now = datetime.now(timezone.utc)
        meta = dict(self.metadata)
        title = meta.pop("title", None)
        label = meta.pop("label", None)
        first_user_preview = meta.pop("first_user_preview", None)
        last_user_prompt = meta.pop("last_user_prompt", None)
        pinned = bool(meta.pop("pinned", False))
        self.snapshot = SessionSnapshot(
            session_id=self.name,
            created_at=now,
            last_activity=now,
            metadata=SessionMetadataSnapshot(
                title=title if isinstance(title, str) else None,
                label=label if isinstance(label, str) else None,
                first_user_preview=(
                    first_user_preview if isinstance(first_user_preview, str) else None
                ),
                last_user_prompt=(last_user_prompt if isinstance(last_user_prompt, str) else None),
                pinned=pinned,
                extras=meta,
            ),
        )

    @property
    def session_id(self) -> str:
        return self.snapshot.session_id

    def set_title(self, title: str) -> None:
        self.snapshot.metadata.title = title
        self.metadata["title"] = title

    def set_pinned(self, pinned: bool = True) -> None:
        self.snapshot.metadata.pinned = pinned
        self.metadata["pinned"] = pinned

    def patch_snapshot(self, fn: Callable[[SessionSnapshot], None]) -> SessionSnapshot:
        fn(self.snapshot)
        return self.snapshot

    def to_stored_session(self) -> StoredSession:
        return StoredSession(directory=self.directory, snapshot=self.snapshot.model_copy(deep=True))


@dataclass
class StubSessionRuntime:
    manager: Any | None = None
    current_session: StubSession | None = None
    sessions: dict[str, StubSession] = field(default_factory=dict)
    created: list[str | None] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    resumed: Any | None = None
    list_summary: SessionListSummary | None = None
    forked_title: str | None = None

    def resolve_manager(self) -> Any:
        if self.manager is None:
            raise AssertionError("resolve_manager was not expected")
        return self.manager

    def current_session_id(self) -> str | None:
        return self.current_session.session_id if self.current_session is not None else None

    def active_session_id(self, *, fallback_session_id: str | None = None) -> str | None:
        return self.current_session_id() or fallback_session_id

    def build_list_summary(
        self,
        *,
        show_help: bool = False,
        current_session_id: str | None = None,
    ) -> SessionListSummary:
        if self.list_summary is not None:
            return self.list_summary
        del show_help, current_session_id
        return SessionListSummary(
            entries=[],
            usage="",
            entry_summaries=[],
        )

    def create_session(
        self,
        *,
        session_name: str | None,
        session_id: str | None = None,
        replace_existing: bool = False,
        metadata: dict[str, str] | None = None,
    ) -> Any:
        if session_id is not None and replace_existing:
            self.sessions.pop(session_id, None)
        name = session_id or session_name or f"session-{len(self.created) + 1}"
        session = StubSession(name=name, metadata=dict(metadata or {}))
        self.created.append(session_name)
        self.sessions[name] = session
        self.current_session = session
        return session

    def list_sessions(self) -> list[StoredSession]:
        return [session.to_stored_session() for session in self.sessions.values()]

    def delete_session(self, session_id: str) -> bool:
        self.deleted.append(session_id)
        return self.sessions.pop(session_id, None) is not None

    def delete_session_result(self, session_id: str) -> Any:
        from fast_agent.session import SessionDeleteResult

        deleted = self.delete_session(session_id)
        return SessionDeleteResult(session_id, "deleted" if deleted else "not_found")

    def resolve_session_name(self, name: str | None) -> str | None:
        return name or self.current_session_id()

    def get_owned_session(self, session_id: str) -> StubSession | None:
        return self.sessions.get(session_id)

    def read_session(self, session_id: str) -> StoredSession | None:
        session = self.sessions.get(session_id)
        return session.to_stored_session() if session is not None else None

    def patch_unowned(
        self,
        session_id: str,
        fn: Callable[[SessionSnapshot], None],
    ) -> SessionSnapshot:
        session = self.sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)
        return session.patch_snapshot(fn)

    async def resume_agents(
        self,
        agents: "Mapping[str, Any]",
        session_id: str | None,
        *,
        fallback_agent_name: str | None,
    ) -> Any:
        del agents, session_id, fallback_agent_name
        return self.resumed

    def title_session(self, title: str, *, session_id: str | None = None) -> Any | None:
        session = self.current_session
        if session_id is not None:
            session = self.sessions.get(session_id) or self.create_session(
                session_name=None,
                session_id=session_id,
            )
        elif session is None:
            session = self.create_session(session_name=None)
        session.set_title(title)
        return session

    def fork_current_session(self, *, title: str | None = None) -> Any | None:
        self.forked_title = title
        return self.create_session(session_name=title)
