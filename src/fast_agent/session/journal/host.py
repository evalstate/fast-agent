"""One explicit v9 store and trusted workspace. Never consult the v8 manager."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import catalog, local, wire
from .projection import Conflict

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from .records import Cursor
    from .runtime import LocalSession


@dataclass(frozen=True, slots=True)
class JournalHost:
    home: Path
    workspace: Path
    model: str
    packed: bool = False  # Creation only; never override an existing session’s format.

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("expected an explicit journal model")
        object.__setattr__(self, "home", self.home.expanduser().resolve())
        object.__setattr__(self, "workspace", self.workspace.expanduser().resolve(strict=True))
        if not self.workspace.is_dir():
            raise NotADirectoryError("expected a workspace directory")

    def list_sessions(self) -> local.SessionIndex:
        return catalog.list_sessions(self.home, workspace=self.workspace)

    def _resolve(self, session_id: str) -> str:
        return catalog.resolve(self.home, session_id, workspace=self.workspace)

    def _target(
        self, snapshot: local.Snapshot, expected_instance: str | None = None
    ) -> catalog.Pinned:
        if snapshot.manifest.workspace != wire.workspace_id(self.workspace):
            raise Conflict("session not registered for this workspace")
        if expected_instance is not None and snapshot.manifest.instance != expected_instance:
            raise Conflict("session instance changed")
        if snapshot.view.profile is not None:
            raise Conflict("use normal --resume for an application session")
        return catalog.pin(snapshot)

    def read(self, session_id: str) -> catalog.Pinned:
        return self._target(local.read_session(self.home, self._resolve(session_id)))

    @asynccontextmanager
    async def session(
        self,
        session_id: str | None = None,
        *,
        name: str = "agent",
        expected_instance: str | None = None,
        expected_cursor: Cursor | None = None,
        _config_home: Path | None = None,
    ) -> AsyncGenerator[LocalSession]:
        from .agent import dedicated_agent
        from .runtime import LocalSession

        # A linked child has a private store but inherits the launcher's
        # trusted configuration root; never discover settings in session data.
        config_home = _config_home or self.home

        def attach(agent_name: str):
            return dedicated_agent(
                agent_name, model=self.model, workspace=self.workspace, home=config_home
            )

        if session_id is None:
            if expected_instance is not None or expected_cursor is not None:
                raise Conflict("expected a session to resume")
            async with (
                attach(name) as agent,
                LocalSession.create(
                    self.home, agent, workspace=self.workspace, packed=self.packed
                ) as live,
            ):
                yield live
            return

        def factory(snapshot: local.Snapshot):
            target = self._target(snapshot, expected_instance)
            if expected_cursor is not None and target.cursor != expected_cursor:
                raise Conflict("stale resume target")
            return attach(target.name)

        sid = await asyncio.to_thread(self._resolve, session_id)
        async with LocalSession.open(self.home, sid, factory, workspace=self.workspace) as live:
            yield live

    async def fork(self, session_id: str, *, expected_instance: str | None = None) -> str:
        from .copy import fork

        target = await asyncio.to_thread(self.read, session_id)
        if expected_instance is not None and target.cursor.instance != expected_instance:
            raise Conflict("session instance changed")
        return await fork(target, self.home, workspace=self.workspace, packed=self.packed)
