from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, Protocol, cast

from acp.exceptions import RequestError
from acp.schema import (
    AcpMcpServer,
    AgentMessageChunk,
    HttpMcpServer,
    ListSessionsResponse,
    LoadSessionResponse,
    McpServerStdio,
    ResumeSessionResponse,
    SessionInfoUpdate,
    SessionModeState,
    SseMcpServer,
    UserMessageChunk,
)
from acp.schema import (
    SessionInfo as AcpSessionInfo,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fast_agent.acp.server.live_session_registry import ACPLiveSessionRegistry
    from fast_agent.acp.server.models import ACPSessionState, SessionStateInitialization
    from fast_agent.session.identity import SessionStoreScope
    from fast_agent.session.session_manager import SessionManager
    from fast_agent.types import PromptMessageExtended

from fast_agent.acp.content_conversion import convert_mcp_content_to_acp
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.background_wake import is_mcp_wake_message
from fast_agent.mcp.message_roles import is_message_role
from fast_agent.ptc.context_blocks import user_authored_content
from fast_agent.session import (
    Session,
    SessionBusyError,
    SessionHydrationResult,
    SessionHydrator,
    SessionManager,
    SessionSnapshot,
    StoredSession,
    extract_session_title,
    get_session_history_window,
)
from fast_agent.utils.numeric import nonnegative_int_or_none
from fast_agent.utils.text import strip_str_to_none

logger = get_logger(__name__)


class SessionStoreHost(Protocol):
    _connection: Any
    _session_lock: Any
    _live_sessions: ACPLiveSessionRegistry

    def _resolve_request_cwd(
        self,
        *,
        cwd: str | None,
        request_name: str,
        required: bool,
    ) -> str | None: ...

    async def _initialize_session_state(
        self,
        session_id: str,
        *,
        cwd: str,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio],
    ) -> SessionStateInitialization: ...

    async def _rollback_session_initialization(self, session_id: str) -> None: ...

    def _resolve_session_fallback_agent_name(self, instance: Any) -> str | None: ...

    def _get_session_manager(self, *, cwd: Path | None = None) -> SessionManager: ...


class ACPServerSessionStore:
    def __init__(self, host: SessionStoreHost) -> None:
        self._host = host

    @staticmethod
    def extract_session_title(target: object) -> str | None:
        if isinstance(target, (Session, StoredSession, SessionSnapshot)):
            return extract_session_title(target)
        if isinstance(target, Mapping):
            return extract_session_title(cast("Mapping[str, object]", target))
        return None

    @staticmethod
    def extract_session_cwd(target: object) -> str | None:
        snapshot: SessionSnapshot | None = None
        if isinstance(target, (Session, StoredSession)):
            snapshot = target.snapshot
        elif isinstance(target, SessionSnapshot):
            snapshot = target
        if snapshot is not None:
            return strip_str_to_none(snapshot.continuation.cwd) or strip_str_to_none(
                snapshot.metadata.extras.get("cwd")
            )
        if isinstance(target, Mapping):
            cwd = cast("Mapping[str, object]", target).get("cwd")
            return strip_str_to_none(cwd)
        return None

    @staticmethod
    def legacy_session_cwd(manager: Any) -> str:
        workspace_dir = getattr(manager, "workspace_dir", None)
        if isinstance(workspace_dir, Path):
            return str(workspace_dir.resolve())
        normalized_workspace_dir = strip_str_to_none(workspace_dir)
        if normalized_workspace_dir is not None:
            return str(Path(normalized_workspace_dir).expanduser().resolve())
        return str(Path(manager.base_dir).resolve().parent.parent)

    def session_manager_entries(self, cwd: str | None) -> list[tuple[SessionManager, str]]:
        if cwd is None:
            manager = self._host._get_session_manager()
            return [(manager, self.legacy_session_cwd(manager))]

        request_manager = self._host._get_session_manager(cwd=Path(cwd))
        entries = [(request_manager, self.legacy_session_cwd(request_manager))]
        app_manager = self._host._get_session_manager()
        if Path(app_manager.base_dir).resolve() != Path(request_manager.base_dir).resolve():
            entries.append((app_manager, self.legacy_session_cwd(app_manager)))
        return entries

    def session_manager_for_state(self, session_state: ACPSessionState) -> SessionManager:
        if session_state.session_manager is not None:
            return session_state.session_manager
        if session_state.session_store_scope == "app":
            return self._host._get_session_manager()

        session_cwd = session_state.session_store_cwd or session_state.session_cwd
        if session_cwd:
            return self._host._get_session_manager(cwd=Path(session_cwd))
        return self._host._get_session_manager()

    def load_persisted_session_for_state(self, session_state: ACPSessionState) -> Session | None:
        manager = self.session_manager_for_state(session_state)
        session_state.attach_session_manager(manager)
        if isinstance(manager, SessionManager):
            loaded_session = manager.load_session(
                session_state.session_id,
                activate=not manager.retain_multiple,
            )
        else:
            loaded_session = manager.load_session(session_state.session_id)
        if loaded_session is None:
            return None
        return loaded_session

    async def hydrate_session_state(
        self,
        session_state: ACPSessionState,
        session: Session,
        *,
        session_modes: SessionModeState | None = None,
        send_history_updates: bool,
    ) -> SessionModeState | None:
        fallback_agent_name = self._host._resolve_session_fallback_agent_name(
            session_state.instance
        )
        hydration = SessionHydrator().hydrate_session(
            session=session,
            agents=session_state.instance.agents,
            fallback_agent_name=fallback_agent_name,
        )
        result = await hydration if inspect.isawaitable(hydration) else hydration
        self._log_hydration_result(session_state, result)
        self._restore_resolved_instructions(session_state, result)
        current_agent = result.active_agent
        if current_agent:
            session_state.set_current_agent(current_agent)
        next_modes = self._session_modes_with_current_agent(
            session_state,
            session_modes,
            current_agent,
        )

        if send_history_updates:
            await self.send_session_history_updates(
                session_state,
                session,
                current_agent,
            )

        logger.info(
            "ACP session hydrated",
            name="acp_session_hydrated",
            session_id=session_state.session_id,
            loaded_agents=sorted(result.loaded_agents.keys()),
        )
        return next_modes

    def _log_hydration_result(
        self, session_state: ACPSessionState, result: SessionHydrationResult
    ) -> None:
        for warning in result.warnings:
            logger.warning(
                warning.message,
                name="acp_session_hydration_warning",
                session_id=session_state.session_id,
                code=warning.code,
                agent_name=warning.agent_name,
                ref=warning.ref,
            )
        for usage_notice in result.usage_notices:
            logger.warning(
                usage_notice,
                name="acp_session_usage_unavailable",
                session_id=session_state.session_id,
            )

    def _restore_resolved_instructions(
        self, session_state: ACPSessionState, result: SessionHydrationResult
    ) -> None:
        for agent_name, resolved_prompt in result.restored_prompts.items():
            session_state.resolved_instructions[agent_name] = resolved_prompt
        if session_state.acp_context:
            session_state.acp_context.set_resolved_instructions(session_state.resolved_instructions)

    @staticmethod
    def _session_modes_with_current_agent(
        session_state: ACPSessionState,
        session_modes: SessionModeState | None,
        current_agent: str | None,
    ) -> SessionModeState | None:
        if not current_agent or session_modes is None:
            return session_modes
        if current_agent == session_modes.current_mode_id:
            return session_modes

        next_modes = SessionModeState(
            available_modes=session_modes.available_modes,
            current_mode_id=current_agent,
        )
        if session_state.acp_context:
            session_state.acp_context.set_available_modes(next_modes.available_modes)
        return next_modes

    async def hydrate_session_state_from_persisted_session(
        self,
        session_state: ACPSessionState,
    ) -> bool:
        persisted_session = self.load_persisted_session_for_state(session_state)
        if persisted_session is None:
            return False
        await self.hydrate_session_state(
            session_state,
            persisted_session,
            send_history_updates=False,
        )
        return True

    def build_history_updates(
        self,
        history: Sequence[PromptMessageExtended],
    ) -> list[UserMessageChunk | AgentMessageChunk]:
        updates: list[UserMessageChunk | AgentMessageChunk] = []
        update_builders = {
            "user": UserMessageChunk,
            "assistant": AgentMessageChunk,
        }
        for message in history:
            role_value = str(message.role)
            if not is_message_role(role_value):
                continue
            update_builder = update_builders[role_value]

            blocks = user_authored_content(message.content, as_typed=role_value == "user")
            if not blocks and role_value == "user" and is_mcp_wake_message(message):
                blocks = list(message.content)
            for content in blocks:
                acp_block = convert_mcp_content_to_acp(content)
                if acp_block is None:
                    continue
                updates.append(update_builder(content=acp_block))

        return updates

    async def send_session_history_updates(
        self,
        session_state: ACPSessionState,
        session: Session,
        agent_name: str | None,
    ) -> None:
        if not self._host._connection:
            return

        try:
            title = self.extract_session_title(session)
            info_payload: dict[str, Any] = {
                "session_update": "session_info_update",
                "updated_at": session.snapshot.last_activity.isoformat(),
            }
            if title is not None:
                info_payload["title"] = title
            info_update = SessionInfoUpdate(**info_payload)
            await self._host._connection.session_update(
                session_id=session_state.session_id,
                update=info_update,
            )

            if not agent_name:
                return
            agent = session_state.instance.agents.get(agent_name)
            if not agent:
                return

            history = list(agent.message_history)
            if not history:
                return

            updates = self.build_history_updates(history)
            for update in updates:
                await self._host._connection.session_update(
                    session_id=session_state.session_id,
                    update=update,
                )

            logger.info(
                "Sent session history updates",
                name="acp_session_history_sent",
                session_id=session_state.session_id,
                message_count=len(history),
                update_count=len(updates),
            )
        except Exception as exc:
            logger.error(
                f"Error sending session history updates: {exc}",
                name="acp_session_history_error",
                session_id=session_state.session_id,
                exc_info=True,
            )

    async def list_sessions(
        self,
        cursor: str | None = None,
        cwd: str | None = None,
        **kwargs: Any,
    ) -> ListSessionsResponse:
        _ = kwargs
        filter_cwd = self._host._resolve_request_cwd(
            cwd=cwd,
            request_name="session/list",
            required=False,
        )
        session_entries = self.session_manager_entries(filter_cwd)

        sessions_by_id: dict[str, tuple[StoredSession, str]] = {}
        for manager, legacy_cwd in session_entries:
            listed_sessions = (
                manager.list_sessions(include_empty=False)
                if isinstance(manager, SessionManager)
                else manager.list_sessions()
            )
            for stored in listed_sessions:
                session_cwd = self.extract_session_cwd(stored) or legacy_cwd
                if filter_cwd is not None and session_cwd != filter_cwd:
                    continue

                existing_entry = sessions_by_id.get(stored.session_id)
                if existing_entry is None:
                    sessions_by_id[stored.session_id] = (stored, session_cwd)

        sessions = sorted(
            sessions_by_id.values(),
            key=lambda item: item[0].snapshot.last_activity,
            reverse=True,
        )

        start_index = 0
        if cursor:
            start_index = self._decode_session_list_cursor(cursor)

        limit = get_session_history_window()
        if limit > 0:
            page = sessions[start_index : start_index + limit]
            next_cursor = (
                self._encode_session_list_cursor(start_index + limit)
                if start_index + limit < len(sessions)
                else None
            )
        else:
            page = sessions[start_index:]
            next_cursor = None

        acp_sessions = []
        for stored, session_cwd in page:
            title = self.extract_session_title(stored)
            acp_sessions.append(
                AcpSessionInfo(
                    session_id=stored.session_id,
                    cwd=str(session_cwd),
                    title=title,
                    updated_at=stored.snapshot.last_activity.isoformat(),
                )
            )

        return ListSessionsResponse(sessions=acp_sessions, next_cursor=next_cursor)

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio]
        | None = None,
        **kwargs: Any,
    ) -> LoadSessionResponse | None:
        _ = kwargs
        request_cwd = cast(
            "str",
            self._host._resolve_request_cwd(
                cwd=cwd,
                request_name="session/load",
                required=True,
            ),
        )
        logger.info(
            "ACP load session request",
            name="acp_load_session",
            session_id=session_id,
            cwd=request_cwd,
            mcp_server_count=len(mcp_servers or []),
        )
        persisted_session = None
        persisted_manager = None
        manager_store_scope: SessionStoreScope = "workspace"
        manager_store_cwd: str | None = request_cwd
        for index, (candidate_manager, _legacy_cwd) in enumerate(
            self.session_manager_entries(request_cwd)
        ):
            # ACP session/load follows the protocol sessionId contract and does not
            # resolve display aliases or local shorthand identifiers.
            candidate_session = candidate_manager.read_session(session_id)
            if candidate_session is None:
                continue
            persisted_cwd = self.extract_session_cwd(candidate_session)
            if persisted_cwd and str(Path(persisted_cwd).expanduser().resolve()) != request_cwd:
                logger.warning(
                    "ACP load session cwd mismatch",
                    name="acp_load_session_cwd_mismatch",
                    session_id=session_id,
                    requested_cwd=request_cwd,
                    persisted_cwd=persisted_cwd,
                )
                continue
            persisted_session = candidate_session
            persisted_manager = candidate_manager
            manager_store_scope = "workspace" if index == 0 else "app"
            manager_store_cwd = request_cwd if manager_store_scope == "workspace" else None
            break
        if persisted_session is None or persisted_manager is None:
            self._raise_session_not_found(session_id=session_id, request_cwd=request_cwd)
        owned_before_load = (
            persisted_manager.owns_session(session_id)
            if isinstance(persisted_manager, SessionManager)
            else False
        )
        try:
            if isinstance(persisted_manager, SessionManager):
                loaded_session = persisted_manager.load_session(
                    session_id,
                    activate=not persisted_manager.retain_multiple,
                )
            else:
                loaded_session = persisted_manager.load_session(session_id)
        except SessionBusyError as exc:
            self._raise_session_busy(exc)
        if loaded_session is None:
            self._raise_session_not_found(session_id=session_id, request_cwd=request_cwd)
        persisted_session = loaded_session

        state_created = False
        try:
            initialization = await self._host._initialize_session_state(
                session_id,
                cwd=request_cwd,
                mcp_servers=mcp_servers or [],
            )
            session_state = initialization.session_state
            session_modes = initialization.session_modes
            state_created = initialization.created
            session_state.session_store_scope = manager_store_scope
            session_state.session_store_cwd = manager_store_cwd
            session_state.persisted_session = persisted_session
            session_state.attach_session_manager(persisted_manager)
            if session_state.acp_context:
                session_state.acp_context.set_session_store(
                    manager_store_scope,
                    manager_store_cwd,
                )

            hydrated_modes = await self.hydrate_session_state(
                session_state,
                persisted_session,
                session_modes=session_modes,
                send_history_updates=self._host._connection is not None,
            )
            if hydrated_modes is not None:
                session_modes = hydrated_modes
        except BaseException:
            if state_created:
                await self._host._rollback_session_initialization(session_id)
            if not owned_before_load and isinstance(persisted_manager, SessionManager):
                persisted_manager.release_session(session_id)
            raise

        logger.info(
            "ACP session loaded",
            name="acp_session_loaded",
            session_id=session_id,
        )

        return LoadSessionResponse(modes=session_modes)

    async def resume_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio]
        | None = None,
        **kwargs: Any,
    ) -> ResumeSessionResponse:
        """Alias for session/load to support unstable session/resume."""
        _ = kwargs
        request_cwd = cast(
            "str",
            self._host._resolve_request_cwd(
                cwd=cwd,
                request_name="session/resume",
                required=True,
            ),
        )
        response = await self.load_session(
            cwd=request_cwd,
            mcp_servers=mcp_servers or [],
            session_id=session_id,
        )
        if response is None:
            self._raise_session_not_found(session_id=session_id, request_cwd=request_cwd)
        return ResumeSessionResponse(modes=response.modes, config_options=response.config_options)

    @staticmethod
    def _encode_session_list_cursor(offset: int) -> str:
        import base64
        import json

        payload = json.dumps(
            {"version": 1, "offset": offset},
            separators=(",", ":"),
        ).encode("utf-8")
        return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")

    @staticmethod
    def _decode_session_list_cursor(cursor: str) -> int:
        import base64
        import json

        padding = "=" * (-len(cursor) % 4)
        try:
            payload = json.loads(
                base64.urlsafe_b64decode(f"{cursor}{padding}".encode("ascii")).decode("utf-8")
            )
        except Exception as exc:
            raise RequestError.invalid_params(
                {
                    "cursor": cursor,
                    "reason": "Invalid session list cursor",
                }
            ) from exc

        offset = payload.get("offset") if isinstance(payload, dict) else None
        version = payload.get("version") if isinstance(payload, dict) else None
        parsed_offset = nonnegative_int_or_none(offset)
        if parsed_offset is None or version != 1:
            raise RequestError.invalid_params(
                {
                    "cursor": cursor,
                    "reason": "Invalid session list cursor",
                }
            )
        return parsed_offset

    @staticmethod
    def _raise_session_not_found(*, session_id: str, request_cwd: str) -> NoReturn:
        logger.error(
            "Session not found for load_session",
            name="acp_load_session_not_found",
            session_id=session_id,
        )
        raise RequestError(
            -32002,
            f"Session not found: {session_id}",
            {
                "uri": session_id,
                "reason": "Session not found",
                "details": (f"Session {session_id} could not be resolved from {request_cwd}"),
            },
        )

    @staticmethod
    def _raise_session_busy(error: SessionBusyError) -> NoReturn:
        owner = error.owner
        raise RequestError(
            -32003,
            f"Session is active: {error.session_id}",
            {
                "sessionId": error.session_id,
                "reason": "Session is active",
                "details": str(error),
                "owner": (
                    {
                        "host": owner.host,
                        "pid": owner.pid,
                        "startedAt": owner.started_at,
                        "acquiredAt": owner.acquired_at,
                        "surface": owner.surface,
                    }
                    if owner is not None
                    else None
                ),
            },
        )
