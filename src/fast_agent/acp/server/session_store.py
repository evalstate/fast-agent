from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn, Protocol, cast

from acp.exceptions import RequestError
from acp.schema import (
    AcpMcpServer,
    AgentMessageChunk,
    ContentToolCallContent,
    HttpMcpServer,
    ListSessionsResponse,
    LoadSessionResponse,
    McpServerStdio,
    ResumeSessionResponse,
    SessionInfoUpdate,
    SessionModeState,
    SseMcpServer,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    UserMessageChunk,
)
from acp.schema import (
    SessionInfo as AcpSessionInfo,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterable, Sequence

    from mcp_types import ContentBlock

    from fast_agent.acp.server.live_session_registry import ACPLiveSessionRegistry
    from fast_agent.acp.server.models import ACPSessionState, SessionStateInitialization
    from fast_agent.acp.types import ACPContentBlock
    from fast_agent.session.identity import SessionStoreScope
    from fast_agent.session.session_manager import SessionManager
    from fast_agent.types import PromptMessageExtended

from fast_agent.acp.content_conversion import convert_mcp_content_to_acp, user_visible_mcp_content
from fast_agent.acp.server.mcp_server_conversion import convert_acp_mcp_server_configs
from fast_agent.acp.session_address import request_id, storage_id, uses_journal, wire_id
from fast_agent.acp.tool_kind_inference import infer_tool_kind
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.background_wake import (
    EVENT_MESSAGE_PREAMBLE,
    TASK_MESSAGE_PREAMBLE,
    is_mcp_wake_message,
)
from fast_agent.mcp.message_roles import is_message_role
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
from fast_agent.session.journal.sandbox import SandboxPolicyError
from fast_agent.utils.numeric import nonnegative_int_or_none
from fast_agent.utils.text import strip_str_to_none

logger = get_logger(__name__)

# Application-defined error, outside JSON-RPC and ACP reserved ranges.
SESSION_BUSY_ERROR_CODE = -31900

type HistoryUpdate = UserMessageChunk | AgentMessageChunk | ToolCallStart | ToolCallProgress


def _visible_history_content(
    blocks: Iterable[ContentBlock], *, as_typed: bool = False
) -> Iterable[ACPContentBlock]:
    for block in user_visible_mcp_content(blocks, as_typed=as_typed):
        if converted := convert_mcp_content_to_acp(block):
            yield converted


class SessionStoreHost(Protocol):
    _connection: Any
    _session_lock: Any
    _live_sessions: ACPLiveSessionRegistry
    _session_managers: dict[tuple[str, str], SessionManager]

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

            def key(manager: SessionManager) -> tuple[Path, Path | None]:
                # v9 homes can be shared by multiple disjoint workspaces.
                return Path(manager.base_dir).resolve(), (
                    manager.workspace_dir if uses_journal(manager) else None
                )

            app_manager = self._host._get_session_manager()
            seen_dirs = {key(app_manager)}
            entries = []
            # Managers are only created for the app store and explicit workspace
            # requests on this connection. Never search for other stores.
            for manager in self._host._session_managers.values():
                store = key(manager)
                if store not in seen_dirs:
                    entries.append((manager, self.legacy_session_cwd(manager)))
                    seen_dirs.add(store)
            entries.append((app_manager, self.legacy_session_cwd(app_manager)))
            return entries

        request_manager = self._host._get_session_manager(cwd=Path(cwd))
        entries = [(request_manager, self.legacy_session_cwd(request_manager))]
        if uses_journal(request_manager):
            return entries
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

    async def hydrate_session_state(
        self,
        session_state: ACPSessionState,
        session: Session,
        *,
        session_modes: SessionModeState | None = None,
        send_history_updates: bool,
        require_history: Literal["active", "all"],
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
        current_agent = result.active_agent
        if any(
            (require_history == "all" or warning.agent_name == current_agent)
            and warning.code in {"missing-history-file", "history-load-failed"}
            for warning in result.warnings
        ):
            raise RequestError.internal_error({"reason": "Could not read session history"})

        self._restore_resolved_instructions(session_state, result)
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
                current_agent if current_agent in result.loaded_agents else None,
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

    @asynccontextmanager
    async def stage_persisted_history(self, candidate: ACPSessionState) -> AsyncGenerator[bool]:
        """Restore a candidate and retain a new lease only if publication succeeds."""
        manager = self.session_manager_for_state(candidate)
        candidate.attach_session_manager(manager)
        session_id = storage_id(candidate.session_id)
        owned_before = isinstance(manager, SessionManager) and manager.owns_session(session_id)
        if owned_before:
            await manager.wait_for_session_saves(session_id)
        try:
            if isinstance(manager, SessionManager):
                persisted = manager.load_session(session_id, activate=not manager.retain_multiple)
            else:
                persisted = manager.load_session(session_id)
        except SessionBusyError as exc:
            self._raise_session_busy(exc, candidate.session_id)

        if persisted is None:
            if (
                owned_before
                or candidate.persisted_session is not None
                or session_id != candidate.session_id
            ):
                raise RequestError.session_not_found(candidate.session_id)
            yield False
            return

        try:
            if (
                session_id != candidate.session_id
                and wire_id(manager, persisted) != candidate.session_id
            ):
                raise RequestError.session_not_found(candidate.session_id)
            await self.hydrate_session_state(
                candidate, persisted, send_history_updates=False, require_history="all"
            )
            candidate.persisted_session = persisted
            yield True
        except BaseException:
            if not owned_before and isinstance(manager, SessionManager):
                manager.release_session(session_id)
            raise

    def build_history_updates(
        self, history: Sequence[PromptMessageExtended]
    ) -> list[HistoryUpdate]:
        updates: list[HistoryUpdate] = []
        active_calls: dict[str, str] = {}
        for message_index, message in enumerate(history):
            role_value = str(message.role)
            if not is_message_role(role_value) or message.is_template:
                continue

            if message.tool_results:
                # This is a provider-facing tool result envelope, not a user message.
                for provider_id, result in message.tool_results.items():
                    if (call_id := active_calls.pop(provider_id, None)) is not None:
                        updates.append(
                            ToolCallProgress(
                                tool_call_id=call_id,
                                status="failed" if result.is_error else "completed",
                                content=[
                                    ContentToolCallContent(content=block)
                                    for block in _visible_history_content(result.content)
                                ],
                            )
                        )
                continue

            # Standalone MCP event/task deliveries are visible turns, unlike
            # generated context appended to a user's message.
            if len(message.content) == 1 and is_mcp_wake_message(message):
                wake = message.content[0]
                audience = wake.annotations.audience if wake.annotations else None
                if (
                    wake.type == "text"
                    and wake.text.startswith((EVENT_MESSAGE_PREAMBLE, TASK_MESSAGE_PREAMBLE))
                    and (not audience or "user" in audience)
                ):
                    updates.append(UserMessageChunk(content=TextContentBlock(text=wake.text)))
                continue

            update_builder = UserMessageChunk if role_value == "user" else AgentMessageChunk
            for block in _visible_history_content(message.content, as_typed=role_value == "user"):
                updates.append(update_builder(content=block))

            if role_value == "assistant":
                for call_index, (provider_id, call) in enumerate(
                    (message.tool_calls or {}).items()
                ):
                    # Provider IDs can be reused by later calls. Keep replay IDs unique
                    # in a session and reproducible across loads of the same history.
                    call_id = f"history-{message_index}-{call_index}"
                    if previous := active_calls.pop(provider_id, None):
                        updates.append(ToolCallProgress(tool_call_id=previous, status="failed"))
                    active_calls[provider_id] = call_id
                    updates.append(
                        ToolCallStart(
                            tool_call_id=call_id,
                            title=call.params.name,
                            name=call.params.name,
                            kind=infer_tool_kind(call.params.name),
                            status="pending",
                        )
                    )

        # A checkpoint can end between a tool invocation and its result. Nothing
        # is executing on replay, so do not leave a pending card in the editor.
        updates.extend(
            ToolCallProgress(tool_call_id=call_id, status="failed")
            for call_id in active_calls.values()
        )
        return updates

    async def send_session_history_updates(
        self,
        session_state: ACPSessionState,
        session: Session,
        agent_name: str | None,
    ) -> None:
        connection = self._host._connection
        if not connection:
            return

        # Only the selected agent is known to be user-facing. Other agents'
        # continuation state may include private subagent conversations.
        agent = session_state.instance.agents.get(agent_name) if agent_name else None
        history = agent.message_history if agent else []
        updates = self.build_history_updates(history)

        title = self.extract_session_title(session)
        updated_at = session.snapshot.last_activity.isoformat()
        info_update = (
            SessionInfoUpdate(title=title, updated_at=updated_at)
            if title is not None
            else SessionInfoUpdate(updated_at=updated_at)
        )
        await connection.session_update(session_id=session_state.session_id, update=info_update)
        for update in updates:
            await connection.session_update(session_id=session_state.session_id, update=update)

        logger.info(
            "Sent session history updates",
            name="acp_session_history_sent",
            session_id=session_state.session_id,
            message_count=len(history),
            update_count=len(updates),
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
                session_cwd = (
                    legacy_cwd
                    if uses_journal(manager)
                    else self.extract_session_cwd(stored) or legacy_cwd
                )
                if filter_cwd is not None and session_cwd != filter_cwd:
                    continue

                sessions_by_id.setdefault(wire_id(manager, stored), (stored, session_cwd))

        sessions = sorted(
            sessions_by_id.items(),
            key=lambda item: item[1][0].snapshot.last_activity,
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
        for session_id, (stored, session_cwd) in page:
            title = self.extract_session_title(stored)
            acp_sessions.append(
                AcpSessionInfo(
                    session_id=session_id,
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
    ) -> LoadSessionResponse:
        modes = await self._restore_session(
            cwd=cwd,
            session_id=session_id,
            mcp_servers=mcp_servers or [],
            send_history_updates=True,
        )
        return LoadSessionResponse(modes=modes)

    async def resume_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio]
        | None = None,
        **kwargs: Any,
    ) -> ResumeSessionResponse:
        modes = await self._restore_session(
            cwd=cwd,
            session_id=session_id,
            mcp_servers=mcp_servers or [],
            send_history_updates=False,
        )
        return ResumeSessionResponse(modes=modes)

    async def _restore_session(
        self,
        *,
        cwd: str,
        session_id: str,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio],
        send_history_updates: bool,
    ) -> SessionModeState | None:
        request_name = "session/load" if send_history_updates else "session/resume"
        request_cwd = cast(
            "str",
            self._host._resolve_request_cwd(cwd=cwd, request_name=request_name, required=True),
        )
        logger.info(
            "ACP restore session request",
            name="acp_restore_session",
            request_name=request_name,
            session_id=session_id,
            cwd=request_cwd,
            mcp_server_count=len(mcp_servers),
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
            local_id = request_id(candidate_manager, session_id)
            try:
                candidate_session = candidate_manager.read_session(local_id)
            except ValueError as exc:
                raise RequestError.session_not_found(session_id) from exc
            if (
                candidate_session is None
                or wire_id(candidate_manager, candidate_session) != session_id
            ):
                continue
            persisted_cwd = (
                _legacy_cwd
                if uses_journal(candidate_manager)
                else self.extract_session_cwd(candidate_session)
            )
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
            raise RequestError.session_not_found(session_id)
        registry = self._host._live_sessions
        live_state = registry.session_state.get(session_id)
        if live_state is not None and live_state.session_cwd not in (None, request_cwd):
            raise RequestError.session_not_found(session_id)
        lock = registry.prompt_locks.get(session_id)
        if lock is not None and lock.locked():
            raise RequestError(
                SESSION_BUSY_ERROR_CODE,
                f"Session is active: {session_id}",
                {"sessionId": session_id, "reason": "Session has another request in progress"},
            )

        if live_state is not None and live_state.session_mcp_servers:
            # Live restore cannot safely replace a registered definition. Check the
            # whole request before loading the persisted handle or changing overlays.
            requested_configs = convert_acp_mcp_server_configs(mcp_servers, cwd=request_cwd)
            for name, config in requested_configs.items():
                previous = live_state.session_mcp_servers.get(name)
                if previous is not None and previous.server_config != config:
                    raise RequestError.invalid_params(
                        {
                            "field": "mcpServers",
                            "serverName": name,
                            "reason": (
                                "Cannot change a client MCP server definition in a live session. "
                                "Use the original definition or a different name, or reconnect "
                                "to a fresh ACP process before restoring."
                            ),
                        }
                    )

        if lock is None:
            lock = registry.prompt_locks[session_id] = asyncio.Lock()
        async with lock:
            try:
                return await self._attach_persisted_session(
                    persisted_manager,
                    session_id,
                    request_cwd=request_cwd,
                    manager_store_scope=manager_store_scope,
                    manager_store_cwd=manager_store_cwd,
                    mcp_servers=mcp_servers,
                    send_history_updates=send_history_updates,
                )
            except SandboxPolicyError as exc:
                raise RequestError.invalid_params({"reason": str(exc)}) from exc
            finally:
                if session_id not in registry.sessions:
                    registry.prompt_locks.pop(session_id, None)

    async def _attach_persisted_session(
        self,
        persisted_manager: SessionManager,
        session_id: str,
        *,
        request_cwd: str,
        manager_store_scope: SessionStoreScope,
        manager_store_cwd: str | None,
        mcp_servers: list[HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio],
        send_history_updates: bool,
    ) -> SessionModeState | None:
        local_id = storage_id(session_id)
        owned_before_load = (
            persisted_manager.owns_session(local_id)
            if isinstance(persisted_manager, SessionManager)
            else False
        )
        try:
            if isinstance(persisted_manager, SessionManager):
                loaded_session = persisted_manager.load_session(
                    local_id,
                    activate=not persisted_manager.retain_multiple,
                )
            else:
                loaded_session = persisted_manager.load_session(local_id)
        except SessionBusyError as exc:
            self._raise_session_busy(exc, session_id)
        if loaded_session is None:
            raise RequestError.session_not_found(session_id)
        persisted_session = loaded_session

        state_created = False
        try:
            # The directory may have been deleted and recreated between the
            # unleased lookup and acquiring the writer lock.
            if (
                uses_journal(persisted_manager)
                and wire_id(persisted_manager, persisted_session) != session_id
            ):
                raise RequestError.session_not_found(session_id)
            initialization = await self._host._initialize_session_state(
                session_id,
                cwd=request_cwd,
                mcp_servers=mcp_servers,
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
                send_history_updates=send_history_updates,
                require_history="active",
            )
            if hydrated_modes is not None:
                session_modes = hydrated_modes
        except BaseException:
            if state_created:
                await self._host._rollback_session_initialization(session_id)
            if not owned_before_load and isinstance(persisted_manager, SessionManager):
                persisted_manager.release_session(local_id)
            raise

        logger.info(
            "ACP session restored",
            name="acp_session_restored",
            session_id=session_id,
        )

        return session_modes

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
    def _raise_session_busy(error: SessionBusyError, session_id: str) -> NoReturn:
        owner = error.owner
        raise RequestError(
            SESSION_BUSY_ERROR_CODE,
            f"Session is active: {session_id}",
            {
                "sessionId": session_id,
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
